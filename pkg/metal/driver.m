// ARC owns the Metal objects. Blood validates context identity and buffer
// lifetimes before passing any borrowed handle back across this boundary.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

@interface BGMetalContext : NSObject {
@public
    id<MTLCommandQueue> queue;
    MTLSize threadLimits;
    id<MTLCommandBuffer> batch;
    id<MTLComputeCommandEncoder> encoder;
    NSMutableArray *resources;
    NSString *message;
}
@end
@implementation BGMetalContext
@end

// Metal reflection is immutable for a pipeline. Copy the buffer requirements
// once so validation on subsequent dispatches only reads plain values.
enum { BGMetalMaxSlots = 31 };
typedef struct {
    NSUInteger bytes, alignment;
    bool readOnly;
} BGMetalSlot;

@interface BGMetalKernel : NSObject {
@public
    id<MTLComputePipelineState> pipeline;
    NSUInteger threadLimit;
    NSUInteger slotCount;
    BGMetalSlot slots[BGMetalMaxSlots];
}
@end
@implementation BGMetalKernel
@end

typedef struct {
    uint32_t gx, gy, gz, bx, by, bz;
} BGMetalLaunch;

typedef struct {
    void *buffer;
    uint64_t value;  // byte offset or inline scalar bits
    uint64_t bytes;
} BGMetalBinding;

void *bg_metal_open(void) {
    @autoreleasepool {
        BGMetalContext *ctx = [BGMetalContext new];
        ctx->queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        if (!ctx->queue) return NULL;
        ctx->threadLimits = ctx->queue.device.maxThreadsPerThreadgroup;
        ctx->resources = [NSMutableArray new];
        return (__bridge_retained void *)ctx;
    }
}

void bg_metal_close(void *handle) {
    @autoreleasepool {
        CFBridgingRelease(handle);
    }
}

size_t bg_metal_message(BGMetalContext *ctx, uint8_t *dst, size_t capacity) {
    @autoreleasepool {
        const char *text = ctx->message.UTF8String ?: "Metal operation failed";
        size_t length = MIN(strlen(text), capacity);
        memcpy(dst, text, length);
        return length;
    }
}

void *bg_metal_allocate(BGMetalContext *ctx, size_t bytes, void **contents) {
    @autoreleasepool {
        id<MTLDevice> device = ctx->queue.device;
        if (bytes > device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer) return NULL;
        [ctx->resources addObject:buffer];
        *contents = buffer.contents;
        return (__bridge void *)buffer;
    }
}

void bg_metal_release(BGMetalContext *ctx, id<MTLBuffer> buffer) {
    @autoreleasepool {
        [ctx->resources removeObjectIdenticalTo:buffer];
    }
}

void *bg_metal_load(BGMetalContext *ctx, const uint8_t *bytes, size_t length) {
    @autoreleasepool {
        NSString *source = [[NSString alloc] initWithBytes:bytes length:length encoding:NSUTF8StringEncoding];
        NSError *error = nil;
        id<MTLLibrary> library = [ctx->queue.device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            ctx->message = error.localizedDescription;
            return NULL;
        }
        [ctx->resources addObject:library];
        return (__bridge void *)library;
    }
}

// Keep unsupported layouts as dispatch errors, including sparse indices
// and texture bindings. Reflection may enumerate slots out of index order.
static NSUInteger cacheBindings(BGMetalKernel *kernel, NSArray<id<MTLBinding>> *bindings) {
    NSUInteger count = bindings.count;
    if (count > BGMetalMaxSlots) return NSNotFound;
    uint32_t seen = 0;
    for (id<MTLBinding> slot in bindings) {
        if (slot.type != MTLBindingTypeBuffer || slot.index >= count) return NSNotFound;
        NSUInteger index = slot.index;
        uint32_t bit = 1u << index;
        if (seen & bit) return NSNotFound;
        seen |= bit;
        id<MTLBufferBinding> binding = (id<MTLBufferBinding>)slot;
        kernel->slots[index] = (BGMetalSlot){
            binding.bufferDataSize, binding.bufferAlignment, binding.access == MTLBindingAccessReadOnly
        };
    }
    return count;
}

void *bg_metal_kernel(BGMetalContext *ctx, id<MTLLibrary> library, const char *name) {
    @autoreleasepool {
        NSString *entry = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = entry ? [library newFunctionWithName:entry] : nil;
        if (fn.functionType != MTLFunctionTypeKernel) {
            ctx->message = [NSString stringWithFormat:@"Unknown compute kernel '%@'", entry];
            return NULL;
        }
        BGMetalKernel *kernel = [BGMetalKernel new];
        NSError *error = nil;
        MTLComputePipelineReflection *info = nil;
        kernel->pipeline = [ctx->queue.device newComputePipelineStateWithFunction:fn
                              options:MTLPipelineOptionBindingInfo reflection:&info error:&error];
        if (!kernel->pipeline || !info) {
            ctx->message = error.localizedDescription;
            return NULL;
        }
        kernel->threadLimit = kernel->pipeline.maxTotalThreadsPerThreadgroup;
        kernel->slotCount = cacheBindings(kernel, info.bindings);
        [ctx->resources addObject:kernel];
        return (__bridge void *)kernel;
    }
}

// Only consecutive buffer slots and small inline constants are supported.
// Reflection describes one element, not the full ranges indexed by a shader.
static bool validBindings(BGMetalKernel *kernel, const BGMetalBinding *args, size_t count) {
    if (count != kernel->slotCount || count > BGMetalMaxSlots) return false;
    for (size_t i = 0; i < count; ++i) {
        const BGMetalSlot *slot = &kernel->slots[i];
        const BGMetalBinding *arg = &args[i];
        if (arg->buffer) {
            if (arg->bytes < slot->bytes) return false;
            if (slot->alignment && arg->value % slot->alignment) return false;
        } else if (!slot->readOnly || arg->bytes != slot->bytes) {
            return false;
        }
    }
    return true;
}

int32_t bg_metal_dispatch(BGMetalContext *ctx, BGMetalKernel *kernel, const BGMetalLaunch *s,
                          const BGMetalBinding *args, size_t count) {
    @autoreleasepool {
        MTLSize limit = ctx->threadLimits;
        if (!s->gx || !s->gy || !s->gz || !s->bx || !s->by || !s->bz ||
            s->bx > limit.width || s->by > limit.height || s->bz > limit.depth ||
            (size_t)s->bx * s->by * s->bz > kernel->threadLimit ||
            s->gx > UINT32_MAX / s->bx || s->gy > UINT32_MAX / s->by || s->gz > UINT32_MAX / s->bz)
            return 1;
        if (!validBindings(kernel, args, count)) return 2;

        if (!ctx->encoder) {
            ctx->batch = [ctx->queue commandBuffer];
            ctx->encoder = [ctx->batch computeCommandEncoder];
            if (!ctx->encoder) {
                ctx->batch = nil;
                ctx->message = @"Cannot create compute command encoder";
                return 3;
            }
        }
        id<MTLComputeCommandEncoder> encoder = ctx->encoder;
        [encoder setComputePipelineState:kernel->pipeline];
        for (size_t i = 0; i < count; ++i) {
            if (args[i].buffer) {
                [encoder setBuffer:(__bridge id<MTLBuffer>)args[i].buffer offset:args[i].value atIndex:i];
            } else {
                [encoder setBytes:&args[i].value length:args[i].bytes atIndex:i];
            }
        }
        [encoder dispatchThreadgroups:MTLSizeMake(s->gx, s->gy, s->gz)
                threadsPerThreadgroup:MTLSizeMake(s->bx, s->by, s->bz)];
        return 0;
    }
}

int32_t bg_metal_sync(BGMetalContext *ctx) {
    if (!ctx->batch) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> batch = ctx->batch;
        [ctx->encoder endEncoding];
        ctx->encoder = nil;
        ctx->batch = nil;
        [batch commit];
        [batch waitUntilCompleted];
        if (batch.status == MTLCommandBufferStatusCompleted) return 0;
        ctx->message = batch.error.localizedDescription;
        return 1;
    }
}
