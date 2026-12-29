// A program using compute can link both backends on Linux. Only open is
// reachable here because no other operation can construct a Metal context.
#include <stdint.h>
#include <stdlib.h>

void *bg_metal_open(void) { return NULL; }
void bg_metal_close(void *ctx) { abort(); }
int32_t bg_metal_sync(void *ctx) { abort(); }
size_t bg_metal_message(void *ctx, uint8_t *dst, size_t capacity) { abort(); }
void *bg_metal_allocate(void *ctx, size_t size, void **contents) { abort(); }
void bg_metal_release(void *ctx, void *buffer) { abort(); }
void *bg_metal_load(void *ctx, const uint8_t *bytes, size_t length) { abort(); }
void *bg_metal_kernel(void *ctx, void *library, const char *name) { abort(); }
int32_t bg_metal_dispatch(void *ctx, void *kernel, const void *shape, const void *args, size_t count) {
    abort();
}
