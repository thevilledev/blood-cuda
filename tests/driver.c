// CPU-only ABI double for the parity and dispatch tests. No CUDA headers required.
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int active;
static float data[4];
static uint64_t params[7];
static int allocated;
static int launches;
static int add_value;
static int layout;
static int queue;

int cuInit(unsigned flags) {
    assert(flags == 0);
    return 0;
}

int cuDeviceGet(int *device, int ordinal) {
    *device = ordinal;
    return 0;
}

int cuCtxCreate_v2(void **ctx, unsigned flags, int device) {
    assert(!active && flags == 0 && device == 0);
    active = 1;
    *ctx = &active;
    return 0;
}

int cuCtxGetCurrent(void **ctx) {
    *ctx = active ? &active : NULL;
    return 0;
}

int cuCtxDestroy_v2(void *ctx) {
    assert(ctx == &active && active);
    assert(!allocated || getenv("FAIL_SYNC"));
    if (layout) assert(launches == 5);
    active = 0;
    return 0;
}

__attribute__((destructor)) static void verify_cleanup(void) {
    assert(!active);
}

int cuMemAlloc_v2(uint64_t *ptr, size_t bytes) {
    assert(bytes == sizeof(data) && !allocated);
    allocated = 1;
    *ptr = (uintptr_t)data;
    return 0;
}

int cuMemFree_v2(uint64_t ptr) {
    assert(ptr == (uintptr_t)data && allocated);
    allocated = 0;
    return 0;
}

int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t bytes) {
    assert(allocated);
    assert((dst == (uintptr_t)data && bytes == sizeof(data)) ||
           (dst == (uintptr_t)params && bytes == sizeof(params)));
    memcpy((void *)dst, src, bytes);
    return 0;
}

int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t bytes) {
    assert(allocated && src == (uintptr_t)data && bytes == sizeof(data));
    memcpy(dst, data, bytes);
    return 0;
}

int cuModuleLoadData(void **module, const char *code) {
    add_value = strstr(code, ".entry add_value") != NULL;
    layout = strstr(code, ".entry layout") != NULL;
    assert(layout || add_value || (strstr(code, ".entry double_values") && strstr(code, ".entry negate")));
    *module = params;
    return 0;
}

int cuModuleGetFunction(void **kernel, void *module, const char *name) {
    assert(module == params);
    if (layout) assert(strcmp(name, "layout") == 0);
    if (add_value) assert(strcmp(name, "add_value") == 0);
    *kernel = strcmp(name, "double_values") == 0 ? (void *)data : (void *)params;
    return 0;
}

int cuModuleGetGlobal_v2(uint64_t *ptr, size_t *bytes, void *module, const char *name) {
    assert(module == params && strcmp(name, "params") == 0);
    *ptr = (uintptr_t)params;
    *bytes = sizeof(params);
    return 0;
}

int cuStreamCreate(void **stream, unsigned flags) {
    assert(flags == 1);
    *stream = &queue;
    return 0;
}

// Read bytes with memcpy because a byte slice may be unaligned.
static void check_layout(void *stream, void **extra) {
    assert((uintptr_t)extra[0] == 1 && (uintptr_t)extra[2] == 2 && !extra[4]);
    assert(stream == (launches == 2 ? &queue : NULL));
    const size_t size = *(size_t *)extra[3];
    const unsigned char *bytes = extra[1];
    if (launches == 3) {
        assert(size == 32764);
        for (size_t i = 0; i < size; i += 4) {
            uint32_t word;
            memcpy(&word, bytes + i, sizeof(word));
            assert(word == 17);
        }
    } else {
        assert(size == 20);
        uint32_t first, pad;
        uint64_t wide;
        float last;
        memcpy(&first, bytes, 4);
        memcpy(&pad, bytes + 4, 4);
        memcpy(&wide, bytes + 8, 8);
        memcpy(&last, bytes + 16, 4);
        assert(first == 7 && !pad && last == -1.5f);
        assert(wide == (launches == 4 ? (uintptr_t)data : (UINT64_C(1) << 40)));
    }
    ++launches;
}

int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                   void *stream, void **args, void **extra) {
    assert(gx == 1 && gy == 1 && gz == 1 && bx == 4 && by == 1 && bz == 1);
    assert(!shared && !args && allocated);
    if (layout) {
        check_layout(stream, extra);
        return 0;
    }
    assert(!stream);
    if (add_value) {
        assert(kernel == params && !launches && *(size_t *)extra[3] == 12);
        uint64_t address;
        uint32_t delta, values[4];
        memcpy(&address, extra[1], sizeof(address));
        memcpy(&delta, (char *)extra[1] + 8, sizeof(delta));
        assert(address == (uintptr_t)data && delta == 7);
        memcpy(values, data, sizeof(values));
        for (int i = 0; i < 4; ++i) values[i] += delta;
        memcpy(data, values, sizeof(data));
        ++launches;
    } else if (launches++ == 0) {
        assert(kernel == data && (uintptr_t)extra[0] == 1 && (uintptr_t)extra[2] == 2);
        assert(*(size_t *)extra[3] == 8 && !extra[4]);
        uint64_t address;
        memcpy(&address, extra[1], sizeof(address));
        assert(address == (uintptr_t)data);
        for (int i = 0; i < 4; ++i) data[i] *= 2;
    } else {
        assert(kernel == params && !extra[0] && params[0] == (uintptr_t)data);
        for (int i = 0; i < 4; ++i) data[i] = -data[i];
    }
    return 0;
}

int cuCtxSynchronize(void) {
    assert(launches == (add_value ? 1 : 2));
    return getenv("FAIL_SYNC") ? 700 : 0;
}
