// The CUDA driver consumes the parameter buffer and extra list during the call.
// Keep the two borrowed addresses on the stack, including the size_t itself.
#include <stddef.h>
#include <stdint.h>

typedef int (*LaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                            unsigned, unsigned, void *, void **, void **);

int bg_cuda_launch(uintptr_t fp, uintptr_t kernel, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared, uintptr_t stream,
                   const uint8_t *args, size_t bytes) {
    // CU_LAUNCH_PARAM_BUFFER_POINTER, CU_LAUNCH_PARAM_BUFFER_SIZE, END.
    void *extra[] = {(void *)1, (void *)args, (void *)2, &bytes, NULL};
    return ((LaunchKernel)fp)((void *)kernel, gx, gy, gz, bx, by, bz, shared,
                              (void *)stream, NULL, bytes ? extra : &extra[4]);
}
