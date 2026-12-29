# Use one host program on CUDA and Metal

The [integer addition example](../examples/compute/main.blood) takes a backend
argument. The kernel source changes with the backend. Allocation, launch
dimensions, argument order, synchronization and readback use the same code.

```sh
blood build compute_parity.main -o compute-parity
./compute-parity metal
# On Linux with an NVIDIA GPU, run ./compute-parity cuda
```

Copy `pkg/compute`, `pkg/cuda` and `pkg/metal` into the workspace and include
all three members. Give your program permission to use the driver's FFI as
in [the example manifest](../examples/compute/package.blood).

```blood
ffi: Ffi {}
deps: [Dep { name: "compute", caps: [], allow_ffi: true }]
```

Provide `std.Unsafe`, then `compute.Drivers` at the entry point. Choose
`compute.open(.Metal)?` for the system default device or
`compute.open(.Cuda(0))?` for CUDA device 0. Consume the context on exit
with `defer { let _ = compute.close(move ctx) }`.

1. Compile trusted source with `compute.load_msl(ctx, source)?` for an MSL
   string or `compute.load_ptx(ctx, bytes)?` for NUL-terminated PTX. Look up
   a named entry with `compute.kernel(ctx, module, c"add_value")?`.
2. Allocate buffers with `compute.allocate(mut ctx, bytes)?`. Transfers,
   slices and sizes use bytes. Freeing the root invalidates all its slices.
3. Call `compute.dispatch` with a grid of threadgroups and the threads per
   group. Arguments are `.Device(buffer)`, `.U32(n)`, `.U64(n)` or `.F32(x)`.
   Supply the corresponding PTX parameters or consecutive MSL buffer slots.
4. Call `compute.sync(ctx)?` before reading the result or releasing buffers
   so execution errors reach the caller. Use `compute.download` to read bytes.

For a supplied argument slice, a successful dispatch packs the arguments
on the stack without allocating on the Blood heap. This covers the shared
and native APIs. It excludes allocations inside the platform driver and
the owned byte buffer returned by `cuda.pack`.

Mixing backends returns `compute.Error.WrongBackend`. Backend failures retain
their native error inside `.Cuda` or `.Metal`. Device selection and fallback
belong to the application. For native operations, borrow the underlying
context with `compute.cuda_context` or `compute.metal_context`. The
[Qwen runner](../tests/qwen/main.blood) uses CUDA events for timing this way.

The packages implement hardware access. Blood's own [gpu package](https://github.com/anomalyco/blood/tree/v0.0.25/pkg/gpu)
provides host primitives and a simulator.
