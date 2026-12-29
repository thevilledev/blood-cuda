# Run a Metal compute kernel

Use macOS 15+ on Apple silicon, Blood 0.0.25 and Xcode Command Line Tools.
From the repository root, run `blood run metal_parity.main`. The
[example](../examples/metal/main.blood) compiles MSL at runtime, doubles four
floats and negates them. A successful run prints `Metal results match CPU`.

## Add Metal to an app

Copy [pkg/metal](../pkg/metal) into your workspace and add `"pkg/metal"` to
the workspace members. The package builds its Objective-C bridge and links the
system frameworks through the macOS section of its manifest. In the app manifest
include the following fields.

```blood
ffi: Ffi {}
deps: [Dep { name: "metal", caps: [], allow_ffi: true }]
```

This complete program writes four indices, then reads them back into Blood.

```blood
namespace myapp

pub fn main() fails { metal.Error } {
    provide { std.Unsafe } {
        provide { metal.Driver } {
            let ctx = metal.open()?
            defer { let _ = metal.close(move ctx) }
            let module = metal.load(ctx, """
                #include <metal_stdlib>
                using namespace metal;
                kernel void indices(device float *out [[buffer(0)]],
                                    uint i [[thread_position_in_grid]]) {
                    out[i] = float(i);
                }
                """)?
            let entry = metal.kernel(ctx, module, c"indices")?
            let buffer = metal.allocate(mut ctx, 16)?
            let shape = metal.Launch { grid_x: 1, block_x: 4 }
            metal.dispatch(ctx, entry, shape, [.Device(buffer)])?
            let result: Vec<f32> = Vec.filled(4, 0.0)
            let dst = result.view_of_mut()
            metal.download_f32(ctx, buffer, 0, mut dst)?
            assert result[3] == 3.0
        }
    }
}
```

## Manage resources and commands

- Use one context on one thread at a time. Compile a module and create each
  pipeline once, then reuse the kernel handles. They live until `close`.
- Buffers use shared storage. All sizes and offsets are bytes, including
  offsets for `upload_f32` and `download_f32`. Only the root allocation can
  be freed. Freeing it invalidates every view returned by `slice`.
- Dispatches accumulate in a serial compute pass. `sync` submits the batch,
  waits and reports command errors. Transfers, `copy`, `zero` and `free`
  synchronize before accessing shared memory. `close` drains pending work
  and releases outstanding resources. Check `sync` explicitly before closing
  when you need diagnostics.
- The grid counts threadgroups, with `block_x`, `block_y` and `block_z`
  threads per group. Use a shader bounds check for partial groups.

## Bind arguments

Argument i maps to `[[buffer(i)]]`, starting at zero. Pass `.Device(buffer)`
for a shared buffer or view. Use `.U32`, `.U64` or `.F32` for inline constants.
Each pipeline caches the slot count, alignment, minimum element size
and access mode from Metal reflection. Dispatch checks every supplied
argument against those requirements, including the width of inline
scalars. Only buffer arguments are supported. Match the MSL
types yourself and keep shader indexing inside the intended ranges. Metal
binds a slice by offset and the GPU can address the rest of the allocation.
Run only trusted shaders.

Catch `.NoDevice` when the system has no accessible Metal device.
`.Compile`, `.Pipeline` and `.Command` carry diagnostic text.
`.BadArgument` and `.BadLaunch` report invalid bindings and dimensions.
For additional diagnostics run `MTL_DEBUG_LAYER=1 sh tests/metal.sh`.

## Measure dispatch overhead

On a Mac with a Metal device, run the benchmark with API validation
disabled.

```sh
sh tests/metal.sh
./target/metal-tests --bench
```

The benchmark reuses one pipeline with four buffers and a changing
inline scalar. It discards the first trial and prints ten measurements.
Each trial encodes 2,048 dispatches, waits for completion once and checks
the final output. The first number measures CPU encoding per dispatch.
The second divides the total wall time through completion by 2,048.
It includes submission and GPU execution.
