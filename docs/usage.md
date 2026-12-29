# Add CUDA to a Blood app

Copy [pkg/cuda](../pkg/cuda) into your workspace at `pkg/cuda` and add
`"pkg/cuda"` to the `members` list in your workspace manifest.
See the [parity workspace](../workspace.blood) for the layout.

In your app's [package manifest](../examples/parity/package.blood), merge
these fields into `Package`. The dependency needs permission to use FFI.

```blood
ffi: Ffi {}
deps: [Dep { name: "cuda", caps: [], allow_ffi: true }]
```

## Open device 0

This entry point uploads four floats and releases the context on return,
including when an operation fails. Replace `myapp` with your app's namespace.

```blood
namespace myapp

pub fn main() fails { cuda.Error } {
    provide { std.Unsafe } {
        provide { cuda.Driver } {
            let ctx = cuda.open(0)?
            defer { let _ = cuda.close(move ctx) }
            let buffer = cuda.allocate(mut ctx, 16)?
            cuda.upload_f32(ctx, buffer, 0, [1.0, 2.0, 3.0, 4.0])?
        }
    }
}
```

Keep the context current on the thread that opened it. Close nested contexts
in reverse order. `cuda.close` consumes the context, releases its resources
and returns the CUDA destroy status. The example discards that status.

## Work with buffers

Sizes and offsets are in **bytes**, including offsets for `upload_f32` and
`download_f32`. Transfers check that the entire slice fits. For example,
`cuda.slice(buffer, 4, 8)?` selects the middle two floats in the buffer above.

- Use `cuda.slice` again to narrow a view. Only the root allocation can be
  freed. `cuda.free(mut ctx, buffer)?` invalidates all its views.
- `cuda.copy(ctx, dst, src)?` copies a non-overlapping source.
  `cuda.zero(ctx, dst)?` clears the destination view.
- `cuda.memory(ctx)?` reports `available` and `total` device bytes.

## Load and launch PTX

Pass trusted PTX bytes with a single trailing NUL to `cuda.load`.
Look up the entry by name with `cuda.kernel`. The
[parity example](../examples/parity/main.blood) includes the PTX source,
both launches and the download.

| Kernel interface | How to pass arguments |
| --- | --- |
| Typed parameters | `cuda.dispatch` packs `.Device(buffer)`, `.U64`, `.U32` and `.F32` in order with natural alignment. Match the PTX signature exactly. |
| Packed parameters | Pass bytes to `cuda.launch` with the alignment and padding required by the entry. |
| Module global | Write the entire symbol with `cuda.write_global` before launching. See the [projection example](projections.md). |

Both `cuda.launch` and `cuda.dispatch` use the default stream.
Keep allocations alive until `cuda.sync(ctx)?` completes. Raw addresses from
`cuda.address` become invalid when the allocation is freed. For work on
other streams, see [stream ordering](streams.md).

## Handle errors

Catch `cuda.Error.NoDriver` if your app can fall back to the CPU when
the library is missing. `cuda.Error.Cuda(status)` carries the numeric
driver status. A synchronization call can report a failure from earlier
work. See the [parity entry point](../examples/parity/main.blood) for
an example that maps errors to process exit codes.

## Related libraries

| Project | Focus | Difference here |
| --- | --- | --- |
| [atbender/blood-kernels](https://github.com/atbender/blood-kernels/blob/main/cuda/package.blood) | Links CUDA on Linux, generates PTX and [checks typed arguments](https://github.com/atbender/blood-kernels/blob/main/cuda/launch.blood) using driver parameter metadata. | Runtime loading, caller-packed argument bytes and whole u64 module globals. |
| [Blood gpu](https://github.com/anomalyco/blood/tree/dev/pkg/gpu) | Portable GPU host primitives, resource tracking and a simulated backend. | Direct NVIDIA driver execution with a private context. |
| [BML bml.gpu](https://github.com/mozayed007/BML/tree/main/packages/gpu) | CPU-default ML backend with optional CUDA through a runtime-loaded C shim. | Runtime-loaded CUDA driver with a small [launch helper](../pkg/cuda/launch.c) for the parameter buffer. The application chooses fallback behavior. |
