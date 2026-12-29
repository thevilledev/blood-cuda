# Order transfers across streams

The [two-stream test](../tests/cuda/main.blood) uploads four bytes on a
producer stream. A consumer stream waits for the upload, increments one
32-bit word and downloads it. The host can queue both streams before
waiting for the result.

## Hand off a device buffer

Inside a function with a mutable context and the `cuda.Driver` capability,
create two nonblocking streams. Each pinned host buffer belongs to the
stream passed to `cuda.pin`.

```blood
let producer = cuda.stream(ctx)?
let consumer = cuda.stream(ctx)?
let ready = cuda.event(ctx)?
let input = cuda.pin(mut ctx, producer, 4)?
let output = cuda.pin(mut ctx, consumer, 4)?
let data = cuda.allocate(mut ctx, 4)?
cuda.stage(ctx, input, [1, 2, 3, 4])?
cuda.upload_async(ctx, data, input)?
cuda.record_on(ctx, producer, ready)?
cuda.wait_on(ctx, consumer, ready)?
```

`record_on` marks the point after the upload. `wait_on` delays subsequent
consumer work until the producer reaches that point. With the test's
`increment` kernel loaded as `entry`, queue the launch and read the result.

```blood
cuda.dispatch_on(ctx, consumer, entry, cuda.Launch { grid_x: 1, block_x: 1 }, [.Device(data)])?
cuda.download_async(ctx, output, data)?
let result: Vec<u8> = Vec.filled(4, 0)
let dst = result.view_of_mut()
cuda.read_staged(ctx, output, mut dst)?
```

The result is `[2, 2, 3, 4]`. The kernel increments the little-endian
word once.

## Reuse memory safely

- `cuda.stage`, `cuda.read_staged` and `cuda.unpin` wait for the pinned
  buffer's stream before accessing host memory. Host slices must match
  the pinned allocation size exactly.
- Before reusing or freeing device memory, wait for all streams using it
  with `cuda.finish(ctx, queue)?`. Here, `read_staged` already waits for
  the consumer, which depends on the producer's upload.
- Release pinned buffers early with `cuda.unpin(mut ctx, input)?`.
  Closing the context releases outstanding pinned buffers, events and streams.

## Time a kernel

Create two reusable events with `cuda.event(ctx)?`. On the default stream,
call `cuda.record(ctx, start)?` before dispatch and `cuda.record(ctx, end)?`
after it. `cuda.elapsed_ms(ctx, start, end)?` waits for completion and returns
milliseconds. Use `cuda.record_on` for a specific stream.

[Run the GPU test and timing loop](projections.md).
