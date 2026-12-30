# blood-gpu

Run compute kernels from [Blood](https://github.com/anomalyco/blood) on NVIDIA
GPUs and Apple silicon. Choose the native package for your platform, or use
`compute` to run the same host code with a kernel for each backend.

| Package | Platform | Kernel format | Example |
| --- | --- | --- | --- |
| [cuda](docs/usage.md) | Linux x86-64 | NVIDIA PTX | [Packed parameters and module globals](examples/parity/main.blood) |
| [metal](docs/metal.md) | macOS 15+ on Apple silicon | Metal Shading Language (MSL) | [Two dispatches on one buffer](examples/metal/main.blood) |
| [compute](docs/compute.md) | Both | PTX and MSL | [One program, two backends](examples/compute/main.blood) |

The existing `cuda` package still loads `libcuda.so.1` at runtime. CUDA users
can keep their imports and build without the CUDA Toolkit. Blood links Apple's
Metal and Foundation frameworks on macOS when the Metal package is used.

## Get started

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28)
and Clang 16+. On macOS, install Xcode Command Line Tools. Set `BLOOD_CC` if
you need to choose a newer Clang.

```sh
git clone https://github.com/thevilledev/blood-gpu.git
cd blood-gpu
blood check && blood lint && blood test
blood build compute_parity.main -o compute-parity
```

Run `./compute-parity metal` on a Mac or `./compute-parity cuda` on Linux
with an NVIDIA GPU. Both versions add seven to four integers and compare
every output with the CPU.

## Run on Apple silicon

```sh
sh tests/metal.sh
```

This builds and runs both Metal examples, checks buffer lifetimes and launch
errors, and compares six matrix projections against a CPU implementation.
The script returns 77 if no device is available. On a headless Mac,
`sh tests/metal.sh --allow-no-device` accepts this one skip after compiling
the programs. See the [Metal guide](docs/metal.md) for a standalone example.

## Try CUDA on a CPU

```sh
blood build parity.main -o parity
sh tests/cpu.sh
```

The script uses a temporary C test driver on Linux or macOS. It runs the
native CUDA example twice, deliberately failing synchronization the second
time, then checks the shared API. It also checks PTX parameter layout,
stream selection and heap allocation counts at dispatch.

```text
CUDA results match CPU
CUDA driver status 700
Compute results match CPU
```

## Run on an NVIDIA GPU

With compute capability 7.5+ and a driver supporting PTX 7.0, run the same
binary directly from the repository root.

```sh
./parity
```

The first kernel doubles four floats using a packed pointer argument.
The second reads that pointer from a module global and negates the results.
The example compares every value with the CPU calculation.

| Exit | Meaning |
| --- | --- |
| 0 | `CUDA results match CPU` |
| 77 | `libcuda.so.1` is unavailable. Check that the NVIDIA driver is visible to the process. |
| 1 | Setup, launch or comparison failed. Check the error printed to stderr. |

## Launch a CUDA kernel in Blood

For the example's `double_values` entry, you can replace the manual argument
packing and first `cuda.launch` call with a typed dispatch. Each thread handles
one float, so the block must match the four-element buffer.

```blood
let shape = cuda.Launch { grid_x: 1, block_x: 4 }
cuda.dispatch(ctx, twice, shape, [.Device(buffer)])?
```

Keep `ptr` for the second kernel's `cuda.write_global` call and synchronize
before reading the result.

## Guides

- [Add CUDA to a Blood app](docs/usage.md) and manage contexts, buffers and kernel arguments.
- [Coordinate streams](docs/streams.md) with pinned transfers and events.
- [Compare CUDA and Metal projections](docs/projections.md) with the same CPU reference.
- [Benchmark Qwen3-0.6B](tests/qwen/README.md) against Transformers.
- [Compare related libraries](docs/usage.md#related-libraries).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
