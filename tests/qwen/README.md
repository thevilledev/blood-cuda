# Qwen3-0.6B on a single GPU

One [Blood decoder](model.blood) runs all 28 transformer layers with
[PTX from Incantation](https://github.com/thevilledev/blood-incantation/tree/fb610b7bba153ff7e1c8bd2df55b5bb995e92060/pkg/ptx)
on Linux or [Metal kernels](decode.blood) on Apple silicon. Python prepares
the same fixture and checks the result against CPU Transformers. The
decoder itself uses Blood and the native GPU backend.

The fixture uses the five-token prompt “The capital of France is” and
32 greedy steps. Model dimensions, tied embeddings and a 64-position KV
cache are fixed in the runner. Matrices use f16 weights with f32 accumulation.
Scales, activations, rotary tables and cache entries use f32. Each layer writes
keys and values directly into its current cache row. The GPU chooses the
next token with argmax.

Single-stream Metal reads four elements per lane and accumulates in f32. It combines
the query, key and value projections, then normalizes and rotates all
24 query and key heads in one dispatch. The gate and up projections
feed SwiGLU directly. The attention output and down projections each
add their residual before storing the result. Token selection reduces
151,936 scores to 512 candidate IDs in a reusable 2 KiB buffer, then
picks the highest score, resolving ties by lowest token ID. CUDA keeps
the original PTX kernels.

## Reproduce

Use Blood 0.0.25, Clang 16+, Python 3.12 and a sibling checkout of
blood-incantation containing `pkg/ptx` (tested at
`fb610b7bba153ff7e1c8bd2df55b5bb995e92060`). Both builds type-check
against this package. Allow several GB for the fixture and reference.

- **CUDA** requires Linux x86-64, compute capability 7.5+ and PTX 7.0.
- **Metal** requires macOS 15+ on Apple silicon, 32-lane SIMD groups and
  a Metal device capable of allocating the 1,192,263,680-byte weights buffer.

Run from the repository root. The first Python command after downloading
the weights exports them and computes the CPU reference. The build script
also runs projection and token selection tests without weights when a
Metal device is available.

```sh
sh tests/qwen/build.sh ../blood-incantation
cd target
python3 -m venv ref
if [ "$(uname -s)" = Darwin ]; then
  ref/bin/pip install torch==2.8.0
else
  ref/bin/pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
fi
ref/bin/pip install transformers==4.57.3
mkdir -p qwen
revision=c1899de289a04d12100db370d81485cdf75e47ca
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fLsS --retry 3 "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$revision/$file" -o "qwen/$file"
done
echo 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  qwen/model.safetensors' | shasum -a 256 -c -
ref/bin/python ../tests/qwen/reference.py qwen
sh ../tests/qwen/run.sh
ref/bin/python ../tests/qwen/reference.py
```

The last command checks every logit within 0.001 absolute error, exact greedy
IDs from the validation logits and every timed token sequence. Reuse the
fixture by repeating the final two commands.

## Batched throughput on Metal

Pass `--batch` to decode 32 independent sequences with the same prompt
length. This mode uses 32 × 32 SIMD-group matrix tiles to reuse the
same f16 weights across requests. Activations and accumulators stay in
f32. Each sequence has separate KV cache rows, logits, reduction
candidates and token IDs. The default remains a single sequence on
Metal or CUDA.

From `target` after the setup above, run the following commands. Allow
about 1.2 GiB more disk space for the batch reference and validation
logits. The final command runs the same prompts one at a time for a
throughput comparison.

```sh
ref/bin/python ../tests/qwen/reference.py --batch qwen
./decode --batch
ref/bin/python ../tests/qwen/reference.py --batch
ref/bin/python -B ../tests/qwen/sequential.py ./decode
```

The fixture contains 32 different five-token prompts. Files prefixed
with `batch-` use position-major order, with all 32 sequences contiguous
at each step. The decoder downloads one token per sequence at each
step. Timed decode covers the final 31 steps, or 992 tokens. Sequential
throughput uses the sum of decode times across all prompts. Both modes
exclude model loading, compilation, tokenization and prompt processing
from decode throughput.

For projections with up to 3,072 output rows, four SIMD groups split
each tile along its inner dimension. The kernel writes four partial
sums into a reusable 1.5 MiB buffer. A second dispatch combines them
and adds the residual where needed. The vocabulary projection has
enough independent tiles to run without splitting.

### Apple M1 Pro batch results

| Same 32 prompts | Aggregate tokens/s | Tokens/s per active sequence | First token (ms) |
| --- | ---: | ---: | ---: |
| Sequential | 109.20 | 109.20 | — |
| Batch of 32 (`9dca29e`) | 904.21 | 28.26 | 156.88 |
| Batch of 32 with split-K | 1,326.96 | 41.47 | 100.09 |

The batch results are medians of nine warm runs per build, interleaved
with Metal API validation disabled. The sequential script reports the
median of three complete passes. Split-K raised aggregate throughput by
**46.8%** over the initial batch implementation and **12.15×** over
sequential execution. Individual requests have higher latency in a batch.

All 1,024 greedy IDs matched CPU Transformers in every run. The maximum
absolute error across 155,582,464 logits was 0.000149, within the 0.001
threshold. Splitting changes the summation order.

## Apple M1 Pro single-stream results

Vector loads and fused rotation and residual operations improved median
single-stream decoding by **16.2%** and decreased time to first token
by **16.6%**. Each decode step now takes 229 dispatches, down from 369.

| Build | First token (ms) | Decode (tokens/s) | Vocabulary GEMV (ms) |
| --- | ---: | ---: | ---: |
| Baseline (`19a8c8a`) | 44.67 | 93.97 | 1.675 |
| Vectorized and fused | 37.27 | 109.23 | 1.619 |

These are medians of six warm runs per build on the same Mac. Run the
baseline, the optimized binary twice, then the baseline again with Metal
API validation disabled. Each invocation saves the logits, then times
three runs with resident weights. The host clock includes command encoding,
submission and completion. Each vocabulary GEMV trial averages 100 dispatches.

Vectorization changes the reduction order. All 32 tokens matched CPU
Transformers in every run. Across 4,861,952 logits, the maximum absolute
error was 0.00005532 and the mean was 0.00000318.

## Tesla T4 results from the original CUDA runner

These measurements predate the shared host API. Driver 580.196.07, one GPU.
All 32 tokens matched in every run. Across 4,861,952 logits the maximum
absolute error was 0.0000248 and the mean was 0.00000268. The first pass downloads full logits for validation and
warms up the model. The following runs reuse resident weights and overwrite
the live cache prefix from position zero.

| Warm run | First token (ms) | Decode (tokens/s) | Vocabulary GEMV (ms) |
| --- | ---: | ---: | ---: |
| 1 | 29.03 | 131.11 | 1.296 |
| 2 | 29.25 | 132.68 | 1.301 |
| 3 | 29.34 | 132.48 | 1.297 |

Time to first token includes sequential prompt processing through the first
token download. It excludes loading, kernel compilation and tokenization.
Decode measures the remaining 31 steps. Each timed step downloads one
four-byte token ID. This counts explicit buffer transfers and excludes
kernel arguments and driver traffic. A separate event benchmark averages
100 launches per trial for the 151,936 × 1,024 vocabulary matrix.

GPU 0 memory sampled every 20 ms with `nvidia-smi` peaked at 1,259 MiB
from a 1 MiB baseline. Sampling covers the whole device and can miss short
peaks. Use an idle GPU 0 for comparable results.
