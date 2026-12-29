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

On Metal, one kernel projects query, key and value rows. A second computes
the gate and up projections and applies SwiGLU before writing the result.
Token selection reduces 151,936 scores to 512 candidate IDs in a reusable
2 KiB buffer, then picks the highest score, resolving ties by lowest token
ID. This reduces dispatches per decode step from 480 to 369. CUDA keeps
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

## Apple M1 Pro results

Median decode throughput rose **25.2%** and time to first token fell
**13.6%**. The baseline and optimized decoder produced byte-identical
logits and token sequences on this fixture. All 32 tokens matched CPU
Transformers in every run. Across 4,861,952 logits, the maximum absolute
error was 0.00005055 and the mean was 0.00000355.

| Build | First token (ms) | Decode (tokens/s) | Vocabulary GEMV (ms) |
| --- | ---: | ---: | ---: |
| Baseline (`e797129`) | 51.53 | 75.16 | 1.673 |
| Dispatch changes only (`107a5c0`) | 50.76 | 75.95 | 1.667 |
| Dispatch and Metal kernels | 44.54 | 94.13 | 1.669 |

Values are medians of nine warm runs per build on the same Mac, with
Metal API validation disabled. The build order rotated over three rounds,
with each binary run once per round. Each invocation saves the logits,
then times three runs with resident weights. The host clock includes
command encoding, submission and completion. Each vocabulary GEMV trial
averages 100 dispatches.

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
