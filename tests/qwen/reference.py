"""Prepare a fixed Qwen3-0.6B inference fixture or check a Blood run."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The capital of France is"
COUNTRIES = """
France Spain Germany Italy Japan China Russia Portugal
Greece Norway Finland Denmark Sweden England Canada Mexico
Brazil India Egypt Peru Chile Poland Ireland Austria
Australia Belgium Argentina Colombia Turkey Switzerland Iceland Thailand
""".split()
STEPS = 32
VOCAB = 151936


@torch.inference_mode()
def prepare(path, batch):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    prompts = [f"The capital of {country} is" for country in COUNTRIES] if batch else [PROMPT]
    ids = tokenizer(prompts, return_tensors="pt").input_ids
    assert ids.shape == (len(prompts), 5)
    assert len(torch.unique(ids, dim=0)) == len(prompts)
    # Position-major order keeps all token IDs for one step contiguous.
    prefix = "batch-" if batch else ""
    np.savetxt(prefix + "prompt.txt", ids.numpy().T.reshape(-1), fmt="%d")
    # Keep RMS scales in f32. All matrices and embeddings are row-major f16.
    with open("weights.bin", "wb") as out:
        def write(module):
            weight = module.weight
            data = weight.half() if weight.ndim == 2 else weight
            data.numpy().tofile(out)

        write(model.model.embed_tokens)
        for layer in model.model.layers:
            attn = layer.self_attn
            for module in (
                layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj,
                attn.q_norm, attn.k_norm, attn.o_proj, layer.post_attention_layernorm,
                layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj,
            ):
                write(module)
        write(model.model.norm)
        positions = torch.arange(64).float()[:, None]
        angles = positions * model.model.rotary_emb.inv_freq
        torch.cat((angles.cos(), angles.sin()), dim=1).numpy().tofile(out)

    cache = None
    tokens = []
    with open(prefix + "reference.bin", "wb") as out:
        for _ in range(STEPS):
            result = model(ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            logits = result.logits[:, -1]
            logits.numpy().tofile(out)
            ids = logits.argmax(dim=-1, keepdim=True)
            tokens.append(ids[0].item())
    print("First reference:", tokenizer.decode(tokens))


def check(batch):
    prefix = "batch-" if batch else ""
    count = len(COUNTRIES) if batch else 1
    shape = (STEPS, count, VOCAB)
    expected = np.memmap(prefix + "reference.bin", dtype="<f4", mode="r").reshape(shape)
    actual = np.memmap(prefix + "logits.bin", dtype="<f4", mode="r").reshape(shape)
    # Bound temporary memory to one step, even for the 32-prompt fixture.
    maximum = total = 0.0
    for step, (got, want) in enumerate(zip(actual, expected)):
        diff = np.abs(got - want)
        maximum = max(maximum, diff.max())
        total += diff.sum(dtype=np.float64)
        np.testing.assert_array_equal(got.argmax(axis=1), want.argmax(axis=1))
        np.testing.assert_allclose(got, want, atol=0.001, rtol=0, equal_nan=False,
                                   err_msg=f"step {step}")
    print("Logits:", actual.size, "max abs:", maximum, "mean abs:", total / actual.size)
    ids = expected.argmax(axis=2)
    for run in range(1, 4):
        timed = np.fromfile(f"{prefix}tokens-{run}.bin", dtype="<u4").reshape(STEPS, count)
        np.testing.assert_array_equal(timed, ids)
    print(f"Matched all {ids.size} greedy tokens in all runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true", help="use 32 independent prompts")
    parser.add_argument("model", nargs="?", type=Path, help="prepare a fixture from local weights")
    args = parser.parse_args()
    if args.model:
        prepare(args.model, args.batch)
    else:
        check(args.batch)
