"""Measure the 32 batch prompts one at a time with the single-stream decoder."""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from reference import COUNTRIES, STEPS, VOCAB


def measure(binary):
    count = len(COUNTRIES)
    prompts = np.loadtxt("batch-prompt.txt", dtype=np.uint32).reshape(-1, count)
    reference = np.memmap("batch-reference.bin", dtype="<f4", mode="r").reshape(STEPS, count, VOCAB)
    seconds = np.zeros(3)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "weights.bin").symlink_to(Path("weights.bin").resolve())
        for i, ids in enumerate(prompts.T):
            np.savetxt(work / "prompt.txt", ids, fmt="%d")
            result = subprocess.run([binary.resolve()], cwd=work, text=True,
                                    stderr=subprocess.PIPE, check=True)
            rates = re.findall(r"decode ([0-9.]+) tokens/s", result.stderr)
            if len(rates) != len(seconds):
                raise ValueError(f"Expected three single-stream timings, got {result.stderr}")
            logits = np.fromfile(work / "logits.bin", dtype="<f4").reshape(STEPS, VOCAB)
            np.testing.assert_allclose(logits, reference[:, i], atol=0.001, rtol=0, equal_nan=False)
            expected = reference[:, i].argmax(axis=1)
            np.testing.assert_array_equal(logits.argmax(axis=1), expected)
            for run, rate in enumerate(rates):
                output = np.fromfile(work / f"tokens-{run + 1}.bin", dtype="<u4")
                np.testing.assert_array_equal(output, expected)
                seconds[run] += (STEPS - 1) / float(rate)
    rates = count * (STEPS - 1) / seconds
    print(f"{count} sequential requests, median {np.median(rates):.2f} tokens/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="single-stream decoder executable")
    measure(parser.parse_args().binary)
