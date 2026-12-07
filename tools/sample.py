"""Save deterministic paired sparse syndromes and held-out observable flips."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import stim

from graph import circuit


def generate(directory, d, rounds, p, shots, seed):
    if shots < 1:
        raise ValueError("shots must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    c = circuit(d, rounds, p)
    sampler = c.compile_detector_sampler(seed=seed)
    truth = []
    with (directory / "shots.bin").open("wb") as out:
        for start in range(0, shots, 32):
            packed, obs = sampler.sample(min(32, shots - start), bit_packed=True,
                                         separate_observables=True)
            for row, flip in zip(packed, obs):
                ids = np.flatnonzero(np.unpackbits(row, bitorder="little")).astype("<u4")
                out.write(struct.pack("<I", len(ids)))
                out.write(ids.tobytes())
                truth.append(int(flip[0]))
    (directory / "truth.txt").write_text("".join(f"{b}\n" for b in truth))
    metadata = dict(distance=d, rounds=rounds, p=p, shots=shots, seed=seed,
                    detectors=c.num_detectors, stim=stim.__version__, numpy=np.__version__,
                    model="rotated_memory_x, four noise knobs p, Stim circuit detector sampler batch=32")
    for name in ("truth.txt", "shots.bin"):
        with (directory / name).open("rb") as f:
            metadata[name] = hashlib.file_digest(f, "sha256").hexdigest()
    (directory / "sample.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path)
    a.add_argument("--distance", type=int, required=True)
    a.add_argument("--rounds", type=int, default=10000)
    a.add_argument("--p", type=float, default=.001)
    a.add_argument("--shots", type=int, default=64)
    a.add_argument("--seed", type=int, default=261126)
    o = a.parse_args()
    generate(o.directory, o.distance, o.rounds, o.p, o.shots, o.seed)
