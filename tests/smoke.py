"""Check decoder outputs on shared, independently recorded inputs."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from replay import DEFAULT_CORES
from runtime import physical_cpus, settings_for

DATA = Path(__file__).resolve().parent / "data"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def decode(binary, data, cpus, paced):
    name = binary.name
    expected = rows(data / ("window.csv" if name.startswith("window") else "full.csv"))
    selected = cpus[:2 if paced else DEFAULT_CORES[name]]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SBB_", "FAST_EXACT_"))}
    if name == "window-temporal":
        # The native verification mode checks every commit against the
        # sequential window reference, including the committed edge set.
        options = settings_for(name)
        options.pop("SBB_WINDOW_SIMD", None)
        env.update(options)
        workers = ":".join(map(str, selected[1:]))
        cmd = ["taskset", "-c", str(selected[0]), binary, data, str(len(expected)), workers, "0", "4", "-4", "verify"]
    else:
        cmd = [sys.executable, ROOT / "tools/replay.py", name, data,
               "--bin-dir", binary.parent, "--cpus", ",".join(map(str, selected))]
        if paced:
            cmd.append("--paced")
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, check=True)
    actual = list(csv.DictReader(result.stdout.splitlines()))
    check_results(name, data, actual, expected, paced)


def check_results(name, data, actual, expected, paced):
    if len(actual) != len(expected):
        raise AssertionError(f"{name}: got {len(actual)} trajectories, expected {len(expected)}")
    fields = ["shot", "weight", "pred"]
    if name.startswith("window") or name in ("full-graph", "exact-sync"):
        fields.append("flag")
    if name in ("full-graph", "exact-sync", "window-sync", "window-async-css"):
        fields.append("events")
    if paced:
        meta = json.loads((data / "sample.json").read_text())
        blocks = (meta["rounds"] + meta["distance"] - 1) // meta["distance"]
    for got, want in zip(actual, expected, strict=True):
        label = f"{name}/{data.name}/shot {want['shot']}"
        for key in fields:
            if got[key] != want[key]:
                raise AssertionError(f"{label}: {key}={got[key]}, expected {want[key]}")
        if "temporal" in name:
            if not 0 <= int(got["finish_ns"]) <= int(got["final_packet_ns"]):
                raise AssertionError(f"{label}: invalid final-packet interval")
        elif name != "full-graph":
            if int(got["last_ns"]) < 0:
                raise AssertionError(f"{label}: negative final-call duration")
            # The final call cannot start before its scheduled arrival.
            if paced and (int(got["services"]) != blocks or int(got["tail_ns"]) < int(got["last_ns"])):
                raise AssertionError(f"{label}: invalid paced final packet")


def ingress(method, binary_dir):
    data = DATA / "d5-r13"
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "replay"
        cmd = [sys.executable, ROOT / "ingress/run.py", method, data, "--binary-dir", binary_dir, "--out", out]
        subprocess.run(cmd, check=True)
        result = rows(out / "paired.csv")
        if len(result) != len(rows(data / "full.csv")) or any(int(r["blocks"]) != 3 for r in result):
            raise AssertionError("Incomplete default 5+5+3 round schedule.")
        if method == "exact":
            out = Path(directory) / "alternate"
            subprocess.run([*cmd[:-1], out, "--bulk", "4", "--tail", "3", "--shots", "2"], check=True)
            ends = [int(r["end"]) for r in rows(out / "consumer_first.csv")]
            if ends != [2, 6, 10, 13]:
                raise AssertionError(f"Expected 2+4+4+3 round packets, got endpoints {ends}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=(*DEFAULT_CORES, "ingress-exact", "ingress-window"))
    parser.add_argument("binary_dir", type=Path)
    parser.add_argument("--paced", action="store_true", help="Test two-core synchronous replay")
    args = parser.parse_args()
    if args.paced and args.engine not in ("exact-sync", "window-sync"):
        parser.error("Paced smoke tests require a synchronous decoder.")
    cpus = physical_cpus()
    required = 2 if args.paced else {
        "exact-temporal-v3": 4, "exact-temporal-v4": 4, "ingress-exact": 4, "ingress-window": 4,
        "window-async-css": 2, "window-temporal": 2,
    }.get(args.engine, 1)
    if len(cpus) < required:
        print(f"{args.engine} needs {required} available physical cores, found {len(cpus)}")
        return 77
    binary_dir = args.binary_dir.resolve()
    if args.engine.startswith("ingress-"):
        ingress(args.engine.removeprefix("ingress-"), binary_dir)
    else:
        for case in ("d5-r13", "d13-r10000"):
            decode(binary_dir / args.engine, DATA / case, cpus, args.paced)
    print(f"Verified {args.engine}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
