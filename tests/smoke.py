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
sys.path.insert(0, str(ROOT / "ingress"))
from run import physical_cpus

DATA = Path(__file__).resolve().parent / "data"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def decode(binary, data, cpus, n, d):
    name = binary.name
    affinity = cpus[:1]
    options = {}
    if name == "full-graph":
        args = [data, n]
    elif name == "exact-sync":
        args = ["epoch-exact", data, n, "--unpaced"]
    elif name.startswith("exact-temporal"):
        version = name.rsplit("-", 1)[-1]
        options = json.loads((ROOT / "exact" / version / "environment.json").read_text())
        options.pop("FAST_EXACT_GRID_SIMD", None)
        # A coordinator and at least one leaf worker for each CSS component.
        limit = min(len(cpus), 8 if version == "v3" else 6)
        split = limit // 2
        worker_list = ",".join(map(str, cpus[1:split])) + ":" + str(cpus[split]) + ":" + ",".join(map(str, cpus[split + 1:limit]))
        overlap = min(d, 3 if version == "v3" else 6)
        args = [data, n, worker_list, 0, overlap]
    else:
        settings = json.loads((ROOT / "window/settings.json").read_text())
        options = settings["common"] | settings[name]
        options.pop("SBB_WINDOW_SIMD", None)
        if name == "window-temporal":
            workers = ":".join(map(str, cpus[1:6]))
            args = [data, n, workers, 0, 4, -4, "verify"]
        else:
            if name == "window-async-css":
                affinity = cpus[:2]
            args = ["pgo-window", data, n, "--unpaced"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SBB_", "FAST_EXACT_"))}
    env.update(OMP_NUM_THREADS="1")
    env.update(options)
    result = subprocess.run(["taskset", "-c", ",".join(map(str, affinity)), binary, *map(str, args)],
                            env=env, stdout=subprocess.PIPE, text=True, check=True)
    actual = list(csv.DictReader(result.stdout.splitlines()))
    expected = rows(data / ("window.csv" if name.startswith("window") else "full.csv"))
    if len(actual) != n:
        raise AssertionError(f"{name}: got {len(actual)} trajectories, expected {n}")
    fields = ["shot", "weight", "pred"]
    if name.startswith("window"):
        fields.append("flag")
    if name in ("full-graph", "exact-sync", "window-sync", "window-async-css"):
        fields.append("events")
    for got, want in zip(actual, expected):
        if name in ("exact-temporal-v3", "exact-temporal-v4", "window-temporal"):
            if not 0 <= int(got["finish_ns"]) <= int(got["final_packet_ns"]):
                raise AssertionError(f"{name}/{data.name}/shot {want['shot']}: invalid final-packet interval.")
        elif name in ("exact-sync", "window-sync", "window-async-css"):
            if int(got["last_ns"]) < 0:
                raise AssertionError(f"{name}/{data.name}/shot {want['shot']}: negative final-call duration.")
        for key in fields:
            if got[key] != want[key]:
                raise AssertionError(f"{name}/{data.name}/shot {want['shot']}: {key}={got[key]}, expected {want[key]}")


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
    parser.add_argument("engine", choices=("full-graph", "exact-sync", "exact-temporal-v3", "exact-temporal-v4",
                        "window-sync", "window-temporal", "window-async-css", "ingress-exact", "ingress-window"))
    parser.add_argument("binary_dir", type=Path)
    args = parser.parse_args()
    cpus = physical_cpus()
    required = {"exact-temporal-v3": 4, "exact-temporal-v4": 4, "ingress-exact": 4, "ingress-window": 4,
                "window-async-css": 2, "window-temporal": 2}.get(args.engine, 1)
    if len(cpus) < required:
        print(f"{args.engine} needs {required} available physical cores, found {len(cpus)}")
        return 77
    binary_dir = args.binary_dir.resolve()
    if args.engine.startswith("ingress-"):
        ingress(args.engine.removeprefix("ingress-"), binary_dir)
    else:
        for case, d in (("d5-r13", 5), ("d13-r10000", 13)):
            data = DATA / case
            decode(binary_dir / args.engine, data, cpus, len(rows(data / "full.csv")), d)
    print(f"Verified {args.engine}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
