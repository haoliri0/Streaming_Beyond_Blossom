"""Run one source-built decoder on sparse Stim trajectories using a paper configuration."""
import argparse
import json
import os
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
# The defaults correspond to the throughput or accuracy experiment using each engine.
DEFAULT_CORES = {
    "full-graph": 1, "exact-sync": 1, "window-sync": 1,
    "exact-temporal-v3": 8, "exact-temporal-v4": 6,
    "window-async-css": 2, "window-temporal": 6,
}


def cpu_topology():
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical[cpu] = tuple(int((topo / field).read_text()) for field in ("physical_package_id", "core_id"))
    return physical


def choose_cpus(engine, requested):
    topology = cpu_topology()
    if requested is None:
        representatives = {}
        for cpu, core in topology.items():
            representatives.setdefault(core, cpu)
        cpus = list(representatives.values())[:DEFAULT_CORES[engine]]
        if len(cpus) < DEFAULT_CORES[engine]:
            raise ValueError(f"{engine} defaults to {DEFAULT_CORES[engine]} physical cores; use --cpus to choose a smaller supported layout")
    else:
        cpus = [int(item) for item in requested.split(",")]
    if not set(cpus) <= topology.keys() or len({topology[cpu] for cpu in cpus}) != len(cpus):
        raise ValueError("choose distinct physical cores in the process affinity mask")
    n = len(cpus)
    if engine in ("exact-sync", "window-sync") and n not in (1, 2):
        raise ValueError("synchronous decoders use one or two cores")
    if engine == "full-graph" and n != 1:
        raise ValueError("the full-graph reference uses one core")
    if engine == "window-async-css" and n != 2:
        raise ValueError("the asynchronous CSS window uses two cores")
    if engine.startswith("exact-temporal") and n < 4:
        raise ValueError("the CSS temporal layout needs at least four cores")
    if engine == "window-temporal" and n < 2:
        raise ValueError("the temporal window needs a coordinator and at least one worker")
    return cpus


def grid_simd(cpus):
    flags = {}
    for record in Path("/proc/cpuinfo").read_text().split("\n\n"):
        fields = dict((k.strip(), v.strip()) for line in record.splitlines()
                      if ":" in line for k, v in [line.split(":", 1)])
        if "processor" in fields:
            flags[int(fields["processor"])] = set(fields.get("flags", "").split())
    shared = set.intersection(*(flags.get(cpu, set()) for cpu in cpus))
    if {"avx2", "avx512f", "avx512vl"} <= shared:
        return "avx512vl"
    return "avx2" if "avx2" in shared else "scalar"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=DEFAULT_CORES)
    p.add_argument("data", type=Path)
    p.add_argument("--bin-dir", type=Path, default=ROOT / "build/bin")
    p.add_argument("--shots", type=int, help="defaults to the shot count in sample.json")
    p.add_argument("--cpus", help="ordered comma-separated Linux CPU IDs, one per physical core")
    p.add_argument("--paced", action="store_true", help="deliver one syndrome round per microsecond")
    args = p.parse_args()
    try:
        engine = args.engine
        cpus = choose_cpus(engine, args.cpus)
        data = args.data.resolve()
        with (data / "graph.bin").open("rb") as graph:
            magic, distance, rounds = struct.unpack("<8sii", graph.read(16))
        if magic[:7] != b"SBBGR01" or min(distance, rounds) < 1 or not (data / "shots.bin").is_file():
            raise ValueError("expected a graph template and sparse shots")
        meta = data / "sample.json"
        available = json.loads(meta.read_text())["shots"] if meta.is_file() else None
        count = args.shots if args.shots is not None else available
        if count is None or not 0 < count < 2**31 or (available is not None and count > available):
            raise ValueError("provide a positive --shots within the input size")
        if engine == "full-graph" and args.paced:
            raise ValueError("paced replay requires a streaming decoder")
        simd = grid_simd(cpus)
        period = "1000" if args.paced else "0"
        pace = "--paced" if args.paced else "--unpaced"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("FAST_EXACT_", "SBB_WINDOW_", "SBB_CSS_"))}
        env["OMP_NUM_THREADS"] = "1"
        argv = [str(data), str(count)]
        if engine.startswith("window-"):
            settings = json.loads((ROOT / "window/settings.json").read_text())
            env.update(settings["common"] | settings[engine])
            env["SBB_WINDOW_SIMD"] = simd
        if engine == "exact-sync":
            tag = "epoch-exact" if len(cpus) == 1 else "css-epoch-exact"
            argv = [tag, *argv, pace]
        elif engine in ("window-sync", "window-async-css"):
            argv = ["pgo-window", *argv, pace]
        elif engine == "window-temporal":
            workers = ":".join(str(c) for c in cpus[1:])
            argv += [workers, period, "4", str(-min(4, distance))]
        elif engine.startswith("exact-temporal"):
            if simd == "scalar":
                raise ValueError("the temporal fusion kernels require an AVX2-capable CPU")
            version = engine.rsplit("-", 1)[1]
            env.update(json.loads((ROOT / "exact" / version / "environment.json").read_text()))
            env["FAST_EXACT_GRID_SIMD"] = simd
            mid = len(cpus) // 2
            workers = ":".join((",".join(map(str, cpus[1:mid])), str(cpus[mid]),
                                ",".join(map(str, cpus[mid + 1:]))))
            argv += [workers, period, str(min(distance, 3 if version == "v3" else 6))]
        exe = (args.bin_dir / engine).resolve()
        if not exe.is_file():
            raise ValueError(f"build the {engine} target first (expected {exe})")
        # Worker threads select their own CPUs after the coordinator starts.
        os.sched_setaffinity(0, {cpus[0]} if "temporal" in engine else set(cpus))
        os.execve(exe, [str(exe), *argv], env)
    except (OSError, ValueError, KeyError, struct.error) as e:
        p.exit(1, f"{p.prog}: {e}\n")


if __name__ == "__main__":
    main()
