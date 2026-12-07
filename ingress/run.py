"""Replay a paced stream with a separate producer, decoder and result receiver."""
import argparse
from contextlib import ExitStack
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def physical_cpus():
    """Pick one allowed logical CPU per physical (package, core) pair."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topology / part).read_text().strip()
                    for part in ("physical_package_id", "core_id"))
        cores.setdefault(key, cpu)
    return list(cores.values())


def validate_cpus(value):
    if value is None:
        cpus = physical_cpus()[:4]
    else:
        cpus = list(map(int, value.split(",")))
    if len(cpus) != 4 or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Select four allowed physical CPUs (producer, receiver, decoder, decoder).")
    tags = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        tags.add(tuple((path / key).read_text() for key in ("physical_package_id", "core_id")))
    if len(tags) != 4:
        raise ValueError("Each role needs a distinct physical core.")
    return cpus


def geometry(path, bulk, tail):
    """Read layer counts and bound the largest possible detector packet."""
    with path.open("rb") as reader:
        magic, distance, rounds, templates, _ = struct.unpack("<8siiid", reader.read(28))
        if magic.rstrip(b"\0") != b"SBBGR01" or distance < 2 or rounds < 1 or templates < 1:
            raise ValueError("Invalid graph header.")
        sizes = []
        for _ in range(templates):
            nodes, edges = struct.unpack("<ii", reader.read(8))
            if nodes < 0 or edges < 0:
                raise ValueError("Invalid graph template.")
            sizes.append(nodes)
            reader.seek(8 * nodes + 16 * edges, 1)
        layers = struct.unpack(f"<{rounds + 1}i", reader.read(4 * (rounds + 1)))
    if any(index < 0 or index >= templates for index in layers):
        raise ValueError("Invalid graph layer index.")
    bulk = bulk or distance
    if bulk < 2 or not 0 <= tail <= rounds:
        raise ValueError("Bulk length must be at least two; tail length must fit the trajectory.")
    if tail:
        before = rounds - tail
        cuts = list(range(before % bulk or bulk, before + 1, bulk)) + [rounds]
    else:
        cuts = list(range(bulk, rounds, bulk)) + [rounds]
    offsets = [0]
    for index in layers:
        offsets.append(offsets[-1] + sizes[index])
    previous = maximum = 0
    for end in cuts:
        stop = offsets[end + int(end == rounds)]
        maximum = max(maximum, stop - previous)
        previous = stop
    return distance, rounds, 40 + 4 * maximum


def ring(stack, name, capacity, payload):
    fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    stack.callback(os.close, fd)
    stride = ((8 + payload + 63) // 64) * 64
    os.ftruncate(fd, 128 + capacity * stride)
    fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033),
                getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4)
                | getattr(fcntl, "F_SEAL_SEAL", 1))
    return fd


def launch(args, cpus, rounds, payload, count, out, environment):
    children = {}
    with ExitStack() as resources, ExitStack() as channels:
        isolated = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        graph = isolated / "geometry.bin"
        shutil.copyfile(args.data / "graph.bin", graph)
        tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        send_result, receive_result = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        for endpoint in (tx, rx, send_result, receive_result):
            channels.enter_context(endpoint)
        inputs, outputs = {}, {}
        if args.transport == "ring":
            inputs["SBB_LIVE_DATA_RING_FD"] = ring(channels, "syndromes", args.ring_slots, payload)
            outputs["SBB_LIVE_RESULT_RING_FD"] = ring(channels, "results", args.ring_slots, 128)

        def start(role, name, affinity, argv, fds, shared):
            stdout = resources.enter_context((out / f"{role}.csv").open("w"))
            stderr = resources.enter_context((out / f"{role}.log").open("w"))
            binary = args.binary_dir.resolve() / f"ingress-{name}"
            cmd = ["taskset", "-c", ",".join(map(str, affinity)), str(binary), *map(str, argv)]
            env = dict(environment, **{k: str(v) for k, v in shared.items()})
            children[role] = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, cwd=isolated,
                env=env, pass_fds=(*fds, *shared.values()))

        try:
            start("collector", "collector", cpus[1:2], [receive_result.fileno(), count],
                  [receive_result.fileno()], outputs)
            start("consumer", args.method, cpus[2:], [graph, rx.fileno(), send_result.fileno(),
                  out / "consumer_first.csv"], [rx.fileno(), send_result.fileno()], inputs | outputs)
            start("producer", "producer", cpus[:1], [graph, args.data / "shots.bin", count,
                  tx.fileno(), args.period_ns, out / "producer_first.csv"], [tx.fileno()], inputs)
            channels.close()
            deadline = time.monotonic() + (args.timeout or max(60, 30 + 10 * count * rounds * args.period_ns / 1e9))
            while True:
                status = {role: child.poll() for role, child in children.items()}
                for role, code in status.items():
                    if code not in (0, None):
                        raise RuntimeError(f"{role} exited with {code}: {(out / (role + '.log')).read_text().strip()}")
                if all(code == 0 for code in status.values()):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("Paced replay timed out.")
                time.sleep(0.02)
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.kill()
                child.wait()


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def compare(out, reference):
    producer, decoder, receiver = (read_csv(out / f"{role}.csv") for role in ("producer", "consumer", "collector"))
    if not len(producer) == len(decoder) == len(receiver) == len(reference):
        raise ValueError("A process returned an incomplete stream.")
    clocks = ("planned_end_ns", "final_send_start_ns", "final_received_ns", "final_push_start_ns",
              "final_push_end_ns", "result_send_start_ns", "result_received_ns")
    rows = []
    for index, (sent, pushed, received, expected) in enumerate(zip(producer, decoder, receiver, reference)):
        if any(int(row["shot"]) != index for row in (sent, pushed, received, expected)):
            raise ValueError(f"Out-of-order result for trajectory {index}.")
        ticks = [int(received[k]) for k in clocks]
        if sorted(ticks) != ticks or any(sent[k] != received[k] for k in clocks[:2]):
            raise ValueError(f"Inconsistent cross-process clocks for trajectory {index}.")
        for field in ("events", "weight", "pred", "flag"):
            if received[field] != expected[field]:
                raise ValueError(f"Trajectory {index}: {field}={received[field]}, expected {expected[field]}.")
        rows.append(dict(sent, **(pushed | received),
                         feedback_ns=ticks[-1] - ticks[0], final_service_ns=ticks[4] - ticks[3]))
    with (out / "paired.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return [row["feedback_ns"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("exact", "window"))
    parser.add_argument("data", type=Path, help="Directory containing graph.bin, shots.bin and a reference CSV")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/bin")
    parser.add_argument("--reference", type=Path, help="CSV with shot, events, pred, weight and flag columns")
    parser.add_argument("--shots", type=int, help="Leading trajectories to replay; defaults to all reference rows")
    parser.add_argument("--cpus", help="Four physical CPUs: producer, collector, decoder coordinator, worker")
    parser.add_argument("--period-ns", type=int, default=1000)
    parser.add_argument("--transport", choices=("ring", "socket", "socket-poll"), default="ring")
    parser.add_argument("--ring-slots", type=int, default=16)
    parser.add_argument("--bulk", type=int, default=0, help="Exact fusion bulk length; zero uses code distance")
    parser.add_argument("--tail", type=int, default=0, help="Reserve this many final rounds for exact fusion")
    parser.add_argument("--timeout", type=float, help="Override the automatically scaled wall-time limit (seconds)")
    args = parser.parse_args()
    if args.period_ns < 1 or not 2 <= args.ring_slots <= 65536 or (args.timeout is not None and args.timeout <= 0):
        parser.error("Invalid round period, ring capacity or timeout.")
    if args.method == "window" and (args.bulk or args.tail):
        parser.error("The window uses distance-sized input blocks.")
    args.data = args.data.resolve()
    distance, rounds, payload = geometry(args.data / "graph.bin", args.bulk, args.tail)
    reference_path = args.reference or args.data / ("full.csv" if args.method == "exact" else "window.csv")
    reference = read_csv(reference_path)
    count = len(reference) if args.shots is None else args.shots
    if not 1 <= count <= len(reference):
        parser.error("Shot count must fit the reference CSV.")
    cpus = validate_cpus(args.cpus)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Choose a new or empty output directory.")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SBB_LIVE_")}
    env.update(SBB_LIVE_TRANSPORT=args.transport, SBB_LIVE_RING_SLOTS=str(args.ring_slots),
               SBB_LIVE_BULK=str(args.bulk), SBB_LIVE_TAIL=str(args.tail), OMP_NUM_THREADS="1")
    if args.method == "window":
        env.update(window_environment())
    launch(args, cpus, rounds, payload, count, out, env)
    feedback = sorted(compare(out, reference[:count]))
    summary = dict(method=args.method, transport=args.transport, distance=distance, rounds=rounds,
                   period_ns=args.period_ns, shots=count, cpus=cpus, bulk=args.bulk, tail=args.tail,
                   mean_feedback_ns=statistics.fmean(feedback),
                   p99_feedback_ns=feedback[math.ceil(.99 * count) - 1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def window_environment():
    settings = json.loads((ROOT / "window/settings.json").read_text())
    defaults = settings["common"] | settings["window-sync"]
    defaults.pop("SBB_WINDOW_SIMD", None)  # Select the host implementation unless explicitly requested.
    return {key: os.environ.get(key, value) for key, value in defaults.items()}


if __name__ == "__main__":
    main()
