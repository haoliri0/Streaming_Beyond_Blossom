"""Generate compact quantized graph templates for Stim rotated X memories."""

import argparse
from collections import defaultdict
from math import floor, log
from pathlib import Path
from struct import pack

import stim


def circuit(distance, rounds, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=distance, rounds=rounds,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        after_reset_flip_probability=p, before_measure_flip_probability=p,
    )


def shorten(model):
    """Keep the real head and tail of the long DEM and four periods of its bulk."""
    short = stim.DetectorErrorModel()
    missing = 0
    period = 0
    for ins in model:
        if isinstance(ins, stim.DemRepeatBlock) and ins.repeat_count > 4:
            if missing:
                raise ValueError("Expected only one periodic bulk in a memory circuit")
            body = ins.body_copy()
            period = sum(int(op.args_copy()[2]) for op in body
                         if op.type == "shift_detectors" and len(op.args_copy()) >= 3)
            if period <= 0:
                raise ValueError("Missing time shift in repeating DEM")
            missing = (ins.repeat_count - 4) * period
            short += body * 4
        else:
            short.append(ins)
    return short, missing, period


def extract_templates(model, rounds, retain_first_observable=False):
    # BB splits at DEM separators, then XOR-merges independent parallel
    # mechanisms. Keep their first observable label, just as its UserGraph does.
    coord = model.get_detector_coordinates()
    layers = [[] for _ in range(rounds + 1)]
    times = []
    for u in range(model.num_detectors):
        x, y, t = coord[u]
        if not all(value.is_integer() for value in (x, y, t)):
            raise ValueError("Non-integral detector coordinate")
        times.append(int(t))
        layers[int(t)].append((int(x), int(y)))
    if not all(layers) or times != sorted(times):
        raise ValueError("Detector IDs must be contiguous in time order")
    offsets = [0]
    for layer in layers:
        offsets.append(offsets[-1] + len(layer))

    errors = {}
    for op in model.flattened():
        if op.type != "error":
            continue
        p, = op.args_copy()
        for group in op.target_groups():
            nodes = sorted(t.val for t in group if t.is_relative_detector_id())
            obs = sum(1 << t.val for t in group if t.is_logical_observable_id())
            if not nodes:
                continue
            if len(nodes) > 2 or obs > 1:
                raise ValueError("Expected a graphlike DEM with one observable")
            u = nodes[0]
            v = nodes[1] if len(nodes) == 2 else -1
            if v >= 0 and times[v] - times[u] > 1:
                raise ValueError("Nonlocal detector time edge")
            prior, original_obs = errors.get((u, v), (0, obs))
            if original_obs != obs and not retain_first_observable:
                raise ValueError("Ambiguous observable on parallel edges")
            errors[u, v] = (prior * (1 - p) + p * (1 - prior), original_obs)

    llrs = {key: (log((1 - p) / p), obs) for key, (p, obs) in errors.items()}
    maximum = max(w for w, _ in llrs.values())
    if min(w for w, _ in llrs.values()) <= 0:
        raise ValueError("Expected positive log odds")
    # BB::NUM_DISTINCT_WEIGHTS = 2^24, physical weights are rounded to even integers.
    half_scale = ((1 << 24) - 1) / maximum
    rows = defaultdict(list)
    for (u, v), (w, obs) in llrs.items():
        t = times[u]
        base = offsets[t]
        rows[t].append((u - base, v - base if v >= 0 else -1,
                        2 * floor(w * half_scale + 0.5), obs))
    return [(tuple(xy), tuple(sorted(rows[t]))) for t, xy in enumerate(layers)], 2 * half_scale


def write_graph(distance, rounds, p, output):
    if distance < 2 or rounds < 1 or not 0 < p < 0.5:
        raise ValueError("Expected d>=2, T>=1 and 0<p<0.5")
    model = circuit(distance, rounds, p).detector_error_model(decompose_errors=True)
    compact, missing, period = shorten(model)
    # Distance two can give a single endpoint pair different logical labels.
    # BB's INDEPENDENT merge retains the first label while combining the odds.
    layers, scale = extract_templates(compact, rounds - missing,retain_first_observable=distance==2)
    unique = {}
    sequence = [unique.setdefault(layer, len(unique)) for layer in layers]
    if missing:
        # Four retained periods ensure both interfaces to the repeated body
        # survive. Validate the stationary templates around the expansion site.
        k = len(sequence) // 2
        bulk = sequence[k:k + period]
        if bulk != sequence[k-period:k] or bulk != sequence[k+period:k+2*period]:
            raise ValueError("DEM bulk does not have the expected temporal period")
        sequence[k:k] = bulk * (missing // period)
    count = sum(len(xy) * sequence.count(i) for (xy, _), i in unique.items())
    if count != model.num_detectors or len(sequence) != rounds + 1:
        raise ValueError("Template detector count differs from the full circuit")
    with Path(output).open("wb") as f:
        f.write(pack("<8siiid", b"SBBGR01", distance, rounds, len(unique), scale))
        for xy, edges in unique:
            f.write(pack("<ii", len(xy), len(edges)))
            for x, y in xy:
                f.write(pack("<ii", x, y))
            for edge in edges:
                f.write(pack("<iiii", *edge))
        f.write(pack(f"<{len(sequence)}i", *sequence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--p", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_graph(args.distance, args.rounds, args.p, args.output)
