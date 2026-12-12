# Regression fixtures

The [build instructions](../README.md#build-and-replay) check seven decoders against recorded CSVs, two paced two-core replays and two producer-to-collector paths. Parallel cases skip when too few physical cores are available.

| Stim rotated X memory | What the test covers |
|---|---|
| [d5-r13](data/d5-r13/), 17 shots at 0.3% | Shot 16 gives the same logical prediction with different weights for full graph (462910800) and sliding window (479076928). |
| [d13-r10000](data/d13-r10000/), one shot at 0.1% | A known logical failure with 29,989 detection events. All methods predict 1 with weight 389070436148. The simulated bit is 0. |

Each `sample.json` records input provenance and hashes. The decoders consume the graph and length-prefixed detector IDs. Tests compare their outputs with `full.csv` or `window.csv`. The feedback tests also check timestamp order and exact fusion's short final packet.
