# Known-answer tests

Run `ctest --test-dir build --output-on-failure` after building. Seven replay targets each decode the two fixtures below. The tests compare shot order, integer correction weight and logical frame, as well as the flag and event count when provided by the driver. They test the six streaming builds separately against their respective recorded outputs. The two additional tests feed individual packets through the producer, decoder and receiver and validate absolute-clock ordering. Exact fusion also exercises a short final packet. Parallel cases report a CTest skip when the process affinity mask supplies fewer than the required physical cores.

| Fixture | Inputs and recorded outputs |
| --- | --- |
| `d5-r13` | 17 trajectories of a distance-5 rotated X memory at 0.3% circuit noise. The first 16 are the original shared-memory demonstration (seed 81261127). Trajectory 16 is shot 5380 of 16,384 samples at seed 81261128. It exercises the difference between window and global correction weights: 479076928 versus 462910800, with the same logical prediction. The two CSVs are recorded independently with the original full-graph and sliding-window references. |
| `d13-r10000` | The first recorded distance-13 logical failure in the paper's low-noise cohort. After 10,000 rounds at 0.1% circuit noise the input has 29,989 detection events. All three methods predicted 1 with weight 389070436148; the simulated bit was 0. The graph and sparse record hashes identify the trajectory independently of its original shard. |

Each directory contains a compact graph, length-prefixed sparse detector IDs and the Stim logical truth. Only the tests read the expected CSVs. The native decoders read the graph and syndrome data. The published `graph.bin` and `shots.bin` remove any dependence on the sampler, CPU instruction set or random seed implementation when running these tests.

All detector records were generated using Stim's rotated surface-code circuit and four equal circuit noise probabilities. The larger case is drawn from the archived failure-sector data for *Practical Streaming Decoding of Surface Codes on a Single CPU* (cohort `d13`, shard `d13-b0000`, original shot 7471, replay shot 0).
