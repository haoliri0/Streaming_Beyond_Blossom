# Streaming Beyond Blossom

Streaming decoders for the rotated surface code, accompanying *Practical Streaming Decoding of Surface Codes on a Single CPU*. The code processes successive syndrome blocks from one trajectory and returns the logical correction at readout. It builds on the [Beyond Blossom matching engine](https://github.com/Edgarrrrrr/beyond-blossom).

- **Exact fusion** retains blossom state or fuses time-parallel subproblems to recover a minimum-weight matching on the quantized graph.
- **Sliding window** commits corrections using a finite lookahead. This can change the matching weight or logical prediction. A supplied test trajectory exercises that difference.
- **Full graph** solves the complete trajectory with the same underlying matching engine and supplies the reference.
- **Feedback replay** connects a syndrome producer, streaming decoder and result receiver on a shared clock.

## Build and test

The release targets Linux x86-64 with AVX2, a C++20 compiler with OpenMP, CMake 3.24–3.31 and Python 3.11 or newer. GCC 13 was used for verification. The initial configuration downloads checksum-verified source archives for [Beyond Blossom](https://github.com/Edgarrrrrr/beyond-blossom/tree/0b6768e315f54e61cfd8d6e8a205cc68542eef1f) and [Stim](https://github.com/quantumlib/Stim/tree/1320ad7eac7de34d2e9c70daa44fbc6d84174450). For an offline build, point `SBB_BB_SOURCE` and `SBB_STIM_SOURCE` at previously unpacked copies of those revisions using CMake's `-D` options.

~~~sh
git clone https://github.com/haoliri0/Streaming_Beyond_Blossom.git
cd Streaming_Beyond_Blossom
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
~~~

The included fixtures require no Python packages. The tests check integer weights and logical predictions for 17 short trajectories and one 10,000-round trajectory from the paper's low-noise failure set. Two integration tests also check packet delivery and receiver timestamps. The concurrent tests need distinct physical cores. [Test inputs and expected outputs](tests/README.md)

## Decode a trajectory

~~~sh
python3 tools/replay.py full-graph tests/data/d5-r13 > build/full.csv
python3 tools/replay.py exact-sync tests/data/d5-r13 > build/fusion.csv
python3 tools/replay.py window-sync tests/data/d5-r13 > build/window.csv
python3 ingress/run.py exact tests/data/d5-r13 --out build/feedback-demo
~~~

Each CSV row gives the logical prediction and the integer matching weight for a complete trajectory. The streaming tools also record timing. The wrapper selects physical CPUs from the caller's Linux affinity mask. Use `--cpus` with an ordered comma-separated list to reproduce a particular placement. On compatible machines it selects the paper's AVX-512VL grid kernel.

| Paper measurement | Replay engine | Physical decoder cores | Configuration |
|---|---|---:|---|
| Single-core throughput | `exact-sync`, `window-sync` | 1 | Synchronous fusion or window |
| Six-core throughput | `exact-temporal-v4` | 6 | Two CSS coordinators and four leaf workers, six rounds of overlap at the paper distances |
| Six-core throughput | `window-temporal` | 6 | One coordinator, five workers, four windows per group |
| Paired logical accuracy | `full-graph` | 1 | Uncut reference |
| Paired logical accuracy | `exact-temporal-v3` | 8 | Two CSS coordinators and six leaf workers, three rounds of overlap |
| Paired logical accuracy | `window-async-css` | 2 | One physical core per CSS component |
| External feedback | `ingress/run.py exact` or `window` | 2 | Two additional physical cores, one each for the producer and receiver |

The released targets compile from the algorithm sources. Some paper throughput runs used host-specific profile-guided optimization. Measure wall time on the target machine when comparing speeds.

## Timing

For unpaced streaming, divide the batch wall time `stream_ns` by the number of trajectories and rounds. The CSV repeats this counter on every row of a batch. For a synchronous decoder, `last_ns` measures the final block call and result access. For a temporal decoder, `final_packet_ns` runs from the last block submission through completion and result access, including outstanding work. Its `finish_ns` counter starts after the last submission returns. The full-graph reference reports the elapsed solve time in `ns` per trajectory.

Use `--paced` for an in-process 1 MHz input stream. For end-to-end feedback, the separate receiver measures the interval from the scheduled final round to receipt of the complete result. The feedback driver writes the underlying timestamps, the final call duration, and a summary. [Feedback replay and packet schedules](ingress/README.md)

## Generate new inputs

The paper used Stim's `surface_code:rotated_memory_x` circuit with equal depolarization, reset-flip and measurement-flip rates. Each trajectory measures both CSS syndromes and ends in a logical X readout. The example below generates a paired sample at distance 15 and physical error rate 0.1%. The sampled observable flips in `truth.txt` serve as an offline accuracy check.

~~~sh
python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/sample.py input/d15 --distance 15 --rounds 10000 --p .001 --shots 64 --seed 35071
.venv/bin/python tools/graph.py --distance 15 --rounds 10000 --p .001 --output input/d15/graph.bin
python3 tools/replay.py exact-temporal-v3 input/d15 > build/exact-v3.csv
python3 tools/replay.py window-async-css input/d15 > build/window-async.csv
~~~

## License

Apache License 2.0. Attribution for the adapted matching code and dependencies is in [NOTICE](NOTICE), the [exact kernel notes](exact/NOTICE.md) and the [window kernel notes](window/NOTICE.md).
