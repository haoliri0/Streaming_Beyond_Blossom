# Streaming Beyond Blossom

CPU decoders for the rotated surface code, accompanying *Practical Streaming Decoding of Surface Codes on a Single CPU*. The [paper-v1 release](https://github.com/haoliri0/Streaming_Beyond_Blossom/tree/paper-v1) preserves the original experiment sources.

**Exact fusion** joins adjacent time blocks to recover a minimum-weight matching on the quantized graph. **Sliding window** commits a block after finite lookahead and can give a different weight or logical prediction. **Full graph** solves the entire trajectory with the same [Beyond Blossom](https://github.com/Edgarrrrrr/beyond-blossom) matching engine.

## Build and replay

Use Linux x86-64 with AVX2, a C++20 compiler with OpenMP, CMake 3.24–3.31 and Python 3.11+. The [test inputs](tests/README.md) need no Python packages.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure

python3 tools/replay.py full-graph tests/data/d5-r13 > build/full.csv
python3 tools/replay.py exact-sync tests/data/d5-r13 > build/fusion.csv
python3 tools/replay.py window-sync tests/data/d5-r13 > build/window.csv
```

CMake downloads checksum-verified [Beyond Blossom and Stim sources](cmake/Dependencies.cmake). For an offline build, pass `-DSBB_BB_SOURCE=/path/to/beyond-blossom -DSBB_STIM_SOURCE=/path/to/Stim` with those revisions.

## Choose a decoder

| Paper experiment | Engine | Default physical cores |
|---|---|---:|
| Full-graph reference | `full-graph` | 1 |
| Synchronous throughput | `exact-sync`, `window-sync` | 1 each |
| Parallel throughput | `exact-temporal-v4`, `window-temporal` | 6 each |
| Paired accuracy | `exact-temporal-v3` | 8 |
| Paired accuracy | `window-async-css` | 2 |

Use `--cpus 0,1` to place a synchronous decoder on two distinct physical cores. Otherwise the launcher selects cores from the process affinity mask. The [runtime presets](config/) match the paper. Some published throughput runs also used host-specific profile-guided optimization.

Each CSV row gives one trajectory's logical flip (`pred`) and integer matching weight (`weight`). For streaming throughput, divide **one** batch `stream_ns` value by shots × rounds. The value repeats on each row. Full graph reports `ns` per shot.

Streaming replays with `--paced` follow a 1 MHz clock. `last_ns` measures a synchronous final call. Temporal `final_packet_ns` runs from the start of the last submission through result access, including outstanding work. Its `finish_ns` starts when that submission returns. To measure delivery to a separate process, run the [feedback experiment](ingress/README.md).

## Generate inputs

Stim's rotated X memory measures both X and Z checks and ends in a logical X readout. Use the same distance, round count and error probability for the sampler and graph.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt
.venv/bin/python tools/sample.py input/d15 --distance 15 --rounds 10000 --p .001 --shots 64 --seed 35071
.venv/bin/python tools/graph.py --distance 15 --rounds 10000 --p .001 --output input/d15/graph.bin
python3 tools/replay.py exact-temporal-v3 input/d15 > build/exact-v3.csv
python3 tools/replay.py window-async-css input/d15 > build/window-async.csv
```

The decoder reads `graph.bin` and `shots.bin`. Compare predictions with `truth.txt` offline.

## Source

[Exact fusion](src/exact/) · [Sliding window](src/window/) · [References](src/reference/) · [Shared graph and replay](src/common/) · [Native kernels](src/native/) · [Feedback](ingress/)

[Apache 2.0](LICENSE) · [Attribution and modifications](NOTICE)
