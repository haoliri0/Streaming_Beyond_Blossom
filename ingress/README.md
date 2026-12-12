# Feedback replay

A producer, a two-core decoder and a collector use four physical cores on one Linux host. The default 1 MHz clock starts each 10,000-round trajectory every 10 ms, even if the previous result is pending.

Run from the repository root after [building](../README.md#build-and-replay). Each run needs a new or empty output directory.

```sh
python3 ingress/run.py exact tests/data/d5-r13 --out build/feedback-exact
python3 ingress/run.py window tests/data/d5-r13 --out build/feedback-window
python3 ingress/run.py exact tests/data/d13-r10000 --bulk 8 --tail 3 --out build/short-tail
```

- `--cpus P,R,D,W` assigns the producer, receiver and decoder pair.
- Default packets carry up to `d` rounds. The final packet includes data readout. The short-tail example sends 5 rounds, 1,249 packets of 8, then 3 rounds. Only exact fusion accepts a custom schedule.
- The default transport uses two 16-slot shared-memory rings. Alternatives are `--transport socket` and `--transport socket-poll`. The drivers use Linux affinity, memfd, UNIX sockets and seccomp.
- For new data, use `--reference file.csv` with `shot,events,pred,weight,flag` from `full-graph` for fusion or `window-sync` for the window.

In `paired.csv`, `feedback_ns` runs from the scheduled final round until the collector has the complete result. It includes backlog and transfer time. `final_service_ns` covers only the last decoder call and result extraction. `summary.json` reports mean and nearest-rank P99 feedback.
