# Paced feedback replay

The Figure 4 experiment uses a syndrome producer, a two-core decoder and a result collector on one Linux host. With a 1,000 ns round period the producer starts a new 10,000-round trajectory every 10 ms on the same absolute schedule. The decoder receives each block after its last scheduled round. The collector records receipt of the complete weight, logical frame and window flag.

From the repository root, build the default CMake targets and run:

```sh
python3 ingress/run.py exact tests/data/d5-r13 --out build/ingress-exact-demo
python3 ingress/run.py window tests/data/d5-r13 --out build/ingress-window-demo
```

Each command selects four distinct physical cores from the allowed affinity mask. Use `--cpus P,R,D,W` to set the producer, receiver and two decoder cores explicitly. Choose an empty output directory for each run. The native drivers use Linux task affinity, memfd, UNIX sockets and seccomp. Standard CTest includes both demonstrations on hosts with at least four available physical cores.

The default transport uses two bounded, single-producer/single-consumer shared-memory rings with 16 slots each. The producer passes only graph geometry and arrived syndrome data to the decoder. After setup the decoder's threads are denied new file opens. The graph and data files use the format described in the root README. A custom input requires a paired CSV with `shot,events,pred,weight,flag`. Use the full-graph reference for fusion or a reference sliding-window replay for the window. Select it with `--reference path/to/reference.csv`.

`paired.csv` contains checked outputs and host monotonic timestamps for every trajectory. Its `feedback_ns` column is the time from the scheduled final round to receipt of the result. Its `final_service_ns` column measures only the last decoder call. Backlog from preceding trajectories contributes to the first quantity. `summary.json` reports the mean and nearest-rank P99 across this invocation. The short demonstration checks ordering and decoder output. The reported latencies depend on the input, hardware, build and system load.

The default packet contains up to `d` rounds. The final packet includes the data-qubit readout. The fusion driver also supports the paper's alternative terminal schedule:

```sh
python3 ingress/run.py exact tests/data/d13-r10000 --bulk 8 --tail 3 \
  --out build/ingress-short-tail
```

For 10,000 rounds this sends an initial 5-round packet, 1,249 packets of 8 rounds and a final 3-round packet. The standard sliding window uses its distance-sized cadence. Use `--transport socket` or `--transport socket-poll` for the alternative UNIX-socket transports.
