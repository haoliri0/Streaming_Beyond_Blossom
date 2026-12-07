# Exact fusion source provenance

The synchronous kernel is the epoch-backed, rolling-seam implementation used in the single-core throughput and two-core feedback measurements. The temporal V3 snapshot was used in the paired accuracy experiment. Temporal V4 was used with profile-guided optimization for the six-core throughput measurements. V3 and V4 share byte-identical source files under `temporal/`. Their individual directories contain the implementations and distance registries that differ. The two environment files record the corresponding experimental runtime settings.

The native matching code is built from Beyond Blossom commit `0b6768e315f54e61cfd8d6e8a205cc68542eef1f`. Beyond Blossom acknowledges the PyMatching contributors, including Oscar Higgott and Craig Gidney. The original attribution and Apache-2.0 notices are retained in files derived from their work.

The streaming modifications to the native matching code are:

- `sync/region_include/` and `sync/lazy_flooder.cc` adapt blossom-region storage and allow the synchronous decoder to expose boundaries as syndrome arrives.
- The `registry/` directories provide native structured-grid and predecoding kernels for the temporal extents requested by the streaming algorithms.
- `temporal/overlay/` implements shared structured topology, read-mostly dictionaries and queue support. `temporal/witness_graph_flooder.cc` and `temporal/fast_exact_paged_flooder.cc` provide the structured witness and paged repair implementations.

All remaining native matching translation units come from the pinned upstream dependency. See the root license and third-party notices.
