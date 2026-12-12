#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include "graph.h"

namespace sbb {
class FastExactDecoder {
    struct Impl;
    std::unique_ptr<Impl> p_;

public:
    struct Stats {
        struct Events {
            uint64_t flood_ns = 0, clean_ns = 0;
            std::array<uint64_t, 6> count{}, time_ns{};
            void add(const Events& other) {
                flood_ns += other.flood_ns;
                clean_ns += other.clean_ns;
                for (size_t i = 0; i < count.size(); ++i) {
                    count[i] += other.count[i];
                    time_ns[i] += other.time_ns[i];
                }
            }
        };
        Events leaf_events, repair_events;
        uint64_t repair_predecode_ns = 0, repair_timeline_ns = 0, repair_extract_ns = 0;
        uint64_t analytical = 0, bb_solves = 0, merges = 0, touched = 0, layers_expanded = 0, reopened = 0,
                 max_cluster = 0;
        uint64_t input_ns = 0, initial_ns = 0, batch_ns = 0, ingest_ns = 0, repair_ns = 0;
        uint64_t plan_builds = 0, plan_ns = 0, materializations = 0;
        uint64_t predecode_ns = 0, timeline_ns = 0, extraction_ns = 0;
        uint64_t retired = 0, replayed_blocks = 0, max_retained_clusters = 0, raw_log_bytes = 0;
        uint64_t replay_ns = 0, release_ns = 0, sleeping = 0, awakened = 0;
        uint64_t native_leaves = 0, sparse_leaves = 0, witness_queries = 0, witness_hits = 0;
        uint64_t permanent_checkpoints = 0, permanently_sealed = 0, checkpoint_ns = 0, peak_raw_log_bytes = 0;
    };
    explicit FastExactDecoder(const Graph&);
    ~FastExactDecoder();
    void reset();
    void push(std::span<const uint32_t> events, bool final);
    void release_shot();
    int prediction() const;
    int64_t weight() const;
    Stats stats() const;
};
} // namespace sbb
