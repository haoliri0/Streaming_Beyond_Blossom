#pragma once
#include "fast_exact.h"
#include <utility>
#include <vector>

namespace sbb {
// One coordinating caller plus N persistent same-shot leaf workers. Copy the
// arriving events, submit each block in order, then finish before reading the
// final frame. Poll lets an arrival loop publish already-solved prefixes while
// it waits for more measurements. The configured FIFO depth bounds outstanding leaves per worker.
class PipelinedExactDecoder {
    struct Impl;
    std::unique_ptr<Impl> p_;

public:
    using Frame = std::pair<int, int64_t>;
    PipelinedExactDecoder(const Graph&, std::span<const int> worker_cpus, int overlap_rounds = 0);
    ~PipelinedExactDecoder();
    void reset();
    void submit(std::span<const uint32_t>, bool final);
    void poll();
    // Sleep until either the oldest leaf completes or the absolute monotonic
    // deadline expires. Enable FAST_EXACT_PARK_COORD to publish wakeups.
    void idle_until(int64_t monotonic_ns);
    void finish();
    Frame frame(size_t k) const;
    size_t ready() const;
    void trace_frames(bool enabled);
    int64_t frame_time_ns(size_t k) const;
    int prediction() const;
    int64_t weight() const;
    FastExactDecoder::Stats stats() const;
};
} // namespace sbb
