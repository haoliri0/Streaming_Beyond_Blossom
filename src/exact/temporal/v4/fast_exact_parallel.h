#pragma once

#include "fast_exact.h"

namespace sbb {
// Both lanes decode DIFFERENT connected components of the SAME trajectory and
// rendezvous after every arriving block. Worker CPU -1 leaves affinity to OS.
class ParallelFastExactDecoder {
    struct Impl;
    std::unique_ptr<Impl> p_;

public:
    explicit ParallelFastExactDecoder(const Graph& graph, int worker_cpu = -1);
    ~ParallelFastExactDecoder();
    void reset();
    void push(std::span<const uint32_t>, bool);
    void release_shot();
    int prediction() const;
    int64_t weight() const;
    FastExactDecoder::Stats stats() const;
};
} // namespace sbb

#include "fast_exact_pipeline.h"
namespace sbb {
class CssPipelinedExactDecoder {
    struct Impl;
    std::unique_ptr<Impl> p_;

public:
    CssPipelinedExactDecoder(const Graph&, std::span<const int> first_workers, int second_coordinator,
                             std::span<const int> second_workers, int overlap_rounds);
    ~CssPipelinedExactDecoder();
    void reset();
    void submit(std::span<const uint32_t>, bool);
    void poll();
    void idle_until(int64_t monotonic_ns);
    void finish();
    PipelinedExactDecoder::Frame frame(size_t k) const;
    size_t ready() const;
    void trace_frames(bool enabled);
    int64_t frame_time_ns(size_t k) const;
    int prediction() const;
    int64_t weight() const;
    FastExactDecoder::Stats stats() const;
};
} // namespace sbb
