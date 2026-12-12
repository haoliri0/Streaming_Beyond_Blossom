#pragma once

#include <graph.h>
#include <memory>
#include <span>

namespace sbb {
// Each push ingests one d-round block, with terminal readout in the final block.
// worker_cpu enables concurrent X/Z solves on one additional pinned CPU.
// Pin the calling thread externally when benchmarking.
class FastWindowDecoder {
public:
    explicit FastWindowDecoder(const Graph&, int worker_cpu = -1);
    FastWindowDecoder(const Graph&, const std::vector<int>& worker_cpus);
    ~FastWindowDecoder();
    uint64_t shard_attempts() const;
    uint64_t shard_retries() const;
    uint64_t reuse_attempts() const;
    uint64_t reuse_fallbacks() const;
    uint64_t reuse_saved() const;
    void reset();
    void push(std::span<const uint32_t> events, bool final, std::vector<Edge>* trace = nullptr);
    // Additional final-window measurements may arrive while earlier d-round
    // blocks are being processed. stop is the exclusive detector time.
    void advance_final_carry();
    void advance_final_window(std::span<const uint32_t> events, int stop);
    // stop is the exclusive detector time for the real measured prefix.
    void prepare_final_prefix(std::span<const uint32_t> events, int stop);
    void finish_final_suffix(std::span<const uint32_t> events, std::vector<Edge>* trace = nullptr);
    int64_t weight() const;
    int prediction() const;
    bool flagged() const;

private:
    friend struct WindowCursor;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace sbb
