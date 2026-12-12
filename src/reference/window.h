#pragma once

#include "graph.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sbb {

// Each push supplies one new block of d rounds (the last can be shorter).
// Events use global Stim detector IDs. The last block includes the terminal
// measurement layer at t=rounds. Topology is shared across independent shots.
class WindowDecoder {
public:
    explicit WindowDecoder(const Graph& graph);
    ~WindowDecoder();
    void reset();
    void push(std::span<const uint32_t> events, bool final, std::vector<Edge>* committed_trace = nullptr);
    int64_t weight() const;
    int prediction() const;

    // Optional postselection diagnostic. A selected correction component
    // connected the commit region to the artificial far-time boundary.
    bool flagged() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace sbb
