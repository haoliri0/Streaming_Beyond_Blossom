#pragma once
#include "beyond_blossom/unstructured/predecode/one_hop_predecoder.h"
#include "beyond_blossom/unstructured/flooder/graph.h"
#include "flat_plan.h"
#include "structured_leaf.h"
#include <memory>
#include <span>

namespace sbb::lazy {
// Only the one-hop predecoder uses this reusable leaf. All unresolved roots
// and future augmentations use the original shared global flooder.
struct LeafPlan {
    beyond_blossom::MatchingGraph graph;
    beyond_blossom::OneHopPredecoder pre;
    FlatLeafPredecoder flat;
    StructuredLeafPredecoder structured;
    std::vector<uint64_t> local_ids;
    explicit LeafPlan(int size) : graph(size, 1) {}
    const auto& run(std::span<const uint32_t> events, uint32_t base) {
        local_ids.clear();
        for (auto u : events)
            local_ids.push_back(u - base);
        pre.prepare(graph, local_ids, {});
        pre.run();
        return pre;
    }
};
} // namespace sbb::lazy
