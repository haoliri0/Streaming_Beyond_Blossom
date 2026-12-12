#pragma once
#include "graph.h"
#include "beyond_blossom/structured/predecode/one_hop_predecoder.h"
#include "beyond_blossom/unstructured/flooder/graph.h"
#include <memory>
#include <span>

namespace sbb::lazy {
// Use BB's stencil-specialized one-hop kernel on representable leaves.
// Only its feasible dual and tight matches enter the generic fusion engine.
class StructuredLeafPredecoder {
    using Matching = beyond_blossom::structured::MatchingGraph;
    using Pre = beyond_blossom::structured::OneHopPredecoder;
    using NativeSeed = beyond_blossom::structured::PredecodeSeed;
    struct Address {
        uint32_t side, cell;
    };
    struct Lane {
        std::unique_ptr<Matching> graph;
        Pre pre;
        std::vector<uint64_t> events;
        std::vector<uint32_t> source;
    };
    std::array<Lane, 2> lanes_;
    std::vector<Address> address_;

public:
    static constexpr auto UNMATCHED = NativeSeed::UNMATCHED, BOUNDARY = NativeSeed::BOUNDARY;
    static constexpr bool skipped = false;
    struct Seed {
        uint32_t mate, radius;
        uint64_t match_observables;
    };
    std::vector<Seed> seeds;
    bool available = false;
    bool configure(const Graph& model, int start, int end, const beyond_blossom::MatchingGraph& leaf) {
        if (model.distance % 2 == 0 || model.distance > 61) return false;
        std::array<beyond_blossom::StaticGridSpec, 2> specs;

        for (auto& spec : specs) {
            spec.distance = model.distance;
            spec.rounds = end - start;
            spec.rotated = true;
        }
        for (int t = start; t < end; ++t)
            for (int id = model.offset(t); id < model.offset(t + 1); ++id) {
                auto [x, y] = model.xy(id);
                if (x < 0 || y < 0 || (x & 1) || (y & 1)) return false;
                const uint32_t side = ((x + y) / 2) & 1;
                auto& coords = specs[side].coordinates;
                address_.push_back({side, uint32_t(coords.size())});
                coords.push_back({x, y, t - start});
            }
        for (int c = 0; c < 2; ++c) {
            auto size = specs[c].coordinates.size();
            if (size) lanes_[c].graph = std::make_unique<Matching>(size, 64, model.scale);
        }
        for (uint32_t i = 0; i < leaf.nodes.size(); ++i) {
            const auto& in = leaf.nodes[i];
            auto a = address_[i];
            auto& matching = *lanes_[a.side].graph;
            auto& out = matching.nodes[a.cell];
            for (size_t j = 0; j < in.neighbors.size(); ++j) {
                beyond_blossom::structured::MatchingGraphConstructionNode* other = nullptr;
                if (auto* n = in.neighbors[j]) {
                    auto v = address_[n - leaf.nodes.data()];
                    if (v.side != a.side) return false;
                    other = &matching.nodes[v.cell];
                }
                out.neighbors.push_back(other);
                out.neighbor_weights.push_back(in.neighbor_weights[j]);
                out.neighbor_observables.push_back(in.neighbor_observables[j]);
            }
        }
        try {
            for (int c = 0; c < 2; ++c)
                if (lanes_[c].graph) lanes_[c].graph->configure_grid(specs[c]);
        } catch (const std::invalid_argument&) {
            // The input graph is also supported by the general flat kernel.
            return false;
        }
        available = true;
        return true;
    }
    const auto& run(std::span<const uint32_t> input, uint32_t base) {
        for (auto& lane : lanes_) {
            lane.events.clear();
            lane.source.clear();
        }
        seeds.resize(input.size());
        for (uint32_t i = 0; i < input.size(); ++i) {
            auto a = address_[input[i] - base];
            auto& lane = lanes_[a.side];
            lane.events.push_back(a.cell);
            lane.source.push_back(i);
        }
        for (auto& lane : lanes_) {
            if (!lane.graph) continue;
            lane.pre.prepare(*lane.graph, lane.events, {});
            lane.pre.run(lane.graph->node(0).grid_component);
            auto storage = lane.pre.seed_view.storage;
            for (uint32_t i = 0; i < storage.size(); ++i) {
                const auto& s = storage[i];
                const uint32_t mate = s.mate >= BOUNDARY ? s.mate : lane.source[s.mate];
                const auto mask = s.mate == UNMATCHED ? 0 : s.grid->observables[s.cell][s.match_slot];
                seeds[lane.source[i]] = {mate, s.radius, mask};
            }
        }
        return *this;
    }
};
} // namespace sbb::lazy
