#pragma once

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "graph.h"
#include "beyond_blossom/structured/driver/mwpm_decoding.h"
#include "beyond_blossom/driver/mwpm_decoding.h"

namespace sbb {
namespace bb = beyond_blossom;

// One uncut solve for each of the disconnected X and Z components, exactly
// as in BB's serial structured decoder. All edges use the one global scale.
class FullDecoder {
    struct Address {
        uint32_t component, index;
    };
    std::vector<Address> address_;
    std::array<std::unique_ptr<bb::structured::Mwpm>, 2> solvers_;
    std::array<std::vector<uint64_t>, 2> seeds_;

public:
    explicit FullDecoder(const Graph& g) {
        std::array<bb::StaticGridSpec, 2> specs;
        for (auto& spec : specs) {
            spec.distance = g.distance;
            spec.rounds = g.rounds;
            spec.rotated = true;
        }
        address_.reserve(g.offset(g.rounds + 1));
        for (int t = 0; t <= g.rounds; ++t) {
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                auto [x, y] = g.xy(u);
                uint32_t component = ((x + y) / 2) & 1;
                auto& coords = specs[component].coordinates;
                address_.push_back({component, uint32_t(coords.size())});
                coords.push_back({x, y, t});
            }
        }

        // Stage one component at a time. Omit the empty implied-weight arrays
        // used exclusively for correlated reweighting. All hot paths below
        // (grid construction, predecode, flooding, blossom) are upstream BB.
        for (size_t component = 0; component < solvers_.size(); ++component) {
            if (specs[component].coordinates.empty())
                continue; // A one-round X memory can contain only X detectors.
            bb::structured::MatchingGraph matching(specs[component].coordinates.size(), 1, g.scale);
            for (int t = 0; t <= g.rounds; ++t)
                g.for_layer(t, [&](Edge e) {
                    auto a = address_[e.u];
                    if (a.component != component) return;
                    auto& u = matching.nodes[a.index];
                    if (e.v == -1) {
                        // Upstream's static-grid builder expects physical boundary first.
                        u.neighbors.insert(u.neighbors.begin(), nullptr);
                        u.neighbor_weights.insert(u.neighbor_weights.begin(), e.w);
                        u.neighbor_observables.insert(u.neighbor_observables.begin(), e.obs);
                    } else {
                        auto b = address_[e.v];
                        if (b.component != component)
                            throw std::invalid_argument("Edge connects distinct CSS components");
                        auto& v = matching.nodes[b.index];
                        u.neighbors.push_back(&v);
                        u.neighbor_weights.push_back(e.w);
                        u.neighbor_observables.push_back(e.obs);
                        v.neighbors.push_back(&u);
                        v.neighbor_weights.push_back(e.w);
                        v.neighbor_observables.push_back(e.obs);
                    }
                });
            matching.configure_grid(specs[component]);
            solvers_[component] =
                std::make_unique<bb::structured::Mwpm>(bb::structured::GraphFlooder(std::move(matching)));
            solvers_[component]->configure_predecode(true);
        }
    }

    std::pair<uint64_t, int64_t> decode(const std::vector<uint32_t>& events) {
        for (auto& seeds : seeds_)
            seeds.clear();
        for (auto u : events) {
            auto [c, i] = address_.at(u);
            seeds_[c].push_back(i);
        }
        bb::MatchingResult result;
        for (size_t c = 0; c < solvers_.size(); ++c)
            if (solvers_[c])
                result += bb::structured::decode_detection_events_for_up_to_64_observables(*solvers_[c],
                                                                                           seeds_[c], false);
        return {result.obs_mask, result.weight};
    }
};

// Independent full solve with BB's arbitrary-graph backend; useful as an oracle
// for non-degenerate cases and for checking the objective on degenerate cases.
class GenericFullDecoder {
    bb::Mwpm solver_;
    std::vector<uint64_t> seeds_;

    static bb::Mwpm build(const Graph& g) {
        bb::MatchingGraph graph(g.offset(g.rounds + 1), 1, g.scale);
        const std::array<std::vector<size_t>, 2> labels{{{}, {0}}};
        for (int t = 0; t <= g.rounds; ++t)
            g.for_layer(t, [&](Edge e) {
                if (e.v == -1)
                    graph.add_boundary_edge(e.u, e.w, labels[e.obs]);
                else
                    graph.add_edge(e.u, e.v, e.w, labels[e.obs]);
            });
        return bb::Mwpm(bb::GraphFlooder(std::move(graph)));
    }

public:
    explicit GenericFullDecoder(const Graph& g) : solver_(build(g)) {}
    std::pair<uint64_t, int64_t> decode(const std::vector<uint32_t>& events) {
        seeds_.assign(events.begin(), events.end());
        auto result = bb::decode_detection_events_for_up_to_64_observables(solver_, seeds_, false);
        return {result.obs_mask, result.weight};
    }
};

} // namespace sbb
