#pragma once
#include "css_partition.h"

namespace sbb {
// The same layer sequence gives the same CSS index map relative to its block.
// Tables stay in the per-worker cache even across a long measurement stream.
class CssBlockRouter {
    struct Block {
        uint32_t base = 0;
        std::array<int, 2> part_base{};
        const std::vector<uint32_t>* map = nullptr;
    };
    std::map<std::vector<int>, std::vector<uint32_t>> tables_;
    std::vector<Block> blocks_;
    uint32_t entry(const Block& b, uint32_t id) const { return b.map->at(id - b.base); }

public:
    void configure(const Graph& g, const CssPartition& partition, const std::vector<int>& ends) {
        int start = 0;
        for (int stop : ends) {
            int next = stop + int(stop == g.rounds);
            std::vector<int> key;
            for (int t = start; t < next; ++t)
                key.push_back(g.layer_type(t));
            auto [it, fresh] = tables_.try_emplace(std::move(key));
            if (fresh) {
                auto& map = it->second;
                map.reserve(g.offset(next) - g.offset(start));
                std::array<uint32_t, 2> counts{};
                for (int id = g.offset(start); id < g.offset(next); ++id) {
                    auto xy = g.xy(id);
                    int c = ((xy[0] + xy[1]) / 2) & 1;
                    map.push_back((counts[c]++ << 1) | c);
                }
            }
            blocks_.push_back({uint32_t(g.offset(start)),
                               {partition.component(0).offset(start), partition.component(1).offset(start)},
                               &it->second});
            start = stop;
        }
    }
    void split(int k, std::span<const uint32_t> input, std::array<std::vector<uint32_t>, 2>& out) const {
        const auto& b = blocks_.at(k);
        out[0].clear();
        out[1].clear();
        for (auto u : input) {
            const auto a = entry(b, u);
            const auto c = a & 1;
            out[c].push_back(b.part_base[c] + (a >> 1));
        }
    }
    void select(int k, int c, std::span<const uint32_t> input, std::vector<uint32_t>& out) const {
        const auto& b = blocks_.at(k);
        out.clear();
        for (auto u : input) {
            const auto a = entry(b, u);
            if (int(a & 1) == c) out.push_back(b.part_base[c] + (a >> 1));
        }
    }
};
} // namespace sbb
