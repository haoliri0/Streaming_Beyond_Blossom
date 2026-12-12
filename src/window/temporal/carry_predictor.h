#pragma once
#include "graph.h"
#include "beyond_blossom/driver/backend_user_graph.h"
#include <map>
#include <memory>
#include <span>
#ifdef SBB_WINDOW_PIPE_LOCAL_CARRY
#include "local_carry.h"
#endif

namespace sbb {
// The short auxiliary solve supplies a guess. Only an exact comparison with the
// preceding committed output authorizes using any proposed window correction.
class WindowCarryPredictor {
    using Decoder = beyond_blossom::structured::ComponentDecoder;
    struct Slot {
        Decoder* decoder = nullptr;
        int lo = 0, cut = 0, hi = 0;
    };
    std::map<std::vector<int>, std::unique_ptr<Decoder>> kernels_;
    std::vector<Slot> schedule_;
    std::vector<uint64_t> syndrome_;
    std::vector<int64_t> edges_;
    std::vector<uint32_t> proposed_;
#ifdef SBB_WINDOW_PIPE_LOCAL_CARRY
    int mode_ = 0;
    std::vector<LocalCarryMatching*> local_schedule_;
    std::map<std::vector<int>, std::unique_ptr<LocalCarryMatching>> local_geometry_;
    std::vector<uint64_t> residual_;
#endif
    static std::unique_ptr<Decoder> kernel(const Graph& graph, int first, int last) {
        const int lo = graph.offset(first), hi = graph.offset(last), n = hi - lo;
        beyond_blossom::BackendUserGraph local(n, 1);
        beyond_blossom::StaticGridSpec spec{size_t(graph.distance), size_t(last - first - 1), true, {}, {}};
        std::vector<int> boundary(n, INT32_MAX);
        if (first)
            graph.for_layer(first - 1, [&](Edge e) {
                if (e.v >= lo) boundary.at(e.v - lo) = std::min(boundary.at(e.v - lo), e.w);
            });
        for (int t = first; t < last; ++t) {
            for (int u = graph.offset(t); u < graph.offset(t + 1); ++u) {
                auto xy = graph.xy(u);
                spec.coordinates.push_back({xy[0], xy[1], t - first});
            }
            graph.for_layer(t, [&](Edge e) {
                if (e.v < 0 || e.v >= hi)
                    boundary[e.u - lo] = std::min(boundary[e.u - lo], e.w);
                else
                    local.add_or_merge_edge(e.u - lo, e.v - lo, {}, e.w / 2, -1);
            });
        }
        for (int u = 0; u < n; ++u)
            if (boundary[u] < INT32_MAX) local.add_or_merge_boundary_edge(u, {}, boundary[u] / 2, -1);
        auto solver =
            std::make_unique<Decoder>(local, spec, beyond_blossom::NUM_DISTINCT_WEIGHTS, true, true);
        solver->initialize_serial_seed_storage();
        return solver;
    }

public:
    WindowCarryPredictor(const Graph& g, int group, int lane, int lanes, int radius) {
        const int windows = std::max(1, (g.rounds - 1) / g.distance);
        schedule_.resize(windows);
#ifdef SBB_WINDOW_PIPE_LOCAL_CARRY
        if (auto value = std::getenv("SBB_WINDOW_PIPE_LOCAL_CARRY"))
            mode_ = std::clamp(std::atoi(value), 0, 3);
        if (mode_) local_schedule_.resize(windows);
#endif
        for (int block = lane * group; block < windows; block += lanes * group) {
            if (!block) continue;
            const int cut = block * g.distance, first = cut - radius, last = cut + radius;
            if (first < 0 || last > g.rounds)
                throw std::invalid_argument("Carry predictor reads outside the two available blocks");
            std::vector<int> key{first ? g.layer_type(first - 1) : -1};
            for (int t = first; t < last; ++t)
                key.push_back(g.layer_type(t));
            auto [it, new_plan] = kernels_.try_emplace(key);
#ifdef SBB_WINDOW_PIPE_LOCAL_CARRY
            if (mode_) {
                auto [slot, new_local] = local_geometry_.try_emplace(key);
                if (new_local) slot->second = std::make_unique<LocalCarryMatching>(g, first, last);
                local_schedule_[block] = slot->second.get();
            }
            const bool need_native = mode_ != 3;
#else
            constexpr bool need_native = true;
#endif
            if (new_plan && need_native) it->second = kernel(g, first, last);
            schedule_[block] = {it->second.get(), g.offset(first), g.offset(cut), g.offset(last)};
        }
    }
    std::span<const uint32_t> predict(int block, std::span<const uint32_t> left,
                                      std::span<const uint32_t> right) {
        const auto& s = schedule_.at(block);
        if (s.hi <= s.lo) throw std::logic_error("Carry predictor called on the wrong worker");
        syndrome_.clear();
        edges_.clear();
        proposed_.clear();
        for (auto it = std::lower_bound(left.begin(), left.end(), uint32_t(s.lo)); it != left.end(); ++it)
            syndrome_.push_back(*it - s.lo);
        for (auto it = right.begin(); it != right.end() && *it < uint32_t(s.hi); ++it)
            syndrome_.push_back(*it - s.lo);
        const auto* to_solve = &syndrome_;
#ifdef SBB_WINDOW_PIPE_LOCAL_CARRY
        if (mode_) {
            local_schedule_[block]->guess(syndrome_, s.cut - s.lo, s.lo, proposed_, residual_);
            if (mode_ == 1 && !residual_.empty())
                proposed_.clear();
            else
                to_solve = &residual_;
        }
#endif
        if (s.decoder && !to_solve->empty()) s.decoder->decode_to_edges(*to_solve, edges_);
        for (size_t j = 0; j < edges_.size(); j += 2) {
            auto u = edges_[j], v = edges_[j + 1];
            if (u < 0 || v < 0) continue;
            if (u > v) std::swap(u, v);
            if (u < s.cut - s.lo && v >= s.cut - s.lo) proposed_.push_back(uint32_t(v + s.lo));
        }
        std::sort(proposed_.begin(), proposed_.end());
        size_t count = 0;
        for (size_t i = 0; i < proposed_.size();) {
            size_t j = i + 1;
            while (j < proposed_.size() && proposed_[j] == proposed_[i])
                ++j;
            if ((j - i) % 2) proposed_[count++] = proposed_[i];
            i = j;
        }
        proposed_.resize(count);
        return proposed_;
    }
};
} // namespace sbb
