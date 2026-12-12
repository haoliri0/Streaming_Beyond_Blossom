#pragma once

#include <fast_window_predecode.h>
#include "beyond_blossom/structured/flooder/detector_node.h"

namespace sbb::detail {
class CompactFlood {
    using Grid = bs::OneHopPredecoder::Grid;
    using Node = bs::DetectorNode;
    using Time = beyond_blossom::cumulative_time_int;
    using Radius = beyond_blossom::VaryingCT;
    using Event = beyond_blossom::GridNextEvent;
    using Kernel = Event (*)(const Grid&, const Node&, const Radius*);
    Kernel native_ = nullptr;
    const CompactOneHop* shape_ = nullptr;
    const Time* now_ = nullptr;
    int mode_ = 0;
    bool check_ = false, cacheable_ = false, in_look_ = false;
    struct Memo {
        Time time;
        uint64_t stamp;
        size_t slot;
    };
    std::vector<Memo> memo_;
    std::vector<uint64_t> layers_;
    uint64_t tick_ = 1, global_ = 1;
    size_t plane_ = 1;
    static inline thread_local CompactFlood* current_ = nullptr;

    template <int N, bs::CircuitStencilKind Stencil, size_t I> static constexpr int offset() {
        using Storage = bs::CircuitStorage<bs::CircuitStencil<Stencil>>;
        using Box = beyond_blossom::StaticGridBox<N, N, 1>;
        return Box::template offset<Storage::directions[I]>();
    }
    template <bool Growing, int N, bs::CircuitStencilKind Stencil, size_t... I>
    static inline Event scan(const CompactFlood& self, const Grid& g, uint32_t cell, const Radius* radii,
                             uint32_t source, Time intercept, std::index_sequence<I...>) {
        Event best{SIZE_MAX, beyond_blossom::GRID_NO_TIME};
        const auto mask = g.present[cell];
        const auto now = *self.now_;
        const auto* states = g.collision_states.data() + cell;
        auto try_one = [&]<size_t K>() {
            if (!(mask & (uint16_t{1} << K))) return false;
            const auto& other = states[offset<N, Stencil, K>()];
            if (source == other.top_region_id) return false;
            Time t;
            int w = self.mode_ == 2 ? g.weights[cell][K] : self.shape_->weight(cell, K);
            if (!other.top_region_id) {
                if constexpr (!Growing) return false;
                t = Time(w) - intercept;
            } else {
                auto radius = radii[other.top_region_id];
                if constexpr (Growing) {
                    if (radius.is_shrinking()) return false;
                } else if (!radius.is_growing())
                    return false;
                t = Time(w) - intercept - radius.y_intercept() - other.wrapped_radius_cached;
                if constexpr (Growing) t >>= unsigned(radius.is_growing());
            }
            if (t < best.second) {
                best = {K, t};
                // A feasible native event cannot precede the current dual
                // clock. The first tight slot therefore wins every tie.
                return t == now;
            }
            return false;
        };
        (void)(try_one.template operator()<I>() || ...);
        return best;
    }
    template <int N, bs::CircuitStencilKind Stencil>
    static Event run(const Grid& g, const Node& node, const Radius* radii) {
        auto& s = *current_;
        uint32_t cell = node.grid_cell;
        const bool memoized = s.mode_ >= 4 && s.cacheable_;
        uint64_t stamp = 0;
        if (memoized) {
            stamp = s.mode_ == 4 ? s.global_ : std::max(s.global_, s.layers_[cell / (N * N)]);
            const auto& old = s.memo_[node.detector_id];
            if (old.stamp == stamp) {
                Event hit{old.slot, old.time};
                if (s.check_ && hit != s.native_(g, node, radii))
                    throw std::logic_error("Stale window collision event");
                return hit;
            }
        }
        Event result{SIZE_MAX, beyond_blossom::GRID_NO_TIME};
        bool scalar = s.mode_ <= 2 || ((s.mode_ == 3 || s.mode_ == 6) && s.in_look_);
        if (!scalar)
            result = s.native_(g, node, radii);
        else {
            const auto& state = g.collision_states[cell];
            auto r = radii[state.top_region_id];
            if (!r.is_shrinking()) {
                auto intercept = r.y_intercept() + state.wrapped_radius_cached;
                if (r.is_growing())
                    result = scan<true, N, Stencil>(s, g, cell, radii, state.top_region_id, intercept,
                                                    std::make_index_sequence<12>{});
                else
                    result = scan<false, N, Stencil>(s, g, cell, radii, state.top_region_id, intercept,
                                                     std::make_index_sequence<12>{});
            }
        }
        if (s.check_ && result != s.native_(g, node, radii))
            throw std::logic_error("Window early event differs from native kernel");
        if (memoized) s.memo_[node.detector_id] = {result.second, stamp, result.first};
        return result;
    }
    template <int N> void bind(Grid& g) {
        if (g.stencil_kind == bs::CircuitStencilKind::x)
            g.matching_next = &run<N, bs::CircuitStencilKind::x>;
        else if (g.stencil_kind == bs::CircuitStencilKind::z)
            g.matching_next = &run<N, bs::CircuitStencilKind::z>;
    }

public:
    CompactFlood(Grid& g, const CompactOneHop& shape) {
        auto cfg = std::getenv("SBB_WINDOW_EVENT_KERNEL");
        mode_ = cfg ? std::atoi(cfg) : 0;
        if (!mode_ || !shape.supports_cached_seeds()) return;
        check_ = std::getenv("SBB_WINDOW_EVENT_CHECK") != nullptr;
        shape_ = &shape;
        native_ = g.matching_next;
        if (mode_ >= 4) {
            memo_.resize(g.nodes.size());
            layers_.resize(g.nt);
            plane_ = g.nx * g.ny;
        }
        switch (g.nx) {
#define SBB_WINDOW_BIND(N)                                                                                   \
    case N:                                                                                                  \
        bind<N>(g);                                                                                          \
        break
            SBB_WINDOW_BIND(5);
            SBB_WINDOW_BIND(7);
            SBB_WINDOW_BIND(9);
            SBB_WINDOW_BIND(11);
            SBB_WINDOW_BIND(13);
            SBB_WINDOW_BIND(15);
            SBB_WINDOW_BIND(17);
            SBB_WINDOW_BIND(19);
            SBB_WINDOW_BIND(21);
            SBB_WINDOW_BIND(23);
            SBB_WINDOW_BIND(25);
            SBB_WINDOW_BIND(27);
            SBB_WINDOW_BIND(29);
            SBB_WINDOW_BIND(31);
            SBB_WINDOW_BIND(33);
            SBB_WINDOW_BIND(35);
            SBB_WINDOW_BIND(37);
            SBB_WINDOW_BIND(39);
            SBB_WINDOW_BIND(41);
            SBB_WINDOW_BIND(43);
            SBB_WINDOW_BIND(45);
            SBB_WINDOW_BIND(47);
            SBB_WINDOW_BIND(49);
            SBB_WINDOW_BIND(51);
            SBB_WINDOW_BIND(53);
            SBB_WINDOW_BIND(55);
            SBB_WINDOW_BIND(57);
            SBB_WINDOW_BIND(59);
            SBB_WINDOW_BIND(61);
            SBB_WINDOW_BIND(63);
            SBB_WINDOW_BIND(65);
            SBB_WINDOW_BIND(67);
            SBB_WINDOW_BIND(69);
            SBB_WINDOW_BIND(71);
            SBB_WINDOW_BIND(73);
            SBB_WINDOW_BIND(75);
            SBB_WINDOW_BIND(77);
            SBB_WINDOW_BIND(79);
            SBB_WINDOW_BIND(81);
            SBB_WINDOW_BIND(83);
#undef SBB_WINDOW_BIND
        }
    }
    void activate(const Time* t, const CompactOneHop& shape) {
        if (mode_) {
            current_ = this;
            now_ = t;
            shape_ = &shape;
            cacheable_ = true;
            in_look_ = false;
            global_ = ++tick_;
        }
    }
    bool uses_events() const { return mode_ >= 3; }
    void look(bool active) { in_look_ = active; }
    void suspend() { cacheable_ = false; }
    void resume() {
        cacheable_ = true;
        global_ = ++tick_;
    }
    void arrival(uint32_t cell) {
        if (mode_ < 4) return;
        if (mode_ == 4) {
            global_ = ++tick_;
            return;
        }
        auto t = cell / plane_;
        auto stamp = ++tick_;
        layers_[t] = stamp;
        if (t) layers_[t - 1] = stamp;
        if (t + 1 < layers_.size()) layers_[t + 1] = stamp;
    }
};
} // namespace sbb::detail
