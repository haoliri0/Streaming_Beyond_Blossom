// Fast path for singleton defects at the physical or temporal boundary and
// isolated, mutually adjacent two-defect components. A retained component
// receives a tight feasible dual on just its source cells. Unmatched defects
// run through native structured BB; any intersection or negative dual slack
// withdraws both endpoints of the offending retained match.
struct IsolatedSeed {
    uint32_t candidate = Seed::UNMATCHED, mate = Seed::UNMATCHED;
    int edge = 0, radius = 0;
    uint8_t flags = 0;
};
std::vector<IsolatedSeed> isolated_;
int isolated_mode_ = 0, isolated_halo_ = 0, isolated_limit_ = 3;

static uint64_t restore_flags(uint8_t flags) {
    return uint64_t(flags & 1) | (flags & 2 ? left_tag : 0) | (flags & 4 ? right_tag : 0);
}
unsigned occupied_directions(const LocalShape& star, const std::vector<uint32_t>& rank, uint32_t u) const {
#if defined(__AVX512F__)
    if (gather_) {
        auto offsets = _mm512_loadu_si512(star.offsets.data());
        auto found = _mm512_i32gather_epi32(offsets, rank.data() + u, 4);
        return _mm512_cmpneq_epi32_mask(found, _mm512_setzero_si512()) & ((1u << star.arcs.size()) - 1);
    }
#endif
    unsigned mask = 0;
    for (unsigned j = 0; j < star.arcs.size(); ++j)
        mask |= unsigned(rank[u + star.arcs[j].delta] != 0) << j;
    return mask;
}
void solve_isolated(int c, int lo, Batch& out) {
    auto& input = seeds_[c];
    auto& ranks = active_ranks_[c];
    auto& m = *solvers_[c];
    START_CLOCK(pre);
    isolated_.assign(input.size(), {});
    for (size_t i = 0; i < input.size(); ++i) {
        auto& r = ranks[input[i]];
        if (r) {
            for (size_t j = 0; j < i; ++j)
                ranks[input[j]] = 0;
            throw std::invalid_argument("Duplicate isolated-leaf input");
        }
        r = i + 1;
    }
    for (uint32_t i = 0; i < input.size(); ++i) {
        uint32_t u = input[i];
        auto& a = isolated_[i];
        const auto& s = topology_[local_shape_[c][u]];
        unsigned mask = occupied_directions(s, ranks, u);
        if (mask && !(mask & (mask - 1))) {
            auto e = s.arcs[std::countr_zero(mask)];
            a.candidate = ranks[u + e.delta] - 1;
            a.edge = e.weight;
            a.flags = e.flags;
        } else if (!mask && s.boundary != INT32_MAX && s.boundary <= s.cap) {
            a.mate = Seed::BOUNDARY;
            a.radius = s.boundary;
            a.flags = s.boundary_flags;
        }
    }
    for (uint32_t i = 0; i < input.size(); ++i) {
        auto& a = isolated_[i];
        if (a.candidate <= i || a.candidate >= input.size()) continue;
        auto& b = isolated_[a.candidate];
        if (b.candidate != i) continue;
        auto& u = topology_[local_shape_[c][input[i]]];
        auto& v = topology_[local_shape_[c][input[a.candidate]]];
        int lower = std::max(0, a.edge - v.cap), upper = std::min(a.edge, u.cap);
        if (lower <= upper) {
            a.radius = std::clamp((a.edge / 2) & ~1, lower, upper);
            b.radius = a.edge - a.radius;
            a.mate = a.candidate;
            b.mate = i;
        }
    }
    residual_ids_.clear();
    for (uint32_t i = 0; i < input.size(); ++i)
        if (isolated_[i].mate == Seed::UNMATCHED) {
            ranks[input[i]] = 0;
            residual_ids_.push_back(input[i]);
        }
    auto withdraw = [&](uint32_t i) {
        ranks[input[i]] = 0;
        residual_ids_.push_back(input[i]);
        auto mate = isolated_[i].mate;
        if (mate < input.size()) {
            ranks[input[mate]] = 0;
            residual_ids_.push_back(input[mate]);
        }
    };
    if (isolated_halo_) {
        size_t initial = residual_ids_.size();
        for (size_t i = 0; i < initial; ++i) {
            uint32_t u = residual_ids_[i];
            auto& a = topology_[local_shape_[c][u]];
            for (auto e : a.arcs) {
                auto v = u + e.delta;
                auto& b = topology_[local_shape_[c][v]];
                for (auto f : b.arcs)
                    if (auto r = ranks[v + f.delta];
                        r && int64_t(e.weight) + f.weight <= 2LL * a.cap + isolated_[r - 1].radius)
                        withdraw(r - 1);
            }
        }
    }
    CHARGE(pre, predecode_ns);
    auto sb = out.seeds.size(), cb = out.cells.size(), pb = out.parts.size();
    for (int pass = 0; !residual_ids_.empty(); ++pass) {
        if (pass >= isolated_limit_) {
            for (auto u : input)
                ranks[u] = 0;
            residual_ids_ = input;
        }
        size_t count = residual_ids_.size();
        out.parts.resize(pb);
        out.seeds.resize(sb);
        out.cells.resize(cb);
        START_CLOCK(initial);
        m.predecoder.prepare(m.flooder.graph, residual_ids_, {});
#ifdef SBB_SHARED_MASK_KERNEL
        if (auto* grid = m.single_predecode_grid())
            grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
        m.prepare_bound_timeline(true, false, packed_);
        CHARGE(initial, predecode_ns);
        START_CLOCK(timeline);
        run_timeline(m);
        CHARGE(timeline, timeline_ns);
        START_CLOCK(extracting);
        extract(m, c, lo, out);
        if (count != input.size())
            out.visit_cells(pb, [&](Cell x) {
                uint32_t u = address_[x.id - lo].rank;
                if (auto owner = ranks[u]) withdraw(owner - 1);
                for (auto e : topology_[local_shape_[c][u]].arcs)
                    if (auto owner = ranks[u + e.delta];
                        owner && int64_t(isolated_[owner - 1].radius) + x.radius > e.weight)
                        withdraw(owner - 1);
            });
        CHARGE(extracting, extraction_ns);
        if (count == residual_ids_.size()) break;
    }
    START_CLOCK(finish);
#ifdef SBB_EXACT_V4
    auto source = [&](uint32_t i) { return uint32_t(lo) + coordinate(c, input[i]); };
#else
    auto source = [&](uint32_t i) { return uint32_t(lo) + original_[c][input[i]]; };
#endif
    for (uint32_t i = 0; i < input.size(); ++i)
        if (ranks[input[i]]) {
            ranks[input[i]] = 0;
            auto& a = isolated_[i];
            if (a.mate < i) continue;
            bool pair = a.mate < input.size();
            singleton(out, source(i), a.radius, pair ? source(a.mate) : UINT32_MAX,
                      pair ? isolated_[a.mate].radius : 0, restore_flags(a.flags));
        }
    CHARGE(finish, extraction_ns);
}
