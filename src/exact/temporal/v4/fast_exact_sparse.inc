// Private implementation of a compatible singleton warm start. Each radius is
// an even nonnegative integer. A seed's cap includes every potential incident
// edge, even those whose other endpoint has no event in this leaf.
#ifdef FAST_EXACT_COMPACT_CONTACTS
// Static-grid admission below proves that the full stencil and rank fit these fields.
struct Contact {
    uint32_t rank : 27, slot : 5;
    int weight;
    Contact(uint32_t r, int w, int j) : rank(r), slot(j), weight(w) {}
};
struct Neighborhood {
    int cap, boundary;
    uint32_t begin;
    uint16_t n, bound_slot;
};
static_assert(sizeof(Contact) == 8 && sizeof(Neighborhood) == 16);
#else
struct Contact {
    uint32_t rank;
    int weight, slot;
};
struct Neighborhood {
    int cap, boundary, bound_slot, n;
    size_t begin;
};
#endif
std::array<std::vector<uint32_t>, 2>& local_shape_ = geometry_->shapes;
std::vector<LocalShape>& topology_ = geometry_->catalog;
std::array<std::vector<uint32_t>, 2> active_ranks_;
std::vector<Neighborhood> nearby_;
std::vector<Contact> contacts_;
bool gather_ = false;

void cache_topology(int c) {
    auto& graph = solvers_[c]->flooder.graph;
#ifdef FAST_EXACT_COMPACT_CONTACTS
    // At most 32 contacts per site, including all populated stencil slots.
    if (graph.num_nodes > UINT32_MAX / 32) throw UnsupportedLeafGrid{};
#endif
    local_shape_[c].resize(graph.num_nodes);
    active_ranks_[c].resize(graph.num_nodes);
    std::map<LocalShape, size_t> index;
    for (size_t u = 0; u < graph.num_nodes; ++u) {
        auto& node = graph.node(u);
#ifdef FAST_EXACT_COMPACT_CONTACTS
        if (node.edge_slots() > 32) throw UnsupportedLeafGrid{};
#endif
        LocalShape s;
        for (size_t j = 0; j < node.edge_slots(); ++j)
            if (node.has_edge(j)) {
                int w = node.edge_weight(j);
                s.cap = std::min(s.cap, w);
                auto mask = node.edge_observables(j);
                uint8_t flags = (mask & 1) | (mask & left_tag ? 2 : 0) | (mask & right_tag ? 4 : 0);
                if (auto* v = node.neighbor(j))
                    s.arcs.push_back({int(v->detector_id) - int(u), w, uint8_t(j), flags});
                else {
                    s.boundary = w;
                    s.slot = j;
                    s.boundary_flags = flags;
                }
            }
        std::sort(s.arcs.begin(), s.arcs.end(), [](LocalArc a, LocalArc b) {
            return std::tie(a.weight, a.slot) < std::tie(b.weight, b.slot);
        });
        if (s.arcs.size() <= s.offsets.size())
            for (size_t j = 0; j < s.arcs.size(); ++j)
                s.offsets[j] = s.arcs[j].delta;
        auto [p, inserted] = index.emplace(s, topology_.size());
        if (inserted) topology_.push_back(s);
        local_shape_[c][u] = p->second;
    }
}

void warm_singletons(int c) {
    auto& m = *solvers_[c];
    auto& pre = m.predecoder;
    auto& seeds = prepared_[c];
    auto& ranks = active_ranks_[c];
    for (size_t i = 0; i < seeds.size(); ++i) {
        auto& rank = ranks[seeds[i].detector_id];
        if (rank) {
            for (size_t j = 0; j < i; ++j)
                ranks[seeds[j].detector_id] = 0;
            throw std::invalid_argument("Duplicate detection event");
        }
        rank = i + 1;
    }
    nearby_.resize(seeds.size());
    contacts_.clear();
    for (size_t i = 0; i < seeds.size(); ++i) {
        auto u = seeds[i].detector_id;
        const auto& s = topology_[local_shape_[c][u]];
        auto& n = nearby_[i];
        n.n = 0;
        n.begin = contacts_.size();
        n.cap = s.cap;
        n.boundary = s.boundary;
        n.bound_slot = s.slot;
#if defined(__AVX512F__)
        if (gather_ && s.arcs.size() <= s.offsets.size()) {
            auto offsets = _mm512_loadu_si512(s.offsets.data());
            auto values = _mm512_i32gather_epi32(offsets, ranks.data() + u, 4);
            unsigned mask = _mm512_cmpneq_epi32_mask(values, _mm512_setzero_si512());
            mask &= (1u << s.arcs.size()) - 1;
            alignas(64) std::array<uint32_t, 16> all;
            _mm512_store_si512(all.data(), values);
            n.n = std::popcount(mask);
            while (mask) {
                auto j = std::countr_zero(mask);
                mask &= mask - 1;
                const auto e = s.arcs[j];
                contacts_.push_back({all[j] - 1, e.weight, e.slot});
            }
        } else
#endif
            for (auto e : s.arcs) {
                auto rank = ranks[u + e.delta];
                if (rank) {
                    contacts_.push_back({rank - 1, e.weight, e.slot});
                    ++n.n;
                }
            }
    }
    auto cap = [&](size_t i) {
        int bound = nearby_[i].cap;
        for (int k = 0; k < nearby_[i].n; ++k) {
            const auto e = contacts_[nearby_[i].begin + k];
            bound = std::min(bound, e.weight - int(seeds[e.rank].radius));
        }
        return bound;
    };
    size_t free = seeds.size();
    auto match = [&](size_t i) {
        auto& a = seeds[i];
        auto& n = nearby_[i];
        int ca = cap(i);
        const bool bound = n.boundary <= ca && n.boundary != INT32_MAX;
        auto to_boundary = [&]() {
            a.mate = Seed::BOUNDARY;
            a.match_slot = n.bound_slot;
            a.radius = n.boundary;
            pre.result.weight += n.boundary;
            pre.result.obs_mask ^= a.grid->observables[a.cell][a.match_slot];
            --free;
        };
        for (int k = 0; k < n.n; ++k) {
            auto e = contacts_[n.begin + k];
            auto& b = seeds[e.rank];
            if (b.mate != Seed::UNMATCHED) continue;
            if (bound && n.boundary <= e.weight / 2) {
                to_boundary();
                return;
            }
            int cb = cap(e.rank);
            if (int64_t(ca) + cb < e.weight) continue;
            int ru = std::clamp((e.weight / 2) & ~1, std::max(0, e.weight - cb), std::min(ca, e.weight));
            a.radius = ru;
            b.radius = e.weight - ru;
            a.mate = e.rank;
            b.mate = i;
            a.match_slot = e.slot;
            b.match_slot = e.slot ^ 1;
            pre.result.weight += e.weight;
            pre.result.obs_mask ^= a.grid->observables[a.cell][a.match_slot];
            free -= 2;
            return;
        }
        if (bound) to_boundary();
    };
    for (size_t i = 0; i < seeds.size(); ++i)
        if (nearby_[i].n <= 1 && seeds[i].mate == Seed::UNMATCHED) {
            const auto& n = nearby_[i];
            if (quick_single_ && n.n == 1) {
                auto edge = contacts_[n.begin];
                auto& peer = seeds[edge.rank];
                auto& other = nearby_[edge.rank];
                if (other.n == 1 && peer.mate == Seed::UNMATCHED && n.boundary > edge.weight / 2 &&
                    int64_t(n.cap) + other.cap >= edge.weight) {
                    // Only these two active terminals touch. Their two feasible
                    // singleton duals saturate the unique ordinary edge.
                    auto& a = seeds[i];
                    int ru = std::clamp((edge.weight / 2) & ~1, std::max(0, edge.weight - other.cap),
                                        std::min(n.cap, edge.weight));
                    a.radius = ru;
                    peer.radius = edge.weight - ru;
                    a.mate = edge.rank;
                    peer.mate = i;
                    a.match_slot = edge.slot;
                    peer.match_slot = edge.slot ^ 1;
                    pre.result.weight += edge.weight;
                    pre.result.obs_mask ^= a.grid->observables[a.cell][a.match_slot];
                    free -= 2;
                    continue;
                }
            }
            match(i);
        }
    for (size_t i = 0; i < seeds.size(); ++i)
        if (nearby_[i].n > 1 && seeds[i].mate == Seed::UNMATCHED) match(i);
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (seeds[i].mate == Seed::UNMATCHED) {
            int closing = cap(i);
            if (closing != INT32_MAX) seeds[i].radius = closing & ~1;
        }
        ranks[seeds[i].detector_id] = 0;
    }
    pre.complete = free == 0;
    pre.result_pending = pre.complete;
}
