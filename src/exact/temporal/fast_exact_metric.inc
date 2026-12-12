// Cached bounded shortest paths and their dual-ball certificates. Tables index
// spatial detector offsets only after the surrounding temporal layer templates
// have been identified, including both exposed slab faces.
struct Reach {
    int delta, cost;
    uint64_t mask;
};
struct BallTable {
    int boundary = INT32_MAX;
    uint64_t boundary_mask = 0;
    std::vector<Reach> reached;
};
struct SavedPair {
    uint32_t mate = Seed::UNMATCHED;
    int span = -1, count = 0, cost = 0;
    uint64_t mask = 0;
    bool live = false;
};
std::array<std::vector<int>, 2> ball_ids_, cell_radius_;
std::array<std::vector<uint32_t>, 2> cell_owner_;
std::vector<BallTable> balls_;
std::vector<SavedPair> pairs_;
std::vector<Cell> metric_cells_, scratch_cells_;
int metric_levels_ = 0;

void build_balls(const Graph& g, int c, int a, int b) {
    auto& graph = solvers_[c]->flooder.graph;
    auto& ids = ball_ids_[c];
    ids.resize(graph.num_nodes);
    cell_owner_[c].resize(graph.num_nodes);
    cell_radius_[c].resize(graph.num_nodes);
    int wmin = INT32_MAX;
    for (auto id : local_shape_[c])
        for (auto e : topology_[id].arcs)
            wmin = std::min(wmin, e.weight);
    int radius = int(std::min<int64_t>(INT32_MAX, int64_t(wmin) * metric_levels_));
    std::map<std::vector<int>, int> type_id;
    std::vector<int> kinds(b - a);
    for (int t = a; t < b; ++t) {
        std::vector<int> seq;
        for (int j = t - metric_levels_ - 1; j <= t + metric_levels_ + 1; ++j) {
            if (j < a - 1 || j > b || j < 0 || j > g.rounds)
                seq.push_back(-1);
            else if (j == a - 1 || j == b)
                seq.push_back(-2 - g.layer_type(j));
            else
                seq.push_back(g.layer_type(j));
        }
        kinds[t - a] = type_id.emplace(seq, type_id.size()).first->second;
    }
    std::map<std::pair<int, int>, int> index;
    std::vector<int> dist(graph.num_nodes, INT32_MAX), touched;
    std::vector<uint64_t> masks(graph.num_nodes);
    using State = std::pair<int, int>;
    for (size_t i = 0; i < ids.size(); ++i) {
        int id = original_[c][i] + g.offset(a), t = g.time_of(id);
        auto [it, inserted] = index.emplace(std::pair{kinds[t - a], id - g.offset(t)}, balls_.size());
        ids[i] = it->second;
        if (!inserted) continue;
        auto& ball = balls_.emplace_back();
        touched.clear();
        std::priority_queue<State, std::vector<State>, std::greater<State>> q;
        dist[i] = 0;
        masks[i] = 0;
        touched.push_back(i);
        q.emplace(0, i);
        while (!q.empty()) {
            auto [cost, u] = q.top();
            q.pop();
            if (cost != dist[u]) continue;
            ball.reached.push_back({u - int(i), cost, masks[u]});
            const auto& n = graph.node(u);
            for (size_t slot = 0; slot < n.edge_slots(); ++slot)
                if (n.has_edge(slot)) {
                    int64_t next = int64_t(cost) + n.edge_weight(slot);
                    if (next > radius) continue;
                    uint64_t mask = masks[u] ^ n.edge_observables(slot);
                    if (auto* dest = n.neighbor(slot)) {
                        int v = dest->detector_id;
                        if (next >= dist[v]) continue;
                        if (dist[v] == INT32_MAX) touched.push_back(v);
                        dist[v] = next;
                        masks[v] = mask;
                        q.emplace(next, v);
                    } else if (next < ball.boundary || (next == ball.boundary && mask < ball.boundary_mask)) {
                        ball.boundary = next;
                        ball.boundary_mask = mask;
                    }
                }
        }
        for (auto u : touched)
            dist[u] = INT32_MAX;
    }
}

void finish_metric(int c, int lo, Batch& out) {
    auto& m = *solvers_[c];
    auto& original = prepared_[c];
    auto& ranks = active_ranks_[c];
    auto& owner = cell_owner_[c];
    auto& radii = cell_radius_[c];
#ifdef SBB_EXACT_V4
    auto source = [&](uint32_t k) { return uint32_t(lo) + coordinate(c, k); };
#else
    auto source = [&](uint32_t k) { return uint32_t(lo) + original_[c][k]; };
#endif
    auto table = [&](uint32_t k) -> const BallTable& { return balls_[ball_ids_[c][k]]; };
    const size_t n = original.size();
    pairs_.assign(n, {});
    metric_cells_.clear();
    residual_ids_.clear();
    for (size_t i = 0; i < n; ++i)
        ranks[original[i].detector_id] = i + 1;
    auto own = [&](uint32_t u, int r, uint32_t i) {
        owner[u] = i + 1;
        radii[u] = r;
    };
    for (uint32_t i = 0; i < n; ++i) {
        const auto& a = original[i];
        if (a.mate < i || a.mate == Seed::UNMATCHED) continue;
        bool bound = a.mate == Seed::BOUNDARY;
        auto& p = pairs_[i];
        p.live = true;
        p.mate = a.mate;
        p.cost = a.radius + (bound ? 0 : original[a.mate].radius);
        p.mask = a.grid->observables[a.cell][a.match_slot];
        own(a.detector_id, a.radius, i);
        if (!bound) own(original[a.mate].detector_id, original[a.mate].radius, i);
    }
    auto cap = [&](uint32_t u, uint32_t mate, int maximum) {
        int limit = std::min(maximum, table(u).boundary);
        for (const auto e : table(u).reached) {
            if (e.cost > maximum) break;
            auto v = u + e.delta;
            if (v == u || v == mate) continue;
            if (owner[v])
                limit = std::min(limit, e.cost - radii[v]);
            else if (ranks[v])
                limit = std::min(limit, e.cost);
        }
        return limit;
    };
    auto ball = [&](uint32_t u, int radius) {
        for (const auto e : table(u).reached) {
            if (e.cost >= radius && e.cost) break;
            auto v = u + e.delta;
            int r = radius - e.cost;
            if (owner[v]) return false;
            for (auto arc : topology_[local_shape_[c][v]].arcs) {
                auto other = v + arc.delta;
                if (owner[other] && int64_t(r) + radii[other] > arc.weight) return false;
            }
            scratch_cells_.push_back({v, r});
        }
        return true;
    };
    auto propose = [&](uint32_t i, uint32_t j, int cost, uint64_t mask) {
        auto u = original[i].detector_id;
        bool bound = j == Seed::BOUNDARY;
        auto v = bound ? UINT32_MAX : original[j].detector_id;
        int ca = cap(u, v, cost), cb = bound ? 0 : cap(v, u, cost);
        if (ca < 0 || cb < 0 || int64_t(ca) + cb < cost) return false;
        int ru = std::clamp((cost / 2) & ~1, cost - cb, ca);
        scratch_cells_.clear();
        if (!ball(u, ru) || (!bound && !ball(v, cost - ru))) return false;
        auto& p = pairs_[i];
        p.live = true;
        p.mate = j;
        p.span = metric_cells_.size();
        p.count = scratch_cells_.size();
        p.cost = cost;
        p.mask = mask;
        for (auto q : scratch_cells_) {
            own(q.id, q.radius, i);
            metric_cells_.push_back(q);
        }
        return true;
    };
    for (uint32_t i = 0; i < n; ++i) {
        auto u = original[i].detector_id;
        if (owner[u]) continue;
        const auto& b = table(u);
        for (auto e : b.reached) {
            if (!e.cost) continue;
            uint32_t v = u + e.delta, z = ranks[v];
            if (!z || owner[v]) continue;
            if (propose(i, z - 1, e.cost, e.mask)) break;
        }
        if (!owner[u] && b.boundary != INT32_MAX) propose(i, Seed::BOUNDARY, b.boundary, b.boundary_mask);
    }
    auto clear = [&](size_t i) {
        auto& p = pairs_[i];
        if (p.span < 0) {
            owner[original[i].detector_id] = 0;
            if (p.mate != Seed::BOUNDARY) owner[original[p.mate].detector_id] = 0;
        } else
            for (int k = 0; k < p.count; ++k)
                owner[metric_cells_[p.span + k].id] = 0;
    };
    auto reopen = [&](uint32_t i) {
        clear(i);
        auto& p = pairs_[i];
        p.live = false;
        residual_ids_.push_back(original[i].detector_id);
        if (p.mate != Seed::BOUNDARY) residual_ids_.push_back(original[p.mate].detector_id);
    };
    for (size_t i = 0; i < n; ++i) {
        auto u = original[i].detector_id;
        ranks[u] = 0;
        if (!owner[u]) residual_ids_.push_back(u);
    }
    const size_t pb = out.parts.size(), sb = out.seeds.size(), cb = out.cells.size();
    while (!residual_ids_.empty()) {
        auto count = residual_ids_.size();
        out.parts.resize(pb);
        out.seeds.resize(sb);
        out.cells.resize(cb);
        START_CLOCK(tm);
        m.predecoder.prepare(m.flooder.graph, residual_ids_, {});
        m.prepare_bound_timeline(true, false, packed_);
        CHARGE(tm, predecode_ns);
        START_CLOCK(tl);
        run_timeline(m);
        CHARGE(tl, timeline_ns);
        START_CLOCK(ex);
        extract(m, c, lo, out);
        out.visit_cells(pb, [&](Cell x) {
            auto u = address_[x.id - lo].rank;
            if (auto i = owner[u]) reopen(i - 1);
            for (auto e : topology_[local_shape_[c][u]].arcs) {
                auto v = u + e.delta;
                if (auto i = owner[v]; i && int64_t(radii[v]) + x.radius > e.weight) reopen(i - 1);
            }
        });
        CHARGE(ex, extraction_ns);
        if (count == residual_ids_.size()) break;
    }
    START_CLOCK(ex);
    for (size_t i = 0; i < n; ++i)
        if (pairs_[i].live) {
            auto& p = pairs_[i];
            auto u = original[i].detector_id;
            bool bound = p.mate == Seed::BOUNDARY;
            auto v = bound ? UINT32_MAX : original[p.mate].detector_id;
            if (p.span < 0)
                singleton(out, source(u), original[i].radius, bound ? UINT32_MAX : source(v),
                          bound ? 0 : original[p.mate].radius, p.mask);
            else {
                const size_t sb = out.seeds.size(), cb = out.cells.size();
                out.seeds.push_back(source(u));
                if (!bound) out.seeds.push_back(source(v));
                for (int j = 0; j < p.count; ++j) {
                    auto q = metric_cells_[p.span + j];
                    out.cells.push_back({source(q.id), q.radius});
                }
                out.parts.push_back({sb,
                                     size_t(1 + !bound),
                                     cb,
                                     size_t(p.count),
                                     {p.mask & 1, p.cost},
                                     bool(p.mask & left_tag),
                                     bool(p.mask & right_tag),
                                     false});
            }
            clear(i);
        }
    CHARGE(ex, extraction_ns);
}
