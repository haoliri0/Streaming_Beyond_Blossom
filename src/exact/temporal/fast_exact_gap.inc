// A physical path along one detector layer gives a finite monomer upper bound
// M for any defect on that layer. Every temporal edge costs at least m. If the
// distance in rounds between two defect sets exceeds 2M/m, replacing a cross
// pair by two separate physical-boundary matches cannot increase the weight.
// A silent tail of the same length also strictly excludes the old prefix's
// virtual right boundary from an optimum. Future corrections may traverse the
// old physical lattice; the certified independence concerns only defect sets.
static int physical_gap(const Graph& g) {
    int64_t max_boundary = 0, min_cross = INT64_MAX;
    std::map<std::pair<int, int>, bool> seen;
    using Weighted = std::pair<int64_t, uint32_t>;
    for (int t = 0; t <= g.rounds; ++t) {
        auto key = std::pair{g.layer_type(t), t < g.rounds ? g.layer_type(t + 1) : -1};
        if (!seen.try_emplace(key, true).second) continue;
        int lo = g.offset(t), hi = g.offset(t + 1);
        std::vector<std::vector<std::pair<int, int>>> edges(hi - lo);
        std::vector<int64_t> distance(hi - lo, INT64_MAX);
        std::priority_queue<Weighted, std::vector<Weighted>, std::greater<Weighted>> queue;
        bool adjacent = true;
        g.for_layer(t, [&](Edge e) {
            uint32_t u = e.u - lo;
            if (e.v < 0) {
                if (e.w < distance[u]) {
                    distance[u] = e.w;
                    queue.emplace(e.w, u);
                }
            } else if (e.v < hi) {
                uint32_t v = e.v - lo;
                edges[u].emplace_back(v, e.w);
                edges[v].emplace_back(u, e.w);
            } else {
                if (t + 1 >= g.rounds + 1 || e.v >= g.offset(t + 2)) adjacent = false;
                min_cross = std::min<int64_t>(min_cross, e.w);
            }
        });
        if (!adjacent) return INT32_MAX;
        while (!queue.empty()) {
            auto [d, u] = queue.top();
            queue.pop();
            if (distance[u] != d) continue;
            for (auto [v, w] : edges[u])
                if (d + w < distance[v]) {
                    distance[v] = d + w;
                    queue.emplace(d + w, v);
                }
        }
        for (auto d : distance) {
            if (d == INT64_MAX) return INT32_MAX;
            max_boundary = std::max(max_boundary, d);
        }
    }
    if (min_cross == INT64_MAX) return 1;
    if (min_cross <= 0 || max_boundary > (INT64_MAX - 1) / 2) return INT32_MAX;
    return int(std::min<int64_t>(INT32_MAX, 2 * max_boundary / min_cross + 2));
}
