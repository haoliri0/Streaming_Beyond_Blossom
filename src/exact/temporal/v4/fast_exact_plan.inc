// Private leaf certificates, graph bindings and plan construction.
// A direct certificate fits in one value record. Its two detector IDs
// replace the variable-pool offsets and its first radius replaces cell_count.
// The second radius is the tight matched weight minus the first radius.
struct Part {
#ifdef FAST_EXACT_COMPACT_PART
    // Graph IDs, counts and radii all fit positive signed int32 by the input
    // representation. Every extracted primal weight is nonnegative.
    uint32_t seed_at : 31 = 0, independent : 1 = 0;
    uint32_t seed_count : 31 = 0, direct : 1 = 0;
    uint32_t cell_at : 31 = 0, left : 1 = 0;
    uint32_t cell_count : 31 = 0, right : 1 = 0;
    uint64_t weight : 63 = 0, obs : 1 = 0;
#else
    uint32_t seed_at = 0, seed_count = 0, cell_at = 0, cell_count = 0;
    int64_t weight = 0;
    bool obs = false, left = false, right = false, independent = false, direct = false;
#endif
    Part() = default;
    Part(size_t first_seed, size_t num_seeds, size_t first_cell, size_t num_cells, bb::MatchingResult score,
         bool l, bool r, bool independent_)
        : seed_at(uint32_t(first_seed)), seed_count(uint32_t(num_seeds)), cell_at(uint32_t(first_cell)),
          cell_count(uint32_t(num_cells)), weight(score.weight), obs(score.obs_mask & 1), left(l), right(r),
          independent(independent_) {}
    bb::MatchingResult score() const { return {uint64_t(obs), int64_t(weight)}; }
};
#ifdef FAST_EXACT_COMPACT_PART
static_assert(sizeof(Part) == 24);
#else
static_assert(sizeof(Part) == 32);
#endif
struct Batch {
    std::vector<Part> parts;
    std::vector<uint32_t> seeds;
    std::vector<Cell> cells;
    // Occupied vertices of leaf certificates withheld from the coordinator.
    std::vector<uint64_t> sleeping_bits, awakened_bits;
    std::vector<uint32_t> word_start, sleeping_owner;
    uint32_t sleeping_lo = 0;
    void clear() {
        parts.clear();
        seeds.clear();
        cells.clear();
        sleeping_bits.clear();
        awakened_bits.clear();
        word_start.clear();
        sleeping_owner.clear();
    }
    uint32_t seed(const Part& p, uint32_t i) const {
        return p.direct ? (i ? p.cell_at : p.seed_at) : seeds[p.seed_at + i];
    }
    uint32_t ncells(const Part& p) const { return p.direct ? p.seed_count : p.cell_count; }
    Cell cell(const Part& p, uint32_t i) const {
        if (!p.direct) return cells[p.cell_at + i];
        return i ? Cell{p.cell_at, int(p.weight - p.cell_count)} : Cell{p.seed_at, int(p.cell_count)};
    }
    template <class F> void visit_cells(size_t first, F fn) const {
        for (size_t i = first; i < parts.size(); ++i) {
            const auto& p = parts[i];
            for (uint32_t j = 0; j < ncells(p); ++j)
                fn(cell(p, j));
        }
    }
    size_t sleeping_rank(uint32_t relative) const {
        size_t word = relative >> 6;
        auto mask = (uint64_t{1} << (relative & 63)) - 1;
        return word_start[word] + std::popcount(sleeping_bits[word] & mask);
    }
    void build_sleeping_index(size_t active) {
        word_start.resize(sleeping_bits.size());
        size_t sum = 0;
        for (size_t i = 0; i < word_start.size(); ++i) {
            word_start[i] = sum;
            sum += std::popcount(sleeping_bits[i]);
        }
        sleeping_owner.resize(sum);
        awakened_bits.assign((parts.size() - active + 63) / 64, 0);
        for (size_t i = active; i < parts.size(); ++i) {
            const auto& p = parts[i];
            for (uint32_t j = 0; j < ncells(p); ++j)
                sleeping_owner[sleeping_rank(cell(p, j).id - sleeping_lo)] = i - active;
        }
    }
    void prepare_sleeping(size_t active, uint32_t lo, uint32_t hi, int mode) {
        if (!mode || active == parts.size()) return;
        sleeping_lo = lo;
        sleeping_bits.assign((size_t(hi - lo) + 63) / 64, 0);
        visit_cells(active, [&](Cell x) {
            uint32_t u = x.id - lo;
            sleeping_bits[u >> 6] |= uint64_t{1} << (u & 63);
        });
        if (mode == 3) build_sleeping_index(active);
    }
};

#include "fast_exact_event_audit.inc"

#ifdef FAST_EXACT_STRUCTURED_LEAVES
struct LocalArc {
    int delta, weight;
    uint8_t slot, flags;
    auto operator<=>(const LocalArc&) const = default;
};
struct LocalShape {
    int cap = INT32_MAX, boundary = INT32_MAX, slot = 0;
    uint8_t boundary_flags = 0;
    std::vector<LocalArc> arcs;
    std::array<int32_t, 16> offsets{};
    auto operator<=>(const LocalShape&) const = default;
};
struct LeafAddress {
    uint32_t component : 1, rank : 31;
    uint32_t cell = 0;
};
struct LeafGeometry {
    bool ready = false;
    std::vector<LeafAddress> addresses;
    std::array<std::vector<uint32_t>, 2> original, shapes;
    std::vector<LocalShape> catalog;
};
#endif

struct LeafBinding {
#ifdef FAST_EXACT_STRUCTURED_LEAVES
    std::map<std::vector<int>, std::weak_ptr<LeafGeometry>> leaf_geometries;
    std::shared_ptr<LeafGeometry> geometry(const Graph& g, int a, int b, int css, int axis) {
        auto* flag = std::getenv("FAST_EXACT_SHARE_LEAF_GEOMETRY");
        if (!flag || !std::atoi(flag)) return std::make_shared<LeafGeometry>();
        std::vector<int> key{css, axis, a ? g.layer_type(a - 1) : -1, b <= g.rounds ? g.layer_type(b) : -1};
        for (int t = a; t < b; ++t)
            key.push_back(g.layer_type(t));
        auto& at = leaf_geometries[key];
        if (auto live = at.lock()) return live;
        auto fresh = std::make_shared<LeafGeometry>();
        at = fresh;
        return fresh;
    }
#endif
#ifdef FAST_EXACT_SHARED_GRID
    using Grid = bb::structured::OneHopPredecoder::Grid;
    struct Immutable {
        decltype(Grid::present) present;
        decltype(Grid::boundary_mask) boundary;
        decltype(Grid::kinds) kinds;
        decltype(Grid::weights) weights;
        decltype(Grid::observables) obs;
        decltype(Grid::cell_node_indices) indices;
#ifdef SBB_SHARED_DICTIONARY
        decltype(Grid::minimum_edge) minimum;
#endif
    };
    std::map<std::vector<int>, Immutable> cache;
    void share(const Graph& graph, int a, int b, int c, bb::structured::Mwpm& solver, int spatial_axis = 0) {
        bool share = true;
        if (auto* opt = std::getenv("FAST_EXACT_SHARE_TOPOLOGY")) share = std::atoi(opt) != 0;
        auto& all = solver.flooder.graph.grid->components;
        for (size_t j = 0; j < all.size(); ++j) {
            auto& g = *all[j];
            std::vector<int> key{spatial_axis, c, int(j), a ? graph.layer_type(a - 1) : -1};
            for (int i = a; i < b; ++i)
                key.push_back(graph.layer_type(i));
            auto [it, fresh] = cache.try_emplace(key);
            auto& x = it->second;
#ifdef SBB_SHARED_DICTIONARY
            if (fresh || !share) {
                bool mincache = true, dict = true;
                if (auto* v = std::getenv("FAST_EXACT_MIN_CACHE")) mincache = std::atoi(v) != 0;
                if (auto* v = std::getenv("FAST_EXACT_DICTIONARY")) dict = std::atoi(v) != 0;
                if (mincache) {
                    g.minimum_edge.resize(g.present.size(), UINT32_MAX);
                    for (size_t u = 0; u < g.present.size(); ++u) {
                        for (auto bits = g.present[u]; bits; bits &= bits - 1)
                            g.minimum_edge[u] =
                                std::min(g.minimum_edge[u], g.weights[u][std::countr_zero(bits)]);
                    }
                }
                if (dict) {
                    using Key = std::pair<decltype(g.weights[0].values),
                                          std::remove_cvref_t<decltype(g.observables[0])>>;
                    std::map<Key, uint32_t> dictionary;
                    std::vector<uint32_t> representatives;
                    auto ids = std::make_shared<std::vector<uint32_t>>(g.weights.size());
                    for (size_t u = 0; u < g.weights.size(); ++u) {
                        auto [at, added] = dictionary.try_emplace({g.weights[u].values, g.observables[u]},
                                                                  dictionary.size());
                        if (added) representatives.push_back(u);
                        (*ids)[u] = at->second;
                    }
                    g.weights.compact(representatives, ids);
                    g.observables.compact(representatives, ids);
                }
            }
#endif
            if (!share) continue;
            auto bind = [&](auto& left, auto& right) {
                if (fresh)
                    left.share_from(right);
                else
                    right.share_from(left);
            };
            bind(x.present, g.present);
            bind(x.boundary, g.boundary_mask);
            bind(x.kinds, g.kinds);
            bind(x.weights, g.weights);
            bind(x.obs, g.observables);
            bind(x.indices, g.cell_node_indices);
#ifdef SBB_SHARED_DICTIONARY
            bind(x.minimum, g.minimum_edge);
#endif
        }
    }
#endif
};

// BB solves a proposed component and yields both a T-join and a dual witness.
// If the primal uses an artificial cut within arrived data, the caller expands
// the pad until it obtains an actual correction for the current prefix.
class Plan {
    bb::Mwpm mwpm_;
    std::vector<uint64_t> ids_, residual_, marked_;
    FastExactDecoder::Stats& counts;
    std::vector<uint8_t> near_root_;

    // Peel only provisional tight singleton matches. The bound imported by
    // BB never extends these duals past an incident edge. Recheck their
    // compatibility with all residual components after the ordinary solve.
    void peel(int lo, Cert& cert, Batch& batch) {
        auto& pre = mwpm_.predecoder;
        auto* ns = mwpm_.flooder.graph.nodes.data();
        if (pre.skipped) return;
        auto mark = [&](uint64_t id) {
            if (!near_root_[id]) {
                near_root_[id] = 1;
                marked_.push_back(id);
            }
        };
        near_root_.resize(mwpm_.flooder.graph.nodes.size(), 0);
        for (const auto& s : pre.seeds)
            if (s.mate == bb::OneHopPredecoder::UNMATCHED) {
                for (auto* v : s.node->neighbors)
                    if (v) mark(v - ns);
            }
        residual_.clear();
        for (size_t i = 0; i < pre.seeds.size(); ++i) {
            const auto& a = pre.seeds[i];
            auto u = uint32_t(a.node - ns);
            if (a.mate == bb::OneHopPredecoder::UNMATCHED) {
                residual_.push_back(u);
                continue;
            }
            bool boundary = a.mate == bb::OneHopPredecoder::BOUNDARY;
            if (!boundary && a.mate < i) continue;
            const auto& b = boundary ? a : pre.seeds[a.mate];
            auto v = uint32_t(b.node - ns);
            if (near_root_[u] || near_root_[v]) {
                residual_.push_back(u);
                if (!boundary) residual_.push_back(v);
                continue;
            }
            size_t begin = batch.seeds.size();
            auto mask = a.match_observables;
            bool left = bool(mask & left_tag), right = bool(mask & right_tag);
            cert.left |= left;
            cert.right |= right;
            bb::MatchingResult score{mask & 1, int64_t(a.radius) + (boundary ? 0 : b.radius)};
            batch.seeds.push_back(u + lo);
            batch.cells.push_back({u + uint32_t(lo), int(a.radius)});
            if (!boundary) {
                batch.seeds.push_back(v + lo);
                batch.cells.push_back({v + uint32_t(lo), int(b.radius)});
            }
            size_t n = 1 + int(!boundary);
            batch.parts.push_back({begin, n, begin, n, score, left, right, false});
        }
        for (auto u : marked_)
            near_root_[u] = 0;
        marked_.clear();
        if (batch.parts.empty()) return;
        ids_.swap(residual_);
        pre.prepare(mwpm_.flooder.graph, ids_, {});
        pre.run();
    }

public:
    Plan(const Graph& g, int a, int b, FastExactDecoder::Stats& stats, LeafBinding* = nullptr,
         std::span<const uint8_t> spatial = {})
        : mwpm_(bb::GraphFlooder(bb::MatchingGraph(g.offset(b) - g.offset(a), 1))), counts(stats) {
        int lo = g.offset(a), hi = g.offset(b);
        auto& ns = mwpm_.flooder.graph.nodes;
        std::vector<int> boundary(ns.size(), inf);
        std::vector<uint64_t> labels(ns.size());
        auto bound = [&](int u, int w, uint64_t mask) {
            if (w < boundary[u] || (w == boundary[u] && mask < labels[u])) {
                boundary[u] = w;
                labels[u] = mask;
            }
        };
        auto arc = [&](int u, int v, int w, uint64_t o) {
            ns[u].neighbors.push_back(v < 0 ? nullptr : &ns[v]);
            ns[u].neighbor_weights.push_back(w);
            ns[u].neighbor_observables.push_back(o);
        };
        for (int t = std::max(0, a - 1); t < b; ++t) {
            g.for_layer(t, [&](Edge e) {
                if (e.u < lo) {
                    if (e.v >= lo) bound(e.v - lo, (e.w / 2) & ~1, left_tag);
                } else if (e.v >= hi) {
                    bound(e.u - lo, (e.w / 2) & ~1, right_tag);
                } else if (e.v < 0) {
                    bound(e.u - lo, e.w, e.obs);
                } else if (!spatial.empty() && spatial[e.u - lo] != spatial[e.v - lo]) {
                    // Both sides see a half-price artificial boundary. On
                    // union the halves imply compatibility across this edge.
                    // A primal path ending here must be repaired in full.
                    int half = (e.w / 2) & ~1;
                    bound(e.u - lo, half, left_tag);
                    bound(e.v - lo, half, left_tag);
                } else {
                    arc(e.u - lo, e.v - lo, e.w, e.obs);
                    arc(e.v - lo, e.u - lo, e.w, e.obs);
                }
            });
        }
        for (size_t i = 0; i < ns.size(); ++i)
            if (boundary[i] != inf) {
                auto& n = ns[i];
                n.neighbors.insert(n.neighbors.begin(), nullptr);
                n.neighbor_weights.insert(n.neighbor_weights.begin(), boundary[i]);
                n.neighbor_observables.insert(n.neighbor_observables.begin(), labels[i]);
            }
    }

    const bb::MatchingGraph& graph() const { return mwpm_.flooder.graph; }

    void solve(const std::vector<uint32_t>& seeds, int lo, Cert& c, Batch* batch = nullptr,
               bool trusted = false) {
        START_CLOCK(pretime);
        c.clear();
        auto& f = mwpm_.flooder;
        auto& ns = f.graph.nodes;
        ids_.clear();
        for (auto u : seeds)
            ids_.push_back(u - lo);
        f.queue.cur_time = 0;
        mwpm_.predecoder.prepare(f.graph, ids_, {});
        mwpm_.predecoder.run();
        if (batch) {
            batch->clear();
#ifndef FAST_EXACT_NO_PEEL
            if (!trusted || mwpm_.predecoder.complete) peel(lo, c, *batch);
#endif
        }
        bool need_probe = batch && !batch->parts.empty();
        mwpm_.import_predecode_state();
        CHARGE(pretime, predecode_ns);
        START_CLOCK(timeline);
        while (true) {
            auto e = f.run_until_next_mwpm_notification();
            if (e.event_type == bb::NO_EVENT) break;
            mwpm_.process_event(e);
        }
        CHARGE(timeline, timeline_ns);
        START_CLOCK(extract);
        if (mwpm_.node_arena.allocated.size() != mwpm_.node_arena.available.size())
            throw std::logic_error("Infeasible component syndrome");
        for (auto u : ids_) {
            auto* r = ns[u].region_that_arrived_top;
            if (!r) continue;
            if (batch) {
                const size_t sb = batch->seeds.size(), cb = batch->cells.size();
                auto collect = [&](bb::GraphFillRegion* region) {
                    region->do_op_for_each_descendant_and_self([&](bb::GraphFillRegion* part) {
                        if (part->blossom_children.empty())
                            batch->seeds.push_back(uint32_t(lo + (part->shell_area.front() - ns.data())));
                        for (auto* node : part->shell_area) {
                            auto radius = node->local_radius().y_intercept();
                            if (radius < 0 || radius > INT32_MAX) throw std::logic_error("Invalid dual");
                            batch->cells.push_back({uint32_t(lo + (node - ns.data())), int(radius)});
                        }
                    });
                };
                collect(r);
                if (r->match.region) collect(r->match.region);
                bool left = bool(r->match.edge.obs_mask & left_tag),
                     right = bool(r->match.edge.obs_mask & right_tag);
                auto result = mwpm_.shatter_blossom_and_extract_matches(r);
                result.obs_mask &= 1;
                batch->parts.push_back({sb, batch->seeds.size() - sb, cb, batch->cells.size() - cb, result,
                                        left, right, need_probe});
                c.left |= left;
                c.right |= right;
                continue;
            }
            if (r->match.edge.loc_from != &ns[u]) continue;
            c.left |= bool(r->match.edge.obs_mask & left_tag);
            c.right |= bool(r->match.edge.obs_mask & right_tag);
            r->do_op_for_each_node_in_total_area([&](bb::DetectorNode* n) {
                auto radius = n->local_radius().y_intercept();
                if (radius < 0 || radius > INT32_MAX) throw std::logic_error("Invalid local dual support");
                c.cells.push_back({uint32_t(lo + (n - ns.data())), int(radius)});
            });
        }
        for (auto u : ids_)
            if (auto* r = ns[u].region_that_arrived_top)
                c.result += mwpm_.shatter_blossom_and_extract_matches(r);
        c.result.obs_mask &= 1;
        CHARGE(extract, extraction_ns);
    }
};
