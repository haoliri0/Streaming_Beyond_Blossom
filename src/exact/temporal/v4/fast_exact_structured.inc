// Included inside the fast certificate decoder's private namespace.
// The structured native matcher is used only for an independent leaf. Its
// compact pool provides exact local dual radii for untouched singleton pairs.
struct UnsupportedLeafGrid {};
class StructuredLeaf {
    using Seed = bb::structured::PredecodeSeed;
    using Grid = bb::structured::OneHopPredecoder::Grid;
    using Address = LeafAddress;
    std::shared_ptr<LeafGeometry> geometry_;
    static_assert(sizeof(Address) == 8);
    std::array<Grid*, 2> uniform_grid_{};
    std::array<std::vector<Grid*>, 2> mixed_grids_;
    Grid* referenced_grid(const Address& a) const {
        return uniform_grid_[a.component] ? uniform_grid_[a.component] : mixed_grids_[a.component][a.rank];
    }
    std::vector<Address>& address_ = geometry_->addresses;
    std::array<std::vector<uint32_t>, 2>& original_ = geometry_->original;
    std::vector<uint32_t> selected_;
    int only_css_ = -1, witness_mode_ = 0;
    bool dense_component_ids_ = false;
    uint32_t coordinate(int c, uint32_t local) const {
        return dense_component_ids_ ? local : original_[c][local];
    }
    size_t candidate_nodes_ = 0;
    std::array<std::vector<uint64_t>, 2> seeds_;
    std::array<std::vector<Seed>, 2> prepared_;
    std::array<std::unique_ptr<bb::structured::Mwpm>, 2> solvers_;
    FastExactDecoder::Stats& counts;
    bool packed_ = false;
    std::vector<uint8_t> changed_;
    std::vector<uint32_t> changed_indices_;
    bool early_cleanup_ = false, quick_single_ = false;
    std::vector<uint8_t> retained_;
    std::vector<uint64_t> residual_ids_;
    std::array<std::vector<uint32_t>, 2> original_rank_, residual_rank_;
    std::vector<Seed> warm_residual_;
    std::array<std::vector<size_t>, 2> halo_frontiers_;
    int peel_halo_ = 1;
    bool reuse_warm_ = false, native_onehop_ = false, native_residual_ = false, bound_input_ = false;
    int sparse_ppm_ = 1000000;

#ifdef FAST_EXACT_SPARSE_WARM
#include "fast_exact_sparse.inc"
#endif
    void run_timeline(bb::structured::Mwpm& m) {
#ifdef FAST_EXACT_EVENT_AUDIT
        audit_structured_timeline(m, counts.leaf_events);
#else
        m.process_bound_timeline(false, true, false);
#endif
    }
    static void singleton(Batch& out, uint32_t u, int ru, uint32_t v, int rv, uint64_t mask) {
#ifdef FAST_EXACT_INLINE_PARTS
        auto& p = out.parts.emplace_back(u, 1 + int(v != UINT32_MAX), v, size_t(ru),
                                         bb::MatchingResult{mask & 1, int64_t(ru) + rv},
                                         bool(mask & left_tag), bool(mask & right_tag), false);
        p.direct = true;
#else
        const size_t sb = out.seeds.size(), cb = out.cells.size();
        out.seeds.push_back(u);
        out.cells.push_back({u, ru});
        if (v != UINT32_MAX) {
            out.seeds.push_back(v);
            out.cells.push_back({v, rv});
        }
        const size_t n = out.seeds.size() - sb;
        out.parts.push_back({sb,
                             n,
                             cb,
                             n,
                             {mask & 1, int64_t(ru) + rv},
                             bool(mask & left_tag),
                             bool(mask & right_tag),
                             false});
#endif
    }

    void extract(bb::structured::Mwpm& mwpm, int component, int lo, Batch& out) {
        using namespace bb::structured;
        auto source = [&](uint32_t local) { return uint32_t(lo) + coordinate(component, local); };
        auto& pre = mwpm.predecoder;
        const auto seeds = pre.seed_view.storage;
        auto emit_seed = [&](size_t i) {
            const auto& a = seeds[i];
            if (a.mate < i) return;
            const bool boundary = a.mate == PredecodeSeed::BOUNDARY;
            const uint64_t mask = a.grid->observables[a.cell][a.match_slot];
            singleton(out, source(a.detector_id), a.radius,
                      boundary ? UINT32_MAX : source(seeds[a.mate].detector_id),
                      boundary ? 0 : seeds[a.mate].radius, mask);
        };
        if (pre.complete) {
            for (size_t i = 0; i < seeds.size(); ++i)
                emit_seed(i);
            pre.result_pending = false;
            return;
        }
        auto& pool = *mwpm.flooder.regions;
        bool borrowed = pool.has_borrowed_seeds();
        if (borrowed) {
            changed_.assign(seeds.size(), 0);
            changed_indices_.clear();
            auto mark = [&](uint32_t i) {
                if (!changed_[i] && early_cleanup_) changed_indices_.push_back(i);
                changed_[i] = 1;
            };
            for (auto id : pool.changed_initial_seeds()) {
                uint32_t i = id - 1;
                mark(i);
                if (seeds[i].mate < seeds.size()) mark(seeds[i].mate);
            }
        }
        auto release_borrowed = [&](size_t i) {
            const auto& a = seeds[i];
            a.grid->collision_states[a.cell] = {0, NO_REGION};
            pool.finish_borrowed_seed(RegionId(i + 1));
        };
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (borrowed && !changed_[i]) {
                emit_seed(i);
                // Both terminal ranks of every touched initial match were
                // marked above. Unmarked endpoints never belong to a blossom
                // the remaining shatter calls can materialize.
                if (early_cleanup_) release_borrowed(i);
                continue;
            }
            const RegionId id = RegionId(i + 1);
            auto& node = mwpm.flooder.graph.node(seeds[i].detector_id);
            if (!borrowed && pool.is_unchanged_seed(id)) {
                const auto cached = pool.seed_extraction(id);
                if (cached.mate == NO_REGION || id < cached.mate) {
                    const bool boundary = cached.mate == NO_REGION;
                    singleton(out, source(node.detector_id), cached.radius,
                              boundary ? UINT32_MAX : source(pool.seed_node(cached.mate)->detector_id),
                              boundary ? 0 : pool.seed_extraction(cached.mate).radius, cached.obs_mask);
                }
                if (pool.is_seed_node_deferred(id))
                    node.grid_component->collision_states[node.grid_cell] = {0, NO_REGION};
                else
                    node.reset();
                pool.release_unchanged_seed(id);
                continue;
            }
            if (!node.region_that_arrived) continue;
            auto* r = node.top_region();
            size_t sb = out.seeds.size(), cb = out.cells.size();
            auto collect = [&](GraphFillRegion* top) {
                top->do_op_for_each_descendant_and_self([&](GraphFillRegion* region) {
                    if (region->blossom_children.empty())
                        out.seeds.push_back(source(region->shell_area[0]->detector_id));
                    for (auto* n : region->shell_area) {
                        auto radius = n->local_radius().y_intercept();
                        if (radius < 0 || radius > INT32_MAX)
                            throw std::logic_error("Invalid structured dual radius");
                        out.cells.push_back({source(n->detector_id), int(radius)});
                    }
                });
            };
            collect(r);
            if (r->match.region) collect(r->matched_region());
            uint64_t mask = r->match.edge.obs_mask;
            auto score = mwpm.shatter_blossom_and_extract_matches(r);
            score.obs_mask &= 1;
            out.parts.push_back({sb, out.seeds.size() - sb, cb, out.cells.size() - cb, score,
                                 bool(mask & left_tag), bool(mask & right_tag), false});
        }
        if (borrowed) {
            if (early_cleanup_)
                for (auto i : changed_indices_)
                    release_borrowed(i);
            else
                for (size_t i = 0; i < seeds.size(); ++i)
                    release_borrowed(i);
            pool.finish_borrowed_seeds();
        }
        if (!seeds.empty()) pool.mark_completed_shot();
    }

#ifdef FAST_EXACT_PEEL_LEAVES
    void prepare_residual(int c) {
        auto& m = *solvers_[c];
        if (!reuse_warm_) {
            m.predecoder.prepare(m.flooder.graph, residual_ids_, {});
#ifdef SBB_SHARED_MASK_KERNEL
            if (auto* grid = m.single_predecode_grid())
                grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
            m.prepare_bound_timeline(true, false, packed_);
            return;
        }
        auto& pre = m.predecoder;
        pre.reset();
        warm_residual_.clear();
        auto& orig = prepared_[c];
        auto& ids = residual_rank_[c];
        for (auto k : residual_ids_) {
            warm_residual_.push_back(orig[original_rank_[c][k] - 1]);
            ids[k] = warm_residual_.size();
        }
        pre.bind_seeds_inactive(warm_residual_);
        bool complete = true;
        for (size_t i = 0; i < warm_residual_.size(); ++i) {
            auto& a = warm_residual_[i];
            if (a.mate < orig.size()) {
                uint32_t id = ids[orig[a.mate].detector_id];
                a.mate = id ? id - 1 : Seed::UNMATCHED;
            }
            if (a.mate == Seed::UNMATCHED) {
                complete = false;
                continue;
            }
            if (a.mate < i) continue;
            pre.result.weight += a.grid->weights[a.cell][a.match_slot];
            pre.result.obs_mask ^= a.grid->observables[a.cell][a.match_slot];
        }
        for (auto k : residual_ids_)
            ids[k] = 0;
        pre.complete = complete;
        pre.result_pending = complete;
        m.prepare_bound_timeline(false, false, packed_);
    }
#include "fast_exact_islands.inc"
#include "fast_exact_isolated.inc"
    // Extract the exact residual matching while singleton certificates stay
    // outside the native pool. A source collision or negative inter-component
    // edge slack reintroduces both endpoints of the offending singleton match.
    void finish_local(int c, int lo, Batch& out) {
        auto& m = *solvers_[c];
        auto& pre = m.predecoder;
        auto& original = prepared_[c];
        auto& ranks = active_ranks_[c];
        retained_.resize(original.size());
        residual_ids_.clear();
        for (size_t i = 0; i < original.size(); ++i)
            retained_[i] = original[i].mate != Seed::UNMATCHED;
        auto withdraw = [&](size_t i) {
            retained_[i] = 0;
            if (original[i].mate < original.size()) retained_[original[i].mate] = 0;
        };
        if (peel_halo_) {
            auto& frontier = halo_frontiers_[0];
            frontier.clear();
            for (size_t i = 0; i < original.size(); ++i)
                if (!retained_[i]) frontier.push_back(i);
            if (native_onehop_)
                for (size_t i = 0; i < original.size(); ++i)
                    ranks[original[i].detector_id] = i + 1;
            for (int h = 0; h < peel_halo_ && !frontier.empty(); ++h) {
                auto& next = halo_frontiers_[1];
                next.clear();
                auto include = [&](uint32_t j) {
                    if (!retained_[j]) return;
                    withdraw(j);
                    next.push_back(j);
                    if (original[j].mate < original.size()) next.push_back(original[j].mate);
                };
                for (auto i : frontier) {
                    if (native_onehop_) {
                        auto u = original[i].detector_id;
                        for (auto e : topology_[local_shape_[c][u]].arcs)
                            if (auto id = ranks[u + e.delta]) include(id - 1);
                    } else {
                        auto& star = nearby_[i];
                        for (int k = 0; k < star.n; ++k)
                            include(contacts_[star.begin + k].rank);
                    }
                }
                frontier.swap(next);
            }
            if (native_onehop_)
                for (const auto& s : original)
                    ranks[s.detector_id] = 0;
        }
        size_t residual = 0;
        for (auto x : retained_)
            residual += !x;
        if (residual * 4 > original.size() * 3) {
            START_CLOCK(tm);
            m.prepare_bound_timeline(false, false, packed_);
            CHARGE(tm, predecode_ns);
            START_CLOCK(tl);
            run_timeline(m);
            CHARGE(tl, timeline_ns);
            START_CLOCK(ex);
            extract(m, c, lo, out);
            CHARGE(ex, extraction_ns);
            return;
        }
        for (size_t i = 0; i < original.size(); ++i) {
            if (retained_[i])
                ranks[original[i].detector_id] = i + 1;
            else
                residual_ids_.push_back(original[i].detector_id);
        }
        size_t pb = out.parts.size(), sb = out.seeds.size(), cb = out.cells.size();
        auto reopen = [&](size_t i) {
            retained_[i] = 0;
            ranks[original[i].detector_id] = 0;
            residual_ids_.push_back(original[i].detector_id);
            if (original[i].mate < original.size()) {
                auto j = original[i].mate;
                retained_[j] = 0;
                ranks[original[j].detector_id] = 0;
                residual_ids_.push_back(original[j].detector_id);
            }
        };
        if (island_repair_)
            solve_islands(c, lo, out, pb, sb, cb);
        else
            for (;;) {
                auto count = residual_ids_.size();
                out.parts.resize(pb);
                out.seeds.resize(sb);
                out.cells.resize(cb);
                START_CLOCK(tm);
                prepare_residual(c);
                CHARGE(tm, predecode_ns);
                START_CLOCK(tl);
                run_timeline(m);
                CHARGE(tl, timeline_ns);
                START_CLOCK(ex);
                extract(m, c, lo, out);
                out.visit_cells(pb, [&](Cell cell) {
                    auto u = address_[cell.id - lo].rank;
                    if (auto rank = ranks[u]) reopen(rank - 1);
                    const auto& shape = topology_[local_shape_[c][u]];
#if defined(__AVX512F__) && defined(FAST_EXACT_COMPACT_CONTACTS)
                    if (gather_ && shape.arcs.size() <= 16) {
                        auto offsets = _mm512_loadu_si512(shape.offsets.data());
                        auto values = _mm512_i32gather_epi32(offsets, ranks.data() + u, 4);
                        unsigned mask = _mm512_cmpneq_epi32_mask(values, _mm512_setzero_si512());
                        mask &= (1u << shape.arcs.size()) - 1;
                        while (mask) {
                            unsigned j = std::countr_zero(mask);
                            mask &= mask - 1;
                            auto e = shape.arcs[j];
                            auto rank = ranks[u + e.delta];
                            // A preceding reopening may have removed this terminal or its mate.
                            if (rank && int64_t(original[rank - 1].radius) + cell.radius > e.weight)
                                reopen(rank - 1);
                        }
                        return;
                    }
#endif
                    for (auto e : shape.arcs)
                        if (auto rank = ranks[u + e.delta];
                            rank && int64_t(original[rank - 1].radius) + cell.radius > e.weight)
                            reopen(rank - 1);
                });
                CHARGE(ex, extraction_ns);
                if (count == residual_ids_.size()) break;
            }
        START_CLOCK(ex);
        for (size_t i = 0; i < original.size(); ++i)
            if (retained_[i]) {
                const auto& a = original[i];
                ranks[a.detector_id] = 0;
                if (a.mate < i) continue;
                bool boundary = a.mate == Seed::BOUNDARY;
                singleton(out, uint32_t(lo) + coordinate(c, a.detector_id), a.radius,
                          boundary ? UINT32_MAX : uint32_t(lo) + coordinate(c, original[a.mate].detector_id),
                          boundary ? 0 : original[a.mate].radius, a.grid->observables[a.cell][a.match_slot]);
            }
        CHARGE(ex, extraction_ns);
    }
#endif

#ifdef FAST_EXACT_METRIC_LEAVES
#include "fast_exact_metric.inc"
#endif
    void native_input(const std::vector<uint32_t>& ids, int lo, Batch& out) {
        out.clear();
        ++counts.native_leaves;
        if (bound_input_) {
            for (int c = 0; c < 2; ++c) {
                if (solvers_[c]) solvers_[c]->predecoder.reset();
                prepared_[c].clear();
            }
            START_CLOCK(input);
            try {
                for (auto id : ids) {
                    const auto& a = address_[id - lo];
                    auto* grid = referenced_grid(a);
                    auto& active = grid->predecode.active[a.cell];
                    if (active) throw std::invalid_argument("Duplicate native leaf input");
                    auto& list = prepared_[a.component];
                    auto& seed = list.emplace_back(Seed{a.rank, a.cell});
                    seed.grid = grid;
                    active = list.size();
                }
            } catch (...) {
                for (const auto& list : prepared_)
                    for (const auto& seed : list)
                        seed.grid->predecode.active[seed.cell] = 0;
                throw;
            }
            CHARGE(input, predecode_ns);
            for (int c = 0; c < 2; ++c)
                if (!prepared_[c].empty()) {
                    auto& m = *solvers_[c];
                    START_CLOCK(pre);
                    m.predecoder.bind_seeds(prepared_[c], false);
#ifdef SBB_SHARED_MASK_KERNEL
                    if (auto* grid = m.single_predecode_grid())
                        grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
                    m.prepare_bound_timeline(true, false, packed_);
                    CHARGE(pre, predecode_ns);
                    START_CLOCK(tl);
                    run_timeline(m);
                    CHARGE(tl, timeline_ns);
                    START_CLOCK(ex);
                    extract(m, c, lo, out);
                    CHARGE(ex, extraction_ns);
                }
            return;
        }
        for (auto& v : seeds_)
            v.clear();
        for (auto id : ids) {
            auto& addr = address_[id - lo];
            seeds_[addr.component].push_back(addr.rank);
        }
        for (int c = 0; c < 2; ++c) {
            if (seeds_[c].empty()) continue;
            auto& m = *solvers_[c];
            START_CLOCK(pre);
            m.predecoder.prepare(m.flooder.graph, seeds_[c], {});
#ifdef SBB_SHARED_MASK_KERNEL
            if (auto* grid = m.single_predecode_grid())
                grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
            m.prepare_bound_timeline(true, false, packed_);
            CHARGE(pre, predecode_ns);
            START_CLOCK(tl);
            run_timeline(m);
            CHARGE(tl, timeline_ns);
            START_CLOCK(ex);
            extract(m, c, lo, out);
            CHARGE(ex, extraction_ns);
        }
    }

public:
    StructuredLeaf(const Graph& g, int a, int b, const bb::MatchingGraph& full,
                   FastExactDecoder::Stats& stats, LeafBinding* binding, int only_css = -1,
                   size_t candidate_nodes = 0, int spatial_axis = 0)
        : geometry_(binding ? binding->geometry(g, a, b, only_css, spatial_axis)
                            : std::make_shared<LeafGeometry>()),
          only_css_(only_css), candidate_nodes_(candidate_nodes), counts(stats) {
        std::array<bb::StaticGridSpec, 2> specs;
        if (auto* v = std::getenv("FAST_EXACT_EXTRACT_EARLY")) early_cleanup_ = std::stoi(v) != 0;
        if (auto* v = std::getenv("FAST_EXACT_SINGLE_CONTACT")) quick_single_ = std::stoi(v) != 0;
        if (auto* v = std::getenv("FAST_EXACT_PACKED")) packed_ = std::stoi(v) != 0;
        if (auto* v = std::getenv("FAST_EXACT_BOUND_INPUT")) bound_input_ = std::stoi(v) != 0;
#ifdef FAST_EXACT_SPARSE_WARM
        if (auto* v = std::getenv("FAST_EXACT_SPARSE_GATHER")) gather_ = std::stoi(v) != 0;
#endif
        if (auto* v = std::getenv("FAST_EXACT_SPARSE_PPM"))
            sparse_ppm_ = std::clamp(std::stoi(v), 0, 1000000);
        if (auto* v = std::getenv("FAST_EXACT_PEEL_HALO")) peel_halo_ = std::stoi(v);
#ifdef FAST_EXACT_PEEL_LEAVES
        if (auto* v = std::getenv("FAST_EXACT_ISOLATED")) isolated_mode_ = std::stoi(v);
        if (auto* v = std::getenv("FAST_EXACT_ISOLATED_HALO")) isolated_halo_ = std::stoi(v);
        if (auto* v = std::getenv("FAST_EXACT_ISOLATED_LIMIT")) isolated_limit_ = std::max(0, std::stoi(v));
        if (auto* v = std::getenv("FAST_EXACT_ISLAND_REPAIR")) island_repair_ = std::stoi(v) != 0;
        if (auto* v = std::getenv("FAST_EXACT_ISLAND_LIMIT")) island_limit_ = std::max(1, std::stoi(v));
        if (auto* v = std::getenv("FAST_EXACT_NATIVE_RESIDUAL")) native_residual_ = std::stoi(v) != 0;
#endif
        if (auto* v = std::getenv("FAST_EXACT_REUSE_WARM")) reuse_warm_ = std::stoi(v) != 0;
#ifdef FAST_EXACT_METRIC_LEAVES
        metric_levels_ = 3;
        if (auto* v = std::getenv("FAST_EXACT_METRIC_STEPS")) metric_levels_ = std::stoi(v);
        if (metric_levels_ < 0 || metric_levels_ > 6)
            throw std::invalid_argument("Metric levels must be 0..6");
#endif
        for (auto& s : specs) {
            s.distance = g.distance;
            s.rounds = b - a - 1;
            s.rotated = true;
            if (auto* v = std::getenv("FAST_EXACT_GRID_SIMD")) {
                std::string mode(v);
                if (mode == "avx512")
                    s.simd = bb::GridSimd::avx512;
                else if (mode == "avx512vl")
                    s.simd = bb::GridSimd::avx512vl;
                else if (mode == "avx2")
                    s.simd = bb::GridSimd::avx2;
                else if (mode != "scalar")
                    throw std::invalid_argument("Unknown structured grid SIMD setting");
            }
        }
        for (int t = a; t < b; ++t)
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                auto [x, y] = g.xy(u);
                uint32_t c = ((x + y) / 2) & 1;
                if (!geometry_->ready) {
                    address_.push_back({c, uint32_t(original_[c].size())});
                    original_[c].push_back(u - g.offset(a));
                }
                specs[c].coordinates.push_back({x, y, t - a});
            }
        dense_component_ids_ = original_[0].empty() || original_[1].empty();
        for (size_t c = 0; c < 2; ++c) {
            if (original_[c].empty() || (only_css_ >= 0 && c != size_t(only_css_))) continue;
            bb::structured::MatchingGraph graph(original_[c].size(), 1, g.scale);
            for (size_t k = 0; k < original_[c].size(); ++k) {
                const auto& from = full.nodes[original_[c][k]];
                auto& to = graph.nodes[k];
                for (size_t j = 0; j < from.neighbors.size(); ++j) {
                    auto* v = from.neighbors[j];
                    if (v) {
                        auto p = address_[v - full.nodes.data()];
                        if (p.component != c) throw UnsupportedLeafGrid{};
                        to.neighbors.push_back(&graph.nodes[p.rank]);
                    } else
                        to.neighbors.push_back(nullptr);
                    to.neighbor_weights.push_back(from.neighbor_weights[j]);
                    to.neighbor_observables.push_back(from.neighbor_observables[j]);
                }
            }
            try {
                graph.configure_grid(specs[c]);
            } catch (const std::invalid_argument& e) {
                if (std::string_view(e.what()).find("unavailable on this CPU/compiler") !=
                    std::string_view::npos)
                    throw;
                throw UnsupportedLeafGrid{};
            }
            solvers_[c] =
                std::make_unique<bb::structured::Mwpm>(bb::structured::GraphFlooder(std::move(graph)));
            solvers_[c]->configure_predecode(true);
#ifdef SBB_SHARED_MASK_KERNEL
            for (auto& grid : solvers_[c]->flooder.graph.grid->components) {
                if (auto* v = std::getenv("FAST_EXACT_MASK_STRATEGY")) grid->mask_strategy = std::stoi(v);
                if (auto* v = std::getenv("FAST_EXACT_SPARSE_LIMIT")) grid->sparse_limit = std::stoi(v);
            }
#endif
#ifdef FAST_EXACT_SHARED_GRID
            if (binding) binding->share(g, a, b, c, *solvers_[c], spatial_axis);
#ifdef SBB_WITNESS
            if (auto* v = std::getenv("FAST_EXACT_WITNESS")) witness_mode_ = std::stoi(v);
            for (auto& grid : solvers_[c]->flooder.graph.grid->components)
                grid->witness_mode = witness_mode_;
#endif
#endif
#ifdef FAST_EXACT_SPARSE_WARM
            if (geometry_->ready)
                active_ranks_[c].resize(original_[c].size());
            else
                cache_topology(c);
#ifdef FAST_EXACT_PEEL_LEAVES
            if (reuse_warm_) {
                original_rank_[c].resize(original_[c].size());
                residual_rank_[c].resize(original_[c].size());
            }
#endif
#ifdef FAST_EXACT_METRIC_LEAVES
            if (metric_levels_) build_balls(g, c, a, b);
#endif
#endif
            for (uint32_t k = 0; k < original_[c].size(); ++k) {
                auto& addr = address_[original_[c][k]];
                auto& node = solvers_[c]->flooder.graph.node(k);
                if (!k)
                    uniform_grid_[c] = node.grid_component;
                else if (uniform_grid_[c] && uniform_grid_[c] != node.grid_component) {
                    mixed_grids_[c].assign(original_[c].size(), uniform_grid_[c]);
                    uniform_grid_[c] = nullptr;
                }
                if (!uniform_grid_[c]) mixed_grids_[c][k] = node.grid_component;
                if (geometry_->ready) {
                    if (addr.cell != node.grid_cell)
                        throw std::logic_error("Inconsistent shared static-grid address");
                } else
                    addr.cell = node.grid_cell;
            }
        }
        geometry_->ready = true;
    }

    void solve_piece(const std::vector<uint32_t>& incoming, int lo, Batch& out) {
        if (only_css_ >= 0) {
            selected_.clear();
            for (auto id : incoming)
                if (address_[id - lo].component == uint32_t(only_css_)) selected_.push_back(id);
        }
        const auto& ids = only_css_ >= 0 ? selected_ : incoming;
#ifndef FAST_EXACT_DIRECT_SEEDS
        native_input(ids, lo, out);
        return;
#else
#ifdef FAST_EXACT_SPARSE_WARM
        native_onehop_ = int64_t(ids.size()) * 1000000 >
                         int64_t(sparse_ppm_) * (candidate_nodes_ ? candidate_nodes_
                                                 : only_css_ >= 0 ? original_[only_css_].size()
                                                                  : address_.size());
#ifdef FAST_EXACT_PEEL_LEAVES
        if (isolated_mode_ == 2 || (isolated_mode_ == 1 && !native_onehop_)) {
            out.clear();
            ++counts.sparse_leaves;
            for (auto& v : seeds_)
                v.clear();
            for (auto id : ids) {
                const auto& a = address_[id - lo];
                seeds_[a.component].push_back(a.rank);
            }
            for (int c = 0; c < 2; ++c)
                if (!seeds_[c].empty()) solve_isolated(c, lo, out);
            return;
        }
#endif
        if (native_onehop_) {
            if (!native_residual_) {
                native_input(ids, lo, out);
                return;
            }
            ++counts.native_leaves;
        } else
            ++counts.sparse_leaves;
#endif
#endif
        out.clear();
#ifdef FAST_EXACT_DIRECT_SEEDS
        START_CLOCK(scatter);
        for (int c = 0; c < 2; ++c) {
            if (solvers_[c]) solvers_[c]->predecoder.reset();
            prepared_[c].clear();
        }
        try {
            for (auto id : ids) {
                const auto& a = address_[id - lo];
                auto* grid = referenced_grid(a);
#ifndef FAST_EXACT_SPARSE_WARM
                auto& active = grid->predecode.active[a.cell];
                if (active) throw std::invalid_argument("Duplicate structured detection event");
#endif
                auto& v = prepared_[a.component];
                Seed seed{a.rank, a.cell};
                seed.grid = grid;
                v.push_back(seed);
#ifndef FAST_EXACT_SPARSE_WARM
                active = uint32_t(v.size());
#endif
            }
        } catch (...) {
            for (auto& v : prepared_)
                for (const auto& seed : v)
                    seed.grid->predecode.active[seed.cell] = 0;
            throw;
        }
        CHARGE(scatter, predecode_ns);
#else
        for (auto& v : seeds_)
            v.clear();
        for (auto id : ids) {
            auto& p = address_[id - lo];
            seeds_[p.component].push_back(p.rank);
        }
#endif
        for (int c = 0; c < 2; ++c) {
#ifdef FAST_EXACT_DIRECT_SEEDS
            if (prepared_[c].empty()) continue;
#else
            if (seeds_[c].empty()) continue;
#endif
            auto& m = *solvers_[c];
            START_CLOCK(pre);
#ifdef FAST_EXACT_DIRECT_SEEDS
#ifdef FAST_EXACT_SPARSE_WARM
            if (native_onehop_) {
                m.predecoder.bind_seeds(prepared_[c]);
                auto* grid = m.single_predecode_grid();
#ifdef SBB_SHARED_MASK_KERNEL
                if (grid) grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
                m.predecoder.run(grid);
                m.predecoder.clear_cell_state();
            } else {
                m.predecoder.bind_seeds_inactive(prepared_[c]);
                warm_singletons(c);
            }
#ifdef FAST_EXACT_PEEL_LEAVES
            if (reuse_warm_)
                for (size_t i = 0; i < prepared_[c].size(); ++i)
                    original_rank_[c][prepared_[c][i].detector_id] = i + 1;
#endif
#ifdef FAST_EXACT_METRIC_LEAVES
            if (metric_levels_ && !m.predecoder.complete) {
                CHARGE(pre, predecode_ns);
                finish_metric(c, lo, out);
                continue;
            }
#endif
#ifdef FAST_EXACT_PEEL_LEAVES
            if (!m.predecoder.complete) {
                CHARGE(pre, predecode_ns);
                finish_local(c, lo, out);
                continue;
            }
#endif
#else
            m.predecoder.bind_seeds(prepared_[c], false);
#endif
#else
            m.predecoder.prepare(m.flooder.graph, seeds_[c], {});
#endif
#ifdef FAST_EXACT_SPARSE_WARM
            m.prepare_bound_timeline(false, false, packed_);
#else
#ifdef SBB_SHARED_MASK_KERNEL
            if (auto* grid = m.single_predecode_grid())
                grid->bound_seed_count = m.predecoder.seed_view.active_count();
#endif
            m.prepare_bound_timeline(true, false, packed_);
#endif
            CHARGE(pre, predecode_ns);
            START_CLOCK(timeline);
            run_timeline(m);
            CHARGE(timeline, timeline_ns);
            START_CLOCK(ext);
            extract(m, c, lo, out);
            CHARGE(ext, extraction_ns);
        }
    }
    void solve(const std::vector<uint32_t>& incoming, int lo, Batch& out) {
        solve_piece(incoming, lo, out);
#ifdef SBB_WITNESS
        if (witness_mode_ > 1)
            for (auto& m : solvers_)
                if (m)
                    for (auto& grid : m->flooder.graph.grid->components) {
                        counts.witness_queries += grid->witness_attempt;
                        counts.witness_hits += grid->witness_hit;
                        grid->witness_attempt = grid->witness_hit = 0;
                    }
#endif
    }
};

#ifndef FAST_EXACT_MAX_GRID_DISTANCE
#define FAST_EXACT_MAX_GRID_DISTANCE 61
#endif
class LeafPlan {
    std::unique_ptr<Plan> ordinary_;
    std::unique_ptr<StructuredLeaf> grid_;
    std::vector<uint8_t> selected_type_;
    std::vector<uint32_t> selected_;

public:
    LeafPlan(const Graph& g, int a, int b, FastExactDecoder::Stats& counts, LeafBinding* binding,
             int only_css = -1) {
        bool spatial = only_css >= 2;
        size_t candidates = 0;
        if (spatial) {
            int axis = (only_css - 2) / 2, side = (only_css - 2) & 1;
            for (int u = g.offset(a); u < g.offset(b); ++u) {
                bool selected = (g.xy(u)[axis] > g.distance) == side;
                selected_type_.push_back(selected);
                candidates += selected;
            }
        }
        ordinary_ = std::make_unique<Plan>(g, a, b, counts, nullptr, selected_type_);
        // Synthetic arbitrary-graph fixtures use the general decoder.
        const int64_t area = int64_t(g.distance) * g.distance;
        const int64_t small = (area - 1) / 2, large = area / 2;
        int head = g.offset(1), bulk = g.rounds > 1 ? g.offset(2) - head : 0;
        bool full = (head == small || head == large) && bulk == area - 1;
        bool projected = (head == 0 || head == bulk) && (bulk == small || bulk == large);
#ifdef FAST_EXACT_EVEN_GRID
        bool registered = (g.distance % 2 || g.distance <= 20);
#else
        bool registered = g.distance % 2;
#endif
        if (g.distance >= 3 && registered && g.distance <= FAST_EXACT_MAX_GRID_DISTANCE && g.rounds > 1 &&
            (full || projected)) {
            try {
                grid_ = std::make_unique<StructuredLeaf>(g, a, b, ordinary_->graph(), counts, binding,
                                                         spatial ? -1 : only_css, candidates,
                                                         spatial ? 1 + (only_css - 2) / 2 : 0);
                ordinary_.reset();
            } catch (const UnsupportedLeafGrid&) {
                // Equal detector counts alone do not establish CSS or stencil geometry.
            }
        }
        if (ordinary_ && only_css >= 0 && !spatial) {
            for (int u = g.offset(a); u < g.offset(b); ++u) {
                auto [x, y] = g.xy(u);
                selected_type_.push_back((((x + y) / 2) & 1) == only_css);
            }
        }
    }
    void solve(const std::vector<uint32_t>& seeds, int lo, Cert& c, Batch* batch, bool trusted) {
        const auto* events = &seeds;
        if (!selected_type_.empty()) {
            selected_.clear();
            for (auto u : seeds)
                if (selected_type_[u - lo]) selected_.push_back(u);
            events = &selected_;
        }
        if (grid_)
            grid_->solve(*events, lo, *batch);
        else
            ordinary_->solve(*events, lo, c, batch, trusted);
    }
};
