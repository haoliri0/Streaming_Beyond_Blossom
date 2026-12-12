#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "graph.h"
#include "cadence.h"
#include "exact_accounting.h"
#include "lazy/cut_hook.h"
#include "lazy/epoch_storage.h"
#include "lazy/rolling_seam.h"
#include "lazy/leaf_plan.h"
#include <map>
#include "beyond_blossom/unstructured/matcher/mwpm.h"

namespace sbb {

// Block fusion on BB's actual sparse-blossom state. DetectorNode addresses are
// stable for the entire shot. Only adjacency incident to a cut is exchanged.
// The known decoding graph can be built before any syndrome arrives.
enum class FusionKernel {
    original,
    lazy,
    compact,
    local,
    flat,
    tight,
    two_hop,
    indexed,
    periodic,
    sparse,
    early_credit,
    structured_leaf,
    vector_scan,
    word_scan,
    bulk_release,
    epoch_release
};
template <bool incremental_result, FusionKernel kernel = FusionKernel::original> class BlockFusionDecoder {
    friend class ParallelNativeFusion;
    friend class PipelinedNativeFusion;
    static constexpr bool lazy_seams = kernel >= FusionKernel::lazy;
    static constexpr bool compact_seeds = kernel >= FusionKernel::compact;
    static constexpr bool local_leaf = kernel >= FusionKernel::local;
    static constexpr bool flat_leaf = kernel >= FusionKernel::flat;
    static constexpr bool tight_seams = kernel >= FusionKernel::tight;
    static constexpr bool two_hop = kernel >= FusionKernel::two_hop;
    static constexpr bool occupancy = kernel >= FusionKernel::indexed;
    static constexpr bool implicit = kernel >= FusionKernel::periodic;
    static constexpr bool sparse_nodes = kernel >= FusionKernel::sparse;
    static constexpr bool early_credit = kernel >= FusionKernel::early_credit;
    static constexpr bool structured_leaf = kernel == FusionKernel::structured_leaf;
    static constexpr bool vector_scan = kernel == FusionKernel::vector_scan;
    static constexpr bool word_scan = kernel == FusionKernel::word_scan;
    static constexpr bool use_epoch = kernel == FusionKernel::epoch_release;
#ifdef SBB_NATIVE_ROLLING_SEAMS
    static constexpr bool rolling_seams = use_epoch;
#else
    static constexpr bool rolling_seams = false;
#endif
#ifndef SBB_EPOCH_REGION_STORAGE
    static_assert(!use_epoch, "Epoch release requires a consistent region storage build");
#endif
    static constexpr bool bulk_release = kernel >= FusionKernel::bulk_release;
    struct NoBinding {
        explicit NoBinding(const lazy::Bands*) {}
    };
    using Node = beyond_blossom::DetectorNode;
    using Region = beyond_blossom::GraphFillRegion;
    using Mask = beyond_blossom::obs_int;
    using Weight = beyond_blossom::weight_int;
    static constexpr Mask left_stub = Mask{1} << 62;
    static constexpr Mask right_stub = Mask{1} << 63;

    struct Adjacency {
        std::vector<Node*> neighbors;
        std::vector<Weight> weights;
        std::vector<Mask> masks;

        void append(Node* neighbor, Weight w, Mask obs) {
            neighbors.push_back(neighbor);
            weights.push_back(w);
            masks.push_back(obs);
        }
    };

    struct Patch {
        Node* node;
        Mask stub;
        Adjacency alternative;
        bool swapped = false;
        uint32_t id = 0;

        void exchange() {
            node->neighbors.swap(alternative.neighbors);
            node->neighbor_weights.swap(alternative.weights);
            node->neighbor_observables.swap(alternative.masks);
        }
    };

    struct Cut {
        std::vector<Patch> patches;
        bool installed = false;

        std::vector<int> by_cell, touched;
        Node* first = nullptr;
        Node* split = nullptr;
        uint32_t first_id = 0, split_id = 0;

        void activate(const Node* n) { activate_index(by_cell[n - first]); }
        void activate_id(uint32_t id) { activate_index(by_cell[id - first_id]); }
        void activate_index(int i) {
            if (i < 0 || patches[i].swapped) return;
            touched.push_back(i);
            if constexpr (!implicit) patches[i].exchange();
            patches[i].swapped = true;
        }

        lazy::Band band() {
            if constexpr (sparse_nodes) {
                lazy::Band b;
                b.owner = this;
                b.first_id = first_id;
                b.end_id = first_id + by_cell.size();
                b.split_id = split_id;
                b.activate_id = [](void* c, uint32_t id) { static_cast<Cut*>(c)->activate_id(id); };
                return b;
            }
            return {first, first + by_cell.size(), this,
                    [](void* c, const Node* n) { static_cast<Cut*>(c)->activate(n); }, split};
        }

        void exchange() {
            if constexpr (lazy_seams) {
                if (installed) {
                    for (auto i : touched) {
                        if constexpr (!implicit) patches[i].exchange();
                        patches[i].swapped = false;
                    }
                } else {
                    touched.clear();
                }
            } else {
                for (auto& p : patches)
                    p.exchange();
            }
            installed = !installed;
        }
    };

    struct EmptyEpoch {};
    [[no_unique_address]] std::conditional_t<use_epoch, lazy::EpochStorage, EmptyEpoch> epoch_;
    const Graph& model_;
    lazy::Topology topology_;
    lazy::SparseNodes pool_;
    beyond_blossom::Mwpm mwpm_;
    std::vector<Cut> cuts_;
    struct NoRolling {};
    [[no_unique_address]] std::conditional_t<rolling_seams, lazy::RollingSeam::Registry, NoRolling>
        seam_registry_;
    struct RollingState {
        std::vector<lazy::RollingSeam> cuts;
        std::vector<uint32_t> block_starts;
    };
    [[no_unique_address]] std::conditional_t<rolling_seams, RollingState, NoRolling> rolling_;
    auto& active_cut(int i) {
        if constexpr (rolling_seams)
            return rolling_.cuts[i];
        else
            return cuts_[i];
    }
    std::vector<uint64_t> history_, leaf_;
    beyond_blossom::MatchingResult result_;
    detail::FusionAccounting accounting_;
    struct Empty {};
    [[no_unique_address]] std::conditional_t<compact_seeds, lazy::Dormant, Empty> compact_;
    uint32_t leaf_start_ = 0;
    size_t reopened_ = 0;
    int oldest_endpoint_blocks_ = 0;
    int next_ = 0, block_ = 0;
    std::vector<int> ends_;
    bool regular_ = true;
    bool finished_ = false;
    bool dirty_ = false;
    std::vector<std::unique_ptr<lazy::LeafPlan>> local_plans_;
    std::vector<lazy::LeafPlan*> leaf_plans_;

    auto& nodes() { return mwpm_.flooder.graph.nodes; }

    void build_graph() {
        auto& ns = nodes();
        std::vector<unsigned> degree(ns.size());
        for (int t = 0; t <= model_.rounds; ++t) {
            model_.for_layer(t, [&](Edge e) {
                if (e.u < 0 || size_t(e.u) >= ns.size() || e.v < -1 ||
                    (e.v >= 0 && size_t(e.v) >= ns.size()) || e.w < 0 || (e.w & 1) || e.obs < 0 || e.obs > 1)
                    throw std::invalid_argument("Fusion requires valid graph edges of nonnegative even "
                                                "weight and at most one observable");
                if (e.v >= 0 && std::abs(model_.time_of(e.u) - model_.time_of(e.v)) > 1)
                    throw std::invalid_argument("Fusion requires time-local edges");
                ++degree[e.u];
                if (e.v >= 0) ++degree[e.v];
            });
        }
        for (size_t i = 0; i < ns.size(); ++i) {
            ns[i].neighbors.reserve(degree[i]);
            ns[i].neighbor_weights.reserve(degree[i]);
            ns[i].neighbor_observables.reserve(degree[i]);
        }
        auto append = [](Node& n, Node* other, Edge e) {
            n.neighbors.push_back(other);
            n.neighbor_weights.push_back(e.w);
            n.neighbor_observables.push_back(e.obs);
            if (!other) {
                if (n.neighbors.size() > 1 && !n.neighbors.front())
                    throw std::invalid_argument("Parallel physical boundary edges");
                std::swap(n.neighbors.front(), n.neighbors.back());
                std::swap(n.neighbor_weights.front(), n.neighbor_weights.back());
                std::swap(n.neighbor_observables.front(), n.neighbor_observables.back());
            }
        };
        for (int t = 0; t <= model_.rounds; ++t) {
            model_.for_layer(t, [&](Edge e) {
                append(ns[e.u], e.v < 0 ? nullptr : &ns[e.v], e);
                if (e.v >= 0) append(ns[e.v], &ns[e.u], e);
            });
        }
    }

    // Replace cut edges of weight w by independent virtual boundary stubs,
    // with nonnegative EVEN weights summing to w. Keeping only the cheapest
    // stub/physical boundary at each node preserves the local optimum and
    // all dual constraints. A mask bit identifies an artificial match.
    void build_cut(Cut& cut, int t) {
        auto& ns = nodes();
        if constexpr (sparse_nodes) {
            cut.first_id = model_.offset(t - 1);
            cut.split_id = model_.offset(t);
            uint32_t end = model_.offset(t + 1);
            cut.by_cell.assign(end - cut.first_id, -1);
            for (uint32_t id = cut.first_id; id < end; ++id) {
                bool prefix = id < cut.split_id;
                if (!topology_.changed(id, prefix ? lazy::Topology::prefix : lazy::Topology::suffix))
                    continue;
                cut.by_cell[id - cut.first_id] = int(cut.patches.size());
                cut.patches.push_back({nullptr, prefix ? right_stub : left_stub, {}, false, id});
            }
            return;
        }
        Node* split = ns.data() + model_.offset(t);
        cut.split = split;
        if constexpr (lazy_seams) {
            cut.first = ns.data() + model_.offset(t - 1);
            cut.by_cell.assign(model_.offset(t + 1) - model_.offset(t - 1), -1);
        }
        for (int i = model_.offset(t - 1); i < model_.offset(t + 1); ++i) {
            auto& n = ns[i];
            const bool prefix = &n < split;
            const Mask tag = prefix ? right_stub : left_stub;
            if constexpr (implicit) {
                if (topology_.changed(i, prefix ? lazy::Topology::prefix : lazy::Topology::suffix)) {
                    cut.by_cell[&n - cut.first] = int(cut.patches.size());
                    cut.patches.emplace_back(Patch{&n, tag, {}, false, uint32_t(i)});
                }
                continue;
            }
            Weight best = std::numeric_limits<Weight>::max();
            Mask mask = 0;
            bool crosses = false;
            for (size_t j = 0; j < n.neighbors.size(); ++j) {
                auto* v = n.neighbors[j];
                auto w = n.neighbor_weights[j];
                if (!v) {
                    best = w; // BB stores the physical boundary in slot 0.
                    mask = n.neighbor_observables[j];
                } else if ((v < split) != prefix) {
                    crosses = true;
                    Weight first = (w / 2) & ~Weight{1};
                    Weight stub = prefix ? first : w - first;
                    if (stub < best) {
                        best = stub;
                        mask = tag;
                    }
                }
            }
            if (!crosses) continue;
            if constexpr (lazy_seams) cut.by_cell[&n - cut.first] = int(cut.patches.size());
            auto& p = cut.patches.emplace_back(Patch{&n, tag, {}, false, uint32_t(i)});
            p.alternative.append(nullptr, best, mask);
            for (size_t j = 0; j < n.neighbors.size(); ++j) {
                auto* v = n.neighbors[j];
                if (v && (v < split) == prefix)
                    p.alternative.append(v, n.neighbor_weights[j], n.neighbor_observables[j]);
            }
        }
    }

    void build_local_plans() {
        auto& ns = nodes();
        const int T = model_.rounds;
        std::map<std::vector<int>, lazy::LeafPlan*> cache;
        for (int k = 0; k < int(ends_.size()); ++k) {
            int t = k ? ends_[k - 1] : 0;
            bool final = ends_[k] == T;
            int end = ends_[k] + int(final);
            std::vector<int> key{t == 0, final};
            for (int p = std::max(0, t - 1); p < std::min(end + 1, T + 1); ++p)
                key.push_back(model_.layer_type(p));
            auto [it, fresh] = cache.emplace(std::move(key), nullptr);
            if (fresh) {
                int base = model_.offset(t), size = model_.offset(end) - base;
                auto plan = std::make_unique<lazy::LeafPlan>(size);
                auto& local = plan->graph.nodes;
                for (int u = 0; u < size; u++) {
                    if constexpr (implicit) {
                        auto side = lazy::Topology::whole;
                        if (k && base + u < model_.offset(t + 1)) side = lazy::Topology::suffix;
                        if (!final && base + u >= model_.offset(end - 1)) side = lazy::Topology::prefix;
                        for (const auto& e : topology_.at(base + u, side)) {
                            if (e.delta != lazy::Topology::boundary &&
                                (u + e.delta < 0 || u + e.delta >= size))
                                throw std::logic_error("Uncut template arc");
                            local[u].neighbors.push_back(
                                e.delta == lazy::Topology::boundary ? nullptr : &local[u + e.delta]);
                            local[u].neighbor_weights.push_back(e.weight);
                            local[u].neighbor_observables.push_back(e.mask);
                        }
                        continue;
                    }
                    Node* global = &ns[base + u];
                    Cut* cut = k && base + u < model_.offset(t + 1)
                                   ? &cuts_[k - 1]
                                   : (!final && base + u >= model_.offset(end - 1) ? &cuts_[k] : nullptr);
                    int i = cut ? cut->by_cell[global - cut->first] : -1;
                    const auto& adj = i >= 0 ? cut->patches[i].alternative.neighbors : global->neighbors;
                    local[u].neighbor_weights =
                        i >= 0 ? cut->patches[i].alternative.weights : global->neighbor_weights;
                    local[u].neighbor_observables =
                        i >= 0 ? cut->patches[i].alternative.masks : global->neighbor_observables;
                    for (auto* v : adj) {
                        if (v && (v < &ns[base] || v >= ns.data() + base + size))
                            throw std::logic_error("uncut edge in local leaf predecoder");
                        local[u].neighbors.push_back(v ? &local[v - &ns[base]] : nullptr);
                    }
                }
                if constexpr (structured_leaf) plan->structured.configure(model_, t, end, plan->graph);
                if constexpr (flat_leaf)
                    if (!plan->structured.available) plan->flat.configure(plan->graph);
                if constexpr (word_scan) plan->flat.configure_words();
                it->second = plan.get();
                local_plans_.push_back(std::move(plan));
            }
            leaf_plans_.push_back(it->second);
        }
    }

    void solve(bool repair) {
        for (;;) {
            auto event = mwpm_.flooder.run_until_next_mwpm_notification();
            if (event.event_type == beyond_blossom::NO_EVENT) break;
            if (repair && event.event_type == beyond_blossom::REGION_HIT_REGION) {
                record_endpoint(event.region_hit_region_event_data.edge.loc_from);
                record_endpoint(event.region_hit_region_event_data.edge.loc_to);
            } else if (repair && event.event_type == beyond_blossom::REGION_HIT_BOUNDARY) {
                record_endpoint(event.region_hit_boundary_event_data.edge.loc_from);
            }
            if constexpr (incremental_result) {
                if (repair && event.event_type == beyond_blossom::REGION_HIT_REGION) {
                    const auto& hit = event.region_hit_region_event_data;
                    // A collision with an outside frozen match is the only way
                    // a repair tree can acquire any still-unaffected old region.
                    if (!hit.region1->alt_tree_node)
                        accounting_.invalidate(hit.region1, leaf_start_, result_);
                    if (!hit.region2->alt_tree_node)
                        accounting_.invalidate(hit.region2, leaf_start_, result_);
                }
            }
            mwpm_.process_event(event);
        }
        if (mwpm_.node_arena.allocated.size() != mwpm_.node_arena.available.size())
            throw std::runtime_error("Unmatched alternating tree at the end of fusion phase");
    }

    // Describes sources touched by a primal repair notification, not every
    // individual memory access in a flooder or a blossom shatter.
    void record_endpoint(const Node* n) {
        if (!n) return;
        if constexpr (rolling_seams) {
            const int earliest = block_ - oldest_endpoint_blocks_;
            if (earliest <= 0) return;
            const uint32_t id = pool_.id(n);
            const auto& begin = rolling_.block_starts;
            if (id >= begin[earliest]) return;
            const auto it = std::upper_bound(begin.begin(), begin.begin() + earliest, id);
            oldest_endpoint_blocks_ = block_ - static_cast<int>(it - begin.begin() - 1);
            return;
        }
        int t = model_.time_of(sparse_nodes ? pool_.id(n) : static_cast<int>(n - nodes().data()));
        int source_block = regular_ ? t / model_.distance
                                    : int(std::upper_bound(ends_.begin(), ends_.end(), t) - ends_.begin());
        oldest_endpoint_blocks_ = std::max(oldest_endpoint_blocks_, block_ - source_block);
    }

    template <class Seam> void fuse(Seam& cut) {
        // Joining two frozen duals is feasible: each cross-edge bound is the
        // sum of its two stub bounds. Every retained matched edge is tight.
        // Remove ONLY matches using this cut and expose their top regions as
        // alternating-tree roots, preserving their blossom hierarchy/radii.
        cut.exchange();
        auto reopen = [&](auto& p) {
            if constexpr (compact_seeds) compact_.materialize_id(p.id, p.stub);
            auto* node = sparse_nodes ? pool_.find(p.id) : p.node;
            if (!node) return;
            Region* r = node->region_that_arrived_top;
            if (!r || r->match.region || !(r->match.edge.obs_mask & p.stub)) return;
            record_endpoint(r->match.edge.loc_from);
            if constexpr (incremental_result) accounting_.invalidate(r, leaf_start_, result_);
            r->match.clear(); // Also deduplicates repeated nodes of one root.
            auto* root = mwpm_.node_arena.alloc_unconstructed();
            new (root) beyond_blossom::AltTreeNode(r);
            r->alt_tree_node = root;
            mwpm_.flooder.set_region_growing(*r);
            ++reopened_;
        };
        if constexpr (rolling_seams) {
            cut.for_touched([&](uint32_t id, bool prefix) {
                if (prefix) compact_.splice_boundary(id, right_stub, left_stub, result_, &topology_);
            });
            cut.for_touched([&](uint32_t id, bool prefix) {
                struct Endpoint {
                    Node* node;
                    Mask stub;
                    uint32_t id;
                };
                Endpoint p{nullptr, prefix ? right_stub : left_stub, id};
                reopen(p);
            });
        } else if constexpr (lazy_seams) {
            std::sort(cut.touched.begin(), cut.touched.end());
            if constexpr (tight_seams) {
                for (auto i : cut.touched) {
                    auto& p = cut.patches[i];
                    if (p.stub == right_stub)
                        compact_.splice_boundary(p.id, right_stub, left_stub, result_,
                                                 implicit ? &topology_ : nullptr);
                }
            }
            for (auto i : cut.touched)
                reopen(cut.patches[i]);
        } else {
            for (auto& p : cut.patches)
                reopen(p);
        }
        solve(true);
    }

public:
    explicit BlockFusionDecoder(const Graph& graph, const FusionCadence& cadence = {})
        : BlockFusionDecoder(graph, cadence.ends(graph.distance, graph.rounds),
                             cadence.tail.empty() && (!cadence.bulk || cadence.bulk == graph.distance)) {}

private:
    BlockFusionDecoder(const Graph& graph, std::vector<int> ends, bool regular)
        : model_(graph), mwpm_(beyond_blossom::GraphFlooder(beyond_blossom::MatchingGraph(
                             sparse_nodes ? 0 : graph.offset(graph.rounds + 1), 1))) {
        if (graph.distance < 2 || graph.rounds < 1)
            throw std::invalid_argument("Fusion requires non-overlapping adjacent seam layers");
#ifdef SBB_EPOCH_REGION_ARENA
        if constexpr (use_epoch) mwpm_.flooder.region_arena.start_region_epoch();
#endif
        ends_ = std::move(ends);
        regular_ = regular;
        const auto logical_size = graph.offset(graph.rounds + 1);
        if constexpr (sparse_nodes) pool_.configure(nodes(), logical_size);
        if constexpr (implicit)
            topology_.configure(graph);
        else
            build_graph();
        if constexpr (compact_seeds)
            compact_.init(mwpm_, history_, logical_size, sparse_nodes ? &pool_ : nullptr);
        if constexpr (incremental_result)
            accounting_.init(nodes().data(), logical_size, sparse_nodes ? &pool_ : nullptr);
        if constexpr (rolling_seams) rolling_.block_starts.push_back(0);
        for (int t : ends_) {
            if (t == graph.rounds) break;
            if constexpr (rolling_seams) {
                const int parity = rolling_.cuts.size() % 2;
                rolling_.cuts.emplace_back().configure(graph, topology_, t, parity, seam_registry_);
                rolling_.block_starts.push_back(graph.offset(t));
            } else {
                cuts_.emplace_back();
                build_cut(cuts_.back(), t);
            }
        }
        // Allocate the BB sparse seed index with graph setup.
        if constexpr (local_leaf)
            build_local_plans();
        else
            mwpm_.predecoder.prepare(mwpm_.flooder.graph, {}, {});
    }

    // Release each persistent region without reconstructing any match edges.
    // Nodes of nested blossoms belong to individual shell lists exactly once.
private:
    void release_region(Region* r) {
        for (const auto& c : r->blossom_children)
            release_region(c.region);
        r->cleanup_shell_area();
        mwpm_.flooder.region_arena.del(r);
    }

public:
    // Call after reading the observable. Benchmarks include this work in
    // trial-to-trial service time and also measure time to result separately.
    void release_shot()
        requires(incremental_result)
    {
        if (!finished_ || !dirty_) return;
        if constexpr (bulk_release) {
            // SparseNodes resets cells at their next first use. Destruction of
            // a region only owns its two vectors and need not visit the cells.
            // Available slots already had their destructor run; start an empty
            // lifetime in those slots before a single uniform destruction pass.
            auto& arena = mwpm_.flooder.region_arena;
            if constexpr (use_epoch) {
                // All spills are owned by this shot's pages. No live region
                // owns a destructor side effect. Its next emplacement ends
                // the previous lifetime, or Arena frees the storage itself.
                epoch_.rewind();
            } else {
                for (auto* r : arena.available)
                    new (r) Region();
                for (auto* r : arena.allocated)
                    r->~Region();
            }
#ifdef SBB_EPOCH_REGION_ARENA
            if constexpr (use_epoch)
                arena.start_region_epoch();
            else
#endif
                arena.available.assign(arena.allocated.begin(), arena.allocated.end());
        } else {
            for (auto id : history_) {
                Node* node = sparse_nodes ? pool_.find(id) : &nodes()[id];
                if (Region* r = node->region_that_arrived_top) release_region(r);
            }
        }
        dirty_ = false;
    }

    // Supports restarting a partial shot as well as recycling a final one.
    void reset() {
        if constexpr (incremental_result) {
            release_shot();
            accounting_.clear();
        }
        if (dirty_) {
            mwpm_.reset();
#ifdef SBB_EPOCH_REGION_ARENA
            if constexpr (use_epoch) mwpm_.flooder.region_arena.start_region_epoch();
#endif
            if constexpr (rolling_seams) {
                for (auto& c : rolling_.cuts)
                    if (c.installed) c.exchange();
            } else
                for (auto& c : cuts_)
                    if (c.installed) c.exchange();
        }
        if constexpr (use_epoch) epoch_.rewind();
        if constexpr (compact_seeds) compact_.reset();
        if constexpr (sparse_nodes) pool_.reset();
        dirty_ = finished_ = false;
        history_.clear();
        result_ = {};
        next_ = block_ = oldest_endpoint_blocks_ = 0;
        reopened_ = 0;
    }

    void push(std::span<const uint32_t> events, bool final) {
        if (finished_) throw std::logic_error("Call reset before the next shot");
        int end = ends_[block_];
        if (final != (end == model_.rounds))
            throw std::invalid_argument("Unexpected final flag in fusion stream");
        int lo = model_.offset(next_);
        leaf_start_ = static_cast<uint32_t>(lo);
        int hi = model_.offset(end + static_cast<int>(final));
        for (uint32_t id : events)
            if (id < uint32_t(lo) || id >= uint32_t(hi))
                throw std::invalid_argument("Detector outside the current fusion leaf");
        dirty_ = true;
        int block = block_;
        // Isolate the new block at its right edge. The preceding cut stays
        // in place until this block has its own matching to fuse with it.
        if (!final) active_cut(block).exchange();
        lazy::Bands bands;
        if constexpr (compact_seeds) bands.dormant = &compact_;
        bands.cache_occupancy = occupancy;
        if constexpr (implicit) {
            bands.topology = &topology_;
            bands.base = nodes().data();
        }
        if constexpr (sparse_nodes) bands.pool = &pool_;
        if constexpr (lazy_seams) {
            if (block) bands.left = active_cut(block - 1).band();
            if (!final) bands.right = active_cut(block).band();
            if constexpr (!local_leaf)
                for (auto u : events)
                    bands.probe(&nodes()[u]);
        }
        using Binding = std::conditional_t<lazy_seams, lazy::Binding, NoBinding>;
        Binding binding(&bands);
        [[maybe_unused]] auto epoch_binding = [&] {
            if constexpr (use_epoch)
                return lazy::EpochBinding(&epoch_);
            else
                return EmptyEpoch{};
        }();
        // Every old region is frozen; resetting the stage clock changes no
        // stored dual. BB's import routine starts new growing seeds at t=0.
        mwpm_.flooder.queue.cur_time = 0;
        if constexpr (local_leaf) {
            auto& plan = *leaf_plans_[block];
            auto import = [&](const auto& pre) {
                for (size_t i = 0; i < events.size(); i++)
                    if (pre.seeds[i].match_observables & (left_stub | right_stub)) {
                        if constexpr (sparse_nodes)
                            bands.probe_id(events[i]);
                        else
                            bands.probe(&nodes()[events[i]]);
                    }
                if constexpr (early_credit) compact_.begin_credit(result_);
                compact_.import(pre, events);
            };
            if constexpr (structured_leaf) {
                if (plan.structured.available)
                    import(plan.structured.run(events, lo));
                else
                    import(plan.flat.template run<two_hop, vector_scan, word_scan>(events, lo));
            } else if constexpr (flat_leaf)
                import(plan.flat.template run<two_hop, vector_scan, word_scan>(events, lo));
            else
                import(plan.run(events, lo));
        } else {
            leaf_.assign(events.begin(), events.end());
            if constexpr (!compact_seeds) history_.insert(history_.end(), leaf_.begin(), leaf_.end());
            mwpm_.predecoder.prepare(mwpm_.flooder.graph, leaf_, {});
            mwpm_.predecoder.run();
            if constexpr (compact_seeds)
                compact_.import(mwpm_.predecoder, events);
            else
                mwpm_.import_predecode_state();
        }
        solve(false);
        if constexpr (tight_seams) {
            if constexpr (early_credit)
                compact_.settle_credit(accounting_, result_);
            else
                compact_.settle(events, accounting_, result_);
            leaf_start_ = UINT32_MAX; // both sides of the join have been credited
        }
        if (block) {
            if constexpr (lazy_seams) bands.left = {};
            fuse(active_cut(block - 1));
        }
        if constexpr (tight_seams)
            accounting_.settle({}, result_);
        else if constexpr (compact_seeds)
            compact_.settle(events, accounting_, result_);
        else if constexpr (incremental_result)
            accounting_.settle(events, result_);
        next_ = end;
        ++block_;
        if (final) {
            if constexpr (!incremental_result) {
                for (auto id : history_) {
                    if (Region* r = nodes()[id].region_that_arrived_top)
                        result_ += mwpm_.shatter_blossom_and_extract_matches(r);
                }
                dirty_ = false;
            }
            if (result_.obs_mask & (left_stub | right_stub))
                throw std::logic_error("Artificial boundary in final prediction");
            finished_ = true;
        }
    }

    const auto& block_ends() const { return ends_; }
    int64_t weight() const { return result_.weight; }
    uint64_t observable_mask() const { return result_.obs_mask; }
    int prediction() const { return static_cast<int>(result_.obs_mask); }
    size_t reopened_regions() const { return reopened_; }
    int max_repair_blocks() const { return oldest_endpoint_blocks_; }
};

using ExactDecoder = BlockFusionDecoder<false>;
using IncrementalExactDecoder = BlockFusionDecoder<true>;
#ifdef SBB_LAZY_FLOODER
using LazySeamExactDecoder = BlockFusionDecoder<true, FusionKernel::lazy>;
using CompactExactDecoder = BlockFusionDecoder<true, FusionKernel::compact>;
using LocalLeafExactDecoder = BlockFusionDecoder<true, FusionKernel::local>;
using FlatLeafExactDecoder = BlockFusionDecoder<true, FusionKernel::flat>;
using TightSeamExactDecoder = BlockFusionDecoder<true, FusionKernel::tight>;
using TwoHopExactDecoder = BlockFusionDecoder<true, FusionKernel::two_hop>;
using IndexedExactDecoder = BlockFusionDecoder<true, FusionKernel::indexed>;
using PeriodicExactDecoder = BlockFusionDecoder<true, FusionKernel::periodic>;
using SparseStateExactDecoder = BlockFusionDecoder<true, FusionKernel::sparse>;
using CreditExactDecoder = BlockFusionDecoder<true, FusionKernel::early_credit>;
using StencilExactDecoder = BlockFusionDecoder<true, FusionKernel::structured_leaf>;
using VectorExactDecoder = BlockFusionDecoder<true, FusionKernel::vector_scan>;
using WordExactDecoder = BlockFusionDecoder<true, FusionKernel::word_scan>;
using RecycleExactDecoder = BlockFusionDecoder<true, FusionKernel::bulk_release>;
#ifdef SBB_EPOCH_REGION_STORAGE
using EpochExactDecoder = BlockFusionDecoder<true, FusionKernel::epoch_release>;
#endif
#endif

} // namespace sbb
