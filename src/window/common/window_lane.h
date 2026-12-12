#pragma once

#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
#include "shared_geometry.h"
#include "native_tables.h"
#include "plan_selection.h"
#endif

#include "fast_window.h"
#include "fast_window_predecode.h"
#include "fast_window_path.h"
#include "fast_window_parallel.h"
#include "fast_window_flood.h"
#include "beyond_blossom/structured/driver/mwpm_decoding.h"
#include <atomic>
#include <thread>
#include <sched.h>
#include <pthread.h>
#include <immintrin.h>

#include "beyond_blossom/driver/backend_user_graph.h"

#include <algorithm>
#include <map>
#ifdef SBB_WINDOW_ASYNC_CSS
#include <numeric>
#include <queue>
#endif
#include <stdexcept>
#include <unordered_map>

namespace sbb {
namespace {
uint64_t edge_key(int u, int v) {
    if (v != -1 && u > v) std::swap(u, v);
    return (uint64_t(uint32_t(u)) << 32) | uint32_t(v);
}

struct LocalEdge {
    int w, obs;
    bool artificial;
};

// Compiled once per plan. One high parity bit and the nonnegative
// integer objective can be added together (the full objective fits int64_t).
struct CommitEffect {
    uint64_t weight_and_observable = 0;
    uint64_t time_crossings = 0;
    int carry = -1;
};

#ifdef SBB_WINDOW_ASYNC_CSS

struct EffectView {
    std::vector<CommitEffect> stored{{}};
    const std::vector<Edge>* physical = nullptr;
    const std::vector<int>* time = nullptr;
    const std::vector<bool>* artificial = nullptr;
    int limit = 0, distance = 0;
    bool final = false;
    void bind(const std::vector<Edge>& p, const std::vector<int>& t, const std::vector<bool>& a, int l, int d,
              bool f) {
        physical = &p;
        time = &t;
        artificial = &a;
        limit = l;
        distance = d;
        final = f;
    }
    void push_back(const CommitEffect& e) {
        if (!physical) stored.push_back(e);
    }
    int carry_id(int id) const {
        if (!physical) return stored[id].carry;
        const auto& e = (*physical)[id];
        return e.u < limit && e.v >= limit ? e.v : -1;
    }
    CommitEffect operator[](int id) const {
        if (!physical || !id) return stored[id];
        const auto& edge = (*physical)[id];
        CommitEffect e;
        if (edge.u < limit) {
            e.weight_and_observable = uint64_t(edge.w) | (uint64_t(edge.obs) << 63);
            if (edge.v >= limit) e.carry = edge.v;
        }
        if ((*artificial)[id]) e.time_crossings = uint64_t{1} << 63;
        if (!final && edge.v >= 0) {
            int t = (*time)[edge.u];
            if (t != (*time)[edge.v] && t >= distance - 1)
                e.time_crossings |= uint64_t{1} << ((t - distance + 1) % 63);
        }
        return e;
    }
};
#else
using EffectView = std::vector<CommitEffect>;
#endif

using Component = beyond_blossom::structured::ComponentDecoder::Component;

struct SeedAddress {
    uint32_t local_css, cell;
    uint8_t css() const { return local_css & 1; }
    uint32_t local() const { return local_css >> 1; }
};
struct NeighborShape {
    std::array<int, 12> delta{};
    uint8_t count = 0;
    auto operator<=>(const NeighborShape&) const = default;
};
struct EdgeAction {
    uint64_t weight_obs;
    int relative;
    uint32_t flags;
};
struct BlockWitness {
    std::vector<uint16_t> membership;
    std::vector<int> dirty, edge_ids, points;
    bool record_points = false;
    const std::vector<Edge>* physical = nullptr;
    int base = 0, origin = 0;
    bool reopened = false;
    uint16_t epoch = 2;
    uint64_t packed = 0;
    void start() {
        epoch += 2;
        if (!epoch) {
            std::fill(membership.begin(), membership.end(), 0);
            epoch = 2;
        }
        dirty.clear();
        edge_ids.clear();
        points.clear();
        packed = 0;
        reopened = false;
    }
    bool stable(int u) const { return membership[u] == epoch; }
    void mark(int u) {
        membership[u] = epoch + 1;
        dirty.push_back(u);
    }
    void add(int u, bool unstable) {
        auto& state = membership[u];
        if (state != epoch && state != epoch + 1) {
            state = epoch;
            if (record_points) points.push_back(u);
        }
        if (unstable && state == epoch) mark(u);
    }
};
struct StreamInput {
    std::span<const uint32_t> held, flips, next;
    int base = 0;
};
// One lane owns the mutable matching state for one CSS component of a
// plan. Different workers may share immutable geometry, never this state.
struct alignas(64) Lane {
#ifdef SBB_WINDOW_ASYNC_CSS
    bool aggregate_terminal = false;
    const std::vector<uint8_t>* metric_ok = nullptr;
    uint64_t aggregate_used = 0;
#endif
    const StreamInput* stream = nullptr;
    std::vector<uint32_t> input;
    const std::vector<uint32_t>* joined_input = nullptr;
    int component_id = 0, first_buffer_edge = INT_MAX;
    bool granular = false, fuse_input = false;
    const std::vector<EdgeAction>* actions = nullptr;
    const std::vector<uint32_t>* compact_actions = nullptr;
    const uint64_t* action_values = nullptr;

    int first_uncommitted = INT_MAX;
    std::array<uint64_t, 65> crossing_bit{};
    std::vector<int> activated;
    size_t ignored = 0;
    const std::vector<NeighborShape>* shapes = nullptr;
    const std::vector<uint16_t>* shape_at = nullptr;
    std::vector<uint32_t> arrivals;
    const std::vector<uint8_t>* all_owner = nullptr;
    const std::vector<std::array<int, 12>>* neighbor_table = nullptr;
    const std::vector<uint8_t>* degree_table = nullptr;
    uint8_t task_id = 0;
    int64_t time_cap = INT64_MAX;
    bool rejected = false, bounded_prefix = false, capture_whole = false;
    std::vector<int> poison;
    BlockWitness* reusable = nullptr;
    BlockWitness* proposed = nullptr;
    bool reuse_conflict = false, shared_witness = false, need_arrivals = false, slab = false, peel = false;
    struct Trivial {
        uint32_t a, b;
        int edge;
        bool on;
    };
    std::vector<uint32_t> raw_input, raw_rank, trivial_at;
    std::vector<Trivial> trivial;
    uint64_t peel_candidates = 0, peel_replays = 0;
    std::vector<detail::AuxWorker*> helpers;
    std::vector<detail::OneHopPart> portions;
    std::vector<uint8_t> partition;
    std::vector<uint32_t> flood_group;
    int helper_threshold = 64;
    bool parallel_pre = true, parallel_provisional = true, rank16_enabled = false, was16 = false;
    std::vector<uint16_t> ranks16;
    const std::vector<Edge>* helper_edges = nullptr;
    const EffectView* helper_effect = nullptr;
    std::vector<int> partial_ids, partial_ranks, partial_position, partial_uncertain, partial_carry,
        partial_far;
    uint64_t partial_packed = 0, partial_coverage = 0;
    size_t applied = 0, raw_dirty = 0;
    bool raw_marked = false;

    int slab_width = 0;
    int stable_begin = 0, stable_end = 0, stable_t = 0;
    int detector_base = 0;
    const std::vector<std::array<int, 12>>* all_neighbors = nullptr;
    const std::vector<uint8_t>* all_degrees = nullptr;
    std::vector<int> long_selected, ambiguous_at;
    size_t first_raw = 0;

    struct CachedSeed {
        uint32_t radius;
        uint8_t slot;
    };
    const CachedSeed* previous = nullptr;
    CachedSeed* next = nullptr;
    int split = 0, early_end = 0, late_start = 0;
    std::vector<uint8_t> frozen;
    std::vector<uint32_t> dirty;
    std::vector<beyond_blossom::structured::PredecodeSeed> seed_records;
    detail::CompactOneHop one_hop;
    detail::ShortPathCache short_paths;
    detail::CompactFlood flood_kernel;
    std::vector<int> slot_for_offset;
    int shift;
    int cell_stride;
    int far_first_edge = INT32_MAX;
    std::vector<int> far_edges;
    // Identical interior layer templates are invariant under temporal shifts.
    struct TranslatedPath {
        int time, radius;
        std::vector<int> edges;
    };
    int bulk_start = 0, bulk_end = 0, bulk_base = 0, detector_stride = 0, edge_stride = 0;
    const std::vector<int>* time_of = nullptr;
    std::unordered_map<uint64_t, TranslatedPath> translated;
    int min_edge = INT32_MAX;
    int max_edge = 0;
    std::vector<uint8_t> changed;
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
    std::vector<int> slot_storage;
    const int* edge_for_slot = nullptr;
#else
    std::vector<int> edge_for_slot;
#endif
#ifdef SBB_WINDOW_ASYNC_CSS
    std::vector<uint32_t> cell_forward;
    const uint32_t* cell_local = nullptr;
    const uint16_t* cell_present = nullptr;
    std::array<int, 12> edge_offsets{};
    int slot_edge(int id) const {
        if (!cell_present) return edge_for_slot[id];
        int cell = id / 12, slot = id % 12;
        if (!(cell_present[cell] & (1u << slot))) return 0;
        auto code = [&](int c) { return cell_local ? forward_packed[cell_local[c]] : cell_forward[c]; };
        auto a = code(cell);
        int delta = (permutations[a & 255] >> (4 * slot)) & 15;
        if (delta < 15) return int(a >> 8) + delta;
        a = code(cell + edge_offsets[slot]);
        delta = (permutations[a & 255] >> (4 * (slot ^ 1))) & 15;
        return int(a >> 8) + delta;
    }
#endif
    struct Forward {
        uint64_t permutation;
        int base;
    };
    struct ForwardIndex {
        uint32_t cls, base;
    };
    std::vector<Forward> forward;
    std::vector<ForwardIndex> forward_index;
    std::vector<uint32_t> forward_packed;
    std::vector<uint64_t> permutations;
    int forward_mode = 0;
    std::vector<int> selected;
    uint64_t packed = 0, coverage = 0;
    std::vector<int> carry;
    // A pair's ordered native path is immutable on this uncorrelated topology.
    // Cache only paths for which a direct-edge certificate was unavailable.
    std::unordered_map<uint64_t, std::vector<int>> path_cache;
    size_t cache_limit = 0;

    Lane(Component& component, const std::unordered_map<uint64_t, int>& index, const std::vector<Edge>& edges)
        : one_hop(*component.seed_grid), short_paths(one_hop, *component.seed_grid),
          flood_kernel(*component.seed_grid, one_hop) {
        if (auto v = std::getenv("SBB_WINDOW_FUSE")) fuse_input = std::atoi(v);
        for (int i = 0; i < 64; ++i)
            crossing_bit[1 + i] = uint64_t{1} << i;
        const auto& grid = *component.seed_grid;
        peel = one_hop.supports_cached_seeds() && std::getenv("SBB_WINDOW_PEEL") &&
               std::atoi(std::getenv("SBB_WINDOW_PEEL")) != 0;
        if (peel) raw_rank.resize(grid.kinds.size());
        if (auto c = std::getenv("SBB_WINDOW_RANK16"))
            rank16_enabled = one_hop.supports_cached_seeds() && std::atoi(c);
        if (rank16_enabled) ranks16.resize(grid.kinds.size());
        cache_limit = 8 * component.global_detectors.size();
        cell_stride = beyond_blossom::structured::STRUCTURED_STORAGE_DIRECTIONS;
        shift = int(grid.nx * grid.ny + grid.nx + 1);
        slot_for_offset.assign(2 * shift + 1, -1);
        for (int i = 0; i < cell_stride; ++i)
            slot_for_offset.at(shift + grid.selected_offset(i)) = i;
#ifdef SBB_WINDOW_ASYNC_CSS
        int small = 0;
        if (auto v = std::getenv("SBB_WINDOW_CELL_EDGES")) small = std::atoi(v);
        auto read_mode = std::getenv("SBB_WINDOW_EDGE_LOOKUP");
        if (small && cell_stride == 12 && edges.size() < (size_t{1} << 24) && read_mode &&
            std::atoi(read_mode) == 3) {
            std::map<uint64_t, uint32_t> classes;
            bool narrow = true, aligned = true;
            forward_packed.reserve(component.global_detectors.size());
            for (size_t i = 0; i < component.global_detectors.size(); ++i) {
                const auto& node = component.mwpm.flooder.graph.node(i);
                const int u = component.global_detectors[i];
                aligned &= grid.cell_node_indices[node.grid_cell] == i;
                std::array<int, 12> ids{};
                int base_id = INT_MAX;
                for (int k = 0; k < 12; ++k)
                    if (node.has_edge(k)) {
                        const auto* other = node.neighbor(k);
                        int v = other ? int(component.global_detectors[other->detector_id]) : -1;
                        int id = index.at(edge_key(u, v));
                        ids[k] = id;
                        min_edge = std::min(min_edge, edges[id].w);
                        max_edge = std::max(max_edge, edges[id].w);
                        if (edges[id].u == u) base_id = std::min(base_id, id);
                    }
                if (base_id == INT_MAX) base_id = 0;
                uint64_t code = 0;
                for (int k = 0; k < 12; ++k) {
                    int id = ids[k], d = id && edges[id].u == u ? id - base_id : 15;
                    if (d < 0 || d > 15) {
                        narrow = false;
                        break;
                    }
                    code |= uint64_t(d) << (4 * k);
                }
                if (!narrow) break;
                auto [it, fresh] = classes.try_emplace(code, classes.size());
                if (it->second >= 256) {
                    narrow = false;
                    break;
                }
                if (fresh) permutations.push_back(code);
                forward_packed.push_back((uint32_t(base_id) << 8) | it->second);
            }
            if (narrow) {
                forward_mode = 3;
                if (small == 2 && aligned)
                    cell_local = grid.cell_node_indices.data();
                else {
                    cell_forward.resize(grid.kinds.size());
                    for (size_t i = 0; i < component.global_detectors.size(); ++i)
                        cell_forward[component.mwpm.flooder.graph.node(i).grid_cell] = forward_packed[i];
                }
                cell_present = grid.present.data();
                for (int k = 0; k < 12; ++k)
                    edge_offsets[k] = grid.selected_offset(k);
                one_hop.prepare_detector_rows(component);
                return;
            }
            permutations.clear();
            forward_packed.clear();
        }
#endif
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
        slot_storage.assign(grid.kinds.size() * cell_stride, 0);
        edge_for_slot = slot_storage.data();
#else
        edge_for_slot.assign(grid.kinds.size() * cell_stride, 0);
#endif
        for (size_t local = 0; local < component.global_detectors.size(); ++local) {
            auto& node = component.mwpm.flooder.graph.node(local);
            const int u = component.global_detectors[local];
            for (int j = 0; j < cell_stride; ++j) {
                if (!node.has_edge(j)) continue;
                auto* neighbor = node.neighbor(j);
                int v = neighbor ? int(component.global_detectors[neighbor->detector_id]) : -1;
                int id = index.at(edge_key(u, v));
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
                slot_storage[node.grid_cell * cell_stride + j] = id;
#else
                edge_for_slot[node.grid_cell * cell_stride + j] = id;
#endif
                min_edge = std::min(min_edge, edges[id].w);
                max_edge = std::max(max_edge, edges[id].w);
            }
        }
#ifdef SBB_WINDOW_ASYNC_CSS
        one_hop.prepare_detector_rows(component);
#endif
        if (auto c = std::getenv("SBB_WINDOW_EDGE_LOOKUP")) forward_mode = std::clamp(std::atoi(c), 0, 3);
        if (forward_mode) {
            std::map<uint64_t, int> classes;
            for (size_t i = 0; i < component.global_detectors.size(); ++i) {
                int u = component.global_detectors[i], base_id = INT_MAX;
                int c = component.mwpm.flooder.graph.node(i).grid_cell;
                for (int k = 0; k < 12; ++k) {
                    int id = edge_for_slot[12 * c + k];
                    if (id && edges[id].u == u) base_id = std::min(base_id, id);
                }
                if (base_id == INT_MAX) base_id = 0;
                uint64_t code = 0;
                for (int k = 0; k < 12; ++k) {
                    int id = edge_for_slot[12 * c + k], delta = id && edges[id].u == u ? id - base_id : 15;
                    if (delta < 0 || delta > 15)
                        throw std::logic_error("Noncontiguous detector edge identifiers");
                    code |= uint64_t(delta) << (4 * k);
                }
                if (forward_mode == 1)
                    forward.push_back({code, base_id});
                else {
                    auto [it, fresh] = classes.try_emplace(code, classes.size());
                    if (fresh) permutations.push_back(code);
                    forward_index.push_back({uint32_t(it->second), uint32_t(base_id)});
                }
            }
        }
        if (forward_mode == 3) {
            if (permutations.size() <= 256 && edges.size() < (size_t{1} << 24)) {
                forward_packed.reserve(forward_index.size());
                for (auto entry : forward_index)
                    forward_packed.push_back((entry.base << 8) | entry.cls);
                forward_index.clear();
                forward_index.shrink_to_fit();
            } else
                forward_mode = 2;
        }
    }

    int seed_edge(const beyond_blossom::structured::PredecodeSeed& s) const {
        if (forward_mode == 3) {
            auto a = forward_packed[s.detector_id];
            return int(a >> 8) + ((permutations[a & 255] >> (4 * s.match_slot)) & 15);
        }
        if (forward_mode == 1) {
            auto a = forward[s.detector_id];
            return a.base + ((a.permutation >> (4 * s.match_slot)) & 15);
        }
        if (forward_mode == 2) {
            auto a = forward_index[s.detector_id];
            return a.base + ((permutations[a.cls] >> (4 * s.match_slot)) & 15);
        }
        return edge_for_slot[s.cell * cell_stride + s.match_slot];
    }
    // Identical BB event schedule. Record every ordinary node the regional
    // flood ever occupies, including nodes later vacated by contraction.
    void run_and_record(Component& component, bool shard) {
        using namespace beyond_blossom::structured;
        auto& mwpm = component.mwpm;
        auto& f = mwpm.flooder;
        auto record = [&](const auto& node) {
            int u = component.global_detectors[node.detector_id];
            arrivals.push_back(u);
            flood_kernel.arrival(node.grid_cell);
            if (shard && all_owner && (*all_owner)[u] && (*all_owner)[u] != task_id) {
                rejected = true;
                return;
            }
            if (shard && all_owner)
                for (int k = 0; k < (*degree_table)[u]; ++k) {
                    int v = (*neighbor_table)[u][k];
                    int other = (*all_owner)[v];
                    if (other && other != task_id) {
                        rejected = true;
                        return;
                    }
                }
        };
        while (mwpm.active_tree_count()) {
            auto ev = f.dequeue_valid();
            if (ev.tentative_event_type == NO_FLOOD_CHECK_EVENT) break;
            if (rejected || ((shard || bounded_prefix) && f.queue.cur_time > time_cap)) {
                // Finish the live forest with disposable boundary matches.
                // This retires only visited graph state, unlike an O(volume)
                // whole-topology reset. These matches are never committed.
                rejected = !bounded_prefix;
                flood_kernel.suspend();
                auto freeze = [&](const auto& seed) {
                    auto& node = f.graph.node(seed.detector_id);
                    auto* region = node.top_region();
                    if (!region || !region->alt_tree_node ||
                        region->alt_tree_node->outer_region != region->region_id)
                        return;
                    if (bounded_prefix) poison.push_back(component.global_detectors[node.detector_id]);
                    mwpm.handle_tree_hitting_boundary({region->region_id, CompressedEdge{&node, nullptr, 0}});
                };
                for (const auto& seed : seed_records)
                    if (seed.mate == PredecodeSeed::UNMATCHED) freeze(seed);
                if (mwpm.active_tree_count())
                    for (const auto& seed : seed_records)
                        freeze(seed);
                break;
            }
            MwpmEvent action = MwpmEvent::no_event();
            if (ev.tentative_event_type != LOOK_AT_NODE) {
                flood_kernel.suspend();
                action = f.process_tentative_event_returning_mwpm_event(ev);
                flood_kernel.resume();
            } else {
                auto& node = *ev.data_look_at_node;
                if (!node.region_that_arrived && node.top_region_id()) f.regions->get(node.top_region_id());
                flood_kernel.look(true);
                auto [slot, when] = f.find_next_event_at_node_returning_neighbor_index_and_time(node);
                flood_kernel.look(false);
                if (when == f.queue.cur_time) {
                    node.node_event_tracker.set_desired_event({&node, beyond_blossom::cyclic_time_int{when}},
                                                              f.queue);
                    auto* other = node.neighbor(slot);
                    if (other) {
                        if (!node.top_region_id()) record(node);
                        if (!other->top_region_id()) record(*other);
                        action = f.do_neighbor_interaction(node, slot, *other);
                    } else {
                        action = f.do_region_hit_boundary_interaction(node, slot);
                    }
                } else if (slot != SIZE_MAX) {
                    node.node_event_tracker.set_desired_event({&node, beyond_blossom::cyclic_time_int{when}},
                                                              f.queue);
                }
            }
            if (action.event_type != NO_EVENT) {
                flood_kernel.suspend();
                mwpm.process_event(action);
                flood_kernel.resume();
            }
        }
        if (mwpm.active_tree_count() ||
            mwpm.node_arena.allocated.size() != mwpm.node_arena.available.size()) {
            mwpm.reset();
            throw std::logic_error("Window fragment has no perfect matching");
        }
        for (const auto& bucket : f.queue.bit_buckets)
            for (const auto& ev : bucket)
                if (ev.tentative_event_type == LOOK_AT_NODE) ev.data_look_at_node->node_event_tracker.clear();
        f.queue.clear();
        flood_kernel.suspend();
    }

    void onehop_team(Component& component) {
        auto& decoder = component.mwpm.predecoder;
        auto seeds = decoder.seed_view.storage;
        const uint32_t n = seeds.size(), k = helpers.size() + 1;
        auto& g = *component.seed_grid;
        auto& active = g.predecode.active;
        auto& offsets = g.predecode.offsets;
        portions.resize(k);
        partition.resize(n);
        bool cross = false;
        for (uint32_t q = 0; q < k; ++q) {
            auto& part = portions[q];
            part.topology = &one_hop;
            part.grid = &g;
            part.seeds = seeds;
            part.begin = n * q / k;
            part.end = n * (q + 1) / k;
            part.indices.clear();
            std::fill(partition.begin() + part.begin, partition.begin() + part.end, q);
        }
        for (uint32_t q = 1; q < k; ++q) {
            const int t = (*time_of)[input[portions[q].begin]];
            for (int i = portions[q].begin - 1; i >= 0 && (*time_of)[input[i]] >= t - 1; --i) {
                auto c = seeds[i].cell;
                auto mask = one_hop.occupied(active.data(), c);
                for (; mask; mask &= mask - 1) {
                    auto j = active[c + offsets[std::countr_zero(mask)]] - 1;
                    if (partition[i] == partition[j]) continue;
                    cross = true;
                    uint8_t assigned = partition[i];
                    flood_group.clear();
                    flood_group.push_back(i);
                    partition[i] = 255;
                    for (size_t h = 0; h < flood_group.size(); ++h) {
                        auto cell = seeds[flood_group[h]].cell;
                        auto m = one_hop.occupied(active.data(), cell);
                        for (; m; m &= m - 1) {
                            auto rank = active[cell + offsets[std::countr_zero(m)]] - 1;
                            if (partition[rank] != 255) {
                                partition[rank] = 255;
                                flood_group.push_back(rank);
                            }
                        }
                    }
                    for (auto rank : flood_group)
                        partition[rank] = assigned;
                    break;
                }
            }
        }
        if (cross)
            for (uint32_t i = 0; i < n; ++i)
                portions[partition[i]].indices.push_back(i);
        for (auto& part : portions)
            part.indexed = cross;
        for (size_t q = 1; q < k; ++q)
            helpers[q - 1]->start(detail::OneHopPart::execute, &portions[q]);
        std::exception_ptr error;
        try {
            portions[0].run();
        } catch (...) {
            error = std::current_exception();
        }
        for (auto* helper : helpers)
            try {
                helper->join();
            } catch (...) {
                error = std::current_exception();
            }
        if (error) std::rethrow_exception(error);
        size_t matched = 0;
        for (auto& p : portions)
            matched += p.matched;
        decoder.complete = matched == seeds.size();
        decoder.result_pending = decoder.complete;
    }

    void build_provisional() {
        using Seed = beyond_blossom::structured::PredecodeSeed;
        partial_ids.clear();
        partial_ranks.clear();
        partial_uncertain.clear();
        partial_carry.clear();
        partial_far.clear();
        partial_position.resize(seed_records.size());
        partial_packed = partial_coverage = 0;
        const bool always_direct = max_edge < int64_t(2) * min_edge;
        for (size_t i = 0; i < seed_records.size(); ++i) {
            const auto& s = seed_records[i];
            if (s.mate == Seed::UNMATCHED || s.mate < i) continue;
            int id = seed_edge(s);
            if (!always_direct && (*helper_edges)[id].w >= int64_t(2) * min_edge) {
                partial_position[i] = -1;
                partial_uncertain.push_back(i);
                continue;
            }
            partial_position[i] = partial_ids.size();
            partial_ids.push_back(id);
            partial_ranks.push_back(i);
            const auto& e = (*helper_effect)[id];
            partial_packed += e.weight_and_observable;
            partial_coverage |= e.time_crossings;
            if (e.carry >= 0) partial_carry.push_back(e.carry);
            if (id >= far_first_edge) partial_far.push_back(id);
        }
        if (proposed && !shared_witness) {
            auto& c = *proposed;
            for (auto u : input)
                if (u >= uint32_t(split))
                    c.add(u - split, u < uint32_t(stable_begin) || u >= uint32_t(stable_end));
            for (size_t k = 0; k < c.dirty.size(); ++k) {
                int u = c.dirty[k] + split;
                const auto& row = (*shapes)[(*shape_at)[u]];
                for (int j = 0; j < row.count; ++j) {
                    int v = u + row.delta[j] - split;
                    if (v >= 0 && c.stable(v)) c.mark(v);
                }
            }
            raw_dirty = c.dirty.size();
            raw_marked = true;
        }
    }

    void native_solve(Component& component, const std::vector<Edge>& edges, const EffectView& effect,
                      const std::vector<SeedAddress>& route, bool record) {
        using namespace beyond_blossom::structured;
        auto& mwpm = component.mwpm;
        flood_kernel.activate(&mwpm.flooder.queue.cur_time, one_hop);
        // Prepare this CSS component on its owning CPU. Preserve the sorted
        // detector order of the incoming sparse syndrome.
        if (was16)
            for (const auto& seed : seed_records)
                ranks16[seed.cell] = 0;
        was16 = rank16_enabled &&
                (stream         ? stream->held.size() + stream->flips.size() + stream->next.size()
                 : joined_input ? joined_input->size()
                                : input.size()) < UINT16_MAX &&
                !previous && !next && helpers.empty();
        if (one_hop.supports_cached_seeds() && mwpm.predecoder.has_live_cell_state()) {
            for (const auto& s : seed_records)
                component.seed_grid->predecode.active[s.cell] = 0;
            mwpm.predecoder.finish_cell_state_clear();
        }
        mwpm.predecoder.reset();
        seed_records.clear();
        auto* grid = component.seed_grid;
        auto add = [&](const SeedAddress& a) {
            seed_records.emplace_back(PredecodeSeed{a.local(), a.cell});
            seed_records.back().grid = grid;
            if (was16)
                ranks16[a.cell] = seed_records.size();
            else
                grid->predecode.active[a.cell] = seed_records.size();
        };
        if (stream) {
            input.clear();
            ignored = 0;
            const auto& r = *stream;
            auto accept = [&](uint32_t id) {
                auto u = id - r.base;
                if (reusable && u < uint32_t(split) && reusable->stable(u)) {
                    ++ignored;
                    return;
                }
                input.push_back(u);
                add(route[u]);
            };
            auto i = r.held.begin(), j = r.flips.begin();
            while (i != r.held.end() && j != r.flips.end()) {
                if (*i < *j)
                    accept(*i++);
                else if (*j < *i)
                    accept(*j++);
                else {
                    ++i;
                    ++j;
                }
            }
            for (; j != r.flips.end(); ++j)
                accept(*j);
            for (; i != r.held.end(); ++i)
                accept(*i);
            for (auto id : r.next) {
                auto u = id - r.base;
                input.push_back(u);
                add(route[u]);
            }
        } else if (fuse_input && joined_input && !peel) {
            input.clear();
            ignored = 0;
            for (auto u : *joined_input) {
                auto a = route[u];
                if (a.css() != component_id) continue;
                if (reusable && u < uint32_t(split) && reusable->stable(u)) {
                    ++ignored;
                    continue;
                }
                input.push_back(u);
                add(a);
            }
        } else
            for (auto u : input)
                add(route[u]);
        mwpm.predecoder.bind_seeds_inactive(seed_records);
        if (!was16) mwpm.predecoder.publish_cell_state();
        applied = raw_dirty = 0;
        raw_marked = false;
        if (bounded_prefix) poison.clear();
        arrivals.clear();
        far_edges.clear();
        long_selected.clear();
        ambiguous_at.clear();
        rejected = false;
        reuse_conflict = false;
        selected.clear();
        packed = coverage = 0;
        carry.clear();
        auto& view = mwpm.predecoder.seed_view;
        if (view.empty()) return;
        uint32_t divide = 0;
        size_t matched_cache = 0;
        frozen.clear();
        if (one_hop.supports_cached_seeds() && (previous || next))
            divide = std::lower_bound(input.begin(), input.end(), uint32_t(split)) - input.begin();
        if (previous && one_hop.supports_cached_seeds()) {
            // The old lookahead block becomes the new commit block. Components
            // touching either interface can change their native one-hop duals.
            // A removed carry defect can disconnect its old neighbors, so also
            // invalidate seeds one layer inward from both interfaces.
            frozen.assign(divide, 1);
            dirty.clear();
            for (uint32_t i = 0; i < divide; ++i)
                if (input[i] < uint32_t(early_end) || input[i] >= uint32_t(late_start)) {
                    frozen[i] = 0;
                    dirty.push_back(i);
                }
            auto& active = grid->predecode.active;
            auto& offsets = grid->predecode.offsets;
            for (size_t k = 0; k < dirty.size(); ++k) {
                const auto& seed = seed_records[dirty[k]];
                auto bits = grid->present[seed.cell] & ~grid->boundary_mask[seed.cell];
                for (; bits; bits &= bits - 1) {
                    int slot = std::countr_zero(unsigned(bits));
                    uint32_t rank = active[seed.cell + offsets[slot]] - 1;
                    if (rank < divide && frozen[rank]) {
                        frozen[rank] = 0;
                        dirty.push_back(rank);
                    }
                }
            }
            for (uint32_t i = 0; i < divide; ++i)
                if (frozen[i]) {
                    auto& seed = seed_records[i];
                    auto c = previous[input[i]];
                    seed.radius = c.radius;
                    if (c.slot != 255) {
                        seed.match_slot = c.slot & 15;
                        seed.mate = c.slot & 16 ? PredecodeSeed::BOUNDARY
                                                : active[seed.cell + offsets[seed.match_slot]] - 1;
                        ++matched_cache;
                    }
                }
        }
        if (parallel_pre && !helpers.empty() && !previous && one_hop.supports_cached_seeds() &&
            seed_records.size() >= size_t(helper_threshold))
            onehop_team(component);
        else
            one_hop.run(*component.seed_grid, mwpm.predecoder, frozen, matched_cache,
                        was16 ? ranks16.data() : nullptr);
        if (next && one_hop.supports_cached_seeds())
            for (uint32_t i = divide; i < input.size(); ++i) {
                auto& seed = seed_records[i];
                uint8_t slot = seed.mate == PredecodeSeed::UNMATCHED ? 255 : seed.match_slot;
                if (seed.mate == PredecodeSeed::BOUNDARY) slot |= 16;
                next[input[i] - split] = {uint32_t(seed.radius), slot};
            }
        const bool assist = parallel_provisional && !helpers.empty() && !mwpm.predecoder.complete && !peel;
        if (!mwpm.predecoder.complete) {
            if (assist) {
                helper_edges = &edges;
                helper_effect = &effect;
                helpers[0]->start([](void* self) { static_cast<Lane*>(self)->build_provisional(); }, this);
            }
            std::exception_ptr error;
            try {
                mwpm.import_packed_predecode_state();
                if (record || reusable || proposed || need_arrivals || peel || flood_kernel.uses_events())
                    run_and_record(component, record);
                else
                    mwpm.process_bound_timeline(false, true, true);
            } catch (...) {
                error = std::current_exception();
            }
            if (assist) try {
                    helpers[0]->join();
                } catch (...) {
                    error = std::current_exception();
                }
            if (error) std::rethrow_exception(error);
        }
        auto& pool = *mwpm.flooder.regions;
        auto seeds = view.storage;
        auto& pairs = mwpm.flooder.match_edges;
        pairs.clear();
        const bool complete = mwpm.predecoder.complete;
        if (!complete) {
            if (!pool.has_borrowed_seeds())
                throw std::logic_error("Packed window solve requires BB's bound seed pool");
            changed.assign(seeds.size(), 0);
            for (auto id : pool.changed_initial_seeds()) {
                size_t i = id - 1;
                changed[i] = true;
                if (seeds[i].mate < seeds.size()) changed[seeds[i].mate] = true;
            }
        }
#ifdef SBB_WINDOW_ASYNC_CSS
        bool aggregate_fit = aggregate_terminal && metric_ok && !record && !proposed && !capture_whole &&
                             !peel && !slab && !bounded_prefix && helpers.empty();
        if (aggregate_fit) {
            for (size_t i = 0; i < input.size(); ++i) {
                auto tag = (*metric_ok)[input[i]];
                if (!tag ||
                    (tag == 2 && (seeds[i].mate == PredecodeSeed::BOUNDARY || (!complete && changed[i])))) {
                    aggregate_fit = false;
                    break;
                }
            }
        }
        if (aggregate_fit) {
            beyond_blossom::MatchingResult result{};
            for (size_t i = 0; i < seeds.size(); ++i) {
                const auto& z = seeds[i];
                if (z.mate == PredecodeSeed::UNMATCHED || z.mate < i) continue;
                result.weight += grid->weights[z.cell][z.match_slot];
                result.obs_mask ^= grid->observables[z.cell][z.match_slot];
            }
            if (complete) {
                mwpm.predecoder.result_pending = false;
            } else {
                mwpm.predecoder.result = result;
                if (!mwpm.try_extract_borrowed_seed_result<false>(result))
                    throw std::logic_error(
                        "Missing native borrowed seed state in terminal metric extraction");
            }
            packed = uint64_t(result.weight) | (uint64_t(result.obs_mask & 1) << 63);
            ++aggregate_used;
            return;
        }
#endif
        const bool always_direct = max_edge < int64_t(2) * min_edge;
        if (assist) {
            selected.swap(partial_ids);
            carry.swap(partial_carry);
            far_edges.swap(partial_far);
            packed = partial_packed;
            coverage = partial_coverage;
            for (size_t i = 0; i < seeds.size(); ++i)
                if (changed[i]) {
                    const auto& seed = seeds[i];
                    if (seed.mate >= i && seed.mate != PredecodeSeed::UNMATCHED && partial_position[i] >= 0) {
                        int pos = partial_position[i], id = selected[pos];
                        const auto& e = effect[id];
                        packed -= e.weight_and_observable;
                        if (e.carry >= 0) carry.push_back(e.carry);
                        partial_position[partial_ranks.back()] = pos;
                        partial_ranks[pos] = partial_ranks.back();
                        partial_ranks.pop_back();
                        selected[pos] = selected.back();
                        selected.pop_back();
                    }
                    auto& node = mwpm.flooder.graph.node(seed.detector_id);
                    if (node.region_that_arrived)
                        mwpm.shatter_blossom_and_extract_match_edges(node.top_region(), pairs);
                }
            for (auto i : partial_uncertain)
                if (!changed[i]) {
                    const auto& seed = seeds[i];
                    auto* from = &mwpm.flooder.graph.node(seed.detector_id);
                    auto* to = seed.mate == PredecodeSeed::BOUNDARY
                                   ? nullptr
                                   : &mwpm.flooder.graph.node(seeds[seed.mate].detector_id);
                    pairs.push_back({from, to, 0});
                }
            applied = selected.size();
        } else
            for (size_t i = 0; i < seeds.size(); ++i) {
                const auto& seed = seeds[i];
                if (!complete && changed[i]) {
                    auto& node = mwpm.flooder.graph.node(seed.detector_id);
                    if (node.region_that_arrived)
                        mwpm.shatter_blossom_and_extract_match_edges(node.top_region(), pairs);
                } else if (seed.mate >= i) {
                    // Untouched imported seeds still use exactly the one-hop
                    // predecoder's edge. Use its proven direct minimum when unique.
                    int id = seed_edge(seed);
                    if (always_direct || edges[id].w < int64_t(2) * min_edge) {
                        selected.push_back(id);
                    } else {
                        auto* from = &mwpm.flooder.graph.node(seed.detector_id);
                        auto* to = seed.mate == PredecodeSeed::BOUNDARY
                                       ? nullptr
                                       : &mwpm.flooder.graph.node(seeds[seed.mate].detector_id);
                        pairs.push_back({from, to, 0});
                    }
                }
            }
        if (complete) {
            mwpm.predecoder.result_pending = false;
        } else {
            for (size_t i = 0; i < seeds.size(); ++i) {
                component.seed_grid->collision_states[seeds[i].cell] = {0, NO_REGION};
                pool.finish_borrowed_seed(RegionId(i + 1));
            }
            pool.finish_borrowed_seeds();
            pool.mark_completed_shot();
        }
        if (rejected) return;
        for (const auto& match : pairs) {
            const auto* a = match.loc_from;
            const auto* b = match.loc_to;
            if (!b && bounded_prefix &&
                std::find(poison.begin(), poison.end(), int(component.global_detectors[a->detector_id])) !=
                    poison.end())
                continue;
            int slot = -1;
            if (b) {
                const int diff = int(b->grid_cell) - int(a->grid_cell) + shift;
                if (unsigned(diff) < slot_for_offset.size()) slot = slot_for_offset[diff];
            } else {
                const auto mask = a->grid_component->boundary_mask[a->grid_cell];
                if (mask) slot = std::countr_zero(mask);
            }
            if (slot >= 0) {
#ifdef SBB_WINDOW_ASYNC_CSS
                int id = slot_edge(a->grid_cell * cell_stride + slot);
#else
                int id = edge_for_slot[a->grid_cell * cell_stride + slot];
#endif
                // Strict bound: a two-or-more-edge alternative costs >=2*wmin.
                // The slot for a boundary match must actually terminate there.
                if (id && (b == nullptr) == (edges[id].v < 0) && edges[id].w < int64_t(2) * min_edge) {
                    selected.push_back(id);
                    continue;
                }
            }
            const int src = component.global_detectors[a->detector_id];
            const int dst = b ? int(component.global_detectors[b->detector_id]) : -1;
            const int t = (*time_of)[src], t2 = b ? (*time_of)[dst] : t;
            const size_t small_start = selected.size();
            auto remember_long = [&] {
                if (!proposed && !slab && !capture_whole) return;
                int64_t length = 0;
                for (size_t j = small_start; j < selected.size(); ++j) {
                    int edge = selected[j];
                    long_selected.push_back(edge);
                    length += edges[edge].w;
                }
                if (capture_whole) return;
                const int need = int(length / min_edge) + 1;
                if (slab) {
                    if (std::min(t, slab_width - 1 - t) < need) ambiguous_at.push_back(src);
                    if (dst >= 0 && std::min(t2, slab_width - 1 - t2) < need) ambiguous_at.push_back(dst);
                    return;
                }
                if (src >= split && std::min(t - stable_t, 2 * stable_t - 1 - t) < need)
                    ambiguous_at.push_back(src);
                if (dst >= split && std::min(t2 - stable_t, 2 * stable_t - 1 - t2) < need)
                    ambiguous_at.push_back(dst);
            };
            const int short_key =
                short_paths.index(a->grid_cell, b ? int(b->grid_cell) - int(a->grid_cell) : 0, !b);
            if (const auto* path = short_paths.find(short_key)) {
                const int origin = a->grid_cell * cell_stride;
#ifdef SBB_WINDOW_ASYNC_CSS
                for (int k = 0; k < path->count; ++k)
                    selected.push_back(slot_edge(origin + path->slot[k]));
#else
                for (int k = 0; k < path->count; ++k)
                    selected.push_back(edge_for_slot[origin + path->slot[k]]);
#endif
                remember_long();
                continue;
            }
            const int margin = std::min({t - bulk_start, bulk_end - t, t2 - bulk_start, bulk_end - t2});
            uint64_t relative = 0;
            if (margin >= 2) {
                unsigned x = (src - bulk_base) % detector_stride;
                relative = (uint64_t(x) << 32) | (b ? uint32_t(dst - src) : uint32_t(INT32_MIN));
                auto it = translated.find(relative);
                if (it != translated.end() && it->second.radius <= margin) {
                    int delta = (t - it->second.time) * edge_stride;
                    for (int edge : it->second.edges)
                        selected.push_back(edge + delta);
                    remember_long();
                    continue;
                }
            }
            const uint64_t key =
                (uint64_t(a->detector_id) << 32) | (b ? uint32_t(b->detector_id) : UINT32_MAX);
            auto hit = path_cache.find(key);
            if (hit != path_cache.end()) {
                selected.insert(selected.end(), hit->second.begin(), hit->second.end());
                remember_long();
                continue;
            }
            const size_t start = selected.size();
            detail::ShortPathCache::Path short_path;
            mwpm.search_flooder.iter_edges_on_shortest_path_from_middle(
                a->detector_id, b ? b->detector_id : SIZE_MAX, [&](const SearchGraphEdge& e) {
                    int slot_id = e.detector_node->grid_cell * cell_stride + e.neighbor_index;
#ifdef SBB_WINDOW_ASYNC_CSS
                    selected.push_back(slot_edge(slot_id));
#else
                    selected.push_back(edge_for_slot[slot_id]);
#endif
                    if (short_path.count < 2)
                        short_path.slot[short_path.count] = slot_id - int(a->grid_cell * cell_stride);
                    ++short_path.count;
                });
            remember_long();
            if (short_key >= 0 && short_path.count <= 2) {
                int64_t w = 0;
                for (size_t i = start; i < selected.size(); ++i)
                    w += edges[selected[i]].w;
                if (w < 3 * int64_t(min_edge)) {
                    short_paths.insert(short_key, short_path);
                    continue;
                }
            }
            if (margin >= 2) {
                int64_t distance = 0;
                for (size_t k = start; k < selected.size(); ++k)
                    distance += edges[selected[k]].w;
                // Any competing path of this cost stays inside this many
                // ordinary graph steps of its endpoint. One extra time layer
                // preserves incident stencil rows, including backward edges.
                int radius = int(distance / min_edge) + 1;
                if (radius <= margin && translated.size() < cache_limit) {
                    translated.try_emplace(
                        relative, TranslatedPath{t, radius, {selected.begin() + start, selected.end()}});
                    continue;
                }
            }
            if (path_cache.size() < cache_limit)
                path_cache.try_emplace(key, selected.begin() + start, selected.end());
        }
    }

    void classify(Component& component, const std::vector<SeedAddress>& route,
                  const std::vector<Edge>& edges) {
        const auto& offsets = component.seed_grid->predecode.offsets;
        trivial.clear();
        trivial_at.assign(raw_input.size(), 0);
        for (uint32_t i = 0; i < raw_input.size(); ++i)
            raw_rank[route[raw_input[i]].cell] = i + 1;
        for (uint32_t i = 0; i < raw_input.size(); ++i) {
            if (trivial_at[i]) continue;
            auto cell = route[raw_input[i]].cell;
            auto mask = one_hop.occupied(raw_rank.data(), cell);
            uint32_t mate = UINT32_MAX;
            int slot;
            if (!mask) {
                auto boundary = one_hop.boundary(cell);
                if (!boundary) continue;
                slot = std::countr_zero(boundary);
                if (one_hop.weight(cell, slot) != one_hop.min_weight(cell)) continue;
            } else {
                if (mask & (mask - 1)) continue;
                slot = std::countr_zero(mask);
                auto other = cell + offsets[slot];
                mate = raw_rank[other] - 1;
                if (mate <= i || one_hop.occupied(raw_rank.data(), other) != (uint16_t{1} << (slot ^ 1)))
                    continue;
                if (one_hop.weight(cell, slot) > one_hop.min_weight(cell) + one_hop.min_weight(other))
                    continue;
            }
#ifdef SBB_WINDOW_ASYNC_CSS
            int id = slot_edge(cell * cell_stride + slot);
#else
            int id = edge_for_slot[cell * cell_stride + slot];
#endif
            if (edges[id].w >= int64_t(2) * min_edge) continue;
            trivial.push_back({i, mate, id, true});
            trivial_at[i] = trivial.size();
            if (mate != UINT32_MAX) trivial_at[mate] = trivial.size();
        }
        peel_candidates += trivial.size();
    }

    // Retire only old occupied components touched by a changed input or by a
    // fresh flood. The remaining witness still partitions the native event
    // history. All paths stored in the old bank use its absolute base.
    void reopen_at(int u) {
        if (!reusable || u < 0 || u >= split) return;
        auto touch = [&](int v) {
            if (v >= 0 && v < split && reusable->stable(v)) {
                reusable->membership[v] = reusable->epoch + 1;
                activated.push_back(v);
            }
        };
        touch(u);
        const auto& row = (*shapes)[(*shape_at)[u]];
        for (int j = 0; j < row.count; ++j)
            touch(u + row.delta[j]);
    }
    void expand_reopened_component() {
        for (size_t k = 0; k < activated.size(); ++k) {
            int u = activated[k];
            const auto& row = (*shapes)[(*shape_at)[u]];
            for (int j = 0; j < row.count; ++j) {
                int v = u + row.delta[j];
                if (v >= 0 && v < split && reusable->stable(v)) {
                    reusable->membership[v] = reusable->epoch + 1;
                    activated.push_back(v);
                }
            }
        }
    }
    void finish_reopening() {
        expand_reopened_component();
        if (!activated.empty()) {
            reusable->reopened = true;
            reusable->packed = 0;
            size_t n = 0;
            for (int id : reusable->edge_ids) {
                const auto& e = (*reusable->physical)[id];
                if (!reusable->stable(e.u - reusable->origin)) continue;
                reusable->packed += uint64_t(e.w) | (uint64_t(e.obs) << 63);
                reusable->edge_ids[n++] = id;
            }
            reusable->edge_ids.resize(n);
            activated.clear();
        }
    }

    void solve(Component& component, const std::vector<Edge>& edges, const EffectView& effect,
               const std::vector<SeedAddress>& route, bool record = false, int retry = 0) {
        if (joined_input && (!fuse_input || peel)) {
            input.clear();
            ignored = 0;
            for (auto u : *joined_input) {
                const auto route_u = route[u];
                if (route_u.css() != component_id) continue;
                if (reusable && u < uint32_t(split) && reusable->stable(u)) {
                    ++ignored;
                    continue;
                }
                input.push_back(u);
            }
        }
        if (peel && !previous && !next && !input.empty()) {
            raw_input.swap(input);
            classify(component, route, edges);
            const auto& grid = *component.seed_grid;
            int attempt = 0;
            while (true) {
                input.clear();
                for (size_t i = 0; i < raw_input.size(); ++i) {
                    auto tag = trivial_at[i];
                    if (!tag || !trivial[tag - 1].on) input.push_back(raw_input[i]);
                }
                native_solve(component, edges, effect, route, record);
                if (rejected) break;
                bool retry = false;
                auto reactivate = [&](uint32_t rank) {
                    if (!rank) return;
                    auto t = trivial_at[rank - 1];
                    if (t && trivial[t - 1].on) {
                        trivial[t - 1].on = false;
                        retry = true;
                    }
                };
                for (auto u : arrivals) {
                    auto cell = route[u].cell;
                    reactivate(raw_rank[cell]);
                    auto mask = one_hop.occupied(raw_rank.data(), cell);
                    for (; mask; mask &= mask - 1)
                        reactivate(raw_rank[cell + grid.predecode.offsets[std::countr_zero(mask)]]);
                }
                if (!retry) break;
                ++peel_replays;
                if (++attempt == 2)
                    for (auto& t : trivial)
                        t.on = false;
            }
            input.swap(raw_input);
            for (auto u : input)
                raw_rank[route[u].cell] = 0;
            for (const auto& t : trivial)
                if (t.on) selected.push_back(t.edge);
        } else
            native_solve(component, edges, effect, route, record);
        if (rejected) return;
        if (reusable && granular) {
            for (int u : arrivals)
                reopen_at(u);
            if (!activated.empty()) {
                finish_reopening();
                if (retry == 2) reusable = nullptr;
                if (proposed) proposed->start();
                solve(component, edges, effect, route, record, retry + 1);
                return;
            }
        } else if (reusable) {
            for (int u : arrivals) {
                if (u >= split) continue;
                if (reusable->stable(u)) {
                    reuse_conflict = true;
                    break;
                }
                const auto& row = (*shapes)[(*shape_at)[u]];
                for (int j = 0; j < row.count; ++j) {
                    int v = u + row.delta[j];
                    if (v < split && reusable->stable(v)) {
                        reuse_conflict = true;
                        break;
                    }
                }
                if (reuse_conflict) break;
            }
        }
        if (proposed && !shared_witness) {
            auto& cache = *proposed;
            auto add = [&](int u) {
                if (u >= split) cache.add(u - split, u < stable_begin || u >= stable_end);
            };
            if (!raw_marked)
                for (auto u : input)
                    add(u);
            for (auto u : arrivals)
                add(u);
            for (int id : long_selected) {
                const auto& e = edges[id];
                add(e.u);
                add(e.v);
            }
            for (int u : ambiguous_at)
                cache.add(u - split, true);
            if (raw_marked) {
                auto connect = [&](int u) {
                    if (u < split || !cache.stable(u - split)) return;
                    const auto& row = (*shapes)[(*shape_at)[u]];
                    for (int j = 0; j < row.count; ++j) {
                        int v = u + row.delta[j] - split;
                        if (v >= 0 && cache.membership[v] == cache.epoch + 1) {
                            cache.mark(u - split);
                            break;
                        }
                    }
                };
                for (auto u : arrivals)
                    connect(u);
                for (int id : long_selected) {
                    connect(edges[id].u);
                    connect(edges[id].v);
                }
            }
            for (size_t k = raw_dirty; k < cache.dirty.size(); ++k) {
                int u = cache.dirty[k] + split;
                const auto& row = (*shapes)[(*shape_at)[u]];
                for (int j = 0; j < row.count; ++j) {
                    int v = u + row.delta[j] - split;
                    if (v >= 0 && cache.stable(v)) cache.mark(v);
                }
            }
        }
        if (compact_actions && !applied && !shared_witness) {
            auto* save = proposed;
            for (int id : selected) {
                uint32_t a = (*compact_actions)[id], tag = (a >> 7) & 127;
                uint64_t weight = action_values[a & 127];
                if (id < first_uncommitted) {
                    packed += weight;
#ifdef SBB_WINDOW_ASYNC_CSS
                    if (tag == 1) {
                        int target = effect.carry_id(id);
                        if (target >= 0) carry.push_back(target);
                    }
#else
                    if (tag == 1 && effect[id].carry >= 0) carry.push_back(effect[id].carry);
#endif
                } else if (save && save->stable(a >> 14)) {
                    save->packed += weight;
                    save->edge_ids.push_back(id);
                }
                coverage |= crossing_bit[tag];
                if (id >= far_first_edge) far_edges.push_back(id);
            }
            return;
        }
        if (actions && !applied && !shared_witness) {
            auto* save = proposed;
            for (int id : selected) {
                const auto& a = (*actions)[id];
                if (id < first_uncommitted)
                    packed += a.weight_obs;
                else if (save && save->stable(a.relative)) {
                    save->packed += a.weight_obs;
                    save->edge_ids.push_back(id);
                }
                if (a.flags) {
                    coverage |= crossing_bit[a.flags >> 24];
                    if (auto local = a.flags & 0xffffffu) carry.push_back(split + local - 1);
                }
                if (id >= far_first_edge) far_edges.push_back(id);
            }
            return;
        }
        for (size_t k = applied; k < selected.size(); ++k) {
            int id = selected[k];
            const auto& e = effect[id];
            packed += e.weight_and_observable;
            coverage |= e.time_crossings;
            if (e.carry >= 0) carry.push_back(e.carry);
            if (id >= far_first_edge) far_edges.push_back(id);
        }
        if (proposed && !shared_witness) {
            for (int id : selected) {
                if (id < first_buffer_edge) continue;
                const auto& edge = edges[id];
                if (proposed->stable(edge.u - split)) {
                    proposed->packed += uint64_t(edge.w) | (uint64_t(edge.obs) << 63);
                    proposed->edge_ids.push_back(id);
                }
            }
        }
    }
};

} // namespace
} // namespace sbb
