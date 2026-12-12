#pragma once

#include "window_lane.h"

namespace sbb {
namespace {
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
struct WindowPhysicalGeometry {
    std::vector<Edge> physical{{}};
    std::vector<bool> artificial{false};
    std::vector<SeedAddress> route;
    std::vector<int> time;
    std::vector<CommitEffect> effects{{}};
    std::vector<EdgeAction> actions;

    std::vector<std::vector<int>> slot_ids;
    bool equivalent(const WindowPhysicalGeometry& o) const {
        const auto edge = [](const Edge& x) { return std::tuple{x.u, x.v, x.w, x.obs}; };
        const auto effect = [](const CommitEffect& x) {
            return std::tuple{x.weight_and_observable, x.time_crossings, x.carry};
        };
        const auto action = [](const EdgeAction& x) { return std::tuple{x.weight_obs, x.relative, x.flags}; };
        const auto seed = [](const SeedAddress& x) { return std::pair{x.local_css, x.cell}; };
        return std::ranges::equal(physical, o.physical, {}, edge, edge) && artificial == o.artificial &&
               std::ranges::equal(effects, o.effects, {}, effect, effect) &&
               std::ranges::equal(actions, o.actions, {}, action, action) &&
               std::ranges::equal(route, o.route, {}, seed, seed) && time == o.time && slot_ids == o.slot_ids;
    }
};
#endif
// Compile the graph for one pair of adjacent blocks. Interior windows
// with the same layer sequence reuse this plan as the stream advances.
class WindowPlan {
public:
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
    std::shared_ptr<const WindowPhysicalGeometry> geometry;
    std::vector<std::shared_ptr<const void>> native_tables;
#endif
    using Decoder = beyond_blossom::structured::ComponentDecoder;
    std::vector<std::unique_ptr<Decoder>> replicas;
    int css_count = 0, shards = 1;
    std::vector<uint8_t> owner, home, seam, reopened;
    std::vector<int> changed_cells;
    std::vector<std::array<int, 12>> neighbors;
    std::vector<uint8_t> degrees;
    std::vector<NeighborShape> shapes;
    std::vector<uint16_t> shape_at;
    std::vector<int> search, nearby, nearby_start;
    std::vector<uint8_t> time_seam;
    int hops = 1;
    bool balance = false, quiet = false, odd_merge = false;
    int geom = 0;
    std::array<std::vector<uint8_t>, 2> around;
    std::array<int, 2> around_center{};
    std::vector<int> fringe, union_parent, union_size;
    struct RawGroup {
        int begin, end;
        uint8_t home;
        bool odd;
    };
    std::vector<RawGroup> raw_groups;
    std::vector<uint32_t> local_group;
    std::vector<int> raw_members, time_count, cuts;
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
    WindowTableView<Edge> physical; // local IDs, index 0 denotes no edge
    WindowTableView<bool> artificial;
    std::vector<Lane> lanes;
    WindowTableView<SeedAddress> route;
    WindowTableView<int> time;
    int width, commit_limit, far_limit;
    uint64_t coverage_needed = uint64_t{1} << 63;
    WindowTableView<CommitEffect> effects;
    WindowTableView<EdgeAction> actions;
#else
    std::vector<Edge> physical{{}}; // local IDs, index 0 denotes no edge
    std::vector<bool> artificial{false};
    std::vector<Lane> lanes;
    std::vector<SeedAddress> route;
    std::vector<int> time;
    int width, commit_limit, far_limit;
    uint64_t coverage_needed = uint64_t{1} << 63;
#ifdef SBB_WINDOW_ASYNC_CSS
    EffectView effects;
#else
    std::vector<CommitEffect> effects{{}};
#endif
    std::vector<EdgeAction> actions;
#endif
    std::vector<uint32_t> compact_actions;
    std::array<uint64_t, 128> action_values{};

    // The far-time cut turns outgoing edges into temporary boundary edges at
    // their original cost. The past side is closed: cross-past edges have
    // already been assigned to an earlier commit.
    WindowPlan(const Graph& g, int start, int end, size_t worker_count, bool subdomain = false) {
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
        auto build = std::make_shared<WindowPhysicalGeometry>();
        auto& physical = build->physical;
        auto& artificial = build->artificial;
        auto& route = build->route;
        auto& time = build->time;
        auto& effects = build->effects;
        auto& actions = build->actions;

#endif
        const int base = g.offset(start);
        const int n = g.offset(end) - base;
        width = end - start;
        const bool final = end == g.rounds + 1;
        commit_limit = subdomain ? 0 : (final ? n : g.offset(start + g.distance) - base);
        if (!final)
            for (int t = g.distance - 1; t < width - 1; ++t)
                coverage_needed |= uint64_t{1} << ((t - g.distance + 1) % 63);
        std::unordered_map<uint64_t, LocalEdge> labels;
        time.resize(n);
        beyond_blossom::BackendUserGraph local(n, 1);
        beyond_blossom::StaticGridSpec spec{size_t(g.distance), size_t(end - start - 1), true, {}, {}};
        auto simd = std::getenv("SBB_WINDOW_SIMD");
        if (simd) {
            std::string_view mode(simd);
            if (mode == "avx2") spec.simd = beyond_blossom::GridSimd::avx2;
            if (mode == "avx512") spec.simd = beyond_blossom::GridSimd::avx512;
            if (mode == "avx512vl") spec.simd = beyond_blossom::GridSimd::avx512vl;
        }
        for (int t = start; t < end; ++t) {
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                time[u - base] = t - start;
                auto xy = g.xy(u);
                spec.coordinates.push_back({xy[0], xy[1], t - start});
            }
            g.for_layer(t, [&](Edge e) {
                if (e.v >= 0 && e.u > e.v) std::swap(e.u, e.v);
                int u = e.u - base;
                if (u < 0 || u >= n) throw std::logic_error("Layer does not own the earlier endpoint");
                bool cut = e.v >= base + n;
                int v = cut || e.v < 0 ? -1 : e.v - base;
                if (v < -1 || (e.w & 1) || e.w <= 0)
                    throw std::invalid_argument("Expected positive even edge costs and ordered layers");
                LocalEdge label{e.w, cut ? 0 : e.obs, cut};
                auto [it, fresh] = labels.emplace(edge_key(u, v), label);
                if (!fresh) {
                    if (v >= 0) throw std::logic_error("Duplicate ordinary window edge");
                    // A physical and several temporary boundaries may coincide.
                    // Preserve the cheapest edge, preferring physical on ties.
                    auto& old = it->second;
                    if (e.w < old.w || (e.w == old.w && !cut)) old = label;
                }
                if (v >= 0) {
                    local.add_or_merge_edge(u, v, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                            e.w / 2, -1);
                }
            });
        }
        if (subdomain && start > 0)
            g.for_layer(start - 1, [&](Edge edge) {
                if (edge.v < base || edge.v >= base + n) return;
                auto [it, new_edge] =
                    labels.try_emplace(edge_key(edge.v - base, -1), LocalEdge{edge.w, 0, true});
                if (!new_edge && edge.w < it->second.w) it->second = {edge.w, 0, true};
            });
        for (int u = 0; u < n; ++u) {
            auto it = labels.find(edge_key(u, -1));
            if (it == labels.end()) continue;
            const auto& e = it->second;
            local.add_or_merge_boundary_edge(u, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                             e.w / 2, -1);
        }
        auto add_replica = [&] {
            auto d = std::make_unique<Decoder>(local, spec, beyond_blossom::NUM_DISTINCT_WEIGHTS, true, true);
            d->initialize_serial_seed_storage();
            replicas.push_back(std::move(d));
        };
        add_replica();
        css_count = replicas.front()->components().size();
        shards = std::max(1, int(worker_count + 1) / css_count);
        if (shards * css_count > 63) throw std::invalid_argument("At most 63 window workers");
        for (int i = 1; i < shards; ++i)
            add_replica();
        std::unordered_map<uint64_t, int> index;
        index.reserve(labels.size());
#ifdef SBB_WINDOW_ASYNC_CSS
        if (auto v = std::getenv("SBB_WINDOW_SPARSE_EFFECTS"); v && std::atoi(v))
            effects.bind(physical, time, artificial, commit_limit, g.distance, final);
#endif
        std::vector<uint64_t> keys;
        keys.reserve(labels.size());
        for (const auto& [key, label] : labels)
            keys.push_back(key);
        std::sort(keys.begin(), keys.end());
        for (auto key : keys) {
            const auto& label = labels.at(key);
            index.emplace(key, int(physical.size()));
            const int u = int(key >> 32), v = int(uint32_t(key));
            physical.push_back({u, v, label.w, label.obs});
            artificial.push_back(label.artificial);
            CommitEffect e;
            if (u < commit_limit) {
                if (label.artificial) throw std::logic_error("Committing a temporary boundary edge");
                e.weight_and_observable = uint64_t(label.w) | (uint64_t(label.obs) << 63);
                if (v >= commit_limit) e.carry = v;
            }
            if (!final && v >= 0 && time[u] != time[v] && time[u] >= g.distance - 1)
                e.time_crossings |= uint64_t{1} << ((time[u] - g.distance + 1) % 63);
            if (label.artificial) e.time_crossings |= uint64_t{1} << 63;
            effects.push_back(e);
        }
        route.resize(n);
        if (std::getenv("SBB_WINDOW_STRIPES")) reopened.resize(n);
        lanes.reserve(shards * css_count);
        for (auto& replica : replicas)
            for (auto& component : replica->components()) {
                for (uint32_t i = 0; i < component.global_detectors.size(); ++i) {
                    const int global = component.global_detectors[i];
                    route[global] = {uint32_t(2 * i + lanes.size() % css_count),
                                     uint32_t(component.mwpm.flooder.graph.node(i).grid_cell)};
                }
                lanes.emplace_back(component, index, physical);
                lanes.back().component_id = (lanes.size() - 1) % css_count;
            }
        const int far_begin = std::max(start, end - 4);
        far_limit = g.offset(far_begin + 1) - base;
        auto first_edge = [&](int t) {
            return int(std::lower_bound(physical.begin() + 1, physical.end(), g.offset(t) - base,
                                        [](const Edge& e, int det) { return e.u < det; }) -
                       physical.begin());
        };
        if (auto v = std::getenv("SBB_WINDOW_ACTIONS"); v && std::atoi(v) && n < 1 << 24) {
            int split = g.offset(std::min(start + g.distance, end)) - base;
            actions.reserve(physical.size());
            actions.push_back({});
            for (size_t i = 1; i < physical.size(); ++i) {
                const auto& e = physical[i];
                const auto& effect = effects[i];
                uint32_t flags = effect.carry < 0 ? 0u : uint32_t(1 + effect.carry - split);
                if (auto mask = effect.time_crossings) flags |= uint32_t(1 + std::countr_zero(mask)) << 24;
                actions.push_back({uint64_t(e.w) | (uint64_t(e.obs) << 63), e.u - split, flags});
            }
        }
        if (auto cfg = std::getenv("SBB_WINDOW_ACTIONS"); cfg && std::atoi(cfg) >= 2 && !actions.empty()) {
            std::map<uint64_t, uint32_t> weights;
            compact_actions.reserve(actions.size());
            compact_actions.push_back(0);
            for (size_t id = 1; id < actions.size(); ++id) {
                const auto& a = actions[id];
                auto [it, first] = weights.try_emplace(a.weight_obs, weights.size());
                if (it->second >= 128 || a.relative >= (1 << 18)) {
                    compact_actions.clear();
                    break;
                }
                auto tag = a.flags >> 24;
                if ((a.flags & 0xffffffu) && tag != 1) {
                    compact_actions.clear();
                    break;
                }
                action_values[it->second] = a.weight_obs;
                compact_actions.push_back((uint32_t(std::max(0, a.relative)) << 14) | (tag << 7) |
                                          it->second);
            }
            if (!compact_actions.empty()) {
                actions.clear();
                actions.shrink_to_fit();
            }
        }
        int first = 0, last = 0;
        for (int l = start; l < end;) {
            int r = l + 1;
            while (r < end && g.layer_type(r) == g.layer_type(l))
                ++r;
            if (r - l > last - first) {
                first = l;
                last = r;
            }
            l = r;
        }
        for (auto& lane : lanes) {
            lane.far_first_edge = final ? INT32_MAX : first_edge(far_begin);
            lane.time_of = &time;
            lane.split = g.offset(std::min(start + g.distance, end)) - base;
            lane.first_buffer_edge = first_edge(std::min(start + g.distance, end));
            if (!actions.empty()) lane.actions = &actions;
            if (!compact_actions.empty()) {
                lane.compact_actions = &compact_actions;
                lane.action_values = action_values.data();
            }
            lane.first_uncommitted = subdomain ? 0 : final ? physical.size() : lane.first_buffer_edge;
            lane.early_end = g.offset(std::min(start + 2, end)) - base;
            lane.late_start = g.offset(std::min(start + g.distance - 2, end)) - base;
            if (last - first >= 5) {
                lane.bulk_start = first - start + 1;
                lane.bulk_end = last - start - 2;
                lane.bulk_base = g.offset(first) - base;
                lane.detector_stride = g.offset(first + 1) - g.offset(first);
                lane.edge_stride = first_edge(first + 2) - first_edge(first + 1);
            }
        }
        bool reuse = std::getenv("SBB_WINDOW_REUSE") && std::atoi(std::getenv("SBB_WINDOW_REUSE")) != 0;
        const bool witness_geometry = final || reuse || subdomain || std::getenv("SBB_WINDOW_STRIPES");
        if (shards > 1 || witness_geometry) {
            neighbors.resize(n);
            degrees.resize(n);
            for (size_t id = 1; id < physical.size(); ++id) {
                const auto& e = physical[id];
                if (e.v < 0) continue;
                neighbors[e.u].at(degrees[e.u]++) = e.v;
                neighbors[e.v].at(degrees[e.v]++) = e.u;
            }
        }
        if (witness_geometry) {
            const bool compress = shards == 1;
            std::map<NeighborShape, uint16_t> index;
            shape_at.resize(n);
            for (int u = 0; u < n; ++u) {
                NeighborShape row;
                row.count = degrees[u];
                for (int j = 0; j < row.count; ++j)
                    row.delta[j] = neighbors[u][j] - u;
                std::sort(row.delta.begin(), row.delta.begin() + row.count);
                auto [it, fresh] = index.try_emplace(row, shapes.size());
                if (fresh) {
                    if (shapes.size() > UINT16_MAX) throw std::logic_error("Too many stencil shapes");
                    shapes.push_back(row);
                }
                shape_at[u] = it->second;
            }
            if (compress) {
                neighbors.clear();
                neighbors.shrink_to_fit();
                degrees.clear();
                degrees.shrink_to_fit();
            }
            const bool granular = shards == 1 && !std::getenv("SBB_WINDOW_STRIPES") &&
                                  std::getenv("SBB_WINDOW_GRANULAR") &&
                                  std::atoi(std::getenv("SBB_WINDOW_GRANULAR"));
            int guard = granular ? 1 : 2;
            if (auto cfg = std::getenv("SBB_WINDOW_REUSE_GUARD"))
                guard = std::clamp(std::atoi(cfg), guard, g.distance);
            for (auto& lane : lanes) {
                lane.shapes = &shapes;
                lane.shape_at = &shape_at;
                lane.stable_t = g.distance;
                lane.granular = granular;
                lane.stable_begin = g.offset(std::min(start + g.distance + guard, end)) - base;
                lane.stable_end = g.offset(std::clamp(end - guard, start, end)) - base;
            }
        }
        if (shards > 1) {
            owner.resize(n);
            home.resize(n);
            seam.resize(n);
            double cap = 1;
            if (const char* cfg = std::getenv("SBB_WINDOW_FLOOD_CAP")) cap = std::atof(cfg);
            for (int j = 0; j < int(lanes.size()); ++j) {
                auto& lane = lanes[j];
                lane.all_owner = &owner;
                lane.degree_table = &degrees;
                lane.neighbor_table = &neighbors;
                lane.task_id = j + 1;
                lane.time_cap = cap == 0 ? INT64_MAX : int64_t(cap * lane.max_edge);
            }
            for (int u = 0; u < n; ++u) {
                int stripe = time[u] * shards / width;
                home[u] = 1 + stripe * css_count + route[u].css();
            }
            hops = 1;
            balance = !std::getenv("SBB_WINDOW_FIXED_SPLIT");
            time_seam.resize(width);
            time_count.resize(width);
            cuts.resize(shards - 1);
            quiet = std::getenv("SBB_WINDOW_QUIET") && std::atoi(std::getenv("SBB_WINDOW_QUIET"));
            odd_merge = std::getenv("SBB_WINDOW_ODD") && std::atoi(std::getenv("SBB_WINDOW_ODD"));
            if (auto cfg = std::getenv("SBB_WINDOW_GEOMETRIC")) geom = std::clamp(std::atoi(cfg), 0, 3);
            if (geom) {
                odd_merge = true;
                for (int css = 0; css < css_count; ++css) {
                    const auto& g = *component(css).seed_grid;
                    std::array<int, 12> os;
                    int span = 0;
                    for (int k = 0; k < 12; ++k) {
                        os[k] = g.selected_offset(k);
                        span = std::max(span, std::abs(os[k]));
                    }
                    int c = around_center[css] = 3 * span;
                    auto& ds = around[css];
                    ds.assign(2 * c + 1, 255);
                    for (auto a : os)
                        for (auto b : os)
                            for (auto v : os)
                                ds[c + a + b + v] = 3;
                    for (auto a : os)
                        for (auto b : os)
                            ds[c + a + b] = 2;
                    for (auto a : os)
                        ds[c + a] = 1;
                }
            }
            if (odd_merge) local_group.resize(n);
            if (const char* cfg = std::getenv("SBB_WINDOW_GROUP_HOPS"))
                hops = std::clamp(std::atoi(cfg), 1, 4);
            std::vector<int> visited(n, -1), local;
            nearby_start.reserve(n + 1);
            for (int u = 0; u < n; ++u) {
                nearby_start.push_back(nearby.size());
                visited[u] = u;
                local.clear();
                local.push_back(u);
                size_t first = 0;
                for (int h = 0; h < hops; ++h) {
                    const size_t stop = local.size();
                    for (size_t i = first; i < stop; ++i) {
                        int v = local[i];
                        for (int j = 0; j < degrees[v]; ++j) {
                            int w = neighbors[v][j];
                            if (visited[w] != u) {
                                visited[w] = u;
                                local.push_back(w);
                            }
                        }
                    }
                    first = stop;
                }
                for (size_t i = 1; i < local.size(); ++i) {
                    int w = local[i];
                    nearby.push_back(w);
                    if (home[u] != home[w]) seam[u] = 1;
                }
            }
            nearby_start.push_back(nearby.size());
        }
#ifdef SBB_SHARED_DICTIONARY
        if (auto flag = std::getenv("SBB_WINDOW_GRID_DICT"); flag && std::atoi(flag)) {
            for (auto& replica : replicas)
                for (auto& c : replica->components()) {
                    auto& grid = *c.seed_grid;
                    using Key = std::pair<decltype(grid.weights[0].values),
                                          std::remove_cvref_t<decltype(grid.observables[0])>>;
                    std::map<Key, uint32_t> dictionary;
                    auto ids = std::make_shared<std::vector<uint32_t>>(grid.weights.size());
                    std::vector<uint32_t> representatives;
                    for (size_t cell = 0; cell < grid.weights.size(); ++cell) {
                        auto [it, first] = dictionary.try_emplace(
                            {grid.weights[cell].values, grid.observables[cell]}, dictionary.size());
                        if (first) representatives.push_back(cell);
                        (*ids)[cell] = it->second;
                    }
                    grid.weights.compact(representatives, ids);
                    grid.observables.compact(representatives, ids);
                }
        }
#endif
#ifdef SBB_WINDOW_ASYNC_CSS
        if (auto v = std::getenv("SBB_WINDOW_FINAL_AGGREGATE"); final && !subdomain && v && std::atoi(v))
            prepare_final_metric();
#endif
        parent_.resize(n, -1);
        touches_.resize(n);
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
        for (auto& lane : lanes)
            build->slot_ids.push_back(std::move(lane.slot_storage));
        geometry = build;
        if (auto* pool = current_window_tables) {
            std::vector<int> key{g.distance,
                                 shards,
                                 css_count,
                                 commit_limit,
                                 int(final),
                                 int(subdomain),
                                 subdomain && start ? g.layer_type(start - 1) : -1};
            for (int t = start; t < end; ++t)
                key.push_back(g.layer_type(t));
            geometry = pool->intern(std::move(key), build);
        }
        this->physical.bind(geometry->physical);
        this->artificial.bind(geometry->artificial);
        this->route.bind(geometry->route);
        this->time.bind(geometry->time);
        this->effects.bind(geometry->effects);
        this->actions.bind(geometry->actions);

        for (size_t k = 0; k < lanes.size(); ++k) {
            auto& lane = lanes[k];
            lane.edge_for_slot = geometry->slot_ids[k].data();
            lane.time_of = &geometry->time;
            if (lane.actions) lane.actions = &geometry->actions;
        }
        if (auto* pool = current_window_tables) {
            int mode = 2;
            if (auto cfg = std::getenv("SBB_WINDOW_PIPE_NATIVE_TABLES"))
                mode = std::clamp(std::atoi(cfg), 0, 2);
            if (mode)
                for (auto& replica : replicas) {
                    for (size_t c = 0; c < replica->components().size(); ++c) {
                        auto& component = replica->components()[c];
                        std::vector<int> key{-1,         int(c),
                                             g.distance, int(subdomain),
                                             int(final), subdomain && start ? g.layer_type(start - 1) : -1};
                        for (int t = start; t < end; ++t)
                            key.push_back(g.layer_type(t));
                        native_tables.push_back(share_window_native_grid(*pool, key, *component.seed_grid));
                        auto* search = component.mwpm.search_flooder.graph.grid.get();
                        if (search)
                            for (size_t j = 0; j < search->components.size(); ++j) {
                                // A distinct leading tag separates search and matching table types.
                                auto skey = key;
                                skey[0] = -2;
                                skey.push_back(int(j));
                                auto& grid = *search->components[j];
                                if (mode >= 2) compact_window_search_grid(grid);
                                native_tables.push_back(
                                    share_window_native_grid(*pool, std::move(skey), grid));
                            }
                    }
                }
        }
#endif
    }

#ifdef SBB_WINDOW_ASYNC_CSS
    // Included in WindowPlan. Ordinary observable labels must be a vertex gauge.
    // A boundary-root label is unique if the two gauged outlet classes have
    // different shortest distances. These conditions certify native aggregate
    // observables even when the physical reconstruction picks a tied shortest path.
    std::vector<uint8_t> final_metric_ok;
    void prepare_final_metric() {
        const size_t n = route.size();
        final_metric_ok.assign(n, 1);
        std::vector<size_t> begin(n + 1);
        for (size_t k = 1; k < physical.size(); ++k) {
            auto& e = physical[k];
            if (e.v >= 0) {
                ++begin[e.u + 1];
                ++begin[e.v + 1];
            }
        }
        std::partial_sum(begin.begin(), begin.end(), begin.begin());
        auto next = begin;
        std::vector<std::pair<int, int>> adjacency(begin.back());
        for (size_t k = 1; k < physical.size(); ++k) {
            auto& e = physical[k];
            if (e.v >= 0) {
                adjacency[next[e.u]++] = {e.v, k};
                adjacency[next[e.v]++] = {e.u, k};
            }
        }
        std::vector<int8_t> gauge(n, -1);
        std::vector<int> component;
        for (int u = 0; u < int(n); ++u)
            if (gauge[u] < 0) {
                bool consistent = true;
                component.clear();
                component.push_back(u);
                gauge[u] = 0;
                for (size_t i = 0; i < component.size(); ++i) {
                    int a = component[i];
                    for (size_t k = begin[a]; k < begin[a + 1]; ++k) {
                        auto [b, e] = adjacency[k];
                        int bit = gauge[a] ^ physical[e].obs;
                        if (gauge[b] < 0) {
                            gauge[b] = bit;
                            component.push_back(b);
                        } else
                            consistent &= gauge[b] == bit;
                    }
                }
                if (!consistent)
                    for (int node : component)
                        final_metric_ok[node] = 0;
            }
        using Item = std::pair<int64_t, int>;
        std::array<std::vector<int64_t>, 2> distances;
        for (int color = 0; color < 2; ++color) {
            auto& dist = distances[color];
            dist.assign(n, INT64_MAX);
            std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
            for (size_t k = 1; k < physical.size(); ++k) {
                const auto& e = physical[k];
                if (e.v >= 0 || (gauge[e.u] ^ e.obs) != color) continue;
                if (e.w < dist[e.u]) {
                    dist[e.u] = e.w;
                    queue.emplace(e.w, e.u);
                }
            }
            while (!queue.empty()) {
                auto [value, u] = queue.top();
                queue.pop();
                if (value != dist[u]) continue;
                for (size_t k = begin[u]; k < begin[u + 1]; ++k) {
                    auto [v, e] = adjacency[k];
                    const auto w = value + physical[e].w;
                    if (w < dist[v]) {
                        dist[v] = w;
                        queue.emplace(w, v);
                    }
                }
            }
        }
        for (size_t u = 0; u < n; ++u)
            if (final_metric_ok[u] && distances[0][u] != INT64_MAX && distances[0][u] == distances[1][u])
                final_metric_ok[u] = 2;
        for (auto& l : lanes)
            l.metric_ok = &final_metric_ok;
    }
#endif

    Component& component(int task) { return replicas[task / css_count]->components()[task % css_count]; }

    void dispatch(const std::vector<uint32_t>& input) {
        for (auto& lane : lanes)
            lane.input.clear();
        if (shards == 1) {
            for (auto u : input)
                lanes[route[u].css()].input.push_back(u);
            return;
        }
        if (balance && !input.empty()) {
            std::fill(time_seam.begin(), time_seam.end(), 0);
            if (quiet) {
                std::fill(time_count.begin(), time_count.end(), 0);
                for (auto u : input)
                    ++time_count[time[u]];
            }
            for (int k = 1; k < shards; ++k) {
                int t = time[input[input.size() * k / shards]];
                if (quiet && width >= 2 * shards) {
                    int radius = std::max(1, width / (8 * shards));
                    int left = std::max({1, t - radius, k == 1 ? 1 : cuts[k - 2] + 1});
                    int right = std::min(width - shards + k, t + radius);
                    if (left <= right) {
                        int best = INT_MAX, chosen = left;
                        for (int j = left; j <= right; ++j) {
                            int score = 4 * (time_count[j - 1] + time_count[j]) + std::abs(j - t);
                            if (score < best) {
                                best = score;
                                chosen = j;
                            }
                        }
                        t = chosen;
                    }
                }
                cuts[k - 1] = t;
                int band = odd_merge ? std::max(2, geom) : hops;
                for (int l = std::max(t - band, 0); l < std::min(t + band + 1, width); ++l)
                    time_seam[l] = 1;
            }
            int stripe = 0;
            for (auto u : input) {
                while (stripe + 1 < shards && time[u] >= cuts[stripe])
                    ++stripe;
                owner[u] = 1 + stripe * css_count + route[u].css();
            }
        } else
            for (auto u : input)
                owner[u] = home[u];
        if (odd_merge) {
            group_odd_components(input);
            for (auto u : input)
                lanes[owner[u] - 1].input.push_back(u);
            return;
        }
        // One-hop decisions are independent only across disjoint components of
        // the induced active graph. Keep an entire connected component together.
        for (auto u : input) {
            if (balance ? !time_seam[time[u]] : !seam[u]) continue;
            for (int i = nearby_start[u]; i < nearby_start[u + 1]; ++i) {
                int v = nearby[i];
                if (!owner[v] || owner[v] == owner[u]) continue;
                auto chosen = owner[u];
                // The initial stripe owner stays connected through this
                // recoloring; enumerate the full occupied component once.
                search.clear();
                search.push_back(u);
                owner[u] = 255;
                for (size_t j = 0; j < search.size(); ++j) {
                    int at = search[j];
                    for (int k = nearby_start[at]; k < nearby_start[at + 1]; ++k) {
                        int other = nearby[k];
                        if (owner[other] && owner[other] != 255) {
                            search.push_back(other);
                            owner[other] = 255;
                        }
                    }
                }
                for (int at : search)
                    owner[at] = chosen;
                break;
            }
        }
        for (auto u : input)
            lanes[owner[u] - 1].input.push_back(u);
    }

    void group_odd_components(const std::vector<uint32_t>& input) {
        raw_groups.clear();
        raw_members.clear();
        for (auto initial : input) {
            if ((balance ? !time_seam[time[initial]] : !seam[initial]) || local_group[initial]) continue;
            const int begin = raw_members.size();
            const auto id = uint32_t(raw_groups.size() + 1);
            raw_members.push_back(initial);
            local_group[initial] = id;
            std::array<int, 64> votes{};
            for (size_t k = begin; k < raw_members.size(); ++k) {
                int u = raw_members[k];
                ++votes[owner[u]];
                for (int j = 0; j < degrees[u]; ++j) {
                    int v = neighbors[u][j];
                    if (owner[v] && !local_group[v]) {
                        local_group[v] = id;
                        raw_members.push_back(v);
                    }
                }
            }
            const int end = raw_members.size();
            uint8_t prefer = owner[initial];
            for (int k = begin; k < end; ++k) {
                auto x = owner[raw_members[k]];
                if (votes[x] > votes[prefer]) prefer = x;
            }
            raw_groups.push_back({begin, end, prefer, bool((end - begin) & 1)});
        }
        if (geom) {
            fringe.clear();
            for (auto u : input)
                if (balance ? time_seam[time[u]] : seam[u]) fringe.push_back(u);
            union_parent.resize(raw_groups.size());
            union_size.resize(raw_groups.size());
            for (int i = 0; i < int(raw_groups.size()); ++i) {
                union_parent[i] = i;
                union_size[i] = raw_groups[i].end - raw_groups[i].begin;
            }
            auto root = [&](int i) {
                while (i != union_parent[i]) {
                    union_parent[i] = union_parent[union_parent[i]];
                    i = union_parent[i];
                }
                return i;
            };
            for (size_t i = 0; i < fringe.size(); ++i) {
                int u = fringe[i], a = local_group[u] - 1;
                auto ua = route[u];
                int css = ua.css();
                int t = time[u];
                for (size_t k = i + 1; k < fringe.size() && time[fringe[k]] <= t + std::max(2, geom); ++k) {
                    int v = fringe[k], b = local_group[v] - 1;
                    auto va = route[v];
                    if (va.css() != css || raw_groups[a].home == raw_groups[b].home) continue;
                    int idx = around_center[css] + int(ua.cell) - int(va.cell);
                    if (unsigned(idx) >= around[css].size()) continue;
                    int distance = around[css][idx];
                    if (distance > 2 &&
                        (geom < 3 || distance > 3 || !raw_groups[a].odd || !raw_groups[b].odd))
                        continue;
                    int h = root(a), j = root(b);
                    if (h == j) continue;
                    if (union_size[h] < union_size[j]) std::swap(h, j);
                    union_parent[j] = h;
                    union_size[h] += union_size[j];
                }
            }
            for (int i = 0; i < int(raw_groups.size()); ++i) {
                auto& g = raw_groups[i];
                auto home = raw_groups[root(i)].home;
                for (int k = g.begin; k < g.end; ++k) {
                    int u = raw_members[k];
                    owner[u] = home;
                    local_group[u] = 0;
                }
            }
            return;
        }
        // A missed two-edge fault often leaves an odd raw component on
        // either side of a cut. Co-locate a nearby odd pair before running
        // BB. The post-solve occupied-footprint certificate decides safety.
        for (size_t id = 0; id < raw_groups.size(); ++id) {
            auto& a = raw_groups[id];
            if (!a.odd) continue;
            bool paired = false;
            for (int k = a.begin; k < a.end && !paired; ++k) {
                int u = raw_members[k];
                for (int j = 0; j < degrees[u] && !paired; ++j) {
                    int mid = neighbors[u][j];
                    for (int h = 0; h < degrees[mid]; ++h) {
                        auto other = local_group[neighbors[mid][h]];
                        if (!other || other - 1 <= id) continue;
                        auto& b = raw_groups[other - 1];
                        if (a.home == b.home || !b.odd) continue;
                        if (a.end - a.begin >= b.end - b.begin)
                            b.home = a.home;
                        else
                            a.home = b.home;
                        a.odd = b.odd = false;
                        paired = true;
                        break;
                    }
                }
            }
        }
        for (const auto& group : raw_groups)
            for (int k = group.begin; k < group.end; ++k) {
                int at = raw_members[k];
                owner[at] = group.home;
                local_group[at] = 0;
            }
    }

    void build_witness(int css, uint64_t retained) {
        auto& first = lanes[css];
        if (!first.proposed) return;
        auto& out = *first.proposed;
        auto add = [&](int u) {
            if (u >= first.split) out.add(u - first.split, u < first.stable_begin || u >= first.stable_end);
        };
        for (int j = css; j < int(lanes.size()); j += css_count)
            if (retained & (uint64_t{1} << j)) {
                auto& lane = lanes[j];
                for (auto u : lane.input)
                    add(u);
                for (auto u : lane.arrivals)
                    add(u);
                for (int id : lane.long_selected) {
                    add(physical[id].u);
                    add(physical[id].v);
                }
                for (int u : lane.ambiguous_at)
                    out.add(u - first.split, true);
            }
        for (size_t k = 0; k < out.dirty.size(); ++k) {
            int u = out.dirty[k] + first.split;
            const auto& row = shapes[shape_at[u]];
            for (int i = 0; i < row.count; ++i) {
                int v = u + row.delta[i] - first.split;
                if (v >= 0 && out.stable(v)) out.mark(v);
            }
        }
        for (int j = css; j < int(lanes.size()); j += css_count)
            if (retained & (uint64_t{1} << j)) {
                for (int id : lanes[j].selected) {
                    const auto& e = physical[id];
                    if (e.u >= first.split && out.stable(e.u - first.split)) {
                        out.packed += uint64_t(e.w) | (uint64_t(e.obs) << 63);
                        out.edge_ids.push_back(id);
                    }
                }
            }
    }

    uint64_t verify_footprints(const std::vector<uint32_t>& input) {
        uint64_t retry = 0;
        for (int j = 0; j < int(lanes.size()); ++j)
            if (lanes[j].rejected) retry |= uint64_t{1} << (j % css_count);
        for (int j = 0; j < int(lanes.size()); ++j)
            for (auto u : lanes[j].arrivals) {
                if (owner[u] && owner[u] != j + 1) retry |= uint64_t{1} << (j % css_count);
                owner[u] = j + 1;
            }
        for (int j = 0; j < int(lanes.size()); ++j) {
            if (retry & (uint64_t{1} << (j % css_count))) continue;
            for (auto u : lanes[j].arrivals) {
                for (int k = 0; k < degrees[u]; ++k) {
                    uint8_t other = owner[neighbors[u][k]];
                    if (other && other != j + 1) {
                        retry |= uint64_t{1} << (j % css_count);
                        break;
                    }
                }
            }
        }
        for (auto u : input)
            owner[u] = 0;
        for (auto& lane : lanes)
            for (auto u : lane.arrivals)
                owner[u] = 0;
        return retry;
    }

    // Union selected ordinary edges only. Physical and artificial boundaries
    // must never join separate correction paths just because both use v=-1.
    void inspect_edge(int u, int v, int limit, bool artificial) {
        int a = activate(u, limit);
        if (v < 0) {
            if (artificial) touches_[a] |= 2;
        } else {
            int b = activate(v, limit);
            if (a != b) {
                parent_[b] = a;
                touches_[a] |= touches_[b];
            }
        }
    }

    bool finish_inspection() {
        bool found = false;
        for (int u : touched_) {
            found |= touches_[u] == 3;
            parent_[u] = -1;
        }
        touched_.clear();
        return found;
    }

private:
    std::vector<int> parent_, touched_;
    std::vector<uint8_t> touches_;

    int activate(int u, int limit) {
        if (parent_[u] == -1) {
            parent_[u] = u;
            touches_[u] = u < limit;
            touched_.push_back(u);
        }
        while (parent_[u] != u) {
            parent_[u] = parent_[parent_[u]];
            u = parent_[u];
        }
        return u;
    }
};

// Included next to the plan-local structured BB decoder.
struct SlabPart {
    const std::vector<Edge>* edges = nullptr;
    int base = 0, representative = -1;
    uint64_t packed = 0, cross = 0;
    std::vector<int> selected;
    void clear() {
        packed = cross = 0;
        representative = -1;
        selected.clear();
    }
};
struct SlabBatch {
    std::vector<uint32_t> owner;
    std::vector<uint64_t> node_packed;
    std::vector<SlabPart> parts;
    uint32_t epoch = 64;
    int base = 0, end = 0;
    void reset(int low, int high, int count) {
        base = low;
        end = high;
        epoch += 64;
        if (!epoch) {
            std::fill(owner.begin(), owner.end(), 0);
            epoch = 64;
        }
        owner.resize(high - low);
        node_packed.resize(high - low);
        parts.resize(count);
        for (auto& part : parts)
            part.clear();
    }
    int candidate(int global) const {
        if (global < base || global >= end) return -1;
        auto id = owner[global - base] - epoch;
        return id < parts.size() ? int(id) : -1;
    }
};
struct SlabTask {
    WindowPlan* plan = nullptr;
    SlabBatch* output = nullptr;
    std::span<const uint32_t> events;
    int css = 0, tag = 0, global_base = 0, time_shift = 0, guard = 1, left_guard = 1;
    BlockWitness occupied;
    std::vector<int> touched, fringe;
    const std::vector<uint8_t>* bands = nullptr;
    bool defer = false, publish_only = false;
    size_t propagated = 0;
    void run() {
        auto& p = *plan;
        if (css >= p.css_count) {
            fringe.clear();
            return;
        }
        if (publish_only) {
            spread();
            publish();
            return;
        }
        auto& lane = p.lanes[css];
        lane.input.clear();
        for (auto global : events) {
            int u = global - global_base;
            if (p.route[u].css() == css) lane.input.push_back(u);
        }
        lane.slab = true;
        lane.need_arrivals = true;
        lane.slab_width = p.width;
        lane.solve(p.component(css), p.physical, p.effects, p.route, false);
        auto& part = output->parts[tag];
        part.base = global_base;
        part.edges = &p.physical;
        part.representative = global_base + p.component(css).global_detectors.front();
        occupied.membership.resize(p.route.size());
        occupied.start();
        touched.clear();
        fringe.clear();
        propagated = 0;
        auto add = [&](int u, bool ambiguous = false) {
            if (u < 0) return;
            if (occupied.membership[u] != occupied.epoch && occupied.membership[u] != occupied.epoch + 1) {
                touched.push_back(u);
                if (defer && (*bands)[p.time[u] + time_shift]) fringe.push_back(u);
            }
            int t = p.time[u];
            occupied.add(u, ambiguous || t < left_guard || t >= p.width - guard);
        };
        for (auto u : lane.input)
            add(u);
        for (auto u : lane.arrivals)
            add(u);
        for (int id : lane.long_selected) {
            add(p.physical[id].u);
            add(p.physical[id].v);
        }
        for (int u : lane.ambiguous_at)
            add(u, true);
        spread();
        if (!defer) publish();
    }
    void spread() {
        auto& p = *plan;
        for (size_t& k = propagated; k < occupied.dirty.size(); ++k) {
            int u = occupied.dirty[k];
            const auto& shape = p.shapes[p.shape_at[u]];
            for (int i = 0; i < shape.count; ++i) {
                int v = u + shape.delta[i];
                if (occupied.stable(v)) occupied.mark(v);
            }
        }
    }
    void publish() {
        auto& p = *plan;
        auto& lane = p.lanes[css];
        auto& part = output->parts[tag];
        for (int u : touched)
            if (occupied.stable(u)) {
                auto at = u + global_base - output->base;
                output->owner[at] = output->epoch + tag;
                output->node_packed[at] = 0;
            }
        for (int id : lane.selected) {
            const auto& e = p.physical[id];
            if (!occupied.stable(e.u)) continue;
            part.selected.push_back(id);
            auto packed = uint64_t(e.w) | (uint64_t(e.obs) << 63);
            part.packed += packed;
            output->node_packed[e.u + global_base - output->base] += packed;
            if (e.v >= 0 && p.time[e.u] != p.time[e.v])
                part.cross |= uint64_t{1} << ((p.time[e.u] + time_shift) % 63);
        }
    }
};
struct SlabSchedule {
    int start, end;
    std::vector<WindowPlan*> slices;
    std::vector<int> cuts, padded;
    std::vector<uint8_t> band;
};

// Reduce a sparse list of parity toggles to a unique syndrome.
template <class T> void parity_reduce(std::vector<T>& events) {
    std::sort(events.begin(), events.end());
    size_t out = 0;
    for (size_t i = 0; i < events.size();) {
        size_t j = i + 1;
        while (j < events.size() && events[j] == events[i])
            ++j;
        if ((j - i) & 1) events[out++] = events[i];
        i = j;
    }
    events.resize(out);
}

} // namespace
} // namespace sbb
