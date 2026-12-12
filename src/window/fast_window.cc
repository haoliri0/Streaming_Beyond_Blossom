#include "window_plan.h"

namespace sbb {
struct FastWindowDecoder::Impl {
    const Graph& graph;
    std::map<std::vector<int>, std::unique_ptr<WindowPlan>> plans;
    int received = 0;
    int holding_from = 0;
    bool done = false, flagged = false;
    int pred = 0;
    int64_t cost = 0;
    std::vector<uint32_t> held;
    std::vector<uint32_t> syndrome, uncached;
    int stripes = 0, block_index = 0;
    std::map<std::vector<int>, std::unique_ptr<WindowPlan>> slab_plans;
    std::vector<SlabSchedule> slab_schedule;
    std::vector<SlabTask> slab_tasks;
    std::array<SlabBatch, 2> batches;
    int slab_guard = 1, halo = 0;
    std::vector<uint8_t> assigned, original_core;
    std::vector<std::vector<uint32_t>> slab_input;
    std::vector<int> component_cells;
    std::vector<uint32_t> near_members;
    std::vector<int> near_touched;
    uint64_t slab_attempts = 0, slab_retries = 0;
    std::vector<uint32_t> flips;
    bool stream_split = false;
    std::array<std::vector<uint32_t>, 2> held_css, new_css, flip_css;
    std::vector<std::array<int, 2>> previous_colors;
    std::array<StreamInput, 2> streams;
    void split_by_css(const WindowPlan& plan, int base, std::span<const uint32_t> in,
                      std::array<std::vector<uint32_t>, 2>& out) {
#ifdef SBB_WINDOW_ASYNC_CSS
        if (plan.css_count == 1) {
            out[0].assign(in.begin(), in.end());
            out[1].clear();
            return;
        }
#endif
        for (auto& b : out) {
            b.clear();
            b.reserve(in.size());
        }
        for (auto id : in)
            out[plan.route[id - base].css()].push_back(id);
    }
    void make_color_maps() {
        previous_colors.resize(schedule.size(), {0, 1});
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
        std::map<std::tuple<WindowPlan*, WindowPlan*, int, int>, std::array<int, 2>> seen;
#endif
        for (size_t k = 1; k < schedule.size(); ++k) {
            int t = k * graph.distance;
            int old_base = graph.offset(t - graph.distance), new_base = graph.offset(t);
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
            if (!schedule[k - 1] || !schedule[k]) continue;
            const auto key = std::tuple{schedule[k - 1], schedule[k], new_base - old_base,
                                        graph.offset(t + graph.distance) - new_base};
            if (auto cached = seen.find(key); cached != seen.end()) {
                previous_colors[k] = cached->second;
                continue;
            }
#endif
            auto& prev = *schedule[k - 1];
            auto& cur = *schedule[k];
            if (prev.css_count != cur.css_count) {
                stream_split = false;
                return;
            }
            std::array<int, 2> color{-1, -1};
            for (int det = new_base; det < graph.offset(t + graph.distance); ++det) {
                int source = prev.route[det - old_base].css(), dest = cur.route[det - new_base].css();
                if (color[dest] < 0)
                    color[dest] = source;
                else if (color[dest] != source) {
                    stream_split = false;
                    return;
                }
            }
            if (cur.css_count == 2 && (color[0] < 0 || color[1] < 0 || color[0] == color[1])) {
                stream_split = false;
                return;
            }
            previous_colors[k] = color;
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
            seen.emplace(key, color);
#endif
        }
    }
    std::vector<WindowPlan*> schedule;
    uint64_t attempts = 0, retries = 0;
    bool warm = false, have_previous = false, reuse = false;
    std::array<std::array<BlockWitness, 2>, 2> witnesses;
    uint64_t reuse_attempts = 0, reuse_fallbacks = 0, reuse_saved = 0;
    int input_cache = 0;
    std::array<std::vector<Lane::CachedSeed>, 2> saved;
    struct alignas(64) Worker {
        std::atomic<WindowPlan*> job{nullptr};
        std::thread thread;
        std::exception_ptr error;
        bool record = false;
        uint64_t witness_mask = 0;
        SlabTask* slab_task = nullptr;
        static WindowPlan* stop() { return reinterpret_cast<WindowPlan*>(uintptr_t{1}); }
        Worker(int cpu, int task) {
            if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::invalid_argument("Invalid worker CPU");
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            thread = std::thread([this, task] {
                while (true) {
                    WindowPlan* p;
                    while (!(p = job.load(std::memory_order_acquire)))
                        _mm_pause();
                    if (p == stop()) return;
                    try {
                        if (slab_task)
                            slab_task->run();
                        else if (witness_mask)
                            p->build_witness(task, witness_mask);
                        else
                            p->lanes[task].solve(p->component(task), p->physical, p->effects, p->route,
                                                 record);
                    } catch (...) {
                        error = std::current_exception();
                    }
                    job.store(nullptr, std::memory_order_release);
                }
            });
            if (pthread_setaffinity_np(thread.native_handle(), sizeof(set), &set)) {
                job.store(stop(), std::memory_order_release);
                thread.join();
                throw std::runtime_error("Could not bind window worker");
            }
        }
        ~Worker() {
            job.store(stop(), std::memory_order_release);
            thread.join();
        }
    };
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::unique_ptr<detail::AuxWorker>> aux_workers;

    void solve_tasks(WindowPlan& p, uint64_t mask, bool record, uint64_t witness_mask = 0) {
        const int n = p.lanes.size();
        for (int j = 1; j < n && j <= int(workers.size()); ++j)
            if (mask & (uint64_t{1} << j)) {
                auto& w = *workers[j - 1];
                w.error = nullptr;
                w.record = record;
                w.witness_mask = witness_mask;
                w.slab_task = nullptr;
                w.job.store(&p, std::memory_order_release);
            }
        std::exception_ptr error;
        try {
            for (int j = 0; j < n; ++j)
                if ((j == 0 || j > int(workers.size())) && (mask & (uint64_t{1} << j)))
                    if (witness_mask)
                        p.build_witness(j, witness_mask);
                    else
                        p.lanes[j].solve(p.component(j), p.physical, p.effects, p.route, record);
        } catch (...) {
            error = std::current_exception();
        }
        for (int j = 1; j < n && j <= int(workers.size()); ++j)
            if (mask & (uint64_t{1} << j)) {
                auto& w = *workers[j - 1];
                while (w.job.load(std::memory_order_acquire))
                    _mm_pause();
                if (w.error) error = w.error;
            }
        if (error) std::rethrow_exception(error);
    }

    std::vector<int> plan_key(int start, int end) const {
        std::vector<int> key{end == graph.rounds + 1};
        for (int t = start; t < end; ++t)
            key.push_back(graph.layer_type(t));
        return key;
    }

    Impl(const Graph& g, const std::vector<int>& worker_cpus) : graph(g) {
        live.configure_worker();
        const bool cooperative = worker_cpus.size() >= 3 && std::getenv("SBB_WINDOW_HELPERS") &&
                                 std::atoi(std::getenv("SBB_WINDOW_HELPERS"));
        if (auto cfg = std::getenv("SBB_WINDOW_STRIPES")) stripes = std::clamp(std::atoi(cfg), 0, 16);
        if (auto cfg = std::getenv("SBB_WINDOW_HALO")) halo = std::clamp(std::atoi(cfg), 0, 6);
        if (auto cfg = std::getenv("SBB_WINDOW_SLAB_GUARD")) slab_guard = std::clamp(std::atoi(cfg), 1, 8);
        // Construction is shot-independent. Repeated bulk windows share one
        // topology and MWPM workspace, irrespective of stream duration.
        for (int start = 0; start < graph.rounds; start += g.distance) {
            const bool final = start + 2 * g.distance >= graph.rounds;
            int end = final ? graph.rounds + 1 : start + 2 * g.distance;
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
            if (!requested_window_plans.empty() && !requested_window_plans[schedule.size()]) {
                schedule.push_back(nullptr);
                if (final) break;
                continue;
            }
#endif
            auto key = plan_key(start, end);
            if (!plans.contains(key))
                plans.emplace(std::move(key),
                              std::make_unique<WindowPlan>(
                                  g, start, end, (stripes || cooperative) ? 0 : worker_cpus.size()));
            schedule.push_back(plans.at(plan_key(start, end)).get());
            if (final) break;
        }
        if (auto v = std::getenv("SBB_WINDOW_STREAM_SPLIT"))
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
            stream_split =
                std::atoi(v) && !stripes && !cooperative && worker_cpus.size() < 2 &&
                !std::any_of(
                    plans.begin(), plans.end(), [](const auto& e) { return e.second->lanes.front().peel; });
#else
            stream_split = std::atoi(v) && !stripes && !cooperative && worker_cpus.size() < 2 &&
                           !schedule.front()->lanes.front().peel;
#endif
        if (stream_split) make_color_maps();
        if (stripes) {
            slab_tasks.resize(2 * stripes);
            slab_input.resize(stripes);
            for (int a = 0; a < g.rounds; a += g.distance) {
                int z = std::min(g.rounds, a + g.distance);
                int end = z + int(z == g.rounds), width = end - a;
                int count = std::min(stripes, std::max(1, width / 3));
                SlabSchedule sched{a, end, {}, {}, {}, {}};
                sched.band.resize(width);
                for (int q = 0; q < count; ++q) {
                    int core_lo = a + width * q / count, core_hi = a + width * (q + 1) / count;
                    int lo = std::max(a, core_lo - halo), hi = std::min(end, core_hi + halo);
                    auto key = plan_key(lo, hi);
                    key.push_back(q);
                    key.push_back(lo == 0 ? -2 : g.layer_type(lo - 1));
                    if (!slab_plans.contains(key))
                        slab_plans.emplace(key, std::make_unique<WindowPlan>(g, lo, hi, 0, true));
                    sched.slices.push_back(slab_plans.at(key).get());
                    sched.cuts.push_back(core_lo);
                    sched.padded.push_back(lo);
                    if (q)
                        for (int t = std::max(a, core_lo - halo - 2); t < std::min(end, core_lo + halo + 2);
                             ++t)
                            sched.band[t - a] = 1;
                }
                sched.cuts.push_back(end);
                slab_schedule.push_back(std::move(sched));
            }
        }
        warm = std::getenv("SBB_WINDOW_OVERLAP") && std::atoi(std::getenv("SBB_WINDOW_OVERLAP")) != 0;
        reuse = std::getenv("SBB_WINDOW_REUSE") && std::atoi(std::getenv("SBB_WINDOW_REUSE")) != 0;
        if (warm || reuse) {
            int max_block = 0;
            for (int i = 0; i < graph.rounds; i += g.distance)
                max_block =
                    std::max(max_block, g.offset(std::min(i + g.distance, g.rounds + 1)) - g.offset(i));
            if (warm)
                for (auto& buffer : saved)
                    buffer.resize(max_block);
            if (reuse)
                for (auto& bank : witnesses)
                    for (auto& css : bank)
                        css.membership.resize(max_block);
        }
        if (cooperative && stripes) throw std::invalid_argument("Choose one window parallel schedule");
        for (size_t i = 0; i < worker_cpus.size(); ++i) {
            if (!cooperative || !i)
                workers.emplace_back(std::make_unique<Worker>(worker_cpus[i], i + 1));
            else
                aux_workers.emplace_back(std::make_unique<detail::AuxWorker>(worker_cpus[i]));
        }
        if (cooperative)
            for (auto& [key, p] : plans)
                for (int css = 0; css < p->css_count; ++css) {
                    auto& lane = p->lanes[css];
                    for (size_t j = css; j < aux_workers.size(); j += p->css_count)
                        lane.helpers.push_back(aux_workers[j].get());
                    if (auto cfg = std::getenv("SBB_WINDOW_HELPER_THRESHOLD"))
                        lane.helper_threshold = std::max(8, std::atoi(cfg));
                    if (auto cfg = std::getenv("SBB_WINDOW_CO_PRE")) lane.parallel_pre = std::atoi(cfg);
                    if (auto cfg = std::getenv("SBB_WINDOW_CO_POST"))
                        lane.parallel_provisional = std::atoi(cfg);
                }
    }

    void assign_slab_inputs(const SlabSchedule& s, std::span<const uint32_t> data, int base, int end) {
        int count = s.slices.size();
        for (int q = 0; q < count; ++q)
            slab_input[q].clear();
        assigned.resize(end - base);
        original_core.resize(end - base);
        int core = 0;
        for (int global : data) {
            while (core + 1 < count && global >= graph.offset(s.cuts[core + 1]))
                ++core;
            int id = global - base;
            assigned[id] = core + 1;
            original_core[id] = core;
        }
        auto neighbors = [&](int id, auto visit) {
            int q = original_core[id], begin = graph.offset(s.padded[q]) - base;
            const auto& p = *s.slices[q];
            int u = id - begin;
            const auto& row = p.shapes[p.shape_at[u]];
            for (int k = 0; k < row.count; ++k)
                visit(id + row.delta[k]);
        };
        for (int global : data) {
            int id = global - base, q = original_core[id];
            int t = s.padded[q] + s.slices[q]->time[global - graph.offset(s.padded[q])] - s.start;
            if (!s.band[t] || assigned[id] == 254) continue;
            bool cross = false;
            neighbors(id, [&](int v) {
                if (assigned[v] && assigned[v] != assigned[id]) cross = true;
            });
            if (!cross) continue;
            component_cells.clear();
            component_cells.push_back(id);
            assigned[id] = 255;
            std::array<int, 16> votes{};
            int least = id, greatest = id;
            for (size_t i = 0; i < component_cells.size(); ++i) {
                int u = component_cells[i];
                ++votes[original_core[u]];
                least = std::min(least, u);
                greatest = std::max(greatest, u);
                neighbors(u, [&](int v) {
                    if (assigned[v] && assigned[v] != 255) {
                        assigned[v] = 255;
                        component_cells.push_back(v);
                    }
                });
            }
            int best = -1;
            for (int k = 0; k < count; ++k) {
                int low = graph.offset(s.padded[k]) - base, high = low + s.slices[k]->route.size();
                if (low <= least && greatest < high && (best < 0 || votes[k] > votes[best])) best = k;
            }
            for (int u : component_cells)
                assigned[u] = best < 0 ? 254 : best + 1;
        }
        for (int global : data) {
            int u = global - base;
            if (assigned[u] != 254) slab_input[assigned[u] - 1].push_back(global);
            assigned[u] = 0;
        }
    }

    void dispatch_slab_phase(int groups, bool publish_only) {
        for (int j = 0; j < groups; ++j) {
            auto& task = slab_tasks[j];
            task.publish_only = publish_only;
            if (j > 0 && j <= int(workers.size())) {
                auto& w = *workers[j - 1];
                w.slab_task = &task;
                w.witness_mask = 0;
                w.error = nullptr;
                w.job.store(task.plan, std::memory_order_release);
            }
        }
        std::exception_ptr error;
        try {
            for (int j = 0; j < groups; ++j)
                if (!j || j > int(workers.size())) slab_tasks[j].run();
        } catch (...) {
            error = std::current_exception();
        }
        for (int j = 1; j < groups && j <= int(workers.size()); ++j) {
            auto& w = *workers[j - 1];
            while (w.job.load(std::memory_order_acquire))
                _mm_pause();
            if (w.error) error = w.error;
        }
        if (error) std::rethrow_exception(error);
    }

    void prepare_slabs(std::span<const uint32_t> data) {
        auto& batch = batches[block_index & 1];
        auto& s = slab_schedule[block_index];
        const int groups = s.slices.size() * 2;
        batch.reset(graph.offset(s.start), graph.offset(s.end), groups);
        const bool merged = halo > 0 && s.slices.size() > 1;
        if (merged) assign_slab_inputs(s, data, batch.base, batch.end);
        size_t pos = 0;
        for (size_t i = 0; i < s.slices.size(); ++i) {
            auto& plan = *s.slices[i];
            const auto stop =
                std::lower_bound(data.begin() + pos, data.end(), uint32_t(graph.offset(s.cuts[i + 1]))) -
                data.begin();
            for (int css = 0; css < 2; ++css) {
                int j = 2 * i + css;
                auto& task = slab_tasks[j];
                task.plan = &plan;
                task.output = &batch;
                task.events =
                    merged ? std::span<const uint32_t>(slab_input[i]) : data.subspan(pos, stop - pos);
                task.css = css;
                task.tag = j;
                task.global_base = graph.offset(s.padded[i]);
                task.time_shift = s.padded[i] - s.start;
                task.guard = slab_guard;
                task.left_guard = s.padded[i] > s.start ? slab_guard : std::max(slab_guard, 2);
                task.defer = merged;
                task.bands = &s.band;
            }
            pos = stop;
        }
        dispatch_slab_phase(groups, false);
        if (!merged) return;
        near_members.resize(batch.end - batch.base);
        near_touched.clear();
        for (int j = 0; j < groups; ++j) {
            auto& task = slab_tasks[j];
            int shift = task.global_base - batch.base;
            for (int u : task.fringe) {
                int at = shift + u;
                if (!near_members[at]) near_touched.push_back(at);
                near_members[at] |= uint32_t{1} << j;
            }
        }
        for (int j = 0; j < groups; ++j) {
            auto& task = slab_tasks[j];
            int shift = task.global_base - batch.base;
            auto& p = *task.plan;
            uint32_t other = ~(uint32_t{1} << j);
            for (int u : task.fringe)
                if (task.occupied.stable(u)) {
                    int at = shift + u;
                    if (near_members[at] & other) {
                        task.occupied.mark(u);
                        continue;
                    }
                    const auto& row = p.shapes[p.shape_at[u]];
                    for (int k = 0; k < row.count; ++k)
                        if (near_members[at + row.delta[k]] & other) {
                            task.occupied.mark(u);
                            break;
                        }
                }
        }
        for (int at : near_touched)
            near_members[at] = 0;
        dispatch_slab_phase(groups, true);
    }

    void solve_with_slabs(WindowPlan& p, int base, int limit, bool final, std::vector<Edge>* trace) {
        auto& fresh = batches[block_index & 1];
        auto* old = block_index ? &batches[1 - (block_index & 1)] : nullptr;
        const int old_count = old ? old->parts.size() : 0;
        const int nt = old_count + fresh.parts.size();
        const uint64_t all = nt == 64 ? ~uint64_t{0} : (uint64_t{1} << nt) - 1;
        uint64_t accepted = all;
        std::array<uint64_t, 64> excluded_cost{};
        for (int u : p.changed_cells)
            p.reopened[u] = 0;
        p.changed_cells.clear();
        std::array<uint8_t, 64> css_of{};
        for (int j = 0; j < nt; ++j) {
            const auto& part = j < old_count ? old->parts[j] : fresh.parts[j - old_count];
            if (part.representative >= 0) css_of[j] = p.route[part.representative - base].css();
        }
        auto part_for = [&](int global) {
            if (old && global < fresh.base) return old->candidate(global);
            int j = fresh.candidate(global);
            return j < 0 ? -1 : old_count + j;
        };
        uint64_t working = (uint64_t{1} << p.css_count) - 1;
        int iteration = 0;
        while (working) {
            for (int css = 0; css < p.css_count; ++css)
                if (working & (uint64_t{1} << css)) {
                    auto& lane = p.lanes[css];
                    lane.input.clear();
                    lane.need_arrivals = true;
                }
            for (auto u : syndrome) {
                int css = p.route[u].css();
                if (!(working & (uint64_t{1} << css))) continue;
                int group = part_for(u + base);
                if (group >= 0 && !p.reopened[u] && (accepted & (uint64_t{1} << group))) {
                    if (iteration == 0) ++reuse_saved;
                    continue;
                }
                p.lanes[css].input.push_back(u);
            }
            solve_tasks(p, working, false);
            uint64_t affected = 0;
            const size_t first = p.changed_cells.size();
            auto seen = [&](int u) {
                if (p.reopened[u]) return;
                int g = part_for(u + base);
                if (g >= 0 && (accepted & (uint64_t{1} << g))) {
                    affected |= uint64_t{1} << g;
                    p.reopened[u] = 1;
                    p.changed_cells.push_back(u);
                }
            };
            for (int css = 0; css < p.css_count; ++css)
                if (working & (uint64_t{1} << css)) {
                    for (int u : p.lanes[css].arrivals) {
                        seen(u);
                        const auto& row = p.shapes[p.shape_at[u]];
                        for (int k = 0; k < row.count; ++k)
                            seen(u + row.delta[k]);
                    }
                }
            affected &= accepted;
            working = 0;
            if (!affected) break;
            // Reactivate just the connected occupied component that a new
            // flood approaches. Other independent components in the same
            // temporal slice retain their original matching.
            for (size_t k = first; k < p.changed_cells.size(); ++k) {
                int u = p.changed_cells[k], global = u + base, group = part_for(global);
                auto& batch = group < old_count ? *old : fresh;
                excluded_cost[group] += batch.node_packed[global - batch.base];
                const auto& row = p.shapes[p.shape_at[u]];
                for (int i = 0; i < row.count; ++i) {
                    int v = u + row.delta[i];
                    if (!p.reopened[v] && part_for(v + base) == group) {
                        p.reopened[v] = 1;
                        p.changed_cells.push_back(v);
                    }
                }
            }
            for (int j = 0; j < nt; ++j)
                if (affected & (uint64_t{1} << j)) working |= uint64_t{1} << css_of[j];
            slab_retries += std::popcount(working);
            if (++iteration == 3)
                for (int j = 0; j < nt; ++j)
                    if (working & (uint64_t{1} << css_of[j])) accepted &= ~(uint64_t{1} << j);
        }
        slab_attempts += p.css_count;
        uint64_t cover = 0;
        for (auto& lane : p.lanes) {
            pred ^= int(lane.packed >> 63);
            cost += int64_t(lane.packed & INT64_MAX);
            cover |= lane.coverage;
            for (auto u : lane.carry)
                flips.push_back(u + base);
            if (trace)
                for (int id : lane.selected) {
                    const auto& e = p.physical[id];
                    if (e.u < limit) trace->push_back({e.u + base, e.v < 0 ? -1 : e.v + base, e.w, e.obs});
                }
        }
        for (int j = 0; j < nt; ++j)
            if (accepted & (uint64_t{1} << j)) {
                auto& part = j < old_count ? old->parts[j] : fresh.parts[j - old_count];
                if (j >= old_count) cover |= part.cross << 1;
                if (j < old_count || final) {
                    uint64_t packed = part.packed - excluded_cost[j];
                    pred ^= int(packed >> 63);
                    cost += int64_t(packed & INT64_MAX);
                    if (trace)
                        for (int id : part.selected) {
                            auto& e = (*part.edges)[id];
                            if (p.reopened[e.u + part.base - base]) continue;
                            trace->push_back({e.u + part.base, e.v < 0 ? -1 : e.v + part.base, e.w, e.obs});
                        }
                }
            }
        if (flagged || (cover & p.coverage_needed) != p.coverage_needed) return;
        for (int css = 0; css < p.css_count && !flagged; ++css) {
            auto inspect = [&](bool tail) {
                const auto& lane = p.lanes[css];
                for (int id : (tail ? lane.far_edges : lane.selected)) {
                    auto& e = p.physical[id];
                    p.inspect_edge(e.u, e.v, tail ? p.far_limit : limit, p.artificial[id]);
                }
                for (int j = old_count; j < nt; ++j)
                    if (css_of[j] == css && (accepted & (uint64_t{1} << j))) {
                        auto& part = fresh.parts[j - old_count];
                        for (int id : part.selected) {
                            auto& e = (*part.edges)[id];
                            int u = e.u + part.base - base;
                            if (p.reopened[u] || (tail && p.time[u] < p.width - 4)) continue;
                            p.inspect_edge(u, e.v < 0 ? -1 : e.v + part.base - base,
                                           tail ? p.far_limit : limit, false);
                        }
                    }
                return p.finish_inspection();
            };
            if (inspect(true)) flagged = inspect(false);
        }
    }

    // Included in FastWindowDecoder::Impl. The final graph is unchanged while a
    // measured prefix grows. Every independent occupied component of its provisional
    // solution can be reused until a new syndrome or residual wave contacts it.
    bool final_pending = false;
    int final_cut = 0;
    std::vector<uint32_t> prefix_events, prefix_syndrome, prefix_held;
    std::array<BlockWitness, 2> terminal;
    std::vector<uint8_t> final_raw;
    std::vector<uint64_t> final_node_cost;
    std::vector<int> final_cost_cells;
    std::array<std::vector<uint32_t>, 2> pending_final_raw, deferred_final_raw;
    double final_clock_cap = [] {
        auto v = std::getenv("SBB_WINDOW_FINAL_CAP");
        return v ? std::atof(v) : -1.;
    }();
    void check_sorted(std::span<const uint32_t> in, int lo, int hi) const {
        if (std::adjacent_find(in.begin(), in.end(), std::greater_equal<uint32_t>()) != in.end() ||
            (!in.empty() && (in.front() < uint32_t(lo) || in.back() >= uint32_t(hi))))
            throw std::invalid_argument("Invalid sparse detector range in final block");
    }
    void prepare_final(std::span<const uint32_t> prefix, int stop) {
        if (done || final_pending || received + graph.distance < graph.rounds || stop < received ||
            stop > graph.rounds)
            throw std::invalid_argument("A final prefix must be an initial part of the pending final block");
        auto& p = *schedule[holding_from / graph.distance];
        if (stripes) throw std::invalid_argument("Final prefix uses the serial or parallel CSS schedule");
        check_sorted(prefix, graph.offset(received), graph.offset(stop));
        int base = graph.offset(holding_from);
        prefix_held.clear();
        if (stream_split) {
            for (const auto& v : held_css)
                prefix_held.insert(prefix_held.end(), v.begin(), v.end());
            std::sort(prefix_held.begin(), prefix_held.end());
        } else
            prefix_held = held;
        prefix_events.assign(prefix.begin(), prefix.end());
        for (auto u : prefix_syndrome)
            final_raw[u] = 0;
        for (int u : final_cost_cells)
            final_node_cost[u] = 0;
        final_cost_cells.clear();
        final_raw.resize(p.route.size());
        final_node_cost.resize(p.route.size());
        prefix_syndrome.clear();
        parity_reduce(flips);
        std::set_symmetric_difference(prefix_held.begin(), prefix_held.end(), flips.begin(), flips.end(),
                                      std::back_inserter(prefix_syndrome));
        prefix_syndrome.insert(prefix_syndrome.end(), prefix.begin(), prefix.end());
        for (auto& u : prefix_syndrome) {
            u -= base;
            final_raw[u] = 1;
        }
        std::array<bool, 2> saved_granular{};
        std::array<int64_t, 2> prior_cap{};
        for (auto& l : p.lanes) {
            l.joined_input = nullptr;
            l.stream = nullptr;
            l.previous = nullptr;
            l.next = nullptr;
            l.reusable = nullptr;
            l.proposed = nullptr;
#ifdef SBB_WINDOW_ASYNC_CSS
            l.aggregate_terminal = false;
#endif
            l.need_arrivals = true;
            l.capture_whole = true;
        }
        for (int css = 0; css < p.css_count; ++css) {
            auto& l = p.lanes[css];
            prior_cap[css] = l.time_cap;
            l.bounded_prefix = final_clock_cap >= 0;
            if (l.bounded_prefix) l.time_cap = int64_t(l.min_edge * final_clock_cap);
            saved_granular[css] = l.granular;
            l.granular = true;
            l.joined_input = &prefix_syndrome;
        }
        if (reuse && have_previous && p.shards == 1) {
            for (auto& prior : witnesses[input_cache]) {
                if (prior.edge_ids.empty()) continue;
                const auto& e = (*prior.physical)[prior.edge_ids.front()];
                auto& l = p.lanes[p.route[e.u + prior.base - base].css()];
                l.reusable = &prior;
            }
            for (auto id : flips) {
                int u = id - base;
                p.lanes[p.route[u].css()].reopen_at(u);
            }
            for (auto& l : p.lanes)
                l.finish_reopening();
        }
        solve_tasks(p, (uint64_t{1} << p.css_count) - 1, false);
        for (int css = 0; css < p.css_count; ++css) {
            auto& l = p.lanes[css];
            auto& saved = terminal[css];
            saved.membership.resize(p.route.size());
            saved.start();
            saved.base = base;
            saved.origin = 0;
            saved.physical = &p.physical;
            for (int u : l.input)
                saved.add(u, false);
            for (int u : l.arrivals)
                saved.add(u, false);
            for (int id : l.long_selected) {
                const auto& e = p.physical[id];
                saved.add(e.u, false);
                if (e.v >= 0) saved.add(e.v, false);
            }
            saved.edge_ids.assign(l.selected.begin(), l.selected.end());
            saved.packed = l.packed;
            if (auto* old = l.reusable) {
                for (auto u : old->points)
                    if (old->stable(u)) saved.add(u, false);
                if (!old->record_points)
                    for (int u = 0; u < l.split; ++u)
                        if (old->stable(u)) saved.add(u, false);
                saved.packed += old->packed;
                for (int id : old->edge_ids) {
                    const auto& e = (*old->physical)[id];
                    int u = e.u + old->base - base;
                    const auto a = p.route[u];
                    int slot;
                    if (e.v < 0)
                        slot = std::countr_zero(p.component(css).seed_grid->boundary_mask[a.cell]);
                    else {
                        auto b = p.route[e.v + old->base - base];
                        slot = l.slot_for_offset[int(b.cell) - int(a.cell) + l.shift];
                    }
#ifdef SBB_WINDOW_ASYNC_CSS
                    int current = l.slot_edge(a.cell * l.cell_stride + slot);
#else
                    int current = l.edge_for_slot[a.cell * l.cell_stride + slot];
#endif
                    saved.edge_ids.push_back(current);
                }
            }
            for (int id : saved.edge_ids) {
                const auto& e = p.physical[id];
                if (!final_node_cost[e.u]) final_cost_cells.push_back(e.u);
                final_node_cost[e.u] += p.effects[id].weight_and_observable;
            }
            auto& deferred = deferred_final_raw[css];
            deferred.clear();
            if (l.bounded_prefix && !l.poison.empty()) {
                int original_split = l.split;
                l.split = p.route.size();
                l.reusable = &saved;
                for (int u : l.poison)
                    l.reopen_at(u);
                l.expand_reopened_component();
                for (int u : l.activated) {
                    saved.packed -= final_node_cost[u];
                    if (final_raw[u]) deferred.push_back(u);
                }
                l.activated.clear();
                l.split = original_split;
            }
            l.bounded_prefix = false;
            l.time_cap = prior_cap[css];
            l.need_arrivals = false;
            l.capture_whole = false;
            l.reusable = nullptr;
            l.joined_input = nullptr;
            l.granular = saved_granular[css];
        }
        final_cut = stop;
        final_pending = true;
    }
    void finish_final(std::span<const uint32_t> suffix, std::vector<Edge>* trace) {
        if (!final_pending || done)
            throw std::logic_error("Prepare a final prefix before accepting its suffix");
        check_sorted(suffix, graph.offset(final_cut), graph.offset(graph.rounds + 1));
        int base = graph.offset(holding_from);
        auto& p = *schedule[holding_from / graph.distance];
        std::array<int, 2> old_split{};
        std::array<bool, 2> old_granular{};
        for (int css = 0; css < p.css_count; ++css) {
            auto& l = p.lanes[css];
            old_split[css] = l.split;
            old_granular[css] = l.granular;
            l.split = p.route.size();
            l.granular = false;
            l.proposed = nullptr;
            l.shared_witness = false;
#ifdef SBB_WINDOW_ASYNC_CSS
            l.aggregate_terminal = false;
#endif
            l.stream = nullptr;
            l.joined_input = nullptr;
            l.need_arrivals = true;
            l.reusable = &terminal[css];
            l.selected.clear();
            l.packed = 0;
            pending_final_raw[css] = deferred_final_raw[css];
        }
        for (auto id : suffix) {
            int u = id - base;
            auto css = p.route[u].css();
            pending_final_raw[css].push_back(u);
            p.lanes[css].reopen_at(u);
        }
        auto collect = [&](int css) {
            auto& l = p.lanes[css];
            auto& bank = terminal[css];
            auto& pending = pending_final_raw[css];
            l.expand_reopened_component();
            for (int u : l.activated) {
                bank.packed -= final_node_cost[u];
                if (final_raw[u]) pending.push_back(u);
            }
            l.activated.clear();
            l.reusable = nullptr;
            std::sort(pending.begin(), pending.end());
            l.input = pending;
        };
        uint64_t mask = 0;
        for (int css = 0; css < p.css_count; ++css) {
            collect(css);
            if (!pending_final_raw[css].empty()) mask |= uint64_t{1} << css;
        }
        while (mask) {
            solve_tasks(p, mask, false);
            uint64_t retry = 0;
            for (int css = 0; css < p.css_count; ++css)
                if (mask & (uint64_t{1} << css)) {
                    auto& l = p.lanes[css];
                    l.reusable = &terminal[css];
                    for (int u : l.arrivals)
                        l.reopen_at(u);
                    if (!l.activated.empty()) {
                        retry |= uint64_t{1} << css;
                        collect(css);
                    }
                    l.reusable = nullptr;
                }
            mask = retry;
        }
        for (int css = 0; css < p.css_count; ++css) {
            auto& l = p.lanes[css];
            auto& bank = terminal[css];
            const uint64_t packed = l.packed + bank.packed;
            cost += int64_t(packed & INT64_MAX);
            pred ^= int(packed >> 63);
            if (trace) {
                auto emit = [&](int id) {
                    const auto& e = p.physical[id];
                    trace->push_back({base + e.u, e.v < 0 ? -1 : base + e.v, e.w, e.obs});
                };
                for (int id : l.selected)
                    emit(id);
                for (int id : bank.edge_ids)
                    if (bank.stable(p.physical[id].u)) emit(id);
            }
            l.split = old_split[css];
            l.granular = old_granular[css];
            l.need_arrivals = false;
            l.reusable = nullptr;
        }
        flips.clear();
        held.clear();
        done = true;
        final_pending = false;
        received = graph.rounds;
        holding_from = graph.rounds + 1;
    }

    // A measured prefix of the fixed final graph may advance before its incoming
    // seam correction is known. Each update solves only the changed connected
    // footprints and any previously unfinished primal-dual forests.
    struct LiveTail {
        struct Ledger {
            int edge;
            uint32_t generation;
        };
        struct Side {
            BlockWitness bank;
            std::vector<uint32_t> pending;
            std::vector<Ledger> ledger;
        };
        std::array<Side, 2> sides;
        std::unique_ptr<detail::AuxWorker> worker;
        void configure_worker() {
            if (auto cfg = std::getenv("SBB_WINDOW_LIVE_WORKER"); cfg && std::atoi(cfg) >= 0)
                worker = std::make_unique<detail::AuxWorker>(std::atoi(cfg));
        }
        std::vector<uint8_t> raw;
        std::vector<uint32_t> generation, observed, actual, delta, seam, adjusted;
        bool seam_ready = false;
        std::vector<uint64_t> node_cost;
        bool active = false;
        int base = 0, until = 0;
        double cap = 0.6;
        void begin(WindowPlan& plan, int start, int offset) {
            raw.assign(plan.route.size(), 0);
            generation.assign(plan.route.size(), 0);
            node_cost.assign(plan.route.size(), 0);
            for (auto& s : sides) {
                s.bank.membership.resize(plan.route.size());
                s.bank.start();
                s.pending.clear();
                s.ledger.clear();
            }
            base = offset;
            until = start;
            active = true;
            observed.clear();
            seam.clear();
            seam_ready = false;
            if (auto v = std::getenv("SBB_WINDOW_LIVE_CAP")) cap = std::atof(v);
        }
        void collect(Lane& lane, Side& side) {
            auto& bank = side.bank;
            lane.expand_reopened_component();
            for (int u : lane.activated) {
                bank.packed -= node_cost[u];
                node_cost[u] = 0;
                ++generation[u];
                bank.membership[u] = 0;
                if (raw[u]) side.pending.push_back(u);
            }
            lane.activated.clear();
            lane.reusable = nullptr;
        }
        void update(WindowPlan& p, std::span<const uint32_t> changes, bool final) {
            const auto n = p.route.size();
            std::array<int, 2> split{};
            std::array<bool, 2> gran{};
            std::array<int64_t, 2> limit{};
            for (int c = 0; c < p.css_count; ++c) {
                auto& l = p.lanes[c];
                auto& side = sides[c];
                split[c] = l.split;
                gran[c] = l.granular;
                limit[c] = l.time_cap;
                l.split = n;
                l.granular = false;
                l.joined_input = nullptr;
                l.stream = nullptr;
                l.reusable = &side.bank;
                l.proposed = nullptr;
#ifdef SBB_WINDOW_ASYNC_CSS
                l.aggregate_terminal = false;
#endif
                l.previous = nullptr;
                l.next = nullptr;
                l.need_arrivals = true;
                l.capture_whole = true;
                l.shared_witness = false;
                l.bounded_prefix = !final && cap >= 0;
                if (l.bounded_prefix) l.time_cap = int64_t(cap * l.min_edge);
            }
            for (uint32_t u : changes) {
                raw[u] ^= 1;
                auto c = p.route[u].css();
                auto& l = p.lanes[c];
                if (raw[u]) sides[c].pending.push_back(u);
                l.reopen_at(u);
            }
            auto process = [&](int c) {
                auto& l = p.lanes[c];
                auto& side = sides[c];
                auto& bank = side.bank;
                collect(l, side);
                while (!side.pending.empty()) {
                    auto& pending = side.pending;
                    std::sort(pending.begin(), pending.end());
                    pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
                    pending.erase(
                        std::remove_if(pending.begin(), pending.end(), [&](int u) { return !raw[u]; }),
                        pending.end());
                    if (pending.empty()) break;
                    l.input = pending;
                    l.solve(p.component(c), p.physical, p.effects, p.route);
                    l.reusable = &bank;
                    for (int u : l.arrivals)
                        l.reopen_at(u);
                    if (!l.activated.empty()) {
                        collect(l, side);
                        continue;
                    }
                    l.reusable = nullptr;
                    pending.clear();
                    bank.packed += l.packed;
                    for (int u : l.input)
                        bank.add(u, false);
                    for (int u : l.arrivals)
                        bank.add(u, false);
                    for (int id : l.long_selected) {
                        const auto& e = p.physical[id];
                        bank.add(e.u, false);
                        if (e.v >= 0) bank.add(e.v, false);
                    }
                    for (int id : l.selected) {
                        const auto& e = p.physical[id];
                        node_cost[e.u] += p.effects[id].weight_and_observable;
                        side.ledger.push_back({id, generation[e.u]});
                    }
                    if (l.bounded_prefix && !l.poison.empty()) {
                        l.reusable = &bank;
                        for (int u : l.poison)
                            l.reopen_at(u);
                        collect(l, side);
                    }
                    break;
                }
                l.split = split[c];
                l.granular = gran[c];
                l.time_cap = limit[c];
                l.reusable = nullptr;
                l.bounded_prefix = false;
                l.capture_whole = false;
                l.need_arrivals = false;
            };
            if (worker && p.css_count == 2) {
                auto second = [&] { process(1); };
                worker->start([](void* f) { (*static_cast<decltype(second)*>(f))(); }, &second);
                std::exception_ptr error;
                try {
                    process(0);
                } catch (...) {
                    error = std::current_exception();
                }
                try {
                    worker->join();
                } catch (...) {
                    error = std::current_exception();
                }
                if (error) std::rethrow_exception(error);
            } else
                for (int c = 0; c < p.css_count; ++c)
                    process(c);
        }
    };
    LiveTail live;
    void advance_final(std::span<const uint32_t> events, int stop) {
        auto& p = *schedule.back();
        int start = int(schedule.size() - 1) * graph.distance;
        if (stripes || final_pending || done || stop < start || stop > graph.rounds ||
            (live.active && stop < live.until))
            throw std::invalid_argument("Invalid measured prefix of the final window");
        if (!live.active) live.begin(p, start, graph.offset(start));
        check_sorted(events, graph.offset(live.until), graph.offset(stop));
        live.delta.clear();
        for (auto id : events) {
            auto u = id - live.base;
            live.delta.push_back(u);
            live.observed.push_back(u);
        }
        live.update(p, live.delta, false);
        live.until = stop;
    }
    void advance_live_seam() {
        int start = int(schedule.size() - 1) * graph.distance;
        if (done || final_pending || received + graph.distance < graph.rounds || holding_from != start)
            throw std::invalid_argument("Final-window carry is not ready");
        auto& p = *schedule.back();
        if (!live.active) live.begin(p, start, graph.offset(start));
        if (live.seam_ready) return;
        live.seam = flips;
        parity_reduce(live.seam);
        for (auto& u : live.seam)
            u -= live.base;
        live.update(p, live.seam, false);
        live.seam_ready = true;
    }
    void finish_live(std::span<const uint32_t> data, std::vector<Edge>* trace) {
        int end = graph.rounds + 1;
        check_sorted(data, graph.offset(received), graph.offset(end));
        auto& p = *schedule.back();
        prefix_held.clear();
        if (stream_split) {
            for (const auto& v : held_css)
                prefix_held.insert(prefix_held.end(), v.begin(), v.end());
            std::sort(prefix_held.begin(), prefix_held.end());
        } else
            prefix_held = held;
        parity_reduce(flips);
        auto& a = live.actual;
        a.clear();
        std::set_symmetric_difference(prefix_held.begin(), prefix_held.end(), flips.begin(), flips.end(),
                                      std::back_inserter(a));
        a.insert(a.end(), data.begin(), data.end());
        for (auto& u : a)
            u -= live.base;
        live.delta.clear();
        std::set_symmetric_difference(a.begin(), a.end(), live.observed.begin(), live.observed.end(),
                                      std::back_inserter(live.delta));
        if (live.seam_ready) {
            live.adjusted.clear();
            std::set_symmetric_difference(live.delta.begin(), live.delta.end(), live.seam.begin(),
                                          live.seam.end(), std::back_inserter(live.adjusted));
            live.update(p, live.adjusted, true);
        } else
            live.update(p, live.delta, true);
        for (int c = 0; c < p.css_count; ++c) {
            auto& side = live.sides[c];
            auto packed = side.bank.packed;
            pred ^= int(packed >> 63);
            cost += int64_t(packed & INT64_MAX);
            if (trace)
                for (auto [id, epoch] : side.ledger) {
                    const auto& e = p.physical[id];
                    if (live.generation[e.u] == epoch)
                        trace->push_back({e.u + live.base, e.v < 0 ? -1 : e.v + live.base, e.w, e.obs});
                }
        }
        flips.clear();
        held.clear();
        done = true;
        live.active = false;
        received = graph.rounds;
        holding_from = end;
    }

    void push(std::span<const uint32_t> data, bool final, std::vector<Edge>* trace) {
        if (final && live.active) {
            if (done || received + graph.distance < graph.rounds)
                throw std::invalid_argument("Unexpected final block");
            finish_live(data, trace);
            return;
        }
        if (final_pending) {
            if (!final || data.size() < prefix_events.size() ||
                !std::equal(prefix_events.begin(), prefix_events.end(), data.begin()))
                throw std::invalid_argument("Final data must contain its measured prefix");
            finish_final(data.subspan(prefix_events.size()), trace);
            return;
        }
        if (done) throw std::logic_error("Call reset() before starting the next shot");
        const int next = std::min(received + graph.distance, graph.rounds);
        if (final != (next == graph.rounds)) throw std::invalid_argument("Unexpected final block");
        const int end = next + int(final);
        if (std::adjacent_find(data.begin(), data.end(), std::greater_equal<uint32_t>{}) != data.end())
            throw std::invalid_argument("Expected sorted distinct events");
        if (!data.empty() &&
            (data.front() < uint32_t(graph.offset(received)) || data.back() >= uint32_t(graph.offset(end))))
            throw std::invalid_argument("Event does not belong to current input block");
        if (stripes) prepare_slabs(data);
        if (holding_from == received && !final) {
            if (stream_split)
                split_by_css(*schedule.front(), 0, data, held_css);
            else
                held.assign(data.begin(), data.end());
            received = next;
            ++block_index;
            return;
        }

        const int base = graph.offset(holding_from);
        // The newly arrived block supplies lookahead for the held block.
        // At readout both blocks can be committed because the graph is closed.
        const int commit_end = final ? end : received;
        const int limit = graph.offset(commit_end) - base;
        auto& plan = *schedule[holding_from / graph.distance];
#ifdef SBB_WINDOW_ASYNC_CSS
        if (final)
            for (auto& lane : plan.lanes)
                lane.aggregate_terminal = !trace && plan.shards == 1 && !stripes;
#endif
        syndrome.clear();
        // The seam touches only the first layer of the held block. Merge the
        // pending XORs into sorted incoming IDs, preserving BB seed tie order.
        parity_reduce(flips);
        bool stream_nonempty = false;
        if (stream_split) {
            split_by_css(plan, base, data, new_css);
            split_by_css(plan, base, flips, flip_css);
            auto colors = previous_colors[holding_from / graph.distance];
            for (int css = 0; css < plan.css_count; ++css) {
                const auto& old = held_css[colors[css]];
                streams[css] = {old, flip_css[css], new_css[css], base};
                plan.lanes[css].stream = &streams[css];
                stream_nonempty |= !old.empty() || !new_css[css].empty() || !flip_css[css].empty();
            }
        } else {
            std::set_symmetric_difference(held.begin(), held.end(), flips.begin(), flips.end(),
                                          std::back_inserter(syndrome));
            syndrome.insert(syndrome.end(), data.begin(), data.end());
            for (auto& u : syndrome)
                u -= base;
        }
        if (reuse && have_previous && plan.lanes.front().granular) {
            for (int u : flips) {
                auto& lane = plan.lanes[plan.route[u - base].css()];
                lane.reusable = &witnesses[input_cache][lane.component_id];
                lane.reopen_at(u - base);
            }
            for (auto& lane : plan.lanes)
                lane.finish_reopening();
        }
        flips.clear();
        held.clear();
        if (!final && !stream_split) held.assign(data.begin(), data.end());
        if (stripes) {
            solve_with_slabs(plan, base, limit, final, trace);
            holding_from = commit_end;
            received = next;
            if (final) done = true;
            ++block_index;
            return;
        }
        const bool using_reuse = reuse;
        if (using_reuse)
            for (auto& c : witnesses[1 - input_cache]) {
                c.start();
                c.record_points = !final && next + graph.distance >= graph.rounds;
            }
        if (stream_nonempty || !syndrome.empty()) {
            if (warm)
                for (auto& lane : plan.lanes) {
                    lane.previous = have_previous ? saved[input_cache].data() : nullptr;
                    lane.next = final ? nullptr : saved[1 - input_cache].data();
                }
            const bool local_filter =
                plan.shards == 1 && (!workers.empty() || plan.lanes.front().granular || stream_split);
            const bool fragmented = plan.shards > 1;
            const std::vector<uint32_t>* active = &syndrome;
            if (using_reuse) {
                for (int j = 0; j < int(plan.lanes.size()); ++j) {
                    auto& lane = plan.lanes[j];
                    int css = j % plan.css_count;
                    lane.reusable = have_previous ? &witnesses[input_cache][css] : nullptr;
                    lane.proposed = final ? nullptr : &witnesses[1 - input_cache][css];
                    lane.shared_witness = fragmented;
                    lane.detector_base = base;
                    if (lane.proposed) {
                        lane.proposed->physical = &plan.physical;
                        lane.proposed->base = base;
                        lane.proposed->origin = lane.split;
                    }
                }
                if (have_previous) {
                    reuse_attempts += plan.css_count;
                    if (!local_filter) {
                        uncached.clear();
                        for (auto u : syndrome) {
                            auto& lane = plan.lanes[plan.route[u].css()];
                            if (u < uint32_t(lane.split) && lane.reusable->stable(u)) {
                                ++reuse_saved;
                                continue;
                            }
                            uncached.push_back(u);
                        }
                        active = &uncached;
                    }
                }
            }
            if (local_filter)
                for (auto& lane : plan.lanes)
                    lane.joined_input = stream_split ? nullptr : active;
            else
                plan.dispatch(*active);
            uint64_t retained = (uint64_t{1} << plan.lanes.size()) - 1;
            solve_tasks(plan, retained, fragmented);
            uint64_t repeat = 0;
            if (fragmented) {
                repeat = plan.verify_footprints(*active);
                attempts += plan.css_count;
                retries += std::popcount(repeat);
            }
            if (using_reuse) {
                uint64_t conflicts = 0;
                for (int j = 0; j < int(plan.lanes.size()); ++j) {
                    auto& lane = plan.lanes[j];
                    if (local_filter) reuse_saved += lane.ignored;
                    if (lane.reuse_conflict) conflicts |= uint64_t{1} << (j % plan.css_count);
                }
                repeat |= conflicts;
                reuse_fallbacks += std::popcount(conflicts);
            }
            if (repeat) {
                for (int j = 0; j < int(plan.lanes.size()); ++j)
                    if (repeat & (uint64_t{1} << (j % plan.css_count))) {
                        auto& lane = plan.lanes[j];
                        lane.reusable = nullptr;
                        if (j >= plan.css_count) {
                            retained &= ~(uint64_t{1} << j);
                            continue;
                        }
                        lane.input.clear();
                        if (lane.proposed) lane.proposed->start();
                    }
                if (!local_filter)
                    for (auto u : syndrome)
                        if (repeat & (uint64_t{1} << plan.route[u].css()))
                            plan.lanes[plan.route[u].css()].input.push_back(u);
                solve_tasks(plan, repeat, false);
            }
            if (using_reuse) {
                if (fragmented && !final)
                    solve_tasks(plan, (uint64_t{1} << plan.css_count) - 1, false, retained);
                for (int j = 0; j < plan.css_count; ++j)
                    if (auto* saved = plan.lanes[j].reusable) {
                        pred ^= int(saved->packed >> 63);
                        cost += int64_t(saved->packed & INT64_MAX);
                        if (trace)
                            for (int id : saved->edge_ids) {
                                const auto& e = (*saved->physical)[id];
                                trace->push_back(
                                    {e.u + saved->base, e.v < 0 ? -1 : e.v + saved->base, e.w, e.obs});
                            }
                    }
            }
            uint64_t coverage = 0;
            for (int j = 0; j < int(plan.lanes.size()); ++j)
                if (retained & (uint64_t{1} << j)) {
                    auto& lane = plan.lanes[j];
                    coverage |= lane.coverage;
                    cost += int64_t(lane.packed & INT64_MAX);
                    pred ^= int(lane.packed >> 63);
                    for (int v : lane.carry)
                        flips.push_back(v + base);
                    if (trace) {
                        for (int id : lane.selected) {
                            const auto& e = plan.physical[id];
                            if (e.u < limit)
                                trace->push_back({e.u + base, e.v < 0 ? -1 : e.v + base, e.w, e.obs});
                        }
                    }
                }
            if (!flagged && (coverage & plan.coverage_needed) == plan.coverage_needed) {
                // A path reaching an artificial outlet must first span the
                // last four layers. Test this small induced subgraph before
                // reading the rest of the window's selected edges.
                for (int css = 0; css < plan.css_count && !flagged; ++css) {
                    uint64_t cover = 0;
                    for (int j = css; j < int(plan.lanes.size()); j += plan.css_count)
                        if (retained & (uint64_t{1} << j)) cover |= plan.lanes[j].coverage;
                    if ((cover & plan.coverage_needed) != plan.coverage_needed) continue;
                    auto inspect = [&](bool short_tail) {
                        for (int j = css; j < int(plan.lanes.size()); j += plan.css_count)
                            if (retained & (uint64_t{1} << j)) {
                                const auto& list =
                                    short_tail ? plan.lanes[j].far_edges : plan.lanes[j].selected;
                                for (int id : list) {
                                    const auto& e = plan.physical[id];
                                    plan.inspect_edge(e.u, e.v, short_tail ? plan.far_limit : limit,
                                                      plan.artificial[id]);
                                }
                            }
                        return plan.finish_inspection();
                    };
                    if (inspect(true)) flagged = inspect(false);
                }
            }
        }
        if (stream_split) held_css.swap(new_css);
        input_cache ^= 1;
        have_previous = true;
        holding_from = commit_end;
        received = next;
        if (final) done = true;
    }
};

FastWindowDecoder::FastWindowDecoder(const Graph& graph, int worker_cpu)
    : FastWindowDecoder(graph, worker_cpu < 0 ? std::vector<int>{} : std::vector<int>{worker_cpu}) {
}
FastWindowDecoder::FastWindowDecoder(const Graph& graph, const std::vector<int>& workers)
    : impl_(std::make_unique<Impl>(graph, workers)) {
}
uint64_t FastWindowDecoder::reuse_attempts() const {
    return impl_->reuse_attempts;
}
uint64_t FastWindowDecoder::reuse_fallbacks() const {
    return impl_->reuse_fallbacks;
}
uint64_t FastWindowDecoder::reuse_saved() const {
    return impl_->reuse_saved;
}
uint64_t FastWindowDecoder::shard_attempts() const {
    return impl_->attempts + impl_->slab_attempts;
}
uint64_t FastWindowDecoder::shard_retries() const {
    return impl_->retries + impl_->slab_retries;
}
FastWindowDecoder::~FastWindowDecoder() = default;

void FastWindowDecoder::reset() {
    impl_->received = impl_->holding_from = impl_->pred = 0;
    impl_->done = impl_->flagged = impl_->final_pending = impl_->live.active = false;
    impl_->cost = 0;
    impl_->have_previous = false;
    impl_->block_index = 0;
    impl_->slab_attempts = impl_->slab_retries = 0;
    impl_->attempts = impl_->retries = 0;
    impl_->reuse_attempts = impl_->reuse_fallbacks = impl_->reuse_saved = 0;
    for (auto& b : impl_->held_css)
        b.clear();
    impl_->held.clear();
    impl_->flips.clear();
}
void FastWindowDecoder::push(std::span<const uint32_t> events, bool final, std::vector<Edge>* trace) {
    impl_->push(events, final, trace);
}
void FastWindowDecoder::advance_final_carry() {
    impl_->advance_live_seam();
}
void FastWindowDecoder::advance_final_window(std::span<const uint32_t> events, int stop) {
    impl_->advance_final(events, stop);
}
void FastWindowDecoder::prepare_final_prefix(std::span<const uint32_t> events, int stop) {
    impl_->prepare_final(events, stop);
}
void FastWindowDecoder::finish_final_suffix(std::span<const uint32_t> events, std::vector<Edge>* trace) {
    impl_->finish_final(events, trace);
}
int64_t FastWindowDecoder::weight() const {
    return impl_->cost;
}
int FastWindowDecoder::prediction() const {
    return impl_->pred;
}
bool FastWindowDecoder::flagged() const {
    return impl_->flagged;
}
} // namespace sbb

#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
#include "window_cursor.inc"
#endif
