// Version-specific members of PipelinedExactDecoder::Impl.
#ifdef FAST_EXACT_TERMINAL_RETIRE
std::unique_ptr<TerminalExactDecoder> terminal_ledger;
std::unique_ptr<ExchangeRetirement> exchange_ledger;
bool has_terminal_ledger() const {
    return terminal_ledger || exchange_ledger;
}
std::map<int, std::vector<uint32_t>> active_syndrome;
size_t active_syndrome_size = 0;
std::vector<uint32_t> closed_sources;
std::vector<int> affected_steps;
void record_syndrome_bytes() {
    core.counts.raw_log_bytes = (active_syndrome_size + active_syndrome.size()) * sizeof(uint32_t);
    core.counts.peak_raw_log_bytes = std::max(core.counts.raw_log_bytes, core.counts.peak_raw_log_bytes);
}
void close_terminals(size_t target) {
    auto step = steps[target];
    if (step.final) return;
    auto before = std::chrono::steady_clock::now();
    auto it = active_syndrome.find(target);
    std::span<const uint32_t> fresh =
        it == active_syndrome.end() ? std::span<const uint32_t>{} : std::span<const uint32_t>(it->second);
    if (exchange_ledger) {
        exchange_ledger->close(fresh, step.start, step.stop, overlap, closed_sources);
        permanent = {uint64_t(exchange_ledger->prediction()), exchange_ledger->weight()};
        core.counts.permanent_checkpoints = exchange_ledger->pairs() + exchange_ledger->monomers();
        core.counts.permanently_sealed = 2 * exchange_ledger->pairs() + exchange_ledger->monomers();
    } else {
        terminal_ledger->closed_components(fresh, step.start, step.stop, overlap, closed_sources);
        auto score = terminal_ledger->closed_score();
        permanent = {score.observable, score.weight};
        core.counts.permanent_checkpoints = terminal_ledger->stats().retired_components;
        core.counts.permanently_sealed = terminal_ledger->stats().retired_events;
    }
    affected_steps.clear();
    for (auto u : closed_sources)
        affected_steps.push_back(core.job_of_time[g.time_of(u)]);
    std::sort(affected_steps.begin(), affected_steps.end());
    affected_steps.erase(std::unique(affected_steps.begin(), affected_steps.end()), affected_steps.end());
    for (int k : affected_steps) {
        auto at = active_syndrome.find(k);
        if (at == active_syndrome.end()) throw std::logic_error("Missing retiring syndrome");
        std::erase_if(at->second, [&](uint32_t u) {
            return !(exchange_ledger ? exchange_ledger->contains(u) : terminal_ledger->contains(u));
        });
        if (at->second.empty()) active_syndrome.erase(at);
    }
    active_syndrome_size -= closed_sources.size();
    record_syndrome_bytes();
    core.counts.checkpoint_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - before)
            .count();
}
#endif
void checkpoint(size_t target) {
#ifdef FAST_EXACT_TERMINAL_RETIRE
    if (has_terminal_ledger()) {
        close_terminals(target);
        return;
    }
#endif
    if (!gap_horizon) return;
    auto observation = observed[target];
    segment_events += observation.count;
    if (!segment_events || steps[target].final ||
        int64_t(steps[target].stop) - observation.last_time < gap_horizon)
        return;
    for (auto id : core.frontier)
        if (core.clusters[id - core.epoch].live)
            throw std::logic_error("Physical gap certificate still has a virtual match");
    auto start = std::chrono::steady_clock::now();
    permanent = core.total;
    auto saved = core.counts;
    core.release();
    core.reset();
    core.counts = saved;
    core.total = permanent;
    core.next = steps[target].stop;
    core.dormant_base = target + 1;
    core.retention = retention;
    if (!block_offsets.empty()) {
        size_t prefix = target + 1 - log_base, removed = block_offsets.at(prefix - 1);
        raw_log.erase(raw_log.begin(), raw_log.begin() + removed);
        block_offsets.erase(block_offsets.begin(), block_offsets.begin() + prefix);
        for (auto& offset : block_offsets)
            offset -= removed;
    }
    log_base = target + 1;
    ++core.counts.permanent_checkpoints;
    core.counts.permanently_sealed += segment_events;
    segment_events = 0;
    core.counts.raw_log_bytes = (raw_log.size() + block_offsets.size()) * sizeof(uint32_t);
    core.counts.checkpoint_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count();
}
void recover(size_t target) {
    auto before = std::chrono::steady_clock::now();
    auto saved = core.counts;
    core.release();
    core.reset();
    core.retention = 0;
    core.total = permanent;
    size_t from = log_base;
#ifdef FAST_EXACT_TERMINAL_RETIRE
    if (has_terminal_ledger())
        from = active_syndrome.empty() ? target : std::min<size_t>(target, active_syndrome.begin()->first);
#endif
    core.next = steps[from].start;
    core.dormant_base = from;
    size_t first = 0;
    for (size_t k = from; k <= target; ++k) {
        size_t last = 0;
        std::vector<uint32_t> local;
#ifdef FAST_EXACT_TERMINAL_RETIRE
        if (has_terminal_ledger()) {
            if (auto it = active_syndrome.find(k); it != active_syndrome.end()) local = it->second;
        } else
#endif
        {
            last = block_offsets.at(k - log_base);
            local.assign(raw_log.begin() + first, raw_log.begin() + last);
        }
        const auto step = steps[k];
        int end = step.stop + int(step.final);
        Cert scratch;
        Batch batch;
        core.plan(step.start, end).solve(local, g.offset(step.start), scratch, &batch, true);
        core.fuse_leaf(batch, batch.parts.size(), step.start, step.start, end, step.final);
        first = last;
    }
    saved.replayed_blocks += target + 1 - from;
    saved.replay_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - before)
            .count();
    core.counts = saved;
}
Impl(const Graph& graph, std::span<const int> cpus, int ov)
    : g(graph), core(g, true), overlap(ov == -1 ? std::min(6, g.distance) : ov) {
    if (ov == -1) {
        short_overlap = std::min(3, g.distance);
        if (auto* v = std::getenv("FAST_EXACT_OVERLAP_PPM"))
            overlap_ppm = std::clamp(std::stoi(v), 0, 1000000);
    }
    if (auto* v = std::getenv("FAST_EXACT_SAFE_GAP"); v && std::stoi(v))
        gap_horizon = std::max(overlap + 1, physical_gap(g));
    if (auto* v = std::getenv("FAST_EXACT_KEEP_BLOCKS")) {
        int value = std::stoi(v);
        if (value < 0) throw std::invalid_argument("Negative certificate retention");
        retention = value;
    }
#ifdef FAST_EXACT_TERMINAL_RETIRE
    if (auto* v = std::getenv("FAST_EXACT_TERMINAL_RETIRE"); v && std::stoi(v) && retention) {
        try {
            if (std::stoi(v) == 2)
                exchange_ledger = std::make_unique<ExchangeRetirement>(g);
            else
                terminal_ledger = std::make_unique<TerminalExactDecoder>(g);
            gap_horizon = 0;
        } catch (const NoPhysicalMonomer&) {
        } // The ordinary K-block replay log remains valid.
    }
#endif
    if (auto* v = std::getenv("FAST_EXACT_LAZY_GUARD")) guard = std::stoi(v);
    if (guard < 0 || (guard && guard < 2))
        throw std::invalid_argument("Certificate interior guard must be zero or at least two rounds");
    core.retention = retention;
    if (ov < -1 || ov > g.distance) throw std::invalid_argument("Overlap must be -1 or in [0,d]");
    if (cpus.empty()) throw std::invalid_argument("At least one temporal leaf worker is required");
    int tile = g.distance, tail_parts = 1;
    if (auto* v = std::getenv("FAST_EXACT_TILE_HEIGHT")) tile = std::stoi(v);
    if (auto* v = std::getenv("FAST_EXACT_FINAL_TILES")) tail_parts = std::stoi(v);
    if (tail_parts < 1) throw std::invalid_argument("Terminal tile count must be positive");
    if (tile < 1) throw std::invalid_argument("Nonpositive tile height");
    core.job_of_time.resize(g.rounds + 1);
    for (int t = 0; t < g.rounds; t += g.distance) {
        int stop = std::min(g.rounds, t + g.distance);
        int count = (stop - t + tile - 1) / tile;
        if (stop == g.rounds) count = std::max(count, std::min(tail_parts, stop - t));
        for (int j = 0; j < count; ++j) {
            int a = t + int64_t(stop - t) * j / count, b = t + int64_t(stop - t) * (j + 1) / count;
            LeafStep step{a, b, b == g.rounds, j + 1 == count};
            for (int x = a; x < b + int(step.final); ++x)
                core.job_of_time[x] = steps.size();
            steps.push_back(step);
        }
    }
    int depth = 1;
    if (auto* v = std::getenv("FAST_EXACT_QUEUE_DEPTH")) depth = std::stoi(v);
    if (depth < 1 || depth > 64) throw std::invalid_argument("Leaf queue depth must be 1..64");
    if (auto* v = std::getenv("FAST_EXACT_EARLY_DISPATCH")) dispatch_before_fusion = std::stoi(v) != 0;
    if (auto* v = std::getenv("FAST_EXACT_DYNAMIC_SCHEDULE")) dynamic_schedule = std::stoi(v);
    std::vector<LeafStep> tasks;
#ifdef FAST_EXACT_STRUCTURED_LEAVES
    if (auto* v = std::getenv("FAST_EXACT_SHARED_CSS")) split_css = std::stoi(v) != 0 && cpus.size() >= 2;
    if (split_css) {
        std::map<std::pair<int, int>, bool> checked;
        for (int t = 0; t <= g.rounds && split_css; ++t) {
            auto key = std::pair{g.layer_type(t), t < g.rounds ? g.layer_type(t + 1) : -1};
            if (!checked.try_emplace(key, true).second) continue;
            g.for_layer(t, [&](Edge e) {
                if (e.v < 0) return;
                auto [x, y] = g.xy(e.u);
                auto [a, b] = g.xy(e.v);
                if ((((x + y) / 2) ^ ((a + b) / 2)) & 1) split_css = false;
            });
        }
    }
#endif
    int spatial = 0;
#ifdef FAST_EXACT_STRUCTURED_LEAVES
    if (auto* v = std::getenv("FAST_EXACT_SPATIAL_SPLIT")) spatial = std::clamp(std::stoi(v), 0, 4);
    if (spatial && cpus.size() >= 2) split_css = true;
#endif
    if (split_css) {
        int last_arrival = (g.rounds - 1) / g.distance * g.distance;
        for (auto step : steps) {
            task_starts.push_back(tasks.size());
            if (spatial && !(spatial & 1) && step.start < last_arrival)
                tasks.push_back(step);
            else
                for (int c = 0; c < 2; ++c) {
                    step.component = spatial ? 2 + 2 * int(spatial >= 3) + c : c;
                    tasks.push_back(step);
                }
        }
        task_starts.push_back(tasks.size());
        dynamic_schedule = 0;
    }
    auto roster = split_css ? std::span<const LeafStep>(tasks) : std::span<const LeafStep>(steps);
    inflight.resize(cpus.size() * depth / (1 + split_css));
    for (auto c : cpus)
        lanes.emplace_back(std::make_unique<LeafLane>(g, c, overlap, lanes.size(), cpus.size(), guard, roster,
                                                      depth, &binding, dynamic_schedule, short_overlap));
    frames.reserve((g.rounds + g.distance - 1) / g.distance);
#ifdef FAST_EXACT_IMPLICIT_REPAIR
    if (!core.implicit_repair)
#endif
        if (g.rounds > 32 * g.distance)
            for (auto step : steps) {
                int t = step.start, end = step.stop + int(step.final);
                if (!t) continue;
                for (int k = 0; k < 3; ++k) {
                    int a = std::max(0, t - 4 - k * g.distance);
                    core.plan(a, std::min(end, t + 4));
                    core.plan(a, end);
                }
            }
}
void commit(LeafJob& lane) {
    try {
        auto& source = guard ? core.defer(lane.output, lane.active, lane.dormant_score, lane.body_lo,
                                          lane.body_hi, consumed, lane.start, lane.end, guard)
                             : lane.output;
        core.fuse_leaf(source, lane.active, lane.start, lane.begin, lane.end, lane.final);
    } catch (const PrunedHistory&) {
        recover(consumed);
    }
    core.advance_retirement();
    core.counts.batch_ns += lane.work_ns;
#ifdef FAST_EXACT_EVENT_AUDIT
    core.counts.leaf_events.add(lane.counts.leaf_events);
#endif
    core.counts.native_leaves += lane.counts.native_leaves;
    core.counts.sparse_leaves += lane.counts.sparse_leaves;
    core.counts.witness_queries += lane.counts.witness_queries;
    core.counts.witness_hits += lane.counts.witness_hits;
    core.counts.predecode_ns += lane.counts.predecode_ns;
    core.counts.timeline_ns += lane.counts.timeline_ns;
    core.counts.extraction_ns += lane.counts.extraction_ns;
    checkpoint(consumed);
    if (steps[consumed].publish) {
        frames.emplace_back(int(core.total.obs_mask), core.total.weight);
        if (trace)
            frame_times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
    }
    ++consumed;
}
LeafJob& join(Group group) {
    auto& first = LeafLane::wait(group.first);
    if (!group.second.lane) return first;
    auto& second = LeafLane::wait(group.second);
    auto& dst = detached;
    dst.block = consumed;
    dst.start = first.start;
    dst.begin = first.begin;
    dst.end = first.end;
    dst.final = first.final;
    dst.body_lo = first.body_lo;
    dst.body_hi = first.body_hi;
    dst.work_ns = first.work_ns + second.work_ns;
    dst.active = first.active + second.active;
    dst.dormant_score = first.dormant_score;
    dst.dormant_score += second.dormant_score;
    dst.counts = first.counts;
#ifdef FAST_EXACT_EVENT_AUDIT
    dst.counts.leaf_events.add(second.counts.leaf_events);
#endif
    dst.counts.native_leaves += second.counts.native_leaves;
    dst.counts.sparse_leaves += second.counts.sparse_leaves;
    dst.counts.witness_queries += second.counts.witness_queries;
    dst.counts.witness_hits += second.counts.witness_hits;
    dst.counts.predecode_ns += second.counts.predecode_ns;
    dst.counts.timeline_ns += second.counts.timeline_ns;
    dst.counts.extraction_ns += second.counts.extraction_ns;
    auto& out = dst.output;
    const auto& a = first.output;
    const auto& b = second.output;
    out.clear();
    out.seeds.insert(out.seeds.end(), a.seeds.begin(), a.seeds.end());
    out.seeds.insert(out.seeds.end(), b.seeds.begin(), b.seeds.end());
    out.cells.insert(out.cells.end(), a.cells.begin(), a.cells.end());
    out.cells.insert(out.cells.end(), b.cells.begin(), b.cells.end());
    auto append = [&](std::span<const Part> parts, uint32_t so, uint32_t co) {
        for (auto p : parts) {
            if (!p.direct) {
                p.seed_at += so;
                p.cell_at += co;
            }
            out.parts.push_back(p);
        }
    };
    append(std::span(a.parts).first(first.active), 0, 0);
    append(std::span(b.parts).first(second.active), a.seeds.size(), a.cells.size());
    append(std::span(a.parts).subspan(first.active), 0, 0);
    append(std::span(b.parts).subspan(second.active), a.seeds.size(), a.cells.size());
    if (guard) out.prepare_sleeping(dst.active, dst.body_lo, dst.body_hi, core.wake_index);
    return dst;
}
void acknowledge(Group group) {
    group.first.lane->acknowledge(group.first.sequence);
    if (group.second.lane) group.second.lane->acknowledge(group.second.sequence);
}
void consume() {
    auto group = inflight[consumed % inflight.size()];
    commit(join(group));
    acknowledge(group);
}
LeafLane* pick_lane(int variant) {
    if (!dynamic_schedule) return lanes[task_at(sent) % lanes.size()].get();
    LeafLane* chosen = nullptr;
    uint64_t best = UINT64_MAX;
    size_t chosen_id = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        size_t j = (next_lane + i) % lanes.size();
        auto& lane = *lanes[j];
        if (!lane.accepts(sent, variant)) continue;
        uint64_t load = lane.queued(dynamic_schedule == 2);
        if (load < best) {
            best = load;
            chosen = &lane;
            chosen_id = j;
            if (!load) break;
        }
    }
    if (chosen) next_lane = (chosen_id + 1) % lanes.size();
    return chosen;
}
void submit_tile(std::span<const uint32_t> events, LeafStep step) {
    bool deferred = false;
    if (sent - consumed == int(inflight.size())) {
        if (dispatch_before_fusion) {
            auto group = inflight[consumed % inflight.size()];
            auto& source = join(group);
            if (!group.second.lane) detached.take_result(source);
            acknowledge(group);
            deferred = true;
        } else
            consume();
    }
    int lookback = overlap;
    if (short_overlap >= 0) {
        int cells = g.offset(step.stop + int(step.final)) - g.offset(step.start);
        if (int64_t(events.size()) * 1000000 <= int64_t(overlap_ppm) * cells) lookback = short_overlap;
    }
    int variant = lookback != overlap;
    auto* lane = pick_lane(variant);
    while (!lane) {
        if (deferred) {
            commit(detached);
            deferred = false;
        } else
            consume();
        lane = pick_lane(variant);
    }
    if (gap_horizon) {
        int latest = observed.empty() ? -1 : observed.back().last_time;
        if (!events.empty()) latest = g.time_of(*std::max_element(events.begin(), events.end()));
        observed.push_back({latest, uint32_t(events.size())});
    }
#ifdef FAST_EXACT_TERMINAL_RETIRE
    if (has_terminal_ledger()) {
        if (!events.empty()) active_syndrome[sent].assign(events.begin(), events.end());
        active_syndrome_size += events.size();
        record_syndrome_bytes();
    } else
#endif
        if (core.retention || (gap_horizon && retention)) {
        raw_log.insert(raw_log.end(), events.begin(), events.end());
        block_offsets.push_back(raw_log.size());
        core.counts.raw_log_bytes = (raw_log.size() + block_offsets.size()) * sizeof(uint32_t);
        core.counts.peak_raw_log_bytes = std::max(core.counts.raw_log_bytes, core.counts.peak_raw_log_bytes);
    }
    auto& group = inflight[sent % inflight.size()];
    int task = task_at(sent);
    std::span<const uint32_t> history = carried;
    if (variant) {
        uint32_t threshold = g.offset(std::max(0, step.start - lookback));
        partial_carry.clear();
        for (auto u : carried)
            if (u >= threshold) partial_carry.push_back(u);
        history = partial_carry;
    }
    group.first = lane->submit(task, history, events, step, lookback);
    if (task_at(sent + 1) - task == 2)
        group.second = lanes[(task + 1) % lanes.size()]->submit(task + 1, history, events, step, lookback);
    else
        group.second = {};
    if (overlap && !step.final) {
        uint32_t threshold = g.offset(std::max(0, step.stop - overlap));
        if (step.stop - step.start >= overlap)
            carried.clear();
        else
            std::erase_if(carried, [&](uint32_t u) { return u < threshold; });
        for (auto u : events)
            if (u >= threshold) carried.push_back(u);
    } else
        carried.clear();
    ++sent;
    final_sent = step.final;
    if (deferred) commit(detached);
}
void poll() {
    while (consumed < sent) {
        auto group = inflight[consumed % inflight.size()];
        if (!group.first.lane->ready(group.first.sequence) ||
            (group.second.lane && !group.second.lane->ready(group.second.sequence)))
            break;
        consume();
    }
}
