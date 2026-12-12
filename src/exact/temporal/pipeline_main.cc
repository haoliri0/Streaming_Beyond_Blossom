#include "fast_exact_pipeline.h"
#include "fast_exact_parallel.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/resource.h>
#include <sys/prctl.h>
#include <time.h>
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
using Stamp = Clock::time_point;
int64_t ticks(Stamp x, Stamp y) {
    return std::chrono::duration_cast<Ns>(x - y).count();
}
int64_t cpu_time() {
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t)) throw std::runtime_error("CPU timer");
    return t.tv_sec * int64_t(1000000000) + t.tv_nsec;
}
struct Shot {
    std::vector<uint32_t> events, ends;
};
struct Row {
    int pred = 0;
    int64_t weight = 0, ns = 0, tail = 0, cpu = 0, reset = 0, finish = 0, final_packet = 0;
    sbb::FastExactDecoder::Stats stats;
};
template <class Decoder>
int run(const std::filesystem::path& dir, const sbb::Graph& g, Decoder& decoder, int limit, int tau,
        int64_t setup_ns) {
    if (limit <= 0 || tau < 0) throw std::invalid_argument("Invalid shot limit or arrival interval");
    rusage setup_usage{};
    getrusage(RUSAGE_SELF, &setup_usage);
    std::ifstream file(dir / "shots.bin", std::ios::binary);
    if (!file) throw std::runtime_error("Missing sparse input");
    std::vector<Shot> shots;
    std::vector<int> boundaries;
    for (int t = 0; t < g.rounds; t += g.distance)
        boundaries.push_back(std::min(g.rounds, t + g.distance));
    const size_t blocks = boundaries.size();
    for (int i = 0; i < limit && file.peek() != EOF; ++i) {
        uint32_t n;
        file.read(reinterpret_cast<char*>(&n), 4);
        auto& shot = shots.emplace_back();
        shot.events.resize(n);
        file.read(reinterpret_cast<char*>(shot.events.data()), 4 * n);
        if (!file) throw std::runtime_error("Truncated shot");
        auto end = shot.events.begin();
        for (auto stop : boundaries) {
            end = std::lower_bound(end, shot.events.end(), uint32_t(g.offset(stop + int(stop == g.rounds))));
            shot.ends.push_back(uint32_t(end - shot.events.begin()));
        }
        if (end != shot.events.end()) throw std::runtime_error("Detector beyond readout");
    }
    if (shots.empty()) throw std::runtime_error("No shots");
    int repetitions = 1, park = 0;
    int64_t guard_ns = 5000;
    if (auto* value = std::getenv("FAST_EXACT_REPEAT")) repetitions = std::stoi(value);
    if (auto* value = std::getenv("FAST_EXACT_PARK_COORD")) park = std::stoi(value);
    if (auto* value = std::getenv("FAST_EXACT_WAKE_GUARD_NS")) guard_ns = std::stoll(value);
    if (repetitions <= 0 || guard_ns < 0 || size_t(repetitions) > size_t(INT32_MAX) / shots.size())
        throw std::invalid_argument("Invalid replay repeat or sleep guard");
    if (park && prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0))
        throw std::runtime_error("Could not set monotonic timer slack");
    std::vector<Row> rows(shots.size() * size_t(repetitions));
    struct SubmitTrace {
        int64_t begin, end, frame;
    };
    std::vector<int64_t> lag(rows.size() * blocks);
    const bool detailed = std::getenv("FAST_EXACT_BLOCK_TIME_FILE");
#ifdef SBB_EXACT_V4
    // Only the v4 replay can record when each submitted prefix first becomes observable.
    const bool observe = std::getenv("FAST_EXACT_BLOCK_OBSERVED_FILE");
    std::vector<int64_t> observed(observe ? rows.size() * blocks : 0);
#endif
    std::vector<SubmitTrace> traces(detailed ? rows.size() * blocks : 0);
    decoder.trace_frames(tau || detailed);
    auto run_shot = [&](int i, Stamp origin, bool paced) {
        auto& row = rows[i];
        const auto& shot = shots[size_t(i) % shots.size()];
        const auto c0 = cpu_time();
        const auto entry = Clock::now();
        decoder.reset();
        row.reset = ticks(Clock::now(), entry);
        size_t first = 0;
#ifdef SBB_EXACT_V4
        size_t seen = 0;
        auto check_ready = [&] {
            if (!observe) return;
            auto n = decoder.ready();
            if (n == seen) return;
            auto now = ticks(Clock::now(), origin);
            while (seen < n)
                observed[i * blocks + seen++] = now;
        };
#endif
        Stamp final_submit;
        for (size_t b = 0; b < blocks; ++b) {
            const size_t stop = shot.ends[b];
            if (paced) {
                const auto due = origin + Ns(int64_t(boundaries[b]) * tau);
                if (park) {
                    auto early = due - Ns(guard_ns);
                    if constexpr (requires { decoder.idle_until(int64_t{}); }) {
                        while (Clock::now() < early) {
                            decoder.idle_until(
                                std::chrono::duration_cast<Ns>(early.time_since_epoch()).count());
#ifdef SBB_EXACT_V4
                            check_ready();
#endif
                        }
                    }
                }
                while (Clock::now() < due) {
                    decoder.poll();
#ifdef SBB_EXACT_V4
                    check_ready();
#endif
                }
            }
            if (detailed) traces[i * blocks + b].begin = ticks(Clock::now(), origin);
            if (b + 1 == blocks) final_submit = Clock::now();
            decoder.submit(std::span(shot.events).subspan(first, stop - first), b + 1 == blocks);
            first = stop;
            if (detailed) traces[i * blocks + b].end = ticks(Clock::now(), origin);
#ifdef SBB_EXACT_V4
            check_ready();
#endif
        }
        auto finish_start = Clock::now();
        decoder.finish();
#ifdef SBB_EXACT_V4
        check_ready();
#endif
        if (decoder.ready() != blocks) throw std::logic_error("Lost prefix frame");
        row.pred = decoder.prediction();
        row.weight = decoder.weight();
        const auto done = Clock::now();
        const auto c1 = cpu_time();
        row.final_packet = ticks(done, final_submit);
        row.ns = ticks(done, entry);
        row.finish = ticks(done, finish_start);
        row.cpu = c1 - c0;
        row.tail = paced ? ticks(done, origin) - int64_t(g.rounds) * tau : 0;
        row.stats = decoder.stats();
        if (paced || detailed)
            for (size_t b = 0; b < blocks; ++b) {
                int64_t published = decoder.frame_time_ns(b) -
                                    std::chrono::duration_cast<Ns>(origin.time_since_epoch()).count();
                if (paced) lag[i * blocks + b] = published - int64_t(tau) * boundaries[b];
                if (detailed) traces[i * blocks + b].frame = published;
            }
    };
    rusage loaded_usage{};
    getrusage(RUSAGE_SELF, &loaded_usage);
    run_shot(0, Clock::now(), false);
    const auto stream_origin = Clock::now();
    for (size_t i = 0; i < rows.size(); ++i)
        run_shot(i, stream_origin + Ns(int64_t(i) * g.rounds * tau), tau != 0);
    const auto stream_ns = ticks(Clock::now(), stream_origin);
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout
        << "shot,pred,weight,ns,last_residual_ns,peak_lag_ns,leaf_sum_ns,ingest_ns,repair_ns,predecode_ns,"
           "timeline_ns,extract_ns,merges,roots,bb,expanded,plan_builds,wide,plan_ns,process_cpu_ns,reset_ns,"
           "prefix_p99_ns,prefix_p999_ns,stream_ns,setup_ns,process_peak_rss_kib,finish_ns,release_ns,"
           "retired,replayed_blocks,max_retained,raw_log_bytes,replay_ns,sleeping,awakened,setup_peak_rss_"
           "kib,loaded_peak_rss_kib,native_leaves,sparse_leaves,permanent_checkpoints,permanently_sealed,"
           "checkpoint_ns,peak_raw_log_bytes,repair_predecode_ns,repair_timeline_ns,repair_extract_ns,input_"
           "shot,input_records,replay_pass,witness_queries,witness_hits,final_packet_ns";
#ifdef FAST_EXACT_EVENT_AUDIT
    for (auto stage : {"leaf", "repair"}) {
        std::cout << ',' << stage << "_flood_ns," << stage << "_queue_cleanup_ns";
        for (auto act : {"augment_trees", "contract_blossom", "extend_match", "augment_boundary_match",
                         "reach_boundary", "expand_blossom"})
            std::cout << ',' << stage << '_' << act << "_count," << stage << '_' << act << "_ns";
    }
#endif
    std::cout << '\n';
#ifdef SBB_EXACT_V4
    if (const char* path = std::getenv("FAST_EXACT_BLOCK_OBSERVED_FILE")) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(observed.data()), observed.size() * sizeof(int64_t));
        if (!out) throw std::runtime_error("Observed prefix trace write failed");
    }
#endif
    if (const char* path = std::getenv("FAST_EXACT_BLOCK_TIME_FILE")) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(traces.data()), traces.size() * sizeof(SubmitTrace));
        if (!out) throw std::runtime_error("Prefix trace write failed");
    }
    if (const char* path = std::getenv("FAST_EXACT_BLOCK_LAG_FILE"); path && tau) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(lag.data()), lag.size() * sizeof(int64_t));
        if (!out) throw std::runtime_error("Block-latency write failed");
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const auto& s = row.stats;
        auto v = std::span(lag).subspan(i * blocks, blocks);
        std::sort(v.begin(), v.end());
        std::cout << i << ',' << row.pred << ',' << row.weight << ',' << row.ns << ',' << row.tail << ','
                  << v.back() << ',' << s.batch_ns << ',' << s.ingest_ns << ',' << s.repair_ns << ','
                  << s.predecode_ns << ',' << s.timeline_ns << ',' << s.extraction_ns << ',' << s.merges
                  << ',' << s.reopened << ',' << s.bb_solves << ',' << s.layers_expanded << ','
                  << s.plan_builds << ',' << s.materializations << ',' << s.plan_ns << ',' << row.cpu << ','
                  << row.reset << ',' << v[(blocks * 99 + 99) / 100 - 1] << ','
                  << v[(blocks * 999 + 999) / 1000 - 1] << ',' << stream_ns << ',' << setup_ns << ','
                  << usage.ru_maxrss << ',' << row.finish << ',' << s.release_ns << ',' << s.retired << ','
                  << s.replayed_blocks << ',' << s.max_retained_clusters << ',' << s.raw_log_bytes << ','
                  << s.replay_ns << ',' << s.sleeping << ',' << s.awakened << ',' << setup_usage.ru_maxrss
                  << ',' << loaded_usage.ru_maxrss << ',' << s.native_leaves << ',' << s.sparse_leaves << ','
                  << s.permanent_checkpoints << ',' << s.permanently_sealed << ',' << s.checkpoint_ns << ','
                  << s.peak_raw_log_bytes << ',' << s.repair_predecode_ns << ',' << s.repair_timeline_ns
                  << ',' << s.repair_extract_ns << ',' << i % shots.size() << ',' << shots.size() << ','
                  << i / shots.size() << ',' << s.witness_queries << ',' << s.witness_hits << ','
                  << row.final_packet;
#ifdef FAST_EXACT_EVENT_AUDIT
        for (auto* e : {&s.leaf_events, &s.repair_events}) {
            std::cout << ',' << e->flood_ns << ',' << e->clean_ns;
            for (size_t j = 0; j < e->count.size(); ++j)
                std::cout << ',' << e->count[j] << ',' << e->time_ns[j];
        }
#endif
        std::cout << '\n';
    }
    return 0;
}
std::vector<int> cpulist(const std::string& text) {
    std::vector<int> v;
    std::istringstream s(text);
    std::string token;
    while (std::getline(s, token, ','))
        v.push_back(std::stoi(token));
    return v;
}
int main(int argc, char** argv) try {
    if (argc < 4 || argc > 6)
        throw std::runtime_error(
            "usage: pipebench data shots workers[:second-coordinator:second-workers] [arrival-ns [overlap]]");
    const auto start = Clock::now();
    std::filesystem::path dir = argv[1];
    sbb::Graph g((dir / "graph.bin").string());
    std::string workers = argv[3];
    size_t k = workers.find(':');
    int shots = std::stoi(argv[2]), tau = argc >= 5 ? std::stoi(argv[4]) : 0,
        ov = argc == 6 ? std::stoi(argv[5]) : 0;
    if (k == std::string::npos) {
        sbb::PipelinedExactDecoder decoder(g, cpulist(workers), ov);
        return run(dir, g, decoder, shots, tau, ticks(Clock::now(), start));
    }
    auto h = workers.find(':', k + 1);
    if (h == std::string::npos) throw std::invalid_argument("Invalid CSS worker list");
    sbb::CssPipelinedExactDecoder decoder(g, cpulist(workers.substr(0, k)),
                                          std::stoi(workers.substr(k + 1, h - k - 1)),
                                          cpulist(workers.substr(h + 1)), ov);
    return run(dir, g, decoder, shots, tau, ticks(Clock::now(), start));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
