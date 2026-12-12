#include "window_pipeline.h"
#include "window.h"
#include <filesystem>
#include <iostream>
#include <sstream>
#include <tuple>
#include <sys/resource.h>
#include <time.h>

using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
using Stamp = Clock::time_point;
static int64_t ns(Stamp a, Stamp b) {
    return std::chrono::duration_cast<Ns>(a - b).count();
}
static int64_t cpu_now() {
    timespec t{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
static auto edge_key(const sbb::Edge& x) {
    return std::tie(x.u, x.v, x.w, x.obs);
}
struct Shot {
    std::vector<uint32_t> events, ends;
};
struct Row {
    int pred = 0, flag = 0, repairs = 0;
    int64_t weight = 0, service = 0, cpu = 0, finish = 0, final_packet = 0, feedback = 0, p99 = 0, p999 = 0;
    std::array<int64_t, 3> profile{};
};
int main(int argc, char** argv) try {
    if (argc < 4 || argc > 9)
        throw std::invalid_argument("usage: pipe_window DATA SHOTS LANE1[,CSSCPU][:LANE2,...] [ARRIVAL_NS "
                                    "[GROUP [HISTORY [verify [barrier]]]]]");
    const auto dir = std::filesystem::path(argv[1]);
    const int n = std::stoi(argv[2]), tau = argc > 4 ? std::stoi(argv[4]) : 0,
              group = argc > 5 ? std::stoi(argv[5]) : 4, history = argc > 6 ? std::stoi(argv[6]) : 1;
    const bool verify = argc > 7 && std::string(argv[7]) == "verify",
               barrier = argc > 8 && std::string(argv[8]) == "barrier";
    std::istringstream parts(argv[3]);
    std::string part, item;
    std::vector<std::vector<int>> lanes;
    while (std::getline(parts, part, ':')) {
        auto& cpus = lanes.emplace_back();
        std::istringstream list(part);
        while (std::getline(list, item, ','))
            cpus.push_back(std::stoi(item));
    }
    const auto setup = Clock::now();
    sbb::Graph g((dir / "graph.bin").string());
    sbb::PipelinedWindowDecoder solver(g, lanes, group, history);
    const auto setup_ns = ns(Clock::now(), setup);
    std::unique_ptr<sbb::WindowDecoder> oracle;
    if (verify) oracle = std::make_unique<sbb::WindowDecoder>(g);
    const int B = 1 + (g.rounds - 1) / g.distance, W = std::max(1, B - 1);
    std::ifstream f(dir / "shots.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Input is missing");
    std::vector<Shot> shots;
    while (int(shots.size()) < n && f.peek() != EOF) {
        auto& s = shots.emplace_back();
        uint32_t count = 0;
        f.read(reinterpret_cast<char*>(&count), 4);
        if (!f || count > uint32_t(g.offset(g.rounds + 1))) throw std::runtime_error("Invalid event count");
        s.events.resize(count);
        f.read(reinterpret_cast<char*>(s.events.data()), 4ull * count);
        if (!f || !std::is_sorted(s.events.begin(), s.events.end()) ||
            std::adjacent_find(s.events.begin(), s.events.end()) != s.events.end())
            throw std::runtime_error("Invalid input events");
        size_t k = 0;
        for (int b = 0; b < B; ++b) {
            int stop = b + 1 == B ? g.rounds + 1 : (b + 1) * g.distance;
            while (k < count && s.events[k] < uint32_t(g.offset(stop)))
                ++k;
            s.ends.push_back(k);
        }
        if (k != count) throw std::runtime_error("Invalid trailing detector");
    }
    if (shots.empty()) return 0;
    std::vector<Row> rows(shots.size());
    std::vector<int64_t> lag(shots.size() * W);
    std::vector<sbb::CommittedWindow> expected(verify ? W : 0);
    size_t checked_edges = 0, checked_windows = 0;
    auto run = [&](size_t i, Stamp origin, bool paced) {
        auto& r = rows[i];
        auto& s = shots[i];
        size_t lo = 0;
        const auto cpu = cpu_now();
        auto begin = Clock::now();
        solver.reset();
        if (verify) oracle->reset();
        Stamp final_submit;
        for (int b = 0; b < B; ++b) {
            auto due = origin + Ns(int64_t(std::min((b + 1) * g.distance, g.rounds)) * tau);
            if (paced)
                while (Clock::now() < due) {
                    solver.poll();
                    _mm_pause();
                }
            auto data = std::span(s.events).subspan(lo, s.ends[b] - lo);
            lo = s.ends[b];
            if (b + 1 == B) final_submit = Clock::now();
            solver.submit(data, b + 1 == B);
            if (verify) {
                if (!b && B > 1)
                    oracle->push(data, false);
                else {
                    int j = std::max(0, b - 1);
                    auto& e = expected[j];
                    e.edges.clear();
                    oracle->push(data, b + 1 == B, &e.edges);
                    e.prediction = oracle->prediction();
                    e.weight = oracle->weight();
                    e.flagged = oracle->flagged();
                }
            }
            if (barrier && (b || B == 1))
                while (solver.ready() < (B == 1 ? 1 : b)) {
                    solver.poll();
                    _mm_pause();
                }
        }
        auto drain = Clock::now();
        solver.finish();
        const auto& terminal = solver.frame(W - 1);
        r.pred = terminal.prediction;
        r.flag = terminal.flagged;
        r.weight = terminal.weight;
        auto ready = Clock::now();
        r.cpu = cpu_now() - cpu;
        r.final_packet = ns(ready, final_submit);
        r.service = ns(ready, begin);
        r.finish = ns(ready, drain);
        r.repairs = solver.repairs();
        r.profile = solver.profile_totals();
        r.feedback = paced ? ns(ready, origin) - int64_t(g.rounds) * tau : 0;
        for (int w = 0; w < W; ++w) {
            if (paced)
                lag[i * W + w] = solver.stamp(w) -
                                 std::chrono::duration_cast<Ns>(origin.time_since_epoch()).count() -
                                 int64_t(std::min((w + 2) * g.distance, g.rounds)) * tau;
            if (verify) {
                const auto& v = solver.frame(w);
                auto actual = v.edges;
                auto& e = expected[w];
                std::ranges::sort(actual, {}, edge_key);
                std::ranges::sort(e.edges, {}, edge_key);
                if (!std::ranges::equal(actual, e.edges, {}, edge_key, edge_key) || e.weight != v.weight ||
                    e.prediction != v.prediction || e.flagged != v.flagged)
                    throw std::runtime_error("Committed-window mismatch on shot " + std::to_string(i) +
                                             " window " + std::to_string(w));
                ++checked_windows;
                checked_edges += actual.size();
            }
        }
    };
    solver.trace(verify, tau > 0);
    if (verify && B > 1) {
        for (int stop : {1, std::max(1, B / 2), B - 1}) {
            solver.reset();
            size_t lo = 0;
            for (int b = 0; b < stop; ++b) {
                size_t hi = shots[0].ends[b];
                solver.submit(std::span(shots[0].events).subspan(lo, hi - lo), false);
                lo = hi;
            }
        }
    }
    run(0, Clock::now(), false);
    checked_edges = checked_windows = 0;
    auto origin = Clock::now();
    for (size_t i = 0; i < shots.size(); ++i)
        run(i, origin + Ns(int64_t(i) * g.rounds * tau), tau > 0);
    const auto stream = ns(Clock::now(), origin);
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto input_bytes = solver.input_capacity_bytes();
    std::cout << "shot,pred,flag,weight,ns,last_residual_ns,finish_ns,release_ns,process_cpu_ns,prefix_p99_"
                 "ns,prefix_p999_ns,stream_ns,setup_ns,process_peak_rss_kib,repairs,windows,worker_ns,"
                 "history_ns,restore_ns,input_slots,proposal_slots,input_capacity_bytes,final_packet_ns\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& r = rows[i];
        auto a = lag.begin() + i * W;
        std::sort(a, a + W);
        r.p99 = a[(W * 99 + 99) / 100 - 1];
        r.p999 = a[(W * 999 + 999) / 1000 - 1];
        std::cout << i << ',' << r.pred << ',' << r.flag << ',' << r.weight << ',' << r.service << ','
                  << r.feedback << ',' << r.finish << ",0," << r.cpu << ',' << r.p99 << ',' << r.p999 << ','
                  << stream << ',' << setup_ns << ',' << usage.ru_maxrss << ',' << r.repairs << ',' << W
                  << ',' << r.profile[0] << ',' << r.profile[1] << ',' << r.profile[2] << ','
                  << solver.input_slots() << ',' << solver.proposal_slots() << ',' << input_bytes << ','
                  << r.final_packet << '\n';
    }
    if (verify)
        std::cerr << "verified_shots=" << shots.size() << " windows=" << checked_windows
                  << " committed_edges=" << checked_edges << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
