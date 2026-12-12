#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <time.h>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace sbb::timing {
// Replay presampled chunks against absolute arrival deadlines on one
// uninterrupted stream. The decoder has access only to the currently issued
// span. A late release after the previous shot carries into the next shot.
struct FramedShot {
    std::vector<uint32_t> events;
    std::vector<uint32_t> ends;
};
inline void pause_cpu() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

template <class Decoder, class Graph, class Load>
void replay(Decoder& d, const Graph& g, int limit, Load&& load, int64_t arrival_ns = 1000) {
    using Clock = std::chrono::steady_clock;
    using Ns = std::chrono::nanoseconds;
    using Stamp = Clock::time_point;
    auto ns = [](Stamp a, Stamp b) { return std::chrono::duration_cast<Ns>(a - b).count(); };
    std::vector<FramedShot> shots;
    std::vector<int> boundaries;
    if constexpr (requires { d.block_ends(); })
        boundaries = d.block_ends();
    else
        for (int64_t start = 0; start < g.rounds; start += g.distance)
            boundaries.push_back(std::min<int64_t>(start + g.distance, g.rounds));
    const size_t count = boundaries.size();
    // Frame the sorted detector IDs once, outside the timed region. Only
    // the last packet includes the extra layer from the data readout.
    for (int shot = 0; shot < limit; ++shot) {
        FramedShot s;
        if (!load(s.events)) break;
        s.ends.reserve(count);
        size_t k = 0;
        for (int stop : boundaries) {
            const auto hi = uint32_t(g.offset(stop + int(stop == g.rounds)));
            while (k < s.events.size() && s.events[k] < hi)
                ++k;
            s.ends.push_back(uint32_t(k));
        }
        shots.push_back(std::move(s));
    }
    if (shots.empty()) return;
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
    // The synchronous window replay also supports solvers that publish
    // the logical bit before returning the complete matching result.
    // Keep its timing columns and row layout local to this driver.
    constexpr bool observable = requires { d.set_final_observable_sink(nullptr, nullptr); };
    struct Delivery {
        Stamp received{};
        int bit = -1, count = 0;
    };
    Delivery delivery;
    if constexpr (observable) {
        d.set_final_observable_sink(
            [](void* context, int bit) noexcept {
                auto& record = *static_cast<Delivery*>(context);
                record.received = Clock::now();
                record.bit = bit;
                ++record.count;
            },
            &delivery);
    }
#endif
    struct Row {
        uint64_t prediction = 0;
        int64_t weight = 0, service = 0, release = 0, tail = 0, max_wait = 0, last = 0, reset = 0;
        int64_t wall = 0, cpu = 0;
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
        int64_t bit_feedback = 0, bit_call = 0;
#endif
        bool flag = false;
    };
    // No I/O, allocation of timing buffers, or quantile calculation between shots.
    std::vector<Row> rows(shots.size());
    std::vector<int64_t> block_times(shots.size() * count);
    auto cpu_ns = [] {
        timespec t{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
        return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
    };
    const auto run_shot = [&](size_t i, Stamp origin, bool paced) {
        auto& row = rows[i];
        const auto& shot = shots[i];
        const auto cpu_before = cpu_ns();
        const auto before = Clock::now();
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
        if constexpr (observable) delivery = {};
#endif
        d.reset();
        row.reset = ns(Clock::now(), before);
        row.service = row.reset;
        size_t first = 0;
        for (size_t b = 0; b < count; ++b) {
            const int stop = boundaries[b];
            const bool final = b + 1 == count;
            const auto due = origin + Ns(int64_t(stop) * arrival_ns);
            Stamp start = Clock::now();
            if (paced) {
                while (start < due) {
                    pause_cpu();
                    start = Clock::now();
                }
            }
            auto end = shot.ends[b];
            d.push(std::span<const uint32_t>(shot.events).subspan(first, end - first), final);
            if (final) {
                row.prediction = d.prediction();
                row.weight = d.weight();
                if constexpr (requires { d.flagged(); }) row.flag = d.flagged();
            }
            const auto finished = Clock::now();
            const auto elapsed = ns(finished, start);
            row.service += elapsed;
            block_times[i * count + b] = elapsed;
            if (paced) row.max_wait = std::max(row.max_wait, ns(start, due));
            if (final) {
                row.last = elapsed;
                row.tail = paced ? ns(finished, due) : 0;
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
                if constexpr (observable) {
                    if (delivery.count != 1 || delivery.bit != int(row.prediction) ||
                        delivery.received < start || delivery.received > finished)
                        throw std::logic_error("Invalid terminal observable delivery");
                    row.bit_feedback = paced ? ns(delivery.received, due) : 0;
                    row.bit_call = ns(delivery.received, start);
                }
#endif
            }
            first = end;
        }
        if constexpr (requires { d.release_shot(); }) {
            auto start = Clock::now();
            d.release_shot();
            row.release = ns(Clock::now(), start);
        }
        row.wall = ns(Clock::now(), before);
        row.cpu = cpu_ns() - cpu_before;
    };
    run_shot(0, Clock::now(), false);
    rows[0] = {};
    const auto stream_start = Clock::now();
    auto origin = stream_start;
    for (size_t i = 0; i < shots.size(); ++i) {
        run_shot(i, origin, arrival_ns > 0);
        // Follow the measurement clock. Starting the next shot at completion
        // would discard the backlog that paced replay is meant to measure.
        origin += Ns(int64_t(g.rounds) * arrival_ns);
    }
    const auto stream_ns = ns(Clock::now(), stream_start);
    std::cout << "shot,events,pred,weight,flag,ns,services,block_p99_ns,block_p999_ns,last_ns,tail_ns,max_"
                 "queue_ns,reset_ns,release_ns,wall_ns,cpu_ns,"
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
                 "stream_ns";
    if constexpr (observable) {
        d.set_final_observable_sink(nullptr, nullptr);
        std::cout << ",logical_feedback_ns,logical_call_ns,logical_sector";
    }
    std::cout << '\n';
#else
                 "stream_ns\n";
#endif
    for (size_t i = 0; i < shots.size(); ++i) {
        auto s = block_times.begin() + i * count;
        std::sort(s, s + count);
        const auto& r = rows[i];
        std::cout << i << ',' << shots[i].events.size() << ',' << r.prediction << ',' << r.weight << ','
                  << r.flag << ',' << r.service << ',' << count << ',' << s[(count * 99 + 99) / 100 - 1]
                  << ',' << s[(count * 999 + 999) / 1000 - 1] << ',' << r.last << ',' << r.tail << ','
                  << r.max_wait << ',' << r.reset << ',' << r.release << ',' << r.wall << ',' << r.cpu << ','
#ifdef SBB_WINDOW_OBSERVABLE_TIMING
                  << stream_ns;
        if constexpr (observable)
            std::cout << ',' << r.bit_feedback << ',' << r.bit_call << ',' << d.final_observable_sector();
        std::cout << '\n';
#else
                  << stream_ns << '\n';
#endif
    }
}
} // namespace sbb::timing
