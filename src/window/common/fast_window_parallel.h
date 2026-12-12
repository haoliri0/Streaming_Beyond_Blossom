#pragma once

#include <fast_window_predecode.h>
#include <atomic>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <thread>

namespace sbb::detail {
class alignas(64) AuxWorker {
    using Action = void (*)(void*);
    std::atomic<unsigned> state_{0};
    Action action_ = nullptr;
    void* argument_ = nullptr;
    std::exception_ptr error_;
    std::thread thread_;

public:
    explicit AuxWorker(int cpu) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::invalid_argument("Invalid helper CPU");
        thread_ = std::thread([this] {
            for (;;) {
                unsigned state;
                while (!(state = state_.load(std::memory_order_acquire)))
                    _mm_pause();
                if (state == 2) return;
                try {
                    action_(argument_);
                } catch (...) {
                    error_ = std::current_exception();
                }
                state_.store(0, std::memory_order_release);
            }
        });
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (pthread_setaffinity_np(thread_.native_handle(), sizeof(set), &set)) {
            state_.store(2, std::memory_order_release);
            thread_.join();
            throw std::runtime_error("Could not pin window helper");
        }
    }
    ~AuxWorker() {
        state_.store(2, std::memory_order_release);
        thread_.join();
    }
    void start(Action action, void* argument) {
        action_ = action;
        argument_ = argument;
        error_ = nullptr;
        state_.store(1, std::memory_order_release);
    }
    void join() {
        while (state_.load(std::memory_order_acquire))
            _mm_pause();
        if (error_) std::rethrow_exception(error_);
    }
};

struct alignas(64) OneHopPart {
    const CompactOneHop* topology = nullptr;
    bs::OneHopPredecoder::Grid* grid = nullptr;
    std::span<bs::PredecodeSeed> seeds;
    uint32_t begin = 0, end = 0;
    std::vector<uint32_t> indices;
    bool indexed = false;
    std::vector<uint16_t> masks;
    std::array<std::vector<uint32_t>, 13> deferred;
    size_t matched = 0;
    void run() {
        const auto& p = *topology;
        auto& active = grid->predecode.active;
        auto& offsets = grid->predecode.offsets;
        auto occupied = [&](uint32_t cell) { return p.occupied(active.data(), cell); };
        auto limit = [&](uint32_t c, uint16_t mask) {
            uint32_t bound = p.min_weight(c);
            for (; mask; mask &= mask - 1) {
                int k = std::countr_zero(mask);
                auto j = active[c + offsets[k]] - 1;
                bound = std::min(bound, p.weight(c, k) - seeds[j].radius);
            }
            return bound & ~uint32_t{1};
        };
        using Seed = bs::PredecodeSeed;
        matched = 0;
        auto visit = [&](uint32_t i, uint16_t mask) {
            auto& s = seeds[i];
            s.radius = limit(s.cell, mask);
            for (auto bits = mask; bits; bits &= bits - 1) {
                int k = std::countr_zero(bits);
                auto j = active[s.cell + offsets[k]] - 1;
                auto& t = seeds[j];
                if (t.mate != Seed::UNMATCHED) continue;
                auto w = p.weight(s.cell, k);
                if (s.radius + t.radius < w) t.radius = limit(t.cell, occupied(t.cell));
                if (s.radius + t.radius == w) {
                    s.mate = j;
                    t.mate = i;
                    s.match_slot = k;
                    t.match_slot = k ^ 1;
                    matched += 2;
                    return;
                }
            }
            if (auto boundary = p.boundary(s.cell)) {
                int k = std::countr_zero(boundary);
                if (s.radius == p.weight(s.cell, k)) {
                    s.mate = Seed::BOUNDARY;
                    s.match_slot = k;
                    ++matched;
                }
            }
        };
        uint16_t used = 0;
        masks.resize(seeds.size());
        auto classify = [&](uint32_t i) {
            auto& s = seeds[i];
            if (s.mate != Seed::UNMATCHED) return;
            uint16_t mask = occupied(s.cell), options = mask | p.boundary(s.cell);
            if (!(options & (options - 1))) {
                visit(i, mask);
                return;
            }
            auto degree = std::popcount(options);
            deferred[degree].push_back(i);
            used |= uint16_t(1) << degree;
            masks[i] = mask;
        };
        if (indexed)
            for (auto i : indices)
                classify(i);
        else
            for (uint32_t i = begin; i < end; ++i)
                classify(i);
        for (; used; used &= used - 1) {
            auto& list = deferred[std::countr_zero(used)];
            for (auto i : list)
                if (seeds[i].mate == Seed::UNMATCHED) visit(i, masks[i]);
            list.clear();
        }
    }
    static void execute(void* arg) { static_cast<OneHopPart*>(arg)->run(); }
};
} // namespace sbb::detail
