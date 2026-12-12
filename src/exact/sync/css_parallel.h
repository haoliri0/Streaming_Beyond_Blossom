#pragma once
#include "css_block_router.h"
#include <atomic>
#include <cstdlib>
#include <exception>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <system_error>
#include <thread>
#include <immintrin.h>

namespace sbb {

// An explicit two-core implementation. Every call finishes the corresponding
// block on both workers before returning, including window commits.
enum class CssRouting { dense, shared_blocks, worker_blocks };
template <class Decoder, CssRouting routing = CssRouting::dense> class CssParallelDecoder {
    CssPartition partition_;
    struct NoRouting {};
    [[no_unique_address]] std::conditional_t<routing == CssRouting::dense, NoRouting, CssBlockRouter> router_;
    std::span<const uint32_t> current_;
    size_t block_index_ = 0;
    std::array<std::unique_ptr<Decoder>, 2> solvers_;
    std::array<std::vector<uint32_t>, 2> parts_;
    enum Task { idle, reset_state, block, final_block, release, stop };
    alignas(64) std::atomic<Task> task_{idle};
    alignas(64) std::atomic<bool> ready_{false};
    std::exception_ptr error_;
    std::thread worker_;
    int idle_spins_ = -1;
    cpu_set_t original_{};
    static void bind(int cpu) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        int err = pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
        if (err) throw std::system_error(err, std::system_category(), "CSS worker affinity");
    }
    void execute(int c, Task task) {
        if (!solvers_[c]) return;
        auto& d = *solvers_[c];
        switch (task) {
            case block:
            case final_block:
                if constexpr (routing == CssRouting::worker_blocks)
                    router_.select(block_index_, c, current_, parts_[c]);
                d.push(parts_[c], task == final_block);
                break;
            case reset_state:
                d.reset();
                break;
            case release:
                if constexpr (requires { d.release_shot(); }) d.release_shot();
                break;
            default:
                break;
        }
    }
    void worker(int cpu) noexcept {
        try {
            bind(cpu);
            const auto& g = partition_.component(1);
            if (g.offset(g.rounds + 1) > 0) solvers_[1] = std::make_unique<Decoder>(g);
        } catch (...) {
            error_ = std::current_exception();
        }
        ready_.store(true, std::memory_order_release);
        for (;;) {
            Task t;
            int spins = 0;
            while ((t = task_.load(std::memory_order_acquire)) == idle) {
                if (idle_spins_ >= 0 && spins == idle_spins_)
                    task_.wait(idle, std::memory_order_acquire);
                else {
                    if (idle_spins_ >= 0) ++spins;
                    _mm_pause();
                }
            }
            if (t == stop) return;
            try {
                execute(1, t);
            } catch (...) {
                error_ = std::current_exception();
            }
            task_.store(idle, std::memory_order_release);
        }
    }
    // Publish the input spans before the worker starts. Its release of
    // idle lets the coordinator safely reuse both buffers on the next push.
    void dispatch(Task t) {
        task_.store(t, std::memory_order_release);
        if (idle_spins_ >= 0) task_.notify_one();
        std::exception_ptr local_error;
        try {
            execute(0, t);
        } catch (...) {
            local_error = std::current_exception();
        }
        while (task_.load(std::memory_order_acquire) != idle)
            _mm_pause();
        if (auto err = std::exchange(error_, {})) std::rethrow_exception(err);
        if (local_error) std::rethrow_exception(local_error);
    }
    void finish() noexcept {
        task_.store(stop, std::memory_order_release);
        if (idle_spins_ >= 0) task_.notify_one();
        if (worker_.joinable()) worker_.join();
        pthread_setaffinity_np(pthread_self(), sizeof(original_), &original_);
    }

public:
    explicit CssParallelDecoder(const Graph& g) : partition_(g, routing == CssRouting::dense) {
        if (const char* spin = std::getenv("SBB_CSS_IDLE_SPINS"))
            idle_spins_ = std::clamp(std::atoi(spin), -1, 1000000);
        if (sched_getaffinity(0, sizeof(original_), &original_) == -1)
            throw std::system_error(errno, std::system_category(), "CSS affinity query");
        int main_cpu = -1, worker_cpu = -1;
        for (int i = 0; i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &original_)) {
                if (main_cpu < 0)
                    main_cpu = i;
                else {
                    worker_cpu = i;
                    break;
                }
            }
        if (worker_cpu < 0) throw std::invalid_argument("CSS parallel needs two allowed CPU IDs");
        try {
            bind(main_cpu);
            worker_ = std::thread([this, worker_cpu] { worker(worker_cpu); });
            const auto& local = partition_.component(0);
            if (local.offset(g.rounds + 1) > 0) solvers_[0] = std::make_unique<Decoder>(local);
            while (!ready_.load(std::memory_order_acquire))
                _mm_pause();
            if (error_) std::rethrow_exception(error_);
            if constexpr (routing != CssRouting::dense) router_.configure(g, partition_, block_ends());
        } catch (...) {
            finish();
            throw;
        }
    }
    ~CssParallelDecoder() { finish(); }
    void reset() {
        dispatch(reset_state);
        block_index_ = 0;
    }
    void push(std::span<const uint32_t> events, bool final) {
        if constexpr (routing == CssRouting::dense)
            partition_.split(events, parts_);
        else if constexpr (routing == CssRouting::shared_blocks)
            router_.split(block_index_, events, parts_);
        else
            current_ = events;
        dispatch(final ? final_block : block);
        if constexpr (routing != CssRouting::dense) ++block_index_;
    }
    void release_shot()
        requires requires(Decoder& d) { d.release_shot(); }
    {
        dispatch(release);
    }
    const std::vector<int>& block_ends() const
        requires requires(Decoder& d) { d.block_ends(); }
    {
        return (solvers_[0] ? solvers_[0] : solvers_[1])->block_ends();
    }
    // Both solvers have finished here. Logical flips compose by parity,
    // while matching weights add across the disjoint component graphs.
    int prediction() const {
        return (solvers_[0] ? solvers_[0]->prediction() : 0) ^ (solvers_[1] ? solvers_[1]->prediction() : 0);
    }
    int64_t weight() const {
        return (solvers_[0] ? solvers_[0]->weight() : 0) + (solvers_[1] ? solvers_[1]->weight() : 0);
    }
    bool flagged() const
        requires requires(Decoder& d) { d.flagged(); }
    {
        return (solvers_[0] && solvers_[0]->flagged()) || (solvers_[1] && solvers_[1]->flagged());
    }
};

} // namespace sbb
