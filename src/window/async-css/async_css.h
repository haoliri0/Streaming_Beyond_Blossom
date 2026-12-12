#pragma once
#include "fast_window.h"
#include "css_partition.h"
#include "css_block_router.h"
#include "css_routes.h"
#include <atomic>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <thread>

namespace sbb::window {
struct WindowFrame {
    int prediction = 0;
    int64_t weight = 0;
    bool flagged = false;
};

// X and Z retain independent d+d carries. The bounded queue couples the two
// only when the consumer requests a prefix, the queue fills or the shot ends.
class AsyncCss {
    enum class Job { block, reset };
    struct alignas(64) Slot {
        std::vector<uint32_t> input;
        RoutedBuffer routed;
        Job job = Job::reset;
        int block = 0;
        bool final = false;
        WindowFrame local, remote;
        std::array<std::vector<Edge>, 2> traces;
    };
    const Graph& graph_;
    CssPartition partition_;
    CssBlockRouter router_;
    OrderedCssRoutes ordered_;
    int routing_ = 0;
    RoutedBuffer local_part_, remote_part_;
    std::vector<int> ends_;
    std::vector<Slot> slots_;
    std::array<std::vector<uint32_t>, 2> split_;
    int main_css_ = 0, worker_cpu_, observable_ = -1, issued_blocks_ = 0, delivered_ = 0;
    uint64_t issued_ = 0, collection_ = 0;
    WindowFrame result_;
    bool invalid_ = false;
    std::thread thread_;
    std::unique_ptr<FastWindowDecoder> local_;
    alignas(64) std::atomic<uint64_t> submitted_{0};
    alignas(64) std::atomic<uint64_t> done_{0};
    std::atomic<bool> started_{false}, failed_{false};
    std::exception_ptr failure_;
    void (*sink_)(void*, int, bool) = nullptr;
    void* sink_context_ = nullptr;
    void (*commit_)(void*, int, WindowFrame) = nullptr;
    void* commit_context_ = nullptr;
    void (*trace_)(void*, int, WindowFrame, std::span<const Edge>) = nullptr;
    void* trace_context_ = nullptr;
    std::vector<Edge> joined_;
    std::map<int, std::array<std::vector<int>, 2>> original_;
    int global_id(int css, int id) const {
        auto& part = partition_.component(css);
        int t = part.time_of(id);
        return graph_.offset(t) + original_.at(graph_.layer_type(t))[css].at(id - part.offset(t));
    }
    void check() const {
        if (failed_.load(std::memory_order_acquire)) std::rethrow_exception(failure_);
    }
    Slot& slot(uint64_t i) { return slots_[i & (slots_.size() - 1)]; }
    std::unique_ptr<FastWindowDecoder> solver(int css) {
        auto& part = partition_.component(css);
        return part.offset(part.rounds + 1) ? std::make_unique<FastWindowDecoder>(part) : nullptr;
    }
    WindowFrame advance(FastWindowDecoder* d, std::span<const uint32_t> events, bool final, int css,
                        std::vector<Edge>& edges) {
        WindowFrame result;
        if (trace_) edges.clear();
        if (d) {
            d->push(events, final, trace_ ? &edges : nullptr);
            result = {d->prediction(), d->weight(), d->flagged()};
        }
        if (final && sink_ && observable_ == css) sink_(sink_context_, result.prediction, true);
        return result;
    }
    void run() noexcept {
        std::unique_ptr<FastWindowDecoder> d;
        try {
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            CPU_SET(worker_cpu_, &cpus);
            if (auto rc = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus))
                throw std::system_error(rc, std::system_category(), "Pin CSS worker");
            d = solver(1 - main_css_);
        } catch (...) {
            failure_ = std::current_exception();
            failed_.store(true, std::memory_order_release);
        }
        started_.store(true, std::memory_order_release);
        started_.notify_one();
        for (uint64_t i = 0;; ++i) {
            uint64_t n;
            while ((n = submitted_.load(std::memory_order_acquire)) == i)
                _mm_pause();
            if (n == UINT64_MAX) return;
            auto& s = slot(i);
            if (!failed_.load(std::memory_order_relaxed)) try {
                    if (s.job == Job::reset) {
                        if (d) d->reset();
                    } else {
                        auto data = std::span<const uint32_t>(s.input);
                        if (routing_ >= 3) {
                            ordered_.select(s.block, 1 - main_css_, data, remote_part_, routing_);
                            data = remote_part_.view();
                        } else if (routing_)
                            data = s.routed.view();
                        s.remote = advance(d.get(), data, s.final, 1 - main_css_, s.traces[1 - main_css_]);
                    }
                } catch (...) {
                    failure_ = std::current_exception();
                    failed_.store(true, std::memory_order_release);
                }
            done_.store(i + 1, std::memory_order_release);
        }
    }
    void shutdown() {
        submitted_.store(UINT64_MAX, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
    }
    void wait() {
        while (done_.load(std::memory_order_acquire) < issued_) {
            check();
            _mm_pause();
        }
        check();
    }
    void post() {
        if (issued_ >= UINT64_MAX - 1) throw std::overflow_error("Window CSS sequence overflow");
        submitted_.store(++issued_, std::memory_order_release);
    }
    void collect() {
        check();
        auto end = done_.load(std::memory_order_acquire);
        while (collection_ < end) {
            auto& s = slot(collection_++);
            if (s.job == Job::reset) continue;
            result_ = {s.local.prediction ^ s.remote.prediction, s.local.weight + s.remote.weight,
                       s.local.flagged || s.remote.flagged};
            ++delivered_;
            if (commit_) commit_(commit_context_, s.block, result_);
            if (trace_) {
                joined_.clear();
                for (int css = 0; css < 2; ++css)
                    for (auto e : s.traces[css]) {
                        e.u = global_id(css, e.u);
                        if (e.v >= 0) e.v = global_id(css, e.v);
                        joined_.push_back(e);
                    }
                trace_(trace_context_, s.block, result_, joined_);
            }
            if (s.final && sink_ && observable_ < 0) sink_(sink_context_, result_.prediction, false);
        }
    }

public:
    AsyncCss(const Graph& g, int worker_cpu) : graph_(g), partition_(g, false), worker_cpu_(worker_cpu) {
        if (worker_cpu < 0 || worker_cpu >= CPU_SETSIZE)
            throw std::invalid_argument("Asynchronous CSS needs a second physical core");
        int width = 8;
        if (auto v = std::getenv("SBB_WINDOW_CSS_QUEUE")) width = std::clamp(std::atoi(v), 1, 128);
        slots_.resize(std::bit_ceil(unsigned(width)));
        if (auto v = std::getenv("SBB_WINDOW_CSS_MAIN")) main_css_ = std::clamp(std::atoi(v), 0, 1);
        for (int t = 0; t < g.rounds; t += g.distance)
            ends_.push_back(std::min(g.rounds, t + g.distance));
        if (auto v = std::getenv("SBB_WINDOW_CSS_ROUTER")) routing_ = std::clamp(std::atoi(v), 0, 3);
        if (routing_)
            ordered_.configure(g, partition_, ends_);
        else
            router_.configure(g, partition_, ends_);
        unsigned mask = 0;
        std::vector<int> checked;
        for (int t = 0; t <= g.rounds; ++t) {
            int type = g.layer_type(t);
            if (std::find(checked.begin(), checked.end(), type) != checked.end()) continue;
            checked.push_back(type);
            g.for_layer(t, [&](Edge e) {
                if (e.obs) {
                    auto xy = g.xy(e.u);
                    mask |= 1u << (((xy[0] + xy[1]) / 2) & 1);
                }
            });
        }
        if (std::has_single_bit(mask)) observable_ = std::countr_zero(mask);
        thread_ = std::thread([this] { run(); });
        try {
            local_ = solver(main_css_);
            started_.wait(false, std::memory_order_acquire);
            check();
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~AsyncCss() { shutdown(); }
    AsyncCss(const AsyncCss&) = delete;
    void set_logical_sink(void (*sink)(void*, int, bool), void* context) {
        sink_ = sink;
        sink_context_ = context;
    }
    void set_trace_sink(void (*sink)(void*, int, WindowFrame, std::span<const Edge>), void* context) {
        wait();
        collect();
        trace_ = sink;
        trace_context_ = context;
        if (!trace_ || !original_.empty()) return;
        for (int t = 0; t <= graph_.rounds; ++t) {
            auto [entry, fresh] = original_.try_emplace(graph_.layer_type(t));
            if (!fresh) continue;
            auto& rows = entry->second;
            for (int u = graph_.offset(t); u < graph_.offset(t + 1); ++u) {
                auto xy = graph_.xy(u);
                rows[((xy[0] + xy[1]) / 2) & 1].push_back(u - graph_.offset(t));
            }
        }
    }
    void set_commit_sink(void (*sink)(void*, int, WindowFrame), void* context) {
        commit_ = sink;
        commit_context_ = context;
    }
    void reset() {
        wait();
        if (invalid_)
            collection_ = issued_;
        else
            collect();
        auto& s = slot(issued_);
        s.job = Job::reset;
        post();
        if (local_) local_->reset();
        wait();
        collect();
        issued_blocks_ = delivered_ = 0;
        result_ = {};
        invalid_ = false;
    }
    void push(std::span<const uint32_t> events, bool final) {
        if (invalid_) throw std::logic_error("Reset the window after a failed local solve");
        const int k = issued_blocks_;
        if (k >= int(ends_.size()) || final != (k + 1 == int(ends_.size())))
            throw std::invalid_argument("Unexpected terminal block");
        if (!events.empty() && (events.front() < uint32_t(graph_.offset(k ? ends_[k - 1] : 0)) ||
                                events.back() >= uint32_t(graph_.offset(ends_[k] + int(final))) ||
                                std::adjacent_find(events.begin(), events.end(),
                                                   std::greater_equal<uint32_t>()) != events.end()))
            throw std::invalid_argument("Invalid sparse CSS window");
        collect();
        while (issued_ - collection_ >= slots_.size()) {
            _mm_pause();
            collect();
        }
        auto& s = slot(issued_);
        s.job = Job::block;
        s.block = k;
        s.final = final;
        std::span<const uint32_t> local_data;
        if (routing_ >= 3) {
            s.input.assign(events.begin(), events.end());
            post();
            ordered_.select(k, main_css_, events, local_part_, routing_);
            local_data = local_part_.view();
        } else if (routing_) {
            auto& zero = main_css_ ? s.routed : local_part_;
            auto& one = main_css_ ? local_part_ : s.routed;
            ordered_.split(k, events, zero, one, routing_);
            local_data = local_part_.view();
            post();
        } else {
            router_.split(k, events, split_);
            s.input.swap(split_[1 - main_css_]);
            local_data = split_[main_css_];
            post();
        }
        try {
            s.local = advance(local_.get(), local_data, final, main_css_, s.traces[main_css_]);
            ++issued_blocks_;
        } catch (...) {
            invalid_ = true;
            throw;
        }
        if (final) wait();
        collect();
    }
    void poll() { collect(); }
    int completed() const { return delivered_; }
    int prediction() const { return result_.prediction; }
    int64_t weight() const { return result_.weight; }
    bool flagged() const { return result_.flagged; }
    const auto& block_ends() const { return ends_; }
};
} // namespace sbb::window
