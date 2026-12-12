#pragma once
#include "window_cursor.h"
#include "carry_predictor.h"
#include "plan_selection.h"
#include "shared_geometry.h"
#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <immintrin.h>

namespace sbb {
struct CommittedWindow {
    int64_t weight = 0;
    int prediction = 0;
    bool flagged = false;
    std::vector<Edge> edges;
};
class PipelinedWindowDecoder {
    using Clock = std::chrono::steady_clock;
    static constexpr int idle = -1, stop = -2;
#ifdef SBB_WINDOW_PIPE_RING
    static constexpr bool circular = true;
#else
    static constexpr bool circular = false;
#endif
    static size_t slots(int count, int group, size_t lanes, int64_t extra) {
        if constexpr (!circular) return count;
        const uint64_t active =
            2ull * std::max(1, group) * std::min<size_t>(count, std::max<size_t>(1, lanes));
        return std::bit_ceil(size_t(std::min<uint64_t>(count, active + std::max<int64_t>(0, extra))));
    }
    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }
    struct Proposal {
        std::vector<uint32_t> in, out;
        CommittedWindow result;
        int64_t worker_ns = 0, history_ns = 0, restore_ns = 0;
        std::atomic<uint64_t> ready{0};
    };
    struct alignas(64) Lane {
        std::unique_ptr<FastWindowDecoder> solver;
        std::unique_ptr<WindowCarryPredictor> predictor;
        std::atomic<int> job{idle};
        std::atomic<bool> initialized{false};
        std::thread thread;
        uint64_t epoch = 0;
    };
    const Graph& graph_;
    const int blocks_, windows_, group_, history_;
    std::vector<std::vector<uint32_t>> input_;
    std::vector<Proposal> proposals_;
    std::vector<CommittedWindow> frames_;
    std::vector<int64_t> stamps_;
    WindowTableRegistry registry_;
    std::unique_ptr<FastWindowDecoder> recovery_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::atomic<uint64_t> epoch_{1};
    std::atomic<int> arrived_{-1};
    std::atomic<bool> failed_{false};
    std::mutex error_lock_;
    std::exception_ptr error_;
    int published_ = 0, repairs_ = 0;
    bool trace_edges_ = false, trace_time_ = false;
    const bool park_ = std::getenv("SBB_WINDOW_PIPE_PARK") && std::atoi(std::getenv("SBB_WINDOW_PIPE_PARK"));
    std::atomic<uint64_t> input_signal_{0};
    const bool profile_ =
        std::getenv("SBB_WINDOW_PIPE_PROFILE") && std::atoi(std::getenv("SBB_WINDOW_PIPE_PROFILE"));
    std::vector<uint32_t> carry_;
    std::array<int64_t, 3> totals_{};
    auto& arrival(int i) {
        if constexpr (circular)
            return input_[size_t(i) & (input_.size() - 1)];
        else
            return input_[i];
    }
    auto& proposal(int i) {
        if constexpr (circular)
            return proposals_[size_t(i) & (proposals_.size() - 1)];
        else
            return proposals_[i];
    }
    uint64_t written(int i) const {
        if constexpr (circular)
            return 2ull * i + 1;
        else
            return epoch_.load(std::memory_order_relaxed);
    }
    void reset_slots() {
        if constexpr (circular)
            for (size_t j = 0; j < proposals_.size(); ++j)
                proposals_[j].ready.store(2 * j, std::memory_order_relaxed);
        totals_ = {};
    }
    static std::unique_ptr<FastWindowDecoder> build_recovery(const Graph& g, WindowTableRegistry& registry) {
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
        WindowTableBinding bind(registry);
#endif
        return std::make_unique<FastWindowDecoder>(g);
    }

    static void pause() { _mm_pause(); }
    void check_error() {
        if (failed_.load(std::memory_order_acquire)) {
            std::lock_guard lock(error_lock_);
            std::rethrow_exception(error_);
        }
    }
    static void solve(FastWindowDecoder& solver, std::span<const uint32_t> rhs, bool last,
                      CommittedWindow& out, bool trace) {
        WindowCursor::clear_output(solver);
        out.edges.clear();
        solver.push(rhs, last, trace ? &out.edges : nullptr);
        out.weight = solver.weight();
        out.prediction = solver.prediction();
        out.flagged = solver.flagged();
    }
    void evaluate(Lane& lane, int first) {
        const auto gen = lane.epoch;
        const int last = std::min(first + group_, windows_);
        auto& solver = *lane.solver;
        const int start = std::max(0, first - std::max(history_, 0));
        auto b = profile_ ? now() : 0;
        std::span<const uint32_t> guess;
        if (first && lane.predictor)
            guess = lane.predictor->predict(first, arrival(first - 1), arrival(first));
        int64_t history = profile_ ? now() - b : 0;
        b = profile_ ? now() : 0;
        WindowCursor::restore(solver, start, arrival(start), guess);
        auto restore = profile_ ? now() - b : 0;
        for (int i = start; i < last; ++i) {
            while (arrived_.load(std::memory_order_acquire) <= i) {
                const auto signal = input_signal_.load(std::memory_order_acquire);
                if (epoch_.load(std::memory_order_acquire) != gen) return;
                if (park_ && arrived_.load(std::memory_order_acquire) <= i)
                    input_signal_.wait(signal, std::memory_order_acquire);
                else
                    pause();
            }
            if (epoch_.load(std::memory_order_acquire) != gen) return;
            auto compute = profile_ ? now() : 0;
            if (i < first) {
                solver.push(arrival(i + 1), false);
                if (profile_) history += now() - compute;
                continue;
            }
            auto& p = proposal(i);
            if constexpr (circular) {
                while (p.ready.load(std::memory_order_acquire) != 2ull * i) {
                    if (epoch_.load(std::memory_order_acquire) != gen) return;
                    pause();
                }
            }
            auto before = WindowCursor::carry(solver);
            p.in.assign(before.begin(), before.end());
            solve(solver, arrival(i + 1), i + 1 == windows_, p.result, trace_edges_);
            auto after = WindowCursor::carry(solver);
            p.out.assign(after.begin(), after.end());
            if (profile_) {
                p.worker_ns = now() - compute;
                p.history_ns = i == first ? history : 0;
                p.restore_ns = i == first ? restore : 0;
            }
            p.ready.store(circular ? 2ull * i + 1 : gen, std::memory_order_release);
        }
    }
    void worker(Lane& lane) {
        for (;;) {
            int first;
            while ((first = lane.job.load(std::memory_order_acquire)) == idle) {
                if (park_)
                    lane.job.wait(idle, std::memory_order_acquire);
                else
                    pause();
            }
            if (first == stop) return;
            try {
                evaluate(lane, first);
            } catch (...) {
                std::lock_guard lock(error_lock_);
                if (!error_) error_ = std::current_exception();
                failed_.store(true, std::memory_order_release);
            }
            lane.job.store(idle, std::memory_order_release);
        }
    }
    void cancel() {
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        if (park_) {
            input_signal_.fetch_add(1, std::memory_order_release);
            input_signal_.notify_all();
        }
        for (auto& l : lanes_)
            while (l->job.load(std::memory_order_acquire) != idle)
                pause();
    }
    void shutdown() {
        cancel();
        for (auto& l : lanes_) {
            l->job.store(stop, std::memory_order_release);
            if (park_) l->job.notify_one();
            if (l->thread.joinable()) l->thread.join();
        }
    }
    void publish(int i, const CommittedWindow& local) {
        auto& f = frames_[i];
        f.weight = (i ? frames_[i - 1].weight : 0) + local.weight;
        f.prediction = (i ? frames_[i - 1].prediction : 0) ^ local.prediction;
        f.flagged = (i && frames_[i - 1].flagged) || local.flagged;
        if (trace_edges_) f.edges = local.edges;
        if (trace_time_)
            stamps_[i] =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
        ++published_;
    }

public:
    PipelinedWindowDecoder(const Graph& g, const std::vector<std::vector<int>>& layout, int group = 4,
                           int history = 1)
        : graph_(g), blocks_(1 + (g.rounds - 1) / g.distance), windows_(std::max(1, blocks_ - 1)),
          group_(group), history_(history),
          input_(slots(blocks_, group, layout.size(), int64_t(std::max(history, 1)) + 2)),
          proposals_(slots(windows_, group, layout.size(), 0)), frames_(windows_), stamps_(windows_),
          recovery_(build_recovery(g, registry_)) {
        if (layout.empty() || group < 1 || history < -g.distance)
            throw std::invalid_argument("Invalid temporal window layout");
        reset_slots();
        const int useful = blocks_ == 1 ? 0 : std::min<int>(layout.size(), 1 + (windows_ - 1) / group_);
        try {
            for (int i = 0; i < useful; ++i) {
                const auto& ids = layout[i];
                if (ids.empty() || ids[0] < 0 || ids[0] >= CPU_SETSIZE)
                    throw std::invalid_argument("Missing window coordinator CPU");
                auto& lane = *lanes_.emplace_back(std::make_unique<Lane>());
                const int index = lanes_.size() - 1, total = useful;
                lane.thread = std::thread([this, &lane, ids, index, total] {
                    try {
                        cpu_set_t aff;
                        CPU_ZERO(&aff);
                        CPU_SET(ids[0], &aff);
                        if (pthread_setaffinity_np(pthread_self(), sizeof(aff), &aff))
                            throw std::runtime_error("Window lane affinity failed");
#ifdef SBB_WINDOW_PIPE_SHARE_GEOMETRY
                        WindowTableBinding bind(registry_);
#endif
                        if (history_ < 0)
                            lane.predictor = std::make_unique<WindowCarryPredictor>(graph_, group_, index,
                                                                                    total, -history_);
                        WindowPlanSelection subset(windows_, group_, history_, index, total);
                        lane.solver = std::make_unique<FastWindowDecoder>(
                            graph_, std::vector<int>(ids.begin() + 1, ids.end()));
                    } catch (...) {
                        std::lock_guard lock(error_lock_);
                        if (!error_) error_ = std::current_exception();
                        failed_.store(true, std::memory_order_release);
                    }
                    lane.initialized.store(true, std::memory_order_release);
                    lane.initialized.notify_one();
                    worker(lane);
                });
            }
            for (auto& l : lanes_)
                l->initialized.wait(false, std::memory_order_acquire);
            check_error();
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~PipelinedWindowDecoder() { shutdown(); }
    PipelinedWindowDecoder(const PipelinedWindowDecoder&) = delete;
    void trace(bool edges, bool time) {
        trace_edges_ = edges;
        trace_time_ = time;
    }
    void reset() {
        cancel();
        check_error();
        arrived_.store(-1, std::memory_order_release);
        carry_.clear();
        published_ = repairs_ = 0;
        reset_slots();
    }
    void submit(std::span<const uint32_t> events, bool final) {
        const int b = arrived_.load(std::memory_order_relaxed) + 1;
        if (b >= blocks_ || final != (b + 1 == blocks_))
            throw std::invalid_argument("Window input order or final marker");
        const auto low = graph_.offset(b * graph_.distance),
                   hi = graph_.offset(final ? graph_.rounds + 1 : (b + 1) * graph_.distance);
        if (!events.empty() && (events.front() < uint32_t(low) || events.back() >= uint32_t(hi) ||
                                std::adjacent_find(events.begin(), events.end(),
                                                   std::greater_equal<uint32_t>()) != events.end()))
            throw std::invalid_argument("Invalid input syndrome");
        if constexpr (circular) {
            const int64_t old = int64_t(b) - int64_t(input_.size());
            if (old >= 0) {
                // This is the last chronological window that may still read
                // the old block, including positive-history startup replays.
                const int64_t last_reader = std::min<int64_t>(windows_ - 1, old + std::max(history_, 1));
                while (published_ <= last_reader) {
                    poll();
                    pause();
                }
            }
        }
        arrival(b).assign(events.begin(), events.end());
        arrived_.store(b, std::memory_order_release);
        if (park_) {
            input_signal_.fetch_add(1, std::memory_order_release);
            input_signal_.notify_all();
        }
        if (blocks_ == 1) {
            recovery_->reset();
            auto& p = proposals_[0];
            solve(*recovery_, events, true, p.result, trace_edges_);
            publish(0, p.result);
            return;
        }
        if (b < windows_ && b % group_ == 0) {
            auto& l = *lanes_[b / group_ % lanes_.size()];
            while (l.job.load(std::memory_order_acquire) != idle) {
                poll();
                pause();
            }
            check_error();
            l.epoch = epoch_.load(std::memory_order_relaxed);
            l.job.store(b, std::memory_order_release);
            if (park_) l.job.notify_one();
        }
        poll();
    }
    void poll() {
        check_error();
        while (published_ < windows_ &&
               proposal(published_).ready.load(std::memory_order_acquire) == written(published_)) {
            const int i = published_;
            auto& p = proposal(i);
            // Commit in stream order. A worker may have assumed a different
            // incoming boundary, in which case replay just this window with
            // the carry produced by the preceding committed window.
            if (carry_ == p.in) {
                publish(i, p.result);
                carry_ = p.out;
            } else {
                ++repairs_;
                WindowCursor::restore(*recovery_, i, arrival(i), carry_);
                solve(*recovery_, arrival(i + 1), i + 1 == windows_, p.result, trace_edges_);
                auto after = WindowCursor::carry(*recovery_);
                carry_.assign(after.begin(), after.end());
                publish(i, p.result);
            }
            if (profile_) {
                totals_[0] += p.worker_ns;
                totals_[1] += p.history_ns;
                totals_[2] += p.restore_ns;
            }
            if constexpr (circular)
                p.ready.store(2ull * (size_t(i) + proposals_.size()), std::memory_order_release);
        }
    }
    void finish() {
        if (arrived_.load(std::memory_order_relaxed) + 1 != blocks_)
            throw std::logic_error("Window finish before final input");
        while (published_ != windows_) {
            poll();
            pause();
        }
    }
    std::array<int64_t, 3> profile_totals() const { return totals_; }
    size_t input_slots() const { return input_.size(); }
    size_t proposal_slots() const { return proposals_.size(); }
    size_t input_capacity_bytes() const {
        size_t bytes = 0;
        for (const auto& block : input_)
            bytes += block.capacity() * sizeof(uint32_t);
        return bytes;
    }
    int ready() const { return published_; }
    int repairs() const { return repairs_; }
    const CommittedWindow& frame(int i) const {
        if (i < 0 || i >= published_) throw std::out_of_range("Window is pending");
        return frames_[i];
    }
    int64_t stamp(int i) const {
        frame(i);
        return stamps_[i];
    }
};
} // namespace sbb
