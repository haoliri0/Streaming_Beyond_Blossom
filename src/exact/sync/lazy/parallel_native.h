#pragma once
#include "exact.h"
#include "arrival_replay.h"
#include <atomic>
#include <exception>
#include <pthread.h>
#include <thread>

namespace sbb {
// All lanes use different time intervals inside the SAME received d-round
// block. Their native regions point directly into disjoint portions of one
// stable detector arena. A coordinator takes ownership and resumes the BB
// event loop at the seams before publishing the exact prefix.
class ParallelNativeFusion {
protected:
    using Core = PeriodicExactDecoder;
    using Node = beyond_blossom::DetectorNode;
    using Region = beyond_blossom::GraphFillRegion;
    using Mwpm = beyond_blossom::Mwpm;
    using Result = beyond_blossom::MatchingResult;
    static std::vector<int> divide(const Graph& g, int lanes) {
        std::vector<int> ends;
        for (int start = 0; start < g.rounds; start += g.distance) {
            int end = std::min(start + g.distance, g.rounds);
            int size = end - start;
            int parts = std::min(lanes, std::max(1, size / 2));
            for (int k = 1; k <= parts; ++k)
                ends.push_back(start + k * size / parts);
        }
        return ends;
    }
    struct Lane {
        Mwpm solver{beyond_blossom::GraphFlooder(beyond_blossom::MatchingGraph(0, 1))};
        detail::FusionAccounting accounting;
        std::map<const lazy::LeafPlan*, lazy::FlatLeafPredecoder> plans;
        std::vector<Node*> left, right;
        lazy::Dormant compact;
        std::vector<uint32_t> local_ids;
        std::vector<uint64_t> history;
        std::span<const uint32_t> events;
        std::vector<uint32_t> owned;
        uint64_t ticket = 0;
        int block = 0, base = 0;
        Result total{};
        std::exception_ptr error;
        alignas(64) std::atomic<uint64_t> request{0}, done{0};
        std::thread thread;
    };
    const Graph& model_;
    Core core_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::vector<int> ends_;
    size_t external_ = 0;
    uint64_t generation_ = 0;
    bool broken_ = false;
    static void observe(void* dst, const Node* n) {
        static_cast<std::vector<Node*>*>(dst)->push_back(const_cast<Node*>(n));
    }
    lazy::Band band(int cut, std::vector<Node*>& hits) {
        if (cut < 0 || cut >= int(core_.cuts_.size())) return {};
        auto b = core_.cuts_[cut].band();
        b.owner = &hits;
        b.activate = &observe;
        return b;
    }
    static void pin(int cpu) {
        if (cpu < 0) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        int err = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        if (err) throw std::system_error(err, std::system_category(), "native fusion worker affinity");
    }
    void run_leaf(Lane& lane) {
        auto& solver = lane.solver;
        auto* nodes = core_.nodes().data();
        auto& plan = lane.plans.at(core_.leaf_plans_[lane.block]);
        const auto& pre = plan.template run<true>(lane.events, lane.base);
        lane.left.clear();
        lane.right.clear();
        lazy::Bands bands;
        bands.base = nodes;
        bands.topology = &core_.topology_;
        bands.left = band(lane.block - 1, lane.left);
        bands.right = band(lane.block, lane.right);
        lazy::Binding binding(&bands);
        auto size = model_.offset(core_.ends_[lane.block] + int(lane.block + 1 == int(core_.ends_.size()))) -
                    lane.base;
        lane.compact.bind_leaf(nodes + lane.base, size);
        lane.history.clear();
        lane.local_ids.clear();
        lane.local_ids.reserve(lane.events.size());
        for (size_t i = 0; i < lane.events.size(); ++i) {
            lane.local_ids.push_back(lane.events[i] - lane.base);
            if (pre.seeds[i].match_observables & (Core::left_stub | Core::right_stub))
                bands.probe(nodes + lane.events[i]);
        }
        lane.total = {};
        lane.accounting.init(nodes + lane.base, 0);
        bands.dormant = &lane.compact;
        bands.cache_occupancy = true;
        lane.compact.begin_credit(lane.total);
        solver.flooder.queue.cur_time = 0;
        lane.compact.import(pre, lane.local_ids);
        for (;;) {
            auto event = solver.flooder.run_until_next_mwpm_notification();
            if (event.event_type == beyond_blossom::NO_EVENT) break;
            solver.process_event(event);
        }
        if (solver.node_arena.allocated.size() != solver.node_arena.available.size())
            throw std::logic_error("Unmatched native subleaf");
        lane.compact.settle_credit(lane.accounting, lane.total);
    }
    void work(Lane& lane, int cpu) noexcept {
        try {
            pin(cpu);
        } catch (...) {
            lane.error = std::current_exception();
        }
        lane.done.store(1, std::memory_order_release);
        uint64_t previous = 0;
        for (;;) {
            auto ticket = lane.request.load(std::memory_order_acquire);
            if (ticket == previous) {
                timing::pause_cpu();
                continue;
            }
            if (ticket == UINT64_MAX) break;
            try {
                run_leaf(lane);
            } catch (...) {
                lane.error = std::current_exception();
            }
            previous = ticket;
            lane.done.store(ticket, std::memory_order_release);
        }
    }
    void stop() noexcept {
        for (auto& l : lanes_)
            l->request.store(UINT64_MAX, std::memory_order_release);
        for (auto& l : lanes_)
            if (l->thread.joinable()) l->thread.join();
    }
    void lend(Lane& lane) {
        auto& src = core_.mwpm_.flooder.region_arena.available;
        auto& dest = lane.solver.flooder.region_arena.available;
        const auto n = std::min(src.size(), lane.events.size() / 4 + 4);
        dest.insert(dest.end(), src.end() - n, src.end());
        src.resize(src.size() - n);
    }
    void acquire(Lane& lane) {
        auto& src = lane.solver.flooder.region_arena;
        auto& dest = core_.mwpm_.flooder.region_arena;
        dest.allocated.insert(dest.allocated.end(), src.allocated.begin(), src.allocated.end());
        src.allocated.clear();
        dest.available.insert(dest.available.end(), src.available.begin(), src.available.end());
        src.available.clear();
    }
    void adopt(Lane& lane) {
        const int i = lane.block;
        if (i)
            for (auto* n : lane.left)
                core_.cuts_[i - 1].activate(n);
        if (i < int(core_.cuts_.size()))
            for (auto* n : lane.right)
                core_.cuts_[i].activate(n);
        core_.compact_.absorb(lane.compact, lane.events, lane.base);
        for (auto u : lane.history)
            core_.history_.push_back(lane.base + u);
        core_.result_ += lane.total;
        if (i) {
            lazy::Bands bands;
            bands.topology = &core_.topology_;
            bands.base = core_.nodes().data();
            bands.dormant = &core_.compact_;
            if (i < int(core_.cuts_.size())) bands.right = core_.cuts_[i].band();
            lazy::Binding binding(&bands);
            core_.leaf_start_ = UINT32_MAX;
            core_.fuse(core_.cuts_[i - 1]);
            core_.accounting_.settle({}, core_.result_);
        }
        core_.next_ = core_.ends_[i];
        ++core_.block_;
    }
    ParallelNativeFusion(const Graph& g, std::span<const int> workers, bool pipeline)
        : model_(g),
          core_(g, pipeline ? FusionCadence{}.ends(g.distance, g.rounds) : divide(g, workers.size() + 1),
                pipeline),
          ends_(FusionCadence{}.ends(g.distance, g.rounds)) {
        try {
            for (size_t k = 0; k <= workers.size(); ++k) {
                auto& lane = *lanes_.emplace_back(std::make_unique<Lane>());
                for (auto& p : core_.local_plans_)
                    lane.plans.emplace(p.get(), p->flat);
                lane.compact.init(lane.solver, lane.history, 0);
                if (k) {
                    lane.thread = std::thread([this, &lane, cpu = workers[k - 1]] { work(lane, cpu); });
                    while (!lane.done.load(std::memory_order_acquire))
                        timing::pause_cpu();
                    if (lane.error) std::rethrow_exception(lane.error);
                }
            }
        } catch (...) {
            stop();
            throw;
        }
        generation_ = 1;
    }

public:
    ParallelNativeFusion(const Graph& g, std::span<const int> workers)
        : ParallelNativeFusion(g, workers, false) {}
    ~ParallelNativeFusion() { stop(); }
    void reset() {
        if (broken_) throw std::logic_error("Native subleaf solver failed earlier");
        core_.reset();
        external_ = 0;
    }
    void release_shot() { core_.release_shot(); }
    const auto& block_ends() const { return ends_; }
    void push(std::span<const uint32_t> events, bool final) {
        if (broken_ || external_ >= ends_.size() || final != (external_ + 1 == ends_.size()))
            throw std::invalid_argument("Invalid parallel fusion state");
        const auto end = ends_[external_];
        const int first = core_.block_;
        const auto stop = std::lower_bound(core_.ends_.begin() + first, core_.ends_.end(), end);
        int count = int(stop - core_.ends_.begin()) - first + 1;
        if (events.size() && (events.front() < uint32_t(model_.offset(core_.next_)) ||
                              events.back() >= uint32_t(model_.offset(end + int(final))) ||
                              !std::is_sorted(events.begin(), events.end()) ||
                              std::adjacent_find(events.begin(), events.end()) != events.end()))
            throw std::invalid_argument("Invalid subleaf events");
        core_.dirty_ = true;
        size_t sent = 0;
        if (++generation_ == UINT64_MAX) throw std::overflow_error("Worker epoch overflow");
        for (int j = 0; j < count; ++j) {
            auto& lane = *lanes_[j];
            int i = first + j;
            lane.block = i;
            lane.base = model_.offset(i ? core_.ends_[i - 1] : 0);
            auto hi = model_.offset(core_.ends_[i] + int(i + 1 == int(core_.ends_.size())));
            auto k = std::lower_bound(events.begin() + sent, events.end(), uint32_t(hi)) - events.begin();
            lane.events = events.subspan(sent, k - sent);
            sent = k;
            if (i < int(core_.cuts_.size())) core_.cuts_[i].exchange();
            lend(lane);
        }
        for (int j = 1; j < count; ++j)
            lanes_[j]->request.store(generation_, std::memory_order_release);
        try {
            run_leaf(*lanes_[0]);
        } catch (...) {
            lanes_[0]->error = std::current_exception();
        }
        for (int j = 1; j < count; ++j)
            while (lanes_[j]->done.load(std::memory_order_acquire) != generation_)
                timing::pause_cpu();
        for (int j = 0; j < count; ++j)
            acquire(*lanes_[j]);
        for (int j = 0; j < count; ++j)
            if (lanes_[j]->error) {
                broken_ = true;
                std::rethrow_exception(lanes_[j]->error);
            }
        for (int j = 0; j < count; ++j)
            adopt(*lanes_[j]);
        ++external_;
        if (final) {
            if (core_.result_.obs_mask & (Core::left_stub | Core::right_stub))
                throw std::logic_error("Unmerged artificial edge");
            core_.finished_ = true;
        }
    }
    int prediction() const { return core_.prediction(); }
    uint64_t observable_mask() const { return core_.observable_mask(); }
    int64_t weight() const { return core_.weight(); }
};
} // namespace sbb
