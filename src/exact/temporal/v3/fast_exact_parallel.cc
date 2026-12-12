#include "fast_exact_parallel.h"
#include "css_partition.h"

#include <atomic>
#include <array>
#include <cerrno>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace sbb {
namespace {
inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
} // namespace
enum class Command { push, poll, finish, reset, release };
template <class Decoder> struct CssEngine {
    const Graph& original;
    std::unique_ptr<CssPartition> projected;
    std::unique_ptr<Decoder> first, second;
    struct Routing {
        bool initialized = false;
        std::vector<int32_t> local;
    };
    std::vector<Routing> routing;
    int next_time = 0;
    std::array<std::vector<uint32_t>, 2> inputs;
    alignas(64) std::atomic<uint64_t> request{0};
    alignas(64) std::atomic<uint64_t> completed{0};
    bool final = false, quit = false;
    std::thread worker;
    uint64_t sequence = 0;
    std::exception_ptr error;
    int cpu;
    Command command = Command::reset;

    template <class Factory>
    CssEngine(const Graph& g, int worker_cpu, Factory make) : original(g), cpu(worker_cpu) {
        if (auto* v = std::getenv("FAST_EXACT_PROJECT_CSS"); v && std::stoi(v))
            projected = std::make_unique<CssPartition>(g, false);
        first = make(0, projected ? projected->component(0) : g);
        second = make(1, projected ? projected->component(1) : g);
        for (int t = 0; t <= g.rounds; ++t) {
            int type = g.layer_type(t);
            if (size_t(type) >= routing.size()) routing.resize(size_t(type) + 1);
            auto& path = routing[type];
            if (path.initialized) continue;
            path.initialized = true;
            int count[2]{};
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                auto [x, y] = g.xy(u);
                int c = ((x + y) / 2) & 1, rank = count[c]++;
                path.local.push_back(c ? ~rank : rank);
            }
        }
        if (!projected) {
            std::map<std::pair<int, int>, bool> checked;
            for (int t = 0; t <= g.rounds; ++t) {
                int curr = g.layer_type(t), next = t < g.rounds ? g.layer_type(t + 1) : -1;
                if (!checked.try_emplace(std::pair{curr, next}, true).second) continue;
                g.for_layer(t, [&](Edge e) {
                    if (e.v < 0) return;
                    int other = e.v >= g.offset(t + 1) ? t + 1 : t;
                    if ((routing[curr].local[e.u - g.offset(t)] < 0) !=
                        (routing[g.layer_type(other)].local[e.v - g.offset(other)] < 0))
                        throw std::invalid_argument("CSS split found a cross-component edge");
                });
            }
        }
        worker = std::thread([this] { run(); });
        // Complete the affinity/initialization handshake before scoring shots.
        while (completed.load(std::memory_order_acquire) == 0)
            relax();
        if (error) {
            worker.join();
            std::rethrow_exception(error);
        }
        completed.store(0, std::memory_order_relaxed);
    }
    ~CssEngine() {
        quit = true;
        request.store(++sequence, std::memory_order_release);
        worker.join();
    }
    void invoke(Decoder& decoder, size_t part) {
        if (command == Command::reset) {
            decoder.reset();
            return;
        }
        if constexpr (requires { decoder.finish(); }) {
            if (command == Command::push)
                decoder.submit(inputs[part], final);
            else if (command == Command::poll)
                decoder.poll();
            else
                decoder.finish();
        } else {
            if (command == Command::push)
                decoder.push(inputs[part], final);
            else
                decoder.release_shot();
        }
    }
    void run() {
        try {
            if (cpu >= 0) {
                if (cpu >= CPU_SETSIZE) throw std::invalid_argument("Worker CPU exceeds CPU set size");
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpu, &set);
                if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set))
                    throw std::runtime_error("Could not pin CSS worker");
            }
        } catch (...) {
            error = std::current_exception();
            completed.store(UINT64_MAX, std::memory_order_release);
            return;
        }
        completed.store(UINT64_MAX, std::memory_order_release);
        uint64_t seen = 0;
        for (;;) {
            while ((seen = request.load(std::memory_order_acquire)) == 0)
                relax();
            if (quit) return;
            try {
                invoke(*second, 1);
            } catch (...) {
                error = std::current_exception();
            }
            completed.store(seen, std::memory_order_release);
            while (request.load(std::memory_order_acquire) == seen)
                relax();
        }
    }
    void push(std::span<const uint32_t> events, bool last) {
        for (auto& a : inputs)
            a.clear();
        int stop = std::min(original.rounds, next_time + original.distance);
        if (last != (stop == original.rounds) || next_time >= original.rounds)
            throw std::invalid_argument("CSS arrival final flag");
        uint32_t lower = original.offset(next_time), upper = original.offset(stop + int(last));
        int t = next_time;
        uint32_t lo = lower, hi = original.offset(t + 1);
        const auto* table = &routing[original.layer_type(t)].local;
        std::array<int, 2> base{};
        auto prepare = [&] {
            lo = original.offset(t);
            hi = original.offset(t + 1);
            table = &routing[original.layer_type(t)].local;
            if (projected) base = {projected->component(0).offset(t), projected->component(1).offset(t)};
        };
        prepare();
        for (auto u : events) {
            if (u < lower || u >= upper) throw std::invalid_argument("CSS event outside arriving block");
            if (u < lo) {
                t = original.time_of(u);
                prepare();
            } else if (u >= hi) {
                do {
                    ++t;
                } while (u >= uint32_t(original.offset(t + 1)));
                prepare();
            }
            int a = (*table)[u - lo], c = a < 0;
            inputs[c].push_back(projected ? uint32_t(base[c] + (c ? ~a : a)) : u);
        }
        final = last;
        execute(Command::push);
        next_time = stop;
    }
    void execute(Command cmd) {
        if (cmd == Command::reset) next_time = 0;
        command = cmd;
        error = {};
        request.store(++sequence, std::memory_order_release);
        std::exception_ptr local_error;
        try {
            invoke(*first, 0);
        } catch (...) {
            local_error = std::current_exception();
        }
        while (completed.load(std::memory_order_acquire) != sequence)
            relax();
        request.store(0, std::memory_order_release);
        if (error) std::rethrow_exception(error);
        if (local_error) std::rethrow_exception(local_error);
    }
};
FastExactDecoder::Stats combine(FastExactDecoder::Stats a, FastExactDecoder::Stats b) {
    a.analytical += b.analytical;
    a.bb_solves += b.bb_solves;
    a.merges += b.merges;
    a.touched += b.touched;
    a.layers_expanded += b.layers_expanded;
    a.reopened += b.reopened;
    a.max_cluster = std::max(a.max_cluster, b.max_cluster);
    a.input_ns += b.input_ns;
    a.initial_ns += b.initial_ns;
    a.batch_ns += b.batch_ns;
    a.ingest_ns += b.ingest_ns;
    a.repair_ns += b.repair_ns;
    a.plan_builds += b.plan_builds;
    a.plan_ns += b.plan_ns;
    a.materializations += b.materializations;
    a.predecode_ns += b.predecode_ns;
    a.timeline_ns += b.timeline_ns;
    a.extraction_ns += b.extraction_ns;
    a.retired += b.retired;
    a.replayed_blocks += b.replayed_blocks;
    a.max_retained_clusters += b.max_retained_clusters;
    a.raw_log_bytes += b.raw_log_bytes;
    a.replay_ns += b.replay_ns;
    a.release_ns += b.release_ns;
    a.sleeping += b.sleeping;
    a.awakened += b.awakened;
    a.native_leaves += b.native_leaves;
    a.sparse_leaves += b.sparse_leaves;
    a.permanent_checkpoints += b.permanent_checkpoints;
    a.permanently_sealed += b.permanently_sealed;
    a.checkpoint_ns += b.checkpoint_ns;
    a.peak_raw_log_bytes += b.peak_raw_log_bytes;
    a.witness_queries += b.witness_queries;
    a.witness_hits += b.witness_hits;
    a.leaf_events.add(b.leaf_events);
    a.repair_events.add(b.repair_events);
    a.repair_predecode_ns += b.repair_predecode_ns;
    a.repair_timeline_ns += b.repair_timeline_ns;
    a.repair_extract_ns += b.repair_extract_ns;
    return a;
}
struct ParallelFastExactDecoder::Impl : CssEngine<FastExactDecoder> {
    Impl(const Graph& g, int cpu)
        : CssEngine(g, cpu, [](int, const Graph& part) { return std::make_unique<FastExactDecoder>(part); }) {
    }
};
ParallelFastExactDecoder::ParallelFastExactDecoder(const Graph& g, int cpu)
    : p_(std::make_unique<Impl>(g, cpu)) {
}
ParallelFastExactDecoder::~ParallelFastExactDecoder() = default;
void ParallelFastExactDecoder::reset() {
    p_->execute(Command::reset);
}
void ParallelFastExactDecoder::push(std::span<const uint32_t> s, bool f) {
    p_->push(s, f);
}
void ParallelFastExactDecoder::release_shot() {
    p_->execute(Command::release);
}
int ParallelFastExactDecoder::prediction() const {
    return p_->first->prediction() ^ p_->second->prediction();
}
int64_t ParallelFastExactDecoder::weight() const {
    return p_->first->weight() + p_->second->weight();
}
FastExactDecoder::Stats ParallelFastExactDecoder::stats() const {
    return combine(p_->first->stats(), p_->second->stats());
}

struct CssPipelinedExactDecoder::Impl : CssEngine<PipelinedExactDecoder> {
    Impl(const Graph& g, std::span<const int> a, int cpu, std::span<const int> b, int overlap)
        : CssEngine(g, cpu, [&](int i, const Graph& part) {
              return std::make_unique<PipelinedExactDecoder>(part, i ? b : a, overlap);
          }) {}
};
CssPipelinedExactDecoder::CssPipelinedExactDecoder(const Graph& g, std::span<const int> a, int c,
                                                   std::span<const int> b, int o)
    : p_(std::make_unique<Impl>(g, a, c, b, o)) {
}
CssPipelinedExactDecoder::~CssPipelinedExactDecoder() = default;
void CssPipelinedExactDecoder::reset() {
    p_->execute(Command::reset);
}
void CssPipelinedExactDecoder::submit(std::span<const uint32_t> s, bool f) {
    p_->push(s, f);
}
void CssPipelinedExactDecoder::poll() {
    p_->execute(Command::poll);
}
void CssPipelinedExactDecoder::finish() {
    p_->execute(Command::finish);
}
void CssPipelinedExactDecoder::trace_frames(bool enabled) {
    p_->first->trace_frames(enabled);
    p_->second->trace_frames(enabled);
}
int64_t CssPipelinedExactDecoder::frame_time_ns(size_t k) const {
    return std::max(p_->first->frame_time_ns(k), p_->second->frame_time_ns(k));
}
PipelinedExactDecoder::Frame CssPipelinedExactDecoder::frame(size_t k) const {
    auto a = p_->first->frame(k), b = p_->second->frame(k);
    return {a.first ^ b.first, a.second + b.second};
}
size_t CssPipelinedExactDecoder::ready() const {
    return std::min(p_->first->ready(), p_->second->ready());
}
int CssPipelinedExactDecoder::prediction() const {
    return p_->first->prediction() ^ p_->second->prediction();
}
int64_t CssPipelinedExactDecoder::weight() const {
    return p_->first->weight() + p_->second->weight();
}
FastExactDecoder::Stats CssPipelinedExactDecoder::stats() const {
    return combine(p_->first->stats(), p_->second->stats());
}
} // namespace sbb
