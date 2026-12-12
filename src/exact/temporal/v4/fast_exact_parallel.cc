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
enum class Command { push, poll, finish, reset, release, trace, inspect };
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
    std::array<size_t, 2> input_count{};
    std::span<const uint32_t> incoming;
    int stop_time = 0, vector_threshold = 0;
    bool parallel_input = false;
    alignas(64) std::atomic<uint64_t> request{0};
    alignas(64) std::atomic<uint64_t> completed{0};
    bool final = false, quit = false, autopoll = false;
    std::atomic<bool> tracing = false;
    std::vector<PipelinedExactDecoder::Frame> second_frames;
    std::vector<int64_t> second_times;
    alignas(64) std::atomic<size_t> second_published{0};
    size_t second_submitted = 0;
    struct Arrival {
        std::vector<uint32_t> ids;
        size_t count = 0;
        int start = 0, stop = 0;
        bool final = false;
    };
    std::vector<Arrival> arrivals;
    alignas(64) std::atomic<uint64_t> arrival_write{0};
    alignas(64) std::atomic<uint64_t> arrival_read{0};
    FastExactDecoder::Stats second_stats;
    std::exception_ptr background_error;
    std::thread worker;
    uint64_t sequence = 0;
    std::exception_ptr error;
    int cpu;
    Command command = Command::reset;

    template <class Factory>
    CssEngine(const Graph& g, int worker_cpu, Factory make) : original(g), cpu(worker_cpu) {
        if (auto* v = std::getenv("FAST_EXACT_PROJECT_CSS"); v && std::stoi(v))
            projected = std::make_unique<CssPartition>(g, false);
        if (auto* v = std::getenv("FAST_EXACT_CSS_PARALLEL_INPUT")) parallel_input = std::stoi(v) != 0;
        if (auto* v = std::getenv("FAST_EXACT_CSS_VECTOR_INPUT"))
            vector_threshold = std::clamp(std::stoi(v), 0, 16);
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
        if constexpr (requires(Decoder& d) { d.poll(); }) {
            if (auto* v = std::getenv("FAST_EXACT_CSS_AUTOPOLL"); v && std::stoi(v)) {
                autopoll = true;
                size_t frames = (g.rounds + g.distance - 1) / g.distance;
                second_frames.resize(frames);
                second_times.resize(frames);
                if (auto* q = std::getenv("FAST_EXACT_CSS_QUEUE"))
                    arrivals.resize(std::clamp(std::stoi(q), 0, 128));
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
        if (command == Command::push) {
            if (parallel_input) {
                if (part)
                    route<2>(incoming, next_time, stop_time, final);
                else
                    route<1>(incoming, next_time, stop_time, final);
            }
            auto data = std::span(inputs[part]).first(input_count[part]);
            if constexpr (requires { decoder.submit(data, final); })
                decoder.submit(data, final);
            else
                decoder.push(data, final);
            return;
        }
        if (command == Command::inspect) {
            if (part) second_stats = decoder.stats();
            return;
        }
        if (command == Command::reset) {
            decoder.reset();
            return;
        }
        if constexpr (requires { decoder.finish(); }) {
            if (command == Command::trace)
                decoder.trace_frames(tracing);
            else if (command == Command::poll)
                decoder.poll();
            else
                decoder.finish();
        } else
            decoder.release_shot();
    }
    // The second coordinator is the sole writer of these fixed-size buffers.
    // Each frame becomes readable by the caller after a release publication.
    void publish_second() {
        if constexpr (requires(Decoder& d) { d.ready(); }) {
            size_t have = second_published.load(std::memory_order_relaxed), ready = second->ready();
            if (have == ready) return;
            for (size_t i = have; i < ready; ++i) {
                second_frames.at(i) = second->frame(i);
            }
            if (tracing) {
                // Public CSS frames use this snapshot's release time. A
                // second-sector decoder may have completed a prefix earlier
                // while the coordinator was still handling another command.
                int64_t stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
                std::fill(second_times.begin() + have, second_times.begin() + ready, stamp);
            }
            second_published.store(ready, std::memory_order_release);
        }
    }
    bool consume_arrival() {
        if constexpr (requires(Decoder& d, std::span<const uint32_t> s) { d.submit(s, false); }) {
            if (arrivals.empty()) return false;
            uint64_t seq = arrival_read.load(std::memory_order_relaxed);
            if (seq == arrival_write.load(std::memory_order_acquire)) return false;
            const auto& item = arrivals[seq % arrivals.size()];
            if (!background_error) try {
                    std::span<const uint32_t> data(item.ids.data(), item.count);
                    if (parallel_input) {
                        route<2>(data, item.start, item.stop, item.final);
                        data = std::span(inputs[1]).first(input_count[1]);
                    }
                    second->submit(data, item.final);
                    ++second_submitted;
                    second->poll();
                    publish_second();
                } catch (...) {
                    background_error = std::current_exception();
                }
            arrival_read.store(seq + 1, std::memory_order_release);
            return true;
        }
        return false;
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
            while ((seen = request.load(std::memory_order_acquire)) == 0) {
                if (consume_arrival()) continue;
                if constexpr (requires(Decoder& d) { d.poll(); }) {
                    if (autopoll && !background_error &&
                        second_published.load(std::memory_order_relaxed) < second_submitted) {
                        try {
                            second->poll();
                            publish_second();
                        } catch (...) {
                            background_error = std::current_exception();
                        }
                    } else
                        relax();
                } else
                    relax();
            }
            if (quit) return;
            while (consume_arrival()) {
            }
            try {
                if (autopoll && command == Command::reset) {
                    background_error = {};
                    second_submitted = 0;
                    second_published.store(0, std::memory_order_release);
                }
                if (background_error) std::rethrow_exception(background_error);
                invoke(*second, 1);
                if (autopoll) {
                    if (command == Command::push) ++second_submitted;
                    publish_second();
                }
            } catch (...) {
                error = std::current_exception();
            }
            completed.store(seen, std::memory_order_release);
            while (request.load(std::memory_order_acquire) == seen)
                relax();
        }
    }
    template <unsigned Parts>
    void route(std::span<const uint32_t> incoming, int next_time, int stop_time, bool final) {
        std::array<size_t, 2> written{};
        for (int c = 0; c < 2; ++c)
            if ((Parts & (1u << c)) && inputs[c].size() < incoming.size()) inputs[c].resize(incoming.size());
        uint32_t lower = original.offset(next_time), upper = original.offset(stop_time + int(final));
        int t = next_time;
        uint32_t lo = lower, hi = original.offset(t + 1);
        const int32_t* table = nullptr;
        std::array<int, 2> base{};
        auto prepare = [&] {
            lo = original.offset(t);
            hi = original.offset(t + 1);
            table = routing[original.layer_type(t)].local.data();
            if (projected) {
                if constexpr (Parts & 1) base[0] = projected->component(0).offset(t);
                if constexpr (Parts & 2) base[1] = projected->component(1).offset(t);
            }
        };
        prepare();
        size_t i = 0;
        while (i < incoming.size()) {
            uint32_t u = incoming[i];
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
#if defined(__AVX512F__)
            if (vector_threshold && incoming.size() - i >= 16) {
                __m512i ids = _mm512_loadu_si512(incoming.data() + i), start = _mm512_set1_epi32(lo);
                uint16_t mask = _mm512_cmp_epu32_mask(ids, start, _MM_CMPINT_NLT) &
                                _mm512_cmp_epu32_mask(ids, _mm512_set1_epi32(hi), _MM_CMPINT_LT);
                int run = std::countr_one(mask);
                if (run >= vector_threshold) {
                    __mmask16 avail = uint16_t((uint32_t{1} << run) - 1);
                    auto keys = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), avail,
                                                            _mm512_sub_epi32(ids, start), table, 4);
                    auto neg = _mm512_cmplt_epi32_mask(keys, _mm512_setzero_si512());
                    auto rank = _mm512_xor_si512(keys, _mm512_srai_epi32(keys, 31));
                    if constexpr (Parts & 1) {
                        __mmask16 take = avail & ~neg;
                        auto v = projected ? _mm512_add_epi32(rank, _mm512_set1_epi32(base[0])) : ids;
                        _mm512_mask_compressstoreu_epi32(inputs[0].data() + written[0], take, v);
                        written[0] += std::popcount(uint16_t(take));
                    }
                    if constexpr (Parts & 2) {
                        __mmask16 take = avail & neg;
                        auto v = projected ? _mm512_add_epi32(rank, _mm512_set1_epi32(base[1])) : ids;
                        _mm512_mask_compressstoreu_epi32(inputs[1].data() + written[1], take, v);
                        written[1] += std::popcount(uint16_t(take));
                    }
                    i += run;
                    continue;
                }
            }
#endif
            int a = table[u - lo], c = a < 0;
            if (Parts & (1u << c)) inputs[c][written[c]++] = projected ? uint32_t(base[c] + (c ? ~a : a)) : u;
            ++i;
        }
        if constexpr (Parts & 1) input_count[0] = written[0];
        if constexpr (Parts & 2) input_count[1] = written[1];
    }
    void push(std::span<const uint32_t> events, bool last) {
        stop_time = std::min(original.rounds, next_time + original.distance);
        if (last != (stop_time == original.rounds) || next_time >= original.rounds)
            throw std::invalid_argument("CSS arrival final flag");
        final = last;
        incoming = events;
        if (!parallel_input) route<3>(events, next_time, stop_time, last);
        if constexpr (requires(Decoder& d) { d.submit(events, last); }) {
            if (!arrivals.empty()) {
                uint64_t seq = arrival_write.load(std::memory_order_relaxed);
                while (seq - arrival_read.load(std::memory_order_acquire) >= arrivals.size())
                    relax();
                auto& item = arrivals[seq % arrivals.size()];
                item.start = next_time;
                item.stop = stop_time;
                item.final = last;
                if (parallel_input) {
                    item.ids.assign(events.begin(), events.end());
                    item.count = events.size();
                } else {
                    item.count = input_count[1];
                    item.ids.swap(inputs[1]);
                }
                arrival_write.store(seq + 1, std::memory_order_release);
                if (parallel_input) route<1>(events, next_time, stop_time, last);
                first->submit(std::span(inputs[0]).first(input_count[0]), last);
                next_time = stop_time;
                incoming = {};
                return;
            }
        }
        // Synchronization keeps the caller's borrowed input span alive until
        // both coordinators have copied their CSS sector into the leaf queues.
        execute(Command::push);
        next_time = stop_time;
        incoming = {};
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
    if (p_->autopoll)
        p_->first->poll();
    else
        p_->execute(Command::poll);
}
void CssPipelinedExactDecoder::idle_until(int64_t deadline) {
    if (p_->autopoll)
        p_->first->idle_until(deadline);
    else
        poll();
}
void CssPipelinedExactDecoder::finish() {
    p_->execute(Command::finish);
}
void CssPipelinedExactDecoder::trace_frames(bool enabled) {
    // Tracing can change only between shots. The preceding finish ensures
    // that neither coordinator can publish another frame from the prior shot.
    p_->tracing = enabled;
    p_->execute(Command::trace);
}
int64_t CssPipelinedExactDecoder::frame_time_ns(size_t k) const {
    if (p_->autopoll) {
        if (k >= ready() || !p_->tracing) throw std::out_of_range("Unavailable CSS publication time");
        return std::max(p_->first->frame_time_ns(k), p_->second_times[k]);
    }
    return std::max(p_->first->frame_time_ns(k), p_->second->frame_time_ns(k));
}
PipelinedExactDecoder::Frame CssPipelinedExactDecoder::frame(size_t k) const {
    if (k >= ready()) throw std::out_of_range("Unpublished CSS prefix");
    auto a = p_->first->frame(k), b = p_->autopoll ? p_->second_frames[k] : p_->second->frame(k);
    return {a.first ^ b.first, a.second + b.second};
}
size_t CssPipelinedExactDecoder::ready() const {
    return std::min(p_->first->ready(), p_->autopoll ? p_->second_published.load(std::memory_order_acquire)
                                                     : p_->second->ready());
}
int CssPipelinedExactDecoder::prediction() const {
    size_t n = ready();
    return n ? frame(n - 1).first : 0;
}
int64_t CssPipelinedExactDecoder::weight() const {
    size_t n = ready();
    return n ? frame(n - 1).second : 0;
}
FastExactDecoder::Stats CssPipelinedExactDecoder::stats() const {
    if (!p_->autopoll) return combine(p_->first->stats(), p_->second->stats());
    p_->execute(Command::inspect);
    return combine(p_->first->stats(), p_->second_stats);
}
} // namespace sbb
