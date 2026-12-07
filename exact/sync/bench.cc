#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <sys/resource.h>
#include <vector>
#include "graph.h"
#include "full.h"
#include "exact.h"
#include "window.h"
#include "css_parallel.h"
#include "tuning/arrival_replay.h"
#include "tuning/worker_cpus.h"
#ifdef SBB_LAZY_FLOODER
#include "tuning/lazy/parallel_native.h"
#endif
#ifdef SBB_OPTIMIZED
#include "certified_exact.h"
#include "fast_window.h"
#include "fast_exact.h"
#include "tuning/worker_cpus.h"
#endif

using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
using Events = std::vector<uint32_t>;
namespace fs = std::filesystem;
int replay_arrival_ns = -1;
sbb::FusionCadence requested_cadence;
#ifdef SBB_OPTIMIZED
class BudgetedWindow : private sbb::timing::CpuBudget, public sbb::FastWindowDecoder {
public:
    explicit BudgetedWindow(const sbb::Graph& g):CpuBudget(2),FastWindowDecoder(g,workers()){}
};
#endif
#ifdef SBB_LAZY_FLOODER
class BudgetedNativeFusion : private sbb::timing::CpuBudget, public sbb::ParallelNativeFusion {
public:
    explicit BudgetedNativeFusion(const sbb::Graph& g):CpuBudget(2),ParallelNativeFusion(g,workers()){}
};
template<class Solver>
class ScheduledDecoder : public Solver {
public:
    explicit ScheduledDecoder(const sbb::Graph& g):Solver(g,requested_cadence){}
};
using ScheduledWarmDecoder=ScheduledDecoder<sbb::CreditExactDecoder>;
using ScheduledRecycleDecoder=ScheduledDecoder<sbb::RecycleExactDecoder>;
#endif

struct Measurement {
    uint64_t prediction = 0;
    int64_t weight = 0;
    bool flagged = false;
    size_t reopened = 0;
    int repair_blocks = 0;
    std::vector<int64_t> service;
    int64_t elapsed = 0, tail = 0, backlog = 0, release = 0;
};

template<class Decoder>
Measurement stream(Decoder& decoder, const sbb::Graph& g, const Events& shot) {
    Measurement result;
    result.service.reserve((g.rounds + g.distance - 1) / g.distance);
    auto begin = Clock::now(), previous = begin;
    decoder.reset();
    size_t sent = 0;
    int64_t finish = 0;
    for (int start=0,b=0;start<g.rounds;++b) {
        int stop;
        if constexpr (requires {decoder.block_ends();}) stop=decoder.block_ends()[b];
        else stop=std::min(start+g.distance,g.rounds);
        start=stop;
        bool final = stop == g.rounds;
        size_t end = std::lower_bound(shot.begin() + sent, shot.end(),
                                      uint32_t(g.offset(stop + int(final)))) - shot.begin();
        decoder.push(std::span<const uint32_t>(shot).subspan(sent, end-sent), final);
        sent = end;
        if (final) {
            result.prediction = decoder.prediction();
            result.weight = decoder.weight();
            if constexpr (requires { decoder.reopened_regions(); }) {
                result.reopened = decoder.reopened_regions();
                result.repair_blocks = decoder.max_repair_blocks();
            }
            if constexpr (requires { decoder.flagged(); })
                result.flagged = decoder.flagged();
        }
        auto now = Clock::now();
        auto dt = std::chrono::duration_cast<Ns>(now - previous).count();
        result.service.push_back(dt);
        int64_t arrival = int64_t(stop) * 1000;
        result.backlog = std::max(result.backlog, finish - arrival);
        finish = std::max(finish, arrival) + dt;
        previous = now;
    }
    result.elapsed = std::chrono::duration_cast<Ns>(previous - begin).count();
    result.tail = finish - int64_t(g.rounds)*1000;
    if constexpr (requires { decoder.release_shot(); }) {
        const auto release_start = Clock::now();
        decoder.release_shot();
        result.release = std::chrono::duration_cast<Ns>(Clock::now() - release_start).count();
    }
    return result;
}

template<class Decoder>
Measurement measure(Decoder& decoder, const sbb::Graph& g, const Events& shot) {
    if constexpr (requires { decoder.decode(shot); }) {
        Measurement r;
        auto t = Clock::now();
        auto [obs, weight] = decoder.decode(shot);
        r.elapsed = std::chrono::duration_cast<Ns>(Clock::now()-t).count();
        r.service.push_back(r.elapsed);
        r.prediction = obs;
        r.weight = weight;
        r.tail = r.elapsed;
        return r;
    } else {
        return stream(decoder,g,shot);
    }
}

template<class Decoder>
void run(const sbb::Graph& g, const fs::path& data, int limit) {
    auto begin = Clock::now();
    Decoder decoder(g);
    std::cerr << "decoder_setup_s=" << std::chrono::duration<double>(Clock::now()-begin).count() << "\n";
    std::ifstream f(data / "shots.bin", std::ios::binary);
    if (!f) throw std::runtime_error("cannot open shots.bin");
    auto read_shot = [&](Events& shot) {
        if (f.peek()==EOF) return false;
        uint32_t n=0;
        f.read(reinterpret_cast<char*>(&n), sizeof(n));
        if (!f || n > uint32_t(g.offset(g.rounds+1))) throw std::runtime_error("invalid shot size");
        shot.resize(n);
        f.read(reinterpret_cast<char*>(shot.data()), sizeof(uint32_t)*n);
        if (!f || !std::is_sorted(shot.begin(),shot.end()) ||
            (!shot.empty() && shot.back() >= uint32_t(g.offset(g.rounds+1))) ||
            std::adjacent_find(shot.begin(),shot.end()) != shot.end())
            throw std::runtime_error("invalid sparse shot");
        return true;
    };
    if (replay_arrival_ns >= 0) {
        if constexpr (!requires(Events e) {decoder.decode(e);}) {
            sbb::timing::replay(decoder,g,limit,read_shot,replay_arrival_ns);
            return;
        } else throw std::invalid_argument("Paced mode expects a streaming decoder");
    }
    std::cout << "shot,events,pred,weight,flag,ns,services,block_p99_ns,block_p999_ns,last_ns,tail_ns,max_queue_ns,rss_kib,reopened,repair_blocks";
    if constexpr (requires { decoder.release_shot(); }) std::cout << ",release_ns";
    std::cout << ",cpu_ns,voluntary_switches,involuntary_switches\n";
    for (int i = 0; i < limit; i++) {
        Events shot;
        if (!read_shot(shot)) break;
        const auto n=shot.size();
        if (!i) measure(decoder,g,shot);
        rusage baseline{},usage{};
        getrusage(RUSAGE_SELF,&baseline);
        auto r = measure(decoder,g,shot);
        getrusage(RUSAGE_SELF,&usage);
        auto last = r.service.back();
        std::sort(r.service.begin(),r.service.end());
        size_t m = r.service.size();
        const auto cpu_ns=[](const rusage& x) {
            return int64_t(x.ru_utime.tv_sec+x.ru_stime.tv_sec)*1000000000+
                int64_t(x.ru_utime.tv_usec+x.ru_stime.tv_usec)*1000;
        };
        std::cout << i << ',' << n << ',' << r.prediction << ',' << r.weight << ','
                  << r.flagged << ',' << r.elapsed << ',' << m << ','
                  << r.service[(m*99+99)/100-1] << ',' << r.service[(m*999+999)/1000-1]
                  << ',' << last << ',' << r.tail << ',' << r.backlog << ',' << usage.ru_maxrss << ',' << r.reopened << ',' << r.repair_blocks;
        if constexpr (requires { decoder.release_shot(); }) std::cout << ',' << r.release;
        std::cout << ',' << cpu_ns(usage)-cpu_ns(baseline) << ',' << usage.ru_nvcsw-baseline.ru_nvcsw
                  << ',' << usage.ru_nivcsw-baseline.ru_nivcsw << std::endl;
    }
    if constexpr (requires {decoder.print_profile(std::cerr);}) decoder.print_profile(std::cerr);
}

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 5) throw std::runtime_error("usage: stream_bench METHOD DATA_DIR [SHOTS] [--paced|--unpaced]");
    if (argc==5) {
        const std::string mode=argv[4];
        if(mode!="--paced" && mode!="--unpaced") throw std::invalid_argument("expected --paced or --unpaced");
        replay_arrival_ns=mode=="--paced" ? 1000 : 0;
    }
    fs::path data = argv[2];
    sbb::Graph graph((data/"graph.bin").string());
    std::string method = argv[1];
    // scheduled-exact/15/6,3,1 describes a 15-round bulk and terminal
    // chunks of 6, 3, and 1 rounds. All deadlines use these actual lengths.
    if (const auto slash=method.find('/');slash!=std::string::npos) {
        std::string options=method.substr(slash+1);
        method.resize(slash);
        if (method!="scheduled-exact" && method!="css-scheduled-exact" && method!="recycle-exact" && method!="css-recycle-exact" && method!="routed-exact" && method!="broadcast-exact" && method!="epoch-exact" && method!="css-epoch-exact" && method!="broadcast-epoch-exact")
            throw std::invalid_argument("Choose a native fusion method with a configurable cadence");
        size_t pos=options.find('/');
        requested_cadence.bulk=std::stoi(options.substr(0,pos));
        if (pos!=std::string::npos) {
            auto tail=options.substr(pos+1);
            for (size_t at=0;at<tail.size();) {
                auto comma=tail.find(',',at);
                requested_cadence.tail.push_back(std::stoi(tail.substr(at,comma-at)));
                if (comma==std::string::npos) break;
                at=comma+1;
            }
        }
    }
    int limit = argc >= 4 ? std::stoi(argv[3]) : INT32_MAX;
    if (method == "full") run<sbb::FullDecoder>(graph,data,limit);
    else if (method == "window") run<sbb::WindowDecoder>(graph,data,limit);
    else if (method == "exact") run<sbb::ExactDecoder>(graph,data,limit);
    else if (method == "exact-incremental") run<sbb::IncrementalExactDecoder>(graph,data,limit);
    else if (method == "css-window") run<sbb::CssParallelDecoder<sbb::WindowDecoder>>(graph,data,limit);
    else if (method == "css-exact") run<sbb::CssParallelDecoder<sbb::IncrementalExactDecoder>>(graph,data,limit);
#ifdef SBB_OPTIMIZED
    else if (method == "dual-exact") run<sbb::FastExactDecoder>(graph,data,limit);
    else if (method == "css-dual-exact") run<sbb::CssParallelDecoder<sbb::FastExactDecoder>>(graph,data,limit);
    else if (method == "parallel-window") run<BudgetedWindow>(graph,data,limit);
    else if (method == "metric-exact") run<sbb::MetricPrefixCertifiedDecoder>(graph,data,limit);
    else if (method == "css-metric-exact") run<sbb::CssParallelDecoder<sbb::MetricPrefixCertifiedDecoder>>(graph,data,limit);
    else if (method == "prefix-exact") run<sbb::PrefixCertifiedDecoder>(graph,data,limit);
    else if (method == "css-prefix-exact") run<sbb::CssParallelDecoder<sbb::PrefixCertifiedDecoder>>(graph,data,limit);
    else if (method == "fast-window") run<sbb::FastWindowDecoder>(graph,data,limit);
    else if (method == "css-fast-window") run<sbb::CssParallelDecoder<sbb::FastWindowDecoder>>(graph,data,limit);
#endif
#ifdef SBB_LAZY_FLOODER
    else if (method == "parallel-native-exact") run<BudgetedNativeFusion>(graph,data,limit);
#ifdef SBB_EPOCH_REGION_STORAGE
    else if (method == "epoch-exact") run<ScheduledDecoder<sbb::EpochExactDecoder>>(graph,data,limit);
    else if (method == "css-epoch-exact") run<sbb::CssParallelDecoder<ScheduledDecoder<sbb::EpochExactDecoder>>>(graph,data,limit);
    else if (method == "broadcast-epoch-exact") run<sbb::CssParallelDecoder<ScheduledDecoder<sbb::EpochExactDecoder>,sbb::CssRouting::worker_blocks>>(graph,data,limit);
#endif
    else if (method == "routed-exact") run<sbb::CssParallelDecoder<ScheduledRecycleDecoder,sbb::CssRouting::shared_blocks>>(graph,data,limit);
    else if (method == "broadcast-exact") run<sbb::CssParallelDecoder<ScheduledRecycleDecoder,sbb::CssRouting::worker_blocks>>(graph,data,limit);
    else if (method == "recycle-exact") run<ScheduledRecycleDecoder>(graph,data,limit);
    else if (method == "css-recycle-exact") run<sbb::CssParallelDecoder<ScheduledRecycleDecoder>>(graph,data,limit);
    else if (method == "word-exact") run<sbb::WordExactDecoder>(graph,data,limit);
    else if (method == "css-word-exact") run<sbb::CssParallelDecoder<sbb::WordExactDecoder>>(graph,data,limit);
    else if (method == "vector-exact") run<sbb::VectorExactDecoder>(graph,data,limit);
    else if (method == "css-vector-exact") run<sbb::CssParallelDecoder<sbb::VectorExactDecoder>>(graph,data,limit);
    else if (method == "stencil-exact") run<sbb::StencilExactDecoder>(graph,data,limit);
    else if (method == "css-stencil-exact") run<sbb::CssParallelDecoder<sbb::StencilExactDecoder>>(graph,data,limit);
    else if (method == "scheduled-exact") run<ScheduledWarmDecoder>(graph,data,limit);
    else if (method == "css-scheduled-exact") run<sbb::CssParallelDecoder<ScheduledWarmDecoder>>(graph,data,limit);
    else if (method == "credit-exact") run<sbb::CreditExactDecoder>(graph,data,limit);
    else if (method == "css-credit-exact") run<sbb::CssParallelDecoder<sbb::CreditExactDecoder>>(graph,data,limit);
    else if (method == "sparse-exact") run<sbb::SparseStateExactDecoder>(graph,data,limit);
    else if (method == "css-sparse-exact") run<sbb::CssParallelDecoder<sbb::SparseStateExactDecoder>>(graph,data,limit);
    else if (method == "periodic-exact") run<sbb::PeriodicExactDecoder>(graph,data,limit);
    else if (method == "css-periodic-exact") run<sbb::CssParallelDecoder<sbb::PeriodicExactDecoder>>(graph,data,limit);
    else if (method == "indexed-exact") run<sbb::IndexedExactDecoder>(graph,data,limit);
    else if (method == "css-indexed-exact") run<sbb::CssParallelDecoder<sbb::IndexedExactDecoder>>(graph,data,limit);
    else if (method == "two-hop-exact") run<sbb::TwoHopExactDecoder>(graph,data,limit);
    else if (method == "css-two-hop-exact") run<sbb::CssParallelDecoder<sbb::TwoHopExactDecoder>>(graph,data,limit);
    else if (method == "tight-exact") run<sbb::TightSeamExactDecoder>(graph,data,limit);
    else if (method == "css-tight-exact") run<sbb::CssParallelDecoder<sbb::TightSeamExactDecoder>>(graph,data,limit);
    else if (method == "flat-exact") run<sbb::FlatLeafExactDecoder>(graph,data,limit);
    else if (method == "css-flat-exact") run<sbb::CssParallelDecoder<sbb::FlatLeafExactDecoder>>(graph,data,limit);
    else if (method == "leaf-exact") run<sbb::LocalLeafExactDecoder>(graph,data,limit);
    else if (method == "css-leaf-exact") run<sbb::CssParallelDecoder<sbb::LocalLeafExactDecoder>>(graph,data,limit);
    else if (method == "compact-exact") run<sbb::CompactExactDecoder>(graph,data,limit);
    else if (method == "css-compact-exact") run<sbb::CssParallelDecoder<sbb::CompactExactDecoder>>(graph,data,limit);
    else if (method == "lazy-exact") run<sbb::LazySeamExactDecoder>(graph,data,limit);
    else if (method == "css-lazy-exact") run<sbb::CssParallelDecoder<sbb::LazySeamExactDecoder>>(graph,data,limit);
#endif
    else throw std::runtime_error("unknown method " + method);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
