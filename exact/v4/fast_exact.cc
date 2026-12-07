#include "fast_exact.h"
#include "fast_exact_pipeline.h"
#ifdef FAST_EXACT_TERMINAL_RETIRE
#include "fast_exact_terminal.h"
#include "fast_exact_exchange.h"
#endif
#include <atomic>
#include <thread>
#include <exception>
#include <pthread.h>
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "beyond_blossom/unstructured/matcher/mwpm.h"
#ifdef FAST_EXACT_IMPLICIT_REPAIR
#ifdef FAST_EXACT_PAGED_REPAIR
#include "fast_exact_repair_hook.h"
#else
#include "tuning/lazy/cut_hook.h"
#endif
#endif
#ifdef FAST_EXACT_STRUCTURED_LEAVES
#include "beyond_blossom/structured/driver/mwpm_decoding.h"
#endif

namespace sbb {
namespace bb = beyond_blossom;
namespace {
#ifdef FAST_EXACT_TIMERS
using Timer=std::chrono::steady_clock;
#define START_CLOCK(x) auto x=Timer::now()
#define CHARGE(x,field) counts.field+=std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now()-x).count()
#else
#define START_CLOCK(x)
#define CHARGE(x,field)
#endif
constexpr int inf = INT32_MAX;
constexpr uint64_t left_tag = uint64_t{1} << 62, right_tag = uint64_t{1} << 63;
struct Arc { int delta, w, obs; };
struct Shape {
    std::vector<Arc> arcs;
    int boundary = inf, boundary_obs = 0, cap = inf, right = inf;
};
struct Cell { uint32_t id; int radius; };
struct Cert {
    std::vector<Cell> cells;
    bb::MatchingResult result;
    bool left = false, right = false;
    void clear() { cells.clear(); result = {}; left = right = false; }
};

// A direct certificate fits in one value record. Its two detector IDs
// replace the variable-pool offsets and its first radius replaces cell_count.
// The second radius is the tight matched weight minus the first radius.
struct Part {
#ifdef FAST_EXACT_COMPACT_PART
    // Graph IDs, counts and radii all fit positive signed int32 by the input
    // representation. Every extracted primal weight is nonnegative.
    uint32_t seed_at:31=0,independent:1=0;
    uint32_t seed_count:31=0,direct:1=0;
    uint32_t cell_at:31=0,left:1=0;
    uint32_t cell_count:31=0,right:1=0;
    uint64_t weight:63=0,obs:1=0;
#else
    uint32_t seed_at=0,seed_count=0,cell_at=0,cell_count=0;
    int64_t weight=0;
    bool obs=false,left=false,right=false,independent=false,direct=false;
#endif
    Part()=default;
    Part(size_t first_seed,size_t num_seeds,size_t first_cell,size_t num_cells,
         bb::MatchingResult score,bool l,bool r,bool independent_)
        :seed_at(uint32_t(first_seed)),seed_count(uint32_t(num_seeds)),
         cell_at(uint32_t(first_cell)),cell_count(uint32_t(num_cells)),
         weight(score.weight),obs(score.obs_mask&1),left(l),right(r),independent(independent_) {}
    bb::MatchingResult score()const{return {uint64_t(obs),int64_t(weight)};}
};
#ifdef FAST_EXACT_COMPACT_PART
static_assert(sizeof(Part)==24);
#else
static_assert(sizeof(Part)==32);
#endif
struct Batch {
    std::vector<Part> parts;
    std::vector<uint32_t> seeds;
    std::vector<Cell> cells;
    // Occupied vertices of leaf certificates withheld from the coordinator.
    std::vector<uint64_t> sleeping_bits,awakened_bits;
    std::vector<uint32_t> word_start,sleeping_owner;
    uint32_t sleeping_lo=0;
    void clear() {
        parts.clear();seeds.clear();cells.clear();sleeping_bits.clear();
        awakened_bits.clear();word_start.clear();sleeping_owner.clear();
    }
    uint32_t seed(const Part& p,uint32_t i)const{
        return p.direct?(i?p.cell_at:p.seed_at):seeds[p.seed_at+i];
    }
    uint32_t ncells(const Part& p)const{return p.direct?p.seed_count:p.cell_count;}
    Cell cell(const Part& p,uint32_t i)const{
        if(!p.direct)return cells[p.cell_at+i];
        return i?Cell{p.cell_at,int(p.weight-p.cell_count)}:Cell{p.seed_at,int(p.cell_count)};
    }
    template<class F>void visit_cells(size_t first,F fn)const{
        for(size_t i=first;i<parts.size();++i) {
            const auto& p=parts[i];
            for(uint32_t j=0;j<ncells(p);++j)fn(cell(p,j));
        }
    }
    size_t sleeping_rank(uint32_t relative)const {
        size_t word=relative>>6;
        auto mask=(uint64_t{1}<<(relative&63))-1;
        return word_start[word]+std::popcount(sleeping_bits[word]&mask);
    }
    void build_sleeping_index(size_t active) {
        word_start.resize(sleeping_bits.size());size_t sum=0;
        for(size_t i=0;i<word_start.size();++i) {
            word_start[i]=sum;sum+=std::popcount(sleeping_bits[i]);
        }
        sleeping_owner.resize(sum);awakened_bits.assign((parts.size()-active+63)/64,0);
        for(size_t i=active;i<parts.size();++i) {
            const auto& p=parts[i];
            for(uint32_t j=0;j<ncells(p);++j)
                sleeping_owner[sleeping_rank(cell(p,j).id-sleeping_lo)]=i-active;
        }
    }
    void prepare_sleeping(size_t active,uint32_t lo,uint32_t hi,int mode) {
        if(!mode || active==parts.size())return;
        sleeping_lo=lo;sleeping_bits.assign((size_t(hi-lo)+63)/64,0);
        visit_cells(active,[&](Cell x) {
            uint32_t u=x.id-lo;sleeping_bits[u>>6]|=uint64_t{1}<<(u&63);
        });
        if(mode==3)build_sleeping_index(active);
    }
};

#include "fast_exact_event_audit.inc"

#ifdef FAST_EXACT_STRUCTURED_LEAVES
struct LocalArc {
    int delta,weight;uint8_t slot,flags;
    auto operator<=>(const LocalArc&) const=default;
};
struct LocalShape {
    int cap=INT32_MAX,boundary=INT32_MAX,slot=0;uint8_t boundary_flags=0;
    std::vector<LocalArc> arcs;
    std::array<int32_t,16> offsets{};
    auto operator<=>(const LocalShape&) const=default;
};
struct LeafAddress {uint32_t component:1,rank:31;uint32_t cell=0;};
struct LeafGeometry {
    bool ready=false;
    std::vector<LeafAddress> addresses;
    std::array<std::vector<uint32_t>,2> original,shapes;
    std::vector<LocalShape> catalog;
};
#endif

struct LeafBinding {
#ifdef FAST_EXACT_STRUCTURED_LEAVES
    std::map<std::vector<int>,std::weak_ptr<LeafGeometry>> leaf_geometries;
    std::shared_ptr<LeafGeometry> geometry(const Graph& g,int a,int b,int css,int axis) {
        auto* flag=std::getenv("FAST_EXACT_SHARE_LEAF_GEOMETRY");
        if(!flag || !std::atoi(flag))return std::make_shared<LeafGeometry>();
        std::vector<int> key{css,axis,a?g.layer_type(a-1):-1,b<=g.rounds?g.layer_type(b):-1};
        for(int t=a;t<b;++t)key.push_back(g.layer_type(t));
        auto& at=leaf_geometries[key];
        if(auto live=at.lock())return live;
        auto fresh=std::make_shared<LeafGeometry>();at=fresh;return fresh;
    }
#endif
#ifdef FAST_EXACT_SHARED_GRID
    using Grid=bb::structured::OneHopPredecoder::Grid;
    struct Immutable {
        decltype(Grid::present) present;
        decltype(Grid::boundary_mask) boundary;
        decltype(Grid::kinds) kinds;
        decltype(Grid::weights) weights;
        decltype(Grid::observables) obs;
        decltype(Grid::cell_node_indices) indices;
#ifdef SBB_SHARED_DICTIONARY
        decltype(Grid::minimum_edge) minimum;
#endif
    };
    std::map<std::vector<int>,Immutable> cache;
    void share(const Graph& graph,int a,int b,int c,bb::structured::Mwpm& solver,int spatial_axis=0) {
        bool share=true;
        if(auto* opt=std::getenv("FAST_EXACT_SHARE_TOPOLOGY"))share=std::atoi(opt)!=0;
        auto& all=solver.flooder.graph.grid->components;
        for(size_t j=0;j<all.size();++j) {
            auto& g=*all[j];
            std::vector<int> key{spatial_axis,c,int(j),a?graph.layer_type(a-1):-1};
            for(int i=a;i<b;++i)key.push_back(graph.layer_type(i));
            auto [it,fresh]=cache.try_emplace(key);
            auto& x=it->second;
#ifdef SBB_SHARED_DICTIONARY
            if(fresh || !share) {
                bool mincache=true,dict=true;
                if(auto* v=std::getenv("FAST_EXACT_MIN_CACHE"))mincache=std::atoi(v)!=0;
                if(auto* v=std::getenv("FAST_EXACT_DICTIONARY"))dict=std::atoi(v)!=0;
                if(mincache) {
                    g.minimum_edge.resize(g.present.size(),UINT32_MAX);
                    for(size_t u=0;u<g.present.size();++u) {
                        for(auto bits=g.present[u];bits;bits&=bits-1)
                            g.minimum_edge[u]=std::min(g.minimum_edge[u],g.weights[u][std::countr_zero(bits)]);
                    }
                }
                if(dict) {
                    using Key=std::pair<decltype(g.weights[0].values),std::remove_cvref_t<decltype(g.observables[0])>>;
                    std::map<Key,uint32_t> dictionary;
                    std::vector<uint32_t> representatives;
                    auto ids=std::make_shared<std::vector<uint32_t>>(g.weights.size());
                    for(size_t u=0;u<g.weights.size();++u) {
                        auto [at,added]=dictionary.try_emplace({g.weights[u].values,g.observables[u]},dictionary.size());
                        if(added)representatives.push_back(u);
                        (*ids)[u]=at->second;
                    }
                    g.weights.compact(representatives,ids);g.observables.compact(representatives,ids);
                }
            }
#endif
            if(!share)continue;
            auto bind=[&](auto& left,auto& right) {
                if(fresh)left.share_from(right);
                else right.share_from(left);
            };
            bind(x.present,g.present);bind(x.boundary,g.boundary_mask);bind(x.kinds,g.kinds);
            bind(x.weights,g.weights);bind(x.obs,g.observables);bind(x.indices,g.cell_node_indices);
#ifdef SBB_SHARED_DICTIONARY
            bind(x.minimum,g.minimum_edge);
#endif
        }
    }
#endif
};

// BB solves a proposed component and yields both a T-join and a dual witness.
// If the primal uses an artificial cut within arrived data, the caller expands
// the pad until it obtains an actual correction for the current prefix.
class Plan {
    bb::Mwpm mwpm_;
    std::vector<uint64_t> ids_,residual_,marked_;
    FastExactDecoder::Stats& counts;
    std::vector<uint8_t> near_root_;

    // Peel only provisional tight singleton matches. The bound imported by
    // BB never extends these duals past an incident edge. Recheck their
    // compatibility with all residual components after the ordinary solve.
    void peel(int lo, Cert& cert, Batch& batch) {
        auto& pre=mwpm_.predecoder;
        auto* ns=mwpm_.flooder.graph.nodes.data();
        if (pre.skipped) return;
        auto mark=[&](uint64_t id) {
            if (!near_root_[id]) {near_root_[id]=1;marked_.push_back(id);}
        };
        near_root_.resize(mwpm_.flooder.graph.nodes.size(),0);
        for (const auto& s:pre.seeds) if (s.mate==bb::OneHopPredecoder::UNMATCHED) {
            for (auto* v:s.node->neighbors) if (v) mark(v-ns);
        }
        residual_.clear();
        for (size_t i=0;i<pre.seeds.size();++i) {
            const auto& a=pre.seeds[i];
            auto u=uint32_t(a.node-ns);
            if (a.mate==bb::OneHopPredecoder::UNMATCHED) {residual_.push_back(u);continue;}
            bool boundary=a.mate==bb::OneHopPredecoder::BOUNDARY;
            if (!boundary && a.mate<i) continue;
            const auto& b=boundary?a:pre.seeds[a.mate];
            auto v=uint32_t(b.node-ns);
            if (near_root_[u] || near_root_[v]) {
                residual_.push_back(u);
                if (!boundary) residual_.push_back(v);
                continue;
            }
            size_t begin=batch.seeds.size();
            auto mask=a.match_observables;
            bool left=bool(mask&left_tag),right=bool(mask&right_tag);
            cert.left|=left;cert.right|=right;
            bb::MatchingResult score{mask&1,int64_t(a.radius)+(boundary?0:b.radius)};
            batch.seeds.push_back(u+lo);batch.cells.push_back({u+uint32_t(lo),int(a.radius)});
            if (!boundary) {
                batch.seeds.push_back(v+lo);batch.cells.push_back({v+uint32_t(lo),int(b.radius)});
            }
            size_t n=1+int(!boundary);
            batch.parts.push_back({begin,n,begin,n,score,left,right,false});
        }
        for (auto u:marked_) near_root_[u]=0;
        marked_.clear();
        if (batch.parts.empty()) return;
        ids_.swap(residual_);
        pre.prepare(mwpm_.flooder.graph,ids_,{});
        pre.run();
    }

public:
    Plan(const Graph& g, int a, int b,FastExactDecoder::Stats& stats,LeafBinding* =nullptr,
         std::span<const uint8_t> spatial={})
        : mwpm_(bb::GraphFlooder(bb::MatchingGraph(g.offset(b) - g.offset(a),1))),counts(stats) {
        int lo = g.offset(a), hi = g.offset(b);
        auto& ns = mwpm_.flooder.graph.nodes;
        std::vector<int> boundary(ns.size(),inf);
        std::vector<uint64_t> labels(ns.size());
        auto bound = [&](int u, int w, uint64_t mask) {
            if (w < boundary[u] || (w == boundary[u] && mask < labels[u])) {
                boundary[u] = w; labels[u] = mask;
            }
        };
        auto arc = [&](int u, int v, int w, uint64_t o) {
            ns[u].neighbors.push_back(v < 0 ? nullptr : &ns[v]);
            ns[u].neighbor_weights.push_back(w);
            ns[u].neighbor_observables.push_back(o);
        };
        for (int t = std::max(0,a-1); t < b; ++t) {
            g.for_layer(t,[&](Edge e) {
                if (e.u < lo) {
                    if (e.v >= lo) bound(e.v-lo, (e.w/2)&~1, left_tag);
                } else if (e.v >= hi) {
                    bound(e.u-lo, (e.w/2)&~1, right_tag);
                } else if (e.v < 0) {
                    bound(e.u-lo,e.w,e.obs);
                } else if(!spatial.empty() && spatial[e.u-lo]!=spatial[e.v-lo]) {
                    // Both sides see a half-price artificial boundary. On
                    // union the halves imply compatibility across this edge.
                    // A primal path ending here must be repaired in full.
                    int half=(e.w/2)&~1;
                    bound(e.u-lo,half,left_tag);bound(e.v-lo,half,left_tag);
                } else {
                    arc(e.u-lo,e.v-lo,e.w,e.obs);
                    arc(e.v-lo,e.u-lo,e.w,e.obs);
                }
            });
        }
        for (size_t i = 0; i < ns.size(); ++i) if (boundary[i] != inf) {
            auto& n = ns[i];
            n.neighbors.insert(n.neighbors.begin(),nullptr);
            n.neighbor_weights.insert(n.neighbor_weights.begin(),boundary[i]);
            n.neighbor_observables.insert(n.neighbor_observables.begin(),labels[i]);
        }
    }

    const bb::MatchingGraph& graph() const { return mwpm_.flooder.graph; }

    void solve(const std::vector<uint32_t>& seeds, int lo, Cert& c, Batch* batch=nullptr,bool trusted=false) {
        START_CLOCK(pretime);c.clear();
        auto& f = mwpm_.flooder;
        auto& ns = f.graph.nodes;
        ids_.clear();
        for (auto u : seeds) ids_.push_back(u-lo);
        f.queue.cur_time = 0;
        mwpm_.predecoder.prepare(f.graph,ids_,{});
        mwpm_.predecoder.run();
        if (batch) {
            batch->clear();
#ifndef FAST_EXACT_NO_PEEL
            if (!trusted || mwpm_.predecoder.complete) peel(lo,c,*batch);
#endif
        }
        bool need_probe=batch && !batch->parts.empty();
        mwpm_.import_predecode_state();
        CHARGE(pretime,predecode_ns);START_CLOCK(timeline);
        while (true) {
            auto e = f.run_until_next_mwpm_notification();
            if (e.event_type == bb::NO_EVENT) break;
            mwpm_.process_event(e);
        }
        CHARGE(timeline,timeline_ns);START_CLOCK(extract);
        if (mwpm_.node_arena.allocated.size() != mwpm_.node_arena.available.size())
            throw std::logic_error("Infeasible component syndrome");
        for (auto u : ids_) {
            auto* r = ns[u].region_that_arrived_top;
            if (!r) continue;
            if (batch) {
                const size_t sb=batch->seeds.size(), cb=batch->cells.size();
                auto collect=[&](bb::GraphFillRegion* region) {
                    region->do_op_for_each_descendant_and_self([&](bb::GraphFillRegion* part) {
                        if (part->blossom_children.empty())
                            batch->seeds.push_back(uint32_t(lo + (part->shell_area.front()-ns.data())));
                        for (auto* node:part->shell_area) {
                            auto radius=node->local_radius().y_intercept();
                            if (radius<0 || radius>INT32_MAX) throw std::logic_error("Invalid dual");
                            batch->cells.push_back({uint32_t(lo+(node-ns.data())),int(radius)});
                        }
                    });
                };
                collect(r);
                if (r->match.region) collect(r->match.region);
                bool left=bool(r->match.edge.obs_mask&left_tag), right=bool(r->match.edge.obs_mask&right_tag);
                auto result=mwpm_.shatter_blossom_and_extract_matches(r);
                result.obs_mask &= 1;
                batch->parts.push_back({sb,batch->seeds.size()-sb,cb,batch->cells.size()-cb,result,left,right,need_probe});
                c.left|=left;c.right|=right;
                continue;
            }
            if (r->match.edge.loc_from != &ns[u]) continue;
            c.left |= bool(r->match.edge.obs_mask & left_tag);
            c.right |= bool(r->match.edge.obs_mask & right_tag);
            r->do_op_for_each_node_in_total_area([&](bb::DetectorNode* n) {
                auto radius = n->local_radius().y_intercept();
                if (radius < 0 || radius > INT32_MAX) throw std::logic_error("Invalid local dual support");
                c.cells.push_back({uint32_t(lo + (n - ns.data())), int(radius)});
            });
        }
        for (auto u : ids_) if (auto* r = ns[u].region_that_arrived_top)
            c.result += mwpm_.shatter_blossom_and_extract_matches(r);
        c.result.obs_mask &= 1;CHARGE(extract,extraction_ns);
    }
};
}

#include "fast_exact_pages.inc"
#ifdef FAST_EXACT_IMPLICIT_REPAIR
#include "fast_exact_implicit.inc"
#endif

struct FusionCore {
    const Graph& g;
    // Each frozen certificate owns a disjoint set of occupied graph vertices.
    struct Slot { uint32_t owner = 0; int radius = 0; };
    struct Cluster {
        uint32_t seed_begin,cell_begin;
        uint32_t seed_count:31,live:1;
        uint32_t cell_count:31,virtual_right:1;
        int64_t weight;
        uint32_t first_radius:31,observable:1;
        int32_t scratch_group=-1;
        Cluster()=default;
        Cluster(uint32_t first,uint32_t n,uint32_t cell,uint32_t m,bb::MatchingResult score,
                bool active,int radius,bool right):seed_begin(first),cell_begin(cell),seed_count(n),live(active),
                    cell_count(m),virtual_right(right),weight(score.weight),first_radius(radius),observable(score.obs_mask&1) {}
    };
    static_assert(sizeof(Cluster)==32);
    std::vector<Shape> shapes;
    std::vector<uint32_t> shape_base;
    size_t vertex_count=0;
    std::vector<Slot> ring,wide;
    struct HistoryPage {uint32_t lo;std::vector<Slot> slots;};
    std::map<int,HistoryPage> history_pages;
    uint32_t last_page_end=0;
    int page_rounds=0;
    std::vector<uint32_t> tags;
    struct RingPage {uint32_t key=UINT32_MAX;uint64_t occupied=0;};
    std::vector<RingPage> ring_pages;
    bool page_tags=false;
    uint32_t ring_mask=0, floor=0, bulk_begin=0,bulk_end=0,bulk_base=0,period=1;
    uint64_t reciprocal=0,ring_reciprocal=0;
    uint32_t ring_size=1;
    bool wide_mode=false;
    std::vector<uint32_t> seed_index,wide_index;
    CertificatePages<Cluster> clusters;
    CertificatePages<uint32_t> seed_store;
    CertificatePages<Cell> cell_store;
    std::vector<uint32_t> frontier, work, proposal, conflicts;
    uint32_t discarded_limit=0;
    struct Mark {uint32_t cutoff;size_t clusters,seeds,cells;int end;};
    std::vector<Mark> marks;
    unsigned retention=0;
    bool retention_by_round=true;
    size_t retired_marks=0;
    struct Dormant {
        uint32_t lo=0,hi=0;
        size_t active=0;
        Batch data;
        bb::MatchingResult score;
        bool pending=false;
    };
    std::vector<Dormant> dormant;
    size_t dormant_base=0;
    std::vector<uint32_t> job_of_time;
    std::vector<Batch> recycled;
    uint32_t clear_lo=0,clear_hi=UINT32_MAX;
    std::vector<int> partner,weight,parity;
    std::vector<uint32_t> residual;
    std::map<std::vector<int>,std::unique_ptr<Plan>> plans;
#ifdef FAST_EXACT_IMPLICIT_REPAIR
    std::unique_ptr<ImplicitRepair> implicit_repair;
#endif
    std::map<std::pair<int,int>,Plan*> positions;
    std::vector<int> group_parent;
    std::vector<uint8_t> requirement,select_new;
    std::vector<uint32_t> previous_ids;
    std::vector<size_t> active_parts;
    int wake_index=0;
    bool quick_stitch=false;
    Cert candidate;
    Batch batch;
    FastExactDecoder::Stats counts;
    bb::MatchingResult total;
    uint32_t epoch = 1;
    int next = 0, end = 0, last_start = 0;
    int voluntary_shift=0;
    bool finished = false, released = false;

    explicit FusionCore(const Graph& graph,bool pipeline=false) : g(graph) {
        if(auto* v=std::getenv("FAST_EXACT_RETENTION_ROUNDS"))retention_by_round=std::stoi(v)!=0;
        if(auto* v=std::getenv("FAST_EXACT_WAKE_INDEX"))wake_index=std::clamp(std::stoi(v),0,3);
        if(auto* v=std::getenv("FAST_EXACT_QUICK_STITCH"))quick_stitch=std::stoi(v)!=0;
        if(auto* v=std::getenv("FAST_EXACT_SEAM_SHIFT"))voluntary_shift=std::max(0,std::atoi(v));
        size_t n = g.offset(g.rounds+1);
        vertex_count=n;shape_base.resize(g.rounds+1);
        size_t max_layer=0;
        for (int t=0;t<=g.rounds;++t) max_layer=std::max(max_layer,size_t(g.offset(t+1)-g.offset(t)));
        size_t capacity=1;
        int padding=9;
        if(auto* v=std::getenv("FAST_EXACT_RING_PAD"))padding=std::max(1,std::stoi(v));
        if(auto* v=std::getenv("FAST_EXACT_HISTORY_PAGES"))page_rounds=std::max(0,std::stoi(v));
        size_t target=std::min(n,max_layer*(g.distance+padding));
        int alignment=0;
        if(auto* v=std::getenv("FAST_EXACT_RING_ALIGNMENT"))alignment=std::max(0,std::stoi(v));
        if(alignment && target>=64) {
            size_t a=std::max<size_t>(64,(size_t(alignment)+63)&~size_t(63));
            capacity=((target+a-1)/a)*a;
        } else while(capacity<target)capacity*=2;
        ring_size=capacity;
        if(!std::has_single_bit(capacity))ring_reciprocal=UINT64_MAX/capacity+1;
        ring_mask=capacity-1;ring.resize(capacity);seed_index.resize(capacity);
        if(auto* v=std::getenv("FAST_EXACT_RING_BITS"))page_tags=std::stoi(v)!=0;
        // A physical page cannot span a ring turn. Very small fixtures use
        // the per-cell form to avoid sharing one bit across absolute pages.
        page_tags=page_tags && capacity>=64;
        if(page_tags)ring_pages.resize((capacity+63)/64);
        else tags.assign(capacity,UINT32_MAX);
        std::map<std::tuple<int,int,int>,size_t> bases;
        int streak=0,previous=-1,best=0;
        for (int t = 0; t <= g.rounds; ++t) {
            auto key = std::make_tuple(t ? g.layer_type(t-1) : -1, g.layer_type(t),
                                       t<g.rounds ? g.layer_type(t+1) : -1);
            int lo = g.offset(t), hi = g.offset(t+1);
            auto [it,inserted] = bases.emplace(key,shapes.size());
            if (inserted) {
                size_t base = it->second;
                shapes.resize(base + hi-lo);
                for (int j = std::max(0,t-1); j <= t; ++j)
                    g.for_layer(j,[&](Edge e) {
                        if (e.u >= lo) {
                            auto& n = shapes[base+e.u-lo];
                            if (e.v < 0) {
                                n.boundary=e.w; n.boundary_obs=e.obs;
                            } else {
                                n.arcs.push_back({e.v-e.u,e.w,e.obs});
                                if (e.v >= hi) n.right=std::min(n.right,(e.w/2)&~1);
                            }
                            n.cap=std::min(n.cap,e.w);
                        }
                        if (e.v >= lo && e.v < hi) {
                            auto& n = shapes[base+e.v-lo];
                            n.arcs.push_back({e.u-e.v,e.w,e.obs});
                            n.cap=std::min(n.cap,e.w);
                        }
                    });
                for (int u=lo; u<hi; ++u) {
                    auto& arcs=shapes[base+u-lo].arcs;
                    std::sort(arcs.begin(),arcs.end(),[](Arc a, Arc b){return a.w<b.w;});
                }
            }
            shape_base[t]=it->second;
            if(hi==lo){streak=0;previous=-1;continue;}
            streak=(previous==int(it->second))?streak+1:1;
            previous=it->second;
            if(streak>best) {
                best=streak;bulk_begin=g.offset(t+1-streak);bulk_end=hi;
                bulk_base=it->second;period=hi-lo;
            }
        }
        if(!period)period=1;
        reciprocal=UINT64_MAX/period+1;
#ifdef FAST_EXACT_IMPLICIT_REPAIR
        const char* implicit=std::getenv("FAST_EXACT_IMPLICIT_REPAIR");
        if(pipeline && (!implicit || std::atoi(implicit)))implicit_repair=std::make_unique<ImplicitRepair>(g,counts);
#endif
        if (!pipeline && g.rounds>32*g.distance) {
            // Compile common finite head/bulk/tail slab shapes before shots;
            // uncommon deep backtracking remains an accounted on-demand path.
            for (int t=0;t<g.rounds;t+=g.distance) {
                int stop=std::min(t+g.distance,g.rounds);
                int b=stop+int(stop==g.rounds);
                for (int k=0;k<=2;++k) {
                    plan(std::max(0,t-k*g.distance),b);
                    plan(std::max(0,t-6-k*g.distance),b);
                }
            }
            if (g.rounds%g.distance==0) {
                plan(g.rounds,g.rounds+1);
                for(int k=1;k<=3;++k) plan(std::max(0,g.rounds-k*g.distance),g.rounds);
            }
        }
    }
    const Shape& shape(uint32_t u) const {
        if (u>=bulk_begin && u<bulk_end) {
            uint32_t x=u-bulk_begin;
            uint32_t quotient=period==1?x:uint32_t((static_cast<__uint128_t>(x)*reciprocal)>>64);
            return shapes[bulk_base+x-quotient*period];
        }
        int t=g.time_of(u);return shapes[shape_base[t]+u-g.offset(t)];
    }

    // Subgraph and cached solvers are addressed by the actual template sequence
    // on BOTH sides, so head/tail and readout weights survive translations.
    Plan& plan(int a,int b) {
        auto [pos,is_new] = positions.try_emplace({a,b},nullptr);
        if (is_new) {
            std::vector<int> key{a ? g.layer_type(a-1) : -1};
            for (int t=a; t<b; ++t) key.push_back(g.layer_type(t));
            auto& ptr=plans[key];
            if (!ptr) {
#ifdef FAST_EXACT_TRACE_PLANS
                if (!released && end) std::fprintf(stderr,"late plan [%d,%d) end=%d next=%d\n",a,b,end,next);
#endif
                START_CLOCK(t);ptr=std::make_unique<Plan>(g,a,b,counts);CHARGE(t,plan_ns);
                ++counts.plan_builds;
            }
            pos->second=ptr.get();
        }
        return *pos->second;
    }

    int stub(uint32_t u) const {
        return int(u)>=last_start ? shape(u).right : inf;
    }
    int cap(uint32_t u) const { return std::min(shape(u).cap,stub(u)); }

    bool cheap() {
        auto u=proposal[0];
        const auto& a=shape(u);
        if (proposal.size()==1) {
            int virtual_cost=stub(u);
            bool physical=a.boundary<=virtual_cost;
            int w=physical?a.boundary:virtual_cost;
            if (w==inf || w>cap(u)) return false;
            candidate.cells.push_back({u,w});
            candidate.result={uint64_t(physical?a.boundary_obs:0),w};
            candidate.right=!physical;
            return true;
        }
        if (proposal.size()!=2) return false;
        auto v=proposal[1];
        for (auto e:a.arcs) if (u+e.delta==v) {
            int lower=std::max(0,e.w-cap(v)), upper=std::min(e.w,cap(u));
            if (upper<lower) return false;
            int y=std::clamp((e.w/2)&~1,lower,upper);
            candidate.cells.push_back({u,y}); candidate.cells.push_back({v,e.w-y});
            candidate.result={uint64_t(e.obs),e.w};
            return true;
        }
        return false;
    }

    void solve() {
        candidate.clear();
        counts.max_cluster=std::max<uint64_t>(counts.max_cluster,proposal.size());
        if (cheap()) { ++counts.analytical;return; }
        auto [lo,hi]=std::minmax_element(proposal.begin(),proposal.end());
        int a=(g.time_of(*lo)/g.distance)*g.distance;
        int b=std::min(end,(g.time_of(*hi)/g.distance+1)*g.distance);
        if (b<=g.time_of(*hi)) b=end;
        for (;;) {
            plan(a,b).solve(proposal,g.offset(a),candidate);
            ++counts.bb_solves;
            bool expand_left=candidate.left && a>0;
            bool expand_right=candidate.right && b<end;
            if (!expand_left && !expand_right) break;
            if (expand_left) a=std::max(0,a-g.distance);
            if (expand_right) b=std::min(end,b+g.distance);
            ++counts.layers_expanded;
        }
    }
    void materialize() {
        ++counts.materializations;
        wide.resize(vertex_count);
        for (size_t i=clusters.first();i<clusters.size();++i) {
            const auto& c=clusters[i];
            if (!c.live) continue;
            uint32_t id=epoch+i;
            if (!c.cell_count) {
                wide[c.seed_begin]={id,int(c.first_radius)};
                if (c.seed_count==2) wide[c.cell_begin]={id,int(c.weight)-int(c.first_radius)};
            } else {
                for (uint32_t j=0;j<c.cell_count;++j) {
                    Cell p=cell_store[c.cell_begin+j];wide[p.id]={id,p.radius};
                }
            }
        }
        wide_mode=true;
    }
    int page_key(uint32_t u)const{return g.time_of(u)/page_rounds;}
    Slot page_read(uint32_t u) {
        int key=page_key(u);
        auto [it,fresh]=history_pages.try_emplace(key);
        auto& page=it->second;
        if(fresh) {
            ++counts.materializations;
            page.lo=g.offset(key*page_rounds);
            uint32_t hi=g.offset(std::min(g.rounds+1,(key+1)*page_rounds));
            page.slots.assign(hi-page.lo,{});
            last_page_end=std::max(last_page_end,hi);
            for(size_t i=clusters.first();i<clusters.size();++i) {
                const auto& c=clusters[i];if(!c.live)continue;
                auto add=[&](uint32_t k,int r){if(k>=page.lo && k<hi)page.slots[k-page.lo]={uint32_t(epoch+i),r};};
                if(!c.cell_count) {
                    add(c.seed_begin,c.first_radius);
                    if(c.seed_count==2)add(c.cell_begin,int(c.weight)-int(c.first_radius));
                } else for(uint32_t j=0;j<c.cell_count;++j){auto x=cell_store[c.cell_begin+j];add(x.id,x.radius);}
            }
        }
        return page.slots[u-page.lo];
    }
    void update_page(uint32_t u,Slot value) {
        if(auto it=history_pages.find(page_key(u));it!=history_pages.end())
            it->second.slots[u-it->second.lo]=value;
    }
    inline void wake_at(uint32_t u) {
        size_t absolute=job_of_time[g.time_of(u)];
        if(absolute<dormant_base)return;
        size_t k=absolute-dormant_base;
        if(k>=dormant.size())return;
        auto& d=dormant[k];
        if(!d.pending || u<d.lo || u>=d.hi)return;
        if(!d.data.sleeping_bits.empty()) {
            uint32_t relative=u-d.lo;
            if(!(d.data.sleeping_bits[relative>>6]&(uint64_t{1}<<(relative&63))))return;
            if(wake_index>=2) {
                if(d.data.word_start.empty())d.data.build_sleeping_index(d.active);
                size_t index=d.data.sleeping_owner[d.data.sleeping_rank(relative)];
                auto& word=d.data.awakened_bits[index>>6];
                auto bit=uint64_t{1}<<(index&63);
                if(word&bit)return;
                word|=bit;
                const auto& part=d.data.parts[d.active+index];
                auto score=part.score();total.weight-=score.weight;total.obs_mask^=score.obs_mask;
                if(!wide_mode && !page_rounds && d.lo<floor)materialize();
                store_part(d.data,part);++counts.awakened;return;
            }
        }
        d.pending=false;
        if(!wide_mode && !page_rounds && d.lo<floor)materialize();
        total.weight-=d.score.weight;total.obs_mask^=d.score.obs_mask;
        for(size_t i=d.active;i<d.data.parts.size();++i)store_part(d.data,d.data.parts[i]);
        counts.awakened+=d.data.parts.size()-d.active;
    }
    inline uint32_t ring_index(uint32_t u)const {
        if(!ring_reciprocal)return u&ring_mask;
        uint32_t q=(static_cast<__uint128_t>(u)*ring_reciprocal)>>64;
        return u-q*ring_size;
    }
    inline Slot get(uint32_t u) {
        if(u<discarded_limit)throw PrunedHistory{};
        if(u<clear_lo || u>=clear_hi)wake_at(u);
        if (!wide_mode && u>=floor) {
            uint32_t i=ring_index(u);
            if(page_tags) {
                const auto& page=ring_pages[i>>6];
                if(page.key==u>>6 && (page.occupied&(uint64_t{1}<<(u&63))))return ring[i];
            } else if(tags[i]==u)return ring[i];
            return {};
        }
        if(page_rounds)return page_read(u);
        if (!wide_mode) materialize();
        return wide[u];
    }
    inline void set(uint32_t u,Slot v) {
        if(u<last_page_end)update_page(u,v);
        if(page_rounds && u<floor)return;
        if (wide_mode) {wide[u]=v;return;}
        if (u<floor) throw std::logic_error("Unprobed out-of-band certificate");
        uint32_t i=ring_index(u);
        if(page_tags) {
            auto& page=ring_pages[i>>6];uint32_t key=u>>6;
            if(page.key!=key){page.key=key;page.occupied=0;}
            page.occupied|=uint64_t{1}<<(u&63);
        } else tags[i]=u;
        ring[i]=v;
    }
    inline void erase(uint32_t u) {
        if(u<last_page_end)update_page(u,{});
        if (wide_mode) {wide[u].owner=0;return;}
        uint32_t i=ring_index(u);
        if(page_tags) {
            auto& page=ring_pages[i>>6];
            if(page.key==u>>6)page.occupied&=~(uint64_t{1}<<(u&63));
        } else if(tags[i]==u)ring[i].owner=0;
    }
    void conflict(uint32_t id) {
        if (std::find(conflicts.begin(),conflicts.end(),id)==conflicts.end()) conflicts.push_back(id);
    }
    void scan_conflicts(std::span<const Cell> support) {
        for (auto c:support) {
            auto existing=get(c.id);
            if (existing.owner>=epoch) conflict(existing.owner);
            for (auto e:shape(c.id).arcs) {
                auto neighbor=get(c.id+e.delta);
                if (neighbor.owner>=epoch && int64_t(neighbor.radius)+c.radius>e.w)
                    conflict(neighbor.owner);
            }
        }
    }
    void find_conflicts() {
        conflicts.clear();scan_conflicts(candidate.cells);
    }
    // Singleton tight duals occupy only their source detectors. Their compact
    // record has no entries in either variable-size pool.
    void store_direct(uint32_t u,int ru,uint32_t v,int rv,bb::MatchingResult result,bool right) {
        uint32_t id=epoch+clusters.size();
        if(id<epoch)throw std::overflow_error("Certificate id overflow");
        bool pair=v!=UINT32_MAX;
        clusters.push_back({u,uint32_t(1+pair),v,0,result,true,ru,right});
        set(u,{id,ru});
        if (pair) set(v,{id,rv});
        if (right) frontier.push_back(id);
        total+=result;
    }
    void remove(uint32_t id,std::vector<uint32_t>& seeds) {
        auto& c=clusters[id-epoch];
        if (!c.live) return;
        c.live=false;
        if (!c.cell_count) {
            erase(c.seed_begin);seeds.push_back(c.seed_begin);
            if (c.seed_count==2) {erase(c.cell_begin);seeds.push_back(c.cell_begin);}
        } else {
            for (uint32_t j=0;j<c.cell_count;++j) erase(cell_store[c.cell_begin+j].id);
            for(uint32_t j=0;j<c.seed_count;++j)seeds.push_back(seed_store[c.seed_begin+j]);
        }
        total.weight-=c.weight; total.obs_mask^=c.observable;
    }
    void store(std::span<const uint32_t> seeds,std::span<const Cell> cells,
               bb::MatchingResult result,bool right) {
        uint32_t id=epoch+clusters.size();
        if (id<epoch) throw std::overflow_error("Certificate id overflow");
        clusters.push_back({uint32_t(seed_store.size()),uint32_t(seeds.size()),
                            uint32_t(cell_store.size()),uint32_t(cells.size()),result,true,0,right});
        for(auto u:seeds)seed_store.push_back(u);
        for (auto p:cells) {
            set(p.id,{id,p.radius});
            cell_store.push_back(p);
        }
        if (right) frontier.push_back(id);
        total+=result;
    }
    void add(bool have_cert=false) {
        for (;;) {
            if (!have_cert) {START_CLOCK(timer);solve();CHARGE(timer,repair_ns);}
            have_cert=false;
            find_conflicts();
            counts.touched+=candidate.cells.size();
            if (conflicts.empty()) break;
            counts.merges+=conflicts.size();
            for (auto id:conflicts) remove(id,proposal);
        }
        store(proposal,candidate.cells,candidate.result,candidate.right);
    }
    // Two adjacent seed vertices isolated from every other new seed can
    // carry tight singleton duals without interacting with another peeled
    // pair. A residual blossom may later invalidate their certificate.
    bool initial_peel() {
        size_t n=work.size();
        bool compact=work.empty() || (*std::min_element(work.begin(),work.end())>=floor);
        if (!compact) wide_index.resize(vertex_count);
        auto& si=compact?seed_index:wide_index;
        auto key=[&](uint32_t u){return compact?ring_index(u):u;};
        partner.assign(n,-1); weight.resize(n);parity.resize(n);
        for (size_t i=0;i<n;++i) {
            if (si[key(work[i])]) throw std::invalid_argument("Duplicate detector");
            si[key(work[i])]=i+1;
        }
        for (size_t i=0;i<n;++i) {
            auto u=work[i];
            for (auto e:shape(u).arcs) if (e.delta>0) {
                auto pos=si[key(u+e.delta)];
                if (!pos) continue;
                size_t j=pos-1;
                partner[i]=partner[i]==-1?int(j):-2;
                partner[j]=partner[j]==-1?int(i):-2;
                weight[i]=weight[j]=e.w;parity[i]=parity[j]=e.obs;
            }
        }
        uint32_t safe=g.offset(std::min(next+1,end));
        bool repaired=false;
        residual.clear();
        for (size_t i=0;i<n;++i) {
            uint32_t u=work[i]; si[key(u)]=0;
            int j=partner[i];
            if (j>=0 && partner[j]==int(i) && j<int(i)) continue;
            bool pair=j>=0 && partner[j]==int(i);
            if (j!=-1 && !pair) {residual.push_back(u);continue;}
            auto v=pair?work[j]:UINT32_MAX;
            bool virtual_match=false;
            int w,obs,y,z;
            if (pair) {
                w=weight[i];obs=parity[i];
                int lower=std::max(0,w-cap(v)),upper=std::min(w,cap(u));
                if (lower>upper) {residual.push_back(u);residual.push_back(v);continue;}
                y=std::clamp((w/2)&~1,lower,upper);z=w-y;
            } else {
                auto& n=shape(u);int edge=stub(u);
                virtual_match=edge<n.boundary;
                w=virtual_match?edge:n.boundary;obs=virtual_match?0:n.boundary_obs;
                if (w==inf || w>n.cap) {residual.push_back(u);continue;}
                y=w;z=0;
            }
            ++counts.analytical;
            bb::MatchingResult result{uint64_t(obs),w};
            if (!repaired && u>=safe && v>=safe) {
                store_direct(u,y,v,z,result,virtual_match);
            } else {
                candidate.clear();candidate.cells.push_back({u,y});
                if (pair) candidate.cells.push_back({v,z});
                candidate.result=result;candidate.right=virtual_match;
                find_conflicts();
                if(conflicts.empty()) {
                    store_direct(u,y,v,z,result,virtual_match);
                } else {
                    proposal.assign(1,u);if(pair)proposal.push_back(v);
                    auto m=counts.merges;add(true);repaired|=(counts.merges!=m);
                }
            }
        }
        work.swap(residual);
        return repaired;
    }
    void push(std::span<const uint32_t> events,bool final) {
        START_CLOCK(timer1);
        if (finished || released) throw std::logic_error("Call reset before push");
        int stop=std::min(next+g.distance,g.rounds);
        if (final!=(stop==g.rounds)) throw std::invalid_argument("Unexpected final block");
        end=stop+int(final);
        int lo=g.offset(next),hi=g.offset(end);
        uint32_t limit=g.offset(std::min(end+1,g.rounds+1));
        floor=limit>ring.size()?limit-ring.size():0;
        if(page_tags)floor=(floor+63)&~uint32_t{63};
        for (auto u:events) if (u<uint32_t(lo) || u>=uint32_t(hi))
            throw std::invalid_argument("Detector outside arriving block");
        last_start=final?hi:g.offset(end-1);
        work.assign(events.begin(),events.end());
        for (auto id:frontier) if (clusters[id-epoch].live) {
            ++counts.reopened;
            remove(id,work);
        }
        frontier.clear();
        CHARGE(timer1,input_ns);START_CLOCK(timer2);
#ifndef FAST_EXACT_NO_INITIAL_PEEL
        bool initial_repair=initial_peel();
#else
        bool initial_repair=false;
#endif
        CHARGE(timer2,initial_ns);
        if (!work.empty()) {
            auto earliest=*std::min_element(work.begin(),work.end());
            int a=std::max(0,next-6);
            int oldest=g.time_of(earliest);
            while (a && a>oldest-3) a=std::max(0,a-g.distance);
            START_CLOCK(timer3);
            for (;;) {
                plan(a,end).solve(work,g.offset(a),candidate,&batch);++counts.bb_solves;
                if (!candidate.left || !a) break;
                a=std::max(0,a-g.distance);
                ++counts.layers_expanded;
            }
            CHARGE(timer3,batch_ns);START_CLOCK(timer4);
            bool repaired=initial_repair;
            uint32_t safe=uint32_t(g.offset(std::min(next+1,end)));
            for (const auto& part:batch.parts) {
                auto seeds=std::span(batch.seeds).subspan(part.seed_at,part.seed_count);
                auto cells=std::span(batch.cells).subspan(part.cell_at,part.cell_count);
                // New subcomponents already form one jointly feasible BB dual.
                // Before any repair they need probes only if touching old space.
                if (!repaired && !part.independent && !counts.analytical && std::all_of(cells.begin(),cells.end(),[safe](Cell c){return c.id>=safe;})) {
                    store(seeds,cells,part.score(),part.right);
                    continue;
                }
                proposal.assign(seeds.begin(),seeds.end());
                candidate.cells.assign(cells.begin(),cells.end());
                candidate.result=part.score();candidate.right=part.right;
                auto old_merges=counts.merges;
                add(true);
                repaired|=counts.merges!=old_merges;
            }
            CHARGE(timer4,ingest_ns);
        }
        next=stop;finished=final;
        if (finished && !frontier.empty()) throw std::logic_error("Unclosed temporal boundary");
    }
    void store_part(const Batch& batch,const Part& p) {
        if(p.direct) {
            store_direct(p.seed_at,int(p.cell_count),p.seed_count==1?UINT32_MAX:p.cell_at,int(p.weight-p.cell_count),p.score(),p.right);
            return;
        }
        auto seeds=std::span(batch.seeds).subspan(p.seed_at,p.seed_count);
        auto cells=std::span(batch.cells).subspan(p.cell_at,p.cell_count);
        if (seeds.size()==cells.size() && seeds.size()<=2 && seeds[0]==cells[0].id &&
            (seeds.size()==1 || seeds[1]==cells[1].id)) {
            store_direct(cells[0].id,cells[0].radius,seeds.size()==2?cells[1].id:UINT32_MAX,
                         seeds.size()==2?cells[1].radius:0,p.score(),p.right);
        } else {
            store(seeds,cells,p.score(),p.right);
        }
    }
    int representative(int i) {
        while(group_parent[i]!=i) {group_parent[i]=group_parent[group_parent[i]];i=group_parent[i];}
        return i;
    }
    int include_previous(uint32_t id) {
        auto& c=clusters[id-epoch];
        if(c.scratch_group>=0)return c.scratch_group;
        c.scratch_group=int(group_parent.size());
        group_parent.push_back(c.scratch_group);previous_ids.push_back(id);
        return c.scratch_group;
    }

    // Every common defect is an incidence between its old and fresh matched
    // components. A connected incidence group must take either all its old
    // owners or all its fresh owners to cover each common source once.
    // Conflicting forced choices are reopened and solved on the actual union.
    void stitch_overlap(const Batch& leaf,size_t active,int begin,int start) {
        const uint32_t lo=g.offset(begin),seam=g.offset(start);
        const uint32_t safe=g.offset(std::min(start+1,end));
        active_parts.clear();
        if(quick_stitch) {
            for(size_t j=0;j<active;++j) {
                const auto& p=leaf.parts[j];
                bool deep;
                if(p.direct)deep=p.seed_at>=safe && p.cell_at>=safe;
                else {
                    const auto cells=std::span(leaf.cells).subspan(p.cell_at,p.cell_count);
                    deep=std::all_of(cells.begin(),cells.end(),[&](Cell x){return x.id>=safe;});
                }
                if(!p.left && !p.right && deep) {store_part(leaf,p);continue;}
                if(p.seed_count<=2) {
                    uint32_t u=leaf.seed(p,0),v=p.seed_count==2?leaf.seed(p,1):u;
                    if(u<seam && v<seam) {
                        uint32_t id=get(u).owner;
                        if(id<epoch)throw std::logic_error("No previous certificate for a common defect");
                        const auto& old=clusters[id-epoch];
                        if(!old.virtual_right && old.seed_count==p.seed_count) {
                            uint32_t a=old.cell_count?seed_store[old.seed_begin]:old.seed_begin;
                            if(p.seed_count==1 && a==u)continue;
                            if(p.seed_count==2) {
                                uint32_t b=old.cell_count?seed_store[old.seed_begin+1]:old.cell_begin;
                                if((a==u && b==v) || (a==v && b==u))continue;
                            }
                        }
                    }
                }
                active_parts.push_back(j);
            }
        }
        const int n=quick_stitch?active_parts.size():active;
        auto part=[&](int j)->const Part&{return leaf.parts[quick_stitch?active_parts[j]:size_t(j)];};
        group_parent.resize(n);std::iota(group_parent.begin(),group_parent.end(),0);
        previous_ids.clear();
        for(int j=0;j<n;++j) {
            const auto& p=part(j);
            for(size_t k=0;k<p.seed_count;++k) {
                uint32_t u=leaf.seed(p,k);
                if(u>=seam)continue;
                uint32_t id=get(u).owner;
                if(id<epoch || !clusters[id-epoch].live)throw std::logic_error("Missing old overlap owner");
                int h=include_previous(id);
                group_parent[representative(h)]=representative(j);
            }
        }
        for(auto id:frontier)if(clusters[id-epoch].live)include_previous(id);
        frontier.clear();
        requirement.assign(group_parent.size(),0);
        constexpr uint8_t old_must=1,new_must=2,both=3;
        for(auto id:previous_ids) {
            auto& c=clusters[id-epoch];
            auto& flag=requirement[representative(c.scratch_group)];
            if(c.virtual_right)flag|=new_must;
            if(!c.cell_count) {
                if(c.seed_begin<lo || (c.seed_count==2 && c.cell_begin<lo))flag|=old_must;
            } else {
                for(uint32_t k=0;k<c.seed_count;++k)
                    if(seed_store[c.seed_begin+k]<lo){flag|=old_must;break;}
            }
        }
        for(int j=0;j<n;++j) {
            auto& p=part(j);auto& f=requirement[representative(j)];
            if(p.left)f|=old_must;
            for(size_t k=0;k<p.seed_count;++k)if(leaf.seed(p,k)>=seam){f|=new_must;break;}
        }
        // For free incidence groups, slide the switch inside the overlap.
        // Later dual incompatibilities are always checked regardless of this choice.
        if(voluntary_shift>0) {
            uint32_t cut=g.offset(std::max(begin,start-voluntary_shift));
            for(int j=0;j<n;++j) {
                auto& f=requirement[representative(j)];
                if(f)continue;
                const auto& p=part(j);
                for(size_t k=0;k<p.seed_count;++k)
                    if(leaf.seed(p,k)>=cut){f=new_must;break;}
            }
        }
        for(auto id:previous_ids) {
            auto& c=clusters[id-epoch];auto f=requirement[representative(c.scratch_group)];
            c.scratch_group=-1;
            if(f&new_must) {
                size_t before=work.size();remove(id,work);
                if(f!=both)work.resize(before);
                else ++counts.reopened;
            }
        }
        select_new.assign(n,0);
        conflicts.clear();
        for(int j=0;j<n;++j) {
            const auto& p=part(j);auto f=requirement[representative(j)];
            if(f==both) {
                ++counts.reopened;
                for(size_t k=0;k<p.seed_count;++k)
                    if(auto u=leaf.seed(p,k);u>=seam)work.push_back(u);
            } else if(f&new_must) {
                select_new[j]=1;
                for(uint32_t k=0;k<leaf.ncells(p);++k) {
                    const auto c=leaf.cell(p,k);
                    if(c.id<safe)scan_conflicts(std::span(&c,1));
                }
            }
        }
        counts.merges+=conflicts.size();
        for(auto id:conflicts)remove(id,work);
        for(int j=0;j<n;++j)if(select_new[j])store_part(leaf,part(j));
    }

    // Atomic admission of a solved leaf. Compatible subproblems on either
    // side of the restored cut have jointly feasible duals by construction.
    // Only primal matches to this seam and any later colliding components
    // have to be re-solved.
    void fuse_leaf(const Batch& leaf,size_t active,int start,int begin,int limit,bool final) {
        if (next!=start || finished) throw std::logic_error("Out of order leaf");
        end=limit;int stop=end-int(final);
        uint32_t extent=g.offset(std::min(end+1,g.rounds+1));
        floor=extent>ring.size()?extent-ring.size():0;
        if(page_tags)floor=(floor+63)&~uint32_t{63};
        last_start=final?g.offset(end):g.offset(end-1);
        work.clear();
        START_CLOCK(ingestion);
        if(begin<start) stitch_overlap(leaf,active,begin,start);
        else {
        for(auto id:frontier) if(clusters[id-epoch].live) {
            ++counts.reopened;remove(id,work);
        }
        frontier.clear();
        for(const auto& p:std::span(leaf.parts).first(active)) {
            if(p.left) {
                ++counts.reopened;
                for(uint32_t k=0;k<p.seed_count;++k)work.push_back(leaf.seed(p,k));
            } else store_part(leaf,p);
        }
        }
        CHARGE(ingestion,ingest_ns);
        START_CLOCK(repair);
        while(!work.empty()) {
            counts.max_cluster=std::max<uint64_t>(counts.max_cluster,work.size());
#ifdef FAST_EXACT_CHEAP_REPAIR
            if(work.size()<=2) {
                proposal=work;candidate.clear();
                if(cheap()) {
                    conflicts.clear();scan_conflicts(candidate.cells);counts.touched+=candidate.cells.size();
                    if(conflicts.empty()) {
                        store(proposal,candidate.cells,candidate.result,candidate.right);++counts.analytical;break;
                    }
                    counts.merges+=conflicts.size();
                    for(auto id:conflicts)remove(id,work);
                }
            }
#endif
#ifdef FAST_EXACT_IMPLICIT_REPAIR
            if(implicit_repair) {
#ifdef FAST_EXACT_TIMERS
                uint64_t pre_before=counts.predecode_ns,tl_before=counts.timeline_ns,ex_before=counts.extraction_ns;
#endif
                implicit_repair->solve(work,end,batch);
#ifdef FAST_EXACT_TIMERS
                counts.repair_predecode_ns+=counts.predecode_ns-pre_before;
                counts.repair_timeline_ns+=counts.timeline_ns-tl_before;
                counts.repair_extract_ns+=counts.extraction_ns-ex_before;
#endif
                ++counts.bb_solves;
            } else
#endif
            {
            auto [mn,mx]=std::minmax_element(work.begin(),work.end());
            int left=g.time_of(*mn),right=g.time_of(*mx);
            int a=std::max(0,start-4),b=std::min(end,start+4);
            while(a>left) a=std::max(0,a-g.distance);
            while(b<=right) b=std::min(end,b+g.distance);
            for(;;) {
                plan(a,b).solve(work,g.offset(a),candidate,&batch,true);
                ++counts.bb_solves;
                bool l=candidate.left && a>0,r=candidate.right && b<end;
                if(!l && !r)break;
                if(l)a=std::max(0,a-g.distance);
                if(r)b=std::min(end,b+g.distance);
                ++counts.layers_expanded;
            }
            }
            conflicts.clear();
            scan_conflicts(batch.cells);counts.touched+=batch.cells.size();
            if(conflicts.empty()) {
                for(const auto& p:batch.parts) store_part(batch,p);
                break;
            }
            counts.merges+=conflicts.size();
            for(auto id:conflicts)remove(id,work);
        }
        CHARGE(repair,repair_ns);
        next=stop;finished=final;
        if(final && !frontier.empty())throw std::logic_error("Unclosed artificial boundary");
    }
    Batch& defer(Batch& output,size_t active,bb::MatchingResult score,uint32_t lo,uint32_t hi,
                 int block,int start,int limit,int guard) {
        // The active annulus straddles this seam. Held interior classes never
        // contain a vertex here, so normal repair probes avoid a block lookup.
        clear_lo=g.offset(std::max(0,start-guard));
        clear_hi=g.offset(std::min(limit,start+guard));
        size_t index=size_t(block)-dormant_base;
        dormant.resize(index+1);
        if(active==output.parts.size())return output;
        auto& d=dormant[index];d.lo=lo;d.hi=hi;d.active=active;d.score=score;d.pending=true;
        std::swap(d.data,output);
        if(!recycled.empty()){std::swap(output,recycled.back());recycled.pop_back();}
        total+=score;counts.sleeping+=d.data.parts.size()-d.active;
        return d.data;
    }
    void advance_retirement() {
        counts.max_retained_clusters=std::max<uint64_t>(counts.max_retained_clusters,clusters.retained());
        if(!retention)return;
        marks.push_back({uint32_t(g.offset(end)),clusters.size(),seed_store.size(),cell_store.size(),end});
        size_t next_mark=retired_marks;
        if(retention_by_round) {
            int64_t limit=end-int64_t(retention)*g.distance;
            while(next_mark<marks.size() && marks[next_mark].end<=limit)++next_mark;
        } else if(marks.size()>retention)next_mark=marks.size()-retention;
        if(next_mark==retired_marks)return;
        const Mark cut=marks[next_mark-1];
        counts.retired+=cut.clusters-clusters.first();
        clusters.discard(cut.clusters);seed_store.discard(cut.seeds);cell_store.discard(cut.cells);
        discarded_limit=cut.cutoff;
        while(!history_pages.empty()) {
            auto it=history_pages.begin();auto& page=it->second;
            if(page.lo+page.slots.size()>discarded_limit)break;
            history_pages.erase(it);
        }
        if(history_pages.empty())last_page_end=0;
        for(size_t block=retired_marks;block<next_mark && block<dormant.size();++block) {
            auto& d=dormant[block];d.pending=false;
            if(!d.data.parts.empty())recycled.push_back(std::move(d.data));
        }
        retired_marks=next_mark;
    }
    void release() {
        if (released) return;
        for (auto id:work) {
            seed_index[ring_index(id)]=0;
            if (!wide_index.empty()) wide_index[id]=0;
        }
        if (epoch>=UINT32_MAX/2 || clusters.size() >= UINT32_MAX - epoch - 1) {
            for (auto& slot:ring) slot.owner=0;
            for (auto& slot:wide) slot.owner=0;
            epoch=1;
        } else {
            epoch+=clusters.size()+1;
        }
        clusters.clear();seed_store.clear();cell_store.clear();frontier.clear();marks.clear();discarded_limit=0;retired_marks=0;
        for(auto& d:dormant)if(!d.data.parts.empty())recycled.push_back(std::move(d.data));
        dormant.clear();dormant_base=0;clear_lo=0;clear_hi=UINT32_MAX;history_pages.clear();last_page_end=0;
        released=true;wide_mode=false;
    }
    void reset() {
        release(); next=0;finished=released=false;total={};counts={};
    }
};

struct FastExactDecoder::Impl : FusionCore { using FusionCore::FusionCore; };

FastExactDecoder::FastExactDecoder(const Graph& g):p_(std::make_unique<Impl>(g)) {}
FastExactDecoder::~FastExactDecoder()=default;
void FastExactDecoder::reset(){p_->reset();}
void FastExactDecoder::push(std::span<const uint32_t> s,bool f){p_->push(s,f);}
void FastExactDecoder::release_shot(){p_->release();}
int FastExactDecoder::prediction()const{return int(p_->total.obs_mask);}
int64_t FastExactDecoder::weight()const{return p_->total.weight;}
FastExactDecoder::Stats FastExactDecoder::stats()const{return p_->counts;}

namespace {
inline void spin_hint() {
#if defined(__x86_64__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
#ifdef FAST_EXACT_STRUCTURED_LEAVES
#include "fast_exact_structured.inc"
#else
using LeafPlan=Plan;
#endif
#include "fast_exact_gap.inc"
struct LeafStep {int start,stop;bool final,publish;int component=-1;};
struct LeafJob {
    int block=0,start=0,begin=0,end=0,variant=0;
    bool final=false;
    uint64_t work_ns=0;
    size_t active=0;
    uint32_t body_lo=0,body_hi=0;
    bb::MatchingResult dormant_score;
    FastExactDecoder::Stats counts;
    Batch output;
    std::vector<uint32_t> seeds;
    std::exception_ptr error;
    void take_result(LeafJob& src) {
        block=src.block;start=src.start;begin=src.begin;end=src.end;final=src.final;
        work_ns=src.work_ns;active=src.active;body_lo=src.body_lo;body_hi=src.body_hi;
        dormant_score=src.dormant_score;counts=src.counts;std::swap(output,src.output);
    }
};
class LeafLane {
    const Graph& g_;
    const int cpu_,overlap_,guard_;
    int idle_spins_=-1,wake_index_=0;
    bool notify_completion_=false;
    alignas(4) std::atomic<uint32_t> completion_word_{0};
    std::vector<std::array<LeafPlan*,2>> schedule_;
    std::vector<std::unique_ptr<LeafPlan>> plans_;
    std::vector<LeafJob> slots_;
    std::thread thread_;
    alignas(64) std::atomic<uint64_t> issued_{0};
    alignas(64) std::atomic<uint64_t> completed_{0};
    std::atomic<bool> initialized_{false};
    uint64_t sequence_=0,acknowledged_=0;
    bool stop_=false;
    std::exception_ptr init_error_;
    Cert scratch_;
    FastExactDecoder::Stats counts_;
    void compute(LeafJob& job) {
        counts_={};
        auto t=std::chrono::steady_clock::now();
        schedule_.at(job.block)[job.variant]->solve(job.seeds,g_.offset(job.begin),scratch_,&job.output,true);
        job.active=job.output.parts.size();job.dormant_score={};
        if(guard_) {
            job.body_lo=g_.offset(std::min(job.end,job.start+guard_));
            job.body_hi=g_.offset(std::max(job.start,job.end-guard_));
            if(job.body_lo<job.body_hi) {
                auto middle=std::partition(job.output.parts.begin(),job.output.parts.end(),[&](const Part& p) {
                    if(p.left || p.right)return true;
                    for(uint32_t i=0;i<job.output.ncells(p);++i) {
                        uint32_t u=job.output.cell(p,i).id;
                        if(u<job.body_lo || u>=job.body_hi)return true;
                    }
                    job.dormant_score+=p.score();return false;
                });
                job.active=middle-job.output.parts.begin();
                job.output.prepare_sleeping(job.active,job.body_lo,job.body_hi,wake_index_);
            }
        }
        job.counts=counts_;
        job.work_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count();
    }
    void run() {
        try {
            if(cpu_>=0) {
                cpu_set_t set;CPU_ZERO(&set);
                if(cpu_>=CPU_SETSIZE)throw std::invalid_argument("Leaf CPU index");
                CPU_SET(cpu_,&set);
                if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))
                    throw std::runtime_error("Could not pin temporal leaf worker");
            }
        } catch(...) {init_error_=std::current_exception();initialized_.store(true,std::memory_order_release);return;}
        initialized_.store(true,std::memory_order_release);
        uint64_t seen=0;
        for(;;) {
            if(idle_spins_<0) {
                while(issued_.load(std::memory_order_acquire)==seen)spin_hint();
            } else {
                for(int spin=0;spin<idle_spins_ && issued_.load(std::memory_order_acquire)==seen;++spin)spin_hint();
                if(issued_.load(std::memory_order_acquire)==seen)issued_.wait(seen,std::memory_order_acquire);
            }
            if(stop_)return;
            auto& job=slots_[seen%slots_.size()];
            try {compute(job);}
            catch(...) {job.error=std::current_exception();}
            completed_.store(++seen,std::memory_order_release);
            if(notify_completion_) {
                completion_word_.store(uint32_t(seen),std::memory_order_release);
                syscall(SYS_futex,&completion_word_,FUTEX_WAKE_PRIVATE,1,nullptr,nullptr,0);
            }
        }
    }
public:
    struct Ticket {LeafLane* lane=nullptr;LeafJob* job=nullptr;uint64_t sequence=0;};
    LeafLane(const Graph& g,int cpu,int overlap,size_t lane,size_t lane_count,int guard,
             std::span<const LeafStep> steps,size_t depth,LeafBinding* binding,bool dynamic=false,int short_ov=-1)
        :g_(g),cpu_(cpu),overlap_(overlap),guard_(guard),slots_(depth) {
        if(auto* opt=std::getenv("FAST_EXACT_WAKE_INDEX"))wake_index_=std::clamp(std::stoi(opt),0,3);
        if(auto* opt=std::getenv("FAST_EXACT_IDLE_SPINS"))idle_spins_=std::stoi(opt);
        if(auto* opt=std::getenv("FAST_EXACT_PARK_COORD"))notify_completion_=std::stoi(opt)!=0;
        std::map<std::vector<int>,LeafPlan*> index;
        schedule_.resize(steps.size());
        auto fill=[&](size_t j,bool build) {
            auto step=steps[j];int b=step.stop+int(step.final);
            for(int variant=0;variant<(short_ov>=0?2:1);++variant) {
                int left=std::max(0,step.start-(variant?short_ov:overlap_));
                std::vector<int> key{step.component,left?g.layer_type(left-1):-1};
                for(int t=left;t<b;++t)key.push_back(g.layer_type(t));
                auto found=index.find(key);
                if(found==index.end() && build) {
                    plans_.push_back(std::make_unique<LeafPlan>(g,left,b,counts_,binding
#ifdef FAST_EXACT_STRUCTURED_LEAVES
                        ,step.component
#endif
                    ));
                    found=index.emplace(std::move(key),plans_.back().get()).first;
                }
                if(found!=index.end())schedule_[j][variant]=found->second;
            }
        };
        for(size_t j=lane;j<steps.size();j+=lane_count)fill(j,true);
        if(dynamic)for(size_t j=0;j<steps.size();++j)if(j%lane_count!=lane)fill(j,false);
        thread_=std::thread([this]{run();});
        while(!initialized_.load(std::memory_order_acquire))spin_hint();
        if(init_error_) {thread_.join();std::rethrow_exception(init_error_);}
    }
    ~LeafLane() {
        drain();
        stop_=true;issued_.store(sequence_+1,std::memory_order_release);issued_.notify_one();
        thread_.join();
    }
    Ticket submit(int k,std::span<const uint32_t> carried,std::span<const uint32_t> seeds,LeafStep step,int lookback) {
        auto& job=slots_[sequence_%slots_.size()];
        job.block=k;job.start=step.start;job.begin=std::max(0,job.start-lookback);job.variant=lookback!=overlap_;job.final=step.final;
        job.end=step.stop+int(job.final);job.error={};
        job.seeds.assign(carried.begin(),carried.end());job.seeds.insert(job.seeds.end(),seeds.begin(),seeds.end());
        issued_.store(++sequence_,std::memory_order_release);
        if(idle_spins_>=0)issued_.notify_one();
        return {this,&job,sequence_};
    }
    bool accepts(int k,int variant)const{return schedule_[k][variant] && sequence_-acknowledged_<slots_.size();}
    uint64_t queued(bool weighted)const {
        uint64_t done=completed_.load(std::memory_order_acquire);
        if(!weighted)return sequence_-done;
        uint64_t cost=0;
        for(uint64_t j=done;j<sequence_;++j)cost+=1+slots_[j%slots_.size()].seeds.size();
        return cost;
    }
    void acknowledge(uint64_t seq) {
        if(seq!=acknowledged_+1)throw std::logic_error("Unordered leaf slot release");
        acknowledged_=seq;
    }
    void discard(){drain();acknowledged_=sequence_;}
    bool ready(uint64_t seq)const{return completed_.load(std::memory_order_acquire)>=seq;}
    void wait_until(uint64_t seq,const timespec& limit) {
        if(!notify_completion_ || ready(seq))return;
        auto seen=completion_word_.load(std::memory_order_acquire);
        if(ready(seq))return;
        syscall(SYS_futex,&completion_word_,FUTEX_WAIT_BITSET_PRIVATE,seen,&limit,nullptr,FUTEX_BITSET_MATCH_ANY);
    }
    void drain(){while(!ready(sequence_))spin_hint();}
    static LeafJob& wait(Ticket ticket) {
        while(!ticket.lane->ready(ticket.sequence))spin_hint();
        if(ticket.job->error)std::rethrow_exception(ticket.job->error);
        return *ticket.job;
    }
};
}  // namespace
struct PipelinedExactDecoder::Impl {
    const Graph& g;FusionCore core;LeafBinding binding;
    std::vector<std::unique_ptr<LeafLane>> lanes;
    struct Group {LeafLane::Ticket first,second;};
    std::vector<Group> inflight;
    bool split_css=false;
    std::vector<int> task_starts;
    int task_at(int step)const{return split_css?task_starts[step]:step;}
    LeafJob detached;
    bool dispatch_before_fusion=true;
    int dynamic_schedule=0;size_t next_lane=0;
    std::vector<Frame> frames;
    std::vector<int64_t> frame_times;
    bool trace=false;
    int sent=0,consumed=0,coarse_sent=0;
    std::vector<LeafStep> steps;
    std::vector<uint32_t> sorted;
    bool final_sent=false;
    int overlap,short_overlap=-1,guard=0,overlap_ppm=30000;
    std::vector<uint32_t> carried,partial_carry;
    unsigned retention=0;
    std::vector<uint32_t> raw_log,block_offsets;
    size_t log_base=0,segment_events=0;
    int gap_horizon=0;
    bb::MatchingResult permanent;
    struct Observed {int last_time;uint32_t count;};
    std::vector<Observed> observed;
#ifdef FAST_EXACT_TERMINAL_RETIRE
    std::unique_ptr<TerminalExactDecoder> terminal_ledger;
    std::unique_ptr<ExchangeRetirement> exchange_ledger;
    bool has_terminal_ledger()const{return terminal_ledger || exchange_ledger;}
    std::map<int,std::vector<uint32_t>> active_syndrome;
    size_t active_syndrome_size=0;
    std::vector<uint32_t> closed_sources;
    std::vector<int> affected_steps;
    void record_syndrome_bytes() {
        core.counts.raw_log_bytes=(active_syndrome_size+active_syndrome.size())*sizeof(uint32_t);
        core.counts.peak_raw_log_bytes=std::max(core.counts.raw_log_bytes,core.counts.peak_raw_log_bytes);
    }
    void close_terminals(size_t target) {
        auto step=steps[target];if(step.final)return;
        auto before=std::chrono::steady_clock::now();auto it=active_syndrome.find(target);
        std::span<const uint32_t> fresh=it==active_syndrome.end()?std::span<const uint32_t>{}:std::span<const uint32_t>(it->second);
        if(exchange_ledger) {
            exchange_ledger->close(fresh,step.start,step.stop,overlap,closed_sources);
            permanent={uint64_t(exchange_ledger->prediction()),exchange_ledger->weight()};
            core.counts.permanent_checkpoints=exchange_ledger->pairs()+exchange_ledger->monomers();
            core.counts.permanently_sealed=2*exchange_ledger->pairs()+exchange_ledger->monomers();
        } else {
            terminal_ledger->closed_components(fresh,step.start,step.stop,overlap,closed_sources);
            auto score=terminal_ledger->closed_score();permanent={score.observable,score.weight};
            core.counts.permanent_checkpoints=terminal_ledger->stats().retired_components;
            core.counts.permanently_sealed=terminal_ledger->stats().retired_events;
        }
        affected_steps.clear();
        for(auto u:closed_sources)affected_steps.push_back(core.job_of_time[g.time_of(u)]);
        std::sort(affected_steps.begin(),affected_steps.end());
        affected_steps.erase(std::unique(affected_steps.begin(),affected_steps.end()),affected_steps.end());
        for(int k:affected_steps) {
            auto at=active_syndrome.find(k);
            if(at==active_syndrome.end())throw std::logic_error("Missing retiring syndrome");
            std::erase_if(at->second,[&](uint32_t u){return !(exchange_ledger?exchange_ledger->contains(u):terminal_ledger->contains(u));});
            if(at->second.empty())active_syndrome.erase(at);
        }
        active_syndrome_size-=closed_sources.size();
        record_syndrome_bytes();
        core.counts.checkpoint_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-before).count();
    }
#endif
    void checkpoint(size_t target) {
#ifdef FAST_EXACT_TERMINAL_RETIRE
        if(has_terminal_ledger()){close_terminals(target);return;}
#endif
        if(!gap_horizon)return;
        auto observation=observed[target];
        segment_events+=observation.count;
        if(!segment_events || steps[target].final ||
           int64_t(steps[target].stop)-observation.last_time<gap_horizon)return;
        for(auto id:core.frontier)if(core.clusters[id-core.epoch].live)
            throw std::logic_error("Physical gap certificate still has a virtual match");
        auto start=std::chrono::steady_clock::now();
        permanent=core.total;auto saved=core.counts;
        core.release();core.reset();core.counts=saved;
        core.total=permanent;core.next=steps[target].stop;core.dormant_base=target+1;core.retention=retention;
        if(!block_offsets.empty()) {
            size_t prefix=target+1-log_base,removed=block_offsets.at(prefix-1);
            raw_log.erase(raw_log.begin(),raw_log.begin()+removed);
            block_offsets.erase(block_offsets.begin(),block_offsets.begin()+prefix);
            for(auto& offset:block_offsets)offset-=removed;
        }
        log_base=target+1;
        ++core.counts.permanent_checkpoints;
        core.counts.permanently_sealed+=segment_events;segment_events=0;
        core.counts.raw_log_bytes=(raw_log.size()+block_offsets.size())*sizeof(uint32_t);
        core.counts.checkpoint_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
    }
    void recover(size_t target) {
        auto before=std::chrono::steady_clock::now();
        auto saved=core.counts;
        core.release();core.reset();core.retention=0;core.total=permanent;
        size_t from=log_base;
#ifdef FAST_EXACT_TERMINAL_RETIRE
        if(has_terminal_ledger())from=active_syndrome.empty()?target:std::min<size_t>(target,active_syndrome.begin()->first);
#endif
        core.next=steps[from].start;core.dormant_base=from;
        size_t first=0;
        for(size_t k=from;k<=target;++k) {
            size_t last=0;
            std::vector<uint32_t> local;
#ifdef FAST_EXACT_TERMINAL_RETIRE
            if(has_terminal_ledger()) {
                if(auto it=active_syndrome.find(k);it!=active_syndrome.end())local=it->second;
            } else
#endif
            {
                last=block_offsets.at(k-log_base);
                local.assign(raw_log.begin()+first,raw_log.begin()+last);
            }
            const auto step=steps[k];
            int end=step.stop+int(step.final);
            Cert scratch;Batch batch;
            core.plan(step.start,end).solve(local,g.offset(step.start),scratch,&batch,true);
            core.fuse_leaf(batch,batch.parts.size(),step.start,step.start,end,step.final);
            first=last;
        }
        saved.replayed_blocks+=target+1-from;
        saved.replay_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-before).count();
        core.counts=saved;
    }
    Impl(const Graph& graph,std::span<const int> cpus,int ov):g(graph),core(g,true),overlap(ov==-1?std::min(6,g.distance):ov) {
        if(ov==-1) {
            short_overlap=std::min(3,g.distance);
            if(auto* v=std::getenv("FAST_EXACT_OVERLAP_PPM"))overlap_ppm=std::clamp(std::stoi(v),0,1000000);
        }
        if(auto* v=std::getenv("FAST_EXACT_SAFE_GAP");v && std::stoi(v))
            gap_horizon=std::max(overlap+1,physical_gap(g));
        if(auto* v=std::getenv("FAST_EXACT_KEEP_BLOCKS")) {
            int value=std::stoi(v);
            if(value<0)throw std::invalid_argument("Negative certificate retention");
            retention=value;
        }
#ifdef FAST_EXACT_TERMINAL_RETIRE
        if(auto* v=std::getenv("FAST_EXACT_TERMINAL_RETIRE");v && std::stoi(v) && retention) {
            try {
                if(std::stoi(v)==2)exchange_ledger=std::make_unique<ExchangeRetirement>(g);
                else terminal_ledger=std::make_unique<TerminalExactDecoder>(g);
                gap_horizon=0;
            }
            catch(const NoPhysicalMonomer&) {} // The ordinary K-block replay log remains valid.
        }
#endif
        if(auto* v=std::getenv("FAST_EXACT_LAZY_GUARD"))guard=std::stoi(v);
        if(guard<0 || (guard && guard<2))throw std::invalid_argument("Certificate interior guard must be zero or at least two rounds");
        core.retention=retention;
        if(ov < -1 || ov>g.distance)throw std::invalid_argument("Overlap must be -1 or in [0,d]");
        if(cpus.empty())throw std::invalid_argument("At least one temporal leaf worker is required");
        int tile=g.distance,tail_parts=1;
        if(auto* v=std::getenv("FAST_EXACT_TILE_HEIGHT"))tile=std::stoi(v);
        if(auto* v=std::getenv("FAST_EXACT_FINAL_TILES"))tail_parts=std::stoi(v);
        if(tail_parts<1)throw std::invalid_argument("Terminal tile count must be positive");
        if(tile<1)throw std::invalid_argument("Nonpositive tile height");
        core.job_of_time.resize(g.rounds+1);
        for(int t=0;t<g.rounds;t+=g.distance) {
            int stop=std::min(g.rounds,t+g.distance);
            int count=(stop-t+tile-1)/tile;
            if(stop==g.rounds)count=std::max(count,std::min(tail_parts,stop-t));
            for(int j=0;j<count;++j) {
                int a=t+int64_t(stop-t)*j/count,b=t+int64_t(stop-t)*(j+1)/count;
                LeafStep step{a,b,b==g.rounds,j+1==count};
                for(int x=a;x<b+int(step.final);++x)core.job_of_time[x]=steps.size();
                steps.push_back(step);
            }
        }
        int depth=1;
        if(auto* v=std::getenv("FAST_EXACT_QUEUE_DEPTH"))depth=std::stoi(v);
        if(depth<1 || depth>64)throw std::invalid_argument("Leaf queue depth must be 1..64");
        if(auto* v=std::getenv("FAST_EXACT_EARLY_DISPATCH"))dispatch_before_fusion=std::stoi(v)!=0;
        if(auto* v=std::getenv("FAST_EXACT_DYNAMIC_SCHEDULE"))dynamic_schedule=std::stoi(v);
        std::vector<LeafStep> tasks;
#ifdef FAST_EXACT_STRUCTURED_LEAVES
        if(auto* v=std::getenv("FAST_EXACT_SHARED_CSS"))split_css=std::stoi(v)!=0 && cpus.size()>=2;
        if(split_css) {
            std::map<std::pair<int,int>,bool> checked;
            for(int t=0;t<=g.rounds && split_css;++t) {
                auto key=std::pair{g.layer_type(t),t<g.rounds?g.layer_type(t+1):-1};
                if(!checked.try_emplace(key,true).second)continue;
                g.for_layer(t,[&](Edge e) {
                    if(e.v<0)return;
                    auto [x,y]=g.xy(e.u);auto [a,b]=g.xy(e.v);
                    if((((x+y)/2)^((a+b)/2))&1)split_css=false;
                });
            }
        }
#endif
        int spatial=0;
#ifdef FAST_EXACT_STRUCTURED_LEAVES
        if(auto* v=std::getenv("FAST_EXACT_SPATIAL_SPLIT"))spatial=std::clamp(std::stoi(v),0,4);
        if(spatial && cpus.size()>=2)split_css=true;
#endif
        if(split_css) {
            int last_arrival=(g.rounds-1)/g.distance*g.distance;
            for(auto step:steps) {
                task_starts.push_back(tasks.size());
                if(spatial && !(spatial&1) && step.start<last_arrival)tasks.push_back(step);
                else for(int c=0;c<2;++c) {
                    step.component=spatial?2+2*int(spatial>=3)+c:c;
                    tasks.push_back(step);
                }
            }
            task_starts.push_back(tasks.size());
            dynamic_schedule=0;
        }
        auto roster=split_css?std::span<const LeafStep>(tasks):std::span<const LeafStep>(steps);
        inflight.resize(cpus.size()*depth/(1+split_css));
        for(auto c:cpus)lanes.emplace_back(std::make_unique<LeafLane>(g,c,overlap,lanes.size(),cpus.size(),guard,roster,depth,&binding,dynamic_schedule,short_overlap));
        frames.reserve((g.rounds+g.distance-1)/g.distance);
#ifdef FAST_EXACT_IMPLICIT_REPAIR
        if(!core.implicit_repair)
#endif
        if(g.rounds>32*g.distance) for(auto step:steps) {
            int t=step.start,end=step.stop+int(step.final);
            if(!t)continue;
            for(int k=0;k<3;++k) {
                int a=std::max(0,t-4-k*g.distance);
                core.plan(a,std::min(end,t+4));core.plan(a,end);
            }
        }
    }
    void commit(LeafJob& lane) {
        try {
            auto& source=guard?core.defer(lane.output,lane.active,lane.dormant_score,
                                         lane.body_lo,lane.body_hi,consumed,lane.start,lane.end,guard):lane.output;
            core.fuse_leaf(source,lane.active,lane.start,lane.begin,lane.end,lane.final);
        } catch(const PrunedHistory&) {
            recover(consumed);
        }
        core.advance_retirement();
        core.counts.batch_ns+=lane.work_ns;
#ifdef FAST_EXACT_EVENT_AUDIT
        core.counts.leaf_events.add(lane.counts.leaf_events);
#endif
        core.counts.native_leaves+=lane.counts.native_leaves;core.counts.sparse_leaves+=lane.counts.sparse_leaves;
        core.counts.witness_queries+=lane.counts.witness_queries;core.counts.witness_hits+=lane.counts.witness_hits;
        core.counts.predecode_ns+=lane.counts.predecode_ns;
        core.counts.timeline_ns+=lane.counts.timeline_ns;
        core.counts.extraction_ns+=lane.counts.extraction_ns;
        checkpoint(consumed);
        if(steps[consumed].publish) {
            frames.emplace_back(int(core.total.obs_mask),core.total.weight);
            if(trace)frame_times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        }
        ++consumed;
    }
    LeafJob& join(Group group) {
        auto& first=LeafLane::wait(group.first);
        if(!group.second.lane)return first;
        auto& second=LeafLane::wait(group.second);
        auto& dst=detached;
        dst.block=consumed;dst.start=first.start;dst.begin=first.begin;dst.end=first.end;dst.final=first.final;
        dst.body_lo=first.body_lo;dst.body_hi=first.body_hi;
        dst.work_ns=first.work_ns+second.work_ns;dst.active=first.active+second.active;
        dst.dormant_score=first.dormant_score;dst.dormant_score+=second.dormant_score;
        dst.counts=first.counts;
#ifdef FAST_EXACT_EVENT_AUDIT
        dst.counts.leaf_events.add(second.counts.leaf_events);
#endif
        dst.counts.native_leaves+=second.counts.native_leaves;
        dst.counts.sparse_leaves+=second.counts.sparse_leaves;
        dst.counts.witness_queries+=second.counts.witness_queries;dst.counts.witness_hits+=second.counts.witness_hits;
        dst.counts.predecode_ns+=second.counts.predecode_ns;dst.counts.timeline_ns+=second.counts.timeline_ns;
        dst.counts.extraction_ns+=second.counts.extraction_ns;
        auto& out=dst.output;const auto& a=first.output;const auto& b=second.output;out.clear();
        out.seeds.insert(out.seeds.end(),a.seeds.begin(),a.seeds.end());out.seeds.insert(out.seeds.end(),b.seeds.begin(),b.seeds.end());
        out.cells.insert(out.cells.end(),a.cells.begin(),a.cells.end());out.cells.insert(out.cells.end(),b.cells.begin(),b.cells.end());
        auto append=[&](std::span<const Part> parts,uint32_t so,uint32_t co) {
            for(auto p:parts) {
                if(!p.direct){p.seed_at+=so;p.cell_at+=co;}
                out.parts.push_back(p);
            }
        };
        append(std::span(a.parts).first(first.active),0,0);
        append(std::span(b.parts).first(second.active),a.seeds.size(),a.cells.size());
        append(std::span(a.parts).subspan(first.active),0,0);
        append(std::span(b.parts).subspan(second.active),a.seeds.size(),a.cells.size());
        if(guard)out.prepare_sleeping(dst.active,dst.body_lo,dst.body_hi,core.wake_index);
        return dst;
    }
    void acknowledge(Group group) {
        group.first.lane->acknowledge(group.first.sequence);
        if(group.second.lane)group.second.lane->acknowledge(group.second.sequence);
    }
    void consume() {
        auto group=inflight[consumed%inflight.size()];
        commit(join(group));acknowledge(group);
    }
    LeafLane* pick_lane(int variant) {
        if(!dynamic_schedule)return lanes[task_at(sent)%lanes.size()].get();
        LeafLane* chosen=nullptr;
        uint64_t best=UINT64_MAX;size_t chosen_id=0;
        for(size_t i=0;i<lanes.size();++i) {
            size_t j=(next_lane+i)%lanes.size();auto& lane=*lanes[j];
            if(!lane.accepts(sent,variant))continue;
            uint64_t load=lane.queued(dynamic_schedule==2);
            if(load<best) {best=load;chosen=&lane;chosen_id=j;if(!load)break;}
        }
        if(chosen)next_lane=(chosen_id+1)%lanes.size();
        return chosen;
    }
    void submit_tile(std::span<const uint32_t> events,LeafStep step) {
        bool deferred=false;
        if(sent-consumed==int(inflight.size())) {
            if(dispatch_before_fusion) {
                auto group=inflight[consumed%inflight.size()];
                auto& source=join(group);
                if(!group.second.lane)detached.take_result(source);
                acknowledge(group);deferred=true;
            } else consume();
        }
        int lookback=overlap;
        if(short_overlap>=0) {
            int cells=g.offset(step.stop+int(step.final))-g.offset(step.start);
            if(int64_t(events.size())*1000000<=int64_t(overlap_ppm)*cells)lookback=short_overlap;
        }
        int variant=lookback!=overlap;
        auto* lane=pick_lane(variant);
        while(!lane) {
            if(deferred){commit(detached);deferred=false;}
            else consume();
            lane=pick_lane(variant);
        }
        if(gap_horizon) {
            int latest=observed.empty()?-1:observed.back().last_time;
            if(!events.empty())latest=g.time_of(*std::max_element(events.begin(),events.end()));
            observed.push_back({latest,uint32_t(events.size())});
        }
#ifdef FAST_EXACT_TERMINAL_RETIRE
        if(has_terminal_ledger()) {
            if(!events.empty())active_syndrome[sent].assign(events.begin(),events.end());
            active_syndrome_size+=events.size();record_syndrome_bytes();
        } else
#endif
        if(core.retention || (gap_horizon && retention)) {
            raw_log.insert(raw_log.end(),events.begin(),events.end());
            block_offsets.push_back(raw_log.size());
            core.counts.raw_log_bytes=(raw_log.size()+block_offsets.size())*sizeof(uint32_t);
            core.counts.peak_raw_log_bytes=std::max(core.counts.raw_log_bytes,core.counts.peak_raw_log_bytes);
        }
        auto& group=inflight[sent%inflight.size()];
        int task=task_at(sent);
        std::span<const uint32_t> history=carried;
        if(variant) {
            uint32_t threshold=g.offset(std::max(0,step.start-lookback));
            partial_carry.clear();
            for(auto u:carried)if(u>=threshold)partial_carry.push_back(u);
            history=partial_carry;
        }
        group.first=lane->submit(task,history,events,step,lookback);
        if(task_at(sent+1)-task==2)group.second=lanes[(task+1)%lanes.size()]->submit(task+1,history,events,step,lookback);
        else group.second={};
        if(overlap && !step.final) {
            uint32_t threshold=g.offset(std::max(0,step.stop-overlap));
            if(step.stop-step.start>=overlap)carried.clear();
            else std::erase_if(carried,[&](uint32_t u){return u<threshold;});
            for(auto u:events)if(u>=threshold)carried.push_back(u);
        } else carried.clear();
        ++sent;final_sent=step.final;
        if(deferred)commit(detached);
    }
    void poll() {
        while(consumed<sent) {
            auto group=inflight[consumed%inflight.size()];
            if(!group.first.lane->ready(group.first.sequence) || (group.second.lane && !group.second.lane->ready(group.second.sequence)))break;
            consume();
        }
    }
};
PipelinedExactDecoder::PipelinedExactDecoder(const Graph& g,std::span<const int> cpus,int overlap)
    :p_(std::make_unique<Impl>(g,cpus,overlap)) {}
PipelinedExactDecoder::~PipelinedExactDecoder()=default;
void PipelinedExactDecoder::reset(){
    for(auto& lane:p_->lanes)lane->discard();
#ifdef FAST_EXACT_TERMINAL_RETIRE
    if(p_->has_terminal_ledger()) {
        if(p_->exchange_ledger)p_->exchange_ledger->reset();
        else p_->terminal_ledger->reset();
        p_->active_syndrome.clear();p_->active_syndrome_size=0;
    }
#endif
    p_->next_lane=0;p_->log_base=p_->segment_events=0;p_->permanent={};p_->observed.clear();p_->core.reset();p_->sent=p_->consumed=p_->coarse_sent=0;p_->final_sent=false;p_->frames.clear();p_->frame_times.clear();p_->carried.clear();p_->raw_log.clear();p_->block_offsets.clear();p_->core.retention=p_->retention;
}
void PipelinedExactDecoder::submit(std::span<const uint32_t> events,bool final){
    auto& p=*p_;auto& g=p.g;
    if(p.final_sent)throw std::logic_error("Submission after final leaf");
    int t=p.coarse_sent*g.distance,stop=std::min(g.rounds,t+g.distance);
    if(final!=(stop==g.rounds))throw std::invalid_argument("Incorrect final flag");
    int lo=g.offset(t),hi=g.offset(stop+int(final));
    for(auto u:events)if(u<uint32_t(lo)||u>=uint32_t(hi))throw std::invalid_argument("Detector outside submitted leaf");
    ++p.coarse_sent;
    if(p.steps[p.sent].publish) {
        p.submit_tile(events,p.steps[p.sent]);
        return;
    }
    if(!std::is_sorted(events.begin(),events.end())) {
        p.sorted.assign(events.begin(),events.end());std::sort(p.sorted.begin(),p.sorted.end());
        events=p.sorted;
    }
    auto it=events.begin();
    for(;;) {
        auto step=p.steps[p.sent];
        auto edge=std::lower_bound(it,events.end(),uint32_t(g.offset(step.stop+int(step.final))));
        p.submit_tile(std::span(it,edge),step);it=edge;
        if(step.publish)break;
    }
}
void PipelinedExactDecoder::poll(){p_->poll();}
void PipelinedExactDecoder::idle_until(int64_t deadline) {
    if(deadline<=0)return;
    timespec limit{deadline/1000000000,deadline%1000000000};
    if(p_->consumed==p_->sent) {
        clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&limit,nullptr);
        return;
    }
    auto group=p_->inflight[p_->consumed%p_->inflight.size()];
    if(!group.first.lane->ready(group.first.sequence))group.first.lane->wait_until(group.first.sequence,limit);
    else if(group.second.lane && !group.second.lane->ready(group.second.sequence))group.second.lane->wait_until(group.second.sequence,limit);
    p_->poll();
}
void PipelinedExactDecoder::finish(){
    if(!p_->final_sent)throw std::logic_error("No final leaf");
    while(p_->consumed<p_->sent)p_->consume();
    auto before=std::chrono::steady_clock::now();
    p_->core.release();
    p_->core.counts.release_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-before).count();
}
PipelinedExactDecoder::Frame PipelinedExactDecoder::frame(size_t k)const{return p_->frames.at(k);}
size_t PipelinedExactDecoder::ready()const{return p_->frames.size();}
void PipelinedExactDecoder::trace_frames(bool enabled){
    if(p_->sent && !p_->final_sent)throw std::logic_error("Toggle timestamp tracing between shots");
    p_->trace=enabled;
    if(enabled)p_->frame_times.reserve(p_->frames.capacity());
}
int64_t PipelinedExactDecoder::frame_time_ns(size_t k)const{return p_->frame_times.at(k);}
int PipelinedExactDecoder::prediction()const{return int(p_->core.total.obs_mask);}
int64_t PipelinedExactDecoder::weight()const{return p_->core.total.weight;}
FastExactDecoder::Stats PipelinedExactDecoder::stats()const{return p_->core.counts;}

} // namespace sbb
