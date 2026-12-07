#include "fast_window.h"
#include "fast_window_predecode.h"
#include "fast_window_path.h"
#include "fast_window_parallel.h"
#include "fast_window_flood.h"
#include "beyond_blossom/structured/driver/mwpm_decoding.h"
#include <atomic>
#include <thread>
#include <sched.h>
#include <pthread.h>
#include <immintrin.h>

#include "beyond_blossom/driver/backend_user_graph.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace sbb {
namespace {
uint64_t edge_key(int u, int v) {
    if (v != -1 && u > v) std::swap(u, v);
    return (uint64_t(uint32_t(u)) << 32) | uint32_t(v);
}

struct LocalEdge {
    int w, obs;
    bool artificial;
};

// Compiled once per plan. One high parity bit and the nonnegative
// integer objective can be added together (the full objective fits int64_t).
struct CommitEffect {
    uint64_t weight_and_observable = 0;
    uint64_t time_crossings = 0;
    int carry = -1;
};

struct EffectView {
    std::vector<CommitEffect> stored{{}};
    const std::vector<Edge>* physical=nullptr;
    const std::vector<int>* time=nullptr;
    const std::vector<bool>* artificial=nullptr;
    int limit=0,distance=0;bool final=false;
    void bind(const std::vector<Edge>& p,const std::vector<int>& t,const std::vector<bool>& a,int l,int d,bool f) {
        physical=&p;time=&t;artificial=&a;limit=l;distance=d;final=f;
    }
    void push_back(const CommitEffect& e){if(!physical)stored.push_back(e);}
    int carry_id(int id)const{
        if(!physical)return stored[id].carry;
        const auto& e=(*physical)[id];return e.u<limit && e.v>=limit ? e.v : -1;
    }
    CommitEffect operator[](int id)const{
        if(!physical || !id)return stored[id];
        const auto& edge=(*physical)[id];CommitEffect e;
        if(edge.u<limit){
            e.weight_and_observable=uint64_t(edge.w)|(uint64_t(edge.obs)<<63);
            if(edge.v>=limit)e.carry=edge.v;
        }
        if((*artificial)[id])e.time_crossings=uint64_t{1}<<63;
        if(!final && edge.v>=0){
            int t=(*time)[edge.u];
            if(t!=(*time)[edge.v] && t>=distance-1)e.time_crossings|=uint64_t{1}<<((t-distance+1)%63);
        }
        return e;
    }
};

using Component = beyond_blossom::structured::ComponentDecoder::Component;

struct SeedAddress {
    uint32_t local_css,cell;
    uint8_t css() const { return local_css&1; }
    uint32_t local() const { return local_css>>1; }
};
struct NeighborShape {
    std::array<int,12> delta{};
    uint8_t count=0;
    auto operator<=>(const NeighborShape&) const=default;
};
struct EdgeAction {
    uint64_t weight_obs;
    int relative;
    uint32_t flags;
};
struct BlockWitness {
    std::vector<uint16_t> membership;
    std::vector<int> dirty,edge_ids,points;
    bool record_points=false;
    const std::vector<Edge>* physical=nullptr;
    int base=0, origin=0;
    bool reopened=false;
    uint16_t epoch=2;
    uint64_t packed=0;
    void start() {
        epoch+=2;
        if(!epoch) {std::fill(membership.begin(),membership.end(),0);epoch=2;}
        dirty.clear();edge_ids.clear();points.clear();packed=0;reopened=false;
    }
    bool stable(int u) const {return membership[u]==epoch;}
    void mark(int u) { membership[u]=epoch+1;dirty.push_back(u); }
    void add(int u,bool unstable) {
        auto& state=membership[u];
        if(state!=epoch && state!=epoch+1) {
            state=epoch;
            if(record_points)points.push_back(u);
        }
        if(unstable && state==epoch) mark(u);
    }
};
struct StreamInput {
    std::span<const uint32_t> held,flips,next;
    int base=0;
};
struct alignas(64) Lane {
    bool aggregate_terminal=false;
    const std::vector<uint8_t>* metric_ok=nullptr;
    uint64_t aggregate_used=0;
    const StreamInput* stream=nullptr;
    std::vector<uint32_t> input;
    const std::vector<uint32_t>* joined_input=nullptr;
    int component_id=0,first_buffer_edge=INT_MAX;
    bool granular=false, fuse_input=false;
    const std::vector<EdgeAction>* actions=nullptr;
    const std::vector<uint32_t>* compact_actions=nullptr;
    const uint64_t* action_values=nullptr;

    int first_uncommitted=INT_MAX;
    std::array<uint64_t,65> crossing_bit{};
    std::vector<int> activated;
    size_t ignored=0;
    const std::vector<NeighborShape>* shapes=nullptr;
    const std::vector<uint16_t>* shape_at=nullptr;
    std::vector<uint32_t> arrivals;
    const std::vector<uint8_t>* all_owner=nullptr;
    const std::vector<std::array<int,12>>* neighbor_table=nullptr;
    const std::vector<uint8_t>* degree_table=nullptr;
    uint8_t task_id=0;
    int64_t time_cap=INT64_MAX;
    bool rejected=false,bounded_prefix=false,capture_whole=false;
    std::vector<int> poison;
    BlockWitness* reusable=nullptr;
    BlockWitness* proposed=nullptr;
    bool reuse_conflict=false,shared_witness=false,need_arrivals=false,slab=false,peel=false;
    struct Trivial {uint32_t a,b;int edge;bool on;};
    std::vector<uint32_t> raw_input,raw_rank,trivial_at;
    std::vector<Trivial> trivial;
    uint64_t peel_candidates=0,peel_replays=0;
    std::vector<detail::AuxWorker*> helpers;
    std::vector<detail::OneHopPart> portions;
    std::vector<uint8_t> partition;
    std::vector<uint32_t> flood_group;
    int helper_threshold=64;
    bool parallel_pre=true,parallel_provisional=true,rank16_enabled=false,was16=false;
    std::vector<uint16_t> ranks16;
    const std::vector<Edge>* helper_edges=nullptr;
    const EffectView* helper_effect=nullptr;
    std::vector<int> partial_ids,partial_ranks,partial_position,partial_uncertain,partial_carry,partial_far;
    uint64_t partial_packed=0,partial_coverage=0;
    size_t applied=0,raw_dirty=0;
    bool raw_marked=false;

    int slab_width=0;
    int stable_begin=0,stable_end=0,stable_t=0;
    int detector_base=0;
    const std::vector<std::array<int,12>>* all_neighbors=nullptr;
    const std::vector<uint8_t>* all_degrees=nullptr;
    std::vector<int> long_selected, ambiguous_at;
    size_t first_raw=0;

    struct CachedSeed { uint32_t radius;uint8_t slot; };
    const CachedSeed* previous=nullptr;
    CachedSeed* next=nullptr;
    int split=0,early_end=0,late_start=0;
    std::vector<uint8_t> frozen;
    std::vector<uint32_t> dirty;
    std::vector<beyond_blossom::structured::PredecodeSeed> seed_records;
    detail::CompactOneHop one_hop;
    detail::ShortPathCache short_paths;
    detail::CompactFlood flood_kernel;
    std::vector<int> slot_for_offset;
    int shift;
    int cell_stride;
    int far_first_edge=INT32_MAX;
    std::vector<int> far_edges;
    // Identical interior layer templates are invariant under temporal shifts.
    struct TranslatedPath { int time, radius; std::vector<int> edges; };
    int bulk_start=0,bulk_end=0,bulk_base=0,detector_stride=0,edge_stride=0;
    const std::vector<int>* time_of=nullptr;
    std::unordered_map<uint64_t,TranslatedPath> translated;
    int min_edge = INT32_MAX;
    int max_edge = 0;
    std::vector<uint8_t> changed;
    std::vector<int> edge_for_slot;
    std::vector<uint32_t> cell_forward;
    const uint32_t* cell_local=nullptr;
    const uint16_t* cell_present=nullptr;
    std::array<int,12> edge_offsets{};
    int slot_edge(int id)const {
        if(!cell_present)return edge_for_slot[id];
        int cell=id/12,slot=id%12;
        if(!(cell_present[cell]&(1u<<slot)))return 0;
        auto code=[&](int c){return cell_local ? forward_packed[cell_local[c]] : cell_forward[c];};
        auto a=code(cell);
        int delta=(permutations[a&255]>>(4*slot))&15;
        if(delta<15)return int(a>>8)+delta;
        a=code(cell+edge_offsets[slot]);delta=(permutations[a&255]>>(4*(slot^1)))&15;
        return int(a>>8)+delta;
    }
    struct Forward {uint64_t permutation;int base;};
    struct ForwardIndex {uint32_t cls,base;};
    std::vector<Forward> forward;
    std::vector<ForwardIndex> forward_index;
    std::vector<uint32_t> forward_packed;
    std::vector<uint64_t> permutations;
    int forward_mode=0;
    std::vector<int> selected;
    uint64_t packed = 0, coverage = 0;
    std::vector<int> carry;
    // A pair's ordered native path is immutable on this uncorrelated topology.
    // Cache only paths for which a direct-edge certificate was unavailable.
    std::unordered_map<uint64_t, std::vector<int>> path_cache;
    size_t cache_limit = 0;

    Lane(Component& component, const std::unordered_map<uint64_t,int>& index, const std::vector<Edge>& edges) : one_hop(*component.seed_grid),short_paths(one_hop,*component.seed_grid),flood_kernel(*component.seed_grid,one_hop) {
        if(auto v=std::getenv("SBB_WINDOW_FUSE"))fuse_input=std::atoi(v);
        for(int i=0;i<64;++i)crossing_bit[1+i]=uint64_t{1}<<i;
        const auto& grid = *component.seed_grid;
        peel=one_hop.supports_cached_seeds() && std::getenv("SBB_WINDOW_PEEL") && std::atoi(std::getenv("SBB_WINDOW_PEEL"))!=0;
        if(peel) raw_rank.resize(grid.kinds.size());
        if(auto c=std::getenv("SBB_WINDOW_RANK16"))rank16_enabled=one_hop.supports_cached_seeds() && std::atoi(c);
        if(rank16_enabled)ranks16.resize(grid.kinds.size());
        cache_limit = 8*component.global_detectors.size();
        cell_stride = beyond_blossom::structured::STRUCTURED_STORAGE_DIRECTIONS;
        shift = int(grid.nx * grid.ny + grid.nx + 1);
        slot_for_offset.assign(2 * shift + 1, -1);
        for (int i = 0; i < cell_stride; ++i)
            slot_for_offset.at(shift + grid.selected_offset(i)) = i;
        int small=0;if(auto v=std::getenv("SBB_WINDOW_CELL_EDGES"))small=std::atoi(v);
        auto read_mode=std::getenv("SBB_WINDOW_EDGE_LOOKUP");
        if(small && cell_stride==12 && edges.size()<(size_t{1}<<24) && read_mode && std::atoi(read_mode)==3){
            std::map<uint64_t,uint32_t> classes;
            bool narrow=true,aligned=true;
            forward_packed.reserve(component.global_detectors.size());
            for(size_t i=0;i<component.global_detectors.size();++i){
                const auto& node=component.mwpm.flooder.graph.node(i);const int u=component.global_detectors[i];
                aligned &= grid.cell_node_indices[node.grid_cell]==i;
                std::array<int,12> ids{};int base_id=INT_MAX;
                for(int k=0;k<12;++k)if(node.has_edge(k)){
                    const auto* other=node.neighbor(k);
                    int v=other ? int(component.global_detectors[other->detector_id]) : -1;
                    int id=index.at(edge_key(u,v));ids[k]=id;
                    min_edge=std::min(min_edge,edges[id].w);max_edge=std::max(max_edge,edges[id].w);
                    if(edges[id].u==u)base_id=std::min(base_id,id);
                }
                if(base_id==INT_MAX)base_id=0;
                uint64_t code=0;
                for(int k=0;k<12;++k){
                    int id=ids[k],d=id && edges[id].u==u ? id-base_id : 15;
                    if(d<0 || d>15){narrow=false;break;}
                    code|=uint64_t(d)<<(4*k);
                }
                if(!narrow)break;
                auto [it,fresh]=classes.try_emplace(code,classes.size());
                if(it->second>=256){narrow=false;break;}
                if(fresh)permutations.push_back(code);
                forward_packed.push_back((uint32_t(base_id)<<8)|it->second);
            }
            if(narrow){
                forward_mode=3;
                if(small==2 && aligned)cell_local=grid.cell_node_indices.data();
                else{
                    cell_forward.resize(grid.kinds.size());
                    for(size_t i=0;i<component.global_detectors.size();++i)
                        cell_forward[component.mwpm.flooder.graph.node(i).grid_cell]=forward_packed[i];
                }
                cell_present=grid.present.data();
                for(int k=0;k<12;++k)edge_offsets[k]=grid.selected_offset(k);
                one_hop.prepare_detector_rows(component);return;
            }
            permutations.clear();forward_packed.clear();
        }
        edge_for_slot.assign(grid.kinds.size() * cell_stride, 0);
        for (size_t local=0; local<component.global_detectors.size(); ++local) {
            auto& node = component.mwpm.flooder.graph.node(local);
            const int u = component.global_detectors[local];
            for (int j=0;j<cell_stride;++j) {
                if (!node.has_edge(j)) continue;
                auto* neighbor = node.neighbor(j);
                int v = neighbor ? int(component.global_detectors[neighbor->detector_id]) : -1;
                int id = index.at(edge_key(u,v));
                edge_for_slot[node.grid_cell * cell_stride+j] = id;
                min_edge = std::min(min_edge, edges[id].w);
                max_edge = std::max(max_edge, edges[id].w);
            }
        }
        one_hop.prepare_detector_rows(component);
        if(auto c=std::getenv("SBB_WINDOW_EDGE_LOOKUP"))forward_mode=std::clamp(std::atoi(c),0,3);
        if(forward_mode) {
            std::map<uint64_t,int> classes;
            for(size_t i=0;i<component.global_detectors.size();++i) {
                int u=component.global_detectors[i],base_id=INT_MAX;
                int c=component.mwpm.flooder.graph.node(i).grid_cell;
                for(int k=0;k<12;++k) {int id=edge_for_slot[12*c+k];if(id && edges[id].u==u)base_id=std::min(base_id,id);}
                if(base_id==INT_MAX)base_id=0;
                uint64_t code=0;
                for(int k=0;k<12;++k) {
                    int id=edge_for_slot[12*c+k],delta=id && edges[id].u==u ? id-base_id : 15;
                    if(delta<0 || delta>15)throw std::logic_error("Noncontiguous detector edge identifiers");
                    code|=uint64_t(delta)<<(4*k);
                }
                if(forward_mode==1)forward.push_back({code,base_id});
                else {
                    auto [it,fresh]=classes.try_emplace(code,classes.size());
                    if(fresh)permutations.push_back(code);
                    forward_index.push_back({uint32_t(it->second),uint32_t(base_id)});
                }
            }
        }
        if(forward_mode==3) {
            if(permutations.size()<=256 && edges.size()<(size_t{1}<<24)) {
                forward_packed.reserve(forward_index.size());
                for(auto entry:forward_index)forward_packed.push_back((entry.base<<8)|entry.cls);
                forward_index.clear();forward_index.shrink_to_fit();
            } else forward_mode=2;
        }
    }

    int seed_edge(const beyond_blossom::structured::PredecodeSeed& s) const {
        if(forward_mode==3) {
            auto a=forward_packed[s.detector_id];
            return int(a>>8)+((permutations[a&255]>>(4*s.match_slot))&15);
        }
        if(forward_mode==1) {
            auto a=forward[s.detector_id];return a.base+((a.permutation>>(4*s.match_slot))&15);
        }
        if(forward_mode==2) {
            auto a=forward_index[s.detector_id];return a.base+((permutations[a.cls]>>(4*s.match_slot))&15);
        }
        return edge_for_slot[s.cell*cell_stride+s.match_slot];
    }
    // Identical BB event schedule. Record every ordinary node the regional
    // flood ever occupies, including nodes later vacated by contraction.
    void run_and_record(Component& component, bool shard) {
        using namespace beyond_blossom::structured;
        auto& mwpm=component.mwpm;
        auto& f=mwpm.flooder;
        auto record=[&](const auto& node) {
            int u=component.global_detectors[node.detector_id];
            arrivals.push_back(u);flood_kernel.arrival(node.grid_cell);
            if (shard && all_owner && (*all_owner)[u] && (*all_owner)[u]!=task_id) { rejected=true; return; }
            if (shard && all_owner) for (int k=0;k<(*degree_table)[u];++k) {
                int v=(*neighbor_table)[u][k]; int other=(*all_owner)[v];
                if (other && other!=task_id) { rejected=true; return; }
            }
        };
        while (mwpm.active_tree_count()) {
            auto ev=f.dequeue_valid();
            if (ev.tentative_event_type==NO_FLOOD_CHECK_EVENT) break;
            if (rejected || ((shard || bounded_prefix) && f.queue.cur_time>time_cap)) {
                // Finish the live forest with disposable boundary matches.
                // This retires only visited graph state, unlike an O(volume)
                // whole-topology reset. These matches are never committed.
                rejected=!bounded_prefix;flood_kernel.suspend();
                auto freeze=[&](const auto& seed) {
                    auto& node=f.graph.node(seed.detector_id);
                    auto* region=node.top_region();
                    if (!region || !region->alt_tree_node || region->alt_tree_node->outer_region!=region->region_id) return;
                    if(bounded_prefix)poison.push_back(component.global_detectors[node.detector_id]);
                    mwpm.handle_tree_hitting_boundary({region->region_id,CompressedEdge{&node,nullptr,0}});
                };
                for (const auto& seed:seed_records) if (seed.mate==PredecodeSeed::UNMATCHED) freeze(seed);
                if (mwpm.active_tree_count()) for (const auto& seed:seed_records) freeze(seed);
                break;
            }
            MwpmEvent action=MwpmEvent::no_event();
            if (ev.tentative_event_type!=LOOK_AT_NODE) {
                flood_kernel.suspend();action=f.process_tentative_event_returning_mwpm_event(ev);flood_kernel.resume();
            } else {
                auto& node=*ev.data_look_at_node;
                if (!node.region_that_arrived && node.top_region_id()) f.regions->get(node.top_region_id());
                flood_kernel.look(true);auto [slot,when]=f.find_next_event_at_node_returning_neighbor_index_and_time(node);flood_kernel.look(false);
                if (when==f.queue.cur_time) {
                    node.node_event_tracker.set_desired_event({&node,beyond_blossom::cyclic_time_int{when}},f.queue);
                    auto* other=node.neighbor(slot);
                    if (other) {
                        if (!node.top_region_id()) record(node);
                        if (!other->top_region_id()) record(*other);
                        action=f.do_neighbor_interaction(node,slot,*other);
                    } else {
                        action=f.do_region_hit_boundary_interaction(node,slot);
                    }
                } else if (slot!=SIZE_MAX) {
                    node.node_event_tracker.set_desired_event({&node,beyond_blossom::cyclic_time_int{when}},f.queue);
                }
            }
            if(action.event_type!=NO_EVENT) {flood_kernel.suspend();mwpm.process_event(action);flood_kernel.resume();}
        }
        if (mwpm.active_tree_count() || mwpm.node_arena.allocated.size()!=mwpm.node_arena.available.size()) {
            mwpm.reset();
            throw std::logic_error("Window fragment has no perfect matching");
        }
        for (const auto& bucket:f.queue.bit_buckets)
            for (const auto& ev:bucket)
                if (ev.tentative_event_type==LOOK_AT_NODE) ev.data_look_at_node->node_event_tracker.clear();
        f.queue.clear();flood_kernel.suspend();
    }

    void onehop_team(Component& component) {
        auto& decoder=component.mwpm.predecoder;auto seeds=decoder.seed_view.storage;
        const uint32_t n=seeds.size(),k=helpers.size()+1;
        auto& g=*component.seed_grid;
        auto& active=g.predecode.active;auto& offsets=g.predecode.offsets;
        portions.resize(k);partition.resize(n);
        bool cross=false;
        for(uint32_t q=0;q<k;++q) {
            auto& part=portions[q];part.topology=&one_hop;part.grid=&g;part.seeds=seeds;
            part.begin=n*q/k;part.end=n*(q+1)/k;part.indices.clear();
            std::fill(partition.begin()+part.begin,partition.begin()+part.end,q);
        }
        for(uint32_t q=1;q<k;++q) {
            const int t=(*time_of)[input[portions[q].begin]];
            for(int i=portions[q].begin-1;i>=0 && (*time_of)[input[i]]>=t-1;--i) {
                auto c=seeds[i].cell;auto mask=one_hop.occupied(active.data(),c);
                for(;mask;mask&=mask-1) {
                    auto j=active[c+offsets[std::countr_zero(mask)]]-1;
                    if(partition[i]==partition[j])continue;
                    cross=true;uint8_t assigned=partition[i];
                    flood_group.clear();flood_group.push_back(i);partition[i]=255;
                    for(size_t h=0;h<flood_group.size();++h) {
                        auto cell=seeds[flood_group[h]].cell;auto m=one_hop.occupied(active.data(),cell);
                        for(;m;m&=m-1) {
                            auto rank=active[cell+offsets[std::countr_zero(m)]]-1;
                            if(partition[rank]!=255){partition[rank]=255;flood_group.push_back(rank);}
                        }
                    }
                    for(auto rank:flood_group)partition[rank]=assigned;
                    break;
                }
            }
        }
        if(cross)for(uint32_t i=0;i<n;++i) portions[partition[i]].indices.push_back(i);
        for(auto& part:portions)part.indexed=cross;
        for(size_t q=1;q<k;++q)helpers[q-1]->start(detail::OneHopPart::execute,&portions[q]);
        std::exception_ptr error;
        try{portions[0].run();}catch(...){error=std::current_exception();}
        for(auto* helper:helpers)try{helper->join();}catch(...){error=std::current_exception();}
        if(error)std::rethrow_exception(error);
        size_t matched=0;for(auto& p:portions)matched+=p.matched;
        decoder.complete=matched==seeds.size();decoder.result_pending=decoder.complete;
    }

    void build_provisional() {
        using Seed=beyond_blossom::structured::PredecodeSeed;
        partial_ids.clear();partial_ranks.clear();partial_uncertain.clear();partial_carry.clear();partial_far.clear();
        partial_position.resize(seed_records.size());partial_packed=partial_coverage=0;
        const bool always_direct=max_edge<int64_t(2)*min_edge;
        for(size_t i=0;i<seed_records.size();++i) {
            const auto& s=seed_records[i];
            if(s.mate==Seed::UNMATCHED || s.mate<i)continue;
            int id=seed_edge(s);
            if(!always_direct && (*helper_edges)[id].w>=int64_t(2)*min_edge) {
                partial_position[i]=-1;partial_uncertain.push_back(i);continue;
            }
            partial_position[i]=partial_ids.size();partial_ids.push_back(id);partial_ranks.push_back(i);
            const auto& e=(*helper_effect)[id];
            partial_packed+=e.weight_and_observable;partial_coverage|=e.time_crossings;
            if(e.carry>=0)partial_carry.push_back(e.carry);
            if(id>=far_first_edge)partial_far.push_back(id);
        }
        if(proposed && !shared_witness) {
            auto& c=*proposed;
            for(auto u:input)if(u>=uint32_t(split))c.add(u-split,u<uint32_t(stable_begin) || u>=uint32_t(stable_end));
            for(size_t k=0;k<c.dirty.size();++k) {
                int u=c.dirty[k]+split;const auto& row=(*shapes)[(*shape_at)[u]];
                for(int j=0;j<row.count;++j) {
                    int v=u+row.delta[j]-split;
                    if(v>=0 && c.stable(v))c.mark(v);
                }
            }
            raw_dirty=c.dirty.size();raw_marked=true;
        }
    }

    void native_solve(Component& component, const std::vector<Edge>& edges,const EffectView& effect,const std::vector<SeedAddress>& route,bool record) {
        using namespace beyond_blossom::structured;
        auto& mwpm = component.mwpm;
        flood_kernel.activate(&mwpm.flooder.queue.cur_time,one_hop);
        // Prepare this CSS component on its owning CPU. Preserve the sorted
        // detector order of the incoming sparse syndrome.
        if(was16)for(const auto& seed:seed_records)ranks16[seed.cell]=0;
        was16=rank16_enabled && (stream ? stream->held.size()+stream->flips.size()+stream->next.size() : joined_input ? joined_input->size() : input.size())<UINT16_MAX && !previous && !next && helpers.empty();
        if(one_hop.supports_cached_seeds() && mwpm.predecoder.has_live_cell_state()) {
            for(const auto& s:seed_records) component.seed_grid->predecode.active[s.cell]=0;
            mwpm.predecoder.finish_cell_state_clear();
        }
        mwpm.predecoder.reset();
        seed_records.clear();
        auto* grid = component.seed_grid;
        auto add=[&](const SeedAddress& a) {
            seed_records.emplace_back(PredecodeSeed{a.local(),a.cell});
            seed_records.back().grid=grid;
            if(was16)ranks16[a.cell]=seed_records.size();
            else grid->predecode.active[a.cell]=seed_records.size();
        };
        if(stream) {
            input.clear();ignored=0;
            const auto& r=*stream;
            auto accept=[&](uint32_t id) {
                auto u=id-r.base;
                if(reusable && u<uint32_t(split) && reusable->stable(u)){++ignored;return;}
                input.push_back(u);add(route[u]);
            };
            auto i=r.held.begin(),j=r.flips.begin();
            while(i!=r.held.end() && j!=r.flips.end()) {
                if(*i<*j)accept(*i++);
                else if(*j<*i)accept(*j++);
                else {++i;++j;}
            }
            for(;j!=r.flips.end();++j)accept(*j);
            for(;i!=r.held.end();++i)accept(*i);
            for(auto id:r.next) {
                auto u=id-r.base;input.push_back(u);add(route[u]);
            }
        } else if(fuse_input && joined_input && !peel) {
            input.clear();ignored=0;
            for(auto u:*joined_input) {
                auto a=route[u];if(a.css()!=component_id)continue;
                if(reusable && u<uint32_t(split) && reusable->stable(u)){++ignored;continue;}
                input.push_back(u);add(a);
            }
        } else for(auto u:input)add(route[u]);
        mwpm.predecoder.bind_seeds_inactive(seed_records);
        if(!was16)mwpm.predecoder.publish_cell_state();
        applied=raw_dirty=0;raw_marked=false;
        if(bounded_prefix)poison.clear();
        arrivals.clear(); far_edges.clear(); long_selected.clear();ambiguous_at.clear();rejected=false;reuse_conflict=false;
        selected.clear();
        packed = coverage = 0;
        carry.clear();
        auto& view = mwpm.predecoder.seed_view;
        if (view.empty()) return;
        uint32_t divide=0;
        size_t matched_cache=0;
        frozen.clear();
        if (one_hop.supports_cached_seeds() && (previous || next))
            divide=std::lower_bound(input.begin(),input.end(),uint32_t(split))-input.begin();
        if (previous && one_hop.supports_cached_seeds()) {
            // The old lookahead block becomes the new commit block. Components
            // touching either interface can change their native one-hop duals.
            // A removed carry defect can disconnect its old neighbors, so also
            // invalidate seeds one layer inward from both interfaces.
            frozen.assign(divide,1); dirty.clear();
            for(uint32_t i=0;i<divide;++i) if(input[i]<uint32_t(early_end) || input[i]>=uint32_t(late_start)) {
                frozen[i]=0;dirty.push_back(i);
            }
            auto& active=grid->predecode.active; auto& offsets=grid->predecode.offsets;
            for(size_t k=0;k<dirty.size();++k) {
                const auto& seed=seed_records[dirty[k]];
                auto bits=grid->present[seed.cell] & ~grid->boundary_mask[seed.cell];
                for(;bits;bits&=bits-1) {
                    int slot=std::countr_zero(unsigned(bits));
                    uint32_t rank=active[seed.cell+offsets[slot]]-1;
                    if(rank<divide && frozen[rank]) {frozen[rank]=0;dirty.push_back(rank);}
                }
            }
            for(uint32_t i=0;i<divide;++i) if(frozen[i]) {
                auto& seed=seed_records[i]; auto c=previous[input[i]];
                seed.radius=c.radius;
                if(c.slot!=255) {
                    seed.match_slot=c.slot&15;
                    seed.mate=c.slot&16 ? PredecodeSeed::BOUNDARY : active[seed.cell+offsets[seed.match_slot]]-1;
                    ++matched_cache;
                }
            }
        }
        if(parallel_pre && !helpers.empty() && !previous && one_hop.supports_cached_seeds() && seed_records.size()>=size_t(helper_threshold))
            onehop_team(component);
        else one_hop.run(*component.seed_grid,mwpm.predecoder,frozen,matched_cache,was16 ? ranks16.data() : nullptr);
        if(next && one_hop.supports_cached_seeds()) for(uint32_t i=divide;i<input.size();++i) {
            auto& seed=seed_records[i];
            uint8_t slot=seed.mate==PredecodeSeed::UNMATCHED ? 255 : seed.match_slot;
            if(seed.mate==PredecodeSeed::BOUNDARY) slot|=16;
            next[input[i]-split]={uint32_t(seed.radius),slot};
        }
        const bool assist=parallel_provisional && !helpers.empty() && !mwpm.predecoder.complete && !peel;
        if(!mwpm.predecoder.complete) {
            if(assist) {
                helper_edges=&edges;helper_effect=&effect;
                helpers[0]->start([](void* self){static_cast<Lane*>(self)->build_provisional();},this);
            }
            std::exception_ptr error;
            try {
                mwpm.import_packed_predecode_state();
                if(record || reusable || proposed || need_arrivals || peel || flood_kernel.uses_events()) run_and_record(component,record);
                else mwpm.process_bound_timeline(false,true,true);
            } catch(...) {error=std::current_exception();}
            if(assist) try{helpers[0]->join();}catch(...){error=std::current_exception();}
            if(error)std::rethrow_exception(error);
        }
        auto& pool = *mwpm.flooder.regions;
        auto seeds = view.storage;
        auto& pairs = mwpm.flooder.match_edges;
        pairs.clear();
        const bool complete = mwpm.predecoder.complete;
        if (!complete) {
            if (!pool.has_borrowed_seeds())
                throw std::logic_error("Packed window solve requires BB's bound seed pool");
            changed.assign(seeds.size(),0);
            for (auto id : pool.changed_initial_seeds()) {
                size_t i = id-1;
                changed[i] = true;
                if (seeds[i].mate < seeds.size()) changed[seeds[i].mate] = true;
            }
        }
        bool aggregate_fit=aggregate_terminal && metric_ok && !record && !proposed && !capture_whole &&
                           !peel && !slab && !bounded_prefix && helpers.empty();
        if(aggregate_fit) {
            for(size_t i=0;i<input.size();++i) {
                auto tag=(*metric_ok)[input[i]];
                if(!tag || (tag==2 && (seeds[i].mate==PredecodeSeed::BOUNDARY || (!complete && changed[i])))) {
                    aggregate_fit=false;break;
                }
            }
        }
        if(aggregate_fit) {
            beyond_blossom::MatchingResult result{};
            for(size_t i=0;i<seeds.size();++i) {
                const auto& z=seeds[i];if(z.mate==PredecodeSeed::UNMATCHED || z.mate<i)continue;
                result.weight+=grid->weights[z.cell][z.match_slot];result.obs_mask^=grid->observables[z.cell][z.match_slot];
            }
            if(complete) {
                mwpm.predecoder.result_pending=false;
            } else {
                mwpm.predecoder.result=result;
                if(!mwpm.try_extract_borrowed_seed_result<false>(result))
                    throw std::logic_error("Missing native borrowed seed state in terminal metric extraction");
            }
            packed=uint64_t(result.weight)|(uint64_t(result.obs_mask&1)<<63);++aggregate_used;return;
        }
        const bool always_direct = max_edge < int64_t(2)*min_edge;
        if(assist) {
            selected.swap(partial_ids);carry.swap(partial_carry);far_edges.swap(partial_far);
            packed=partial_packed;coverage=partial_coverage;
            for(size_t i=0;i<seeds.size();++i) if(changed[i]) {
                const auto& seed=seeds[i];
                if(seed.mate>=i && seed.mate!=PredecodeSeed::UNMATCHED && partial_position[i]>=0) {
                    int pos=partial_position[i],id=selected[pos];
                    const auto& e=effect[id];packed-=e.weight_and_observable;
                    if(e.carry>=0)carry.push_back(e.carry);
                    partial_position[partial_ranks.back()]=pos;partial_ranks[pos]=partial_ranks.back();
                    partial_ranks.pop_back();selected[pos]=selected.back();selected.pop_back();
                }
                auto& node=mwpm.flooder.graph.node(seed.detector_id);
                if(node.region_that_arrived) mwpm.shatter_blossom_and_extract_match_edges(node.top_region(),pairs);
            }
            for(auto i:partial_uncertain) if(!changed[i]) {
                const auto& seed=seeds[i];auto* from=&mwpm.flooder.graph.node(seed.detector_id);
                auto* to=seed.mate==PredecodeSeed::BOUNDARY ? nullptr : &mwpm.flooder.graph.node(seeds[seed.mate].detector_id);
                pairs.push_back({from,to,0});
            }
            applied=selected.size();
        } else for (size_t i=0;i<seeds.size();++i) {
            const auto& seed = seeds[i];
            if (!complete && changed[i]) {
                auto& node = mwpm.flooder.graph.node(seed.detector_id);
                if (node.region_that_arrived)
                    mwpm.shatter_blossom_and_extract_match_edges(node.top_region(),pairs);
            } else if (seed.mate >= i) {
                // Untouched imported seeds still use exactly the one-hop
                // predecoder's edge. Use its proven direct minimum when unique.
                int id = seed_edge(seed);
                if (always_direct || edges[id].w < int64_t(2)*min_edge) {
                    selected.push_back(id);
                } else {
                    auto* from = &mwpm.flooder.graph.node(seed.detector_id);
                    auto* to = seed.mate == PredecodeSeed::BOUNDARY ? nullptr :
                        &mwpm.flooder.graph.node(seeds[seed.mate].detector_id);
                    pairs.push_back({from,to,0});
                }
            }
        }
        if (complete) {
            mwpm.predecoder.result_pending = false;
        } else {
            for (size_t i=0;i<seeds.size();++i) {
                component.seed_grid->collision_states[seeds[i].cell] = {0, NO_REGION};
                pool.finish_borrowed_seed(RegionId(i+1));
            }
            pool.finish_borrowed_seeds();
            pool.mark_completed_shot();
        }
        if (rejected) return;
        for (const auto& match : pairs) {
            const auto* a = match.loc_from;
            const auto* b = match.loc_to;
            if(!b && bounded_prefix && std::find(poison.begin(),poison.end(),int(component.global_detectors[a->detector_id]))!=poison.end())continue;
            int slot = -1;
            if (b) {
                const int diff = int(b->grid_cell) - int(a->grid_cell) + shift;
                if (unsigned(diff) < slot_for_offset.size())
                    slot = slot_for_offset[diff];
            } else {
                const auto mask = a->grid_component->boundary_mask[a->grid_cell];
                if (mask) slot = std::countr_zero(mask);
            }
            if (slot >= 0) {
                int id = slot_edge(a->grid_cell * cell_stride + slot);
                // Strict bound: a two-or-more-edge alternative costs >=2*wmin.
                // The slot for a boundary match must actually terminate there.
                if (id && (b == nullptr) == (edges[id].v < 0) && edges[id].w < int64_t(2)*min_edge) {
                    selected.push_back(id);
                    continue;
                }
            }
            const int src=component.global_detectors[a->detector_id];
            const int dst=b ? int(component.global_detectors[b->detector_id]) : -1;
            const int t=(*time_of)[src], t2=b ? (*time_of)[dst] : t;
            const size_t small_start=selected.size();
            auto remember_long=[&] {
                if (!proposed && !slab && !capture_whole) return;
                int64_t length=0;
                for (size_t j=small_start;j<selected.size();++j) {
                    int edge=selected[j];long_selected.push_back(edge);length+=edges[edge].w;
                }
                if(capture_whole)return;
                const int need=int(length/min_edge)+1;
                if(slab) {
                    if(std::min(t,slab_width-1-t)<need) ambiguous_at.push_back(src);
                    if(dst>=0 && std::min(t2,slab_width-1-t2)<need) ambiguous_at.push_back(dst);
                    return;
                }
                if (src>=split && std::min(t-stable_t,2*stable_t-1-t)<need) ambiguous_at.push_back(src);
                if (dst>=split && std::min(t2-stable_t,2*stable_t-1-t2)<need) ambiguous_at.push_back(dst);
            };
            const int short_key=short_paths.index(a->grid_cell,b ? int(b->grid_cell)-int(a->grid_cell) : 0,!b);
            if(const auto* path=short_paths.find(short_key)) {
                const int origin=a->grid_cell*cell_stride;
                for(int k=0;k<path->count;++k) selected.push_back(slot_edge(origin+path->slot[k]));
                remember_long();continue;
            }
            const int margin=std::min({t-bulk_start,bulk_end-t,t2-bulk_start,bulk_end-t2});
            uint64_t relative=0;
            if (margin>=2) {
                unsigned x=(src-bulk_base)%detector_stride;
                relative=(uint64_t(x)<<32)|(b ? uint32_t(dst-src) : uint32_t(INT32_MIN));
                auto it=translated.find(relative);
                if (it!=translated.end() && it->second.radius<=margin) {
                    int delta=(t-it->second.time)*edge_stride;
                    for (int edge:it->second.edges) selected.push_back(edge+delta);
                    remember_long();continue;
                }
            }
            const uint64_t key = (uint64_t(a->detector_id)<<32) | (b ? uint32_t(b->detector_id) : UINT32_MAX);
            auto hit = path_cache.find(key);
            if (hit != path_cache.end()) {
                selected.insert(selected.end(),hit->second.begin(),hit->second.end());
                remember_long();continue;
            }
            const size_t start = selected.size();
            detail::ShortPathCache::Path short_path;
            mwpm.search_flooder.iter_edges_on_shortest_path_from_middle(a->detector_id,
                b ? b->detector_id : SIZE_MAX, [&](const SearchGraphEdge& e) {
                    int slot_id=e.detector_node->grid_cell*cell_stride+e.neighbor_index;
                    selected.push_back(slot_edge(slot_id));
                    if(short_path.count<2) short_path.slot[short_path.count]=slot_id-int(a->grid_cell*cell_stride);
                    ++short_path.count;
                });
            remember_long();
            if(short_key>=0 && short_path.count<=2) {
                int64_t w=0;for(size_t i=start;i<selected.size();++i) w+=edges[selected[i]].w;
                if(w<3*int64_t(min_edge)) {short_paths.insert(short_key,short_path);continue;}
            }
            if (margin>=2) {
                int64_t distance=0;
                for (size_t k=start;k<selected.size();++k) distance+=edges[selected[k]].w;
                // Any competing path of this cost stays inside this many
                // ordinary graph steps of its endpoint. One extra time layer
                // preserves incident stencil rows, including backward edges.
                int radius=int(distance/min_edge)+1;
                if (radius<=margin && translated.size()<cache_limit) {
                    translated.try_emplace(relative,TranslatedPath{t,radius,{selected.begin()+start,selected.end()}});
                    continue;
                }
            }
            if (path_cache.size() < cache_limit)
                path_cache.try_emplace(key, selected.begin()+start, selected.end());
        }
    }

    void classify(Component& component,const std::vector<SeedAddress>& route,const std::vector<Edge>& edges) {
        const auto& offsets=component.seed_grid->predecode.offsets;
        trivial.clear();trivial_at.assign(raw_input.size(),0);
        for(uint32_t i=0;i<raw_input.size();++i) raw_rank[route[raw_input[i]].cell]=i+1;
        for(uint32_t i=0;i<raw_input.size();++i) {
            if(trivial_at[i])continue;
            auto cell=route[raw_input[i]].cell;
            auto mask=one_hop.occupied(raw_rank.data(),cell);
            uint32_t mate=UINT32_MAX;
            int slot;
            if(!mask) {
                auto boundary=one_hop.boundary(cell);if(!boundary)continue;
                slot=std::countr_zero(boundary);
                if(one_hop.weight(cell,slot)!=one_hop.min_weight(cell))continue;
            } else {
                if(mask&(mask-1))continue;
                slot=std::countr_zero(mask);
                auto other=cell+offsets[slot];mate=raw_rank[other]-1;
                if(mate<=i || one_hop.occupied(raw_rank.data(),other)!=(uint16_t{1}<<(slot^1)))continue;
                if(one_hop.weight(cell,slot)>one_hop.min_weight(cell)+one_hop.min_weight(other))continue;
            }
            int id=slot_edge(cell*cell_stride+slot);
            if(edges[id].w>=int64_t(2)*min_edge) continue;
            trivial.push_back({i,mate,id,true});trivial_at[i]=trivial.size();
            if(mate!=UINT32_MAX)trivial_at[mate]=trivial.size();
        }
        peel_candidates+=trivial.size();
    }

    // Retire only old occupied components touched by a changed input or by a
    // fresh flood. The remaining witness still partitions the native event
    // history. All paths stored in the old bank use its absolute base.
    void reopen_at(int u) {
        if(!reusable || u<0 || u>=split)return;
        auto touch=[&](int v) {
            if(v>=0 && v<split && reusable->stable(v)) {
                reusable->membership[v]=reusable->epoch+1;
                activated.push_back(v);
            }
        };
        touch(u);
        const auto& row=(*shapes)[(*shape_at)[u]];
        for(int j=0;j<row.count;++j)touch(u+row.delta[j]);
    }
    void expand_reopened_component() {
        for(size_t k=0;k<activated.size();++k) {
            int u=activated[k];
            const auto& row=(*shapes)[(*shape_at)[u]];
            for(int j=0;j<row.count;++j) {
                int v=u+row.delta[j];
                if(v>=0 && v<split && reusable->stable(v)) {
                    reusable->membership[v]=reusable->epoch+1;
                    activated.push_back(v);
                }
            }
        }
    }
    void finish_reopening() {
        expand_reopened_component();
        if(!activated.empty()) {
            reusable->reopened=true;
            reusable->packed=0;
            size_t n=0;
            for(int id:reusable->edge_ids) {
                const auto& e=(*reusable->physical)[id];
                if(!reusable->stable(e.u-reusable->origin))continue;
                reusable->packed+=uint64_t(e.w)|(uint64_t(e.obs)<<63);
                reusable->edge_ids[n++]=id;
            }
            reusable->edge_ids.resize(n);
            activated.clear();
        }
    }

    void solve(Component& component,const std::vector<Edge>& edges,const EffectView& effect,
               const std::vector<SeedAddress>& route,bool record=false,int retry=0) {
        if(joined_input && (!fuse_input || peel)) {
            input.clear();ignored=0;
            for(auto u:*joined_input) {
                const auto route_u=route[u];
                if(route_u.css()!=component_id) continue;
                if(reusable && u<uint32_t(split) && reusable->stable(u)) { ++ignored;continue; }
                input.push_back(u);
            }
        }
        if(peel && !previous && !next && !input.empty()) {
            raw_input.swap(input);classify(component,route,edges);
            const auto& grid=*component.seed_grid;
            int attempt=0;
            while(true) {
                input.clear();
                for(size_t i=0;i<raw_input.size();++i) {
                    auto tag=trivial_at[i];
                    if(!tag || !trivial[tag-1].on)input.push_back(raw_input[i]);
                }
                native_solve(component,edges,effect,route,record);
                if(rejected)break;
                bool retry=false;
                auto reactivate=[&](uint32_t rank) {
                    if(!rank)return;
                    auto t=trivial_at[rank-1];
                    if(t && trivial[t-1].on){trivial[t-1].on=false;retry=true;}
                };
                for(auto u:arrivals) {
                    auto cell=route[u].cell;
                    reactivate(raw_rank[cell]);
                    auto mask=one_hop.occupied(raw_rank.data(),cell);
                    for(;mask;mask&=mask-1) reactivate(raw_rank[cell+grid.predecode.offsets[std::countr_zero(mask)]]);
                }
                if(!retry)break;
                ++peel_replays;
                if(++attempt==2) for(auto& t:trivial)t.on=false;
            }
            input.swap(raw_input);
            for(auto u:input) raw_rank[route[u].cell]=0;
            for(const auto& t:trivial)if(t.on)selected.push_back(t.edge);
        } else native_solve(component,edges,effect,route,record);
        if(rejected)return;
        if(reusable && granular) {
            for(int u:arrivals)reopen_at(u);
            if(!activated.empty()) {
                finish_reopening();
                if(retry==2)reusable=nullptr;
                if(proposed)proposed->start();
                solve(component,edges,effect,route,record,retry+1);
                return;
            }
        } else if(reusable) {
            for(int u:arrivals) {
                if (u>=split) continue;
                if(reusable->stable(u)) {reuse_conflict=true;break;}
                const auto& row=(*shapes)[(*shape_at)[u]];
                for(int j=0;j<row.count;++j) {
                    int v=u+row.delta[j];
                    if(v<split && reusable->stable(v)) {reuse_conflict=true;break;}
                }
                if(reuse_conflict) break;
            }
        }
        if(proposed && !shared_witness) {
            auto& cache=*proposed;
            auto add=[&](int u) {if(u>=split)cache.add(u-split,u<stable_begin || u>=stable_end);};
            if(!raw_marked)for(auto u:input) add(u);
            for(auto u:arrivals) add(u);
            for(int id:long_selected) {const auto& e=edges[id];add(e.u);add(e.v);}
            for(int u:ambiguous_at) cache.add(u-split,true);
            if(raw_marked) {
                auto connect=[&](int u) {
                    if(u<split || !cache.stable(u-split))return;
                    const auto& row=(*shapes)[(*shape_at)[u]];
                    for(int j=0;j<row.count;++j) {
                        int v=u+row.delta[j]-split;
                        if(v>=0 && cache.membership[v]==cache.epoch+1) {cache.mark(u-split);break;}
                    }
                };
                for(auto u:arrivals)connect(u);
                for(int id:long_selected){connect(edges[id].u);connect(edges[id].v);}
            }
            for(size_t k=raw_dirty;k<cache.dirty.size();++k) {
                int u=cache.dirty[k]+split;
                const auto& row=(*shapes)[(*shape_at)[u]];
                for(int j=0;j<row.count;++j) {
                    int v=u+row.delta[j]-split;
                    if(v>=0 && cache.stable(v)) cache.mark(v);
                }
            }
        }
        if(compact_actions && !applied && !shared_witness) {
            auto* save=proposed;
            for(int id:selected) {
                uint32_t a=(*compact_actions)[id],tag=(a>>7)&127;
                uint64_t weight=action_values[a&127];
                if(id<first_uncommitted) {
                    packed+=weight;
                    if(tag==1){int target=effect.carry_id(id);if(target>=0)carry.push_back(target);}
                } else if(save && save->stable(a>>14)) {
                    save->packed+=weight;save->edge_ids.push_back(id);
                }
                coverage|=crossing_bit[tag];
                if(id>=far_first_edge)far_edges.push_back(id);
            }
            return;
        }
        if(actions && !applied && !shared_witness) {
            auto* save=proposed;
            for(int id:selected) {
                const auto& a=(*actions)[id];
                if(id<first_uncommitted)packed+=a.weight_obs;
                else if(save && save->stable(a.relative)) {
                    save->packed+=a.weight_obs;
                    save->edge_ids.push_back(id);
                }
                if(a.flags) {
                    coverage|=crossing_bit[a.flags>>24];
                    if(auto local=a.flags&0xffffffu)carry.push_back(split+local-1);
                }
                if(id>=far_first_edge)far_edges.push_back(id);
            }
            return;
        }
        for(size_t k=applied;k<selected.size();++k) {
            int id=selected[k];const auto& e=effect[id];
            packed+=e.weight_and_observable;coverage|=e.time_crossings;
            if(e.carry>=0)carry.push_back(e.carry);
            if(id>=far_first_edge)far_edges.push_back(id);
        }
        if(proposed && !shared_witness) {
            for(int id:selected) {
                if(id<first_buffer_edge)continue;
                const auto& edge=edges[id];
                if(proposed->stable(edge.u-split)) {
                    proposed->packed+=uint64_t(edge.w)|(uint64_t(edge.obs)<<63);
                    proposed->edge_ids.push_back(id);
                }
            }
        }
    }
};

class WindowPlan {
public:
    using Decoder=beyond_blossom::structured::ComponentDecoder;
    std::vector<std::unique_ptr<Decoder>> replicas;
    int css_count=0,shards=1;
    std::vector<uint8_t> owner,home,seam,reopened;
    std::vector<int> changed_cells;
    std::vector<std::array<int,12>> neighbors;
    std::vector<uint8_t> degrees;
    std::vector<NeighborShape> shapes;
    std::vector<uint16_t> shape_at;
    std::vector<int> search, nearby, nearby_start;
    std::vector<uint8_t> time_seam;
    int hops=1;bool balance=false,quiet=false,odd_merge=false;
    int geom=0;
    std::array<std::vector<uint8_t>,2> around;
    std::array<int,2> around_center{};
    std::vector<int> fringe,union_parent,union_size;
    struct RawGroup {int begin,end;uint8_t home;bool odd;};
    std::vector<RawGroup> raw_groups;
    std::vector<uint32_t> local_group;
    std::vector<int> raw_members,time_count,cuts;
    std::vector<Edge> physical{{}}; // local IDs, index 0 denotes no edge
    std::vector<bool> artificial{false};
    std::vector<Lane> lanes;
    std::vector<SeedAddress> route;
    std::vector<int> time;
    int width, commit_limit, far_limit;
    uint64_t coverage_needed = uint64_t{1}<<63;
    EffectView effects;
    std::vector<EdgeAction> actions;
    std::vector<uint32_t> compact_actions;
    std::array<uint64_t,128> action_values{};

    // The far-time cut turns outgoing edges into temporary boundary edges at
    // their original cost. The past side is closed: cross-past edges have
    // already been assigned to an earlier commit.
    WindowPlan(const Graph& g, int start, int end, size_t worker_count,bool subdomain=false) {
        const int base = g.offset(start);
        const int n = g.offset(end) - base;
        width = end-start;
        const bool final = end == g.rounds+1;
        commit_limit = subdomain ? 0 : (final ? n : g.offset(start+g.distance)-base);
        if (!final)
            for (int t=g.distance-1;t<width-1;++t)
                coverage_needed |= uint64_t{1} << ((t-g.distance+1)%63);
        std::unordered_map<uint64_t, LocalEdge> labels;
        time.resize(n);
        beyond_blossom::BackendUserGraph local(n, 1);
        beyond_blossom::StaticGridSpec spec{
            size_t(g.distance), size_t(end - start - 1), true, {}, {}};
        auto simd=std::getenv("SBB_WINDOW_SIMD");
        if (simd) {
            std::string_view mode(simd);
            if (mode=="avx2") spec.simd=beyond_blossom::GridSimd::avx2;
            if (mode=="avx512") spec.simd=beyond_blossom::GridSimd::avx512;
            if (mode=="avx512vl") spec.simd=beyond_blossom::GridSimd::avx512vl;
        }
        for (int t = start; t < end; ++t) {
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                time[u-base] = t-start;
                auto xy = g.xy(u);
                spec.coordinates.push_back({xy[0], xy[1], t - start});
            }
            g.for_layer(t, [&](Edge e) {
                if (e.v >= 0 && e.u > e.v) std::swap(e.u, e.v);
                int u = e.u - base;
                if (u < 0 || u >= n)
                    throw std::logic_error("Layer does not own the earlier endpoint");
                bool cut = e.v >= base + n;
                int v = cut || e.v < 0 ? -1 : e.v - base;
                if (v < -1 || (e.w & 1) || e.w <= 0)
                    throw std::invalid_argument("Expected positive even edge costs and ordered layers");
                LocalEdge label{e.w, cut ? 0 : e.obs, cut};
                auto [it, fresh] = labels.emplace(edge_key(u, v), label);
                if (!fresh) {
                    if (v >= 0) throw std::logic_error("Duplicate ordinary window edge");
                    // A physical and several temporary boundaries may coincide.
                    // Preserve the cheapest edge, preferring physical on ties.
                    auto& old = it->second;
                    if (e.w < old.w || (e.w == old.w && !cut)) old = label;
                }
                if (v >= 0) {
                    local.add_or_merge_edge(u, v, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                            e.w / 2, -1);
                }
            });
        }
        if(subdomain && start>0) g.for_layer(start-1,[&](Edge edge) {
            if(edge.v<base || edge.v>=base+n) return;
            auto [it,new_edge]=labels.try_emplace(edge_key(edge.v-base,-1),LocalEdge{edge.w,0,true});
            if(!new_edge && edge.w<it->second.w) it->second={edge.w,0,true};
        });
        for (int u = 0; u < n; ++u) {
            auto it = labels.find(edge_key(u, -1));
            if (it == labels.end()) continue;
            const auto& e = it->second;
            local.add_or_merge_boundary_edge(u, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                             e.w / 2, -1);
        }
        auto add_replica=[&] {
            auto d=std::make_unique<Decoder>(local,spec,beyond_blossom::NUM_DISTINCT_WEIGHTS,true,true);
            d->initialize_serial_seed_storage();
            replicas.push_back(std::move(d));
        };
        add_replica();
        css_count=replicas.front()->components().size();
        shards=std::max(1, int(worker_count+1)/css_count);
        if (shards*css_count>63) throw std::invalid_argument("At most 63 window workers");
        for (int i=1;i<shards;++i) add_replica();
        std::unordered_map<uint64_t,int> index;
        index.reserve(labels.size());
        if(auto v=std::getenv("SBB_WINDOW_SPARSE_EFFECTS");v && std::atoi(v))
            effects.bind(physical,time,artificial,commit_limit,g.distance,final);
        std::vector<uint64_t> keys;
        keys.reserve(labels.size());
        for (const auto& [key,label] : labels) keys.push_back(key);
        std::sort(keys.begin(),keys.end());
        for (auto key : keys) {
            const auto& label = labels.at(key);
            index.emplace(key, int(physical.size()));
            const int u=int(key>>32),v=int(uint32_t(key));
            physical.push_back({u,v,label.w,label.obs});
            artificial.push_back(label.artificial);
            CommitEffect e;
            if (u < commit_limit) {
                if (label.artificial) throw std::logic_error("Committing a temporary boundary edge");
                e.weight_and_observable = uint64_t(label.w) | (uint64_t(label.obs)<<63);
                if (v >= commit_limit) e.carry=v;
            }
            if (!final && v>=0 && time[u]!=time[v] && time[u]>=g.distance-1)
                e.time_crossings |= uint64_t{1} << ((time[u]-g.distance+1)%63);
            if (label.artificial) e.time_crossings |= uint64_t{1}<<63;
            effects.push_back(e);
        }
        route.resize(n);
        if(std::getenv("SBB_WINDOW_STRIPES")) reopened.resize(n);
        lanes.reserve(shards*css_count);
        for (auto& replica:replicas) for (auto& component : replica->components()) {
            for (uint32_t i=0;i<component.global_detectors.size();++i) {
                const int global=component.global_detectors[i];
                route[global]={uint32_t(2*i+lanes.size()%css_count),uint32_t(component.mwpm.flooder.graph.node(i).grid_cell)};
            }
            lanes.emplace_back(component,index,physical);
            lanes.back().component_id=(lanes.size()-1)%css_count;
        }
        const int far_begin=std::max(start,end-4);
        far_limit=g.offset(far_begin+1)-base;
        auto first_edge=[&](int t) {
            return int(std::lower_bound(physical.begin()+1,physical.end(),g.offset(t)-base,
                [](const Edge& e,int det){ return e.u<det; })-physical.begin());
        };
        if(auto v=std::getenv("SBB_WINDOW_ACTIONS");v && std::atoi(v) && n<1<<24) {
            int split=g.offset(std::min(start+g.distance,end))-base;
            actions.reserve(physical.size());actions.push_back({});
            for(size_t i=1;i<physical.size();++i) {
                const auto& e=physical[i];const auto& effect=effects[i];
                uint32_t flags=effect.carry<0 ? 0u : uint32_t(1+effect.carry-split);
                if(auto mask=effect.time_crossings)flags|=uint32_t(1+std::countr_zero(mask))<<24;
                actions.push_back({uint64_t(e.w)|(uint64_t(e.obs)<<63),e.u-split,flags});
            }
        }
        if(auto cfg=std::getenv("SBB_WINDOW_ACTIONS");cfg && std::atoi(cfg)>=2 && !actions.empty()) {
            std::map<uint64_t,uint32_t> weights;
            compact_actions.reserve(actions.size());compact_actions.push_back(0);
            for(size_t id=1;id<actions.size();++id) {
                const auto& a=actions[id];
                auto [it,first]=weights.try_emplace(a.weight_obs,weights.size());
                if(it->second>=128 || a.relative>=(1<<18)) {compact_actions.clear();break;}
                auto tag=a.flags>>24;
                if((a.flags&0xffffffu) && tag!=1){compact_actions.clear();break;}
                action_values[it->second]=a.weight_obs;
                compact_actions.push_back((uint32_t(std::max(0,a.relative))<<14)|(tag<<7)|it->second);
            }
            if(!compact_actions.empty()){actions.clear();actions.shrink_to_fit();}
        }
        int first=0,last=0;
        for (int l=start;l<end;) {
            int r=l+1;
            while (r<end && g.layer_type(r)==g.layer_type(l)) ++r;
            if (r-l>last-first) { first=l;last=r; }
            l=r;
        }
        for (auto& lane:lanes) {
            lane.far_first_edge=final ? INT32_MAX : first_edge(far_begin);
            lane.time_of=&time;
            lane.split=g.offset(std::min(start+g.distance,end))-base;
            lane.first_buffer_edge=first_edge(std::min(start+g.distance,end));
            if(!actions.empty())lane.actions=&actions;
            if(!compact_actions.empty()){lane.compact_actions=&compact_actions;lane.action_values=action_values.data();}
            lane.first_uncommitted=subdomain ? 0 : final ? physical.size() : lane.first_buffer_edge;
            lane.early_end=g.offset(std::min(start+2,end))-base;
            lane.late_start=g.offset(std::min(start+g.distance-2,end))-base;
            if (last-first>=5) {
                lane.bulk_start=first-start+1; lane.bulk_end=last-start-2;
                lane.bulk_base=g.offset(first)-base;
                lane.detector_stride=g.offset(first+1)-g.offset(first);
                lane.edge_stride=first_edge(first+2)-first_edge(first+1);
            }
        }
        bool reuse=std::getenv("SBB_WINDOW_REUSE") && std::atoi(std::getenv("SBB_WINDOW_REUSE"))!=0;
        const bool witness_geometry=final || reuse || subdomain || std::getenv("SBB_WINDOW_STRIPES");
        if (shards>1 || witness_geometry) {
            neighbors.resize(n); degrees.resize(n);
            for (size_t id=1;id<physical.size();++id) {
                const auto& e=physical[id];
                if (e.v<0) continue;
                neighbors[e.u].at(degrees[e.u]++)=e.v;
                neighbors[e.v].at(degrees[e.v]++)=e.u;
            }
        }
        if (witness_geometry) {
            const bool compress=shards==1;
            std::map<NeighborShape,uint16_t> index;
            shape_at.resize(n);
            for(int u=0;u<n;++u) {
                NeighborShape row;
                row.count=degrees[u];
                for(int j=0;j<row.count;++j) row.delta[j]=neighbors[u][j]-u;
                std::sort(row.delta.begin(),row.delta.begin()+row.count);
                auto [it,fresh]=index.try_emplace(row,shapes.size());
                if(fresh) { if(shapes.size()>UINT16_MAX) throw std::logic_error("Too many stencil shapes");shapes.push_back(row); }
                shape_at[u]=it->second;
            }
            if(compress) { neighbors.clear();neighbors.shrink_to_fit();degrees.clear();degrees.shrink_to_fit(); }
            const bool granular=shards==1 && !std::getenv("SBB_WINDOW_STRIPES") && std::getenv("SBB_WINDOW_GRANULAR") && std::atoi(std::getenv("SBB_WINDOW_GRANULAR"));
            int guard=granular ? 1 : 2;
            if (auto cfg=std::getenv("SBB_WINDOW_REUSE_GUARD")) guard=std::clamp(std::atoi(cfg),guard,g.distance);
            for(auto& lane:lanes) {
                lane.shapes=&shapes;lane.shape_at=&shape_at;
                lane.stable_t=g.distance;lane.granular=granular;
                lane.stable_begin=g.offset(std::min(start+g.distance+guard,end))-base;
                lane.stable_end=g.offset(std::clamp(end-guard,start,end))-base;
            }
        }
        if (shards>1) {
            owner.resize(n); home.resize(n); seam.resize(n);
            double cap=1;
            if (const char* cfg=std::getenv("SBB_WINDOW_FLOOD_CAP")) cap=std::atof(cfg);
            for (int j=0;j<int(lanes.size());++j) {
                auto& lane=lanes[j]; lane.all_owner=&owner; lane.degree_table=&degrees;
                lane.neighbor_table=&neighbors; lane.task_id=j+1;
                lane.time_cap=cap==0 ? INT64_MAX : int64_t(cap*lane.max_edge);
            }
            for (int u=0;u<n;++u) {
                int stripe=time[u]*shards/width;
                home[u]=1+stripe*css_count+route[u].css();
            }
            hops=1;
            balance=!std::getenv("SBB_WINDOW_FIXED_SPLIT");
            time_seam.resize(width);time_count.resize(width);cuts.resize(shards-1);
            quiet=std::getenv("SBB_WINDOW_QUIET") && std::atoi(std::getenv("SBB_WINDOW_QUIET"));
            odd_merge=std::getenv("SBB_WINDOW_ODD") && std::atoi(std::getenv("SBB_WINDOW_ODD"));
            if(auto cfg=std::getenv("SBB_WINDOW_GEOMETRIC"))geom=std::clamp(std::atoi(cfg),0,3);
            if(geom) {
                odd_merge=true;
                for(int css=0;css<css_count;++css) {
                    const auto& g=*component(css).seed_grid;
                    std::array<int,12> os;int span=0;
                    for(int k=0;k<12;++k){os[k]=g.selected_offset(k);span=std::max(span,std::abs(os[k]));}
                    int c=around_center[css]=3*span;auto& ds=around[css];ds.assign(2*c+1,255);
                    for(auto a:os)for(auto b:os)for(auto v:os)ds[c+a+b+v]=3;
                    for(auto a:os)for(auto b:os)ds[c+a+b]=2;
                    for(auto a:os)ds[c+a]=1;
                }
            }
            if(odd_merge) local_group.resize(n);
            if (const char* cfg=std::getenv("SBB_WINDOW_GROUP_HOPS")) hops=std::clamp(std::atoi(cfg),1,4);
            std::vector<int> visited(n,-1), local;
            nearby_start.reserve(n+1);
            for (int u=0;u<n;++u) {
                nearby_start.push_back(nearby.size());
                visited[u]=u; local.clear(); local.push_back(u);
                size_t first=0;
                for (int h=0;h<hops;++h) {
                    const size_t stop=local.size();
                    for (size_t i=first;i<stop;++i) {
                        int v=local[i];
                        for (int j=0;j<degrees[v];++j) {
                            int w=neighbors[v][j];
                            if (visited[w]!=u) { visited[w]=u; local.push_back(w); }
                        }
                    }
                    first=stop;
                }
                for (size_t i=1;i<local.size();++i) {
                    int w=local[i];
                    nearby.push_back(w);
                    if (home[u]!=home[w]) seam[u]=1;
                }
            }
            nearby_start.push_back(nearby.size());
        }
#ifdef SBB_SHARED_DICTIONARY
        if(auto flag=std::getenv("SBB_WINDOW_GRID_DICT");flag && std::atoi(flag)) {
            for(auto& replica:replicas)for(auto& c:replica->components()) {
                auto& grid=*c.seed_grid;
                using Key=std::pair<decltype(grid.weights[0].values),std::remove_cvref_t<decltype(grid.observables[0])>>;
                std::map<Key,uint32_t> dictionary;
                auto ids=std::make_shared<std::vector<uint32_t>>(grid.weights.size());
                std::vector<uint32_t> representatives;
                for(size_t cell=0;cell<grid.weights.size();++cell) {
                    auto [it,first]=dictionary.try_emplace({grid.weights[cell].values,grid.observables[cell]},dictionary.size());
                    if(first)representatives.push_back(cell);
                    (*ids)[cell]=it->second;
                }
                grid.weights.compact(representatives,ids);grid.observables.compact(representatives,ids);
            }
        }
#endif
        if(auto v=std::getenv("SBB_WINDOW_FINAL_AGGREGATE");final && !subdomain && v && std::atoi(v))prepare_final_metric();
        parent_.resize(n, -1);
        touches_.resize(n);
    }

#include "fast_window_final_metric.h"
    Component& component(int task) { return replicas[task/css_count]->components()[task%css_count]; }

    void dispatch(const std::vector<uint32_t>& input) {
        for (auto& lane:lanes) lane.input.clear();
        if (shards==1) {
            for (auto u:input) lanes[route[u].css()].input.push_back(u);
            return;
        }
        if(balance && !input.empty()) {
            std::fill(time_seam.begin(),time_seam.end(),0);
            if(quiet) {
                std::fill(time_count.begin(),time_count.end(),0);
                for(auto u:input) ++time_count[time[u]];
            }
            for(int k=1;k<shards;++k) {
                int t=time[input[input.size()*k/shards]];
                if(quiet && width>=2*shards) {
                    int radius=std::max(1,width/(8*shards));
                    int left=std::max({1,t-radius,k==1 ? 1 : cuts[k-2]+1});
                    int right=std::min(width-shards+k,t+radius);
                    if(left<=right) {
                        int best=INT_MAX,chosen=left;
                        for(int j=left;j<=right;++j) {
                            int score=4*(time_count[j-1]+time_count[j])+std::abs(j-t);
                            if(score<best){best=score;chosen=j;}
                        }
                        t=chosen;
                    }
                }
                cuts[k-1]=t;
                int band=odd_merge ? std::max(2,geom) : hops;
                for(int l=std::max(t-band,0);l<std::min(t+band+1,width);++l) time_seam[l]=1;
            }
            int stripe=0;
            for(auto u:input) {
                while(stripe+1<shards && time[u]>=cuts[stripe]) ++stripe;
                owner[u]=1+stripe*css_count+route[u].css();
            }
        } else for (auto u:input) owner[u]=home[u];
        if(odd_merge) {
            group_odd_components(input);
            for(auto u:input) lanes[owner[u]-1].input.push_back(u);
            return;
        }
        // One-hop decisions are independent only across disjoint components of
        // the induced active graph. Keep an entire connected component together.
        for (auto u:input) {
            if (balance ? !time_seam[time[u]] : !seam[u]) continue;
            for (int i=nearby_start[u];i<nearby_start[u+1];++i) {
                int v=nearby[i];
                if (!owner[v] || owner[v]==owner[u]) continue;
                auto chosen=owner[u];
                // The initial stripe owner stays connected through this
                // recoloring; enumerate the full occupied component once.
                search.clear(); search.push_back(u); owner[u]=255;
                for (size_t j=0;j<search.size();++j) {
                    int at=search[j];
                    for (int k=nearby_start[at];k<nearby_start[at+1];++k) {
                        int other=nearby[k];
                        if (owner[other] && owner[other]!=255) {
                            search.push_back(other); owner[other]=255;
                        }
                    }
                }
                for (int at:search) owner[at]=chosen;
                break;
            }
        }
        for (auto u:input) lanes[owner[u]-1].input.push_back(u);
    }

    void group_odd_components(const std::vector<uint32_t>& input) {
        raw_groups.clear();raw_members.clear();
        for(auto initial:input) {
            if((balance ? !time_seam[time[initial]] : !seam[initial]) || local_group[initial]) continue;
            const int begin=raw_members.size();
            const auto id=uint32_t(raw_groups.size()+1);
            raw_members.push_back(initial);local_group[initial]=id;
            std::array<int,64> votes{};
            for(size_t k=begin;k<raw_members.size();++k) {
                int u=raw_members[k]; ++votes[owner[u]];
                for(int j=0;j<degrees[u];++j) {
                    int v=neighbors[u][j];
                    if(owner[v] && !local_group[v]) {local_group[v]=id;raw_members.push_back(v);}
                }
            }
            const int end=raw_members.size();
            uint8_t prefer=owner[initial];
            for(int k=begin;k<end;++k) {auto x=owner[raw_members[k]];if(votes[x]>votes[prefer]) prefer=x;}
            raw_groups.push_back({begin,end,prefer,bool((end-begin)&1)});
        }
        if(geom) {
            fringe.clear();
            for(auto u:input)if(balance ? time_seam[time[u]] : seam[u])fringe.push_back(u);
            union_parent.resize(raw_groups.size());union_size.resize(raw_groups.size());
            for(int i=0;i<int(raw_groups.size());++i){union_parent[i]=i;union_size[i]=raw_groups[i].end-raw_groups[i].begin;}
            auto root=[&](int i){while(i!=union_parent[i]){union_parent[i]=union_parent[union_parent[i]];i=union_parent[i];}return i;};
            for(size_t i=0;i<fringe.size();++i) {
                int u=fringe[i],a=local_group[u]-1;auto ua=route[u];int css=ua.css();
                int t=time[u];
                for(size_t k=i+1;k<fringe.size() && time[fringe[k]]<=t+std::max(2,geom);++k) {
                    int v=fringe[k],b=local_group[v]-1;auto va=route[v];
                    if(va.css()!=css || raw_groups[a].home==raw_groups[b].home) continue;
                    int idx=around_center[css]+int(ua.cell)-int(va.cell);
                    if(unsigned(idx)>=around[css].size())continue;
                    int distance=around[css][idx];
                    if(distance>2 && (geom<3 || distance>3 || !raw_groups[a].odd || !raw_groups[b].odd))continue;
                    int h=root(a),j=root(b);if(h==j)continue;
                    if(union_size[h]<union_size[j])std::swap(h,j);
                    union_parent[j]=h;union_size[h]+=union_size[j];
                }
            }
            for(int i=0;i<int(raw_groups.size());++i) {
                auto& g=raw_groups[i];auto home=raw_groups[root(i)].home;
                for(int k=g.begin;k<g.end;++k){int u=raw_members[k];owner[u]=home;local_group[u]=0;}
            }
            return;
        }
        // A missed two-edge fault often leaves an odd raw component on
        // either side of a cut. Co-locate a nearby odd pair before running
        // BB. The post-solve occupied-footprint certificate decides safety.
        for(size_t id=0;id<raw_groups.size();++id) {
            auto& a=raw_groups[id];if(!a.odd) continue;
            bool paired=false;
            for(int k=a.begin;k<a.end && !paired;++k) {
                int u=raw_members[k];
                for(int j=0;j<degrees[u] && !paired;++j) {
                    int mid=neighbors[u][j];
                    for(int h=0;h<degrees[mid];++h) {
                        auto other=local_group[neighbors[mid][h]];
                        if(!other || other-1<=id) continue;
                        auto& b=raw_groups[other-1];
                        if(a.home==b.home || !b.odd) continue;
                        if(a.end-a.begin>=b.end-b.begin) b.home=a.home;
                        else a.home=b.home;
                        a.odd=b.odd=false;paired=true;break;
                    }
                }
            }
        }
        for(const auto& group:raw_groups) for(int k=group.begin;k<group.end;++k) {
            int at=raw_members[k];owner[at]=group.home;local_group[at]=0;
        }
    }

    void build_witness(int css,uint64_t retained) {
        auto& first=lanes[css];
        if(!first.proposed) return;
        auto& out=*first.proposed;
        auto add=[&](int u) {if(u>=first.split) out.add(u-first.split,u<first.stable_begin || u>=first.stable_end);};
        for(int j=css;j<int(lanes.size());j+=css_count) if(retained&(uint64_t{1}<<j)) {
            auto& lane=lanes[j];
            for(auto u:lane.input) add(u);
            for(auto u:lane.arrivals) add(u);
            for(int id:lane.long_selected) {add(physical[id].u);add(physical[id].v);}
            for(int u:lane.ambiguous_at) out.add(u-first.split,true);
        }
        for(size_t k=0;k<out.dirty.size();++k) {
            int u=out.dirty[k]+first.split;
            const auto& row=shapes[shape_at[u]];
            for(int i=0;i<row.count;++i) {
                int v=u+row.delta[i]-first.split;
                if(v>=0 && out.stable(v)) out.mark(v);
            }
        }
        for(int j=css;j<int(lanes.size());j+=css_count) if(retained&(uint64_t{1}<<j)) {
            for(int id:lanes[j].selected) {
                const auto& e=physical[id];
                if(e.u>=first.split && out.stable(e.u-first.split)) {
                    out.packed+=uint64_t(e.w)|(uint64_t(e.obs)<<63);
                    out.edge_ids.push_back(id);
                }
            }
        }
    }

    uint64_t verify_footprints(const std::vector<uint32_t>& input) {
        uint64_t retry=0;
        for(int j=0;j<int(lanes.size());++j) if(lanes[j].rejected) retry|=uint64_t{1}<<(j%css_count);
        for (int j=0;j<int(lanes.size());++j) for (auto u:lanes[j].arrivals) {
            if (owner[u] && owner[u]!=j+1) retry |= uint64_t{1}<<(j%css_count);
            owner[u]=j+1;
        }
        for (int j=0;j<int(lanes.size());++j) {
            if (retry & (uint64_t{1}<<(j%css_count))) continue;
            for (auto u:lanes[j].arrivals) {
                for (int k=0;k<degrees[u];++k) {
                    uint8_t other=owner[neighbors[u][k]];
                    if (other && other!=j+1) { retry |= uint64_t{1}<<(j%css_count); break; }
                }
            }
        }
        for (auto u:input) owner[u]=0;
        for (auto& lane:lanes) for (auto u:lane.arrivals) owner[u]=0;
        return retry;
    }

    // Union selected ordinary edges only. Physical and artificial boundaries
    // must never join separate correction paths just because both use v=-1.
    void inspect_edge(int u, int v, int limit, bool artificial) {
        int a = activate(u, limit);
        if (v < 0) {
            if (artificial) touches_[a] |= 2;
        } else {
            int b = activate(v, limit);
            if (a != b) {
                parent_[b] = a;
                touches_[a] |= touches_[b];
            }
        }
    }

    bool finish_inspection() {
        bool found = false;
        for (int u : touched_) {
            found |= touches_[u] == 3;
            parent_[u] = -1;
        }
        touched_.clear();
        return found;
    }

private:
    std::vector<int> parent_, touched_;
    std::vector<uint8_t> touches_;

    int activate(int u, int limit) {
        if (parent_[u] == -1) {
            parent_[u] = u;
            touches_[u] = u < limit;
            touched_.push_back(u);
        }
        while (parent_[u] != u) {
            parent_[u] = parent_[parent_[u]];
            u = parent_[u];
        }
        return u;
    }
};

#include "fast_window_stripes.h"

// Reduce a sparse list of parity toggles to a unique syndrome.
template<class T>
void parity_reduce(std::vector<T>& events) {
    std::sort(events.begin(), events.end());
    size_t out = 0;
    for (size_t i = 0; i < events.size();) {
        size_t j = i + 1;
        while (j < events.size() && events[j] == events[i]) ++j;
        if ((j - i) & 1) events[out++] = events[i];
        i = j;
    }
    events.resize(out);
}
}

struct FastWindowDecoder::Impl {
    const Graph& graph;
    std::map<std::vector<int>, std::unique_ptr<WindowPlan>> plans;
    int received = 0;
    int holding_from = 0;
    bool done = false, flagged = false;
    int pred = 0;
    int64_t cost = 0;
    std::vector<uint32_t> held;
    std::vector<uint32_t> syndrome,uncached;
    int stripes=0,block_index=0;
    std::map<std::vector<int>,std::unique_ptr<WindowPlan>> slab_plans;
    std::vector<SlabSchedule> slab_schedule;
    std::vector<SlabTask> slab_tasks;
    std::array<SlabBatch,2> batches;
    int slab_guard=1,halo=0;
    std::vector<uint8_t> assigned,original_core;
    std::vector<std::vector<uint32_t>> slab_input;
    std::vector<int> component_cells;
    std::vector<uint32_t> near_members;
    std::vector<int> near_touched;
    uint64_t slab_attempts=0,slab_retries=0;
    std::vector<uint32_t> flips;
    bool stream_split=false;
    std::array<std::vector<uint32_t>,2> held_css,new_css,flip_css;
    std::vector<std::array<int,2>> previous_colors;
    std::array<StreamInput,2> streams;
    void split_by_css(const WindowPlan& plan,int base,std::span<const uint32_t> in,
                      std::array<std::vector<uint32_t>,2>& out) {
        if(plan.css_count==1){out[0].assign(in.begin(),in.end());out[1].clear();return;}
        for(auto& b:out){b.clear();b.reserve(in.size());}
        for(auto id:in)out[plan.route[id-base].css()].push_back(id);
    }
    void make_color_maps() {
        previous_colors.resize(schedule.size(),{0,1});
        for(size_t k=1;k<schedule.size();++k) {
            int t=k*graph.distance;
            int old_base=graph.offset(t-graph.distance),new_base=graph.offset(t);
            auto& prev=*schedule[k-1];auto& cur=*schedule[k];
            if(prev.css_count!=cur.css_count) {stream_split=false;return;}
            std::array<int,2> color{-1,-1};
            for(int det=new_base;det<graph.offset(t+graph.distance);++det) {
                int source=prev.route[det-old_base].css(), dest=cur.route[det-new_base].css();
                if(color[dest]<0)color[dest]=source;
                else if(color[dest]!=source) {stream_split=false;return;}
            }
            if(cur.css_count==2 && (color[0]<0 || color[1]<0 || color[0]==color[1])){stream_split=false;return;}
            previous_colors[k]=color;
        }
    }
    std::vector<WindowPlan*> schedule;
    uint64_t attempts=0, retries=0;
    bool warm=false,have_previous=false,reuse=false;
    std::array<std::array<BlockWitness,2>,2> witnesses;
    uint64_t reuse_attempts=0,reuse_fallbacks=0,reuse_saved=0;
    int input_cache=0;
    std::array<std::vector<Lane::CachedSeed>,2> saved;
    struct alignas(64) Worker {
        std::atomic<WindowPlan*> job{nullptr};
        std::thread thread;
        std::exception_ptr error;
        bool record=false;
        uint64_t witness_mask=0;
        SlabTask* slab_task=nullptr;
        static WindowPlan* stop() { return reinterpret_cast<WindowPlan*>(uintptr_t{1}); }
        Worker(int cpu,int task) {
            if (cpu<0 || cpu>=CPU_SETSIZE) throw std::invalid_argument("Invalid worker CPU");
            cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu,&set);
            thread=std::thread([this,task] {
                while (true) {
                    WindowPlan* p;
                    while (!(p=job.load(std::memory_order_acquire))) _mm_pause();
                    if (p==stop()) return;
                    try { if(slab_task) slab_task->run();
                        else if(witness_mask) p->build_witness(task,witness_mask);
                        else p->lanes[task].solve(p->component(task),p->physical,p->effects,p->route,record); }
                    catch (...) { error=std::current_exception(); }
                    job.store(nullptr,std::memory_order_release);
                }
            });
            if (pthread_setaffinity_np(thread.native_handle(),sizeof(set),&set)) {
                job.store(stop(),std::memory_order_release); thread.join();
                throw std::runtime_error("Could not bind window worker");
            }
        }
        ~Worker() { job.store(stop(),std::memory_order_release); thread.join(); }
    };
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::unique_ptr<detail::AuxWorker>> aux_workers;

    void solve_tasks(WindowPlan& p,uint64_t mask,bool record,uint64_t witness_mask=0) {
        const int n=p.lanes.size();
        for (int j=1;j<n && j<=int(workers.size());++j) if (mask&(uint64_t{1}<<j)) {
            auto& w=*workers[j-1]; w.error=nullptr; w.record=record;w.witness_mask=witness_mask;w.slab_task=nullptr;
            w.job.store(&p,std::memory_order_release);
        }
        std::exception_ptr error;
        try {
            for (int j=0;j<n;++j) if ((j==0 || j>int(workers.size())) && (mask&(uint64_t{1}<<j)))
                if(witness_mask) p.build_witness(j,witness_mask);
                else p.lanes[j].solve(p.component(j),p.physical,p.effects,p.route,record);
        } catch (...) { error=std::current_exception(); }
        for (int j=1;j<n && j<=int(workers.size());++j) if (mask&(uint64_t{1}<<j)) {
            auto& w=*workers[j-1]; while (w.job.load(std::memory_order_acquire)) _mm_pause();
            if (w.error) error=w.error;
        }
        if (error) std::rethrow_exception(error);
    }

    std::vector<int> plan_key(int start, int end) const {
        std::vector<int> key{end == graph.rounds + 1};
        for (int t = start; t < end; ++t) key.push_back(graph.layer_type(t));
        return key;
    }

    Impl(const Graph& g, const std::vector<int>& worker_cpus) : graph(g) {
        live.configure_worker();
        const bool cooperative=worker_cpus.size()>=3 && std::getenv("SBB_WINDOW_HELPERS") && std::atoi(std::getenv("SBB_WINDOW_HELPERS"));
        if(auto cfg=std::getenv("SBB_WINDOW_STRIPES")) stripes=std::clamp(std::atoi(cfg),0,16);
        if(auto cfg=std::getenv("SBB_WINDOW_HALO")) halo=std::clamp(std::atoi(cfg),0,6);
        if(auto cfg=std::getenv("SBB_WINDOW_SLAB_GUARD")) slab_guard=std::clamp(std::atoi(cfg),1,8);
        // Construction is shot-independent. Repeated bulk windows share one
        // topology and MWPM workspace, irrespective of stream duration.
        for (int start = 0; start < graph.rounds; start += g.distance) {
            const bool final = start + 2 * g.distance >= graph.rounds;
            int end = final ? graph.rounds + 1 : start + 2 * g.distance;
            auto key = plan_key(start, end);
            if (!plans.contains(key))
                plans.emplace(std::move(key), std::make_unique<WindowPlan>(g, start, end,(stripes || cooperative) ? 0 : worker_cpus.size()));
            schedule.push_back(plans.at(plan_key(start,end)).get());
            if (final) break;
        }
        if(auto v=std::getenv("SBB_WINDOW_STREAM_SPLIT"))
            stream_split=std::atoi(v) && !stripes && !cooperative && worker_cpus.size()<2 &&
                         !schedule.front()->lanes.front().peel;
        if(stream_split)make_color_maps();
        if(stripes) {
            slab_tasks.resize(2*stripes);slab_input.resize(stripes);
            for(int a=0;a<g.rounds;a+=g.distance) {
                int z=std::min(g.rounds,a+g.distance);
                int end=z+int(z==g.rounds),width=end-a;
                int count=std::min(stripes,std::max(1,width/3));
                SlabSchedule sched{a,end,{},{},{},{}};sched.band.resize(width);
                for(int q=0;q<count;++q) {
                    int core_lo=a+width*q/count,core_hi=a+width*(q+1)/count;
                    int lo=std::max(a,core_lo-halo),hi=std::min(end,core_hi+halo);
                    auto key=plan_key(lo,hi);
                    key.push_back(q);key.push_back(lo==0 ? -2 : g.layer_type(lo-1));
                    if(!slab_plans.contains(key)) slab_plans.emplace(key,std::make_unique<WindowPlan>(g,lo,hi,0,true));
                    sched.slices.push_back(slab_plans.at(key).get());sched.cuts.push_back(core_lo);sched.padded.push_back(lo);
                    if(q)for(int t=std::max(a,core_lo-halo-2);t<std::min(end,core_lo+halo+2);++t) sched.band[t-a]=1;
                }
                sched.cuts.push_back(end);slab_schedule.push_back(std::move(sched));
            }
        }
        warm=std::getenv("SBB_WINDOW_OVERLAP") && std::atoi(std::getenv("SBB_WINDOW_OVERLAP"))!=0;
        reuse=std::getenv("SBB_WINDOW_REUSE") && std::atoi(std::getenv("SBB_WINDOW_REUSE"))!=0;
        if(warm || reuse) {
            int max_block=0;
            for (int i=0;i<graph.rounds;i+=g.distance)
                max_block=std::max(max_block,g.offset(std::min(i+g.distance,g.rounds+1))-g.offset(i));
            if(warm) for (auto& buffer:saved) buffer.resize(max_block);
            if(reuse) for (auto& bank:witnesses) for (auto& css:bank) css.membership.resize(max_block);
        }
        if(cooperative && stripes)throw std::invalid_argument("Choose one window parallel schedule");
        for(size_t i=0;i<worker_cpus.size();++i) {
            if(!cooperative || !i)workers.emplace_back(std::make_unique<Worker>(worker_cpus[i],i+1));
            else aux_workers.emplace_back(std::make_unique<detail::AuxWorker>(worker_cpus[i]));
        }
        if(cooperative) for(auto& [key,p]:plans) for(int css=0;css<p->css_count;++css) {
            auto& lane=p->lanes[css];
            for(size_t j=css;j<aux_workers.size();j+=p->css_count) lane.helpers.push_back(aux_workers[j].get());
            if(auto cfg=std::getenv("SBB_WINDOW_HELPER_THRESHOLD")) lane.helper_threshold=std::max(8,std::atoi(cfg));
            if(auto cfg=std::getenv("SBB_WINDOW_CO_PRE")) lane.parallel_pre=std::atoi(cfg);
            if(auto cfg=std::getenv("SBB_WINDOW_CO_POST")) lane.parallel_provisional=std::atoi(cfg);
        }
    }

    void assign_slab_inputs(const SlabSchedule& s,std::span<const uint32_t> data,int base,int end) {
        int count=s.slices.size();
        for(int q=0;q<count;++q)slab_input[q].clear();
        assigned.resize(end-base);original_core.resize(end-base);
        int core=0;
        for(int global:data) {
            while(core+1<count && global>=graph.offset(s.cuts[core+1]))++core;
            int id=global-base;assigned[id]=core+1;original_core[id]=core;
        }
        auto neighbors=[&](int id,auto visit) {
            int q=original_core[id],begin=graph.offset(s.padded[q])-base;
            const auto& p=*s.slices[q];int u=id-begin;const auto& row=p.shapes[p.shape_at[u]];
            for(int k=0;k<row.count;++k)visit(id+row.delta[k]);
        };
        for(int global:data) {
            int id=global-base,q=original_core[id];
            int t=s.padded[q]+s.slices[q]->time[global-graph.offset(s.padded[q])]-s.start;
            if(!s.band[t] || assigned[id]==254)continue;
            bool cross=false;
            neighbors(id,[&](int v){if(assigned[v] && assigned[v]!=assigned[id])cross=true;});
            if(!cross)continue;
            component_cells.clear();component_cells.push_back(id);assigned[id]=255;
            std::array<int,16> votes{};int least=id,greatest=id;
            for(size_t i=0;i<component_cells.size();++i) {
                int u=component_cells[i];++votes[original_core[u]];least=std::min(least,u);greatest=std::max(greatest,u);
                neighbors(u,[&](int v){if(assigned[v] && assigned[v]!=255){assigned[v]=255;component_cells.push_back(v);}});
            }
            int best=-1;
            for(int k=0;k<count;++k) {
                int low=graph.offset(s.padded[k])-base,high=low+s.slices[k]->route.size();
                if(low<=least && greatest<high && (best<0 || votes[k]>votes[best]))best=k;
            }
            for(int u:component_cells)assigned[u]=best<0?254:best+1;
        }
        for(int global:data) {
            int u=global-base;
            if(assigned[u]!=254)slab_input[assigned[u]-1].push_back(global);
            assigned[u]=0;
        }
    }

    void dispatch_slab_phase(int groups,bool publish_only) {
        for(int j=0;j<groups;++j) {
            auto& task=slab_tasks[j];task.publish_only=publish_only;
            if(j>0 && j<=int(workers.size())) {
                auto& w=*workers[j-1];w.slab_task=&task;w.witness_mask=0;w.error=nullptr;
                w.job.store(task.plan,std::memory_order_release);
            }
        }
        std::exception_ptr error;
        try {for(int j=0;j<groups;++j) if(!j || j>int(workers.size())) slab_tasks[j].run();}
        catch(...){error=std::current_exception();}
        for(int j=1;j<groups && j<=int(workers.size());++j) {
            auto& w=*workers[j-1];while(w.job.load(std::memory_order_acquire)) _mm_pause();
            if(w.error)error=w.error;
        }
        if(error)std::rethrow_exception(error);
    }

    void prepare_slabs(std::span<const uint32_t> data) {
        auto& batch=batches[block_index&1];auto& s=slab_schedule[block_index];
        const int groups=s.slices.size()*2;
        batch.reset(graph.offset(s.start),graph.offset(s.end),groups);
        const bool merged=halo>0 && s.slices.size()>1;
        if(merged)assign_slab_inputs(s,data,batch.base,batch.end);
        size_t pos=0;
        for(size_t i=0;i<s.slices.size();++i) {
            auto& plan=*s.slices[i];
            const auto stop=std::lower_bound(data.begin()+pos,data.end(),uint32_t(graph.offset(s.cuts[i+1])))-data.begin();
            for(int css=0;css<2;++css) {
                int j=2*i+css;auto& task=slab_tasks[j];
                task.plan=&plan;task.output=&batch;
                task.events=merged ? std::span<const uint32_t>(slab_input[i]) : data.subspan(pos,stop-pos);
                task.css=css;task.tag=j;task.global_base=graph.offset(s.padded[i]);task.time_shift=s.padded[i]-s.start;
                task.guard=slab_guard;task.left_guard=s.padded[i]>s.start ? slab_guard : std::max(slab_guard,2);
                task.defer=merged;task.bands=&s.band;
            }
            pos=stop;
        }
        dispatch_slab_phase(groups,false);
        if(!merged)return;
        near_members.resize(batch.end-batch.base);near_touched.clear();
        for(int j=0;j<groups;++j) {
            auto& task=slab_tasks[j];int shift=task.global_base-batch.base;
            for(int u:task.fringe) {
                int at=shift+u;if(!near_members[at])near_touched.push_back(at);
                near_members[at]|=uint32_t{1}<<j;
            }
        }
        for(int j=0;j<groups;++j) {
            auto& task=slab_tasks[j];int shift=task.global_base-batch.base;auto& p=*task.plan;
            uint32_t other=~(uint32_t{1}<<j);
            for(int u:task.fringe) if(task.occupied.stable(u)) {
                int at=shift+u;
                if(near_members[at]&other){task.occupied.mark(u);continue;}
                const auto& row=p.shapes[p.shape_at[u]];
                for(int k=0;k<row.count;++k) if(near_members[at+row.delta[k]]&other) {task.occupied.mark(u);break;}
            }
        }
        for(int at:near_touched)near_members[at]=0;
        dispatch_slab_phase(groups,true);
    }

    void solve_with_slabs(WindowPlan& p,int base,int limit,bool final,std::vector<Edge>* trace) {
        auto& fresh=batches[block_index&1];
        auto* old=block_index ? &batches[1-(block_index&1)] : nullptr;
        const int old_count=old ? old->parts.size() : 0;
        const int nt=old_count+fresh.parts.size();
        const uint64_t all=nt==64 ? ~uint64_t{0} : (uint64_t{1}<<nt)-1;
        uint64_t accepted=all;
        std::array<uint64_t,64> excluded_cost{};
        for(int u:p.changed_cells) p.reopened[u]=0;
        p.changed_cells.clear();
        std::array<uint8_t,64> css_of{};
        for(int j=0;j<nt;++j) {
            const auto& part=j<old_count ? old->parts[j] : fresh.parts[j-old_count];
            if(part.representative>=0) css_of[j]=p.route[part.representative-base].css();
        }
        auto part_for=[&](int global) {
            if(old && global<fresh.base) return old->candidate(global);
            int j=fresh.candidate(global);return j<0 ? -1 : old_count+j;
        };
        uint64_t working=(uint64_t{1}<<p.css_count)-1;
        int iteration=0;
        while(working) {
            for(int css=0;css<p.css_count;++css) if(working&(uint64_t{1}<<css)) {
                auto& lane=p.lanes[css];lane.input.clear();lane.need_arrivals=true;
            }
            for(auto u:syndrome) {
                int css=p.route[u].css();if(!(working&(uint64_t{1}<<css))) continue;
                int group=part_for(u+base);
                if(group>=0 && !p.reopened[u] && (accepted&(uint64_t{1}<<group))) {if(iteration==0)++reuse_saved;continue;}
                p.lanes[css].input.push_back(u);
            }
            solve_tasks(p,working,false);
            uint64_t affected=0;
            const size_t first=p.changed_cells.size();
            auto seen=[&](int u) {
                if(p.reopened[u])return;
                int g=part_for(u+base);
                if(g>=0 && (accepted&(uint64_t{1}<<g))) {
                    affected|=uint64_t{1}<<g;p.reopened[u]=1;p.changed_cells.push_back(u);
                }
            };
            for(int css=0;css<p.css_count;++css) if(working&(uint64_t{1}<<css)) {
                for(int u:p.lanes[css].arrivals) {
                    seen(u);const auto& row=p.shapes[p.shape_at[u]];
                    for(int k=0;k<row.count;++k)seen(u+row.delta[k]);
                }
            }
            affected&=accepted;working=0;
            if(!affected)break;
            // Reactivate just the connected occupied component that a new
            // flood approaches. Other independent components in the same
            // temporal slice retain their original matching.
            for(size_t k=first;k<p.changed_cells.size();++k) {
                int u=p.changed_cells[k],global=u+base,group=part_for(global);
                auto& batch=group<old_count ? *old : fresh;
                excluded_cost[group]+=batch.node_packed[global-batch.base];
                const auto& row=p.shapes[p.shape_at[u]];
                for(int i=0;i<row.count;++i) {
                    int v=u+row.delta[i];
                    if(!p.reopened[v] && part_for(v+base)==group) {p.reopened[v]=1;p.changed_cells.push_back(v);}
                }
            }
            for(int j=0;j<nt;++j) if(affected&(uint64_t{1}<<j)) working|=uint64_t{1}<<css_of[j];
            slab_retries+=std::popcount(working);
            if(++iteration==3) for(int j=0;j<nt;++j) if(working&(uint64_t{1}<<css_of[j])) accepted&=~(uint64_t{1}<<j);
        }
        slab_attempts+=p.css_count;
        uint64_t cover=0;
        for(auto& lane:p.lanes) {
            pred^=int(lane.packed>>63);cost+=int64_t(lane.packed&INT64_MAX);cover|=lane.coverage;
            for(auto u:lane.carry)flips.push_back(u+base);
            if(trace) for(int id:lane.selected) {
                const auto& e=p.physical[id];
                if(e.u<limit)trace->push_back({e.u+base,e.v<0 ? -1 : e.v+base,e.w,e.obs});
            }
        }
        for(int j=0;j<nt;++j) if(accepted&(uint64_t{1}<<j)) {
            auto& part=j<old_count ? old->parts[j] : fresh.parts[j-old_count];
            if(j>=old_count)cover|=part.cross<<1;
            if(j<old_count || final) {
                uint64_t packed=part.packed-excluded_cost[j];
                pred^=int(packed>>63);cost+=int64_t(packed&INT64_MAX);
                if(trace)for(int id:part.selected) {
                    auto& e=(*part.edges)[id];if(p.reopened[e.u+part.base-base])continue;
                    trace->push_back({e.u+part.base,e.v<0 ? -1 : e.v+part.base,e.w,e.obs});
                }
            }
        }
        if(flagged || (cover&p.coverage_needed)!=p.coverage_needed) return;
        for(int css=0;css<p.css_count && !flagged;++css) {
            auto inspect=[&](bool tail) {
                const auto& lane=p.lanes[css];
                for(int id:(tail ? lane.far_edges : lane.selected)) {
                    auto& e=p.physical[id];p.inspect_edge(e.u,e.v,tail ? p.far_limit : limit,p.artificial[id]);
                }
                for(int j=old_count;j<nt;++j) if(css_of[j]==css && (accepted&(uint64_t{1}<<j))) {
                    auto& part=fresh.parts[j-old_count];
                    for(int id:part.selected) {
                        auto& e=(*part.edges)[id];int u=e.u+part.base-base;
                        if(p.reopened[u] || (tail && p.time[u]<p.width-4))continue;
                        p.inspect_edge(u,e.v<0 ? -1 : e.v+part.base-base,tail ? p.far_limit : limit,false);
                    }
                }
                return p.finish_inspection();
            };
            if(inspect(true))flagged=inspect(false);
        }
    }
#include "fast_window_final.h"
#include "fast_window_live_tail.h"
    void push(std::span<const uint32_t> data, bool final, std::vector<Edge>* trace) {
        if(final && live.active) {
            if(done || received+graph.distance<graph.rounds)throw std::invalid_argument("Unexpected final block");
            finish_live(data,trace);return;
        }
        if(final_pending) {
            if(!final || data.size()<prefix_events.size() || !std::equal(prefix_events.begin(),prefix_events.end(),data.begin()))
                throw std::invalid_argument("Final data must contain its measured prefix");
            finish_final(data.subspan(prefix_events.size()),trace);return;
        }
        if (done) throw std::logic_error("Call reset() before starting the next shot");
        const int next = std::min(received + graph.distance, graph.rounds);
        if (final != (next == graph.rounds)) throw std::invalid_argument("Unexpected final block");
        const int end = next + int(final);
        if (std::adjacent_find(data.begin(),data.end(),std::greater_equal<uint32_t>{}) != data.end())
            throw std::invalid_argument("Expected sorted distinct events");
        if (!data.empty() && (data.front() < uint32_t(graph.offset(received)) || data.back() >= uint32_t(graph.offset(end))))
            throw std::invalid_argument("Event does not belong to current input block");
        if(stripes) prepare_slabs(data);
        if (holding_from == received && !final) {
            if(stream_split)split_by_css(*schedule.front(),0,data,held_css);
            else held.assign(data.begin(), data.end());
            received = next;++block_index;
            return;
        }

        const int base = graph.offset(holding_from);
        const int commit_end = final ? end : received;
        const int limit = graph.offset(commit_end) - base;
        auto& plan = *schedule[holding_from / graph.distance];
        if(final)for(auto& lane:plan.lanes)lane.aggregate_terminal=!trace && plan.shards==1 && !stripes;
        syndrome.clear();
        // The seam touches only the first layer of the held block. Merge the
        // pending XORs into sorted incoming IDs, preserving BB seed tie order.
        parity_reduce(flips);
        bool stream_nonempty=false;
        if(stream_split) {
            split_by_css(plan,base,data,new_css);split_by_css(plan,base,flips,flip_css);
            auto colors=previous_colors[holding_from/graph.distance];
            for(int css=0;css<plan.css_count;++css) {
                const auto& old=held_css[colors[css]];
                streams[css]={old,flip_css[css],new_css[css],base};
                plan.lanes[css].stream=&streams[css];
                stream_nonempty|=!old.empty() || !new_css[css].empty() || !flip_css[css].empty();
            }
        } else {
            std::set_symmetric_difference(held.begin(),held.end(), flips.begin(),flips.end(),std::back_inserter(syndrome));
            syndrome.insert(syndrome.end(), data.begin(), data.end());
            for (auto& u : syndrome) u -= base;
        }
        if(reuse && have_previous && plan.lanes.front().granular) {
            for(int u:flips) {
                auto& lane=plan.lanes[plan.route[u-base].css()];
                lane.reusable=&witnesses[input_cache][lane.component_id];
                lane.reopen_at(u-base);
            }
            for(auto& lane:plan.lanes)lane.finish_reopening();
        }
        flips.clear();
        held.clear();
        if (!final && !stream_split) held.assign(data.begin(),data.end());
        if(stripes) {
            solve_with_slabs(plan,base,limit,final,trace);
            holding_from=commit_end;received=next;if(final)done=true;++block_index;return;
        }
        const bool using_reuse=reuse;
        if(using_reuse) for(auto& c:witnesses[1-input_cache]) {
            c.start();c.record_points=!final && next+graph.distance>=graph.rounds;
        }
        if (stream_nonempty || !syndrome.empty()) {
            if(warm) for(auto& lane:plan.lanes) {
                lane.previous=have_previous ? saved[input_cache].data() : nullptr;
                lane.next=final ? nullptr : saved[1-input_cache].data();
            }
            const bool local_filter=plan.shards==1 && (!workers.empty() || plan.lanes.front().granular || stream_split);
            const bool fragmented=plan.shards>1;
            const std::vector<uint32_t>* active=&syndrome;
            if(using_reuse) {
                for(int j=0;j<int(plan.lanes.size());++j) {
                    auto& lane=plan.lanes[j];
                    int css=j%plan.css_count;
                    lane.reusable=have_previous ? &witnesses[input_cache][css] : nullptr;
                    lane.proposed=final ? nullptr : &witnesses[1-input_cache][css];
                    lane.shared_witness=fragmented;
                    lane.detector_base=base;
                    if(lane.proposed) {lane.proposed->physical=&plan.physical;lane.proposed->base=base;lane.proposed->origin=lane.split;}
                }
                if(have_previous) {
                    reuse_attempts+=plan.css_count;
                    if(!local_filter) {
                        uncached.clear();
                        for(auto u:syndrome) {
                            auto& lane=plan.lanes[plan.route[u].css()];
                            if(u<uint32_t(lane.split) && lane.reusable->stable(u)) {++reuse_saved;continue;}
                            uncached.push_back(u);
                        }
                        active=&uncached;
                    }
                }
            }
            if(local_filter) for(auto& lane:plan.lanes) lane.joined_input=stream_split ? nullptr : active;
            else plan.dispatch(*active);
            uint64_t retained=(uint64_t{1}<<plan.lanes.size())-1;
            solve_tasks(plan,retained,fragmented);
            uint64_t repeat=0;
            if(fragmented) {
                repeat=plan.verify_footprints(*active);
                attempts+=plan.css_count;retries+=std::popcount(repeat);
            }
            if(using_reuse) {
                uint64_t conflicts=0;
                for(int j=0;j<int(plan.lanes.size());++j) {
                    auto& lane=plan.lanes[j];if(local_filter) reuse_saved+=lane.ignored;
                    if(lane.reuse_conflict) conflicts|=uint64_t{1}<<(j%plan.css_count);
                }
                repeat|=conflicts;reuse_fallbacks+=std::popcount(conflicts);
            }
            if(repeat) {
                for(int j=0;j<int(plan.lanes.size());++j) if(repeat&(uint64_t{1}<<(j%plan.css_count))) {
                    auto& lane=plan.lanes[j];
                    lane.reusable=nullptr;
                    if(j>=plan.css_count) {retained&=~(uint64_t{1}<<j);continue;}
                    lane.input.clear();
                    if(lane.proposed) lane.proposed->start();
                }
                if(!local_filter) for(auto u:syndrome) if(repeat&(uint64_t{1}<<plan.route[u].css()))
                    plan.lanes[plan.route[u].css()].input.push_back(u);
                solve_tasks(plan,repeat,false);
            }
            if(using_reuse) {
                if(fragmented && !final) solve_tasks(plan,(uint64_t{1}<<plan.css_count)-1,false,retained);
                for(int j=0;j<plan.css_count;++j) if(auto* saved=plan.lanes[j].reusable) {
                    pred^=int(saved->packed>>63);cost+=int64_t(saved->packed&INT64_MAX);
                    if(trace) for(int id:saved->edge_ids) {
                        const auto& e=(*saved->physical)[id];
                        trace->push_back({e.u+saved->base,e.v<0?-1:e.v+saved->base,e.w,e.obs});
                    }
                }
            }
            uint64_t coverage=0;
            for (int j=0;j<int(plan.lanes.size());++j) if (retained&(uint64_t{1}<<j)) {
                auto& lane=plan.lanes[j];
                coverage|=lane.coverage;
                cost += int64_t(lane.packed & INT64_MAX);
                pred ^= int(lane.packed>>63);
                for (int v : lane.carry) flips.push_back(v+base);
                if (trace) {
                    for (int id : lane.selected) {
                        const auto& e=plan.physical[id];
                        if (e.u<limit) trace->push_back({e.u+base,e.v<0 ? -1 : e.v+base,e.w,e.obs});
                    }
                }
            }
            if (!flagged && (coverage&plan.coverage_needed)==plan.coverage_needed) {
                // A path reaching an artificial outlet must first span the
                // last four layers. Test this small induced subgraph before
                // reading the rest of the window's selected edges.
                for (int css=0;css<plan.css_count && !flagged;++css) {
                    uint64_t cover=0;
                    for(int j=css;j<int(plan.lanes.size());j+=plan.css_count)
                        if(retained&(uint64_t{1}<<j)) cover|=plan.lanes[j].coverage;
                    if ((cover&plan.coverage_needed)!=plan.coverage_needed) continue;
                    auto inspect=[&](bool short_tail) {
                        for(int j=css;j<int(plan.lanes.size());j+=plan.css_count) if(retained&(uint64_t{1}<<j)) {
                            const auto& list=short_tail ? plan.lanes[j].far_edges : plan.lanes[j].selected;
                            for(int id:list) {
                                const auto& e=plan.physical[id];
                                plan.inspect_edge(e.u,e.v,short_tail ? plan.far_limit : limit,plan.artificial[id]);
                            }
                        }
                        return plan.finish_inspection();
                    };
                    if(inspect(true)) flagged=inspect(false);
                }
            }
        }
        if(stream_split)held_css.swap(new_css);
        input_cache^=1;have_previous=true;
        holding_from = commit_end;
        received = next;
        if(final)done=true;
    }
};

FastWindowDecoder::FastWindowDecoder(const Graph& graph, int worker_cpu) : FastWindowDecoder(graph,worker_cpu<0 ? std::vector<int>{} : std::vector<int>{worker_cpu}) {}
FastWindowDecoder::FastWindowDecoder(const Graph& graph, const std::vector<int>& workers) : impl_(std::make_unique<Impl>(graph,workers)) {}
uint64_t FastWindowDecoder::reuse_attempts() const {return impl_->reuse_attempts;}
uint64_t FastWindowDecoder::reuse_fallbacks() const {return impl_->reuse_fallbacks;}
uint64_t FastWindowDecoder::reuse_saved() const {return impl_->reuse_saved;}
uint64_t FastWindowDecoder::shard_attempts() const { return impl_->attempts+impl_->slab_attempts; }
uint64_t FastWindowDecoder::shard_retries() const { return impl_->retries+impl_->slab_retries; }
FastWindowDecoder::~FastWindowDecoder() = default;

void FastWindowDecoder::reset() {
    impl_->received = impl_->holding_from = impl_->pred = 0;
    impl_->done = impl_->flagged = impl_->final_pending = impl_->live.active = false;
    impl_->cost = 0;
    impl_->have_previous=false;impl_->block_index=0;impl_->slab_attempts=impl_->slab_retries=0;
    impl_->attempts=impl_->retries=0;
    impl_->reuse_attempts=impl_->reuse_fallbacks=impl_->reuse_saved=0;
    for(auto& b:impl_->held_css)b.clear();
    impl_->held.clear();
    impl_->flips.clear();
}
void FastWindowDecoder::push(std::span<const uint32_t> events, bool final, std::vector<Edge>* trace) {
    impl_->push(events, final, trace);
}
void FastWindowDecoder::advance_final_carry() {impl_->advance_live_seam();}
void FastWindowDecoder::advance_final_window(std::span<const uint32_t> events,int stop) {impl_->advance_final(events,stop);}
void FastWindowDecoder::prepare_final_prefix(std::span<const uint32_t> events,int stop) {impl_->prepare_final(events,stop);}
void FastWindowDecoder::finish_final_suffix(std::span<const uint32_t> events,std::vector<Edge>* trace) {impl_->finish_final(events,trace);}
int64_t FastWindowDecoder::weight() const { return impl_->cost; }
int FastWindowDecoder::prediction() const { return impl_->pred; }
bool FastWindowDecoder::flagged() const { return impl_->flagged; }
}
