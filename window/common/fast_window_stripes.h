// Included next to the plan-local structured BB decoder.
struct SlabPart {
    const std::vector<Edge>* edges=nullptr;
    int base=0,representative=-1;
    uint64_t packed=0,cross=0;
    std::vector<int> selected;
    void clear() {packed=cross=0;representative=-1;selected.clear();}
};
struct SlabBatch {
    std::vector<uint32_t> owner;
    std::vector<uint64_t> node_packed;
    std::vector<SlabPart> parts;
    uint32_t epoch=64;
    int base=0,end=0;
    void reset(int low,int high,int count) {
        base=low;end=high;
        epoch+=64;
        if(!epoch) {std::fill(owner.begin(),owner.end(),0);epoch=64;}
        owner.resize(high-low);node_packed.resize(high-low);
        parts.resize(count);
        for(auto& part:parts)part.clear();
    }
    int candidate(int global) const {
        if(global<base || global>=end) return -1;
        auto id=owner[global-base]-epoch;
        return id<parts.size() ? int(id) : -1;
    }
};
struct SlabTask {
    WindowPlan* plan=nullptr;
    SlabBatch* output=nullptr;
    std::span<const uint32_t> events;
    int css=0,tag=0,global_base=0,time_shift=0,guard=1,left_guard=1;
    BlockWitness occupied;
    std::vector<int> touched,fringe;
    const std::vector<uint8_t>* bands=nullptr;
    bool defer=false,publish_only=false;
    size_t propagated=0;
    void run() {
        auto& p=*plan;
        if(css>=p.css_count){fringe.clear();return;}
        if(publish_only){spread();publish();return;}
        auto& lane=p.lanes[css];
        lane.input.clear();
        for(auto global:events) {
            int u=global-global_base;
            if(p.route[u].css()==css) lane.input.push_back(u);
        }
        lane.slab=true;lane.need_arrivals=true;lane.slab_width=p.width;
        lane.solve(p.component(css),p.physical,p.effects,p.route,false);
        auto& part=output->parts[tag];
        part.base=global_base;part.edges=&p.physical;
        part.representative=global_base+p.component(css).global_detectors.front();
        occupied.membership.resize(p.route.size());
        occupied.start();touched.clear();fringe.clear();propagated=0;
        auto add=[&](int u,bool ambiguous=false) {
            if(u<0) return;
            if(occupied.membership[u]!=occupied.epoch && occupied.membership[u]!=occupied.epoch+1) {
                touched.push_back(u);
                if(defer && (*bands)[p.time[u]+time_shift])fringe.push_back(u);
            }
            int t=p.time[u];
            occupied.add(u,ambiguous || t<left_guard || t>=p.width-guard);
        };
        for(auto u:lane.input) add(u);
        for(auto u:lane.arrivals) add(u);
        for(int id:lane.long_selected) {add(p.physical[id].u);add(p.physical[id].v);}
        for(int u:lane.ambiguous_at) add(u,true);
        spread();
        if(!defer)publish();
    }
    void spread() {
        auto& p=*plan;
        for(size_t& k=propagated;k<occupied.dirty.size();++k) {
            int u=occupied.dirty[k];
            const auto& shape=p.shapes[p.shape_at[u]];
            for(int i=0;i<shape.count;++i) {
                int v=u+shape.delta[i];
                if(occupied.stable(v)) occupied.mark(v);
            }
        }
    }
    void publish() {
        auto& p=*plan;auto& lane=p.lanes[css];auto& part=output->parts[tag];
        for(int u:touched) if(occupied.stable(u)) {
            auto at=u+global_base-output->base;output->owner[at]=output->epoch+tag;output->node_packed[at]=0;
        }
        for(int id:lane.selected) {
            const auto& e=p.physical[id];
            if(!occupied.stable(e.u)) continue;
            part.selected.push_back(id);
            auto packed=uint64_t(e.w)|(uint64_t(e.obs)<<63);
            part.packed+=packed;output->node_packed[e.u+global_base-output->base]+=packed;
            if(e.v>=0 && p.time[e.u]!=p.time[e.v]) part.cross|=uint64_t{1}<<((p.time[e.u]+time_shift)%63);
        }
    }
};
struct SlabSchedule {
    int start,end;
    std::vector<WindowPlan*> slices;
    std::vector<int> cuts,padded;
    std::vector<uint8_t> band;
};
