// A measured prefix of the fixed final graph may advance before its incoming
// seam correction is known. Each update solves only the changed connected
// footprints and any previously unfinished primal-dual forests.
struct LiveTail {
    struct Ledger {int edge;uint32_t generation;};
    struct Side {
        BlockWitness bank;
        std::vector<uint32_t> pending;
        std::vector<Ledger> ledger;
    };
    std::array<Side,2> sides;
    std::unique_ptr<detail::AuxWorker> worker;
    void configure_worker() {
        if(auto cfg=std::getenv("SBB_WINDOW_LIVE_WORKER");cfg && std::atoi(cfg)>=0)
            worker=std::make_unique<detail::AuxWorker>(std::atoi(cfg));
    }
    std::vector<uint8_t> raw;
    std::vector<uint32_t> generation,observed,actual,delta,seam,adjusted;
    bool seam_ready=false;
    std::vector<uint64_t> node_cost;
    bool active=false;
    int base=0,until=0;
    double cap=0.6;
    void begin(WindowPlan& plan,int start,int offset) {
        raw.assign(plan.route.size(),0);generation.assign(plan.route.size(),0);node_cost.assign(plan.route.size(),0);
        for(auto& s:sides){s.bank.membership.resize(plan.route.size());s.bank.start();s.pending.clear();s.ledger.clear();}
        base=offset;until=start;active=true;observed.clear();seam.clear();seam_ready=false;
        if(auto v=std::getenv("SBB_WINDOW_LIVE_CAP"))cap=std::atof(v);
    }
    void collect(Lane& lane,Side& side) {
        auto& bank=side.bank;
        lane.expand_reopened_component();
        for(int u:lane.activated) {
            bank.packed-=node_cost[u];node_cost[u]=0;
            ++generation[u];bank.membership[u]=0;
            if(raw[u])side.pending.push_back(u);
        }
        lane.activated.clear();lane.reusable=nullptr;
    }
    void update(WindowPlan& p,std::span<const uint32_t> changes,bool final) {
        const auto n=p.route.size();
        std::array<int,2> split{};
        std::array<bool,2> gran{};
        std::array<int64_t,2> limit{};
        for(int c=0;c<p.css_count;++c) {
            auto& l=p.lanes[c];auto& side=sides[c];
            split[c]=l.split;gran[c]=l.granular;limit[c]=l.time_cap;
            l.split=n;l.granular=false;l.joined_input=nullptr;l.stream=nullptr;l.reusable=&side.bank;l.proposed=nullptr;
            l.aggregate_terminal=false;l.previous=nullptr;l.next=nullptr;l.need_arrivals=true;l.capture_whole=true;l.shared_witness=false;
            l.bounded_prefix=!final && cap>=0;if(l.bounded_prefix)l.time_cap=int64_t(cap*l.min_edge);
        }
        for(uint32_t u:changes) {
            raw[u]^=1;
            auto c=p.route[u].css();auto& l=p.lanes[c];
            if(raw[u])sides[c].pending.push_back(u);
            l.reopen_at(u);
        }
        auto process=[&](int c) {
            auto& l=p.lanes[c];auto& side=sides[c];auto& bank=side.bank;
            collect(l,side);
            while(!side.pending.empty()) {
                auto& pending=side.pending;
                std::sort(pending.begin(),pending.end());
                pending.erase(std::unique(pending.begin(),pending.end()),pending.end());
                pending.erase(std::remove_if(pending.begin(),pending.end(),[&](int u){return !raw[u];}),pending.end());
                if(pending.empty())break;
                l.input=pending;
                l.solve(p.component(c),p.physical,p.effects,p.route);
                l.reusable=&bank;
                for(int u:l.arrivals)l.reopen_at(u);
                if(!l.activated.empty()){collect(l,side);continue;}
                l.reusable=nullptr;pending.clear();
                bank.packed+=l.packed;
                for(int u:l.input)bank.add(u,false);
                for(int u:l.arrivals)bank.add(u,false);
                for(int id:l.long_selected){const auto& e=p.physical[id];bank.add(e.u,false);if(e.v>=0)bank.add(e.v,false);}
                for(int id:l.selected) {
                    const auto& e=p.physical[id];node_cost[e.u]+=p.effects[id].weight_and_observable;
                    side.ledger.push_back({id,generation[e.u]});
                }
                if(l.bounded_prefix && !l.poison.empty()) {
                    l.reusable=&bank;
                    for(int u:l.poison)l.reopen_at(u);
                    collect(l,side);
                }
                break;
            }
            l.split=split[c];l.granular=gran[c];l.time_cap=limit[c];l.reusable=nullptr;
            l.bounded_prefix=false;l.capture_whole=false;l.need_arrivals=false;
        };
        if(worker && p.css_count==2) {
            auto second=[&] {process(1);};
            worker->start([](void* f){(*static_cast<decltype(second)*>(f))();},&second);
            std::exception_ptr error;
            try{process(0);}catch(...){error=std::current_exception();}
            try{worker->join();}catch(...){error=std::current_exception();}
            if(error)std::rethrow_exception(error);
        } else for(int c=0;c<p.css_count;++c)process(c);
    }
};
LiveTail live;
void advance_final(std::span<const uint32_t> events,int stop) {
    auto& p=*schedule.back();int start=int(schedule.size()-1)*graph.distance;
    if(stripes || final_pending || done || stop<start || stop>graph.rounds || (live.active && stop<live.until))
        throw std::invalid_argument("Invalid measured prefix of the final window");
    if(!live.active)live.begin(p,start,graph.offset(start));
    check_sorted(events,graph.offset(live.until),graph.offset(stop));
    live.delta.clear();
    for(auto id:events){auto u=id-live.base;live.delta.push_back(u);live.observed.push_back(u);}
    live.update(p,live.delta,false);live.until=stop;
}
void advance_live_seam() {
    int start=int(schedule.size()-1)*graph.distance;
    if(done || final_pending || received+graph.distance<graph.rounds || holding_from!=start)
        throw std::invalid_argument("Final-window carry is not ready");
    auto& p=*schedule.back();
    if(!live.active)live.begin(p,start,graph.offset(start));
    if(live.seam_ready)return;
    live.seam=flips;parity_reduce(live.seam);
    for(auto& u:live.seam)u-=live.base;
    live.update(p,live.seam,false);live.seam_ready=true;
}
void finish_live(std::span<const uint32_t> data,std::vector<Edge>* trace) {
    int end=graph.rounds+1;
    check_sorted(data,graph.offset(received),graph.offset(end));
    auto& p=*schedule.back();
    prefix_held.clear();
    if(stream_split) {
        for(const auto& v:held_css)prefix_held.insert(prefix_held.end(),v.begin(),v.end());
        std::sort(prefix_held.begin(),prefix_held.end());
    } else prefix_held=held;
    parity_reduce(flips);
    auto& a=live.actual;a.clear();
    std::set_symmetric_difference(prefix_held.begin(),prefix_held.end(),flips.begin(),flips.end(),std::back_inserter(a));
    a.insert(a.end(),data.begin(),data.end());for(auto& u:a)u-=live.base;
    live.delta.clear();
    std::set_symmetric_difference(a.begin(),a.end(),live.observed.begin(),live.observed.end(),std::back_inserter(live.delta));
    if(live.seam_ready) {
        live.adjusted.clear();
        std::set_symmetric_difference(live.delta.begin(),live.delta.end(),live.seam.begin(),live.seam.end(),std::back_inserter(live.adjusted));
        live.update(p,live.adjusted,true);
    } else live.update(p,live.delta,true);
    for(int c=0;c<p.css_count;++c) {
        auto& side=live.sides[c];auto packed=side.bank.packed;
        pred^=int(packed>>63);cost+=int64_t(packed&INT64_MAX);
        if(trace)for(auto [id,epoch]:side.ledger) {
            const auto& e=p.physical[id];
            if(live.generation[e.u]==epoch)
                trace->push_back({e.u+live.base,e.v<0?-1:e.v+live.base,e.w,e.obs});
        }
    }
    flips.clear();held.clear();done=true;live.active=false;received=graph.rounds;holding_from=end;
}
