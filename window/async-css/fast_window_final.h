// Included in FastWindowDecoder::Impl. The final graph is unchanged while a
// measured prefix grows. Every independent occupied component of its provisional
// solution can be reused until a new syndrome or residual wave contacts it.
bool final_pending=false;
int final_cut=0;
std::vector<uint32_t> prefix_events,prefix_syndrome,prefix_held;
std::array<BlockWitness,2> terminal;
std::vector<uint8_t> final_raw;
std::vector<uint64_t> final_node_cost;
std::vector<int> final_cost_cells;
std::array<std::vector<uint32_t>,2> pending_final_raw,deferred_final_raw;
double final_clock_cap=[] {auto v=std::getenv("SBB_WINDOW_FINAL_CAP");return v ? std::atof(v) : -1.;}();
void check_sorted(std::span<const uint32_t> in,int lo,int hi)const {
    if(std::adjacent_find(in.begin(),in.end(),std::greater_equal<uint32_t>())!=in.end() ||
       (!in.empty() && (in.front()<uint32_t(lo) || in.back()>=uint32_t(hi))))
        throw std::invalid_argument("Invalid sparse detector range in final block");
}
void prepare_final(std::span<const uint32_t> prefix,int stop) {
    if(done || final_pending || received+graph.distance<graph.rounds || stop<received || stop>graph.rounds)
        throw std::invalid_argument("A final prefix must be an initial part of the pending final block");
    auto& p=*schedule[holding_from/graph.distance];
    if(stripes)throw std::invalid_argument("Final prefix uses the serial or parallel CSS schedule");
    check_sorted(prefix,graph.offset(received),graph.offset(stop));
    int base=graph.offset(holding_from);
    prefix_held.clear();
    if(stream_split) {
        for(const auto& v:held_css)prefix_held.insert(prefix_held.end(),v.begin(),v.end());
        std::sort(prefix_held.begin(),prefix_held.end());
    } else prefix_held=held;
    prefix_events.assign(prefix.begin(),prefix.end());
    for(auto u:prefix_syndrome)final_raw[u]=0;
    for(int u:final_cost_cells)final_node_cost[u]=0;
    final_cost_cells.clear();
    final_raw.resize(p.route.size());final_node_cost.resize(p.route.size());
    prefix_syndrome.clear();parity_reduce(flips);
    std::set_symmetric_difference(prefix_held.begin(),prefix_held.end(),flips.begin(),flips.end(),std::back_inserter(prefix_syndrome));
    prefix_syndrome.insert(prefix_syndrome.end(),prefix.begin(),prefix.end());
    for(auto& u:prefix_syndrome){u-=base;final_raw[u]=1;}
    std::array<bool,2> saved_granular{};
    std::array<int64_t,2> prior_cap{};
    for(auto& l:p.lanes) {
        l.joined_input=nullptr;l.stream=nullptr;l.previous=nullptr;l.next=nullptr;l.reusable=nullptr;l.proposed=nullptr;
        l.aggregate_terminal=false;l.need_arrivals=true;l.capture_whole=true;
    }
    for(int css=0;css<p.css_count;++css) {
        auto& l=p.lanes[css];
        prior_cap[css]=l.time_cap;l.bounded_prefix=final_clock_cap>=0;
        if(l.bounded_prefix)l.time_cap=int64_t(l.min_edge*final_clock_cap);
        saved_granular[css]=l.granular;l.granular=true;l.joined_input=&prefix_syndrome;
    }
    if(reuse && have_previous && p.shards==1) {
        for(auto& prior:witnesses[input_cache]) {
            if(prior.edge_ids.empty())continue;
            const auto& e=(*prior.physical)[prior.edge_ids.front()];
            auto& l=p.lanes[p.route[e.u+prior.base-base].css()];
            l.reusable=&prior;
        }
        for(auto id:flips){int u=id-base;p.lanes[p.route[u].css()].reopen_at(u);}
        for(auto& l:p.lanes)l.finish_reopening();
    }
    solve_tasks(p,(uint64_t{1}<<p.css_count)-1,false);
    for(int css=0;css<p.css_count;++css) {
        auto& l=p.lanes[css];auto& saved=terminal[css];
        saved.membership.resize(p.route.size());saved.start();saved.base=base;saved.origin=0;saved.physical=&p.physical;
        for(int u:l.input)saved.add(u,false);
        for(int u:l.arrivals)saved.add(u,false);
        for(int id:l.long_selected){const auto& e=p.physical[id];saved.add(e.u,false);if(e.v>=0)saved.add(e.v,false);}
        saved.edge_ids.assign(l.selected.begin(),l.selected.end());saved.packed=l.packed;
        if(auto* old=l.reusable) {
            for(auto u:old->points)if(old->stable(u))saved.add(u,false);
            if(!old->record_points)for(int u=0;u<l.split;++u)if(old->stable(u))saved.add(u,false);
            saved.packed+=old->packed;
            for(int id:old->edge_ids) {
                const auto& e=(*old->physical)[id];
                int u=e.u+old->base-base;
                const auto a=p.route[u];int slot;
                if(e.v<0)slot=std::countr_zero(p.component(css).seed_grid->boundary_mask[a.cell]);
                else {
                    auto b=p.route[e.v+old->base-base];
                    slot=l.slot_for_offset[int(b.cell)-int(a.cell)+l.shift];
                }
                int current=l.slot_edge(a.cell*l.cell_stride+slot);
                saved.edge_ids.push_back(current);
            }
        }
        for(int id:saved.edge_ids) {
            const auto& e=p.physical[id];
            if(!final_node_cost[e.u])final_cost_cells.push_back(e.u);
            final_node_cost[e.u]+=p.effects[id].weight_and_observable;
        }
        auto& deferred=deferred_final_raw[css];deferred.clear();
        if(l.bounded_prefix && !l.poison.empty()) {
            int original_split=l.split;
            l.split=p.route.size();l.reusable=&saved;
            for(int u:l.poison)l.reopen_at(u);
            l.expand_reopened_component();
            for(int u:l.activated) {
                saved.packed-=final_node_cost[u];
                if(final_raw[u])deferred.push_back(u);
            }
            l.activated.clear();l.split=original_split;
        }
        l.bounded_prefix=false;l.time_cap=prior_cap[css];
        l.need_arrivals=false;l.capture_whole=false;l.reusable=nullptr;l.joined_input=nullptr;l.granular=saved_granular[css];
    }
    final_cut=stop;final_pending=true;
}
void finish_final(std::span<const uint32_t> suffix,std::vector<Edge>* trace) {
    if(!final_pending || done)throw std::logic_error("Prepare a final prefix before accepting its suffix");
    check_sorted(suffix,graph.offset(final_cut),graph.offset(graph.rounds+1));
    int base=graph.offset(holding_from);auto& p=*schedule[holding_from/graph.distance];
    std::array<int,2> old_split{};
    std::array<bool,2> old_granular{};
    for(int css=0;css<p.css_count;++css) {
        auto& l=p.lanes[css];
        old_split[css]=l.split;old_granular[css]=l.granular;
        l.split=p.route.size();l.granular=false;l.proposed=nullptr;l.shared_witness=false;
        l.aggregate_terminal=false;l.stream=nullptr;l.joined_input=nullptr;l.need_arrivals=true;l.reusable=&terminal[css];
        l.selected.clear();l.packed=0;
        pending_final_raw[css]=deferred_final_raw[css];
    }
    for(auto id:suffix) {
        int u=id-base;auto css=p.route[u].css();
        pending_final_raw[css].push_back(u);p.lanes[css].reopen_at(u);
    }
    auto collect=[&](int css) {
        auto& l=p.lanes[css];auto& bank=terminal[css];auto& pending=pending_final_raw[css];
        l.expand_reopened_component();
        for(int u:l.activated) {
            bank.packed-=final_node_cost[u];
            if(final_raw[u])pending.push_back(u);
        }
        l.activated.clear();l.reusable=nullptr;
        std::sort(pending.begin(),pending.end());l.input=pending;
    };
    uint64_t mask=0;
    for(int css=0;css<p.css_count;++css) {
        collect(css);
        if(!pending_final_raw[css].empty())mask|=uint64_t{1}<<css;
    }
    while(mask) {
        solve_tasks(p,mask,false);
        uint64_t retry=0;
        for(int css=0;css<p.css_count;++css)if(mask&(uint64_t{1}<<css)) {
            auto& l=p.lanes[css];l.reusable=&terminal[css];
            for(int u:l.arrivals)l.reopen_at(u);
            if(!l.activated.empty()){retry|=uint64_t{1}<<css;collect(css);}
            l.reusable=nullptr;
        }
        mask=retry;
    }
    for(int css=0;css<p.css_count;++css) {
        auto& l=p.lanes[css];auto& bank=terminal[css];
        const uint64_t packed=l.packed+bank.packed;
        cost+=int64_t(packed&INT64_MAX);pred^=int(packed>>63);
        if(trace) {
            auto emit=[&](int id){const auto& e=p.physical[id];trace->push_back({base+e.u,e.v<0?-1:base+e.v,e.w,e.obs});};
            for(int id:l.selected)emit(id);
            for(int id:bank.edge_ids)if(bank.stable(p.physical[id].u))emit(id);
        }
        l.split=old_split[css];l.granular=old_granular[css];l.need_arrivals=false;l.reusable=nullptr;
    }
    flips.clear();held.clear();done=true;final_pending=false;received=graph.rounds;holding_from=graph.rounds+1;
}
