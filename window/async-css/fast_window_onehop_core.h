// Included in CompactOneHop. The packed solver preserves the native degree
// buckets and rank order. A saturated unmatched radius cannot change because
// an incident tight cap remains tight while all seed radii are nondecreasing.
template<int N,bs::CircuitStencilKind S,size_t... K>
static uint16_t row_mask(const uint64_t* words,uint32_t cell,uint16_t present,std::index_sequence<K...>) {
    constexpr auto dirs=bs::CircuitStorage<bs::CircuitStencil<S>>::directions;
    const uint64_t* w=words+cell/N;unsigned x=cell%N;
    return present & ((uint16_t((w[beyond_blossom::SURFACE_OFFSETS[dirs[K]][1]+N*beyond_blossom::SURFACE_OFFSETS[dirs[K]][2]]>>
                                    (x+beyond_blossom::SURFACE_OFFSETS[dirs[K]][0]))&1)<<K)|...);
}
template<int N,bs::CircuitStencilKind S,size_t... I>
static uint16_t collision_mask(const beyond_blossom::GridCollisionState* at,uint16_t present,std::index_sequence<I...>) {
    using Storage=bs::CircuitStorage<bs::CircuitStencil<S>>;
    using Box=beyond_blossom::StaticGridBox<N,N,1>;
    return present & ((uint16_t(at[Box::template offset<Storage::directions[I]>()].top_region_id!=0)<<I)|...);
}
template<int N,bs::CircuitStencilKind S,int Parity,class Rank,size_t... I>
static uint16_t half_cell_mask(const Rank* at,uint16_t present,std::index_sequence<I...>) {
    using Storage=bs::CircuitStorage<bs::CircuitStencil<S>>;
    using Box=beyond_blossom::StaticGridBox<N,N,1>;
    return present & ((uint16_t(at[(Box::template offset<Storage::directions[I]>()+Parity)>>1]!=0)<<I)|...);
}
template<int N,bs::CircuitStencilKind S,bool Bits,bool Collision=false,class Half=void>
static void core_kernel(CompactOneHop& p,Grid& grid,std::span<Seed> seeds,bs::OneHopPredecoder& decoder,const void* storage) {
    const auto* active=grid.predecode.active.data();const auto* offsets=grid.predecode.offsets.data();
    const auto* half=static_cast<const std::conditional_t<std::is_void_v<Half>,uint16_t,Half>*>(storage);
    auto rank=[&](uint32_t c)->uint32_t {
        if constexpr(!std::is_void_v<Half>)return half[c>>1];
        else if constexpr(Collision)return grid.collision_states[c].top_region_id;
        else return active[c];
    };
    if constexpr(Bits) {
        p.row_bits_.assign(grid.nt*grid.ny,0);
        for(const auto& s:seeds)p.row_bits_[s.cell/N]|=uint64_t{1}<<(s.cell%N);
    }
    auto mask_at=[&](const Seed& s,const Row& r) {
        if constexpr(!std::is_void_v<Half>) {
            const auto* at=half+(s.cell>>1);
            return s.cell&1 ? half_cell_mask<N,S,1>(at,r.present,std::make_index_sequence<12>{}) :
                              half_cell_mask<N,S,0>(at,r.present,std::make_index_sequence<12>{});
        } else if constexpr(Collision)return collision_mask<N,S>(grid.collision_states.data()+s.cell,r.present,std::make_index_sequence<12>{});
        else if constexpr(Bits)return row_mask<N,S>(p.row_bits_.data(),s.cell,r.present,std::make_index_sequence<12>{});
        else return mask<N,S>(active+s.cell,r.present,std::make_index_sequence<12>{});
    };
    auto row=[&](const Seed& s)->const Row& {return p.table_[p.by_detector_[s.detector_id]];};
    auto cap=[&](Seed& s,const Row& r,uint16_t m) {
        if(s.match_slot&128)return;
        uint32_t bound=r.min_weight;
        for(;m && bound;m&=m-1) {
            int k=std::countr_zero(m);
            bound=std::min(bound,r.weight[k]-seeds[rank(s.cell+offsets[k])-1].radius);
        }
        s.radius=bound;s.match_slot=128;
    };
    size_t matched=0;
    auto visit=[&](uint32_t i,const Row& r,uint16_t m) {
        auto& s=seeds[i];
        cap(s,r,m);
        for(;m;m&=m-1) {
            unsigned slot=std::countr_zero(m),j=rank(s.cell+offsets[slot])-1;
            auto& other=seeds[j];if(other.mate!=Seed::UNMATCHED)continue;
            auto w=r.weight[slot];
            if(s.radius+other.radius<w && !(other.match_slot&128)) {
                const auto& rr=row(other);cap(other,rr,mask_at(other,rr));
            }
            if(s.radius+other.radius==w) {
                s.mate=j;s.match_slot=slot;other.mate=i;other.match_slot=slot^1;matched+=2;return;
            }
        }
        if(r.boundary) {
            unsigned slot=std::countr_zero(r.boundary);
            if(s.radius==r.weight[slot]){s.mate=Seed::BOUNDARY;s.match_slot=slot;++matched;}
        }
    };
    p.masks_.resize(seeds.size());unsigned used=0;
    for(uint32_t i=0;i<seeds.size();++i) {
        auto& s=seeds[i];if(s.mate!=Seed::UNMATCHED)continue;
        const auto& r=row(s);auto m=mask_at(s,r);uint16_t options=m|r.boundary;
        if(!m && !options){s.radius=r.min_weight;s.match_slot=128;continue;}
        if((options&(options-1))==0){visit(i,r,m);continue;}
        unsigned degree=std::popcount(options);used|=1u<<degree;p.masks_[i]=m;p.deferred_[degree].push_back(i);
    }
    for(;used;used&=used-1) {
        auto& list=p.deferred_[std::countr_zero(used)];
        for(auto i:list)if(seeds[i].mate==Seed::UNMATCHED)visit(i,row(seeds[i]),p.masks_[i]);
        list.clear();
    }
    decoder.complete=matched==seeds.size();decoder.result_pending=decoder.complete;
}
