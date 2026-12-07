// Included in WindowPlan. Ordinary observable labels must be a vertex gauge.
// A boundary-root label is unique if the two gauged outlet classes have
// different shortest distances. These conditions certify native aggregate
// observables even when the physical reconstruction picks a tied shortest path.
std::vector<uint8_t> final_metric_ok;
void prepare_final_metric() {
    const size_t n=route.size();final_metric_ok.assign(n,1);
    std::vector<size_t> begin(n+1);
    for(size_t k=1;k<physical.size();++k){auto& e=physical[k];if(e.v>=0){++begin[e.u+1];++begin[e.v+1];}}
    std::partial_sum(begin.begin(),begin.end(),begin.begin());
    auto next=begin;std::vector<std::pair<int,int>> adjacency(begin.back());
    for(size_t k=1;k<physical.size();++k){auto& e=physical[k];if(e.v>=0){adjacency[next[e.u]++]={e.v,k};adjacency[next[e.v]++]={e.u,k};}}
    std::vector<int8_t> gauge(n,-1);std::vector<int> component;
    for(int u=0;u<int(n);++u)if(gauge[u]<0) {
        bool consistent=true;component.clear();component.push_back(u);gauge[u]=0;
        for(size_t i=0;i<component.size();++i) {
            int a=component[i];
            for(size_t k=begin[a];k<begin[a+1];++k) {
                auto [b,e]=adjacency[k];int bit=gauge[a]^physical[e].obs;
                if(gauge[b]<0){gauge[b]=bit;component.push_back(b);}else consistent&=gauge[b]==bit;
            }
        }
        if(!consistent)for(int node:component)final_metric_ok[node]=0;
    }
    using Item=std::pair<int64_t,int>;
    std::array<std::vector<int64_t>,2> distances;
    for(int color=0;color<2;++color) {
        auto& dist=distances[color];dist.assign(n,INT64_MAX);
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
        for(size_t k=1;k<physical.size();++k) {
            const auto& e=physical[k];if(e.v>=0 || (gauge[e.u]^e.obs)!=color)continue;
            if(e.w<dist[e.u]){dist[e.u]=e.w;queue.emplace(e.w,e.u);}
        }
        while(!queue.empty()) {
            auto [value,u]=queue.top();queue.pop();if(value!=dist[u])continue;
            for(size_t k=begin[u];k<begin[u+1];++k) {
                auto [v,e]=adjacency[k];const auto w=value+physical[e].w;
                if(w<dist[v]){dist[v]=w;queue.emplace(w,v);}
            }
        }
    }
    for(size_t u=0;u<n;++u)
        if(final_metric_ok[u] && distances[0][u]!=INT64_MAX && distances[0][u]==distances[1][u])final_metric_ok[u]=2;
    for(auto& l:lanes)l.metric_ok=&final_metric_ok;
}
