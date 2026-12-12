// The repair solve sees the entire arrived prefix. Empty physical vertices are
// never instantiated until native BB actually needs their state. This reuses
// the real graph and graph-flood hooks of the native-state fusion experiment.
#ifdef FAST_EXACT_PAGED_REPAIR
namespace repair_hook = paged_repair;
#else
namespace repair_hook = lazy;
#endif
class ImplicitRepair {
    const Graph& g_;
    bb::Mwpm mwpm_;
    repair_hook::Topology topology_;
    repair_hook::SparseNodes nodes_;
#ifndef FAST_EXACT_PAGED_REPAIR
    repair_hook::Dormant occupancy_;
    std::vector<uint64_t> unused_history_;
#endif
    FastExactDecoder::Stats& counts;

public:
    ImplicitRepair(const Graph& g, FastExactDecoder::Stats& stats)
        : g_(g), mwpm_(bb::GraphFlooder(bb::MatchingGraph(0, 1))),
#ifdef FAST_EXACT_PAGED_REPAIR
          topology_(g), nodes_(topology_, g.offset(g.rounds + 1)),
#endif
          counts(stats) {
#ifndef FAST_EXACT_PAGED_REPAIR
        size_t n = g.offset(g.rounds + 1);
        nodes_.configure(mwpm_.flooder.graph.nodes, n);
        topology_.configure(g);
        occupancy_.init(mwpm_, unused_history_, n, &nodes_);
#endif
    }
    void solve(std::span<const uint32_t> seeds, int end, Batch& out) {
        out.clear();
#ifdef FAST_EXACT_PAGED_REPAIR
        nodes_.begin(end < g_.rounds + 1 ? g_.offset(end - 1) : 0, end < g_.rounds + 1 ? g_.offset(end) : 0);
        repair_hook::Bands bands{&topology_, &nodes_};
#else
        nodes_.reset();
        occupancy_.reset();
        repair_hook::Bands bands;
        bands.topology = &topology_;
        bands.pool = &nodes_;
        bands.dormant = &occupancy_;
        bands.cache_occupancy = true;
        if (end < g_.rounds + 1) {
            bands.right.owner = this;
            bands.right.first_id = g_.offset(end - 1);
            bands.right.end_id = g_.offset(end);
            bands.right.split_id = bands.right.end_id;
            bands.right.activate_id = [](void*, uint32_t) {};
        }
#endif
        repair_hook::Binding bind(&bands);
        START_CLOCK(pre);
        auto& f = mwpm_.flooder;
        f.queue.cur_time = 0;
        for (auto u : seeds) {
            auto* n = nodes_.get(u);
            if (n->region_that_arrived) throw std::invalid_argument("Duplicate repair seed");
#ifndef FAST_EXACT_PAGED_REPAIR
            occupancy_.mark_native(n);
#endif
            mwpm_.create_detection_event(n);
        }
        CHARGE(pre, predecode_ns);
        START_CLOCK(timeline);
#ifdef FAST_EXACT_EVENT_AUDIT
        audit_implicit_timeline(mwpm_, counts.repair_events);
#else
        for (;;) {
            auto e = f.run_until_next_mwpm_notification();
            if (e.event_type == bb::NO_EVENT) break;
            mwpm_.process_event(e);
        }
#endif
        CHARGE(timeline, timeline_ns);
        START_CLOCK(extract);
        if (mwpm_.node_arena.allocated.size() != mwpm_.node_arena.available.size())
            throw std::logic_error("Infeasible implicit prefix");
        for (auto u : seeds) {
            auto* top = nodes_.find(u)->region_that_arrived_top;
            if (!top) continue;
            const size_t sb = out.seeds.size(), cb = out.cells.size();
            auto collect = [&](bb::GraphFillRegion* r) {
                r->do_op_for_each_descendant_and_self([&](bb::GraphFillRegion* child) {
                    if (child->blossom_children.empty())
                        out.seeds.push_back(nodes_.id(child->shell_area.front()));
                    for (auto* node : child->shell_area) {
                        auto radius = node->local_radius().y_intercept();
                        if (radius < 0 || radius > INT32_MAX)
                            throw std::logic_error("Invalid implicit dual radius");
                        out.cells.push_back({nodes_.id(node), int(radius)});
                    }
                });
            };
            collect(top);
            if (top->match.region) collect(top->match.region);
            bool right = bool(top->match.edge.obs_mask & right_tag);
            auto result = mwpm_.shatter_blossom_and_extract_matches(top);
            result.obs_mask &= 1;
            out.parts.push_back(
                {sb, out.seeds.size() - sb, cb, out.cells.size() - cb, result, false, right, false});
        }
        CHARGE(extract, extraction_ns);
    }
};
