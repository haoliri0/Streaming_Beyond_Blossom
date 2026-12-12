// Diagnostic variant of Beyond Blossom's prepared native timeline loop.
// Its detailed clock reads are kept out of all scored capacity binaries.
#ifdef FAST_EXACT_EVENT_AUDIT
using EventClock = std::chrono::steady_clock;
using EventStats = FastExactDecoder::Stats::Events;
inline uint64_t since(EventClock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(EventClock::now() - start).count();
}
inline void audit_implicit_timeline(bb::Mwpm& m, EventStats& stats) {
    for (;;) {
        auto start = EventClock::now();
        auto e = m.flooder.run_until_next_mwpm_notification();
        stats.flood_ns += since(start);
        if (e.event_type == bb::NO_EVENT) break;
        start = EventClock::now();
        size_t category = 0;
        if (e.event_type == bb::REGION_HIT_REGION) {
            const auto& d = e.region_hit_region_event_data;
            auto* t1 = d.region1->alt_tree_node;
            auto* t2 = d.region2->alt_tree_node;
            if (t1 && t2)
                category = t1->find_root() == t2->find_root() ? 1 : 0;
            else
                category = (t1 ? d.region2 : d.region1)->match.region ? 2 : 3;
        } else if (e.event_type == bb::REGION_HIT_BOUNDARY)
            category = 4;
        else
            category = 5;
        m.process_event(e);
        ++stats.count[category];
        stats.time_ns[category] += since(start);
    }
}
#ifdef FAST_EXACT_STRUCTURED_LEAVES
inline void audit_structured_timeline(bb::structured::Mwpm& m, EventStats& stats) {
    using namespace bb::structured;
    if (m.predecoder.complete) return;
    while (m.active_tree_count()) {
        auto start = EventClock::now();
        auto e = m.flooder.run_until_next_mwpm_notification();
        stats.flood_ns += since(start);
        if (e.event_type == NO_EVENT) break;
        start = EventClock::now();
        bool both = false;
        size_t category;
        auto before = m.active_tree_count();
        if (e.event_type == REGION_HIT_REGION) {
            const auto& d = e.region_hit_region_event_data;
            auto* a = m.region_for(d.region1);
            auto* b = m.region_for(d.region2);
            both = a->alt_tree_node && b->alt_tree_node;
            category = both ? 0 : ((a->alt_tree_node ? b : a)->match.region ? 2 : 3);
        } else
            category = e.event_type == REGION_HIT_BOUNDARY ? 4 : 5;
        m.process_event(e);
        if (both && before == m.active_tree_count()) category = 1;
        ++stats.count[category];
        stats.time_ns[category] += since(start);
    }
    if (m.active_tree_count() || m.node_arena.allocated.size() != m.node_arena.available.size())
        throw std::logic_error("Infeasible audited structured leaf");
    auto start = EventClock::now();
    for (const auto& bucket : m.flooder.queue.bit_buckets)
        for (const auto& e : bucket)
            if (e.tentative_event_type == LOOK_AT_NODE) e.data_look_at_node->node_event_tracker.clear();
    m.flooder.queue.clear();
    stats.clean_ns += since(start);
}
#endif
#endif
