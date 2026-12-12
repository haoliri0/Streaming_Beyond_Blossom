// Resolve only the incompatible residual classes. Certified singleton pairs stay
// in the rank map until a native region actually meets their shell. A completed
// residual class occupies its full shell and contributes to the same cross-edge
// slack tests on subsequent passes. A bounded number of passes is followed by
// an unconditional native solve on all sources if the active set keeps moving.
struct IslandCell {
    uint32_t owner = 0;
    int radius = 0;
};
std::array<std::vector<IslandCell>, 2> island_cells_;
std::vector<uint8_t> island_live_, fresh_good_;
std::vector<uint64_t> island_next_;
bool island_repair_ = false;
int island_limit_ = 4;

void solve_islands(int c, int lo, Batch& out, size_t pb, size_t sb, size_t cb) {
    auto& original = prepared_[c];
    auto& m = *solvers_[c];
    auto& ranks = active_ranks_[c];
    auto& occupied = island_cells_[c];
    if (occupied.empty()) occupied.resize(local_shape_[c].size());
    island_live_.clear();
    auto rank = [&](uint32_t x) { return address_[x - lo].rank; };
    auto append_sources = [&](const Part& p) {
        for (uint32_t k = 0; k < p.seed_count; ++k)
            island_next_.push_back(rank(out.seed(p, k)));
    };
    auto withdraw_pair = [&](size_t i) {
        retained_[i] = 0;
        ranks[original[i].detector_id] = 0;
        island_next_.push_back(original[i].detector_id);
        if (original[i].mate < original.size()) {
            auto j = original[i].mate;
            retained_[j] = 0;
            ranks[original[j].detector_id] = 0;
            island_next_.push_back(original[j].detector_id);
        }
    };
    auto clear_owner = [&](const Part& p) {
        for (uint32_t k = 0; k < out.ncells(p); ++k)
            occupied[rank(out.cell(p, k).id)].owner = 0;
    };
    auto withdraw_region = [&](uint32_t id) {
        const auto& p = out.parts[pb + id - 1];
        clear_owner(p);
        island_live_[id - 1] = 0;
        append_sources(p);
    };
    for (int pass = 0;; ++pass) {
        size_t fresh = out.parts.size();
        START_CLOCK(pre);
        prepare_residual(c);
        CHARGE(pre, predecode_ns);
        START_CLOCK(timeline);
        run_timeline(m);
        CHARGE(timeline, timeline_ns);
        START_CLOCK(ex);
        extract(m, c, lo, out);
        island_next_.clear();
        fresh_good_.assign(out.parts.size() - fresh, 1);
        for (size_t j = fresh; j < out.parts.size(); ++j) {
            const auto& p = out.parts[j];
            bool compatible = true;
            for (uint32_t k = 0; k < out.ncells(p); ++k) {
                auto x = out.cell(p, k);
                uint32_t u = rank(x.id);
                if (auto id = ranks[u]) {
                    withdraw_pair(id - 1);
                    compatible = false;
                }
                if (auto id = occupied[u].owner) {
                    withdraw_region(id);
                    compatible = false;
                }
                for (auto e : topology_[local_shape_[c][u]].arcs) {
                    uint32_t v = u + e.delta;
                    if (auto id = ranks[v]; id && int64_t(original[id - 1].radius) + x.radius > e.weight) {
                        withdraw_pair(id - 1);
                        compatible = false;
                    }
                    auto old = occupied[v];
                    if (old.owner && int64_t(old.radius) + x.radius > e.weight) {
                        withdraw_region(old.owner);
                        compatible = false;
                    }
                }
            }
            if (!compatible) {
                fresh_good_[j - fresh] = 0;
                append_sources(p);
            }
        }
        // Before this point only completed classes from earlier passes were
        // installed. Every result from the current native solve is mutually
        // feasible with its siblings, so sibling checks would be redundant.
        if (island_next_.empty()) {
            for (size_t k = 0; k < island_live_.size(); ++k)
                if (island_live_[k]) clear_owner(out.parts[pb + k]);
            if (pass) {
                size_t dest = pb;
                for (size_t j = pb; j < fresh; ++j)
                    if (island_live_[j - pb]) out.parts[dest++] = out.parts[j];
                for (size_t j = fresh; j < out.parts.size(); ++j)
                    out.parts[dest++] = out.parts[j];
                out.parts.resize(dest);
            }
            CHARGE(ex, extraction_ns);
            break;
        }
        if (pass + 1 >= island_limit_) {
            for (size_t k = 0; k < island_live_.size(); ++k)
                if (island_live_[k]) clear_owner(out.parts[pb + k]);
            out.parts.resize(pb);
            out.seeds.resize(sb);
            out.cells.resize(cb);
            residual_ids_.clear();
            for (size_t i = 0; i < original.size(); ++i) {
                ranks[original[i].detector_id] = 0;
                retained_[i] = 0;
                residual_ids_.push_back(original[i].detector_id);
            }
            CHARGE(ex, extraction_ns);
            START_CLOCK(full);
            prepare_residual(c);
            CHARGE(full, predecode_ns);
            START_CLOCK(tl);
            run_timeline(m);
            CHARGE(tl, timeline_ns);
            START_CLOCK(finish);
            extract(m, c, lo, out);
            CHARGE(finish, extraction_ns);
            break;
        }
        island_live_.resize(out.parts.size() - pb);
        for (size_t j = fresh; j < out.parts.size(); ++j)
            if (fresh_good_[j - fresh]) {
                const auto& p = out.parts[j];
                island_live_[j - pb] = 1;
                for (uint32_t k = 0; k < out.ncells(p); ++k) {
                    auto x = out.cell(p, k);
                    occupied[rank(x.id)] = {uint32_t(j - pb + 1), x.radius};
                }
            }
        residual_ids_.swap(island_next_);
        CHARGE(ex, extraction_ns);
    }
}
