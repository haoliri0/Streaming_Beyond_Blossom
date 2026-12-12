#pragma once
#include "beyond_blossom/unstructured/flooder/graph.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>
#include <bit>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace sbb::lazy {
// The cap and all nondefect constraints of a zero-radius neighbor are fixed by
// the leaf geometry. Keep only the active-active constraints in the hot loop.
// Seed ordering and tight-edge tie breaking follow BB's one-hop predecoder.
class FlatLeafPredecoder {
    using Weight = beyond_blossom::weight_int;
    using Mask = beyond_blossom::obs_int;
    struct Vertex {
        uint32_t begin, end;
        Weight cap, boundary_weight;
        Mask boundary_mask;
        bool boundary;
    };
    struct Candidate {
        uint32_t other, edge;
    };
    std::vector<Vertex> rows_;
    std::vector<uint32_t> neighbors_;
    std::vector<Weight> weights_;
    std::vector<Mask> masks_;
    std::vector<uint32_t> active_;
    std::vector<Candidate> candidates_;
    struct Group {
        uint64_t mask, slots;
        uint32_t word;
    };
    std::vector<Group> groups_;
    std::vector<uint32_t> group_ends_;
    std::vector<uint64_t> occupied_words_;
    std::vector<uint32_t> first_at_, touch_;
    std::vector<Mask> first_mask_;
    bool avx512_ = false;

public:
    static constexpr uint32_t UNMATCHED = UINT32_MAX, BOUNDARY = UINT32_MAX - 1;
    static constexpr bool skipped = false;
    struct Seed {
        Mask match_observables = 0;
        uint32_t mate = UNMATCHED, cell = 0, begin = 0, end = 0;
        Weight radius = 0;
        uint8_t degree = 0;
        bool grown = false;
    };
    std::vector<Seed> seeds;
    void configure(const beyond_blossom::MatchingGraph& graph) {
        active_.resize(graph.nodes.size());
#if defined(__x86_64__) || defined(__i386__)
        avx512_ = __builtin_cpu_supports("avx512f");
#endif
        for (const auto& n : graph.nodes) {
            Vertex r{};
            r.begin = static_cast<uint32_t>(neighbors_.size());
            r.cap = std::numeric_limits<Weight>::max();
            for (size_t slot = 0; slot < n.neighbors.size(); ++slot) {
                auto w = n.neighbor_weights[slot];
                r.cap = std::min(r.cap, w);
                if (auto* v = n.neighbors[slot]) {
                    neighbors_.push_back(static_cast<uint32_t>(v - graph.nodes.data()));
                    weights_.push_back(w);
                    masks_.push_back(n.neighbor_observables[slot]);
                } else {
                    r.boundary = true;
                    r.boundary_weight = w;
                    r.boundary_mask = n.neighbor_observables[slot];
                }
            }
            if (neighbors_.size() > UINT32_MAX) throw std::length_error("Leaf adjacency exceeds uint32");
            r.end = static_cast<uint32_t>(neighbors_.size());
            rows_.push_back(r);
        }
    }
    void configure_words() {
        occupied_words_.assign((rows_.size() + 63) / 64, 0);
        group_ends_.push_back(0);
        for (const auto& r : rows_) {
            if (r.end - r.begin <= 16) {
                std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> by_word;
                for (uint32_t j = r.begin; j < r.end; ++j)
                    by_word[neighbors_[j] / 64].emplace_back(neighbors_[j] % 64, j - r.begin);
                for (auto& [word, parts] : by_word) {
                    std::sort(parts.begin(), parts.end());
                    Group g{0, 0, word};
                    for (size_t k = 0; k < parts.size(); ++k) {
                        auto [bit, slot] = parts[k];
                        // Parallel edges require the standard sparse scan.
                        if (g.mask & (uint64_t{1} << bit)) {
                            g.slots = UINT64_MAX;
                            break;
                        }
                        g.mask |= uint64_t{1} << bit;
                        g.slots |= uint64_t(slot) << (4 * k);
                    }
                    groups_.push_back(g);
                }
            }
            group_ends_.push_back(static_cast<uint32_t>(groups_.size()));
        }
    }
    template <bool two_hop = false, bool vector_scan = false, bool word_scan = false>
    const auto& run(std::span<const uint32_t> events, uint32_t base) {
        for (const auto& seed : seeds) {
            active_[seed.cell] = 0;
            if constexpr (word_scan) occupied_words_[seed.cell / 64] = 0;
        }
        seeds.clear();
        seeds.reserve(events.size());
        candidates_.clear();
        for (auto id : events) {
            auto cell = id - base;
            if (active_[cell]) throw std::invalid_argument("Duplicate detection event in leaf");
            seeds.emplace_back().cell = cell;
            active_[cell] = static_cast<uint32_t>(seeds.size());
            if constexpr (word_scan) occupied_words_[cell / 64] |= uint64_t{1} << (cell % 64);
        }
#if defined(__x86_64__) || defined(__i386__)
        if constexpr (word_scan)
            scan_words();
        else if constexpr (vector_scan) {
            if (avx512_)
                scan_vector();
            else
                scan_scalar();
        } else
            scan_scalar();
#else
        if constexpr (word_scan)
            scan_words();
        else
            scan_scalar();
#endif
        for (uint8_t degree : {1, 2, 0})
            for (uint32_t i = 0; i < seeds.size(); ++i)
                if (seeds[i].degree == degree && seeds[i].mate == UNMATCHED) match(i);
        if constexpr (two_hop) complete_tight_two_hop();
        return *this;
    }

private:
    void scan_words() {
        for (auto& seed : seeds) {
            const auto& row = rows_[seed.cell];
            uint32_t slots = 0;
            bool fallback = row.end - row.begin > 16;
            seed.begin = static_cast<uint32_t>(candidates_.size());
            for (auto k = group_ends_[seed.cell]; k < group_ends_[seed.cell + 1]; ++k) {
                const auto& g = groups_[k];
                if (g.slots == UINT64_MAX) {
                    fallback = true;
                    break;
                }
                uint64_t hits = occupied_words_[g.word] & g.mask;
                while (hits) {
                    uint64_t lowest = hits & -hits;
                    uint32_t rank = std::popcount(g.mask & (lowest - 1));
                    auto j = (g.slots >> (4 * rank)) & 15;
                    slots |= 1u << j;
                    hits ^= lowest;
                }
            }
            if (fallback) {
                for (auto i = row.begin; i < row.end; ++i)
                    if (auto partner = active_[neighbors_[i]]) candidates_.push_back({partner - 1, i});
            } else {
                while (slots) {
                    auto i = row.begin + std::countr_zero(slots);
                    candidates_.push_back({active_[neighbors_[i]] - 1, i});
                    slots &= slots - 1;
                }
            }
            seed.end = static_cast<uint32_t>(candidates_.size());
            seed.degree = std::min(2u, seed.end - seed.begin + row.boundary);
        }
    }
    void scan_scalar() {
        for (auto& seed : seeds) {
            const auto& v = rows_[seed.cell];
            seed.begin = static_cast<uint32_t>(candidates_.size());
            for (auto i = v.begin; i < v.end; ++i)
                if (uint32_t partner = active_[neighbors_[i]]) candidates_.push_back({partner - 1, i});
            seed.end = static_cast<uint32_t>(candidates_.size());
            seed.degree = std::min(2u, seed.end - seed.begin + v.boundary);
        }
    }
#if defined(__x86_64__) || defined(__i386__)
    __attribute__((target("avx512f"))) void scan_vector() {
        alignas(64) uint32_t matches[16];
        for (auto& seed : seeds) {
            const auto& row = rows_[seed.cell];
            seed.begin = static_cast<uint32_t>(candidates_.size());
            for (uint32_t i = row.begin; i < row.end;) {
                const auto n = std::min(16u, row.end - i);
                const auto lanes = __mmask16((1u << n) - 1);
                const auto ids = _mm512_maskz_loadu_epi32(lanes, &neighbors_[i]);
                const auto slots =
                    _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), lanes, ids, active_.data(), 4);
                uint32_t occupied = _mm512_cmpneq_epi32_mask(slots, _mm512_setzero_si512());
                _mm512_mask_compressstoreu_epi32(matches, __mmask16(occupied), slots);
                for (uint32_t k = 0; occupied; ++k, occupied &= occupied - 1)
                    candidates_.push_back({matches[k] - 1, i + std::countr_zero(occupied)});
                i += n;
            }
            seed.end = static_cast<uint32_t>(candidates_.size());
            seed.degree = std::min(2u, seed.end - seed.begin + row.boundary);
        }
    }
#endif
    // Both arcs are tight against independent singleton duals. The middle
    // vertex has zero dual and is not a source, so the full two-edge path
    // realizes the sum of endpoint radii without changing any dual.
    void complete_tight_two_hop() {
        first_at_.resize(rows_.size());
        first_mask_.resize(rows_.size());
        touch_.clear();
        for (uint32_t i = 0; i < seeds.size(); ++i) {
            auto& a = seeds[i];
            if (a.mate != UNMATCHED) continue;
            const auto& v = rows_[a.cell];
            for (auto slot = v.begin; slot < v.end; ++slot) {
                const auto mid = neighbors_[slot];
                if (weights_[slot] != a.radius || active_[mid]) continue;
                const auto first = first_at_[mid];
                if (first && first - 1 != i && seeds[first - 1].mate == UNMATCHED) {
                    auto& b = seeds[first - 1];
                    b.mate = i;
                    a.mate = first - 1;
                    a.match_observables = b.match_observables = masks_[slot] ^ first_mask_[mid];
                    break;
                }
                if (!first) touch_.push_back(mid);
                first_at_[mid] = i + 1;
                first_mask_[mid] = masks_[slot];
            }
        }
        for (auto mid : touch_)
            first_at_[mid] = 0;
    }
    void grow(Seed& s) {
        if (s.grown) return;
        const auto& v = rows_[s.cell];
        Weight limit = v.cap;
        for (auto i = s.begin; i < s.end; ++i) {
            const auto& c = candidates_[i];
            limit = std::min(limit, weights_[c.edge] - seeds[c.other].radius);
        }
        if (v.begin < v.end || v.boundary) s.radius = limit & ~Weight{1};
        s.grown = true;
    }
    void match(uint32_t index) {
        auto& s = seeds[index];
        grow(s);
        for (auto i = s.begin; i < s.end; ++i) {
            const auto& c = candidates_[i];
            auto& partner = seeds[c.other];
            if (partner.mate != UNMATCHED) continue;
            auto w = weights_[c.edge];
            if (uint64_t(s.radius) + partner.radius < w) grow(partner);
            if (uint64_t(s.radius) + partner.radius != w) continue;
            partner.mate = index;
            s.mate = c.other;
            s.match_observables = partner.match_observables = masks_[c.edge];
            return;
        }
        const auto& v = rows_[s.cell];
        if (v.boundary && s.radius == v.boundary_weight) {
            s.mate = BOUNDARY;
            s.match_observables = v.boundary_mask;
        }
    }
};
} // namespace sbb::lazy
