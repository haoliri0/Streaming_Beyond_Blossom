#pragma once
#include "css_partition.h"
#include <immintrin.h>
#include <span>

namespace sbb::window {
// Retain the high-water allocation separately from the length of a block.
// A d+d projection reads only the relative map of its incoming d-round span.
struct RoutedBuffer {
    std::vector<uint32_t> storage;
    unsigned count = 0;
    void size(size_t n) {
        if (storage.size() < n) storage.resize(n);
        count = 0;
    }
    auto view() const { return std::span<const uint32_t>(storage.data(), count); }
};
class OrderedCssRoutes {
    struct Block {
        uint32_t base;
        std::array<uint32_t, 2> local;
        const std::vector<uint32_t>* table;
    };
    std::vector<Block> blocks_;
    std::map<std::vector<int>, std::vector<uint32_t>> tables_;

public:
    void configure(const Graph& g, const CssPartition& partition, std::span<const int> ends) {
        int t = 0;
        for (auto end : ends) {
            int next = end + int(end == g.rounds);
            std::vector<int> key;
            for (int k = t; k < next; ++k)
                key.push_back(g.layer_type(k));
            auto [it, new_map] = tables_.try_emplace(std::move(key));
            if (new_map) {
                std::array<uint32_t, 2> count{};
                auto& map = it->second;
                map.reserve(g.offset(next) - g.offset(t));
                for (int u = g.offset(t); u < g.offset(next); ++u) {
                    auto xy = g.xy(u);
                    int css = ((xy[0] + xy[1]) / 2) & 1;
                    auto ordinal = count[css]++;
                    map.push_back(2 * ordinal + css);
                }
            }
            blocks_.push_back(
                {uint32_t(g.offset(t)),
                 {uint32_t(partition.component(0).offset(t)), uint32_t(partition.component(1).offset(t))},
                 &it->second});
            t = end;
        }
    }
    template <int Wanted>
    void route(int k, std::span<const uint32_t> src, RoutedBuffer* zero, RoutedBuffer* one, int mode) const {
        auto& b = blocks_[k];
        auto* map = b.table->data();
        size_t j = 0;
        unsigned n0 = 0, n1 = 0;
        uint32_t* a = nullptr;
        uint32_t* z = nullptr;
        if constexpr (Wanted != 1) {
            zero->size(src.size());
            a = zero->storage.data();
        }
        if constexpr (Wanted != 0) {
            one->size(src.size());
            z = one->storage.data();
        }
#if defined(__AVX512F__)
        if (mode != 1) {
            auto base = _mm512_set1_epi32(b.base), b0 = _mm512_set1_epi32(b.local[0]),
                 b1 = _mm512_set1_epi32(b.local[1]);
            for (; j + 16 <= src.size(); j += 16) {
                auto ids = _mm512_sub_epi32(_mm512_loadu_si512(src.data() + j), base);
                auto code = _mm512_i32gather_epi32(ids, map, 4);
                __mmask16 c1 = _mm512_test_epi32_mask(code, _mm512_set1_epi32(1));
                auto ord = _mm512_srli_epi32(code, 1);
                unsigned num1 = std::popcount(uint16_t(c1));
                if constexpr (Wanted != 1) {
                    _mm512_mask_compressstoreu_epi32(a + n0, __mmask16(~c1), _mm512_add_epi32(ord, b0));
                    n0 += 16 - num1;
                }
                if constexpr (Wanted != 0) {
                    _mm512_mask_compressstoreu_epi32(z + n1, c1, _mm512_add_epi32(ord, b1));
                    n1 += num1;
                }
            }
        }
#endif
        for (; j < src.size(); ++j) {
            auto code = map[src[j] - b.base], ord = code >> 1;
            unsigned c = code & 1;
            if constexpr (Wanted != 1) {
                a[n0] = b.local[0] + ord;
                n0 += 1 - c;
            }
            if constexpr (Wanted != 0) {
                z[n1] = b.local[1] + ord;
                n1 += c;
            }
        }
        if constexpr (Wanted != 1) zero->count = n0;
        if constexpr (Wanted != 0) one->count = n1;
    }
    void split(int k, std::span<const uint32_t> in, RoutedBuffer& a, RoutedBuffer& b, int mode) const {
        route<-1>(k, in, &a, &b, mode);
    }
    void select(int k, int css, std::span<const uint32_t> in, RoutedBuffer& out, int mode) const {
        if (css)
            route<1>(k, in, nullptr, &out, mode);
        else
            route<0>(k, in, &out, nullptr, mode);
    }
};
} // namespace sbb::window
