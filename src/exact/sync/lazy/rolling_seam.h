#pragma once
#include "cut_hook.h"

namespace sbb::lazy {
// For a synchronous merge only the previous cut and the newly installed cut
// are open at once. Their bitmaps can therefore alternate across all layers.
class RollingSeam {
public:
    struct Registry {
        std::map<std::array<int, 3>, std::vector<uint64_t>> crossings;
        std::array<std::vector<uint64_t>, 2> touched;
    };
    bool installed = false;

private:
    uint32_t first_ = 0, split_ = 0, end_ = 0;
    std::vector<uint64_t>* touched_ = nullptr;
    const std::vector<uint64_t>* crossings_ = nullptr;

public:
    void configure(const Graph& g, const Topology& topology, int t, int parity, Registry& registry) {
        first_ = g.offset(t - 1);
        split_ = g.offset(t);
        end_ = g.offset(t + 1);
        const std::array key{t >= 2 ? g.layer_type(t - 2) : -1, g.layer_type(t - 1), g.layer_type(t)};
        auto [it, fresh] = registry.crossings.try_emplace(key);
        auto& bitmap = it->second;
        if (fresh) {
            bitmap.resize((end_ - first_ + 63u) / 64u);
            for (uint32_t id = first_; id < end_; ++id) {
                if (topology.changed(id, id < split_ ? Topology::prefix : Topology::suffix)) {
                    const auto k = id - first_;
                    bitmap[k / 64] |= uint64_t{1} << (k % 64);
                }
            }
        }
        crossings_ = &bitmap;
        touched_ = &registry.touched[parity];
        if (touched_->size() < bitmap.size()) touched_->resize(bitmap.size());
    }
    void exchange() {
        if (!installed) std::fill_n(touched_->begin(), crossings_->size(), uint64_t{});
        installed = !installed;
    }
    Band band() {
        Band b;
        b.owner = this;
        b.first_id = first_;
        b.split_id = split_;
        b.end_id = end_;
        b.activate_id = [](void* owner, uint32_t id) {
            auto& cut = *static_cast<RollingSeam*>(owner);
            const auto k = id - cut.first_;
            (*cut.touched_)[k / 64] |= uint64_t{1} << (k % 64);
        };
        return b;
    }
    template <class F> void for_touched(F&& f) const {
        for (uint32_t j = 0; j < crossings_->size(); ++j) {
            auto bits = (*touched_)[j] & (*crossings_)[j];
            while (bits) {
                const auto id = first_ + 64 * j + std::countr_zero(bits);
                f(id, id < split_);
                bits &= bits - 1;
            }
        }
    }
};
} // namespace sbb::lazy
