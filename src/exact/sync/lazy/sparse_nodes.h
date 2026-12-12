#pragma once
#include <cstdint>
#include <vector>
#include "beyond_blossom/unstructured/flooder/detector_node.h"

namespace sbb::lazy {
// BB holds raw pointers in both its queue and the blossom hierarchy. Reserve
// the address range once, then construct states only when an interaction
// actually reaches that detector. A stale slot must pass the inverse-id check.
class SparseNodes {
    using Node = beyond_blossom::DetectorNode;
    std::vector<Node>* storage_ = nullptr;
    std::vector<uint32_t> slots_, ids_;
    uint32_t live_ = 0;

public:
    void configure(std::vector<Node>& storage, size_t logical_size) {
        storage_ = &storage;
        storage.reserve(logical_size);
        slots_.resize(logical_size);
    }
    void reset() { live_ = 0; }
    uint32_t id(const Node* n) const { return ids_[n - storage_->data()]; }
    Node* find(uint32_t id) const {
        uint32_t k = slots_[id];
        return k < live_ && ids_[k] == id ? storage_->data() + k : nullptr;
    }
    Node* get(uint32_t id) {
        if (auto* n = find(id)) return n;
        if (live_ == storage_->size()) {
            storage_->emplace_back();
            ids_.push_back(id);
        } else {
            (*storage_)[live_].reset();
            ids_[live_] = id;
        }
        slots_[id] = live_;
        return storage_->data() + live_++;
    }
};
} // namespace sbb::lazy
