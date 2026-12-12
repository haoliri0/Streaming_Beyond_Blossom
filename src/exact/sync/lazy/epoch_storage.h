#ifndef SBB_EPOCH_STORAGE_H
#define SBB_EPOCH_STORAGE_H
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace sbb::lazy {
// Each page belongs to one decoder. Reset reuses its memory on the next shot.
class EpochStorage {
    struct Page {
        std::unique_ptr<std::byte[]> memory;
        size_t capacity;
    };
    std::vector<Page> pages_;
    size_t active_ = 0, used_ = 0;

public:
    void* allocate(size_t bytes, size_t align) {
        if (bytes > std::numeric_limits<size_t>::max() - align) throw std::bad_alloc();
        for (;;) {
            if (active_ == pages_.size()) {
                const auto size = std::max<size_t>(65536, bytes + align);
                pages_.push_back({std::make_unique_for_overwrite<std::byte[]>(size), size});
            }
            auto& page = pages_[active_];
            const size_t start = (used_ + align - 1) & ~(align - 1);
            if (start <= page.capacity && bytes <= page.capacity - start) {
                used_ = start + bytes;
                return page.memory.get() + start;
            }
            ++active_;
            used_ = 0;
        }
    }
    void rewind() { active_ = used_ = 0; }
};
inline thread_local EpochStorage* current_epoch = nullptr;
class EpochBinding {
    EpochStorage* previous_;

public:
    explicit EpochBinding(EpochStorage* bank) : previous_(std::exchange(current_epoch, bank)) {}
    ~EpochBinding() { current_epoch = previous_; }
};
// BB stores only trivially copyable detector pointers and RegionEdge values in
// the two vectors of a flood region. Standalone BB calls use ordinary owned
// spill storage. A bound decoder allocates spills in its shot's shared pages.
template <class T, uint32_t Inline> class EpochVector {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(alignof(T) <= alignof(std::max_align_t));
    std::array<T, Inline> local_{};
    T* spill_ = nullptr;
    uint32_t size_ = 0, capacity_ = Inline;
    bool owned_ = false;
    inline static T empty_slot_{};
    T* data() {
        if (spill_) return spill_;
        if constexpr (Inline)
            return local_.data();
        else
            return &empty_slot_;
    }
    const T* data() const {
        if (spill_) return spill_;
        if constexpr (Inline)
            return local_.data();
        else
            return &empty_slot_;
    }
    void discard() {
        if (owned_) std::allocator<T>{}.deallocate(spill_, capacity_);
    }
    void transfer(EpochVector& x) {
        if constexpr (Inline) local_ = x.local_;
        spill_ = std::exchange(x.spill_, nullptr);
        size_ = std::exchange(x.size_, 0);
        capacity_ = std::exchange(x.capacity_, Inline);
        owned_ = std::exchange(x.owned_, false);
    }

public:
    EpochVector() = default;
    ~EpochVector() { discard(); }
    EpochVector(EpochVector&& x) noexcept { transfer(x); }
    EpochVector& operator=(EpochVector&& x) noexcept {
        if (this != &x) {
            discard();
            transfer(x);
        }
        return *this;
    }
    EpochVector& operator=(std::vector<T>&& src) {
        if (src.size() > UINT32_MAX) throw std::length_error("BB region payload too large");
        reserve(src.size());
        if (!src.empty()) std::memcpy(data(), src.data(), sizeof(T) * src.size());
        size_ = src.size();
        src.clear();
        return *this;
    }
    void reserve(size_t limit) {
        if (limit <= capacity_) return;
        const size_t n = std::max<size_t>(limit, 2ull * capacity_);
        if (n > UINT32_MAX || n > SIZE_MAX / sizeof(T))
            throw std::length_error("BB region payload too large");
        bool owned = !current_epoch;
        T* p = owned ? std::allocator<T>{}.allocate(n)
                     : static_cast<T*>(current_epoch->allocate(n * sizeof(T), alignof(T)));
        if (size_) std::memcpy(p, data(), sizeof(T) * size_);
        discard();
        spill_ = p;
        capacity_ = n;
        owned_ = owned;
    }
    auto begin() { return data(); }
    auto end() { return data() + size_; }
    auto begin() const { return data(); }
    auto end() const { return data() + size_; }
    uint32_t size() const { return size_; }
    bool empty() const { return !size_; }
    T& operator[](size_t i) { return data()[i]; }
    const T& operator[](size_t i) const { return data()[i]; }
    T& front() { return data()[0]; }
    const T& front() const { return data()[0]; }
    T& back() { return data()[size_ - 1]; }
    const T& back() const { return data()[size_ - 1]; }
    void clear() { size_ = 0; }
    void pop_back() { --size_; }
    void push_back(T v) {
        reserve(size_t(size_) + 1);
        std::construct_at(data() + size_, v);
        ++size_;
    }
    bool operator==(const EpochVector& x) const {
        return size_ == x.size_ && std::equal(begin(), end(), x.begin());
    }
};
} // namespace sbb::lazy
#endif
