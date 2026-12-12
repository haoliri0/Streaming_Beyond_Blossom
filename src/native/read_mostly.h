#pragma once
#include <memory>
#include <vector>
namespace beyond_blossom::structured {
// A native structured graph is constructed with independent topology arrays.
// An explicitly read-only solver may then share identical completed arrays.
// Retained shared ownership lets outstanding workers finish in any order.
template <class T> class ReadMostlyArray {
    std::shared_ptr<std::vector<T>> values_ = std::make_shared<std::vector<T>>();
    T* data_ = nullptr;
#ifdef SBB_SHARED_DICTIONARY
    std::shared_ptr<std::vector<uint32_t>> indices_;
    const uint32_t* index_ = nullptr;
    size_t logical_size_ = 0;
#endif
public:
#ifdef SBB_SHARED_DICTIONARY
    void resize(size_t n) {
        values_->resize(n);
        logical_size_ = n;
        data_ = values_->data();
    }
    void resize(size_t n, const T& value) {
        values_->resize(n, value);
        logical_size_ = n;
        data_ = values_->data();
    }
    size_t size() const { return logical_size_; }
    T& operator[](size_t i) { return data_[index_ ? index_[i] : i]; }
    const T& operator[](size_t i) const { return data_[index_ ? index_[i] : i]; }
    const uint32_t* index_data() const { return index_; }
    void compact(const std::vector<uint32_t>& representatives,
                 std::shared_ptr<std::vector<uint32_t>> indices) {
        auto compact = std::make_shared<std::vector<T>>();
        compact->reserve(representatives.size());
        for (auto u : representatives)
            compact->push_back(data_[u]);
        values_ = std::move(compact);
        data_ = values_->data();
        indices_ = std::move(indices);
        index_ = indices_->data();
    }
    void share_from(const ReadMostlyArray& other) {
        values_ = other.values_;
        data_ = values_->data();
        indices_ = other.indices_;
        index_ = other.index_;
        logical_size_ = other.logical_size_;
    }
#else
    void resize(size_t n) {
        values_->resize(n);
        data_ = values_->data();
    }
    void resize(size_t n, const T& value) {
        values_->resize(n, value);
        data_ = values_->data();
    }
    size_t size() const { return values_->size(); }
    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }
    void share_from(const ReadMostlyArray& other) {
        values_ = other.values_;
        data_ = values_->data();
    }
#endif
    bool empty() const { return !size(); }
    T* data() { return data_; }
    const T* data() const { return data_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + size(); }
};
} // namespace beyond_blossom::structured
