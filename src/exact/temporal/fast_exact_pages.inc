// An append-only logical array whose completed pages can be recycled without
// touching their elements. All stored certificate records are trivial values.
// Absolute indices retain their identities until the shot is released.
template <class T, size_t page_bits = 8> class CertificatePages {
    static_assert(std::is_trivially_copyable_v<T>);
    static constexpr size_t page_size = size_t{1} << page_bits;
    using Page = std::array<T, page_size>;
    std::vector<std::unique_ptr<Page>> pages_, available_;
    size_t first_ = 0, next_ = 0;

public:
    size_t size() const { return next_; }
    size_t first() const { return first_; }
    size_t retained() const { return next_ - first_; }
    const T& operator[](size_t index) const { return (*pages_[index >> page_bits])[index & (page_size - 1)]; }
    T& operator[](size_t index) { return (*pages_[index >> page_bits])[index & (page_size - 1)]; }
    void push_back(const T& t) {
        if (!(next_ & (page_size - 1))) {
            if (available_.empty())
                pages_.push_back(std::make_unique_for_overwrite<Page>());
            else {
                pages_.push_back(std::move(available_.back()));
                available_.pop_back();
            }
        }
        (*this)[next_++] = t;
    }
    void discard(size_t limit) {
        for (size_t p = first_ >> page_bits; p < limit >> page_bits; ++p)
            available_.push_back(std::move(pages_[p]));
        first_ = limit;
    }
    void clear() {
        for (size_t p = first_ >> page_bits; p < pages_.size(); ++p)
            if (pages_[p]) available_.push_back(std::move(pages_[p]));
        first_ = next_ = 0;
        pages_.clear();
    }
};
struct PrunedHistory {};
