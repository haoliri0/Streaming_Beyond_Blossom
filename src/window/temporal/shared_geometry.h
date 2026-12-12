#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace sbb {
// Every registry belongs to one physical graph and one decoder. All vectors
// become read-only before they are published to another window worker.
class WindowTableRegistry {
    std::mutex lock_;
    std::condition_variable changed_;
    std::map<std::vector<int>, std::weak_ptr<const void>> tables_;
    int building_ = 0;
    int limit_ = 4;

public:
    WindowTableRegistry() {
        if (auto value = std::getenv("SBB_WINDOW_PIPE_BUILD_JOBS")) limit_ = std::max(1, std::atoi(value));
    }
    void enter() {
        std::unique_lock lock(lock_);
        changed_.wait(lock, [this] { return building_ < limit_; });
        ++building_;
    }
    void leave() {
        {
            std::lock_guard lock(lock_);
            --building_;
        }
        changed_.notify_one();
    }
    template <class T>
    std::shared_ptr<const T> intern(std::vector<int> key, const std::shared_ptr<T>& local) {
        std::shared_ptr<const T> other;
        {
            std::lock_guard lock(lock_);
            auto& entry = tables_[std::move(key)];
            other = std::static_pointer_cast<const T>(entry.lock());
            if (!other) {
                entry = local;
                return local;
            }
        }
        return local->equivalent(*other) ? other : local;
    }
};
inline thread_local WindowTableRegistry* current_window_tables = nullptr;
class WindowTableBinding {
    WindowTableRegistry* previous_;
    WindowTableRegistry& registry_;

public:
    explicit WindowTableBinding(WindowTableRegistry& registry)
        : previous_(current_window_tables), registry_(registry) {
        registry_.enter();
        current_window_tables = &registry_;
    }
    ~WindowTableBinding() {
        current_window_tables = previous_;
        registry_.leave();
    }
};

// The backing vector is assigned once at the end of construction. Hot paths
// can still hand the original vector or its data pointer to the native kernel.
template <class T> class WindowTableView {
    const std::vector<T>* data_ = nullptr;

public:
    void bind(const std::vector<T>& v) { data_ = &v; }
    operator const std::vector<T>&() const { return *data_; }
    const std::vector<T>* operator&() const { return data_; }
    decltype(auto) operator[](size_t i) const { return (*data_)[i]; }
    size_t size() const { return data_->size(); }
    bool empty() const { return data_->empty(); }
    auto begin() const { return data_->begin(); }
    auto end() const { return data_->end(); }
};
} // namespace sbb
