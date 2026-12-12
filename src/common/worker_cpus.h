#pragma once
#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace sbb::timing {
// The command's affinity mask is the complete budget for this one shot.
// Bind the coordinator before constructing the pinned worker pool.
class CpuBudget {
    cpu_set_t original_{};
    std::vector<int> workers_;

public:
    explicit CpuBudget(size_t at_least = 1) {
        if (sched_getaffinity(0, sizeof(original_), &original_) < 0)
            throw std::system_error(errno, std::system_category(), "read CPU allowance");
        std::vector<int> allowed;
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &original_)) allowed.push_back(i);
        if (allowed.size() < at_least || allowed.empty())
            throw std::invalid_argument("insufficient CPU allowance");
        workers_.assign(allowed.begin() + 1, allowed.end());
        cpu_set_t main;
        CPU_ZERO(&main);
        CPU_SET(allowed[0], &main);
        int err = pthread_setaffinity_np(pthread_self(), sizeof(main), &main);
        if (err) throw std::system_error(err, std::system_category(), "pin coordinator");
    }
    ~CpuBudget() { pthread_setaffinity_np(pthread_self(), sizeof(original_), &original_); }
    CpuBudget(const CpuBudget&) = delete;
    CpuBudget& operator=(const CpuBudget&) = delete;
    const auto& workers() const { return workers_; }
};
} // namespace sbb::timing
