#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>
namespace sbb {
// Only applies while a temporal worker constructs its own immutable schedule.
inline thread_local std::span<const uint8_t> requested_window_plans;
class WindowPlanSelection {
    std::vector<uint8_t> keep_;
    std::span<const uint8_t> previous_;

public:
    WindowPlanSelection(int windows, int group, int history, int index, int lanes)
        : keep_(windows), previous_(requested_window_plans) {
        for (int first = index * group; first < windows; first += lanes * group) {
            const int lo = std::max(0, first - std::max(history, 0) - 1);
            const int hi = std::min(windows, first + group);
            std::fill(keep_.begin() + lo, keep_.begin() + hi, 1);
        }
        requested_window_plans = keep_;
    }
    ~WindowPlanSelection() { requested_window_plans = previous_; }
};
} // namespace sbb
