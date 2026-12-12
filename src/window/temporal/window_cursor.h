#pragma once
#include "fast_window.h"

namespace sbb {
// A committed sliding-window correction can only change the pending syndrome
// through odd endpoints of its edges at the first layer of the held block.
struct WindowCursor {
    static void restore(FastWindowDecoder&, int left, std::span<const uint32_t> held,
                        std::span<const uint32_t> flips);
    static void clear_output(FastWindowDecoder&);
    static std::span<const uint32_t> carry(FastWindowDecoder&);
};
} // namespace sbb
