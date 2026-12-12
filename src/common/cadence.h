#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace sbb {
struct FusionCadence {
    int bulk = 0;          // zero selects the code distance
    std::vector<int> tail; // optional trailing chunk lengths, in time order

    std::vector<int> ends(int distance, int rounds) const {
        const int b = bulk ? bulk : distance;
        if (b < 2) throw std::invalid_argument("Bulk fusion length must be at least two");
        int64_t suffix = 0;
        for (size_t i = 0; i < tail.size(); ++i) {
            if (tail[i] < (i + 1 == tail.size() ? 1 : 2))
                throw std::invalid_argument("Overlapping internal cuts");
            suffix += tail[i];
        }
        if (suffix > rounds) throw std::invalid_argument("Fusion tail exceeds experiment length");
        int before = rounds - static_cast<int>(suffix);
        std::vector<int> out;
        if (tail.empty()) {
            for (int64_t t = b; t < rounds; t += b)
                out.push_back(static_cast<int>(t));
            out.push_back(rounds);
        } else {
            // Align the regular sequence from its terminal end. A shorter
            // first block is valid because no earlier artificial cut exists.
            if (int rem = before % b; rem) out.push_back(rem);
            int64_t start = out.empty() ? 0 : out.back();
            for (int64_t end = start + b; end <= before; end += b)
                out.push_back(int(end));
            for (auto size : tail) {
                before += size;
                out.push_back(before);
            }
        }
        return out;
    }
};
} // namespace sbb
