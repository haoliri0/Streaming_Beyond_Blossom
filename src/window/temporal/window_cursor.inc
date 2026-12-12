// Included after FastWindowDecoder::Impl so a worker can restore the
// previously held block and its incoming boundary without replaying the prefix.
#include "window_cursor.h"
namespace sbb {
void WindowCursor::restore(FastWindowDecoder& solver, int left, std::span<const uint32_t> held,
                           std::span<const uint32_t> flips) {
    solver.reset();
    auto& impl = *solver.impl_;
    if (impl.stripes) throw std::invalid_argument("A restarted cursor requires a whole-window solver");
    impl.holding_from = left * impl.graph.distance;
    impl.received = impl.holding_from + impl.graph.distance;
    impl.block_index = left + 1;
    [&]<class State>(State& state) {
        if constexpr (requires {
                          state.stream_split;
                          state.held_css;
                      }) {
            if (state.stream_split) {
                const int prev = std::max(0, left - 1),
                          base = state.graph.offset(prev * state.graph.distance);
                state.split_by_css(*state.schedule.at(prev), base, held, state.held_css);
                return;
            }
        }
        state.held.assign(held.begin(), held.end());
    }(impl);
    impl.flips.assign(flips.begin(), flips.end());
}
void WindowCursor::clear_output(FastWindowDecoder& solver) {
    auto& impl = *solver.impl_;
    impl.cost = 0;
    impl.pred = 0;
    impl.flagged = false;
}
std::span<const uint32_t> WindowCursor::carry(FastWindowDecoder& solver) {
    auto& flips = solver.impl_->flips;
    parity_reduce(flips);
    return flips;
}
} // namespace sbb
