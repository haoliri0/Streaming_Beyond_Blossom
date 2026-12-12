#pragma once
#include <cstdlib>
#include <string>
namespace ingress {
template <class Cadence> Cadence requested_cadence() {
    Cadence schedule;
    const char* bulk = std::getenv("SBB_LIVE_BULK");
    const char* tail = std::getenv("SBB_LIVE_TAIL");
    if (bulk) schedule.bulk = std::stoi(bulk);
    if (tail && std::stoi(tail) > 0) schedule.tail.push_back(std::stoi(tail));
    return schedule;
}
} // namespace ingress
