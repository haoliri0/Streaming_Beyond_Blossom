#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace ingress {
constexpr uint32_t ready_magic = 0x494e4731;
constexpr uint32_t block_magic = 0x424c4b31;
constexpr uint32_t result_magic = 0x52455331;
inline int64_t now() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) throw std::system_error(errno, std::generic_category());
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline ssize_t receive(int fd, void* data, size_t bytes) {
    ssize_t n;
    do {
        n = recv(fd, data, bytes, MSG_TRUNC);
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::system_error(errno, std::generic_category(), "recv");
    return n;
}
inline void send_exact(int fd, const void* data, size_t bytes) {
    ssize_t n;
    do {
        n = send(fd, data, bytes, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::system_error(errno, std::generic_category(), "send");
    check(size_t(n) == bytes, "Incomplete seqpacket send");
}
template <class T> inline T recv_one(int fd) {
    T obj{};
    check(receive(fd, &obj, sizeof(obj)) == ssize_t(sizeof(obj)), "Invalid fixed-size seqpacket");
    return obj;
}
struct Start {
    uint32_t magic, shots, rounds, distance;
    int64_t origin, period;
};
struct Chunk {
    uint32_t magic, shot, block, end, final, count;
    int64_t due, before_send;
};
struct Result {
    uint32_t magic, shot, blocks, events;
    int32_t frame, flag;
    int64_t weight, due, send_start, received, push_start, push_end, send_result;
    int64_t reset;
};
static_assert(sizeof(Chunk) == 40 && std::is_trivially_copyable_v<Result>);
inline int64_t p99(std::vector<int64_t>& times) {
    auto pos = times.begin() + ((99 * times.size() + 99) / 100) - 1;
    std::nth_element(times.begin(), pos, times.end());
    return *pos;
}
} // namespace ingress
