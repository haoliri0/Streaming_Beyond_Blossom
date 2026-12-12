#pragma once
#include "protocol.h"
#include <atomic>
#include <cstdlib>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>

namespace ingress {
// Each endpoint has exactly one writer. The two indexes occupy different
// cache lines. Publishing head after the slot copy makes all bytes visible.
// Publishing tail only after the reader has finished makes slot reuse safe.
class Ring {
    static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
    std::byte* bytes_ = nullptr;
    size_t mapped_ = 0, capacity_ = 0, stride_ = 0;
    uint64_t ticket_ = 0;
    std::atomic_ref<uint64_t> head() const {
        return std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(bytes_));
    }
    std::atomic_ref<uint64_t> tail() const {
        return std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(bytes_ + 64));
    }
    std::byte* slot() { return bytes_ + 128 + (ticket_ % capacity_) * stride_; }

public:
    uint64_t full_events = 0;
    int64_t full_wait_ns = 0;
    explicit Ring(const char* variable) {
        const char* value = std::getenv(variable);
        if (!value) return;
        int fd = std::stoi(value);
        const char* cap = std::getenv("SBB_LIVE_RING_SLOTS");
        check(cap != nullptr, "Missing shared ring capacity");
        capacity_ = std::stoull(cap);
        struct stat s{};
        check(capacity_ >= 2 && fstat(fd, &s) == 0 && s.st_size > 128, "Invalid shared ring");
        mapped_ = s.st_size;
        check((mapped_ - 128) % capacity_ == 0, "Invalid slot array length");
        stride_ = (mapped_ - 128) / capacity_;
        check(stride_ % 64 == 0 && stride_ >= 64, "Misaligned shared slots");
        void* p = mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "Shared ring map");
        bytes_ = static_cast<std::byte*>(p);
    }
    ~Ring() {
        if (bytes_) munmap(bytes_, mapped_);
    }
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    explicit operator bool() const { return bytes_ != nullptr; }
    void put(const void* first, size_t n, const void* second = nullptr, size_t m = 0) {
        check(n + m <= stride_ - 8, "Data exceeds configured shared slot");
        if (ticket_ - tail().load(std::memory_order_acquire) >= capacity_) {
            ++full_events;
            auto begin = now();
            while (ticket_ - tail().load(std::memory_order_acquire) >= capacity_)
                _mm_pause();
            full_wait_ns += now() - begin;
        }
        auto* p = slot();
        uint64_t count = n + m;
        std::memcpy(p, &count, 8);
        std::memcpy(p + 8, first, n);
        if (m) std::memcpy(p + 8 + n, second, m);
        head().store(++ticket_, std::memory_order_release);
    }
    std::span<const std::byte> peek() {
        while (head().load(std::memory_order_acquire) == ticket_)
            _mm_pause();
        auto* p = slot();
        uint64_t count;
        std::memcpy(&count, p, 8);
        check(count <= stride_ - 8, "Invalid shared slot size");
        return {p + 8, size_t(count)};
    }
    void pop() { tail().store(++ticket_, std::memory_order_release); }
};
inline bool polling_collector() {
    const char* value = std::getenv("SBB_LIVE_TRANSPORT");
    return value && std::string(value) == "socket-poll";
}
inline Result poll_result(int fd) {
    Result r{};
    while (true) {
        auto n = recv(fd, &r, sizeof(r), MSG_TRUNC | MSG_DONTWAIT);
        if (n == ssize_t(sizeof(r))) return r;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            _mm_pause();
            continue;
        }
        throw std::runtime_error("Invalid polled result packet");
    }
}
} // namespace ingress
