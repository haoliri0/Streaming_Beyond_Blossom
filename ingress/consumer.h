#pragma once
#include "ring.h"
#include "graph.h"
#include <cstddef>
#include <fstream>
#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#include <cstdlib>
#include <iostream>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>

namespace ingress {
// The process starts with only a geometry path and two AF_UNIX descriptors.
// Once geometry and worker threads have been initialized, every thread loses
// the ability to open files. The first saved block trace was opened beforehand.
inline void prohibit_file_opens() {
    DIR* handles = opendir("/proc/self/fd");
    check(handles != nullptr, "Cannot inspect consumer descriptors");
    while (auto* entry = readdir(handles)) {
        char* stop = nullptr;
        long fd = strtol(entry->d_name, &stop, 10);
        if (stop == entry->d_name || *stop || fd == dirfd(handles)) continue;
        struct stat st{};
        check(fstat(fd, &st) == 0, "Cannot inspect consumer descriptor");
        if (S_ISREG(st.st_mode))
            check((fcntl(fd, F_GETFL) & O_ACCMODE) == O_WRONLY, "Consumer inherited a readable regular file");
    }
    closedir(handles);
    std::vector<sock_filter> rules;
    rules.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));
    for (int syscall_number : {SYS_open, SYS_openat, SYS_openat2, SYS_creat}) {
        rules.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(syscall_number), 0, 1));
        rules.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES));
    }
    rules.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    sock_fprog program{static_cast<unsigned short>(rules.size()), rules.data()};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) ||
        syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &program))
        throw std::system_error(errno, std::generic_category(), "Cannot install all-thread file-open filter");
    errno = 0;
    check(syscall(SYS_openat, AT_FDCWD, "/dev/null", O_RDONLY, 0) == -1 && errno == EACCES,
          "Consumer open guard is inactive");
}
struct Timing {
    int64_t queue, service, late;
};
struct First {
    Chunk h;
    int64_t recv, push, end;
};
template <class Decoder>
void consume(const sbb::Graph& g, Decoder& solver, int data, int result, const char* trace_path) {
    std::ofstream first_file(trace_path);
    check(bool(first_file), "Cannot open first-block trace");
    std::ofstream aggregate(std::string(trace_path) + ".aggregate.csv");
    check(bool(aggregate), "Cannot open aggregate trace");
    Ring inbound("SBB_LIVE_DATA_RING_FD"), outbound("SBB_LIVE_RESULT_RING_FD");
    check(bool(inbound) == bool(outbound), "Both shared channels must have matching mode");
    prohibit_file_opens();
    std::cerr << "readable_regular_descriptors=0 seccomp_tsync_open_probe=EACCES data_fd=" << data
              << " result_fd=" << result << "\n";
    send_exact(data, &ready_magic, sizeof(ready_magic));
    auto start = recv_one<Start>(data);
    check(start.magic == ready_magic && start.rounds == unsigned(g.rounds) &&
              start.distance == unsigned(g.distance) && start.shots > 0 && start.period > 0,
          "Mismatched stream setup");
    std::vector<int> ends;
    if constexpr (requires { solver.block_ends(); }) {
        ends = solver.block_ends();
    } else {
        for (int64_t t = g.distance; t < g.rounds; t += g.distance)
            ends.push_back(t);
        ends.push_back(g.rounds);
    }
    size_t maximum = 0;
    int prev = 0;
    for (int end : ends) {
        int hi = g.offset(end + int(end == g.rounds));
        maximum = std::max(maximum, size_t(hi - prev));
        prev = hi;
    }
    std::vector<uint32_t> payload(maximum);
    std::vector<std::vector<Timing>> times(start.shots, std::vector<Timing>(ends.size()));
    std::vector<First> first(ends.size());
    std::vector<uint64_t> full_count(start.shots);
    std::vector<int64_t> full_ns(start.shots);
    for (unsigned i = 0; i < start.shots; ++i) {
        auto full_before = outbound.full_events;
        auto stall_before = outbound.full_wait_ns;
        int lo = 0;
        uint32_t n = 0;
        auto begin = now();
        solver.reset();
        int64_t reset = now() - begin;
        for (size_t k = 0; k < ends.size(); ++k) {
            Chunk h{};
            ssize_t bytes;
            int64_t got;
            const uint32_t* ids_begin = payload.data();
            if (inbound) {
                auto packet = inbound.peek();
                got = now();
                bytes = packet.size();
                check(packet.size() >= sizeof(Chunk), "Incomplete shared data header");
                std::memcpy(&h, packet.data(), sizeof(h));
                // The producer copies uint32_t detector values into aligned
                // storage and release-publishes the slot. Keep it occupied
                // until the synchronous decoder has consumed this span.
                ids_begin = reinterpret_cast<const uint32_t*>(packet.data() + sizeof(h));
            } else {
                iovec buffers[2] = {{&h, sizeof(h)}, {payload.data(), payload.size() * 4}};
                msghdr msg{};
                msg.msg_iov = buffers;
                msg.msg_iovlen = 2;
                do {
                    bytes = recvmsg(data, &msg, MSG_TRUNC);
                } while (bytes < 0 && errno == EINTR);
                got = now();
                check(bytes >= ssize_t(sizeof(Chunk)) && !(msg.msg_flags & MSG_TRUNC),
                      "Incomplete data header or truncated payload");
            }
            int end = ends[k], hi = g.offset(end + int(k + 1 == ends.size()));
            int64_t due = start.origin + (int64_t(i) * g.rounds + end) * start.period;
            check(h.magic == block_magic && h.shot == i && h.block == k && int(h.end) == end &&
                      h.final == unsigned(k + 1 == ends.size()) && h.due == due && h.before_send >= due &&
                      got >= h.before_send && h.count <= unsigned(hi - lo) &&
                      size_t(bytes) == sizeof(h) + size_t(h.count) * 4,
                  "Causal packet contract failed");
            std::span<const uint32_t> ids(ids_begin, h.count);
            check(std::is_sorted(ids.begin(), ids.end()) &&
                      std::adjacent_find(ids.begin(), ids.end()) == ids.end() &&
                      (ids.empty() || (ids.front() >= unsigned(lo) && ids.back() < unsigned(hi))),
                  "Out-of-block detector");
            lo = hi;
            n += h.count;
            auto push = now();
            solver.push(ids, h.final);
            Result answer{};
            if (h.final) {
                answer.frame = solver.prediction();
                answer.weight = solver.weight();
                if constexpr (requires { solver.flagged(); }) answer.flag = solver.flagged();
            }
            // The final service interval includes extracting the result.
            // Transmission and collector scheduling are measured separately.
            auto done = now();
            if (h.final) {
                answer.magic = result_magic;
                answer.shot = i;
                answer.blocks = k + 1;
                answer.events = n;
                answer.due = due;
                answer.send_start = h.before_send;
                answer.received = got;
                answer.push_start = push;
                answer.push_end = done;
                answer.reset = reset;
                answer.send_result = now();
                if (outbound)
                    outbound.put(&answer, sizeof(answer));
                else
                    send_exact(result, &answer, sizeof(answer));
            }
            if (inbound) inbound.pop();
            times[i][k] = {got - h.before_send, done - push, h.before_send - due};
            if (!i) first[k] = {h, got, push, done};
        }
        full_count[i] = outbound.full_events - full_before;
        full_ns[i] = outbound.full_wait_ns - stall_before;
        if constexpr (requires { solver.release_shot(); }) solver.release_shot();
    }
    first_file
        << "block,end,events,final,scheduled_ns,send_start_ns,recv_return_ns,push_start_ns,push_end_ns\n";
    for (auto& v : first)
        first_file << v.h.block << ',' << v.h.end << ',' << v.h.count << ',' << v.h.final << ',' << v.h.due
                   << ',' << v.h.before_send << ',' << v.recv << ',' << v.push << ',' << v.end << '\n';
    std::cout << "shot,p99_socket_queue_ns,max_socket_queue_ns,p99_service_ns,max_service_ns,p99_producer_"
                 "late_ns,max_producer_late_ns,service_sum_ns,queue_sum_ns,result_ring_full_events,result_"
                 "ring_backpressure_ns\n";
    std::vector<int64_t> queue_all, service_all, late_all;
    for (unsigned i = 0; i < start.shots; ++i) {
        std::vector<int64_t> q, s, l;
        int64_t sum_q = 0, sum_s = 0;
        for (auto v : times[i]) {
            q.push_back(v.queue);
            s.push_back(v.service);
            l.push_back(v.late);
            sum_q += v.queue;
            sum_s += v.service;
        }
        queue_all.insert(queue_all.end(), q.begin(), q.end());
        service_all.insert(service_all.end(), s.begin(), s.end());
        late_all.insert(late_all.end(), l.begin(), l.end());
        auto mq = *std::max_element(q.begin(), q.end()), ms = *std::max_element(s.begin(), s.end()),
             ml = *std::max_element(l.begin(), l.end());
        std::cout << i << ',' << p99(q) << ',' << mq << ',' << p99(s) << ',' << ms << ',' << p99(l) << ','
                  << ml << ',' << sum_s << ',' << sum_q << ',' << full_count[i] << ',' << full_ns[i] << '\n';
    }
    aggregate << "packets,p99_socket_queue_ns,p99_service_ns,p99_producer_late_ns\n"
              << queue_all.size() << ',' << p99(queue_all) << ',' << p99(service_all) << ',' << p99(late_all)
              << '\n';
}
} // namespace ingress
