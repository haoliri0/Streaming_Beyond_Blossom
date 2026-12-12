#include "ring.h"
#include "cadence.h"
#include "settings.h"
#include "graph.h"
#include <fstream>
#include <immintrin.h>
#include <iostream>

using namespace ingress;
struct Shot {
    std::vector<uint32_t> ids, ends;
};
struct Sent {
    int64_t before, after;
};
int main(int argc, char** argv) try {
    if (argc != 7)
        throw std::invalid_argument("producer GRAPH SHOTS_FILE COUNT SOCKET_FD PERIOD_NS FIRST_BLOCK_TRACE");
    sbb::Graph g(argv[1]);
    std::ifstream input(argv[2], std::ios::binary);
    check(bool(input), "Cannot open producer syndrome file");
    int count = std::stoi(argv[3]), fd = std::stoi(argv[4]);
    int64_t period = std::stoll(argv[5]);
    Ring ring("SBB_LIVE_DATA_RING_FD");
    check(count > 0 && period > 0, "Invalid traffic parameters");
    std::ofstream first(argv[6]);
    check(bool(first), "Cannot open producer trace");
    auto ends = requested_cadence<sbb::FusionCadence>().ends(g.distance, g.rounds);
    std::vector<Shot> shots(count);
    for (auto& shot : shots) {
        uint32_t n;
        input.read(reinterpret_cast<char*>(&n), 4);
        check(bool(input) && n <= uint32_t(g.offset(g.rounds + 1)), "Malformed producer shot count");
        shot.ids.resize(n);
        input.read(reinterpret_cast<char*>(shot.ids.data()), size_t(n) * 4);
        check(bool(input) && std::is_sorted(shot.ids.begin(), shot.ids.end()) &&
                  std::adjacent_find(shot.ids.begin(), shot.ids.end()) == shot.ids.end(),
              "Malformed producer IDs");
        size_t pos = 0;
        for (int end : ends) {
            auto limit = unsigned(g.offset(end + int(end == g.rounds)));
            while (pos < n && shot.ids[pos] < limit)
                ++pos;
            shot.ends.push_back(pos);
        }
        check(pos == n, "Out-of-range producer detector");
    }
    input.close();
    check(recv_one<uint32_t>(fd) == ready_magic, "Consumer setup handshake failed");
    auto origin = now() + 20'000'000;
    Start start{ready_magic, uint32_t(count), uint32_t(g.rounds), uint32_t(g.distance), origin, period};
    send_exact(fd, &start, sizeof(start));
    std::vector<Sent> final(count), trace(ends.size());
    std::vector<std::vector<int64_t>> all_writes(count, std::vector<int64_t>(ends.size())),
        all_lates(count, std::vector<int64_t>(ends.size()));
    struct Sample {
        int64_t write_p99, write_max, late_p99, late_max;
        uint64_t full_events;
        int64_t full_ns;
    };
    std::vector<Sample> stats(count);
    for (int i = 0; i < count; ++i) {
        auto full_before = ring.full_events;
        auto stall_before = ring.full_wait_ns;
        const auto& shot = shots[i];
        uint32_t prev = 0;
        auto& writes = all_writes[i];
        auto& lates = all_lates[i];
        for (size_t k = 0; k < ends.size(); ++k) {
            int end = ends[k];
            uint32_t stop = shot.ends[k];
            bool last = k + 1 == ends.size();
            int64_t due = origin + (int64_t(i) * g.rounds + end) * period;
            Chunk h{block_magic,    uint32_t(i), uint32_t(k), uint32_t(end),
                    uint32_t(last), stop - prev, due,         0};
            iovec iov[2] = {{&h, sizeof(h)},
                            {stop == prev ? nullptr : const_cast<uint32_t*>(shot.ids.data() + prev),
                             size_t(stop - prev) * 4}};
            msghdr msg{};
            msg.msg_iov = iov;
            msg.msg_iovlen = 2;
            while (now() < due)
                _mm_pause();
            auto before = now();
            h.before_send = before;
            if (ring)
                ring.put(&h, sizeof(h), iov[1].iov_base, iov[1].iov_len);
            else {
                ssize_t n;
                do {
                    n = sendmsg(fd, &msg, MSG_NOSIGNAL);
                } while (n < 0 && errno == EINTR);
                if (n < 0) throw std::system_error(errno, std::generic_category(), "producer sendmsg");
                check(n == ssize_t(sizeof(h) + size_t(stop - prev) * 4), "Short data send");
            }
            auto after = now();
            writes[k] = after - before;
            lates[k] = before - due;
            if (i == 0) trace[k] = {before, after};
            if (last) final[i] = {before, after};
            prev = stop;
        }
        stats[i].full_events = ring.full_events - full_before;
        stats[i].full_ns = ring.full_wait_ns - stall_before;
    }
    for (int i = 0; i < count; ++i) {
        auto& writes = all_writes[i];
        auto& lates = all_lates[i];
        auto& s = stats[i];
        s.write_max = *std::max_element(writes.begin(), writes.end());
        s.late_max = *std::max_element(lates.begin(), lates.end());
        s.write_p99 = p99(writes);
        s.late_p99 = p99(lates);
    }
    first << "block,end,due_ns,send_start_ns,send_complete_ns\n";
    for (size_t k = 0; k < ends.size(); ++k)
        first << k << ',' << ends[k] << ',' << origin + ends[k] * period << ',' << trace[k].before << ','
              << trace[k].after << '\n';
    std::cout << "shot,origin_ns,planned_end_ns,final_send_start_ns,final_send_complete_ns,p99_send_syscall_"
                 "ns,max_send_syscall_ns,p99_producer_late_ns,max_producer_late_ns,data_ring_full_events,"
                 "data_ring_backpressure_ns\n";
    for (int i = 0; i < count; ++i) {
        auto& s = stats[i];
        std::cout << i << ',' << origin + int64_t(i) * g.rounds * period << ','
                  << origin + int64_t(i + 1) * g.rounds * period << ',' << final[i].before << ','
                  << final[i].after << ',' << s.write_p99 << ',' << s.write_max << ',' << s.late_p99 << ','
                  << s.late_max << ',' << s.full_events << ',' << s.full_ns << '\n';
    }
    close(fd);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
