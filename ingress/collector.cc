#include "ring.h"
#include <iostream>
using namespace ingress;
int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("collector SOCKET_FD SHOT_COUNT");
    int fd = std::stoi(argv[1]), n = std::stoi(argv[2]);
    struct Row {
        Result r;
        int64_t ack;
    };
    std::vector<Row> rows(n);
    Ring ring("SBB_LIVE_RESULT_RING_FD");
    const bool spin = polling_collector();
    for (int i = 0; i < n; ++i) {
        auto& row = rows[i];
        // Timestamp the complete frame in the receiving process. A sender
        // timestamp would omit time spent waiting in the result queue.
        if (ring) {
            auto payload = ring.peek();
            check(payload.size() == sizeof(Result), "Invalid shared result");
            std::memcpy(&row.r, payload.data(), sizeof(Result));
            row.ack = now();
            ring.pop();
        } else {
            row.r = spin ? poll_result(fd) : recv_one<Result>(fd);
            row.ack = now();
        }
        check(row.r.magic == result_magic && row.r.shot == unsigned(i), "Out-of-order result packet");
    }
    std::cout << "shot,blocks,events,pred,flag,weight,planned_end_ns,final_send_start_ns,final_received_ns,"
                 "final_push_start_ns,final_push_end_ns,result_send_start_ns,result_received_ns,reset_ns\n";
    for (auto& row : rows) {
        const auto& r = row.r;
        std::cout << r.shot << ',' << r.blocks << ',' << r.events << ',' << r.frame << ',' << r.flag << ','
                  << r.weight << ',' << r.due << ',' << r.send_start << ',' << r.received << ','
                  << r.push_start << ',' << r.push_end << ',' << r.send_result << ',' << row.ack << ','
                  << r.reset << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
