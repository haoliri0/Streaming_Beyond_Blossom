#include "consumer.h"
#include "fast_window.h"
#include "worker_cpus.h"
int main(int argc, char** argv) try {
    if (argc != 5) throw std::invalid_argument("window_consumer GRAPH DATA_FD RESULT_FD FIRST_TRACE");
    sbb::Graph g(argv[1]);
    sbb::timing::CpuBudget cpus(2);
    sbb::FastWindowDecoder d(g, cpus.workers());
    ingress::consume(g, d, std::stoi(argv[2]), std::stoi(argv[3]), argv[4]);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
