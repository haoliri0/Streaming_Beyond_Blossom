#include "consumer.h"
#include "settings.h"
#include "exact.h"
#include "css_parallel.h"
class Scheduled : public sbb::EpochExactDecoder {
public:
    explicit Scheduled(const sbb::Graph& g)
        : sbb::EpochExactDecoder(g, ingress::requested_cadence<sbb::FusionCadence>()) {}
};
int main(int argc, char** argv) try {
    if (argc != 5) throw std::invalid_argument("exact_consumer GRAPH DATA_FD RESULT_FD FIRST_TRACE");
    sbb::Graph g(argv[1]);
    sbb::CssParallelDecoder<Scheduled> d(g);
    ingress::consume(g, d, std::stoi(argv[2]), std::stoi(argv[3]), argv[4]);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
