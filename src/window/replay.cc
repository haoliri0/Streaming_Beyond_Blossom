#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef SBB_WINDOW_ASYNC_CSS
#include "async_css.h"
#else
#include "fast_window.h"
#endif
#include "arrival_replay.h"
#include "worker_cpus.h"
int main(int argc, char** argv) try {
    if (argc != 5 || (std::string(argv[4]) != "--paced" && std::string(argv[4]) != "--unpaced"))
        throw std::invalid_argument("usage: window_replay METHOD DATA SHOTS --paced");
    auto dir = std::filesystem::path(argv[2]);
    sbb::Graph graph((dir / "graph.bin").string());
    std::ifstream f(dir / "shots.bin", std::ios::binary);
    if (!f) throw std::runtime_error("shots.bin is missing");
    sbb::timing::CpuBudget budget;
#ifdef SBB_WINDOW_ASYNC_CSS
    if (budget.workers().size() != 1) throw std::invalid_argument("Asynchronous CSS needs two cores");
    sbb::window::AsyncCss decoder(graph, budget.workers().front());
#else
    sbb::FastWindowDecoder decoder(graph, budget.workers());
#endif
    auto read = [&](std::vector<uint32_t>& shot) {
        if (f.peek() == EOF) return false;
        uint32_t count = 0;
        f.read(reinterpret_cast<char*>(&count), 4);
        if (!f || count > uint32_t(graph.offset(graph.rounds + 1)))
            throw std::runtime_error("invalid event count");
        shot.resize(count);
        f.read(reinterpret_cast<char*>(shot.data()), size_t(count) * 4);
        if (!f || !std::is_sorted(shot.begin(), shot.end()) ||
            std::adjacent_find(shot.begin(), shot.end()) != shot.end() ||
            (!shot.empty() && shot.back() >= uint32_t(graph.offset(graph.rounds + 1))))
            throw std::runtime_error("invalid sparse shot");
        return true;
    };
    sbb::timing::replay(decoder, graph, std::stoi(argv[3]), read,
                        std::string(argv[4]) == "--paced" ? 1000 : 0);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
