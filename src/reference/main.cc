#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "full.h"

namespace {

int parse_limit(std::string_view text) {
    int value;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 1)
        throw std::invalid_argument("SHOTS must be a positive integer");
    return value;
}

bool read_shot(std::istream& input, uint32_t detectors, std::vector<uint32_t>& events) {
    uint32_t size;
    if (!input.read(reinterpret_cast<char*>(&size), sizeof(size))) {
        if (input.eof() && input.gcount() == 0) return false;
        throw std::runtime_error("truncated shot length");
    }
    if (size > detectors) throw std::runtime_error("invalid shot length");
    events.resize(size);
    if (size && !input.read(reinterpret_cast<char*>(events.data()), size * sizeof(uint32_t)))
        throw std::runtime_error("truncated detector IDs");
    if (!std::is_sorted(events.begin(), events.end()) ||
        std::adjacent_find(events.begin(), events.end()) != events.end() ||
        (size && events.back() >= detectors))
        throw std::runtime_error("invalid sparse detector IDs");
    return true;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) throw std::invalid_argument("usage: full-graph DATA_DIR [SHOTS]");
    const std::filesystem::path data(argv[1]);
    const int limit = argc == 3 ? parse_limit(argv[2]) : std::numeric_limits<int>::max();
    const sbb::Graph graph((data / "graph.bin").string());
    sbb::FullDecoder decoder(graph);
    std::ifstream input(data / "shots.bin", std::ios::binary);
    if (!input) throw std::runtime_error("cannot open shots.bin");
    std::vector<uint32_t> events;
    std::cout << "shot,events,pred,weight,flag,ns\n";
    using clock = std::chrono::steady_clock;
    for (int shot = 0; shot < limit; ++shot) {
        if (!read_shot(input, graph.offset(graph.rounds + 1), events)) {
            if (argc == 3) throw std::runtime_error("fewer shots in file than requested");
            break;
        }
        if (shot == 0) decoder.decode(events); // Warm up as in the full-graph experiment.
        auto start = clock::now();
        auto [prediction, weight] = decoder.decode(events);
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start).count();
        std::cout << shot << ',' << events.size() << ',' << prediction << ',' << weight << ",0," << ns
                  << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << "full-graph: " << e.what() << '\n';
    return 1;
}
