#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sbb {
struct Edge {
    int u, v, w, obs;
};

// A layer owns its spatial / boundary edges and its forward-time edges.
// Unique layers share their edge arrays. Only the layer schedule grows with T.
class Graph {
    friend class CssPartition;
    Graph() = default;
    struct Layer {
        std::vector<std::array<int32_t, 2>> coordinates;
        std::vector<Edge> edges;
    };
    std::vector<Layer> layers_;
    std::vector<int> types_, offsets_;

    template <typename T>
    static T read(std::istream& in) {
        T value{};
        if (!in.read(reinterpret_cast<char*>(&value), sizeof(T)))
            throw std::runtime_error("Truncated graph template");
        return value;
    }

public:
    int distance, rounds;
    double scale;

    explicit Graph(const std::string& filename) {
        static_assert(sizeof(int) == 4 && std::endian::native == std::endian::little);
        std::ifstream in(filename, std::ios::binary);
        auto magic = read<std::array<char, 8>>(in);
        if (std::string(magic.data(), 7) != "SBBGR01")
            throw std::invalid_argument("Invalid graph file signature");
        distance = read<int>(in);
        rounds = read<int>(in);
        int ntypes = read<int>(in);
        scale = read<double>(in);
        // The synchronous fusion, v3 fusion and temporal window readers
        // require d >= 3. The native grid checks its supported set separately.
#ifdef SBB_REQUIRE_DISTANCE_THREE
        constexpr int min_distance = 3;
#else
        constexpr int min_distance = 2;
#endif
        if (distance < min_distance || rounds < 1 || rounds > INT32_MAX - 2 ||
            ntypes < 1 || ntypes > rounds + 1 || !(scale > 0))
            throw std::invalid_argument("Invalid graph dimensions");
        layers_.resize(ntypes);
        for (auto& layer : layers_) {
            int nodes = read<int>(in), edges = read<int>(in);
            if (nodes <= 0 || edges < 0)
                throw std::invalid_argument("Invalid layer size");
            layer.coordinates.reserve(nodes);
            for (int i = 0; i < nodes; ++i)
                layer.coordinates.push_back(read<std::array<int32_t, 2>>(in));
            layer.edges.reserve(edges);
            for (int j = 0; j < edges; ++j) {
                auto [u, v, w, obs] = read<std::array<int32_t, 4>>(in);
                if (u < 0 || u >= nodes || (v != -1 && v <= u) ||
                    w <= 0 || w % 2 || (obs != 0 && obs != 1))
                    throw std::invalid_argument("Invalid template edge");
                layer.edges.push_back({u, v, w, obs});
            }
        }
        offsets_.push_back(0);
        for (int t = 0; t <= rounds; ++t) {
            int i = read<int>(in);
            if (i < 0 || i >= ntypes)
                throw std::invalid_argument("Invalid layer type");
            types_.push_back(i);
            auto end = offsets_.back() + layers_[i].coordinates.size();
            if (end > INT32_MAX)
                throw std::length_error("Detector ids exceed int32");
            offsets_.push_back(int(end));
        }
        for (int t = 0; t <= rounds; ++t) {
            const auto& layer = layers_[types_[t]];
            const int span = offset(std::min(rounds + 1, t + 2)) - offset(t);
            for (const auto& e : layer.edges)
                if (e.v >= span)
                    throw std::invalid_argument("Edge exceeds next detector layer");
        }
    }

    // Detector IDs for layer t occupy [offset(t), offset(t+1)). The data
    // readout forms layer rounds, so the final stop is offset(rounds+1).
    int offset(int t) const { return offsets_.at(t); }
    int layer_type(int t) const { return types_.at(t); }
    int time_of(int u) const {
        if (u < 0 || u >= offsets_.back())
            throw std::out_of_range("Detector index");
        return int(std::upper_bound(offsets_.begin(), offsets_.end(), u) - offsets_.begin()) - 1;
    }
    std::array<int64_t, 2> xy(int u) const {
        int t = time_of(u);
        auto p = layers_[types_[t]].coordinates[u - offsets_[t]];
        return {p[0], p[1]};
    }
    template<class F>
    void for_layer(int t, F&& fn) const {
        int base = offset(t);
        for (auto e : layers_[layer_type(t)].edges) {
            e.u += base;
            if (e.v >= 0)
                e.v += base;
            fn(e);
        }
    }
};
} // namespace sbb
