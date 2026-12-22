// Numerical checks against the independent row sums in the CPU shards.
// For the packed decoder, also compare the NEON dot products with a scalar
// matrix-vector product on dequantized embedding rows.
#include "engine.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

struct Check {
    int layers = 0, rows = 0;
    double largest = 0;
    std::vector<float> scratch;
    std::mt19937 random{8477};

    void sum(const float* data, int size, float expected) {
        double actual = std::accumulate(data, data + size, 0.);
        double error = std::abs(actual - expected);
        if (!(error < .001)) throw std::runtime_error("weight row sum mismatch");
        largest = std::max(largest, error);
        ++rows;
    }

    void operator()(const asr::Linear& layer) {
        ++layers;
        scratch.resize(size_t(layer.in) * layer.out);
        layer.expand(scratch.data());
        for (int i = 0; i < layer.out; ++i)
            sum(scratch.data() + size_t(i) * layer.in, layer.in, layer.sums[i]);
    }

    void operator()(const asr::PackedLinear& layer) {
        ++layers;
        std::uniform_real_distribution<float> sample(-1.f, 1.25f);
        std::vector<float> x(layer.in), y(layer.out, .25f);
        for (float& v : x) v = sample(random);
        layer.vector(x.data(), y.data(), true);

        float step = layer.inputScale;
        float zero = 0;
        if (!step) {
            auto [lo, hi] = std::minmax_element(x.begin(), x.end());
            step = (*hi - *lo) / 255.f;
            zero = std::nearbyint(127.f - *hi / step);
        }
        for (float& v : x) {
            float q = std::nearbyint(v * (1.f / step)) + zero;
            v = (std::clamp(q, -127.f, 127.f) - zero) * step;
        }
        scratch.resize(layer.in);
        for (int i = 0; i < layer.out; ++i) {
            layer.embedding(i, scratch.data());
            sum(scratch.data(), layer.in, layer.sums[i]);
            double expected = std::inner_product(x.begin(), x.end(), scratch.begin(), .25);
            expected += layer.bias[i];
            if (!(std::abs(expected - y[i]) < .0002 * (1 + std::abs(expected))))
                throw std::runtime_error("packed dot product mismatch");
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        asr::Model m(argv[1]);
        Check check;
        check(m.conv1);
        check(m.conv2);
        check(m.convOut);
        for (const auto& b : m.encoder) {
            for (auto layer :
                 {&b.up, &b.down, &b.qkv, &b.attentionOut, &b.gate, &b.pointwise, &b.up2, &b.down2})
                check(*layer);
        }
        check(m.audio);
        for (const auto& b : m.decoder) {
            for (auto layer : {&b.qkv, &b.attentionOut, &b.up, &b.down}) check(*layer);
        }
        check(m.tokens);
        std::cout << "Checked " << check.layers << " projections and " << check.rows
                  << " rows. Largest absolute row-sum error " << check.largest << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
