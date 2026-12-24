// Numerical checks against the independent row sums in the CPU shards.
// For the packed decoder, also compare the NEON dot products with a scalar
// matrix-vector product on dequantized embedding rows.
#include "dot_product.h"
#include "engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

struct Check {
    int layers = 0, rows = 0, groups = 0, pairs = 0;
    double largest = 0;
    std::vector<float> scratch;
    std::mt19937 random{8477};

    // Run with every kernel this CPU has. The bits must not depend on it.
    template <typename Run> asr::Matrix kernels(const asr::Matrix& initial, Run run) {
        std::vector<asr::Matrix> results;
        for (auto kernel : {asr::Kernel::neon, asr::Kernel::dot, asr::Kernel::matrix}) {
            if (!asr::supports(kernel)) continue;
            asr::requestedKernel = kernel;
            results.push_back(initial);
            run(results.back());
            if (std::memcmp(results.back()[0], results.front()[0], initial.data.size() * sizeof(float)))
                throw std::runtime_error("kernels disagree");
        }
        asr::requestedKernel = asr::Kernel::automatic;
        return results.front();
    }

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
        // Compare each row of the streaming kernels against the unpacked
        // model. Include clamping and the final half-tile at 880. The 8-bit
        // kernel takes four rows and then single ones, and two of the layers
        // have a separate step for each row.
        ++groups;
        const int count = layer.bits == 4 ? 4 : 5;
        asr::Matrix x(count, layer.in);
        const float unit = layer.inputScale ? layer.inputScale : .01f;
        std::uniform_real_distribution<float> sample(-160.f, 160.f);
        for (int r = 0; r < count; ++r)
            for (int i = 0; i < layer.in; ++i) x[r][i] = sample(random) * unit * (layer.inputScale ? 1 : r);
        asr::Matrix initial(count, layer.out);
        for (float& value : initial.data) value = .25f;
        const auto y = kernels(initial, [&](asr::Matrix& result) { layer.add(x, result); });
        for (int r = 0; r < count; ++r) {
            float step = layer.inputScale;
            if (!step) {
                for (int i = 0; i < layer.in; ++i) step = std::max(step, std::abs(x[r][i]) / 127);
                if (!step) continue;
            }
            for (int i = 0; i < layer.in; ++i)
                x[r][i] = std::clamp(std::nearbyint(x[r][i] * (1.f / step)), -127.f, 127.f) * step;
        }
        for (int i = 0; i < layer.out; ++i) {
            const float* weight = scratch.data() + size_t(i) * layer.in;
            for (int r = 0; r < count; ++r) {
                double expected = std::inner_product(x[r], x[r] + layer.in, weight, .25);
                expected += layer.bias[i];
                if (!(std::abs(expected - y[r][i]) < .0002 * (1 + std::abs(expected))))
                    throw std::runtime_error("streaming projection mismatch");
            }
        }
    }

    void operator()(const asr::PackedLinear& layer) {
        ++layers;
        std::uniform_real_distribution<float> sample(-1.f, 1.25f);
        std::vector<float> x(layer.in);
        for (float& v : x) v = sample(random);
        asr::Matrix initial(1, layer.out);
        for (float& v : initial.data) v = .25f;
        const auto single = kernels(initial, [&](asr::Matrix& r) { layer.vector(x.data(), r[0], true); });
        const auto& y = single.data;
        if (layer.inputScale) {
            // Two rows in one pass must equal two separate passes.
            ++pairs;
            asr::Matrix input(2, layer.in), first(2, layer.out), separate(1, layer.out);
            for (int i = 0; i < layer.in; ++i) input[0][i] = sample(random);
            std::copy(x.begin(), x.end(), input[1]);
            for (float& v : first.data) v = .25f;
            const auto both = kernels(first, [&](asr::Matrix& r) { layer.vectors(input[0], r[0], 2, true); });
            for (float& v : separate.data) v = .25f;
            layer.vector(input[0], separate[0], true);
            if (std::memcmp(both[0], separate[0], layer.out * sizeof(float)) ||
                std::memcmp(both[1], y.data(), layer.out * sizeof(float)))
                throw std::runtime_error("paired decoder rows differ");
        }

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
        if (check.groups != 24 * 8 + 4 || check.pairs != 12 * 4) throw std::runtime_error("incomplete kernel coverage");
        std::cout << "Validated " << check.groups << " packed streaming projections. ";
        std::cout << "Checked " << check.layers << " projections and " << check.rows
                  << " rows. Largest absolute row-sum error " << check.largest << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
