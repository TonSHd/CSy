#pragma once

#include "ai_precision.hpp"

#include "ai_gemm.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace aig {

struct ModelSpec;

enum class LossKind { Mse, SoftmaxCe, TokenCe };
enum class Reduction { Sum, Mean };

enum class Nl { Linear, Relu, Sigmoid, Tanh, Gelu, Silu, LeakyRelu };

enum class KernelKind {
    Activation, TokenLinear, LayerNorm, RmsNorm, BatchNorm, Dropout, Embedding, PosEncode,
    Conv2d, MaxPool2d, AvgPool2d, SeqPool, Attention, CausalAttention, SwiGlu, Conv3d, Fusion,
    Permute, PosLearned, CrossAttention
};

struct LayerSpec {
    enum Kind { Dense, Residual, Kernel } kind = Dense;
    std::size_t in = 0;
    std::size_t out = 0;
    aik::Act act = aik::Act::Linear;
    std::size_t tap = 0;
    std::size_t recompute = 0;
    KernelKind op = KernelKind::Activation;
    Nl nl = Nl::Linear;
    std::vector<std::size_t> geo;
    std::vector<double> real;
    std::uint64_t seed = 0;
    std::vector<std::size_t> param_sizes;
    std::vector<std::shared_ptr<const ModelSpec>> branches;
    std::vector<std::string> labels;
};

struct ModelSpec {
    std::size_t batch = 0;
    std::size_t width = 0;
    std::vector<LayerSpec> layers;

    std::size_t current_width() const;
    std::size_t tap_count() const { return layers.size() + 1; }
    std::size_t tap_width(std::size_t tap) const;
    std::size_t param_count() const;
};

struct PlanInfo {
    std::size_t nodes = 0;
    std::size_t steps = 0;
    std::size_t buffers = 0;
    std::size_t arena_bytes = 0;
    std::size_t separate_bytes = 0;
};

class Compiled {
public:
    virtual ~Compiled() = default;

    virtual std::size_t input_size() const = 0;
    virtual std::size_t target_size() const = 0;
    virtual std::size_t output_size() const = 0;
    virtual std::size_t param_count() const = 0;
    virtual std::size_t param_size(std::size_t slot) const = 0;
    virtual std::size_t node_count() const = 0;
    virtual PlanInfo info() const = 0;

    virtual double loss(const double* input, const double* target, unsigned threads) = 0;
    virtual const double* forward(const double* input, unsigned threads) = 0;
    virtual double step(const double* input, const double* target, double learning_rate, unsigned threads) = 0;
    virtual double grads(const double* input, const double* target, unsigned threads,
                         std::vector<std::vector<double>>& out) = 0;
    virtual void check_target(const double* target) const = 0;
    virtual void check_input(const double* input) const = 0;
    virtual double loss_train(const double* input, const double* target, unsigned threads) = 0;
    virtual void commit() = 0;
    virtual std::size_t state_size() const = 0;
    virtual void export_state(std::vector<double>& out) const = 0;
    virtual void import_state(const std::vector<double>& in) = 0;

    // Mixed-precision training is available on the CPU backend only.
    virtual void set_precision(Precision, const PrecisionOptions&) {
        throw std::runtime_error("ai::precision is not available on this backend");
    }
    virtual PrecisionInfo precision_info() const { return PrecisionInfo{}; }
};

std::unique_ptr<Compiled> compile(const ModelSpec& spec, LossKind loss, Reduction reduction,
                                  const std::vector<double*>& params, bool lean = false);

}
}
