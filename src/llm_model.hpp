#pragma once

#include "llm_config.hpp"
#include "llm_tensors.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace llm {

struct Matrix {
    const unsigned char* data = nullptr;
    DType dtype = DType::Other;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct LayerWeights {
    bool full = false;
    std::vector<float> input_norm;
    std::vector<float> post_norm;
    Matrix gate_proj;
    Matrix up_proj;
    Matrix down_proj;

    Matrix in_qkv;
    Matrix in_z;
    Matrix in_b;
    Matrix in_a;
    Matrix out_proj;
    std::vector<float> conv;
    std::vector<float> dt_bias;
    std::vector<float> a_log;
    std::vector<float> gated_norm;

    Matrix q_proj;
    Matrix k_proj;
    Matrix v_proj;
    Matrix o_proj;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
};

struct LayerState {
    std::vector<float> conv;
    std::vector<float> recurrent;
    std::vector<float> keys;
    std::vector<float> values;
};

struct SamplerOptions {
    double temperature = 0.0;
    std::size_t top_k = 0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual void reset() = 0;
    virtual const std::vector<float>& step(long long token, bool want_logits) = 0;
    virtual const std::vector<float>& feed(const std::vector<long long>& tokens) {
        if (tokens.empty()) throw std::runtime_error("the model was given no tokens");
        if (tokens.size() > context_capacity() - position()) {
            throw std::runtime_error("the context is full (" + std::to_string(context_capacity()) + " tokens)");
        }
        for (long long token : tokens) {
            if (token < 0 || static_cast<std::size_t>(token) >= config().vocab)
                throw std::runtime_error("token id " + std::to_string(token) + " is outside the embedding table");
        }
        const std::vector<float>* logits = nullptr;
        for (std::size_t i = 0; i < tokens.size(); ++i) logits = &step(tokens[i], i + 1 == tokens.size());
        return *logits;
    }
    virtual std::size_t position() const = 0;
    virtual std::size_t context_capacity() const = 0;
    virtual std::size_t parameter_bytes() const = 0;
    virtual const Config& config() const = 0;
    virtual std::string describe() const = 0;
};

class Model : public Engine {
public:
    void load(const std::string& dir);

    const Config& config() const override { return config_; }
    std::size_t position() const override { return position_; }
    std::size_t context_capacity() const override { return config_.max_context; }
    void limit_context(std::size_t requested) { config_.max_context = std::min(config_.max_context, requested); }
    void reset() override;

    const std::vector<float>& step(long long token, bool want_logits) override;

    std::size_t parameter_bytes() const override { return parameter_bytes_; }
    std::string describe() const override { return "cpu"; }

    const std::vector<LayerWeights>& layers() const { return layers_; }
    const Matrix& embed() const { return embed_; }
    const Matrix& head() const { return head_; }
    const std::vector<float>& final_norm() const { return final_norm_; }
    unsigned threads() const { return threads_; }
    void set_trace(std::vector<std::vector<float>>* trace) { trace_ = trace; }

private:
    void mixer_linear(std::size_t layer, const float* h, float* y);
    void mixer_full(std::size_t layer, const float* h, float* y);
    void mlp(std::size_t layer, const float* h, float* y);

    Config config_;
    TensorStore store_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerState> state_;
    std::vector<float> final_norm_;
    Matrix embed_;
    Matrix head_;
    std::size_t position_ = 0;
    std::size_t parameter_bytes_ = 0;
    unsigned threads_ = 1;
    std::vector<std::vector<float>>* trace_ = nullptr;

    std::vector<float> x_, h_, y_;
    std::vector<float> qkv_, z_, b_, a_, conv_out_, core_, gated_;
    std::vector<float> qg_, kk_, vv_, attn_;
    std::vector<float> gate_, up_, act_;
    std::vector<float> logits_;
};

class Sampler {
public:
    explicit Sampler(const SamplerOptions& options);
    long long pick(const std::vector<float>& logits, std::size_t limit);

private:
    std::uint64_t next();
    SamplerOptions options_;
    std::uint64_t state_[4];
};

}
}
