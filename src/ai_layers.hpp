#pragma once

#include "ai_graph.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace csy {
namespace aig {

constexpr std::size_t kMaxLayerParams = 4096;

struct LayerContext {
    bool training = false;
    std::uint64_t stream = 0;
    unsigned threads = 1;
};

class Layer {
public:
    virtual ~Layer() = default;
    virtual std::size_t scratch_doubles() const { return 0; }
    virtual void forward(const double* x, double* y, const double* const* params, const LayerContext& ctx) = 0;
    virtual void backward(const double* x, const double* y, const double* dy, double* dx,
                          const double* const* params, double* const* grads, const LayerContext& ctx) = 0;
    virtual std::size_t state_size() const { return 0; }
    virtual void export_state(double*) const {}
    virtual void import_state(const double*) {}
    virtual void commit() {}
    virtual void check_input(const double*) const {}
    virtual bool stochastic() const { return false; }

    // A layer that reads a second activation stream (the context) beside its main input.
    // The context rows hold `context_width()` values per sample; `dcontext` receives the full
    // gradient of that buffer (zero outside the part the layer reads) or is null when unused.
    virtual bool takes_context() const { return false; }
    virtual void forward_context(const double* x, const double* context, double* y, const double* const* params,
                                 const LayerContext& ctx) {
        forward(x, y, params, ctx);
    }
    virtual void backward_context(const double* x, const double* context, const double* y, const double* dy,
                                  double* dx, double* dcontext, const double* const* params, double* const* grads,
                                  const LayerContext& ctx) {
        backward(x, y, dy, dx, params, grads, ctx);
    }
};

std::unique_ptr<Layer> make_layer(const LayerSpec& spec, std::size_t batch);
std::unique_ptr<Layer> make_causal_attention_layer(const LayerSpec& spec, std::size_t batch);
std::unique_ptr<Layer> make_swiglu_layer(const LayerSpec& spec, std::size_t batch);
std::unique_ptr<Layer> make_fusion_layer(const LayerSpec& spec, std::size_t batch);

// Geometry of a cross-attention layer: {tokens, features, heads, context tokens, context features,
// context tap, context offset, context width}.
constexpr std::size_t kCrossGeoSize = 8;

const char* kernel_name(KernelKind kind);
const char* nl_name(Nl nl);
bool parse_nl(const std::string& name, Nl& out);

}
}
