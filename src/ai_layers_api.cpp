#include "ai_args.hpp"
#include "ai_graph_model.hpp"
#include "ai_layers.hpp"
#include "ai_ops.hpp"
#include "ai_permute.hpp"
#include "ai_rng.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace {

constexpr std::size_t kMaxArrayElements = 200000000;
constexpr std::size_t kMaxLayers = 4096;
constexpr int kMaxNesting = 8;
constexpr std::size_t kMaxFusionBranches = 16;
constexpr double kPi = 3.14159265358979323846;

using aig::KernelKind;
using aig::LayerSpec;
using aig::Nl;

[[noreturn]] void fail(const std::string& op, const std::string& message) {
    throw std::runtime_error("ai::" + op + " " + message);
}

std::string type_of(const std::vector<Value>& args, std::size_t index) {
    return index < args.size() ? args[index].type_name() : std::string("nothing");
}

Nl require_nl(const Value& value, const char* op, bool allow_linear) {
    Nl nl = Nl::Linear;
    if (value.type == Value::Str && value.str_val && aig::parse_nl(*value.str_val, nl) && (allow_linear || nl != Nl::Linear)) {
        return nl;
    }
    fail(op, std::string("activation must be one of ") + (allow_linear ? "'linear', " : "") +
                 "'relu', 'sigmoid', 'tanh', 'gelu', 'silu', or 'leaky_relu'");
}

std::string shape_text(const std::vector<std::size_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

std::size_t product(const std::vector<std::size_t>& shape) {
    std::size_t total = 1;
    for (const std::size_t dim : shape) total = checked_product(total, dim, "model");
    return total;
}

void require_room(const ModelEntry& model, const char* op) {
    if (model.spec.layers.size() >= kMaxLayers) fail(op, "cannot add more than " + std::to_string(kMaxLayers) + " layers");
}

void check_param(const ModelEntry& model, const std::vector<Value>& extra, const Value& value, std::size_t expected,
                 const char* op, const char* name) {
    if (value.type != Value::F64Array || !value.f64_array_val) {
        fail(op, std::string("expects ") + name + " to be a f64_array, got " + value.type_name());
    }
    if (value.f64_array_val->size() != expected) {
        fail(op, std::string("shape mismatch: ") + name + " has " + std::to_string(value.f64_array_val->size()) +
                     " values, expected " + std::to_string(expected));
    }
    for (const Value& existing : model.params) {
        if (existing.f64_array_val == value.f64_array_val) {
            fail(op, "expects every parameter buffer in a model to have independent storage");
        }
    }
    for (const Value& other : extra) {
        if (&other != &value && other.f64_array_val == value.f64_array_val) {
            fail(op, "expects every parameter buffer in a model to have independent storage");
        }
    }
}

std::size_t push_layer(ModelEntry& model, LayerSpec layer, const std::vector<Value>& params) {
    model.spec.layers.push_back(std::move(layer));
    for (const Value& p : params) model.params.push_back(p);
    return model.spec.layers.size();
}

LayerSpec kernel_layer(const ModelEntry& model, KernelKind op) {
    LayerSpec layer;
    layer.kind = LayerSpec::Kernel;
    layer.op = op;
    layer.in = model.spec.current_width();
    layer.out = layer.in;
    return layer;
}

std::size_t add_activation(ModelEntry& model, Nl nl, const char* op) {
    require_room(model, op);
    LayerSpec layer = kernel_layer(model, KernelKind::Activation);
    layer.nl = nl;
    return push_layer(model, layer, {});
}

std::size_t set_model_shape(ModelEntry& model, const Value* value, const char* op) {
    if (!value || value->type != Value::Vec || !value->vec_val || value->vec_val->empty() || value->vec_val->size() > 4) {
        fail(op, "expects shape to be a vector of one to four positive integers");
    }
    std::vector<std::size_t> shape;
    for (const Value& dim : *value->vec_val) {
        if (dim.type != Value::Int || dim.int_val <= 0) fail(op, "expects every shape dimension to be a positive integer");
        shape.push_back(static_cast<std::size_t>(dim.int_val));
    }
    if (product(shape) != model.spec.current_width()) {
        fail(op, "shape " + shape_text(shape) + " has " + std::to_string(product(shape)) + " values, the current width is " +
                     std::to_string(model.spec.current_width()));
    }
    model.shape = shape;
    return model.spec.layers.size();
}

void set_shape_from_value(ModelEntry& model, const Value* value, const char* op) {
    set_model_shape(model, value, op);
}

std::size_t add_flatten(ModelEntry& model) {
    model.shape = {model.spec.current_width()};
    return model.spec.layers.size();
}

void require_rank(const ModelEntry& model, std::size_t rank, const char* op, const char* what) {
    if (model.shape.size() != rank) {
        fail(op, std::string("needs ") + what + ", but the model's current shape is " + shape_text(model.shape));
    }
}

std::size_t add_linear(ModelEntry& model, const Value& weights, const Value& bias, std::size_t out_features, Nl nl, const char* op) {
    require_room(model, op);
    if (model.shape.size() > 2) fail(op, "needs a flat or [tokens, features] shape; call ai::flatten first, current shape is " + shape_text(model.shape));
    const std::size_t d = model.shape.back();
    const std::size_t tokens = model.spec.current_width() / d;
    check_param(model, {bias}, weights, checked_product(d, out_features, op), op, "weights");
    check_param(model, {weights}, bias, out_features, op, "bias");
    LayerSpec layer = kernel_layer(model, KernelKind::TokenLinear);
    layer.geo = {tokens, d, out_features};
    layer.out = checked_product(tokens, out_features, op);
    layer.nl = nl;
    layer.param_sizes = {d * out_features, out_features};
    const std::size_t count = push_layer(model, layer, {weights, bias});
    model.shape.back() = out_features;
    return count;
}

std::size_t norm_dim(const ModelEntry& model, std::size_t dim, const char* op) {
    const std::size_t width = model.spec.current_width();
    if (dim == 0) dim = model.shape.size() == 2 ? model.shape[1] : width;
    if (dim == 0 || width % dim != 0) fail(op, "dim " + std::to_string(dim) + " does not divide the current width " + std::to_string(width));
    return dim;
}

std::size_t add_layer_norm(ModelEntry& model, const Value& gamma, const Value& beta, double eps, std::size_t dim, bool rms, const char* op,
                           bool centered = false) {
    require_room(model, op);
    dim = norm_dim(model, dim, op);
    check_param(model, {beta}, gamma, dim, op, "gamma");
    if (!rms) check_param(model, {gamma}, beta, dim, op, "beta");
    LayerSpec layer = kernel_layer(model, rms ? KernelKind::RmsNorm : KernelKind::LayerNorm);
    layer.geo = {model.spec.current_width() / dim, dim};
    if (centered) layer.geo.push_back(1);
    layer.real = {eps};
    layer.param_sizes = rms ? std::vector<std::size_t>{dim} : std::vector<std::size_t>{dim, dim};
    return push_layer(model, layer, rms ? std::vector<Value>{gamma} : std::vector<Value>{gamma, beta});
}

std::size_t add_batch_norm(ModelEntry& model, const Value& gamma, const Value& beta, double eps, double momentum, const char* op) {
    require_room(model, op);
    std::size_t channels, spatial;
    if (model.shape.size() == 1) {
        channels = model.shape[0];
        spatial = 1;
    } else if (model.shape.size() == 3 || model.shape.size() == 4) {
        channels = model.shape[0];
        spatial = product(model.shape) / channels;
    } else {
        fail(op, "needs a flat, [channels, height, width], or [channels, frames, height, width] shape; use ai::layer_norm for sequences, current shape is " + shape_text(model.shape));
    }
    check_param(model, {beta}, gamma, channels, op, "gamma");
    check_param(model, {gamma}, beta, channels, op, "beta");
    LayerSpec layer = kernel_layer(model, KernelKind::BatchNorm);
    layer.geo = {channels, spatial};
    layer.real = {eps, momentum};
    layer.param_sizes = {channels, channels};
    return push_layer(model, layer, {gamma, beta});
}

std::size_t add_dropout(ModelEntry& model, double rate, std::uint64_t seed, const char* op) {
    require_room(model, op);
    LayerSpec layer = kernel_layer(model, KernelKind::Dropout);
    layer.real = {rate};
    layer.seed = seed;
    return push_layer(model, layer, {});
}

std::size_t add_embedding(ModelEntry& model, const Value& table, std::size_t vocab, std::size_t dim, const char* op) {
    require_room(model, op);
    if (!model.spec.layers.empty() || model.shape.size() != 1) {
        fail(op, "must be the first layer; the model input holds one token id per position");
    }
    check_param(model, {}, table, checked_product(vocab, dim, op), op, "table");
    const std::size_t tokens = model.spec.width;
    LayerSpec layer = kernel_layer(model, KernelKind::Embedding);
    layer.geo = {tokens, vocab, dim};
    layer.out = checked_product(tokens, dim, op);
    layer.param_sizes = {vocab * dim};
    const std::size_t count = push_layer(model, layer, {table});
    model.shape = {tokens, dim};
    return count;
}

std::size_t add_positional(ModelEntry& model, const char* op, std::size_t grid_width = 0) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    LayerSpec layer = kernel_layer(model, KernelKind::PosEncode);
    layer.geo = {model.shape[0], model.shape[1]};
    if (grid_width != 0) {
        if (model.shape[0] % grid_width != 0) {
            fail(op, "grid_width " + std::to_string(grid_width) + " must divide the token count " + std::to_string(model.shape[0]));
        }
        if (model.shape[1] % 4 != 0) fail(op, "the 2-D variant needs a feature size divisible by 4, got " + std::to_string(model.shape[1]));
        layer.geo.push_back(grid_width);
    }
    return push_layer(model, layer, {});
}

std::size_t add_learned_positions(ModelEntry& model, const Value& table, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    check_param(model, {}, table, checked_product(model.shape[0], model.shape[1], op), op, "table");
    LayerSpec layer = kernel_layer(model, KernelKind::PosLearned);
    layer.geo = {model.shape[0], model.shape[1]};
    layer.param_sizes = {model.shape[0] * model.shape[1]};
    return push_layer(model, layer, {table});
}

std::size_t add_transpose(ModelEntry& model, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [rows, columns] shape");
    LayerSpec layer = kernel_layer(model, KernelKind::Permute);
    layer.geo = {csy::ai::permute::kTranspose, model.shape[0], model.shape[1], 0, 0, 0, 0, 0};
    const std::size_t count = push_layer(model, layer, {});
    model.shape = {model.shape[1], model.shape[0]};
    return count;
}

std::size_t add_patchify(ModelEntry& model, std::size_t patch_h, std::size_t patch_w, std::size_t patch_t, const char* op) {
    require_room(model, op);
    std::size_t c = 1, t = 1, h = 0, w = 0;
    if (model.shape.size() == 2) {
        h = model.shape[0];
        w = model.shape[1];
    } else if (model.shape.size() == 3) {
        c = model.shape[0];
        h = model.shape[1];
        w = model.shape[2];
    } else if (model.shape.size() == 4) {
        c = model.shape[0];
        t = model.shape[1];
        h = model.shape[2];
        w = model.shape[3];
    } else {
        fail(op, "needs a [height, width], [channels, height, width], or [channels, frames, height, width] shape (set it with ai::input_shape)");
    }
    if (model.shape.size() != 4 && patch_t != 1) fail(op, "patch_t needs a [channels, frames, height, width] shape");
    if (h % patch_h != 0 || w % patch_w != 0 || t % patch_t != 0) {
        fail(op, "patches " + std::to_string(patch_t) + "x" + std::to_string(patch_h) + "x" + std::to_string(patch_w) +
                     " do not tile the shape " + shape_text(model.shape));
    }
    LayerSpec layer = kernel_layer(model, KernelKind::Permute);
    layer.geo = {csy::ai::permute::kPatchify, c, t, h, w, patch_t, patch_h, patch_w};
    const std::size_t tokens = csy::ai::permute::patch_tokens(layer.geo.data());
    const std::size_t features = csy::ai::permute::patch_features(layer.geo.data());
    const std::size_t count = push_layer(model, layer, {});
    model.shape = {tokens, features};
    return count;
}

std::size_t add_conv(ModelEntry& model, const Value& weights, const Value& bias, std::size_t oc, std::size_t k, std::size_t stride,
                     std::size_t pad, Nl nl, const char* op) {
    require_room(model, op);
    require_rank(model, 3, op, "a [channels, height, width] shape (set it with ai::input_shape)");
    const std::size_t c = model.shape[0], h = model.shape[1], w = model.shape[2];
    if (h + 2 * pad < k || w + 2 * pad < k) {
        fail(op, "kernel " + std::to_string(k) + " is larger than the padded input " + shape_text(model.shape));
    }
    const std::size_t oh = (h + 2 * pad - k) / stride + 1, ow = (w + 2 * pad - k) / stride + 1;
    const std::size_t weight_count = checked_product(checked_product(oc, c, op), checked_product(k, k, op), op);
    check_param(model, {bias}, weights, weight_count, op, "weights");
    check_param(model, {weights}, bias, oc, op, "bias");
    LayerSpec layer = kernel_layer(model, KernelKind::Conv2d);
    layer.geo = {c, h, w, oc, k, stride, pad};
    layer.out = checked_product(oc, checked_product(oh, ow, op), op);
    layer.nl = nl;
    layer.param_sizes = {weight_count, oc};
    const std::size_t count = push_layer(model, layer, {weights, bias});
    model.shape = {oc, oh, ow};
    return count;
}

std::size_t add_conv3d(ModelEntry& model, const Value& weights, const Value& bias, std::size_t oc, std::size_t kt, std::size_t k,
                       std::size_t stride_t, std::size_t stride, std::size_t pad_t, std::size_t pad, Nl nl, const char* op) {
    require_room(model, op);
    require_rank(model, 4, op, "a [channels, frames, height, width] shape (set it with ai::input_shape)");
    const std::size_t c = model.shape[0], t = model.shape[1], h = model.shape[2], w = model.shape[3];
    if (t + 2 * pad_t < kt || h + 2 * pad < k || w + 2 * pad < k) {
        fail(op, "kernel " + std::to_string(kt) + "x" + std::to_string(k) + "x" + std::to_string(k) + " is larger than the padded input " + shape_text(model.shape));
    }
    const std::size_t ot = (t + 2 * pad_t - kt) / stride_t + 1;
    const std::size_t oh = (h + 2 * pad - k) / stride + 1, ow = (w + 2 * pad - k) / stride + 1;
    const std::size_t per_filter = checked_product(checked_product(c, kt, op), checked_product(k, k, op), op);
    const std::size_t weight_count = checked_product(oc, per_filter, op);
    check_param(model, {bias}, weights, weight_count, op, "weights");
    check_param(model, {weights}, bias, oc, op, "bias");
    LayerSpec layer = kernel_layer(model, KernelKind::Conv3d);
    layer.geo = {c, t, h, w, oc, kt, k, stride_t, stride, pad_t, pad};
    layer.out = checked_product(oc, checked_product(ot, checked_product(oh, ow, op), op), op);
    layer.nl = nl;
    layer.param_sizes = {weight_count, oc};
    const std::size_t count = push_layer(model, layer, {weights, bias});
    model.shape = {oc, ot, oh, ow};
    return count;
}

std::size_t add_pool(ModelEntry& model, std::size_t k, std::size_t stride, bool max, const char* op) {
    require_room(model, op);
    require_rank(model, 3, op, "a [channels, height, width] shape (set it with ai::input_shape)");
    const std::size_t c = model.shape[0], h = model.shape[1], w = model.shape[2];
    if (k > h || k > w) fail(op, "kernel " + std::to_string(k) + " is larger than the input " + shape_text(model.shape));
    const std::size_t oh = (h - k) / stride + 1, ow = (w - k) / stride + 1;
    LayerSpec layer = kernel_layer(model, max ? KernelKind::MaxPool2d : KernelKind::AvgPool2d);
    layer.geo = {c, h, w, k, stride};
    layer.out = c * oh * ow;
    const std::size_t count = push_layer(model, layer, {});
    model.shape = {c, oh, ow};
    return count;
}

std::size_t add_sequence_pool(ModelEntry& model, const std::string& mode, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    std::size_t code;
    if (mode == "mean") code = 0;
    else if (mode == "first") code = 1;
    else if (mode == "last") code = 2;
    else fail(op, "mode must be 'mean', 'first', or 'last'");
    LayerSpec layer = kernel_layer(model, KernelKind::SeqPool);
    layer.geo = {model.shape[0], model.shape[1], code};
    layer.out = model.shape[1];
    const std::size_t count = push_layer(model, layer, {});
    model.shape = {model.shape[1]};
    return count;
}

std::size_t add_attention(ModelEntry& model, const std::vector<Value>& params, std::size_t heads, bool causal, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    const std::size_t t = model.shape[0], d = model.shape[1];
    if (heads == 0 || d % heads != 0) fail(op, "heads must divide the feature size " + std::to_string(d));
    if (params.size() != 8) fail(op, "expects 8 parameter arrays: query, key, value, and output weight and bias pairs");
    LayerSpec layer = kernel_layer(model, KernelKind::Attention);
    layer.geo = {t, d, heads, causal ? std::size_t{1} : std::size_t{0}};
    const std::size_t dd = checked_product(d, d, op);
    for (std::size_t i = 0; i < 8; ++i) {
        const std::size_t size = i % 2 == 0 ? dd : d;
        check_param(model, params, params[i], size, op, i % 2 == 0 ? "a weight matrix" : "a bias");
        layer.param_sizes.push_back(size);
    }
    return push_layer(model, layer, params);
}

// Gives layers [first, last) one recompute label so they are recomputed together during the backward pass.
void mark_recompute(ModelEntry& model, std::size_t first, std::size_t last, const char* op) {
    if (first >= last || last > model.spec.layers.size()) fail(op, "a recompute segment needs at least one layer");
    std::size_t label = 0;
    for (const auto& layer : model.spec.layers) label = std::max(label, layer.recompute);
    for (std::size_t i = first; i < last; ++i) model.spec.layers[i].recompute = label + 1;
}

struct ContextOptions {
    std::size_t tap = 0;
    std::size_t tokens = 0;
    std::size_t features = 0;
    std::size_t offset = 0;
};

std::size_t add_cross_attention(ModelEntry& model, const std::vector<Value>& params, std::size_t heads,
                                const ContextOptions& c, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    const std::size_t t = model.shape[0], d = model.shape[1];
    if (heads == 0 || d % heads != 0) fail(op, "heads must divide the feature size " + std::to_string(d));
    if (params.size() != 8) fail(op, "expects 8 parameter arrays: query, key, value, and output weight and bias pairs");
    if (c.tap > model.spec.layers.size()) {
        fail(op, "context tap " + std::to_string(c.tap) + " does not exist; the model has " +
                     std::to_string(model.spec.layers.size()) + " layers and tap 0 is the model input");
    }
    if (c.tokens == 0 || c.features == 0) fail(op, "the context needs a positive token count and feature size");
    const std::size_t width = model.spec.tap_width(c.tap);
    const std::size_t used = checked_product(c.tokens, c.features, op);
    if (c.offset > width || used > width - c.offset) {
        fail(op, "shape mismatch: a context of " + std::to_string(c.tokens) + " tokens of " + std::to_string(c.features) +
                     " features at offset " + std::to_string(c.offset) + " does not fit tap " + std::to_string(c.tap) +
                     ", which has width " + std::to_string(width));
    }
    LayerSpec layer = kernel_layer(model, KernelKind::CrossAttention);
    layer.geo = {t, d, heads, c.tokens, c.features, c.tap, c.offset, width};
    const std::size_t dd = checked_product(d, d, op), cd = checked_product(c.features, d, op);
    const std::size_t sizes[8] = {dd, d, cd, d, cd, d, dd, d};
    for (std::size_t i = 0; i < 8; ++i) {
        check_param(model, params, params[i], sizes[i], op, i % 2 == 0 ? "a weight matrix" : "a bias");
        layer.param_sizes.push_back(sizes[i]);
    }
    return push_layer(model, layer, params);
}

std::size_t rope_dim_of(std::size_t head_dim, double partial) {
    return static_cast<std::size_t>(static_cast<double>(head_dim) * partial);
}

struct AttentionOptions {
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    double theta = 10000.0;
    double partial = 1.0;
    double eps = 1e-6;
    std::size_t prefix = 0;
    bool bidirectional = false;
};

std::size_t add_causal_attention(ModelEntry& model, const std::vector<Value>& params, const AttentionOptions& o, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    const std::size_t t = model.shape[0], d = model.shape[1];
    if (o.heads == 0 || o.kv_heads == 0 || o.head_dim == 0) fail(op, "heads, kv_heads, and head_dim must be positive");
    if (o.heads % o.kv_heads != 0) fail(op, "heads " + std::to_string(o.heads) + " must be a multiple of kv_heads " + std::to_string(o.kv_heads));
    if (!(o.partial > 0.0 && o.partial <= 1.0) || !std::isfinite(o.partial)) fail(op, "partial_rotary must be in (0, 1]");
    const std::size_t rd = rope_dim_of(o.head_dim, o.partial);
    if (rd == 0 || rd % 2 != 0) fail(op, "partial_rotary " + std::to_string(o.partial) + " gives a rotary size of " + std::to_string(rd) + ", which must be even and at least 2");
    if (!(o.theta > 1.0) || !std::isfinite(o.theta)) fail(op, "rope_theta must be finite and above 1");
    if (!(o.eps > 0.0) || !std::isfinite(o.eps)) fail(op, "eps must be finite and positive");
    if (params.size() != 6) fail(op, "expects 6 parameter arrays: query (with gate), key, value, output weights, and query and key norm weights");
    const std::size_t adim = checked_product(o.heads, o.head_dim, op);
    const std::size_t kvdim = checked_product(o.kv_heads, o.head_dim, op);
    const std::size_t sizes[6] = {checked_product(d, adim * 2, op), checked_product(d, kvdim, op), checked_product(d, kvdim, op),
                                  checked_product(adim, d, op), o.head_dim, o.head_dim};
    const char* names[6] = {"query weights", "key weights", "value weights", "output weights", "query norm weights", "key norm weights"};
    if (o.bidirectional && o.prefix != 0) fail(op, "causal false and a prefix cannot be combined; causal false already attends the whole sequence");
    const std::size_t prefix = o.bidirectional ? t : o.prefix;
    if (prefix > t) fail(op, "prefix " + std::to_string(prefix) + " is longer than the sequence of " + std::to_string(t) + " tokens");
    LayerSpec layer = kernel_layer(model, KernelKind::CausalAttention);
    layer.geo = {t, d, o.heads, o.kv_heads, o.head_dim, rd};
    if (prefix != 0) layer.geo.push_back(prefix);
    layer.real = {o.theta, o.eps};
    for (std::size_t i = 0; i < 6; ++i) {
        check_param(model, params, params[i], sizes[i], op, names[i]);
        layer.param_sizes.push_back(sizes[i]);
    }
    return push_layer(model, layer, params);
}

std::size_t add_swiglu(ModelEntry& model, const std::vector<Value>& params, std::size_t hidden, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    const std::size_t t = model.shape[0], d = model.shape[1];
    if (hidden == 0) fail(op, "hidden must be positive");
    if (params.size() != 3) fail(op, "expects 3 parameter arrays: gate, up, and down weights");
    const std::size_t dh = checked_product(d, hidden, op);
    const char* names[3] = {"gate weights", "up weights", "down weights"};
    LayerSpec layer = kernel_layer(model, KernelKind::SwiGlu);
    layer.geo = {t, d, hidden};
    for (std::size_t i = 0; i < 3; ++i) {
        check_param(model, params, params[i], dh, op, names[i]);
        layer.param_sizes.push_back(dh);
    }
    return push_layer(model, layer, params);
}

std::size_t add_lm_head(ModelEntry& model, const Value& weights, std::size_t vocab, const char* op) {
    require_room(model, op);
    require_rank(model, 2, op, "a [tokens, features] shape");
    const std::size_t t = model.shape[0], d = model.shape[1];
    check_param(model, {}, weights, checked_product(d, vocab, op), op, "weights");
    LayerSpec layer = kernel_layer(model, KernelKind::TokenLinear);
    layer.geo = {t, d, vocab, 1};
    layer.out = checked_product(t, vocab, op);
    layer.param_sizes = {d * vocab};
    const std::size_t count = push_layer(model, layer, {weights});
    model.shape = {t, vocab};
    return count;
}

std::size_t add_residual(ModelEntry& model, std::size_t tap, const char* op) {
    require_room(model, op);
    const std::size_t have = model.spec.current_width();
    const std::size_t want = model.spec.tap_width(tap);
    if (have != want) {
        fail(op, "shape mismatch: tap " + std::to_string(tap) + " has width " + std::to_string(want) +
                     ", the current output has width " + std::to_string(have));
    }
    LayerSpec layer;
    layer.kind = LayerSpec::Residual;
    layer.in = have;
    layer.out = have;
    layer.tap = tap;
    model.spec.layers.push_back(layer);
    return model.spec.layers.size();
}

Value make_array(std::vector<double> values) {
    Value out = Value::make_f64_array(0);
    *out.f64_array_val = std::move(values);
    return out;
}

double next_normal(std::uint64_t& state) {
    const double u1 = 1.0 - random_unit(state);
    const double u2 = random_unit(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

std::vector<double> uniform_values(std::size_t count, double limit, std::uint64_t seed) {
    std::vector<double> out(count);
    std::uint64_t state = seed;
    for (double& v : out) v = (2.0 * random_unit(state) - 1.0) * limit;
    return out;
}

std::vector<double> normal_values(std::size_t count, double stddev, std::uint64_t seed) {
    std::vector<double> out(count);
    std::uint64_t state = seed;
    for (double& v : out) v = next_normal(state) * stddev;
    return out;
}

bool weight_scheme(const std::string& scheme, double fan_in, double fan_out, bool& normal, double& scale) {
    if (scheme == "xavier_uniform") { normal = false; scale = std::sqrt(6.0 / (fan_in + fan_out)); return true; }
    if (scheme == "xavier_normal") { normal = true; scale = std::sqrt(2.0 / (fan_in + fan_out)); return true; }
    if (scheme == "he_uniform") { normal = false; scale = std::sqrt(6.0 / fan_in); return true; }
    if (scheme == "he_normal") { normal = true; scale = std::sqrt(2.0 / fan_in); return true; }
    if (scheme == "lecun_uniform") { normal = false; scale = std::sqrt(3.0 / fan_in); return true; }
    if (scheme == "lecun_normal") { normal = true; scale = std::sqrt(1.0 / fan_in); return true; }
    return false;
}

Value make_weights(const std::string& scheme, std::size_t fan_in, std::size_t fan_out, std::size_t count, std::uint64_t seed, const char* op) {
    bool normal = false;
    double scale = 0.0;
    if (!weight_scheme(scheme, static_cast<double>(fan_in), static_cast<double>(fan_out), normal, scale)) {
        fail(op, "scheme must be 'xavier_uniform', 'xavier_normal', 'he_uniform', 'he_normal', 'lecun_uniform', or 'lecun_normal'");
    }
    if (count > kMaxArrayElements) fail(op, "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
    return make_array(normal ? normal_values(count, scale, seed) : uniform_values(count, scale, seed));
}

std::uint64_t seed_arg(const std::vector<Value>& args, std::size_t index, const char* op) {
    if (index >= args.size() || args[index].type != Value::Int || args[index].int_val < 0) {
        const bool negative = index < args.size() && args[index].type == Value::Int;
        fail(op, "expects seed to be a non-negative integer, got " +
                     (negative ? std::to_string(args[index].int_val) : type_of(args, index)));
    }
    return static_cast<std::uint64_t>(args[index].int_val);
}

struct Sequential {
    ModelEntry& model;
    std::uint64_t seed;
    std::uint64_t counter = 0;
    std::vector<Value> created;
    const char* op = "sequential";
    bool branch = false;

    std::uint64_t next_seed() {
        std::uint64_t state = seed + 0x9e3779b97f4a7c15ULL * ++counter;
        return splitmix64(state);
    }
    Value remember(Value v) {
        created.push_back(v);
        return v;
    }
    Value zeros(std::size_t n) {
        if (n > kMaxArrayElements) fail(op, "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
        return remember(Value::make_f64_array(n));
    }
    Value ones(std::size_t n) {
        Value v = zeros(n);
        std::fill(v.f64_array_val->begin(), v.f64_array_val->end(), 1.0);
        return v;
    }
    Value weights(const std::string& scheme, std::size_t fan_in, std::size_t fan_out, std::size_t count) {
        return remember(make_weights(scheme, fan_in, fan_out, count, next_seed(), op));
    }
};

struct SpecReader {
    std::string subject() const {
        if (layer == "config") return "the config";
        if (layer == "context") return "the context";
        return "layer '" + layer + "'";
    }

    const Value& item;
    std::set<std::string> used;
    const char* op;
    std::string layer;

    const Value* find(const char* key) {
        used.insert(key);
        const auto it = item.dict_val->find(key);
        return it == item.dict_val->end() ? nullptr : &it->second;
    }
    std::size_t positive(const char* key, std::size_t fallback, bool required = false, bool allow_zero = false) {
        const Value* v = find(key);
        if (!v) {
            if (required) fail(op, subject() + " needs '" + key + "'");
            return fallback;
        }
        if (v->type != Value::Int || v->int_val < (allow_zero ? 0 : 1)) {
            fail(op, subject() + " expects '" + key + "' to be a " + (allow_zero ? "non-negative" : "positive") + " integer");
        }
        return static_cast<std::size_t>(v->int_val);
    }
    double number(const char* key, double fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type == Value::Float) return v->float_val;
        if (v->type == Value::Int) return static_cast<double>(v->int_val);
        fail(op, subject() + " expects '" + key + "' to be a number");
    }
    bool boolean(const char* key, bool fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type != Value::Bool) fail(op, subject() + " expects '" + key + "' to be true or false");
        return v->bool_val;
    }
    std::string text(const char* key, const std::string& fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type != Value::Str || !v->str_val) fail(op, subject() + " expects '" + key + "' to be a string");
        return *v->str_val;
    }
    void finish() {
        for (const auto& entry : *item.dict_val) {
            if (!used.count(entry.first)) fail(op, subject() + " does not know the key '" + entry.first + "'");
        }
    }
};

std::string default_scheme(Nl nl) {
    return nl == Nl::Relu || nl == Nl::LeakyRelu || nl == Nl::Gelu || nl == Nl::Silu ? "he_uniform" : "xavier_uniform";
}

std::size_t seq_dense(Sequential& s, std::size_t units, Nl nl, const std::string& scheme) {
    const std::size_t in = s.model.spec.current_width();
    require_room(s.model, s.op);
    Value w = s.weights(scheme.empty() ? default_scheme(nl) : scheme, in, units, checked_product(in, units, s.op));
    Value b = s.zeros(units);
    aik::Act act = aik::Act::Linear;
    bool fused = true;
    if (nl == Nl::Relu) act = aik::Act::Relu;
    else if (nl == Nl::Sigmoid) act = aik::Act::Sigmoid;
    else if (nl == Nl::Tanh) act = aik::Act::Tanh;
    else if (nl != Nl::Linear) fused = false;
    if (!fused) {
        s.model.shape = {in};
        return add_linear(s.model, w, b, units, nl, s.op);
    }
    check_param(s.model, {b}, w, in * units, s.op, "weights");
    check_param(s.model, {w}, b, units, s.op, "bias");
    LayerSpec layer;
    layer.kind = LayerSpec::Dense;
    layer.in = in;
    layer.out = units;
    layer.act = act;
    const std::size_t count = push_layer(s.model, layer, {w, b});
    s.model.shape = {units};
    return count;
}

std::size_t seq_linear(Sequential& s, std::size_t units, Nl nl, const std::string& scheme) {
    if (s.model.shape.size() > 2) fail(s.op, "layer 'linear' needs a flat or [tokens, features] shape; add a 'flatten' layer first");
    const std::size_t d = s.model.shape.back();
    Value w = s.weights(scheme.empty() ? default_scheme(nl) : scheme, d, units, checked_product(d, units, s.op));
    Value b = s.zeros(units);
    return add_linear(s.model, w, b, units, nl, s.op);
}

std::size_t seq_projection(Sequential& s, std::size_t units, Nl nl) {
    return s.model.shape.size() == 2 ? seq_linear(s, units, nl, "") : seq_dense(s, units, nl, "");
}

void seq_norm(Sequential& s, bool rms, double eps, std::size_t dim, bool centered = false) {
    const std::size_t d = norm_dim(s.model, dim, s.op);
    Value gamma = centered ? s.zeros(d) : s.ones(d);
    if (rms) {
        add_layer_norm(s.model, gamma, Value::make_none(), eps, d, true, s.op, centered);
    } else {
        Value beta = s.zeros(d);
        add_layer_norm(s.model, gamma, beta, eps, d, false, s.op);
    }
}

void seq_attention(Sequential& s, std::size_t heads, bool causal) {
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    const std::size_t d = s.model.shape[1];
    std::vector<Value> params;
    for (int i = 0; i < 4; ++i) {
        params.push_back(s.weights("xavier_uniform", d, d, d * d));
        params.push_back(s.zeros(d));
    }
    add_attention(s.model, params, heads, causal, s.op);
}

void seq_cross_attention(Sequential& s, std::size_t heads, const ContextOptions& c) {
    if (s.branch) fail(s.op, "layer 'cross_attention' cannot be used inside a fusion branch");
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    const std::size_t d = s.model.shape[1];
    std::vector<Value> params;
    for (int i = 0; i < 4; ++i) {
        const std::size_t in = (i == 1 || i == 2) ? c.features : d;
        params.push_back(s.weights("xavier_uniform", in, d, checked_product(in, d, s.op)));
        params.push_back(s.zeros(d));
    }
    add_cross_attention(s.model, params, heads, c, s.op);
}

void seq_causal_attention(Sequential& s, AttentionOptions o) {
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    const std::size_t d = s.model.shape[1];
    if (o.heads == 0) fail(s.op, "layer 'causal_attention' needs 'heads'");
    if (o.kv_heads == 0) o.kv_heads = o.heads;
    if (o.head_dim == 0) {
        if (d % o.heads != 0) fail(s.op, "heads must divide the feature size " + std::to_string(d) + " when head_dim is not given");
        o.head_dim = d / o.heads;
    }
    const std::size_t adim = checked_product(o.heads, o.head_dim, s.op);
    const std::size_t kvdim = checked_product(o.kv_heads, o.head_dim, s.op);
    std::vector<Value> params;
    params.push_back(s.weights("lecun_normal", d, adim * 2, checked_product(d, adim * 2, s.op)));
    params.push_back(s.weights("lecun_normal", d, kvdim, checked_product(d, kvdim, s.op)));
    params.push_back(s.weights("lecun_normal", d, kvdim, checked_product(d, kvdim, s.op)));
    params.push_back(s.weights("lecun_normal", adim, d, checked_product(adim, d, s.op)));
    params.push_back(s.zeros(o.head_dim));
    params.push_back(s.zeros(o.head_dim));
    add_causal_attention(s.model, params, o, s.op);
}

void seq_swiglu(Sequential& s, std::size_t hidden) {
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    const std::size_t d = s.model.shape[1];
    std::vector<Value> params;
    params.push_back(s.weights("lecun_normal", d, hidden, checked_product(d, hidden, s.op)));
    params.push_back(s.weights("lecun_normal", d, hidden, checked_product(d, hidden, s.op)));
    params.push_back(s.weights("lecun_normal", hidden, d, checked_product(hidden, d, s.op)));
    add_swiglu(s.model, params, hidden, s.op);
}

void seq_decoder_block(Sequential& s, const AttentionOptions& o, std::size_t hidden) {
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    std::size_t tap = s.model.spec.layers.size();
    seq_norm(s, true, o.eps, 0, true);
    seq_causal_attention(s, o);
    add_residual(s.model, tap, s.op);
    tap = s.model.spec.layers.size();
    seq_norm(s, true, o.eps, 0, true);
    seq_swiglu(s, hidden);
    add_residual(s.model, tap, s.op);
}

void seq_lm_head(Sequential& s, std::size_t vocab) {
    require_rank(s.model, 2, s.op, "a [tokens, features] shape");
    const std::size_t d = s.model.shape[1];
    add_lm_head(s.model, s.weights("lecun_normal", d, vocab, checked_product(d, vocab, s.op)), vocab, s.op);
}

AttentionOptions read_attention_options(SpecReader& r) {
    AttentionOptions o;
    o.heads = r.positive("heads", 0, true);
    o.kv_heads = r.positive("kv_heads", 0);
    o.head_dim = r.positive("head_dim", 0);
    o.theta = r.number("rope_theta", 10000.0);
    o.partial = r.number("partial_rotary", 1.0);
    o.eps = r.number("eps", 1e-6);
    o.bidirectional = !r.boolean("causal", true);
    o.prefix = r.positive("prefix", 0, false, true);
    return o;
}

void apply_layers(Sequential& s, const Value& list, int depth);

void seq_fusion(Sequential& s, const Value* list) {
    ModelEntry& m = s.model;
    if (s.branch) fail(s.op, "layer 'fusion' cannot be used inside a fusion branch");
    if (!m.spec.layers.empty()) {
        fail(s.op, "layer 'fusion' must be the first layer; the model input holds every modality followed by one mask column per branch");
    }
    if (!list || list->type != Value::Vec || !list->vec_val || list->vec_val->empty()) {
        fail(s.op, "layer 'fusion' needs a non-empty list under 'branches'");
    }
    if (list->vec_val->size() > kMaxFusionBranches) {
        fail(s.op, "layer 'fusion' cannot have more than " + std::to_string(kMaxFusionBranches) + " branches");
    }
    const std::size_t count = list->vec_val->size();
    LayerSpec layer = kernel_layer(m, KernelKind::Fusion);
    layer.geo.push_back(count);
    std::vector<Value> params;
    std::size_t total_in = 0, total_out = 0;
    std::vector<Value> created;
    for (const Value& item : *list->vec_val) {
        if (item.type != Value::Dict || !item.dict_val) fail(s.op, "layer 'fusion' expects every branch to be a dictionary");
        SpecReader br{item, {}, s.op, "fusion branch"};
        const std::string name = br.text("name", "");
        if (name.empty()) fail(s.op, "every fusion branch needs a non-empty 'name'");
        for (const std::string& known : layer.labels) {
            if (known == name) fail(s.op, "fusion branch '" + name + "' appears twice");
        }
        std::vector<std::size_t> shape;
        const Value* shape_value_ptr = br.find("shape");
        const Value* width_value = br.find("width");
        if (shape_value_ptr && width_value) fail(s.op, "fusion branch '" + name + "' takes 'shape' or 'width', not both");
        if (shape_value_ptr) {
            if (shape_value_ptr->type != Value::Vec || !shape_value_ptr->vec_val || shape_value_ptr->vec_val->empty() ||
                shape_value_ptr->vec_val->size() > 4) {
                fail(s.op, "fusion branch '" + name + "' expects shape to be a vector of one to four positive integers");
            }
            for (const Value& dim : *shape_value_ptr->vec_val) {
                if (dim.type != Value::Int || dim.int_val <= 0) {
                    fail(s.op, "fusion branch '" + name + "' expects every shape dimension to be a positive integer");
                }
                shape.push_back(static_cast<std::size_t>(dim.int_val));
            }
        } else if (width_value) {
            if (width_value->type != Value::Int || width_value->int_val <= 0) {
                fail(s.op, "fusion branch '" + name + "' expects width to be a positive integer");
            }
            shape.push_back(static_cast<std::size_t>(width_value->int_val));
        } else {
            fail(s.op, "fusion branch '" + name + "' needs 'shape' or 'width'");
        }
        const Value* inner = br.find("layers");
        br.finish();
        if (!inner || inner->type != Value::Vec || !inner->vec_val || inner->vec_val->empty()) {
            fail(s.op, "fusion branch '" + name + "' needs a non-empty list under 'layers'");
        }
        const std::size_t width = product(shape);
        auto sub = std::make_shared<ModelEntry>();
        sub->spec.batch = m.spec.batch;
        sub->spec.width = width;
        sub->shape = shape;
        Sequential bs{*sub, s.next_seed()};
        bs.op = s.op;
        bs.branch = true;
        apply_layers(bs, *inner, 1);
        if (sub->spec.layers.empty()) fail(s.op, "fusion branch '" + name + "' has no layers");
        for (const LayerSpec& inner_layer : sub->spec.layers) {
            if (inner_layer.kind == LayerSpec::Dense) {
                layer.param_sizes.push_back(inner_layer.in * inner_layer.out);
                layer.param_sizes.push_back(inner_layer.out);
            } else if (inner_layer.kind == LayerSpec::Kernel) {
                for (const std::size_t size : inner_layer.param_sizes) layer.param_sizes.push_back(size);
            }
        }
        if (layer.param_sizes.size() > aig::kMaxLayerParams) {
            fail(s.op, "layer 'fusion' cannot hold more than " + std::to_string(aig::kMaxLayerParams) + " parameter arrays");
        }
        for (const Value& p : sub->params) params.push_back(p);
        for (const Value& p : bs.created) created.push_back(p);
        layer.geo.push_back(width);
        layer.geo.push_back(sub->spec.current_width());
        layer.labels.push_back(name);
        layer.branches.push_back(std::make_shared<const aig::ModelSpec>(sub->spec));
        total_in += width;
        total_out += sub->spec.current_width();
    }
    if (m.spec.width != total_in + count) {
        fail(s.op, "layer 'fusion' needs a model input width of " + std::to_string(total_in + count) + " (" + std::to_string(total_in) +
                       " values plus " + std::to_string(count) + " mask columns), the model has " + std::to_string(m.spec.width));
    }
    layer.in = m.spec.width;
    layer.out = total_out;
    for (const Value& p : created) s.created.push_back(p);
    push_layer(m, layer, params);
    m.shape = {total_out};
}

void apply_layers(Sequential& s, const Value& list, int depth);

void apply_item(Sequential& s, const Value& item, int depth) {
    if (depth > kMaxNesting) fail(s.op, "nests blocks more than " + std::to_string(kMaxNesting) + " levels deep");
    if (item.type != Value::Dict || !item.dict_val) fail(s.op, std::string("expects every layer to be a dictionary, got ") + item.type_name());
    const auto name_it = item.dict_val->find("layer");
    if (name_it == item.dict_val->end() || name_it->second.type != Value::Str || !name_it->second.str_val) {
        fail(s.op, "expects every layer dictionary to have a 'layer' name");
    }
    SpecReader r{item, {"layer"}, s.op, *name_it->second.str_val};
    const std::string& kind = r.layer;
    ModelEntry& m = s.model;
    if (kind == "dense") {
        const std::size_t units = r.positive("units", 0, true);
        const Nl nl = require_nl(Value::make_str(r.text("act", "linear")), s.op, true);
        const std::string scheme = r.text("init", "");
        r.finish();
        seq_dense(s, units, nl, scheme);
    } else if (kind == "linear") {
        const std::size_t units = r.positive("units", 0, true);
        const Nl nl = require_nl(Value::make_str(r.text("act", "linear")), s.op, true);
        const std::string scheme = r.text("init", "");
        r.finish();
        seq_linear(s, units, nl, scheme);
    } else if (kind == "conv2d") {
        const std::size_t oc = r.positive("out_channels", 0, true);
        const std::size_t k = r.positive("kernel", 0, true);
        const std::size_t stride = r.positive("stride", 1);
        const std::size_t pad = r.positive("padding", 0, false, true);
        const Nl nl = require_nl(Value::make_str(r.text("act", "linear")), s.op, true);
        const std::string scheme = r.text("init", "");
        r.finish();
        require_rank(m, 3, s.op, "a [channels, height, width] shape (set it with ai::input_shape)");
        const std::size_t c = m.shape[0];
        Value w = s.weights(scheme.empty() ? default_scheme(nl) : scheme, c * k * k, oc * k * k, checked_product(checked_product(oc, c, s.op), k * k, s.op));
        Value b = s.zeros(oc);
        add_conv(m, w, b, oc, k, stride, pad, nl, s.op);
    } else if (kind == "conv3d") {
        const std::size_t oc = r.positive("out_channels", 0, true);
        const std::size_t k = r.positive("kernel", 0, true);
        const std::size_t kt = r.positive("kernel_t", k);
        const std::size_t stride = r.positive("stride", 1);
        const std::size_t stride_t = r.positive("stride_t", 1);
        const std::size_t pad = r.positive("padding", 0, false, true);
        const std::size_t pad_t = r.positive("padding_t", 0, false, true);
        const Nl nl = require_nl(Value::make_str(r.text("act", "linear")), s.op, true);
        const std::string scheme = r.text("init", "");
        r.finish();
        require_rank(m, 4, s.op, "a [channels, frames, height, width] shape (set it with ai::input_shape)");
        const std::size_t c = m.shape[0];
        const std::size_t fan_in = checked_product(c, checked_product(kt, k * k, s.op), s.op);
        const std::size_t fan_out = checked_product(oc, checked_product(kt, k * k, s.op), s.op);
        Value w = s.weights(scheme.empty() ? default_scheme(nl) : scheme, fan_in, fan_out, checked_product(oc, fan_in, s.op));
        Value b = s.zeros(oc);
        add_conv3d(m, w, b, oc, kt, k, stride_t, stride, pad_t, pad, nl, s.op);
    } else if (kind == "fusion") {
        const Value* list = r.find("branches");
        r.finish();
        seq_fusion(s, list);
    } else if (kind == "max_pool2d" || kind == "avg_pool2d") {
        const std::size_t k = r.positive("kernel", 0, true);
        const std::size_t stride = r.positive("stride", k);
        r.finish();
        add_pool(m, k, stride, kind == "max_pool2d", s.op);
    } else if (kind == "global_avg_pool") {
        r.finish();
        require_rank(m, 3, s.op, "a [channels, height, width] shape");
        if (m.shape[1] != m.shape[2]) fail(s.op, "layer 'global_avg_pool' needs square feature maps, got " + shape_text(m.shape));
        add_pool(m, m.shape[1], m.shape[1], false, s.op);
        add_flatten(m);
    } else if (kind == "flatten") {
        r.finish();
        add_flatten(m);
    } else if (kind == "activation") {
        const Nl nl = require_nl(Value::make_str(r.text("act", "")), s.op, false);
        r.finish();
        add_activation(m, nl, s.op);
    } else if (kind == "layer_norm" || kind == "rms_norm") {
        const double eps = r.number("eps", 1e-5);
        const std::size_t dim = r.positive("dim", 0);
        const bool centered = kind == "rms_norm" && r.boolean("centered", false);
        r.finish();
        if (!(eps > 0.0) || !std::isfinite(eps)) fail(s.op, "layer '" + kind + "' expects eps to be positive");
        seq_norm(s, kind == "rms_norm", eps, dim, centered);
    } else if (kind == "causal_attention") {
        const AttentionOptions o = read_attention_options(r);
        r.finish();
        seq_causal_attention(s, o);
    } else if (kind == "swiglu") {
        const std::size_t hidden = r.positive("hidden", 0, true);
        r.finish();
        seq_swiglu(s, hidden);
    } else if (kind == "decoder_block") {
        const AttentionOptions o = read_attention_options(r);
        const std::size_t hidden = r.positive("hidden", 0, true);
        r.finish();
        seq_decoder_block(s, o, hidden);
    } else if (kind == "lm_head") {
        std::size_t vocab = r.positive("vocab", 0);
        r.finish();
        if (vocab == 0 && !m.spec.layers.empty() && m.spec.layers.front().kind == LayerSpec::Kernel &&
            m.spec.layers.front().op == KernelKind::Embedding) {
            vocab = m.spec.layers.front().geo[1];
        }
        if (vocab == 0) fail(s.op, "layer 'lm_head' needs 'vocab' when the model does not start with an embedding");
        seq_lm_head(s, vocab);
    } else if (kind == "batch_norm") {
        const double eps = r.number("eps", 1e-5);
        const double momentum = r.number("momentum", 0.1);
        r.finish();
        if (!(eps > 0.0) || !std::isfinite(eps) || !(momentum > 0.0 && momentum <= 1.0)) {
            fail(s.op, "layer 'batch_norm' expects eps above 0 and momentum in (0, 1]");
        }
        const std::size_t channels = m.shape.size() == 3 || m.shape.size() == 4 || m.shape.size() == 1 ? m.shape[0] : 0;
        if (channels == 0) fail(s.op, "layer 'batch_norm' needs a flat, [channels, height, width], or [channels, frames, height, width] shape");
        Value gamma = s.ones(channels);
        Value beta = s.zeros(channels);
        add_batch_norm(m, gamma, beta, eps, momentum, s.op);
    } else if (kind == "dropout") {
        const double rate = r.number("rate", -1.0);
        r.finish();
        if (!(rate >= 0.0 && rate < 1.0)) fail(s.op, "layer 'dropout' expects rate in [0, 1)");
        add_dropout(m, rate, s.next_seed(), s.op);
    } else if (kind == "embedding") {
        const std::size_t vocab = r.positive("vocab", 0, true);
        const std::size_t dim = r.positive("dim", 0, true);
        r.finish();
        const std::size_t count = checked_product(vocab, dim, s.op);
        if (count > kMaxArrayElements) fail(s.op, "layer 'embedding' table is too large");
        Value table = s.remember(make_array(normal_values(count, 1.0 / std::sqrt(static_cast<double>(dim)), s.next_seed())));
        add_embedding(m, table, vocab, dim, s.op);
    } else if (kind == "positional_encoding") {
        const std::size_t grid_width = r.positive("grid_width", 0);
        r.finish();
        add_positional(m, s.op, grid_width);
    } else if (kind == "learned_positions") {
        r.finish();
        require_rank(m, 2, s.op, "a [tokens, features] shape");
        const std::size_t count = checked_product(m.shape[0], m.shape[1], s.op);
        if (count > kMaxArrayElements) fail(s.op, "layer 'learned_positions' table is too large");
        Value table = s.remember(make_array(normal_values(count, 0.02, s.next_seed())));
        add_learned_positions(m, table, s.op);
    } else if (kind == "transpose") {
        r.finish();
        add_transpose(m, s.op);
    } else if (kind == "patchify") {
        const std::size_t patch = r.positive("patch", 0, true);
        const std::size_t patch_w = r.positive("patch_w", patch);
        const std::size_t patch_t = r.positive("patch_t", 1);
        r.finish();
        add_patchify(m, patch, patch_w, patch_t, s.op);
    } else if (kind == "reshape") {
        const Value* shape_value = r.find("shape");
        r.finish();
        set_shape_from_value(m, shape_value, s.op);
    } else if (kind == "sequence_pool") {
        const std::string mode = r.text("mode", "mean");
        r.finish();
        add_sequence_pool(m, mode, s.op);
    } else if (kind == "attention") {
        const std::size_t heads = r.positive("heads", 0, true);
        const bool causal = r.boolean("causal", false);
        r.finish();
        seq_attention(s, heads, causal);
    } else if (kind == "cross_attention") {
        const std::size_t heads = r.positive("heads", 0, true);
        ContextOptions c;
        c.tap = r.positive("tap", 0, true, true);
        c.tokens = r.positive("tokens", 0, true);
        c.features = r.positive("features", 0, true);
        c.offset = r.positive("offset", 0, false, true);
        r.finish();
        seq_cross_attention(s, heads, c);
    } else if (kind == "residual") {
        const Value* inner = r.find("layers");
        r.finish();
        if (!inner || inner->type != Value::Vec || !inner->vec_val || inner->vec_val->empty()) {
            fail(s.op, "layer 'residual' needs a non-empty list under 'layers'");
        }
        const std::size_t tap = m.spec.layers.size();
        apply_layers(s, *inner, depth + 1);
        add_residual(m, tap, s.op);
    } else if (kind == "recompute") {
        const Value* inner = r.find("layers");
        r.finish();
        if (s.branch) fail(s.op, "layer 'recompute' cannot be used inside a fusion branch");
        if (!inner || inner->type != Value::Vec || !inner->vec_val || inner->vec_val->empty()) {
            fail(s.op, "layer 'recompute' needs a non-empty list under 'layers'");
        }
        const std::size_t first = m.spec.layers.size();
        apply_layers(s, *inner, depth + 1);
        mark_recompute(m, first, m.spec.layers.size(), s.op);
    } else if (kind == "mlp_block") {
        const std::size_t hidden = r.positive("hidden", 0, true);
        const Nl nl = require_nl(Value::make_str(r.text("act", "relu")), s.op, false);
        r.finish();
        const std::size_t tap = m.spec.layers.size();
        const std::size_t width = m.shape.back();
        seq_projection(s, hidden, nl);
        seq_projection(s, width, Nl::Linear);
        add_residual(m, tap, s.op);
    } else if (kind == "transformer_block") {
        const std::size_t heads = r.positive("heads", 0, true);
        const std::size_t hidden = r.positive("hidden", 0, true);
        const double rate = r.number("dropout", 0.0);
        const bool causal = r.boolean("causal", false);
        const std::string norm = r.text("norm", "layer_norm");
        r.finish();
        if (!(rate >= 0.0 && rate < 1.0)) fail(s.op, "layer 'transformer_block' expects dropout in [0, 1)");
        if (norm != "layer_norm" && norm != "rms_norm") fail(s.op, "layer 'transformer_block' expects norm to be 'layer_norm' or 'rms_norm'");
        require_rank(m, 2, s.op, "a [tokens, features] shape");
        const std::size_t width = m.shape[1];
        std::size_t tap = m.spec.layers.size();
        seq_norm(s, norm == "rms_norm", 1e-5, 0);
        seq_attention(s, heads, causal);
        if (rate > 0.0) add_dropout(m, rate, s.next_seed(), s.op);
        add_residual(m, tap, s.op);
        tap = m.spec.layers.size();
        seq_norm(s, norm == "rms_norm", 1e-5, 0);
        seq_linear(s, hidden, Nl::Gelu, "");
        seq_linear(s, width, Nl::Linear, "");
        if (rate > 0.0) add_dropout(m, rate, s.next_seed(), s.op);
        add_residual(m, tap, s.op);
    } else {
        fail(s.op, "does not know the layer '" + kind + "'");
    }
}

void apply_layers(Sequential& s, const Value& list, int depth) {
    for (const Value& item : *list.vec_val) apply_item(s, item, depth);
}

Value shape_value(const std::vector<std::size_t>& shape) {
    std::vector<Value> out;
    for (const std::size_t dim : shape) out.push_back(Value::make_int(static_cast<long long>(dim)));
    return Value::make_vec(std::move(out));
}

}

void register_ai_layer_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_init_zeros"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("init_zeros", "expects (count)");
        const std::size_t n = require_dim(args, 0, "init_zeros", "count");
        if (n > kMaxArrayElements) fail("init_zeros", "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
        return Value::make_f64_array(n);
    };
    builtins["ai_init_ones"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("init_ones", "expects (count)");
        const std::size_t n = require_dim(args, 0, "init_ones", "count");
        if (n > kMaxArrayElements) fail("init_ones", "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
        return make_array(std::vector<double>(n, 1.0));
    };
    builtins["ai_init_uniform"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 3) fail("init_uniform", "expects (count, limit, seed)");
        const std::size_t n = require_dim(args, 0, "init_uniform", "count");
        const double limit = require_number(args, 1, "init_uniform", "limit");
        if (!(limit >= 0.0) || !std::isfinite(limit)) fail("init_uniform", "expects limit to be finite and non-negative");
        if (n > kMaxArrayElements) fail("init_uniform", "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
        return make_array(uniform_values(n, limit, seed_arg(args, 2, "init_uniform")));
    };
    builtins["ai_init_normal"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 3) fail("init_normal", "expects (count, std, seed)");
        const std::size_t n = require_dim(args, 0, "init_normal", "count");
        const double stddev = require_number(args, 1, "init_normal", "std");
        if (!(stddev >= 0.0) || !std::isfinite(stddev)) fail("init_normal", "expects std to be finite and non-negative");
        if (n > kMaxArrayElements) fail("init_normal", "cannot create more than " + std::to_string(kMaxArrayElements) + " values");
        return make_array(normal_values(n, stddev, seed_arg(args, 2, "init_normal")));
    };
    builtins["ai_init_weights"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "init_weights";
        if (args.size() < 4 || args.size() > 5 || args[0].type != Value::Str || !args[0].str_val) {
            fail(op, "expects (scheme, fan_in, fan_out, seed[, count])");
        }
        const std::size_t fan_in = require_dim(args, 1, op, "fan_in");
        const std::size_t fan_out = require_dim(args, 2, op, "fan_out");
        const std::uint64_t seed = seed_arg(args, 3, op);
        const std::size_t count = args.size() == 5 ? require_dim(args, 4, op, "count") : checked_product(fan_in, fan_out, op);
        return make_weights(*args[0].str_val, fan_in, fan_out, count, seed, op);
    };

    builtins["ai_input_shape"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "input_shape";
        if (args.size() != 2) fail(op, "expects (model, shape)");
        auto model = ai_find_model(args, 0, op);
        return Value::make_int(static_cast<long long>(set_model_shape(*model, &args[1], op)));
    };
    builtins["ai_reshape"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "reshape";
        if (args.size() != 2) fail(op, "expects (model, shape)");
        auto model = ai_find_model(args, 0, op);
        return Value::make_int(static_cast<long long>(set_model_shape(*model, &args[1], op)));
    };
    builtins["ai_transpose"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("transpose", "expects (model)");
        return Value::make_int(static_cast<long long>(add_transpose(*ai_find_model(args, 0, "transpose"), "transpose")));
    };
    builtins["ai_patchify"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "patchify";
        if (args.size() < 2 || args.size() > 4) fail(op, "expects (model, patch[, patch_w[, patch_t]])");
        auto model = ai_find_model(args, 0, op);
        const std::size_t patch = require_dim(args, 1, op, "patch");
        const std::size_t patch_w = args.size() >= 3 ? require_dim(args, 2, op, "patch_w") : patch;
        const std::size_t patch_t = args.size() == 4 ? require_dim(args, 3, op, "patch_t") : 1;
        return Value::make_int(static_cast<long long>(add_patchify(*model, patch, patch_w, patch_t, op)));
    };
    builtins["ai_learned_positions"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "learned_positions";
        if (args.size() != 2) fail(op, "expects (model, table)");
        return Value::make_int(static_cast<long long>(add_learned_positions(*ai_find_model(args, 0, op), args[1], op)));
    };
    builtins["ai_flatten"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("flatten", "expects (model)");
        return Value::make_int(static_cast<long long>(add_flatten(*ai_find_model(args, 0, "flatten"))));
    };
    builtins["ai_activation"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("activation", "expects (model, name)");
        auto model = ai_find_model(args, 0, "activation");
        return Value::make_int(static_cast<long long>(add_activation(*model, require_nl(args[1], "activation", false), "activation")));
    };
    builtins["ai_linear"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "linear";
        if (args.size() < 4 || args.size() > 5) fail(op, "expects (model, weights, bias, out_features[, activation])");
        auto model = ai_find_model(args, 0, op);
        const std::size_t out = require_dim(args, 3, op, "out_features");
        const Nl nl = args.size() == 5 ? require_nl(args[4], op, true) : Nl::Linear;
        return Value::make_int(static_cast<long long>(add_linear(*model, args[1], args[2], out, nl, op)));
    };
    builtins["ai_layer_norm"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "layer_norm";
        if (args.size() < 3 || args.size() > 5) fail(op, "expects (model, gamma, beta[, eps[, dim]])");
        auto model = ai_find_model(args, 0, op);
        const double eps = args.size() >= 4 ? require_number(args, 3, op, "eps") : 1e-5;
        if (!(eps > 0.0) || !std::isfinite(eps)) fail(op, "expects eps to be finite and positive");
        const std::size_t dim = args.size() == 5 ? require_dim(args, 4, op, "dim") : 0;
        return Value::make_int(static_cast<long long>(add_layer_norm(*model, args[1], args[2], eps, dim, false, op)));
    };
    builtins["ai_rms_norm"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "rms_norm";
        if (args.size() < 2 || args.size() > 5) fail(op, "expects (model, gamma[, eps[, dim[, centered]]])");
        auto model = ai_find_model(args, 0, op);
        const double eps = args.size() >= 3 ? require_number(args, 2, op, "eps") : 1e-5;
        if (!(eps > 0.0) || !std::isfinite(eps)) fail(op, "expects eps to be finite and positive");
        const std::size_t dim = args.size() >= 4 ? require_dim(args, 3, op, "dim") : 0;
        bool centered = false;
        if (args.size() == 5) {
            if (args[4].type != Value::Bool) fail(op, "expects centered to be true or false");
            centered = args[4].bool_val;
        }
        return Value::make_int(static_cast<long long>(add_layer_norm(*model, args[1], Value::make_none(), eps, dim, true, op, centered)));
    };
    builtins["ai_causal_attention"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "causal_attention";
        if (args.size() < 5 || args.size() > 9 || args[1].type != Value::Vec || !args[1].vec_val) {
            fail(op, "expects (model, parameter_arrays, heads, kv_heads, head_dim[, rope_theta[, partial_rotary[, eps[, prefix]]]])");
        }
        auto model = ai_find_model(args, 0, op);
        AttentionOptions o;
        o.heads = require_dim(args, 2, op, "heads");
        o.kv_heads = require_dim(args, 3, op, "kv_heads");
        o.head_dim = require_dim(args, 4, op, "head_dim");
        if (args.size() >= 6) o.theta = require_number(args, 5, op, "rope_theta");
        if (args.size() >= 7) o.partial = require_number(args, 6, op, "partial_rotary");
        if (args.size() >= 8) o.eps = require_number(args, 7, op, "eps");
        if (args.size() == 9) {
            if (args[8].type != Value::Int || args[8].int_val < 0) fail(op, "expects prefix to be a non-negative integer");
            o.prefix = static_cast<std::size_t>(args[8].int_val);
        }
        return Value::make_int(static_cast<long long>(add_causal_attention(*model, *args[1].vec_val, o, op)));
    };
    builtins["ai_swiglu"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "swiglu";
        if (args.size() != 3 || args[1].type != Value::Vec || !args[1].vec_val) fail(op, "expects (model, parameter_arrays, hidden)");
        auto model = ai_find_model(args, 0, op);
        return Value::make_int(static_cast<long long>(add_swiglu(*model, *args[1].vec_val, require_dim(args, 2, op, "hidden"), op)));
    };
    builtins["ai_lm_head"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_head";
        if (args.size() != 3) fail(op, "expects (model, weights, vocab)");
        auto model = ai_find_model(args, 0, op);
        return Value::make_int(static_cast<long long>(add_lm_head(*model, args[1], require_dim(args, 2, op, "vocab"), op)));
    };
    builtins["ai_batch_norm"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "batch_norm";
        if (args.size() < 3 || args.size() > 5) fail(op, "expects (model, gamma, beta[, eps[, momentum]])");
        auto model = ai_find_model(args, 0, op);
        const double eps = args.size() >= 4 ? require_number(args, 3, op, "eps") : 1e-5;
        const double momentum = args.size() == 5 ? require_number(args, 4, op, "momentum") : 0.1;
        if (!(eps > 0.0) || !std::isfinite(eps)) fail(op, "expects eps to be finite and positive");
        if (!(momentum > 0.0 && momentum <= 1.0)) fail(op, "expects momentum in (0, 1]");
        return Value::make_int(static_cast<long long>(add_batch_norm(*model, args[1], args[2], eps, momentum, op)));
    };
    builtins["ai_dropout"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "dropout";
        if (args.size() != 3) fail(op, "expects (model, rate, seed)");
        auto model = ai_find_model(args, 0, op);
        const double rate = require_number(args, 1, op, "rate");
        if (!(rate >= 0.0 && rate < 1.0)) fail(op, "expects rate in [0, 1)");
        return Value::make_int(static_cast<long long>(add_dropout(*model, rate, seed_arg(args, 2, op), op)));
    };
    builtins["ai_embedding"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "embedding";
        if (args.size() != 4) fail(op, "expects (model, table, vocab, dim)");
        auto model = ai_find_model(args, 0, op);
        return Value::make_int(static_cast<long long>(
            add_embedding(*model, args[1], require_dim(args, 2, op, "vocab"), require_dim(args, 3, op, "dim"), op)));
    };
    builtins["ai_positional_encoding"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() < 1 || args.size() > 2) fail("positional_encoding", "expects (model[, grid_width])");
        const std::size_t grid_width = args.size() == 2 ? require_dim(args, 1, "positional_encoding", "grid_width") : 0;
        return Value::make_int(static_cast<long long>(add_positional(*ai_find_model(args, 0, "positional_encoding"), "positional_encoding", grid_width)));
    };
    builtins["ai_conv2d"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "conv2d";
        if (args.size() < 5 || args.size() > 8) fail(op, "expects (model, weights, bias, out_channels, kernel[, stride[, padding[, activation]]])");
        auto model = ai_find_model(args, 0, op);
        const std::size_t oc = require_dim(args, 3, op, "out_channels");
        const std::size_t k = require_dim(args, 4, op, "kernel");
        const std::size_t stride = args.size() >= 6 ? require_dim(args, 5, op, "stride") : 1;
        const std::size_t pad = args.size() >= 7 ? require_dim(args, 6, op, "padding", true) : 0;
        const Nl nl = args.size() == 8 ? require_nl(args[7], op, true) : Nl::Linear;
        return Value::make_int(static_cast<long long>(add_conv(*model, args[1], args[2], oc, k, stride, pad, nl, op)));
    };
    const auto pool_builtin = [](bool max, const char* op) {
        return [max, op](VM&, std::vector<Value>& args) -> Value {
            if (args.size() < 2 || args.size() > 3) fail(op, "expects (model, kernel[, stride])");
            auto model = ai_find_model(args, 0, op);
            const std::size_t k = require_dim(args, 1, op, "kernel");
            const std::size_t stride = args.size() == 3 ? require_dim(args, 2, op, "stride") : k;
            return Value::make_int(static_cast<long long>(add_pool(*model, k, stride, max, op)));
        };
    };
    builtins["ai_max_pool2d"] = pool_builtin(true, "max_pool2d");
    builtins["ai_avg_pool2d"] = pool_builtin(false, "avg_pool2d");
    builtins["ai_sequence_pool"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "sequence_pool";
        if (args.size() != 2 || args[1].type != Value::Str || !args[1].str_val) fail(op, "expects (model, mode)");
        return Value::make_int(static_cast<long long>(add_sequence_pool(*ai_find_model(args, 0, op), *args[1].str_val, op)));
    };
    builtins["ai_attention"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "attention";
        if (args.size() < 3 || args.size() > 4 || args[1].type != Value::Vec || !args[1].vec_val) {
            fail(op, "expects (model, parameter_arrays, heads[, causal])");
        }
        auto model = ai_find_model(args, 0, op);
        const std::size_t heads = require_dim(args, 2, op, "heads");
        bool causal = false;
        if (args.size() == 4) {
            if (args[3].type != Value::Bool) fail(op, "expects causal to be true or false");
            causal = args[3].bool_val;
        }
        return Value::make_int(static_cast<long long>(add_attention(*model, *args[1].vec_val, heads, causal, op)));
    };

    builtins["ai_recompute"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "recompute";
        if (args.size() != 3 || args[1].type != Value::Int || args[2].type != Value::Int) {
            fail(op, "expects (model, first_layer, last_layer) with layer numbers counted from 1 as model_info lists them");
        }
        auto model = ai_find_model(args, 0, op);
        const long long first = args[1].int_val, last = args[2].int_val;
        const long long count = static_cast<long long>(model->spec.layers.size());
        if (first < 1 || last < first || last > count) {
            fail(op, "layers " + std::to_string(first) + " to " + std::to_string(last) + " are not inside the model, which has " +
                         std::to_string(count) + " layers");
        }
        for (long long i = first; i <= last; ++i) {
            if (!model->spec.layers[static_cast<std::size_t>(i - 1)].branches.empty()) {
                fail(op, "a fusion layer cannot be part of a recompute segment");
            }
        }
        mark_recompute(*model, static_cast<std::size_t>(first - 1), static_cast<std::size_t>(last), op);
        return Value::make_int(last - first + 1);
    };

    builtins["ai_cross_attention"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "cross_attention";
        if (args.size() != 4 || args[1].type != Value::Vec || !args[1].vec_val || args[3].type != Value::Dict ||
            !args[3].dict_val) {
            fail(op, "expects (model, parameter_arrays, heads, context) where context is {\"tap\": n, \"shape\": [tokens, features], \"offset\": n}");
        }
        auto model = ai_find_model(args, 0, op);
        const std::size_t heads = require_dim(args, 2, op, "heads");
        SpecReader r{args[3], {}, op, "context"};
        ContextOptions c;
        c.tap = r.positive("tap", 0, true, true);
        c.offset = r.positive("offset", 0, false, true);
        const Value* shape = r.find("shape");
        if (!shape || shape->type != Value::Vec || !shape->vec_val || shape->vec_val->size() != 2 ||
            (*shape->vec_val)[0].type != Value::Int || (*shape->vec_val)[0].int_val <= 0 ||
            (*shape->vec_val)[1].type != Value::Int || (*shape->vec_val)[1].int_val <= 0) {
            fail(op, "expects context shape to be [tokens, features] with positive integers");
        }
        c.tokens = static_cast<std::size_t>((*shape->vec_val)[0].int_val);
        c.features = static_cast<std::size_t>((*shape->vec_val)[1].int_val);
        r.finish();
        return Value::make_int(static_cast<long long>(add_cross_attention(*model, *args[1].vec_val, heads, c, op)));
    };

    builtins["ai_language_model"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "language_model";
        if (args.size() != 3 || args[1].type != Value::Dict || !args[1].dict_val) fail(op, "expects (batch, config, seed)");
        const std::size_t batch = require_dim(args, 0, op, "batch");
        const std::uint64_t seed = seed_arg(args, 2, op);
        SpecReader r{args[1], {}, op, "config"};
        const std::size_t vocab = r.positive("vocab", 0, true);
        const std::size_t seq_len = r.positive("seq_len", 0, true);
        const std::size_t hidden = r.positive("hidden", 0, true);
        const std::size_t layers = r.positive("layers", 0, true);
        AttentionOptions o;
        o.heads = r.positive("heads", 0, true);
        o.kv_heads = r.positive("kv_heads", o.heads);
        o.head_dim = r.positive("head_dim", 0);
        const std::size_t intermediate = r.positive("intermediate", hidden * 4);
        o.theta = r.number("rope_theta", 10000.0);
        o.partial = r.number("partial_rotary", 1.0);
        o.eps = r.number("eps", 1e-6);
        r.finish();
        if (layers > 1024) fail(op, "cannot build more than 1024 decoder layers");
        if (o.head_dim == 0) {
            if (hidden % o.heads != 0) fail(op, "heads must divide hidden when head_dim is not given");
            o.head_dim = hidden / o.heads;
        }
        checked_product(batch, seq_len, op);
        auto entry = std::make_shared<ModelEntry>();
        entry->spec.batch = batch;
        entry->spec.width = seq_len;
        entry->shape = {seq_len};
        Sequential s{*entry, seed};
        s.op = op;
        const std::size_t table_size = checked_product(vocab, hidden, op);
        if (table_size > kMaxArrayElements) fail(op, "the embedding table is too large");
        Value table = s.remember(make_array(normal_values(table_size, 1.0 / std::sqrt(static_cast<double>(hidden)), s.next_seed())));
        add_embedding(*entry, table, vocab, hidden, op);
        for (std::size_t i = 0; i < layers; ++i) seq_decoder_block(s, o, intermediate);
        seq_norm(s, true, o.eps, 0, true);
        seq_lm_head(s, vocab);
        const long long handle = ai_register_model(entry);
        DictMap result;
        result["model"] = Value::make_int(handle);
        result["params"] = Value::make_vec(s.created);
        std::size_t elements = 0;
        for (const Value& p : entry->params) elements += p.f64_array_val->size();
        result["parameters"] = Value::make_int(static_cast<long long>(elements));
        result["layers"] = Value::make_int(static_cast<long long>(entry->spec.layers.size()));
        result["width"] = Value::make_int(static_cast<long long>(entry->spec.current_width()));
        result["shape"] = shape_value(entry->shape);
        return Value::make_dict(std::move(result));
    };

    builtins["ai_sequential"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "sequential";
        if (args.size() != 3 || args[1].type != Value::Vec || !args[1].vec_val) fail(op, "expects (model, layer_specs, seed)");
        auto model = ai_find_model(args, 0, op);
        const std::uint64_t seed = seed_arg(args, 2, op);
        const ModelEntry snapshot = *model;
        Sequential s{*model, seed};
        try {
            apply_layers(s, args[1], 0);
        } catch (...) {
            *model = snapshot;
            throw;
        }
        DictMap result;
        result["params"] = Value::make_vec(s.created);
        result["layers"] = Value::make_int(static_cast<long long>(model->spec.layers.size()));
        result["width"] = Value::make_int(static_cast<long long>(model->spec.current_width()));
        result["shape"] = shape_value(model->shape);
        return Value::make_dict(std::move(result));
    };

    builtins["ai_model_info"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("model_info", "expects (model)");
        auto model = ai_find_model(args, 0, "model_info");
        std::vector<Value> layers;
        std::size_t elements = 0, slot = 0;
        for (std::size_t i = 0; i < model->spec.layers.size(); ++i) {
            const LayerSpec& layer = model->spec.layers[i];
            DictMap entry;
            std::size_t params = 0, count = 0;
            if (layer.kind == LayerSpec::Dense) {
                entry["kind"] = Value::make_str("dense");
                params = 2;
                count = layer.in * layer.out + layer.out;
            } else if (layer.kind == LayerSpec::Residual) {
                entry["kind"] = Value::make_str("residual");
                entry["tap"] = Value::make_int(static_cast<long long>(layer.tap));
            } else {
                entry["kind"] = Value::make_str(aig::kernel_name(layer.op));
                params = layer.param_sizes.size();
                for (const std::size_t size : layer.param_sizes) count += size;
                if (layer.nl != Nl::Linear) entry["activation"] = Value::make_str(aig::nl_name(layer.nl));
                if (layer.op == KernelKind::Fusion) {
                    std::vector<Value> branches;
                    std::size_t in_at = 0, out_at = 0;
                    for (std::size_t b = 0; b < layer.branches.size(); ++b) {
                        DictMap branch;
                        branch["name"] = Value::make_str(layer.labels.at(b));
                        branch["offset"] = Value::make_int(static_cast<long long>(in_at));
                        branch["width"] = Value::make_int(static_cast<long long>(layer.geo[1 + 2 * b]));
                        branch["out_offset"] = Value::make_int(static_cast<long long>(out_at));
                        branch["out"] = Value::make_int(static_cast<long long>(layer.geo[2 + 2 * b]));
                        branch["layers"] = Value::make_int(static_cast<long long>(layer.branches[b]->layers.size()));
                        in_at += layer.geo[1 + 2 * b];
                        out_at += layer.geo[2 + 2 * b];
                        branches.push_back(Value::make_dict(std::move(branch)));
                    }
                    entry["branches"] = Value::make_vec(std::move(branches));
                    entry["mask_offset"] = Value::make_int(static_cast<long long>(in_at));
                }
            }
            entry["index"] = Value::make_int(static_cast<long long>(i + 1));
            entry["in"] = Value::make_int(static_cast<long long>(layer.in));
            entry["out"] = Value::make_int(static_cast<long long>(layer.out));
            entry["params"] = Value::make_int(static_cast<long long>(params));
            entry["elements"] = Value::make_int(static_cast<long long>(count));
            if (layer.recompute != 0) entry["recompute"] = Value::make_int(static_cast<long long>(layer.recompute));
            elements += count;
            slot += params;
            layers.push_back(Value::make_dict(std::move(entry)));
        }
        DictMap result;
        result["batch"] = Value::make_int(static_cast<long long>(model->spec.batch));
        result["input_width"] = Value::make_int(static_cast<long long>(model->spec.width));
        result["width"] = Value::make_int(static_cast<long long>(model->spec.current_width()));
        result["shape"] = shape_value(model->shape);
        result["parameter_arrays"] = Value::make_int(static_cast<long long>(slot));
        result["parameters"] = Value::make_int(static_cast<long long>(elements));
        result["layers"] = Value::make_vec(std::move(layers));
        return Value::make_dict(std::move(result));
    };
}

}
