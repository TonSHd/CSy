#include "ai_args.hpp"
#include "ai_graph_model.hpp"
#include "ai_layers.hpp"
#include "ai_ops.hpp"
#include "json.hpp"
#include "llm_tensors.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace {

namespace fs = std::filesystem;
using aig::KernelKind;
using aig::LayerSpec;
using aig::ModelSpec;
using aig::Nl;

constexpr int kArtifactVersion = 1;
constexpr const char* kArtifactFormat = "csy-model";
constexpr std::uint64_t kMaxHeaderBytes = 64ULL << 20;
constexpr std::uint64_t kMaxFileBytes = 8ULL << 30;
constexpr std::size_t kMaxDim = 1ULL << 31;
constexpr std::size_t kMaxTensorElements = 1ULL << 33;
constexpr std::size_t kMaxModelLayers = 4096;
constexpr std::size_t kMaxBranches = 16;
constexpr int kMaxSpecDepth = 4;
constexpr const char* kStateTensor = "csy.state";

[[noreturn]] void fail(const std::string& op, const std::string& message) {
    throw std::runtime_error("ai::" + op + " " + message);
}

std::string type_of(const std::vector<Value>& args, std::size_t index) {
    return index < args.size() ? args[index].type_name() : std::string("nothing");
}

std::string require_string(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    if (index >= args.size() || args[index].type != Value::Str || !args[index].str_val) {
        fail(op, std::string("expects ") + what + " to be a string, got " + type_of(args, index));
    }
    return *args[index].str_val;
}

std::string shape_text(const std::vector<std::size_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

std::size_t mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > kMaxTensorElements / a) throw std::runtime_error("a dimension product is too large");
    return a * b;
}

std::size_t elements_of(const std::vector<std::size_t>& shape) {
    std::size_t total = 1;
    for (const std::size_t d : shape) total = mul(total, d);
    return total;
}

struct ParamDesc {
    std::string name;
    std::vector<std::size_t> shape;
    bool matrix = false;
};

void describe_layers(const std::vector<LayerSpec>& layers, const std::string& scope, std::vector<ParamDesc>& out);

void describe_layer(const LayerSpec& layer, const std::string& prefix, std::vector<ParamDesc>& out) {
    const auto add = [&](const std::string& name, std::vector<std::size_t> shape, bool matrix = false) {
        out.push_back({prefix + "." + name, std::move(shape), matrix});
    };
    if (layer.kind == LayerSpec::Dense) {
        add("weight", {layer.in, layer.out}, true);
        add("bias", {layer.out});
        return;
    }
    if (layer.kind != LayerSpec::Kernel) return;
    const std::vector<std::size_t>& g = layer.geo;
    switch (layer.op) {
        case KernelKind::Activation:
        case KernelKind::Dropout:
        case KernelKind::PosEncode:
        case KernelKind::Permute:
        case KernelKind::MaxPool2d:
        case KernelKind::AvgPool2d:
        case KernelKind::SeqPool: break;
        case KernelKind::TokenLinear:
            add("weight", {g[1], g[2]}, true);
            if (layer.param_sizes.size() > 1) add("bias", {g[2]});
            break;
        case KernelKind::LayerNorm:
            add("weight", {g[1]});
            add("bias", {g[1]});
            break;
        case KernelKind::RmsNorm: add("weight", {g[1]}); break;
        case KernelKind::BatchNorm:
            add("weight", {g[0]});
            add("bias", {g[0]});
            break;
        case KernelKind::Embedding: add("weight", {g[1], g[2]}); break;
        case KernelKind::Conv2d:
            add("weight", {g[3], g[0], g[4], g[4]});
            add("bias", {g[3]});
            break;
        case KernelKind::Conv3d:
            add("weight", {g[4], g[0], g[5], g[6], g[6]});
            add("bias", {g[4]});
            break;
        case KernelKind::Attention: {
            const char* names[4] = {"q", "k", "v", "o"};
            for (const char* n : names) {
                add(std::string(n) + "_weight", {g[1], g[1]}, true);
                add(std::string(n) + "_bias", {g[1]});
            }
            break;
        }
        case KernelKind::CrossAttention: {
            const std::size_t dims[4][2] = {{g[1], g[1]}, {g[4], g[1]}, {g[4], g[1]}, {g[1], g[1]}};
            const char* names[4] = {"q", "k", "v", "o"};
            for (int i = 0; i < 4; ++i) {
                add(std::string(names[i]) + "_weight", {dims[i][0], dims[i][1]}, true);
                add(std::string(names[i]) + "_bias", {g[1]});
            }
            break;
        }
        case KernelKind::CausalAttention: {
            const std::size_t adim = g[2] * g[4];
            const std::size_t kvdim = g[3] * g[4];
            add("q_weight", {g[1], adim * 2}, true);
            add("k_weight", {g[1], kvdim}, true);
            add("v_weight", {g[1], kvdim}, true);
            add("o_weight", {adim, g[1]}, true);
            add("q_norm", {g[4]});
            add("k_norm", {g[4]});
            break;
        }
        case KernelKind::SwiGlu:
            add("gate_weight", {g[1], g[2]}, true);
            add("up_weight", {g[1], g[2]}, true);
            add("down_weight", {g[2], g[1]}, true);
            break;
        case KernelKind::Fusion:
            for (std::size_t b = 0; b < layer.branches.size(); ++b) {
                describe_layers(layer.branches[b]->layers, prefix + "." + layer.labels[b], out);
            }
            break;
        case KernelKind::PosLearned: add("table", {g[0], g[1]}); break;
    }
}

void describe_layers(const std::vector<LayerSpec>& layers, const std::string& scope, std::vector<ParamDesc>& out) {
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const LayerSpec& layer = layers[i];
        std::string kind = layer.kind == LayerSpec::Dense ? "dense" : layer.kind == LayerSpec::Residual ? "residual" : aig::kernel_name(layer.op);
        describe_layer(layer, scope + "." + std::to_string(i) + "." + kind, out);
    }
}

std::vector<ParamDesc> describe(const ModelSpec& spec) {
    std::vector<ParamDesc> out;
    describe_layers(spec.layers, "layers", out);
    return out;
}

std::vector<std::size_t> flat_sizes(const std::vector<LayerSpec>& layers) {
    std::vector<std::size_t> sizes;
    for (const LayerSpec& layer : layers) {
        if (layer.kind == LayerSpec::Dense) {
            sizes.push_back(layer.in * layer.out);
            sizes.push_back(layer.out);
        } else if (layer.kind == LayerSpec::Kernel) {
            for (const std::size_t s : layer.param_sizes) sizes.push_back(s);
        }
    }
    return sizes;
}

Value int_value(std::size_t v) { return Value::make_int(static_cast<long long>(v)); }

Value size_list(const std::vector<std::size_t>& values) {
    std::vector<Value> out;
    for (const std::size_t v : values) out.push_back(int_value(v));
    return Value::make_vec(std::move(out));
}

Value spec_value(const ModelSpec& spec);

Value layer_value(const LayerSpec& layer) {
    DictMap d;
    d["in"] = int_value(layer.in);
    d["out"] = int_value(layer.out);
    if (layer.recompute != 0) d["recompute"] = int_value(layer.recompute);
    if (layer.kind == LayerSpec::Dense) {
        d["kind"] = Value::make_str("dense");
        d["act"] = Value::make_int(static_cast<long long>(layer.act));
    } else if (layer.kind == LayerSpec::Residual) {
        d["kind"] = Value::make_str("residual");
        d["tap"] = int_value(layer.tap);
    } else {
        d["kind"] = Value::make_str("kernel");
        d["op"] = Value::make_str(aig::kernel_name(layer.op));
        d["nl"] = Value::make_str(aig::nl_name(layer.nl));
        d["geo"] = size_list(layer.geo);
        std::vector<Value> real;
        for (const double r : layer.real) real.push_back(Value::make_float(r));
        d["real"] = Value::make_vec(std::move(real));
        d["seed"] = Value::make_str(std::to_string(layer.seed));
        d["params"] = size_list(layer.param_sizes);
        if (!layer.branches.empty()) {
            std::vector<Value> labels, branches;
            for (const std::string& l : layer.labels) labels.push_back(Value::make_str(l));
            for (const auto& b : layer.branches) branches.push_back(spec_value(*b));
            d["labels"] = Value::make_vec(std::move(labels));
            d["branches"] = Value::make_vec(std::move(branches));
        }
    }
    return Value::make_dict(std::move(d));
}

Value spec_value(const ModelSpec& spec) {
    DictMap d;
    d["width"] = int_value(spec.width);
    std::vector<Value> layers;
    for (const LayerSpec& l : spec.layers) layers.push_back(layer_value(l));
    d["layers"] = Value::make_vec(std::move(layers));
    return Value::make_dict(std::move(d));
}

std::string spec_json(const ModelSpec& spec, const std::vector<std::size_t>& shape) {
    Value root = spec_value(spec);
    (*root.dict_val)["batch"] = int_value(spec.batch);
    (*root.dict_val)["shape"] = size_list(shape);
    return json::stringify(root, false);
}

struct SpecError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void bad_spec(const std::string& what) { throw SpecError("the architecture description is damaged: " + what); }

const Value& need(const Value& dict, const char* key) {
    if (dict.type != Value::Dict || !dict.dict_val) bad_spec("expected an object");
    const auto it = dict.dict_val->find(key);
    if (it == dict.dict_val->end()) bad_spec(std::string("'") + key + "' is missing");
    return it->second;
}

std::size_t as_size(const Value& v, const char* what, bool allow_zero = false) {
    if (v.type != Value::Int || v.int_val < (allow_zero ? 0 : 1) || static_cast<std::uint64_t>(v.int_val) > kMaxDim) {
        bad_spec(std::string("'") + what + "' is not a valid size");
    }
    return static_cast<std::size_t>(v.int_val);
}

std::vector<std::size_t> as_sizes(const Value& v, const char* what, std::size_t max_count, bool allow_zero = false) {
    if (v.type != Value::Vec || !v.vec_val || v.vec_val->size() > max_count) bad_spec(std::string("'") + what + "' is not a valid list");
    std::vector<std::size_t> out;
    for (const Value& item : *v.vec_val) out.push_back(as_size(item, what, allow_zero));
    return out;
}

std::string as_text(const Value& v, const char* what) {
    if (v.type != Value::Str || !v.str_val) bad_spec(std::string("'") + what + "' is not text");
    return *v.str_val;
}

bool find_kernel(const std::string& name, KernelKind& out) {
    for (int k = 0; k <= static_cast<int>(KernelKind::CrossAttention); ++k) {
        if (name == aig::kernel_name(static_cast<KernelKind>(k))) {
            out = static_cast<KernelKind>(k);
            return true;
        }
    }
    return false;
}

void expect(bool ok, const std::string& layer, const char* what) {
    if (!ok) bad_spec("layer " + layer + " " + what);
}

std::size_t ceil_out(std::size_t extent, std::size_t pad, std::size_t kernel, std::size_t stride, const std::string& layer) {
    expect(extent + 2 * pad >= kernel && stride >= 1, layer, "has a window larger than its input");
    return (extent + 2 * pad - kernel) / stride + 1;
}

void check_layer(const LayerSpec& l, std::size_t index, std::size_t prev_width, const ModelSpec& owner, bool nested) {
    const std::string name = std::to_string(index + 1);
    expect(l.in == prev_width, name, "does not take the previous layer's width");
    expect(!nested || l.recompute == 0, name, "cannot be a recompute segment inside a fusion branch");
    if (l.kind == LayerSpec::Dense) {
        expect(l.in > 0 && l.out > 0, name, "has an empty width");
        expect(static_cast<int>(l.act) >= 0 && static_cast<int>(l.act) <= 3, name, "has an unknown activation");
        return;
    }
    if (l.kind == LayerSpec::Residual) {
        expect(l.tap <= index && l.out == l.in && owner.tap_width(l.tap) == l.in, name, "does not match its tap");
        return;
    }
    const std::vector<std::size_t>& g = l.geo;
    const std::vector<std::size_t>& p = l.param_sizes;
    const auto geo = [&](std::size_t n) { expect(g.size() == n, name, "has the wrong geometry"); };
    const auto params = [&](std::initializer_list<std::size_t> sizes) {
        expect(p.size() == sizes.size() && std::equal(p.begin(), p.end(), sizes.begin()), name, "has the wrong parameter sizes");
    };
    const auto widths = [&](std::size_t in, std::size_t out) {
        expect(l.in == in && l.out == out && in > 0 && out > 0, name, "has widths that do not match its geometry");
    };
    const auto check_real = [&](std::size_t n) { expect(l.real.size() == n, name, "has the wrong settings"); for (const double r : l.real) expect(std::isfinite(r), name, "has a setting that is not finite"); };
    try {
        switch (l.op) {
            case KernelKind::Activation:
                geo(0);
                params({});
                expect(l.in == l.out && l.in > 0, name, "changes width");
                break;
            case KernelKind::TokenLinear: {
                expect(g.size() == 3 || g.size() == 4, name, "has the wrong geometry");
                widths(mul(g[0], g[1]), mul(g[0], g[2]));
                const bool bias = g.size() < 4 || g[3] == 0;
                if (bias) params({mul(g[1], g[2]), g[2]});
                else params({mul(g[1], g[2])});
                break;
            }
            case KernelKind::LayerNorm:
            case KernelKind::RmsNorm: {
                expect(g.size() == 2 || (l.op == KernelKind::RmsNorm && g.size() == 3), name, "has the wrong geometry");
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                check_real(1);
                expect(l.real[0] > 0.0, name, "has a non-positive epsilon");
                if (l.op == KernelKind::LayerNorm) params({g[1], g[1]});
                else params({g[1]});
                break;
            }
            case KernelKind::BatchNorm:
                geo(2);
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                check_real(2);
                expect(l.real[0] > 0.0 && l.real[1] > 0.0 && l.real[1] <= 1.0, name, "has invalid settings");
                params({g[0], g[0]});
                break;
            case KernelKind::Dropout:
                geo(0);
                check_real(1);
                expect(l.real[0] >= 0.0 && l.real[0] < 1.0, name, "has an invalid rate");
                params({});
                expect(l.in == l.out && l.in > 0, name, "changes width");
                break;
            case KernelKind::Embedding:
                geo(3);
                widths(g[0], mul(g[0], g[2]));
                params({mul(g[1], g[2])});
                expect(index == 0, name, "must be the first layer");
                break;
            case KernelKind::PosEncode:
                expect(g.size() == 2 || g.size() == 3, name, "has the wrong geometry");
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                params({});
                if (g.size() == 3) expect(g[2] > 0 && g[0] % g[2] == 0 && g[1] % 4 == 0, name, "has an invalid grid width");
                break;
            case KernelKind::PosLearned:
                geo(2);
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                params({mul(g[0], g[1])});
                break;
            case KernelKind::Permute: {
                expect(g.size() == 8 && g[0] <= 1, name, "has the wrong geometry");
                widths(l.in, l.in);
                expect(l.in == l.out, name, "changes width");
                params({});
                if (g[0] == 0) {
                    expect(g[1] > 0 && g[2] > 0 && mul(g[1], g[2]) == l.in, name, "has a transpose that does not match its width");
                } else {
                    expect(g[1] > 0 && g[2] > 0 && g[3] > 0 && g[4] > 0 && g[5] > 0 && g[6] > 0 && g[7] > 0 && g[2] % g[5] == 0 &&
                               g[3] % g[6] == 0 && g[4] % g[7] == 0 && mul(g[1], mul(g[2], mul(g[3], g[4]))) == l.in,
                           name, "has patches that do not tile its input");
                }
                break;
            }
            case KernelKind::Conv2d: {
                geo(7);
                const std::size_t oh = ceil_out(g[1], g[6], g[4], g[5], name), ow = ceil_out(g[2], g[6], g[4], g[5], name);
                widths(mul(g[0], mul(g[1], g[2])), mul(g[3], mul(oh, ow)));
                params({mul(g[3], mul(g[0], mul(g[4], g[4]))), g[3]});
                break;
            }
            case KernelKind::Conv3d: {
                geo(11);
                const std::size_t ot = ceil_out(g[1], g[9], g[5], g[7], name);
                const std::size_t oh = ceil_out(g[2], g[10], g[6], g[8], name), ow = ceil_out(g[3], g[10], g[6], g[8], name);
                widths(mul(g[0], mul(g[1], mul(g[2], g[3]))), mul(g[4], mul(ot, mul(oh, ow))));
                params({mul(g[4], mul(g[0], mul(g[5], mul(g[6], g[6])))), g[4]});
                break;
            }
            case KernelKind::MaxPool2d:
            case KernelKind::AvgPool2d: {
                geo(5);
                expect(g[3] <= g[1] && g[3] <= g[2] && g[4] >= 1, name, "has a window larger than its input");
                const std::size_t oh = (g[1] - g[3]) / g[4] + 1, ow = (g[2] - g[3]) / g[4] + 1;
                widths(mul(g[0], mul(g[1], g[2])), mul(g[0], mul(oh, ow)));
                params({});
                break;
            }
            case KernelKind::SeqPool:
                geo(3);
                expect(g[2] <= 2, name, "has an unknown mode");
                widths(mul(g[0], g[1]), g[1]);
                params({});
                break;
            case KernelKind::Attention: {
                geo(4);
                expect(g[2] > 0 && g[1] % g[2] == 0 && g[3] <= 1, name, "has invalid heads");
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                const std::size_t dd = mul(g[1], g[1]);
                params({dd, g[1], dd, g[1], dd, g[1], dd, g[1]});
                break;
            }
            case KernelKind::CrossAttention: {
                geo(aig::kCrossGeoSize);
                expect(!nested, name, "cannot be used inside a fusion branch");
                expect(g[0] > 0 && g[1] > 0 && g[2] > 0 && g[1] % g[2] == 0, name, "has invalid heads");
                expect(g[3] > 0 && g[4] > 0 && g[5] <= index && g[5] <= owner.layers.size(), name, "has an invalid context");
                const std::size_t used = mul(g[3], g[4]);
                expect(owner.tap_width(g[5]) == g[7] && g[6] <= g[7] && used <= g[7] - g[6], name, "does not match its context tap");
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                const std::size_t dd = mul(g[1], g[1]), cd = mul(g[4], g[1]);
                params({dd, g[1], cd, g[1], cd, g[1], dd, g[1]});
                break;
            }
            case KernelKind::CausalAttention: {
                expect(g.size() == 6 || g.size() == 7, name, "has the wrong geometry");
                if (g.size() == 7) expect(g[6] <= g[0], name, "has a prefix longer than its sequence");
                check_real(2);
                expect(g[3] > 0 && g[2] % g[3] == 0, name, "has invalid heads");
                expect(g[5] >= 2 && g[5] % 2 == 0 && g[5] <= g[4], name, "has an invalid rotary size");
                expect(l.real[0] > 1.0 && l.real[1] > 0.0, name, "has invalid settings");
                const std::size_t adim = mul(g[2], g[4]), kvdim = mul(g[3], g[4]);
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                params({mul(g[1], adim * 2), mul(g[1], kvdim), mul(g[1], kvdim), mul(adim, g[1]), g[4], g[4]});
                break;
            }
            case KernelKind::SwiGlu: {
                geo(3);
                widths(mul(g[0], g[1]), mul(g[0], g[1]));
                const std::size_t dh = mul(g[1], g[2]);
                params({dh, dh, dh});
                break;
            }
            case KernelKind::Fusion: {
                expect(!nested && index == 0, name, "must be the first layer of the model");
                expect(!g.empty() && g[0] >= 1 && g[0] <= kMaxBranches && g.size() == 1 + 2 * g[0], name, "has the wrong geometry");
                expect(l.branches.size() == g[0] && l.labels.size() == g[0], name, "has the wrong number of branches");
                std::size_t total_in = 0, total_out = 0;
                std::vector<std::size_t> sizes;
                for (std::size_t b = 0; b < g[0]; ++b) {
                    const ModelSpec& sub = *l.branches[b];
                    expect(sub.width == g[1 + 2 * b] && sub.current_width() == g[2 + 2 * b], name, "has a branch with the wrong widths");
                    expect(!l.labels[b].empty(), name, "has an unnamed branch");
                    for (std::size_t c = 0; c < b; ++c) expect(l.labels[c] != l.labels[b], name, "has two branches with one name");
                    total_in = mul(total_in, 1) + sub.width;
                    total_out += sub.current_width();
                    for (const std::size_t s : flat_sizes(sub.layers)) sizes.push_back(s);
                }
                widths(total_in + g[0], total_out);
                expect(p == sizes && p.size() <= aig::kMaxLayerParams, name, "has the wrong parameter sizes");
                break;
            }
        }
    } catch (const SpecError&) {
        throw;
    } catch (const std::runtime_error&) {
        bad_spec("layer " + name + " has a size that is too large");
    }
}

void check_spec(const ModelSpec& spec, bool nested) {
    expect(spec.width > 0 && spec.width <= kMaxDim && spec.batch <= kMaxDim, "list", "has an invalid input width or batch");
    expect(spec.layers.size() <= kMaxModelLayers, "list", "is too long");
    std::size_t width = spec.width;
    for (std::size_t i = 0; i < spec.layers.size(); ++i) {
        check_layer(spec.layers[i], i, width, spec, nested);
        width = spec.layers[i].out;
    }
}

ModelSpec parse_spec(const Value& v, int depth) {
    if (depth > kMaxSpecDepth) bad_spec("branches are nested too deeply");
    ModelSpec spec;
    spec.width = as_size(need(v, "width"), "width");
    const Value& layers = need(v, "layers");
    if (layers.type != Value::Vec || !layers.vec_val || layers.vec_val->size() > kMaxModelLayers) bad_spec("'layers' is not a valid list");
    for (const Value& item : *layers.vec_val) {
        LayerSpec l;
        l.in = as_size(need(item, "in"), "in");
        l.out = as_size(need(item, "out"), "out");
        const std::string kind = as_text(need(item, "kind"), "kind");
        const auto label = item.dict_val->find("recompute");
        if (label != item.dict_val->end()) l.recompute = as_size(label->second, "recompute", true);
        if (kind == "dense") {
            l.kind = LayerSpec::Dense;
            const Value& act = need(item, "act");
            if (act.type != Value::Int || act.int_val < 0 || act.int_val > 3) bad_spec("a dense layer has an unknown activation");
            l.act = static_cast<aik::Act>(act.int_val);
        } else if (kind == "residual") {
            l.kind = LayerSpec::Residual;
            l.tap = as_size(need(item, "tap"), "tap", true);
        } else if (kind == "kernel") {
            l.kind = LayerSpec::Kernel;
            const std::string op = as_text(need(item, "op"), "op");
            if (!find_kernel(op, l.op)) bad_spec("it uses the layer '" + op + "', which this csyc does not know");
            if (!aig::parse_nl(as_text(need(item, "nl"), "nl"), l.nl)) bad_spec("a layer has an unknown activation");
            l.geo = as_sizes(need(item, "geo"), "geo", 64, true);
            const Value& real = need(item, "real");
            if (real.type != Value::Vec || !real.vec_val || real.vec_val->size() > 8) bad_spec("'real' is not a valid list");
            for (const Value& r : *real.vec_val) {
                if (r.type == Value::Float) l.real.push_back(r.float_val);
                else if (r.type == Value::Int) l.real.push_back(static_cast<double>(r.int_val));
                else bad_spec("'real' holds a value that is not a number");
            }
            const std::string seed = as_text(need(item, "seed"), "seed");
            char* end = nullptr;
            l.seed = std::strtoull(seed.c_str(), &end, 10);
            if (seed.empty() || *end != '\0') bad_spec("a seed is not a number");
            l.param_sizes = as_sizes(need(item, "params"), "params", aig::kMaxLayerParams, true);
            if (item.dict_val->find("branches") != item.dict_val->end()) {
                const Value& branches = need(item, "branches");
                const Value& labels = need(item, "labels");
                if (branches.type != Value::Vec || !branches.vec_val || labels.type != Value::Vec || !labels.vec_val ||
                    branches.vec_val->size() > kMaxBranches || branches.vec_val->size() != labels.vec_val->size()) {
                    bad_spec("a fusion layer has damaged branches");
                }
                for (std::size_t b = 0; b < branches.vec_val->size(); ++b) {
                    l.labels.push_back(as_text((*labels.vec_val)[b], "label"));
                    l.branches.push_back(std::make_shared<const ModelSpec>(parse_spec((*branches.vec_val)[b], depth + 1)));
                }
            }
        } else {
            bad_spec("it has a layer of kind '" + kind + "'");
        }
        spec.layers.push_back(std::move(l));
    }
    return spec;
}

void set_spec_batch(ModelSpec& spec, std::size_t batch) {
    spec.batch = batch;
    for (LayerSpec& layer : spec.layers) {
        for (auto& branch : layer.branches) {
            auto copy = std::make_shared<ModelSpec>(*branch);
            set_spec_batch(*copy, batch);
            branch = copy;
        }
    }
}

std::size_t dtype_size(const std::string& dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    return 0;
}

struct SFile {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    std::map<std::string, std::string> metadata;
    std::vector<Entry> entries;
    std::string data;

    const Entry* find(const std::string& name) const {
        for (const Entry& e : entries) {
            if (e.name == name) return &e;
        }
        return nullptr;
    }
};

SFile safetensors_read(const std::string& path, const char* op) {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(path, ec);
    if (ec) fail(op, "could not read " + path + ": " + ec.message());
    if (size < 8) fail(op, path + " is too small to be a safetensors file");
    if (size > kMaxFileBytes) fail(op, path + " is larger than " + std::to_string(kMaxFileBytes >> 30) + " GiB");
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(op, "could not read " + path);
    unsigned char prefix[8];
    in.read(reinterpret_cast<char*>(prefix), 8);
    std::uint64_t header_size = 0;
    for (int i = 0; i < 8; ++i) header_size |= static_cast<std::uint64_t>(prefix[i]) << (8 * i);
    if (header_size > kMaxHeaderBytes || header_size > size - 8) fail(op, path + " has a damaged safetensors header");
    std::string header(static_cast<std::size_t>(header_size), '\0');
    in.read(&header[0], static_cast<std::streamsize>(header_size));
    if (!in) fail(op, path + " is truncated");
    Value root;
    try {
        root = json::parse(header);
    } catch (const std::runtime_error& e) {
        fail(op, path + " has a damaged safetensors header: " + e.what());
    }
    if (root.type != Value::Dict || !root.dict_val) fail(op, path + " has a damaged safetensors header");
    SFile file;
    const std::size_t data_size = static_cast<std::size_t>(size - 8 - header_size);
    file.data.resize(data_size);
    in.read(&file.data[0], static_cast<std::streamsize>(data_size));
    if (!in) fail(op, path + " is truncated");
    for (const auto& kv : *root.dict_val) {
        if (kv.first == "__metadata__") {
            if (kv.second.type != Value::Dict || !kv.second.dict_val) fail(op, path + " has damaged metadata");
            for (const auto& m : *kv.second.dict_val) {
                if (m.second.type != Value::Str || !m.second.str_val) fail(op, path + " has metadata that is not text");
                file.metadata[m.first] = *m.second.str_val;
            }
            continue;
        }
        const Value& v = kv.second;
        if (v.type != Value::Dict || !v.dict_val) fail(op, "tensor " + kv.first + " has a damaged description");
        SFile::Entry e;
        e.name = kv.first;
        const auto dt = v.dict_val->find("dtype");
        const auto sh = v.dict_val->find("shape");
        const auto off = v.dict_val->find("data_offsets");
        if (dt == v.dict_val->end() || sh == v.dict_val->end() || off == v.dict_val->end() || dt->second.type != Value::Str ||
            sh->second.type != Value::Vec || off->second.type != Value::Vec || !sh->second.vec_val || !off->second.vec_val ||
            off->second.vec_val->size() != 2) {
            fail(op, "tensor " + kv.first + " has a damaged description");
        }
        e.dtype = *dt->second.str_val;
        try {
            for (const Value& d : *sh->second.vec_val) {
                if (d.type != Value::Int || d.int_val < 0) fail(op, "tensor " + kv.first + " has a bad shape");
                e.shape.push_back(static_cast<std::size_t>(d.int_val));
            }
            const Value& b = (*off->second.vec_val)[0];
            const Value& en = (*off->second.vec_val)[1];
            if (b.type != Value::Int || en.type != Value::Int || b.int_val < 0 || en.int_val < b.int_val ||
                static_cast<std::uint64_t>(en.int_val) > data_size) {
                fail(op, "tensor " + kv.first + " points outside the file");
            }
            e.begin = static_cast<std::size_t>(b.int_val);
            e.end = static_cast<std::size_t>(en.int_val);
            const std::size_t unit = dtype_size(e.dtype);
            if (unit == 0 || e.end - e.begin != mul(elements_of(e.shape), unit)) {
                fail(op, "tensor " + kv.first + " has a size that does not match its shape and type " + e.dtype);
            }
        } catch (const std::runtime_error& err) {
            if (std::string(err.what()).rfind("ai::", 0) == 0) throw;
            fail(op, "tensor " + kv.first + " has a shape that is too large");
        }
        file.entries.push_back(std::move(e));
    }
    return file;
}

std::vector<double> to_doubles(const SFile& file, const SFile::Entry& e, const char* op) {
    const std::size_t count = elements_of(e.shape);
    std::vector<double> out(count);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(file.data.data()) + e.begin;
    if (e.dtype == "F64") {
        std::memcpy(out.data(), src, count * 8);
    } else if (e.dtype == "F32") {
        for (std::size_t i = 0; i < count; ++i) {
            float f;
            std::memcpy(&f, src + 4 * i, 4);
            out[i] = static_cast<double>(f);
        }
    } else if (e.dtype == "F16" || e.dtype == "BF16") {
        for (std::size_t i = 0; i < count; ++i) {
            const unsigned short bits = static_cast<unsigned short>(src[2 * i] | (src[2 * i + 1] << 8));
            out[i] = static_cast<double>(e.dtype == "F16" ? llm::f16_to_float(bits) : llm::bf16_to_float(bits));
        }
    } else {
        fail(op, "tensor " + e.name + " has type " + e.dtype + ", but only F64, F32, F16, and BF16 weights can be read");
    }
    for (const double v : out) {
        if (!std::isfinite(v)) fail(op, "tensor " + e.name + " holds a value that is not finite");
    }
    return out;
}

std::vector<double> transposed(const std::vector<double>& in, std::size_t rows, std::size_t cols) {
    std::vector<double> out(in.size());
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) out[c * rows + r] = in[r * cols + c];
    }
    return out;
}

struct SaveItem {
    std::string name;
    std::string dtype;
    std::vector<std::size_t> shape;
    const std::vector<double>* values = nullptr;
    bool f64 = true;
    bool transpose = false;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

SaveItem make_item(const std::string& name, const std::vector<double>& values, std::vector<std::size_t> shape, bool f64,
                   bool transpose = false, std::size_t rows = 0, std::size_t cols = 0) {
    SaveItem item;
    item.name = name;
    item.dtype = f64 ? "F64" : "F32";
    item.shape = std::move(shape);
    item.values = &values;
    item.f64 = f64;
    item.transpose = transpose;
    item.rows = rows;
    item.cols = cols;
    return item;
}

std::size_t write_safetensors_stream(const fs::path& path, const std::vector<SaveItem>& items,
                                     const std::map<std::string, std::string>& metadata, const char* op) {
    DictMap header;
    if (!metadata.empty()) {
        DictMap meta;
        for (const auto& kv : metadata) meta[kv.first] = Value::make_str(kv.second);
        header["__metadata__"] = Value::make_dict(std::move(meta));
    }
    std::size_t offset = 0;
    for (const SaveItem& t : items) {
        const std::size_t size = t.values->size() * (t.f64 ? 8 : 4);
        DictMap entry;
        entry["dtype"] = Value::make_str(t.dtype);
        entry["shape"] = size_list(t.shape);
        entry["data_offsets"] = size_list({offset, offset + size});
        offset += size;
        header[t.name] = Value::make_dict(std::move(entry));
    }
    std::string text = json::stringify(Value::make_dict(std::move(header)), false);
    while (text.size() % 8 != 0) text.push_back(' ');
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    if (ec) fail(op, "could not create " + path.parent_path().string() + ": " + ec.message());
    const fs::path temp = path.string() + ".part";
    bool ok = true;
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) fail(op, "could not write " + path.string());
        unsigned char prefix[8];
        const std::uint64_t n = text.size();
        for (int i = 0; i < 8; ++i) prefix[i] = static_cast<unsigned char>((n >> (8 * i)) & 0xff);
        out.write(reinterpret_cast<const char*>(prefix), 8);
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        constexpr std::size_t kChunk = 1 << 16;
        std::vector<char> buffer(kChunk * 8);
        for (const SaveItem& t : items) {
            const std::vector<double>& v = *t.values;
            const std::size_t unit = t.f64 ? 8 : 4;
            for (std::size_t start = 0; start < v.size() && ok; start += kChunk) {
                const std::size_t count = std::min(kChunk, v.size() - start);
                for (std::size_t k = 0; k < count; ++k) {
                    const std::size_t at = start + k;
                    const std::size_t source = t.transpose ? (at % t.rows) * t.cols + at / t.rows : at;
                    if (t.f64) {
                        std::memcpy(&buffer[k * 8], &v[source], 8);
                    } else {
                        const float f = static_cast<float>(v[source]);
                        std::memcpy(&buffer[k * 4], &f, 4);
                    }
                }
                out.write(buffer.data(), static_cast<std::streamsize>(count * unit));
                ok = static_cast<bool>(out);
            }
            if (!ok) break;
        }
        ok = ok && static_cast<bool>(out);
    }
    if (!ok) {
        fs::remove(temp, ec);
        fail(op, "could not write " + path.string());
    }
    fs::rename(temp, path, ec);
    if (ec) {
        fs::remove(temp, ec);
        fail(op, "could not write " + path.string());
    }
    return 8 + text.size() + offset;
}

std::string layout_name(bool torch) { return torch ? "torch" : "csy"; }

std::vector<std::size_t> torch_shape(const ParamDesc& d) {
    return d.matrix ? std::vector<std::size_t>{d.shape[1], d.shape[0]} : d.shape;
}

void check_finite(const std::vector<Value>& params, const std::vector<ParamDesc>& descs, const char* op) {
    for (std::size_t i = 0; i < params.size(); ++i) {
        for (const double v : *params[i].f64_array_val) {
            if (!std::isfinite(v)) fail(op, "found a value that is not finite in " + descs[i].name + "; nothing was written");
        }
    }
}

struct SaveOptions {
    bool f64 = true;
    bool torch = false;
    std::string meta;
};

SaveOptions read_save_options(const std::vector<Value>& args, std::size_t index, const char* op) {
    SaveOptions o;
    if (args.size() <= index) return o;
    if (args[index].type != Value::Dict || !args[index].dict_val) fail(op, "expects options to be a dict");
    for (const auto& kv : *args[index].dict_val) {
        if (kv.first == "dtype") {
            if (kv.second.type != Value::Str || !kv.second.str_val || (*kv.second.str_val != "f32" && *kv.second.str_val != "f64")) {
                fail(op, "expects dtype to be 'f32' or 'f64'");
            }
            o.f64 = *kv.second.str_val == "f64";
        } else if (kv.first == "layout") {
            if (kv.second.type != Value::Str || !kv.second.str_val || (*kv.second.str_val != "csy" && *kv.second.str_val != "torch")) {
                fail(op, "expects layout to be 'csy' or 'torch'");
            }
            o.torch = *kv.second.str_val == "torch";
        } else if (kv.first == "meta") {
            if (kv.second.type != Value::Dict || !kv.second.dict_val) fail(op, "expects meta to be a dict");
            try {
                o.meta = json::stringify(kv.second, false);
            } catch (const std::runtime_error& e) {
                fail(op, std::string("could not store meta: ") + e.what());
            }
        } else {
            fail(op, "does not know the option '" + kv.first + "'");
        }
    }
    return o;
}

Value tensors_report(const std::vector<ParamDesc>& descs, bool torch) {
    std::vector<Value> out;
    for (const ParamDesc& d : descs) {
        DictMap e;
        e["name"] = Value::make_str(d.name);
        e["shape"] = size_list(torch ? torch_shape(d) : d.shape);
        e["elements"] = int_value(elements_of(d.shape));
        out.push_back(Value::make_dict(std::move(e)));
    }
    return Value::make_vec(std::move(out));
}

std::vector<std::size_t> expected_sizes(const ModelSpec& spec) { return flat_sizes(spec.layers); }

}

void register_ai_interop_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_model_save"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "model_save";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (model_or_trainer, path[, options])");
        const std::string path = require_string(args, 1, op, "path");
        const SaveOptions opt = read_save_options(args, 2, op);
        const WeightsRef ref = ai_weights_of(args, 0, op);
        const std::vector<ParamDesc> descs = describe(ref.spec);
        if (descs.size() != ref.params.size()) fail(op, "found a model whose parameters do not match its layers");
        check_finite(ref.params, descs, op);
        for (const double v : ref.state) {
            if (!std::isfinite(v)) fail(op, "found layer state that is not finite; nothing was written");
        }
        std::vector<SaveItem> tensors;
        for (std::size_t i = 0; i < descs.size(); ++i) {
            const std::vector<double>& values = *ref.params[i].f64_array_val;
            if (values.size() != elements_of(descs[i].shape)) fail(op, "found a parameter whose size does not match " + descs[i].name);
            if (opt.torch && descs[i].matrix) {
                tensors.push_back(make_item(descs[i].name, values, torch_shape(descs[i]), opt.f64, true, descs[i].shape[0], descs[i].shape[1]));
            } else {
                tensors.push_back(make_item(descs[i].name, values, descs[i].shape, opt.f64));
            }
        }
        if (!ref.state.empty()) tensors.push_back(make_item(kStateTensor, ref.state, {ref.state.size()}, true));
        std::map<std::string, std::string> metadata;
        metadata["format"] = kArtifactFormat;
        metadata["version"] = std::to_string(kArtifactVersion);
        metadata["layout"] = layout_name(opt.torch);
        metadata["dtype"] = opt.f64 ? "f64" : "f32";
        metadata["spec"] = spec_json(ref.spec, ref.shape);
        if (!opt.meta.empty()) metadata["meta"] = opt.meta;
        const std::size_t written = write_safetensors_stream(path, tensors, metadata, op);
        DictMap out;
        out["path"] = Value::make_str(path);
        out["version"] = Value::make_int(kArtifactVersion);
        out["tensors"] = int_value(tensors.size());
        out["bytes"] = int_value(written);
        out["dtype"] = Value::make_str(opt.f64 ? "f64" : "f32");
        out["layout"] = Value::make_str(layout_name(opt.torch));
        return Value::make_dict(std::move(out));
    };

    builtins["ai_model_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "model_load";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (path[, options])");
        const std::string path = require_string(args, 0, op, "path");
        std::size_t batch_override = 0;
        if (args.size() == 2) {
            if (args[1].type != Value::Dict || !args[1].dict_val) fail(op, "expects options to be a dict");
            for (const auto& kv : *args[1].dict_val) {
                if (kv.first != "batch") fail(op, "does not know the option '" + kv.first + "'");
                if (kv.second.type != Value::Int || kv.second.int_val < 1 || static_cast<std::uint64_t>(kv.second.int_val) > kMaxDim) {
                    fail(op, "expects batch to be a positive integer");
                }
                batch_override = static_cast<std::size_t>(kv.second.int_val);
            }
        }
        const SFile file = safetensors_read(path, op);
        const auto format = file.metadata.find("format");
        if (format == file.metadata.end() || format->second != kArtifactFormat) {
            fail(op, path + " is not a csy model file; use ai::model_import to load its weights into a model you built");
        }
        const auto version = file.metadata.find("version");
        int number = 0;
        if (version != file.metadata.end()) number = std::atoi(version->second.c_str());
        if (number < 1) fail(op, path + " has no valid format version");
        if (number > kArtifactVersion) {
            fail(op, path + " was written with model format version " + std::to_string(number) + ", but this csyc reads up to version " +
                         std::to_string(kArtifactVersion));
        }
        const auto spec_text = file.metadata.find("spec");
        if (spec_text == file.metadata.end()) fail(op, path + " has no architecture description");
        const auto layout = file.metadata.find("layout");
        const bool torch = layout != file.metadata.end() && layout->second == "torch";
        if (layout != file.metadata.end() && !torch && layout->second != "csy") fail(op, path + " has an unknown weight layout '" + layout->second + "'");
        auto entry = std::make_shared<ModelEntry>();
        try {
            Value root = json::parse(spec_text->second);
            entry->spec = parse_spec(root, 0);
            entry->spec.batch = as_size(need(root, "batch"), "batch", true);
            if (entry->spec.batch == 0) bad_spec("the batch size is zero");
            if (batch_override != 0) set_spec_batch(entry->spec, batch_override);
            const std::vector<std::size_t> shape = as_sizes(need(root, "shape"), "shape", 4);
            entry->shape = shape;
            check_spec(entry->spec, false);
            if (elements_of(entry->shape) != entry->spec.current_width()) bad_spec("the shape does not match the last layer");
        } catch (const SpecError& e) {
            fail(op, path + ": " + e.what());
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).rfind("ai::", 0) == 0) throw;
            fail(op, path + " has an unreadable architecture description: " + e.what());
        }
        const std::vector<ParamDesc> descs = describe(entry->spec);
        const std::vector<std::size_t> sizes = expected_sizes(entry->spec);
        if (descs.size() != sizes.size()) fail(op, path + " has an architecture description that does not match its parameters");
        std::set<std::string> used;
        for (std::size_t i = 0; i < descs.size(); ++i) {
            const ParamDesc& d = descs[i];
            const SFile::Entry* tensor = file.find(d.name);
            if (!tensor) fail(op, path + " has no tensor named " + d.name);
            const std::vector<std::size_t> want = torch ? torch_shape(d) : d.shape;
            if (tensor->shape != want) {
                fail(op, "tensor " + d.name + " has shape " + shape_text(tensor->shape) + ", the architecture needs " + shape_text(want));
            }
            std::vector<double> values = to_doubles(file, *tensor, op);
            if (torch && d.matrix) values = transposed(values, want[0], want[1]);
            Value array = Value::make_f64_array(0);
            *array.f64_array_val = std::move(values);
            entry->params.push_back(array);
            used.insert(d.name);
        }
        const SFile::Entry* state = file.find(kStateTensor);
        if (state) {
            if (state->dtype != "F64" || state->shape.size() != 1) fail(op, path + " has a damaged layer state");
            entry->state = to_doubles(file, *state, op);
        }
        const long long handle = ai_register_model(entry);
        DictMap out;
        out["model"] = Value::make_int(handle);
        std::vector<Value> params(entry->params.begin(), entry->params.end());
        out["params"] = Value::make_vec(std::move(params));
        out["version"] = Value::make_int(number);
        out["layers"] = int_value(entry->spec.layers.size());
        out["width"] = int_value(entry->spec.current_width());
        out["input_width"] = int_value(entry->spec.width);
        out["batch"] = int_value(entry->spec.batch);
        out["shape"] = size_list(entry->shape);
        out["has_state"] = Value::make_bool(!entry->state.empty());
        std::size_t total = 0;
        for (const Value& p : entry->params) total += p.f64_array_val->size();
        out["parameters"] = int_value(total);
        const auto dtype = file.metadata.find("dtype");
        out["dtype"] = Value::make_str(dtype == file.metadata.end() ? "f64" : dtype->second);
        const auto meta = file.metadata.find("meta");
        if (meta != file.metadata.end()) {
            try {
                out["meta"] = json::parse(meta->second);
            } catch (const std::runtime_error& e) {
                fail(op, path + " has damaged metadata: " + e.what());
            }
        } else {
            out["meta"] = Value::make_dict(DictMap());
        }
        return Value::make_dict(std::move(out));
    };

    builtins["ai_model_tensors"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "model_tensors";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (model_or_trainer[, layout])");
        bool torch = false;
        if (args.size() == 2) {
            const std::string layout = require_string(args, 1, op, "layout");
            if (layout != "csy" && layout != "torch") fail(op, "expects layout to be 'csy' or 'torch'");
            torch = layout == "torch";
        }
        const WeightsRef ref = ai_weights_of(args, 0, op, false);
        return tensors_report(describe(ref.spec), torch);
    };

    builtins["ai_safetensors_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "safetensors_info";
        if (args.size() != 1) fail(op, "expects (path)");
        const std::string path = require_string(args, 0, op, "path");
        const SFile file = safetensors_read(path, op);
        std::vector<Value> tensors;
        for (const SFile::Entry& e : file.entries) {
            DictMap d;
            d["name"] = Value::make_str(e.name);
            d["dtype"] = Value::make_str(e.dtype);
            d["shape"] = size_list(e.shape);
            d["bytes"] = int_value(e.end - e.begin);
            tensors.push_back(Value::make_dict(std::move(d)));
        }
        DictMap meta;
        for (const auto& kv : file.metadata) meta[kv.first] = Value::make_str(kv.second);
        DictMap out;
        out["tensors"] = Value::make_vec(std::move(tensors));
        out["metadata"] = Value::make_dict(std::move(meta));
        out["bytes"] = int_value(file.data.size());
        return Value::make_dict(std::move(out));
    };

    builtins["ai_model_import"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "model_import";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (model_or_trainer, path[, options])");
        const std::string path = require_string(args, 1, op, "path");
        bool torch = false, layout_given = false, strict = true;
        std::map<std::string, std::string> rename;
        std::string prefix;
        if (args.size() == 3) {
            if (args[2].type != Value::Dict || !args[2].dict_val) fail(op, "expects options to be a dict");
            for (const auto& kv : *args[2].dict_val) {
                if (kv.first == "layout") {
                    if (kv.second.type != Value::Str || !kv.second.str_val || (*kv.second.str_val != "csy" && *kv.second.str_val != "torch")) {
                        fail(op, "expects layout to be 'csy' or 'torch'");
                    }
                    torch = *kv.second.str_val == "torch";
                    layout_given = true;
                } else if (kv.first == "strict") {
                    if (kv.second.type != Value::Bool) fail(op, "expects strict to be true or false");
                    strict = kv.second.bool_val;
                } else if (kv.first == "prefix") {
                    if (kv.second.type != Value::Str || !kv.second.str_val) fail(op, "expects prefix to be a string");
                    prefix = *kv.second.str_val;
                } else if (kv.first == "names") {
                    if (kv.second.type != Value::Dict || !kv.second.dict_val) fail(op, "expects names to be a dict from model tensor names to file tensor names");
                    for (const auto& n : *kv.second.dict_val) {
                        if (n.second.type != Value::Str || !n.second.str_val) fail(op, "expects every entry of names to be a string");
                        rename[n.first] = *n.second.str_val;
                    }
                } else {
                    fail(op, "does not know the option '" + kv.first + "'");
                }
            }
        }
        const WeightsRef ref = ai_weights_of(args, 0, op);
        const std::vector<ParamDesc> descs = describe(ref.spec);
        if (descs.size() != ref.params.size()) fail(op, "found a model whose parameters do not match its layers");
        const SFile file = safetensors_read(path, op);
        const auto format = file.metadata.find("format");
        if (format != file.metadata.end() && format->second == kArtifactFormat) {
            const auto layout = file.metadata.find("layout");
            if (!layout_given) torch = layout != file.metadata.end() && layout->second == "torch";
            const auto spec_text = file.metadata.find("spec");
            if (spec_text != file.metadata.end() && rename.empty() && prefix.empty()) {
                ModelSpec comparable = ref.spec;
                try {
                    comparable.batch = as_size(need(json::parse(spec_text->second), "batch"), "batch", true);
                } catch (const std::runtime_error&) {
                }
                if (spec_text->second != spec_json(comparable, ref.shape)) {
                    fail(op, path + " holds a model with a different architecture; build the same layers or use ai::model_load");
                }
            }
        }
        for (const auto& n : rename) {
            bool known = false;
            for (const ParamDesc& d : descs) known = known || d.name == n.first;
            if (!known) fail(op, "names refers to '" + n.first + "', which is not a tensor of this model (see ai::model_tensors)");
        }
        std::vector<std::vector<double>> staged(descs.size());
        std::vector<char> have(descs.size(), 0);
        std::vector<Value> missing;
        std::set<std::string> used;
        for (std::size_t i = 0; i < descs.size(); ++i) {
            const ParamDesc& d = descs[i];
            const auto mapped = rename.find(d.name);
            const std::string wanted = mapped != rename.end() ? mapped->second : prefix + d.name;
            const SFile::Entry* tensor = file.find(wanted);
            if (!tensor) {
                if (strict) fail(op, path + " has no tensor named " + wanted + " (model tensor " + d.name + ")");
                missing.push_back(Value::make_str(d.name));
                continue;
            }
            const std::vector<std::size_t> want = torch ? torch_shape(d) : d.shape;
            std::vector<std::size_t> got = tensor->shape;
            if (got != want) fail(op, "tensor " + wanted + " has shape " + shape_text(got) + ", model tensor " + d.name + " needs " + shape_text(want));
            std::vector<double> values = to_doubles(file, *tensor, op);
            if (torch && d.matrix) values = transposed(values, want[0], want[1]);
            staged[i] = std::move(values);
            have[i] = 1;
            used.insert(wanted);
        }
        for (std::size_t i = 0; i < descs.size(); ++i) {
            if (have[i]) std::copy(staged[i].begin(), staged[i].end(), ref.params[i].f64_array_val->begin());
        }
        ai_weights_updated(ref, op);
        std::vector<Value> unused;
        for (const SFile::Entry& e : file.entries) {
            if (!used.count(e.name) && e.name != kStateTensor) unused.push_back(Value::make_str(e.name));
        }
        DictMap out;
        out["loaded"] = int_value(descs.size() - missing.size());
        out["missing"] = Value::make_vec(std::move(missing));
        out["unused"] = Value::make_vec(std::move(unused));
        return Value::make_dict(std::move(out));
    };
}

}
