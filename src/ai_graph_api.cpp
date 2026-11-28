#include "ai_graph.hpp"
#include "ai_graph_model.hpp"
#include "ai_layers.hpp"
#include "ai_args.hpp"
#include "ai_ops.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace csy {

namespace {

struct TrainerEntry {
    std::unique_ptr<aig::Compiled> program;
    std::vector<Value> params;
    aig::ModelSpec spec;
    aig::LossKind loss = aig::LossKind::Mse;
    aig::Reduction reduction = aig::Reduction::Mean;
    enum class OptimizerKind : std::uint64_t { Unselected = 0, AdamW = 1, SgdMomentum = 2 } optimizer_kind = OptimizerKind::Unselected;
    std::vector<std::vector<double>> adam_m;
    std::vector<std::vector<double>> adam_v;
    std::vector<std::vector<double>> momentum_velocity;
    std::vector<std::vector<double>> accumulated_grads;
    std::uint64_t accumulated_microbatches = 0;
    double accumulated_loss = 0.0;
    double momentum = 0.0;
    std::uint64_t optimizer_step = 0;
    void* cuda_context = nullptr;
    ~TrainerEntry() { ai_cuda_graph_destroy(cuda_context); }
};

struct Registry {
    std::mutex lock;
    long long next = 1;
    std::unordered_map<long long, std::shared_ptr<ModelEntry>> models;
    std::unordered_map<long long, std::shared_ptr<TrainerEntry>> trainers;
};

constexpr double kCheckpointMagic = 740112.25;
constexpr double kStateMagic = 913377.5;
constexpr double kCheckpointVersion = 1.0;
constexpr double kMomentumCheckpointVersion = 2.0;
constexpr double kAccumulationCheckpointVersion = 3.0;
constexpr std::uint64_t kMaxExactCheckpointInt = 9007199254740991ULL;

Registry& registry() {
    static Registry instance;
    return instance;
}

std::string describe(const std::vector<Value>& args, std::size_t index) {
    return index < args.size() ? args[index].type_name() : std::string("nothing");
}

long long handle_of(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    if (index >= args.size() || args[index].type != Value::Int) {
        throw std::runtime_error(std::string("ai::") + op + " expects " + what + ", got " + describe(args, index));
    }
    return args[index].int_val;
}

std::shared_ptr<ModelEntry> find_model(const std::vector<Value>& args, std::size_t index, const char* op) {
    const long long handle = handle_of(args, index, op, "a model from ai::model");
    Registry& reg = registry();
    std::lock_guard<std::mutex> guard(reg.lock);
    const auto found = reg.models.find(handle);
    if (found == reg.models.end()) {
        throw std::runtime_error(std::string("ai::") + op + " expects a model from ai::model, got " +
                                 std::to_string(handle));
    }
    return found->second;
}

std::shared_ptr<TrainerEntry> find_trainer(const std::vector<Value>& args, std::size_t index, const char* op) {
    const long long handle = handle_of(args, index, op, "a trainer from ai::compile");
    Registry& reg = registry();
    std::lock_guard<std::mutex> guard(reg.lock);
    const auto found = reg.trainers.find(handle);
    if (found == reg.trainers.end()) {
        throw std::runtime_error(std::string("ai::") + op + " expects a trainer from ai::compile, got " +
                                 std::to_string(handle));
    }
    return found->second;
}

aik::Act parse_activation(const Value& value, const char* op) {
    if (value.type == Value::Str) {
        const std::string& name = *value.str_val;
        if (name == "linear") return aik::Act::Linear;
        if (name == "relu") return aik::Act::Relu;
        if (name == "sigmoid") return aik::Act::Sigmoid;
        if (name == "tanh") return aik::Act::Tanh;
    }
    throw std::runtime_error(std::string("ai::") + op + " activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");
}

bool shares_storage(const Value& a, const Value& b) {
    return a.f64_array_val == b.f64_array_val;
}

void require_independent(const TrainerEntry& trainer, const Value& input, const Value* target, const char* op) {
    for (const Value& param : trainer.params) {
        if (shares_storage(param, input) || (target && shares_storage(param, *target))) {
            throw std::runtime_error(std::string("ai::") + op +
                                     " expects inputs, targets, and each parameter buffer to have independent storage");
        }
    }
}

bool cuda_linear_output(const aig::LayerSpec& layer) {
    if (layer.kind == aig::LayerSpec::Kernel) return layer.nl == aig::Nl::Linear;
    return layer.act == aik::Act::Linear;
}

void reject_cuda_layers(const aig::ModelSpec& spec) {
    for (const auto& layer : spec.layers) {
        if (layer.recompute != 0) {
            throw std::runtime_error("ai::compile CUDA does not support activation checkpointing; remove the recompute "
                                     "segments or train on the CPU");
        }
        if (layer.kind != aig::LayerSpec::Kernel) continue;
        if (layer.op == aig::KernelKind::BatchNorm || layer.op == aig::KernelKind::Dropout) {
            throw std::runtime_error(std::string("ai::compile CUDA does not support ") + aig::kernel_name(layer.op) +
                                     " layers yet; use layer_norm, or train on the CPU");
        }
        for (const auto& branch : layer.branches) reject_cuda_layers(*branch);
    }
}

int cuda_kind_of(aig::KernelKind op) {
    switch (op) {
        case aig::KernelKind::Embedding: return 2;
        case aig::KernelKind::RmsNorm: return 3;
        case aig::KernelKind::TokenLinear: return 4;
        case aig::KernelKind::CausalAttention: return 5;
        case aig::KernelKind::SwiGlu: return 6;
        case aig::KernelKind::Activation: return 7;
        case aig::KernelKind::LayerNorm: return 8;
        case aig::KernelKind::PosEncode: return 9;
        case aig::KernelKind::Conv2d: return 10;
        case aig::KernelKind::MaxPool2d: return 11;
        case aig::KernelKind::AvgPool2d: return 12;
        case aig::KernelKind::SeqPool: return 13;
        case aig::KernelKind::Attention: return 14;
        case aig::KernelKind::Conv3d: return 15;
        case aig::KernelKind::Fusion: return 16;
        case aig::KernelKind::Permute: return 18;
        case aig::KernelKind::PosLearned: return 19;
        case aig::KernelKind::CrossAttention: return 20;
        default: break;
    }
    throw std::runtime_error(std::string("ai::compile CUDA does not support ") + aig::kernel_name(op) + " layers");
}

void append_cuda_descs(const aig::LayerSpec& layer, std::vector<CudaLayerDesc>& descs) {
    CudaLayerDesc d;
    d.in = layer.in;
    d.out = layer.out;
    if (layer.kind == aig::LayerSpec::Residual) {
        d.kind = 1;
        d.tap = layer.tap;
        descs.push_back(d);
        return;
    }
    if (layer.kind == aig::LayerSpec::Dense) {
        d.kind = 0;
        d.activation = static_cast<int>(layer.act);
        d.param_count = 2;
        d.param_sizes[0] = layer.in * layer.out;
        d.param_sizes[1] = layer.out;
        descs.push_back(d);
        return;
    }
    d.kind = cuda_kind_of(layer.op);
    d.activation = static_cast<int>(layer.nl);
    if (layer.op == aig::KernelKind::CrossAttention) d.tap = layer.geo.size() > 5 ? layer.geo[5] : 0;
    if (layer.geo.size() > 12 || layer.real.size() > 4 || layer.param_sizes.size() > 8) {
        if (layer.op != aig::KernelKind::Fusion) throw std::runtime_error("ai::compile CUDA layer description is too large");
    }
    if (layer.op == aig::KernelKind::Fusion) {
        const std::size_t count = layer.branches.size();
        d.geo[0] = count;
        const std::size_t head = descs.size();
        descs.push_back(d);
        std::size_t in_at = 0, out_at = 0;
        for (std::size_t i = 0; i < count; ++i) {
            CudaLayerDesc branch;
            branch.kind = 17;
            branch.in = layer.geo[1 + 2 * i];
            branch.out = layer.geo[2 + 2 * i];
            branch.geo[0] = layer.branches[i]->layers.size();
            branch.geo[1] = in_at;
            branch.geo[2] = out_at;
            in_at += branch.in;
            out_at += branch.out;
            descs.push_back(branch);
            for (const aig::LayerSpec& step : layer.branches[i]->layers) {
                if (step.kind == aig::LayerSpec::Dense) {
                    CudaLayerDesc dense;
                    dense.kind = 4;
                    dense.in = step.in;
                    dense.out = step.out;
                    dense.activation = static_cast<int>(step.act);
                    dense.geo[0] = 1;
                    dense.geo[1] = step.in;
                    dense.geo[2] = step.out;
                    dense.param_count = 2;
                    dense.param_sizes[0] = step.in * step.out;
                    dense.param_sizes[1] = step.out;
                    descs.push_back(dense);
                } else {
                    append_cuda_descs(step, descs);
                }
            }
        }
        descs[head].nested = descs.size() - head - 1;
        return;
    }
    for (std::size_t i = 0; i < layer.geo.size(); ++i) d.geo[i] = layer.geo[i];
    for (std::size_t i = 0; i < layer.real.size(); ++i) d.real[i] = layer.real[i];
    d.param_count = layer.param_sizes.size();
    for (std::size_t i = 0; i < layer.param_sizes.size(); ++i) d.param_sizes[i] = layer.param_sizes[i];
    descs.push_back(d);
}

void check_inputs(const TrainerEntry& trainer, const double* input, const char* op) {
    try {
        trainer.program->check_input(input);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("ai::") + op + " " + e.what());
    }
}

void check_labels(const TrainerEntry& trainer, const double* input, const double* target, const char* op) {
    try {
        trainer.program->check_input(input);
        trainer.program->check_target(target);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("ai::") + op + " " + e.what());
    }
}

aig::Precision parse_precision(const std::string& name, const char* op) {
    if (name == "f64") return aig::Precision::F64;
    if (name == "bf16") return aig::Precision::BF16;
    if (name == "fp16") return aig::Precision::FP16;
    throw std::runtime_error(std::string("ai::") + op + " format must be \"f64\", \"bf16\", or \"fp16\"");
}

void require_cpu_trainer(const TrainerEntry& trainer, const char* op) {
    if (trainer.cuda_context) {
        throw std::runtime_error(std::string("ai::") + op + " is not available for CUDA trainers; use ai::train_step or ai::evaluate_batch");
    }
}

void ensure_adam_state(TrainerEntry& trainer) {
    if (!trainer.adam_m.empty()) return;
    trainer.adam_m.resize(trainer.params.size());
    trainer.adam_v.resize(trainer.params.size());
    for (std::size_t i = 0; i < trainer.params.size(); ++i) {
        const std::size_t size = trainer.params[i].f64_array_val->size();
        trainer.adam_m[i].assign(size, 0.0);
        trainer.adam_v[i].assign(size, 0.0);
    }
}

void ensure_momentum_state(TrainerEntry& trainer, double momentum, const char* op);

void sync_cuda_state_to_trainer(TrainerEntry& trainer, const char* op) {
    std::vector<double> state;
    std::uint64_t step = 0;
    int optimizer_kind = 0;
    double momentum = 0.0;
    std::string error;
    if (ai_cuda_graph_export(trainer.cuda_context, state, step, optimizer_kind, momentum, error) != 0)
        throw std::runtime_error(std::string("ai::") + op + " CUDA state export failed: " + error);
    if (optimizer_kind == static_cast<int>(TrainerEntry::OptimizerKind::SgdMomentum)) {
        ensure_momentum_state(trainer, momentum, op);
        trainer.adam_m.clear();
        trainer.adam_v.clear();
    } else {
        ensure_adam_state(trainer);
        trainer.momentum_velocity.clear();
        trainer.momentum = 0.0;
    }
    std::size_t offset = 0;
    for (std::size_t slot = 0; slot < trainer.params.size(); ++slot) {
        auto& weights = *trainer.params[slot].f64_array_val;
        const std::size_t size = weights.size();
        if (size > (state.size() - offset) / 3) throw std::runtime_error(std::string("ai::") + op + " CUDA state shape mismatch");
        std::copy(state.begin() + offset, state.begin() + offset + size, weights.begin()); offset += size;
        if (optimizer_kind == static_cast<int>(TrainerEntry::OptimizerKind::SgdMomentum)) {
            std::copy(state.begin() + offset, state.begin() + offset + size, trainer.momentum_velocity[slot].begin()); offset += size;
            offset += size;
        } else {
            std::copy(state.begin() + offset, state.begin() + offset + size, trainer.adam_m[slot].begin()); offset += size;
            std::copy(state.begin() + offset, state.begin() + offset + size, trainer.adam_v[slot].begin()); offset += size;
        }
    }
    if (offset != state.size()) throw std::runtime_error(std::string("ai::") + op + " CUDA state has trailing values");
    trainer.optimizer_step = step;
    trainer.optimizer_kind = static_cast<TrainerEntry::OptimizerKind>(optimizer_kind);
}

void sync_trainer_state_to_cuda(TrainerEntry& trainer, const char* op) {
    const bool momentum_optimizer = trainer.optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum;
    if (momentum_optimizer) ensure_momentum_state(trainer, trainer.momentum, op);
    else ensure_adam_state(trainer);
    std::vector<double> state;
    std::size_t total = 0;
    for (const Value& param : trainer.params) {
        const std::size_t size = param.f64_array_val->size();
        if (size > (std::vector<double>().max_size() - total) / 3)
            throw std::runtime_error(std::string("ai::") + op + " CUDA state is too large");
        total += size * 3;
    }
    state.reserve(total);
    for (std::size_t slot = 0; slot < trainer.params.size(); ++slot) {
        const auto& weights = *trainer.params[slot].f64_array_val;
        const std::size_t size = weights.size();
        state.insert(state.end(), weights.begin(), weights.end());
        if (momentum_optimizer) {
            state.insert(state.end(), trainer.momentum_velocity[slot].begin(), trainer.momentum_velocity[slot].end());
            state.insert(state.end(), size, 0.0);
        } else {
            state.insert(state.end(), trainer.adam_m[slot].begin(), trainer.adam_m[slot].end());
            state.insert(state.end(), trainer.adam_v[slot].begin(), trainer.adam_v[slot].end());
        }
    }
    std::string error;
    if (ai_cuda_graph_import(trainer.cuda_context, state, trainer.optimizer_step,
            static_cast<int>(trainer.optimizer_kind), momentum_optimizer ? trainer.momentum : 0.0, error) != 0)
        throw std::runtime_error(std::string("ai::") + op + " CUDA state import failed: " + error);
}

void ensure_momentum_state(TrainerEntry& trainer, double momentum, const char* op) {
    if (trainer.optimizer_kind != TrainerEntry::OptimizerKind::Unselected &&
        trainer.optimizer_kind != TrainerEntry::OptimizerKind::SgdMomentum) {
        throw std::runtime_error(std::string("ai::") + op + " cannot switch a trainer from AdamW to SGD momentum");
    }
    if (trainer.optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum &&
        static_cast<float>(trainer.momentum) != static_cast<float>(momentum)) {
        throw std::runtime_error(std::string("ai::") + op + " momentum must stay constant for a trainer");
    }
    if (trainer.momentum_velocity.empty()) {
        trainer.momentum_velocity.resize(trainer.params.size());
        for (std::size_t i = 0; i < trainer.params.size(); ++i) {
            trainer.momentum_velocity[i].assign(trainer.params[i].f64_array_val->size(), 0.0);
        }
    }
    trainer.momentum = momentum;
    trainer.optimizer_kind = TrainerEntry::OptimizerKind::SgdMomentum;
}

void ensure_optimizer_kind(TrainerEntry& trainer, TrainerEntry::OptimizerKind requested, const char* op) {
    if (trainer.optimizer_kind != TrainerEntry::OptimizerKind::Unselected && trainer.optimizer_kind != requested) {
        throw std::runtime_error(std::string("ai::") + op + " cannot switch optimizer kind on an active trainer");
    }
    trainer.optimizer_kind = requested;
}

double clipped_gradient_scale(const std::vector<std::vector<double>>& grads, bool enabled,
                              double max_norm, const char* op) {
    if (!enabled) return 1.0;
    double norm = 0.0;
    for (const auto& grad : grads) for (double value : grad) norm = std::hypot(norm, value);
    if (!std::isfinite(norm)) throw std::runtime_error(std::string("ai::") + op + " cannot clip non-finite gradients");
    return norm > max_norm ? max_norm / norm : 1.0;
}

std::uint64_t advance_optimizer_step(TrainerEntry& trainer, const char* op) {
    if (trainer.optimizer_step == std::numeric_limits<std::uint64_t>::max()) {
        throw std::runtime_error(std::string("ai::") + op + " counter is exhausted");
    }
    return ++trainer.optimizer_step;
}

void apply_adam_gradients(TrainerEntry& trainer, const std::vector<std::vector<double>>& grads,
                          double rate, double decay, double clip_scale, const char* op) {
    ensure_optimizer_kind(trainer, TrainerEntry::OptimizerKind::AdamW, op);
    ensure_adam_state(trainer);
    if (grads.size() != trainer.params.size() || trainer.adam_m.size() != grads.size() || trainer.adam_v.size() != grads.size()) {
        throw std::runtime_error(std::string("ai::") + op + " internal optimizer state shape mismatch");
    }
    const std::uint64_t step = advance_optimizer_step(trainer, op);
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double epsilon = 1e-8;
    const double correction1 = 1.0 - std::pow(beta1, static_cast<double>(step));
    const double correction2 = 1.0 - std::pow(beta2, static_cast<double>(step));
    for (std::size_t slot = 0; slot < grads.size(); ++slot) {
        auto& weights = *trainer.params[slot].f64_array_val;
        auto& first = trainer.adam_m[slot];
        auto& second = trainer.adam_v[slot];
        if (grads[slot].size() != weights.size() || first.size() != weights.size() || second.size() != weights.size()) {
            throw std::runtime_error(std::string("ai::") + op + " internal parameter shape mismatch");
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const double grad = grads[slot][i] * clip_scale;
            first[i] = beta1 * first[i] + (1.0 - beta1) * grad;
            second[i] = beta2 * second[i] + (1.0 - beta2) * grad * grad;
            const double update = (first[i] / correction1) / (std::sqrt(second[i] / correction2) + epsilon);
            weights[i] -= rate * (update + decay * weights[i]);
        }
    }
}

void apply_momentum_gradients(TrainerEntry& trainer, const std::vector<std::vector<double>>& grads,
                              double rate, double momentum, double decay, double clip_scale, const char* op) {
    ensure_momentum_state(trainer, momentum, op);
    if (grads.size() != trainer.params.size() || trainer.momentum_velocity.size() != grads.size()) {
        throw std::runtime_error(std::string("ai::") + op + " internal optimizer state shape mismatch");
    }
    (void)advance_optimizer_step(trainer, op);
    for (std::size_t slot = 0; slot < grads.size(); ++slot) {
        auto& weights = *trainer.params[slot].f64_array_val;
        auto& velocity = trainer.momentum_velocity[slot];
        if (grads[slot].size() != weights.size() || velocity.size() != weights.size()) {
            throw std::runtime_error(std::string("ai::") + op + " internal parameter shape mismatch");
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            velocity[i] = momentum * velocity[i] + grads[slot][i] * clip_scale;
            weights[i] -= rate * (velocity[i] + decay * weights[i]);
        }
    }
}

void clear_accumulation(TrainerEntry& trainer) {
    trainer.accumulated_grads.clear();
    trainer.accumulated_microbatches = 0;
    trainer.accumulated_loss = 0.0;
}

std::size_t checkpoint_integer(double value, const char* op, const char* field) {
    const double max_size = static_cast<double>(std::numeric_limits<std::size_t>::max());
    if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value ||
        value > static_cast<double>(kMaxExactCheckpointInt) || value > max_size) {
        throw std::runtime_error(std::string("ai::") + op + " invalid checkpoint " + field);
    }
    return static_cast<std::size_t>(value);
}

void hash_layer(const aig::LayerSpec& layer, const std::function<void(std::uint64_t)>& add) {
    add(static_cast<std::uint64_t>(layer.kind));
    add(layer.in);
    add(layer.out);
    add(static_cast<std::uint64_t>(layer.act));
    add(layer.tap);
    if (layer.kind == aig::LayerSpec::Kernel) {
        add(static_cast<std::uint64_t>(layer.op));
        add(static_cast<std::uint64_t>(layer.nl));
        add(layer.geo.size());
        for (const std::size_t value : layer.geo) add(value);
        add(layer.real.size());
        for (const double value : layer.real) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            add(bits);
        }
        add(layer.seed);
        add(layer.param_sizes.size());
        for (const std::size_t value : layer.param_sizes) add(value);
        if (!layer.branches.empty()) {
            add(layer.branches.size());
            for (const auto& branch : layer.branches) {
                add(branch->width);
                add(branch->layers.size());
                for (const aig::LayerSpec& inner : branch->layers) hash_layer(inner, add);
            }
        }
    }
}

std::uint64_t trainer_signature(const TrainerEntry& trainer) {
    std::uint64_t hash = 1469598103934665603ULL;
    const std::function<void(std::uint64_t)> add = [&hash](std::uint64_t word) {
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= static_cast<unsigned char>(word & 0xffU);
            hash *= 1099511628211ULL;
            word >>= 8;
        }
    };
    add(trainer.spec.batch);
    add(trainer.spec.width);
    add(trainer.spec.layers.size());
    add(static_cast<std::uint64_t>(trainer.loss));
    add(static_cast<std::uint64_t>(trainer.reduction));
    for (const aig::LayerSpec& layer : trainer.spec.layers) hash_layer(layer, add);
    return hash;
}

const std::vector<double>& require_batch_input(const TrainerEntry& trainer, const std::vector<Value>& args,
                                               std::size_t index, const char* op) {
    const auto& input = require_f64(args, index, op, "input");
    require_size(input, trainer.program->input_size(), op, "input");
    return input;
}

const std::vector<double>& require_batch_target(const TrainerEntry& trainer, const std::vector<Value>& args,
                                                std::size_t index, const char* op) {
    const auto& target = require_f64(args, index, op, "target");
    require_size(target, trainer.program->target_size(), op, "target");
    return target;
}

struct CanonicalBatch {
    Value input;
    Value target;
    std::size_t rows = 0;
};

const std::vector<double>& require_batch_tensor(const Value& tensor, std::size_t rows,
                                                const char* field, const char* op) {
    if (tensor.type != Value::Dict || !tensor.dict_val) {
        throw std::runtime_error(std::string("ai::") + op + " batch " + field + " must be a tensor dict");
    }
    const auto shape_it = tensor.dict_val->find("shape");
    const auto data_it = tensor.dict_val->find("data");
    const auto dtype_it = tensor.dict_val->find("dtype");
    const auto device_it = tensor.dict_val->find("device");
    if (shape_it == tensor.dict_val->end() || shape_it->second.type != Value::Vec || !shape_it->second.vec_val ||
        shape_it->second.vec_val->size() != 2 || data_it == tensor.dict_val->end() ||
        data_it->second.type != Value::F64Array || !data_it->second.f64_array_val) {
        throw std::runtime_error(std::string("ai::") + op + " batch " + field + " must be a rank-2 f64 tensor");
    }
    const auto& dims = *shape_it->second.vec_val;
    if (dims[0].type != Value::Int || dims[1].type != Value::Int || dims[0].int_val <= 0 ||
        dims[1].int_val <= 0 || static_cast<std::size_t>(dims[0].int_val) != rows ||
        static_cast<std::size_t>(dims[0].int_val) > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dims[1].int_val) ||
        data_it->second.f64_array_val->size() != static_cast<std::size_t>(dims[0].int_val) * static_cast<std::size_t>(dims[1].int_val)) {
        throw std::runtime_error(std::string("ai::") + op + " batch " + field + " shape or data does not match rows");
    }
    if (dtype_it == tensor.dict_val->end() || dtype_it->second.type != Value::Str || !dtype_it->second.str_val ||
        *dtype_it->second.str_val != "f64" || device_it == tensor.dict_val->end() || device_it->second.type != Value::Str ||
        !device_it->second.str_val || *device_it->second.str_val != "cpu") {
        throw std::runtime_error(std::string("ai::") + op + " accepts CPU f64 batch tensors only");
    }
    return *data_it->second.f64_array_val;
}

CanonicalBatch require_canonical_batch(const TrainerEntry& trainer, const std::vector<Value>& args,
                                       std::size_t index, const char* op) {
    if (index >= args.size() || args[index].type != Value::Dict || !args[index].dict_val) {
        throw std::runtime_error(std::string("ai::") + op + " expects a common batch dictionary");
    }
    const auto rows_it = args[index].dict_val->find("rows");
    const auto features_it = args[index].dict_val->find("features");
    const auto targets_it = args[index].dict_val->find("targets");
    if (rows_it == args[index].dict_val->end() || rows_it->second.type != Value::Int || rows_it->second.int_val <= 0 ||
        features_it == args[index].dict_val->end() || targets_it == args[index].dict_val->end()) {
        throw std::runtime_error(std::string("ai::") + op + " expects batch fields features, targets, and positive rows");
    }
    CanonicalBatch batch{features_it->second, targets_it->second, static_cast<std::size_t>(rows_it->second.int_val)};
    if (batch.rows != trainer.spec.batch) {
        throw std::runtime_error(std::string("ai::") + op + " batch rows " + std::to_string(batch.rows) +
                                 " do not match the trainer's fixed batch size " + std::to_string(trainer.spec.batch));
    }
    require_batch_tensor(batch.input, batch.rows, "features", op);
    require_batch_tensor(batch.target, batch.rows, "targets", op);
    return batch;
}

long long add_handle(Registry& reg) { return reg.next++; }

void add_token_metrics(DictMap& metrics, const TrainerEntry& trainer, const double* output, const double* target,
                       std::size_t rows, double loss) {
    const std::size_t positions = trainer.program->target_size();
    const std::size_t vocab = trainer.program->output_size() / positions;
    std::size_t valid = 0, correct = 0;
    for (std::size_t i = 0; i < positions; ++i) {
        if (target[i] < 0.0) continue;
        ++valid;
        const double* row = output + i * vocab;
        std::size_t best = 0;
        for (std::size_t j = 1; j < vocab; ++j) {
            if (row[j] > row[best]) best = j;
        }
        if (best == static_cast<std::size_t>(target[i])) ++correct;
    }
    const double per_token = trainer.reduction == aig::Reduction::Mean ? loss : (valid ? loss / static_cast<double>(valid) : 0.0);
    metrics["tokens"] = Value::make_int(static_cast<long long>(valid));
    metrics["correct"] = Value::make_int(static_cast<long long>(correct));
    metrics["accuracy"] = Value::make_float(valid ? static_cast<double>(correct) / static_cast<double>(valid) : 0.0);
    metrics["perplexity"] = Value::make_float(std::exp(per_token));
    (void)rows;
}

}

void register_ai_graph_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_model"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "model";
        if (args.size() != 2) throw std::runtime_error("ai::model expects (batch, input_width)");
        const std::size_t batch = require_dim(args, 0, op, "batch");
        const std::size_t width = require_dim(args, 1, op, "input_width");
        checked_product(batch, width, op);
        auto entry = std::make_shared<ModelEntry>();
        entry->spec.batch = batch;
        entry->spec.width = width;
        entry->shape = {width};
        Registry& reg = registry();
        std::lock_guard<std::mutex> guard(reg.lock);
        const long long handle = add_handle(reg);
        reg.models[handle] = entry;
        return Value::make_int(handle);
    };

    builtins["ai_dense_layer"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "dense_layer";
        if (args.size() != 5) throw std::runtime_error("ai::dense_layer expects (model, weights, bias, output_width, activation)");
        auto model = find_model(args, 0, op);
        const auto& weights = require_f64(args, 1, op, "weights");
        const auto& bias = require_f64(args, 2, op, "bias");
        const std::size_t out = require_dim(args, 3, op, "output_width");
        const aik::Act act = parse_activation(args[4], op);
        const std::size_t in = model->spec.current_width();
        require_size(weights, checked_product(in, out, op), op, "weights");
        require_size(bias, out, op, "bias");
        if (args[1].f64_array_val == args[2].f64_array_val) {
            throw std::runtime_error("ai::dense_layer expects weights and bias to have independent storage");
        }
        for (const Value& existing : model->params) {
            if (shares_storage(existing, args[1]) || shares_storage(existing, args[2])) {
                throw std::runtime_error("ai::dense_layer expects every parameter buffer in a model to have independent storage");
            }
        }
        aig::LayerSpec layer;
        layer.kind = aig::LayerSpec::Dense;
        layer.in = in;
        layer.out = out;
        layer.act = act;
        model->spec.layers.push_back(layer);
        model->params.push_back(args[1]);
        model->params.push_back(args[2]);
        model->shape = {out};
        return Value::make_int(static_cast<long long>(model->spec.layers.size()));
    };

    builtins["ai_residual"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "residual";
        if (args.size() != 2) throw std::runtime_error("ai::residual expects (model, tap)");
        auto model = find_model(args, 0, op);
        if (args[1].type != Value::Int || args[1].int_val < 0 ||
            static_cast<std::size_t>(args[1].int_val) >= model->spec.tap_count()) {
            throw std::runtime_error("ai::residual expects tap to be 0 (the input) or the number returned by an earlier layer, 0.." +
                                     std::to_string(model->spec.tap_count() - 1));
        }
        const std::size_t tap = static_cast<std::size_t>(args[1].int_val);
        const std::size_t have = model->spec.current_width();
        const std::size_t want = model->spec.tap_width(tap);
        if (have != want) {
            throw std::runtime_error("ai::residual shape mismatch: tap " + std::to_string(tap) + " has width " +
                                     std::to_string(want) + ", the current output has width " + std::to_string(have));
        }
        aig::LayerSpec layer;
        layer.kind = aig::LayerSpec::Residual;
        layer.in = have;
        layer.out = have;
        layer.tap = tap;
        model->spec.layers.push_back(layer);
        return Value::make_int(static_cast<long long>(model->spec.layers.size()));
    };

    builtins["ai_compile"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "compile";
        if ((args.size() != 3 && args.size() != 4) || args[1].type != Value::Str || args[2].type != Value::Str ||
            (args.size() == 4 && (args[3].type != Value::Str || !args[3].str_val))) {
            throw std::runtime_error("ai::compile expects (model, loss, reduction[, device])");
        }
        auto model = find_model(args, 0, op);
        const bool use_cuda = args.size() == 4 && *args[3].str_val == "cuda";
        if (args.size() == 4 && *args[3].str_val != "cuda" && *args[3].str_val != "cpu") {
            throw std::runtime_error("ai::compile device must be 'cpu' or 'cuda'");
        }
        const std::string& loss_name = *args[1].str_val;
        const std::string& reduction_name = *args[2].str_val;
        aig::LossKind loss;
        if (loss_name == "mse") loss = aig::LossKind::Mse;
        else if (loss_name == "softmax_ce") loss = aig::LossKind::SoftmaxCe;
        else if (loss_name == "token_ce") loss = aig::LossKind::TokenCe;
        else throw std::runtime_error("ai::compile loss must be 'mse', 'softmax_ce', or 'token_ce'");
        aig::Reduction reduction;
        if (reduction_name == "sum") reduction = aig::Reduction::Sum;
        else if (reduction_name == "mean") reduction = aig::Reduction::Mean;
        else throw std::runtime_error("ai::compile reduction must be 'sum' or 'mean'");
        if (model->params.empty()) {
            bool has_kernel = false;
            for (const auto& layer : model->spec.layers) has_kernel = has_kernel || layer.kind == aig::LayerSpec::Kernel;
            throw std::runtime_error(has_kernel ? "ai::compile expects a model with at least one layer that has parameters"
                                                : "ai::compile expects a model with at least one dense layer");
        }
        if (loss == aig::LossKind::SoftmaxCe && model->spec.current_width() < 2) {
            throw std::runtime_error("ai::compile with 'softmax_ce' expects the last layer to have at least 2 outputs");
        }
        if (loss == aig::LossKind::TokenCe) {
            const aig::LayerSpec& head = model->spec.layers.back();
            if (head.kind != aig::LayerSpec::Kernel || head.op != aig::KernelKind::TokenLinear || head.nl != aig::Nl::Linear ||
                head.geo.size() < 3 || head.geo[2] < 2) {
                throw std::runtime_error("ai::compile with 'token_ce' expects the model to end with a linear per-token layer of at least 2 outputs (ai::lm_head)");
            }
        }
        auto entry = std::make_shared<TrainerEntry>();
        entry->params = model->params;
        entry->spec = model->spec;
        entry->loss = loss;
        entry->reduction = reduction;
        std::vector<double*> pointers;
        for (const Value& param : entry->params) pointers.push_back(param.f64_array_val->data());
        entry->program = aig::compile(model->spec, loss, reduction, pointers, use_cuda);
        if (!model->state.empty() && !use_cuda) {
            if (entry->program->state_size() != model->state.size()) {
                throw std::runtime_error("ai::compile the model's saved layer state does not match its layers");
            }
            entry->program->import_state(model->state);
        }
        if (use_cuda) {
            reject_cuda_layers(model->spec);
            if (reduction != aig::Reduction::Mean ||
                model->spec.layers.empty() ||
                (loss == aig::LossKind::SoftmaxCe && !cuda_linear_output(model->spec.layers.back()))) {
                throw std::runtime_error("ai::compile CUDA supports mean reduction only; softmax_ce requires linear output logits");
            }
            std::vector<CudaLayerDesc> descs;
            for (const auto& layer : model->spec.layers) append_cuda_descs(layer, descs);
            std::vector<const double*> cuda_parameters;
            cuda_parameters.reserve(entry->params.size());
            for (const Value& param : entry->params) cuda_parameters.push_back(param.f64_array_val->data());
            std::string error;
            CudaEstimate plan;
            if (ai_cuda_graph_estimate(model->spec.batch, model->spec.width, descs, static_cast<int>(loss), plan, error) == 0 &&
                plan.total_bytes != 0 && plan.device_bytes > plan.free_bytes) {
                const double mib = 1024.0 * 1024.0;
                char text[256];
                std::snprintf(text, sizeof(text), "ai::compile CUDA model needs %.1f MiB of device memory at batch %zu (%.1f MiB of it for parameters), but only %.1f MiB of %.1f MiB are free; use a smaller batch or model",
                              static_cast<double>(plan.device_bytes) / mib, model->spec.batch, static_cast<double>(plan.parameter_bytes) / mib,
                              static_cast<double>(plan.free_bytes) / mib, static_cast<double>(plan.total_bytes) / mib);
                throw std::runtime_error(text);
            }
            error.clear();
            entry->cuda_context = ai_cuda_graph_create(model->spec.batch, model->spec.width, descs, static_cast<int>(loss),
                                                       cuda_parameters, error);
            if (!entry->cuda_context) throw std::runtime_error(std::string("ai::compile CUDA backend failed: ") + error);
        }
        Registry& reg = registry();
        std::lock_guard<std::mutex> guard(reg.lock);
        const long long handle = add_handle(reg);
        reg.trainers[handle] = entry;
        return Value::make_int(handle);
    };

    builtins["ai_estimate_device"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "estimate_device";
        if (args.size() != 2 || args[1].type != Value::Str || !args[1].str_val) {
            throw std::runtime_error("ai::estimate_device expects (model, loss)");
        }
        auto model = find_model(args, 0, op);
        const std::string& loss_name = *args[1].str_val;
        aig::LossKind loss;
        if (loss_name == "mse") loss = aig::LossKind::Mse;
        else if (loss_name == "softmax_ce") loss = aig::LossKind::SoftmaxCe;
        else if (loss_name == "token_ce") loss = aig::LossKind::TokenCe;
        else throw std::runtime_error("ai::estimate_device loss must be 'mse', 'softmax_ce', or 'token_ce'");
        if (model->spec.layers.empty()) throw std::runtime_error("ai::estimate_device expects a model with at least one layer");
        reject_cuda_layers(model->spec);
        std::vector<CudaLayerDesc> descs;
        for (const auto& layer : model->spec.layers) append_cuda_descs(layer, descs);
        CudaEstimate plan;
        std::string error;
        if (ai_cuda_graph_estimate(model->spec.batch, model->spec.width, descs, static_cast<int>(loss), plan, error) != 0) {
            throw std::runtime_error("ai::estimate_device " + error);
        }
        DictMap result;
        result["device_bytes"] = Value::make_int(static_cast<long long>(plan.device_bytes));
        result["parameter_bytes"] = Value::make_int(static_cast<long long>(plan.parameter_bytes));
        result["accumulation_bytes"] = Value::make_int(static_cast<long long>(plan.parameter_bytes));
        result["free_bytes"] = Value::make_int(plan.total_bytes ? static_cast<long long>(plan.free_bytes) : -1);
        result["total_bytes"] = Value::make_int(plan.total_bytes ? static_cast<long long>(plan.total_bytes) : -1);
        result["fits"] = Value::make_bool(plan.total_bytes == 0 || plan.device_bytes <= plan.free_bytes);
        return Value::make_dict(std::move(result));
    };

    builtins["ai_step"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "step";
        if (args.size() != 4) throw std::runtime_error("ai::step expects (trainer, input, target, learning_rate)");
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        if (trainer->accumulated_microbatches != 0) throw std::runtime_error("ai::step cannot run while accumulated gradients are pending");
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        const double rate = require_number(args, 3, op, "learning_rate");
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);
        return Value::make_float(trainer->program->step(input.data(), target.data(), rate, ai_run_threads()));
    };

    builtins["ai_adam_step"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "adam_step";
        if (args.size() < 4 || args.size() > 6) {
            throw std::runtime_error("ai::adam_step expects (trainer, input, target, learning_rate[, weight_decay[, max_grad_norm]])");
        }
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        if (trainer->accumulated_microbatches != 0) throw std::runtime_error("ai::adam_step cannot run while accumulated gradients are pending; call ai::apply_accumulated");
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        const double rate = require_number(args, 3, op, "learning_rate");
        const double decay = args.size() >= 5 ? require_number(args, 4, op, "weight_decay") : 0.0;
        const bool clip_enabled = args.size() == 6;
        const double max_grad_norm = clip_enabled ? require_number(args, 5, op, "max_grad_norm") : 0.0;
        if (!std::isfinite(rate) || rate <= 0.0) {
            throw std::runtime_error("ai::adam_step learning_rate must be finite and greater than zero");
        }
        if (!std::isfinite(decay) || decay < 0.0) {
            throw std::runtime_error("ai::adam_step weight_decay must be finite and non-negative");
        }
        if (clip_enabled && (!std::isfinite(max_grad_norm) || max_grad_norm <= 0.0)) {
            throw std::runtime_error("ai::adam_step max_grad_norm must be finite and greater than zero");
        }
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);

        std::vector<std::vector<double>> grads;
        const double loss = trainer->program->grads(input.data(), target.data(), ai_run_threads(), grads);
        const double clip_scale = clipped_gradient_scale(grads, clip_enabled, max_grad_norm, op);
        apply_adam_gradients(*trainer, grads, rate, decay, clip_scale, op);
        trainer->program->commit();
        return Value::make_float(loss);
    };

    builtins["ai_sgd_momentum_step"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "sgd_momentum_step";
        if (args.size() < 5 || args.size() > 7) {
            throw std::runtime_error("ai::sgd_momentum_step expects (trainer, input, target, learning_rate, momentum[, weight_decay[, max_grad_norm]])");
        }
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        if (trainer->accumulated_microbatches != 0) throw std::runtime_error("ai::sgd_momentum_step cannot run while accumulated gradients are pending; call ai::apply_accumulated");
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        const double rate = require_number(args, 3, op, "learning_rate");
        const double momentum = require_number(args, 4, op, "momentum");
        const double decay = args.size() >= 6 ? require_number(args, 5, op, "weight_decay") : 0.0;
        const bool clip_enabled = args.size() == 7;
        const double max_grad_norm = clip_enabled ? require_number(args, 6, op, "max_grad_norm") : 0.0;
        if (!std::isfinite(rate) || rate <= 0.0) throw std::runtime_error("ai::sgd_momentum_step learning_rate must be finite and positive");
        if (!std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0) {
            throw std::runtime_error("ai::sgd_momentum_step momentum must be in [0, 1)");
        }
        if (!std::isfinite(decay) || decay < 0.0) throw std::runtime_error("ai::sgd_momentum_step weight_decay must be finite and non-negative");
        if (clip_enabled && (!std::isfinite(max_grad_norm) || max_grad_norm <= 0.0)) {
            throw std::runtime_error("ai::sgd_momentum_step max_grad_norm must be finite and positive");
        }
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);
        std::vector<std::vector<double>> grads;
        const double loss = trainer->program->grads(input.data(), target.data(), ai_run_threads(), grads);
        const double clip_scale = clipped_gradient_scale(grads, clip_enabled, max_grad_norm, op);
        apply_momentum_gradients(*trainer, grads, rate, momentum, decay, clip_scale, op);
        trainer->program->commit();
        return Value::make_float(loss);
    };

    const BuiltinFn momentum_step = builtins.at("ai_sgd_momentum_step");
    builtins["ai_train_momentum_step"] = [momentum_step](VM& vm, std::vector<Value>& args) -> Value {
        constexpr const char* op = "train_momentum_step";
        if (args.size() < 4 || args.size() > 6) {
            throw std::runtime_error("ai::train_momentum_step expects (trainer, batch, learning_rate, momentum[, weight_decay[, max_grad_norm]])");
        }
        auto trainer = find_trainer(args, 0, op);
        const CanonicalBatch batch = require_canonical_batch(*trainer, args, 1, op);
        const auto& input = require_batch_tensor(batch.input, batch.rows, "features", op);
        const auto& target = require_batch_tensor(batch.target, batch.rows, "targets", op);
        require_size(input, trainer->program->input_size(), op, "input");
        require_size(target, trainer->program->target_size(), op, "target");
        if (trainer->cuda_context) {
            if (trainer->accumulated_microbatches != 0)
                throw std::runtime_error("ai::train_momentum_step cannot run while accumulated gradients are pending; call ai::apply_accumulated");
            if (trainer->optimizer_kind != TrainerEntry::OptimizerKind::Unselected &&
                trainer->optimizer_kind != TrainerEntry::OptimizerKind::SgdMomentum)
                throw std::runtime_error("ai::train_momentum_step cannot switch a CUDA trainer from AdamW to SGD momentum");
            if (trainer->optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum &&
                static_cast<float>(trainer->momentum) != static_cast<float>(require_number(args, 3, op, "momentum")))
                throw std::runtime_error("ai::train_momentum_step momentum must stay constant for a CUDA trainer");
            const Value& input_value = batch.input.dict_val->find("data")->second;
            const Value& target_value = batch.target.dict_val->find("data")->second;
            require_independent(*trainer, input_value, &target_value, op);
            check_labels(*trainer, input.data(), target.data(), op);
            const double rate = require_number(args, 2, op, "learning_rate");
            const double momentum = require_number(args, 3, op, "momentum");
            const double decay = args.size() >= 5 ? require_number(args, 4, op, "weight_decay") : 0.0;
            const bool clip_enabled = args.size() == 6;
            const double max_grad_norm = clip_enabled ? require_number(args, 5, op, "max_grad_norm") : 0.0;
            if (!std::isfinite(rate) || rate <= 0.0 || !std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0 ||
                !std::isfinite(decay) || decay < 0.0 || (clip_enabled && (!std::isfinite(max_grad_norm) || max_grad_norm <= 0.0)))
                throw std::runtime_error("ai::train_momentum_step CUDA options are invalid");
            std::string error;
            double loss = 0.0;
            std::uint64_t step = 0;
            if (ai_cuda_graph_train_step(trainer->cuda_context, input.data(), target.data(), rate, decay,
                    clip_enabled ? max_grad_norm : 0.0, static_cast<int>(TrainerEntry::OptimizerKind::SgdMomentum),
                    momentum, loss, step, error) != 0)
                throw std::runtime_error(std::string("ai::train_momentum_step CUDA backend failed: ") + error);
            if (!std::isfinite(loss) || step > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()))
                throw std::runtime_error("ai::train_momentum_step CUDA backend returned invalid result");
            trainer->optimizer_kind = TrainerEntry::OptimizerKind::SgdMomentum;
            trainer->momentum = momentum;
            trainer->optimizer_step = step;
            DictMap result;
            result["loss"] = Value::make_float(loss);
            result["step"] = Value::make_int(static_cast<long long>(step));
            result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
            return Value::make_dict(std::move(result));
        }
        std::vector<Value> flat_args{args[0], batch.input.dict_val->find("data")->second,
                                     batch.target.dict_val->find("data")->second};
        for (std::size_t i = 2; i < args.size(); ++i) flat_args.push_back(args[i]);
        const Value loss = momentum_step(vm, flat_args);
        DictMap result;
        result["loss"] = loss;
        result["step"] = Value::make_int(static_cast<long long>(trainer->optimizer_step));
        result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
        return Value::make_dict(std::move(result));
    };

    const BuiltinFn adam_step = builtins.at("ai_adam_step");
    builtins["ai_train_step"] = [adam_step](VM& vm, std::vector<Value>& args) -> Value {
        constexpr const char* op = "train_step";
        if (args.size() < 3 || args.size() > 5) {
            throw std::runtime_error("ai::train_step expects (trainer, batch, learning_rate[, weight_decay[, max_grad_norm]])");
        }
        auto trainer = find_trainer(args, 0, op);
        const CanonicalBatch batch = require_canonical_batch(*trainer, args, 1, op);
        const auto& input = require_batch_tensor(batch.input, batch.rows, "features", op);
        const auto& target = require_batch_tensor(batch.target, batch.rows, "targets", op);
        require_size(input, trainer->program->input_size(), op, "input");
        require_size(target, trainer->program->target_size(), op, "target");
        const Value& input_value = batch.input.dict_val->find("data")->second;
        const Value& target_value = batch.target.dict_val->find("data")->second;
        if (trainer->cuda_context) {
            if (trainer->accumulated_microbatches != 0)
                throw std::runtime_error("ai::train_step cannot run while accumulated gradients are pending; call ai::apply_accumulated");
            if (trainer->optimizer_kind != TrainerEntry::OptimizerKind::Unselected &&
                trainer->optimizer_kind != TrainerEntry::OptimizerKind::AdamW)
                throw std::runtime_error("ai::train_step cannot switch a CUDA trainer from SGD momentum to AdamW");
            require_independent(*trainer, input_value, &target_value, op);
            check_labels(*trainer, input.data(), target.data(), op);
            const double rate = require_number(args, 2, op, "learning_rate");
            const double decay = args.size() >= 4 ? require_number(args, 3, op, "weight_decay") : 0.0;
            const double max_grad_norm = args.size() == 5 ? require_number(args, 4, op, "max_grad_norm") : 0.0;
            if (!std::isfinite(rate) || rate <= 0.0 || !std::isfinite(decay) || decay < 0.0 ||
                !std::isfinite(max_grad_norm) || max_grad_norm < 0.0 || (args.size() == 5 && max_grad_norm == 0.0))
                throw std::runtime_error("ai::train_step CUDA learning_rate must be positive, weight_decay non-negative, and max_grad_norm positive when provided");
            std::string error;
            double loss = 0.0;
            std::uint64_t step = 0;
            if (ai_cuda_graph_train_step(trainer->cuda_context, input.data(), target.data(), rate, decay, max_grad_norm,
                    static_cast<int>(TrainerEntry::OptimizerKind::AdamW), 0.0, loss, step, error) != 0) {
                throw std::runtime_error(std::string("ai::train_step CUDA backend failed: ") + error);
            }
            if (step > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) || !std::isfinite(loss))
                throw std::runtime_error("ai::train_step CUDA backend returned invalid step or loss");
            trainer->optimizer_step = step;
            trainer->optimizer_kind = TrainerEntry::OptimizerKind::AdamW;
            DictMap result;
            result["loss"] = Value::make_float(loss);
            result["step"] = Value::make_int(static_cast<long long>(step));
            result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
            return Value::make_dict(std::move(result));
        }
        std::vector<Value> flat_args{args[0], input_value, target_value, args[2]};
        for (std::size_t i = 3; i < args.size(); ++i) flat_args.push_back(args[i]);
        (void)input;
        (void)target;
        Value loss = adam_step(vm, flat_args);
        DictMap result;
        result["loss"] = loss;
        result["step"] = Value::make_int(static_cast<long long>(trainer->optimizer_step));
        result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_evaluate_batch"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "evaluate_batch";
        if (args.size() != 2) throw std::runtime_error("ai::evaluate_batch expects (trainer, batch)");
        auto trainer = find_trainer(args, 0, op);
        const CanonicalBatch batch = require_canonical_batch(*trainer, args, 1, op);
        const auto& input = require_batch_tensor(batch.input, batch.rows, "features", op);
        const auto& target = require_batch_tensor(batch.target, batch.rows, "targets", op);
        const Value& input_value = batch.input.dict_val->find("data")->second;
        const Value& target_value = batch.target.dict_val->find("data")->second;
        require_independent(*trainer, input_value, &target_value, op);
        check_labels(*trainer, input.data(), target.data(), op);
        if (trainer->cuda_context) {
            Value predictions = Value::make_f64_array(trainer->program->output_size());
            double loss = 0.0;
            std::string error;
            if (ai_cuda_graph_evaluate(trainer->cuda_context, input.data(), target.data(),
                    predictions.f64_array_val->data(), loss, error) != 0) {
                throw std::runtime_error(std::string("ai::evaluate_batch CUDA backend failed: ") + error);
            }
            if (!std::isfinite(loss)) throw std::runtime_error("ai::evaluate_batch CUDA backend returned non-finite loss");
            DictMap metrics;
            if (trainer->loss == aig::LossKind::SoftmaxCe) {
                const std::size_t width = trainer->program->output_size() / batch.rows;
                std::size_t correct = 0;
                for (std::size_t row = 0; row < batch.rows; ++row) {
                    std::size_t predicted = 0;
                    for (std::size_t col = 1; col < width; ++col) {
                        if ((*predictions.f64_array_val)[row * width + col] >
                            (*predictions.f64_array_val)[row * width + predicted]) predicted = col;
                    }
                    if (predicted == static_cast<std::size_t>(target[row])) ++correct;
                }
                metrics["correct"] = Value::make_int(static_cast<long long>(correct));
                metrics["accuracy"] = Value::make_float(static_cast<double>(correct) / static_cast<double>(batch.rows));
            } else if (trainer->loss == aig::LossKind::TokenCe) {
                add_token_metrics(metrics, *trainer, predictions.f64_array_val->data(), target.data(), batch.rows, loss);
            } else {
                double squared_error = 0.0, absolute_error = 0.0;
                for (std::size_t i = 0; i < target.size(); ++i) {
                    const double error_value = (*predictions.f64_array_val)[i] - target[i];
                    squared_error += error_value * error_value;
                    absolute_error += std::abs(error_value);
                }
                metrics["mse"] = Value::make_float(squared_error / static_cast<double>(target.size()));
                metrics["mae"] = Value::make_float(absolute_error / static_cast<double>(target.size()));
            }
            DictMap result;
            result["loss"] = Value::make_float(loss);
            result["predictions"] = std::move(predictions);
            result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
            result["metrics"] = Value::make_dict(std::move(metrics));
            return Value::make_dict(std::move(result));
        }
        const double loss = trainer->program->loss(input.data(), target.data(), ai_run_threads());
        const double* output = trainer->program->forward(input.data(), ai_run_threads());
        Value predictions = Value::make_f64_array(trainer->program->output_size());
        std::copy(output, output + trainer->program->output_size(), predictions.f64_array_val->begin());
        DictMap metrics;
        if (trainer->loss == aig::LossKind::SoftmaxCe) {
            const std::size_t width = trainer->program->output_size() / batch.rows;
            std::size_t correct = 0;
            for (std::size_t row = 0; row < batch.rows; ++row) {
                std::size_t predicted = 0;
                for (std::size_t col = 1; col < width; ++col) {
                    if (output[row * width + col] > output[row * width + predicted]) predicted = col;
                }
                const std::size_t actual = static_cast<std::size_t>(target[row]);
                if (predicted == actual) ++correct;
            }
            metrics["correct"] = Value::make_int(static_cast<long long>(correct));
            metrics["accuracy"] = Value::make_float(static_cast<double>(correct) / static_cast<double>(batch.rows));
        } else if (trainer->loss == aig::LossKind::TokenCe) {
            add_token_metrics(metrics, *trainer, output, target.data(), batch.rows, loss);
        } else {
            double squared_error = 0.0;
            double absolute_error = 0.0;
            const std::size_t count = trainer->program->target_size();
            for (std::size_t i = 0; i < count; ++i) {
                const double error = output[i] - target[i];
                squared_error += error * error;
                absolute_error += std::abs(error);
            }
            metrics["mse"] = Value::make_float(squared_error / static_cast<double>(count));
            metrics["mae"] = Value::make_float(absolute_error / static_cast<double>(count));
        }
        DictMap result;
        result["loss"] = Value::make_float(loss);
        result["predictions"] = std::move(predictions);
        result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
        result["metrics"] = Value::make_dict(std::move(metrics));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_early_stopping_new"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "early_stopping_new";
        if (args.size() < 2 || args.size() > 3 || args[0].type != Value::Int || args[0].int_val <= 0) {
            throw std::runtime_error("ai::early_stopping_new expects (positive_patience, min_delta[, mode])");
        }
        const double min_delta = require_number(args, 1, op, "min_delta");
        if (!std::isfinite(min_delta) || min_delta < 0.0) {
            throw std::runtime_error("ai::early_stopping_new min_delta must be finite and non-negative");
        }
        std::string mode = "min";
        if (args.size() == 3) {
            if (args[2].type != Value::Str || !args[2].str_val ||
                (*args[2].str_val != "min" && *args[2].str_val != "max")) {
                throw std::runtime_error("ai::early_stopping_new mode must be 'min' or 'max'");
            }
            mode = *args[2].str_val;
        }
        DictMap state;
        state["patience"] = args[0];
        state["min_delta"] = Value::make_float(min_delta);
        state["mode"] = Value::make_str(mode);
        state["best"] = Value::make_none();
        state["bad_epochs"] = Value::make_int(0);
        state["stopped"] = Value::make_bool(false);
        return Value::make_dict(std::move(state));
    };

    builtins["ai_early_stopping_update"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "early_stopping_update";
        if (args.size() != 2 || args[0].type != Value::Dict || !args[0].dict_val) {
            throw std::runtime_error("ai::early_stopping_update expects (state, metric)");
        }
        const double metric = require_number(args, 1, op, "metric");
        if (!std::isfinite(metric)) throw std::runtime_error("ai::early_stopping_update metric must be finite");
        DictMap& state = *args[0].dict_val;
        const auto patience_it = state.find("patience");
        const auto delta_it = state.find("min_delta");
        const auto mode_it = state.find("mode");
        const auto best_it = state.find("best");
        const auto bad_it = state.find("bad_epochs");
        const auto stopped_it = state.find("stopped");
        if (patience_it == state.end() || patience_it->second.type != Value::Int || patience_it->second.int_val <= 0 ||
            delta_it == state.end() || (delta_it->second.type != Value::Float && delta_it->second.type != Value::Int) ||
            mode_it == state.end() || mode_it->second.type != Value::Str || !mode_it->second.str_val ||
            best_it == state.end() || bad_it == state.end() || bad_it->second.type != Value::Int ||
            stopped_it == state.end() || stopped_it->second.type != Value::Bool) {
            throw std::runtime_error("ai::early_stopping_update state is invalid");
        }
        const bool minimize = *mode_it->second.str_val == "min";
        if (!minimize && *mode_it->second.str_val != "max") throw std::runtime_error("ai::early_stopping_update state mode is invalid");
        const double delta = delta_it->second.type == Value::Float ? delta_it->second.float_val : static_cast<double>(delta_it->second.int_val);
        if (!std::isfinite(delta) || delta < 0.0) throw std::runtime_error("ai::early_stopping_update state min_delta is invalid");
        bool improved = best_it->second.type == Value::None;
        if (!improved) {
            if (best_it->second.type != Value::Float && best_it->second.type != Value::Int)
                throw std::runtime_error("ai::early_stopping_update state best is invalid");
            const double best = best_it->second.type == Value::Float ? best_it->second.float_val : static_cast<double>(best_it->second.int_val);
            improved = minimize ? metric < best - delta : metric > best + delta;
        }
        long long bad_epochs = 0;
        if (improved) {
            state["best"] = Value::make_float(metric);
            state["bad_epochs"] = Value::make_int(0);
        } else {
            if (bad_it->second.int_val >= std::numeric_limits<long long>::max())
                throw std::runtime_error("ai::early_stopping_update bad_epochs counter is exhausted");
            bad_epochs = bad_it->second.int_val + 1;
            state["bad_epochs"] = Value::make_int(bad_epochs);
        }
        const bool stop = stopped_it->second.bool_val || (!improved && bad_epochs >= patience_it->second.int_val);
        state["stopped"] = Value::make_bool(stop);
        DictMap decision;
        decision["improved"] = Value::make_bool(improved);
        decision["stop"] = Value::make_bool(stop);
        decision["best"] = state["best"];
        decision["bad_epochs"] = state["bad_epochs"];
        return Value::make_dict(std::move(decision));
    };

    builtins["ai_accumulate_batch"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "accumulate_batch";
        if (args.size() != 2) throw std::runtime_error("ai::accumulate_batch expects (trainer, batch)");
        auto trainer = find_trainer(args, 0, op);
        const CanonicalBatch batch = require_canonical_batch(*trainer, args, 1, op);
        const auto& input = require_batch_tensor(batch.input, batch.rows, "features", op);
        const auto& target = require_batch_tensor(batch.target, batch.rows, "targets", op);
        require_size(input, trainer->program->input_size(), op, "input");
        require_size(target, trainer->program->target_size(), op, "target");
        const Value& input_value = batch.input.dict_val->find("data")->second;
        const Value& target_value = batch.target.dict_val->find("data")->second;
        require_independent(*trainer, input_value, &target_value, op);
        check_labels(*trainer, input.data(), target.data(), op);
        if (trainer->accumulated_microbatches == std::numeric_limits<std::uint64_t>::max()) {
            throw std::runtime_error("ai::accumulate_batch microbatch counter is exhausted");
        }
        if (trainer->cuda_context) {
            std::string error;
            double loss = 0.0;
            std::uint64_t microbatches = 0;
            if (ai_cuda_graph_accumulate(trainer->cuda_context, input.data(), target.data(), loss, microbatches, error) != 0)
                throw std::runtime_error(std::string("ai::accumulate_batch CUDA backend failed: ") + error);
            if (!std::isfinite(loss) || microbatches != trainer->accumulated_microbatches + 1)
                throw std::runtime_error("ai::accumulate_batch CUDA backend returned invalid loss or count");
            trainer->accumulated_loss += loss;
            trainer->accumulated_microbatches = microbatches;
            DictMap result;
            result["loss"] = Value::make_float(loss);
            result["microbatches"] = Value::make_int(static_cast<long long>(microbatches));
            return Value::make_dict(std::move(result));
        }
        std::vector<std::vector<double>> grads;
        const double loss = trainer->program->grads(input.data(), target.data(), ai_run_threads(), grads);
        if (grads.size() != trainer->params.size()) throw std::runtime_error("ai::accumulate_batch gradient count mismatch");
        if (trainer->accumulated_grads.empty()) {
            trainer->accumulated_grads.resize(grads.size());
            for (std::size_t slot = 0; slot < grads.size(); ++slot) {
                if (grads[slot].size() != trainer->params[slot].f64_array_val->size()) {
                    throw std::runtime_error("ai::accumulate_batch gradient shape mismatch");
                }
                trainer->accumulated_grads[slot].assign(grads[slot].size(), 0.0);
            }
        }
        if (trainer->accumulated_grads.size() != grads.size()) throw std::runtime_error("ai::accumulate_batch accumulated gradient count mismatch");
        for (std::size_t slot = 0; slot < grads.size(); ++slot) {
            if (grads[slot].size() != trainer->accumulated_grads[slot].size()) {
                throw std::runtime_error("ai::accumulate_batch gradient shape mismatch");
            }
        }
        for (std::size_t slot = 0; slot < grads.size(); ++slot) {
            for (std::size_t i = 0; i < grads[slot].size(); ++i) trainer->accumulated_grads[slot][i] += grads[slot][i];
        }
        trainer->accumulated_loss += loss;
        ++trainer->accumulated_microbatches;
        trainer->program->commit();
        DictMap result;
        result["loss"] = Value::make_float(loss);
        result["microbatches"] = Value::make_int(static_cast<long long>(trainer->accumulated_microbatches));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_apply_accumulated"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "apply_accumulated";
        if (args.size() < 3 || args[1].type != Value::Str) {
            throw std::runtime_error("ai::apply_accumulated expects (trainer, optimizer, learning_rate[, options...])");
        }
        auto trainer = find_trainer(args, 0, op);
        if (trainer->accumulated_microbatches == 0 ||
            (!trainer->cuda_context && trainer->accumulated_grads.empty())) {
            throw std::runtime_error("ai::apply_accumulated has no pending microbatch gradients");
        }
        const std::string& optimizer = *args[1].str_val;
        const double rate = require_number(args, 2, op, "learning_rate");
        if (!std::isfinite(rate) || rate <= 0.0) throw std::runtime_error("ai::apply_accumulated learning_rate must be finite and positive");
        double momentum = 0.0, decay = 0.0, max_norm = 0.0;
        bool clip_enabled = false;
        if (optimizer == "adamw") {
            if (args.size() > 5) throw std::runtime_error("ai::apply_accumulated AdamW expects (trainer, \"adamw\", learning_rate[, weight_decay[, max_grad_norm]])");
            decay = args.size() >= 4 ? require_number(args, 3, op, "weight_decay") : 0.0;
            clip_enabled = args.size() == 5;
            max_norm = clip_enabled ? require_number(args, 4, op, "max_grad_norm") : 0.0;
        } else if (optimizer == "sgd_momentum") {
            if (args.size() < 4 || args.size() > 6) throw std::runtime_error("ai::apply_accumulated momentum expects (trainer, \"sgd_momentum\", learning_rate, momentum[, weight_decay[, max_grad_norm]])");
            momentum = require_number(args, 3, op, "momentum");
            decay = args.size() >= 5 ? require_number(args, 4, op, "weight_decay") : 0.0;
            clip_enabled = args.size() == 6;
            max_norm = clip_enabled ? require_number(args, 5, op, "max_grad_norm") : 0.0;
            if (!std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0) throw std::runtime_error("ai::apply_accumulated momentum must be in [0, 1)");
        } else {
            throw std::runtime_error("ai::apply_accumulated optimizer must be 'adamw' or 'sgd_momentum'");
        }
        if (!std::isfinite(decay) || decay < 0.0) throw std::runtime_error("ai::apply_accumulated weight_decay must be finite and non-negative");
        if (clip_enabled && (!std::isfinite(max_norm) || max_norm <= 0.0)) throw std::runtime_error("ai::apply_accumulated max_grad_norm must be finite and positive");
        if (trainer->cuda_context) {
            const int optimizer_code = optimizer == "adamw"
                ? static_cast<int>(TrainerEntry::OptimizerKind::AdamW)
                : static_cast<int>(TrainerEntry::OptimizerKind::SgdMomentum);
            if (trainer->optimizer_kind != TrainerEntry::OptimizerKind::Unselected &&
                trainer->optimizer_kind != static_cast<TrainerEntry::OptimizerKind>(optimizer_code))
                throw std::runtime_error("ai::apply_accumulated cannot switch a CUDA trainer optimizer");
            if (optimizer == "sgd_momentum" && trainer->optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum &&
                static_cast<float>(trainer->momentum) != static_cast<float>(momentum))
                throw std::runtime_error("ai::apply_accumulated momentum must stay constant for a CUDA trainer");
            const std::uint64_t expected_microbatches = trainer->accumulated_microbatches;
            std::string error;
            double loss = 0.0;
            std::uint64_t step = 0, microbatches = 0;
            if (ai_cuda_graph_apply_accumulated(trainer->cuda_context, rate, decay,
                    clip_enabled ? max_norm : 0.0, optimizer_code, momentum,
                    loss, step, microbatches, error) != 0)
                throw std::runtime_error(std::string("ai::apply_accumulated CUDA backend failed: ") + error);
            if (!std::isfinite(loss) || microbatches != expected_microbatches ||
                step > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()))
                throw std::runtime_error("ai::apply_accumulated CUDA backend returned invalid result");
            trainer->optimizer_step = step;
            trainer->optimizer_kind = static_cast<TrainerEntry::OptimizerKind>(optimizer_code);
            trainer->momentum = optimizer == "sgd_momentum" ? momentum : 0.0;
            clear_accumulation(*trainer);
            DictMap result;
            result["loss"] = Value::make_float(loss);
            result["step"] = Value::make_int(static_cast<long long>(step));
            result["microbatches"] = Value::make_int(static_cast<long long>(microbatches));
            return Value::make_dict(std::move(result));
        }
        const std::uint64_t microbatches = trainer->accumulated_microbatches;
        const double loss = trainer->accumulated_loss / static_cast<double>(microbatches);
        std::vector<std::vector<double>> grads = trainer->accumulated_grads;
        const double scale = 1.0 / static_cast<double>(microbatches);
        for (auto& slot : grads) for (double& value : slot) value *= scale;
        const double clip_scale = clipped_gradient_scale(grads, clip_enabled, max_norm, op);
        if (optimizer == "adamw") apply_adam_gradients(*trainer, grads, rate, decay, clip_scale, op);
        else apply_momentum_gradients(*trainer, grads, rate, momentum, decay, clip_scale, op);
        clear_accumulation(*trainer);
        DictMap result;
        result["loss"] = Value::make_float(loss);
        result["step"] = Value::make_int(static_cast<long long>(trainer->optimizer_step));
        result["microbatches"] = Value::make_int(static_cast<long long>(microbatches));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_checkpoint"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "checkpoint";
        if (args.size() != 1) throw std::runtime_error("ai::checkpoint expects (trainer)");
        auto trainer = find_trainer(args, 0, op);
        if (trainer->cuda_context) {
            sync_cuda_state_to_trainer(*trainer, op);
            if (trainer->accumulated_microbatches != 0) {
                std::vector<double> flat_gradients;
                std::uint64_t microbatches = 0;
                double accumulated_loss = 0.0;
                std::string error;
                if (ai_cuda_graph_accumulated_export(trainer->cuda_context, flat_gradients,
                        microbatches, accumulated_loss, error) != 0)
                    throw std::runtime_error(std::string("ai::checkpoint CUDA accumulated-state export failed: ") + error);
                if (microbatches != trainer->accumulated_microbatches || !std::isfinite(accumulated_loss))
                    throw std::runtime_error("ai::checkpoint CUDA accumulated-state count or loss mismatch");
                trainer->accumulated_grads.resize(trainer->params.size());
                std::size_t offset = 0;
                for (std::size_t slot = 0; slot < trainer->params.size(); ++slot) {
                    const std::size_t size = trainer->params[slot].f64_array_val->size();
                    if (size > flat_gradients.size() - offset)
                        throw std::runtime_error("ai::checkpoint CUDA accumulated-state shape mismatch");
                    trainer->accumulated_grads[slot].assign(flat_gradients.begin() + offset,
                                                            flat_gradients.begin() + offset + size);
                    offset += size;
                }
                if (offset != flat_gradients.size())
                    throw std::runtime_error("ai::checkpoint CUDA accumulated-state has trailing values");
            }
        }
        if (trainer->accumulated_microbatches > 0) {
            if (trainer->params.size() > kMaxExactCheckpointInt || trainer->optimizer_step > kMaxExactCheckpointInt ||
                trainer->accumulated_microbatches > kMaxExactCheckpointInt || !std::isfinite(trainer->accumulated_loss)) {
                throw std::runtime_error("ai::checkpoint accumulated trainer state is too large or invalid");
            }
            const std::size_t slots = trainer->params.size();
            std::size_t total = 11 + slots;
            if (trainer->accumulated_grads.size() != slots) throw std::runtime_error("ai::checkpoint accumulated gradient count mismatch");
            for (std::size_t slot = 0; slot < slots; ++slot) {
                const std::size_t size = trainer->params[slot].f64_array_val->size();
                if (size > kMaxExactCheckpointInt || size > (std::vector<double>().max_size() - total) / 4 ||
                    trainer->accumulated_grads[slot].size() != size) {
                    throw std::runtime_error("ai::checkpoint accumulated gradient shape mismatch or state too large");
                }
                total += size * 4;
            }
            Value checkpoint = Value::make_f64_array(total);
            auto& data = *checkpoint.f64_array_val;
            data[0] = kCheckpointMagic;
            data[1] = kAccumulationCheckpointVersion;
            data[2] = static_cast<double>(slots);
            data[3] = static_cast<double>(trainer->optimizer_kind);
            data[4] = static_cast<double>(trainer->optimizer_step >> 32);
            data[5] = static_cast<double>(trainer->optimizer_step & 0xffffffffULL);
            data[6] = trainer->momentum;
            data[7] = static_cast<double>(trainer->accumulated_microbatches);
            data[8] = trainer->accumulated_loss;
            const std::uint64_t signature = trainer_signature(*trainer);
            data[9] = static_cast<double>(signature >> 32);
            data[10] = static_cast<double>(signature & 0xffffffffULL);
            std::size_t sizes = 11;
            std::size_t payload = 11 + slots;
            for (std::size_t slot = 0; slot < slots; ++slot) {
                const auto& weights = *trainer->params[slot].f64_array_val;
                const std::size_t size = weights.size();
                data[sizes++] = static_cast<double>(size);
                std::copy(weights.begin(), weights.end(), data.begin() + payload);
                payload += size;
                const std::vector<double>* state1 = nullptr;
                const std::vector<double>* state2 = nullptr;
                if (trainer->optimizer_kind == TrainerEntry::OptimizerKind::AdamW) {
                    if (trainer->adam_m.size() != slots || trainer->adam_v.size() != slots ||
                        trainer->adam_m[slot].size() != size || trainer->adam_v[slot].size() != size) {
                        throw std::runtime_error("ai::checkpoint AdamW state shape mismatch");
                    }
                    state1 = &trainer->adam_m[slot];
                    state2 = &trainer->adam_v[slot];
                } else if (trainer->optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum) {
                    if (trainer->momentum_velocity.size() != slots || trainer->momentum_velocity[slot].size() != size) {
                        throw std::runtime_error("ai::checkpoint momentum state shape mismatch");
                    }
                    state1 = &trainer->momentum_velocity[slot];
                }
                if (state1) std::copy(state1->begin(), state1->end(), data.begin() + payload);
                else std::fill(data.begin() + payload, data.begin() + payload + size, 0.0);
                payload += size;
                if (state2) std::copy(state2->begin(), state2->end(), data.begin() + payload);
                else std::fill(data.begin() + payload, data.begin() + payload + size, 0.0);
                payload += size;
                std::copy(trainer->accumulated_grads[slot].begin(), trainer->accumulated_grads[slot].end(), data.begin() + payload);
                payload += size;
            }
            return checkpoint;
        }
        if (trainer->optimizer_kind == TrainerEntry::OptimizerKind::SgdMomentum) {
            if (trainer->params.size() > kMaxExactCheckpointInt ||
                trainer->optimizer_step > kMaxExactCheckpointInt ||
                !std::isfinite(trainer->momentum) || trainer->momentum < 0.0 || trainer->momentum >= 1.0) {
                throw std::runtime_error("ai::checkpoint trainer state is too large or invalid");
            }
            std::size_t total = 9 + trainer->params.size();
            for (std::size_t slot = 0; slot < trainer->params.size(); ++slot) {
                const std::size_t size = trainer->params[slot].f64_array_val->size();
                if (size > kMaxExactCheckpointInt || size > (std::vector<double>().max_size() - total) / 2 ||
                    trainer->momentum_velocity.size() != trainer->params.size() ||
                    trainer->momentum_velocity[slot].size() != size) {
                    throw std::runtime_error("ai::checkpoint SGD momentum state shape mismatch or too large");
                }
                total += size * 2;
            }
            Value checkpoint = Value::make_f64_array(total);
            auto& data = *checkpoint.f64_array_val;
            data[0] = kCheckpointMagic;
            data[1] = kMomentumCheckpointVersion;
            data[2] = static_cast<double>(trainer->params.size());
            data[3] = static_cast<double>(TrainerEntry::OptimizerKind::SgdMomentum);
            data[4] = trainer->momentum;
            data[5] = static_cast<double>(trainer->optimizer_step >> 32);
            data[6] = static_cast<double>(trainer->optimizer_step & 0xffffffffULL);
            const std::uint64_t signature = trainer_signature(*trainer);
            data[7] = static_cast<double>(signature >> 32);
            data[8] = static_cast<double>(signature & 0xffffffffULL);
            std::size_t sizes = 9;
            std::size_t payload = 9 + trainer->params.size();
            for (std::size_t slot = 0; slot < trainer->params.size(); ++slot) {
                const auto& weights = *trainer->params[slot].f64_array_val;
                data[sizes++] = static_cast<double>(weights.size());
                std::copy(weights.begin(), weights.end(), data.begin() + payload);
                payload += weights.size();
                std::copy(trainer->momentum_velocity[slot].begin(), trainer->momentum_velocity[slot].end(), data.begin() + payload);
                payload += weights.size();
            }
            return checkpoint;
        }
        ensure_adam_state(*trainer);
        if (trainer->params.size() > kMaxExactCheckpointInt ||
            trainer->optimizer_step > kMaxExactCheckpointInt) {
            throw std::runtime_error("ai::checkpoint trainer state is too large to encode");
        }

        std::size_t total = 7 + trainer->params.size();
        for (const Value& param : trainer->params) {
            const std::size_t count = param.f64_array_val->size();
            if (count > kMaxExactCheckpointInt || count > (std::vector<double>().max_size() - total) / 3) {
                throw std::runtime_error("ai::checkpoint trainer state is too large");
            }
            total += count * 3;
        }
        Value checkpoint = Value::make_f64_array(total);
        auto& data = *checkpoint.f64_array_val;
        data[0] = kCheckpointMagic;
        data[1] = kCheckpointVersion;
        data[2] = static_cast<double>(trainer->params.size());
        data[3] = static_cast<double>(trainer->optimizer_step >> 32);
        data[4] = static_cast<double>(trainer->optimizer_step & 0xffffffffULL);
        const std::uint64_t signature = trainer_signature(*trainer);
        data[5] = static_cast<double>(signature >> 32);
        data[6] = static_cast<double>(signature & 0xffffffffULL);
        std::size_t sizes = 7;
        std::size_t payload = 7 + trainer->params.size();
        for (std::size_t slot = 0; slot < trainer->params.size(); ++slot) {
            const auto& weights = *trainer->params[slot].f64_array_val;
            data[sizes++] = static_cast<double>(weights.size());
            std::copy(weights.begin(), weights.end(), data.begin() + payload);
            payload += weights.size();
            std::copy(trainer->adam_m[slot].begin(), trainer->adam_m[slot].end(), data.begin() + payload);
            payload += weights.size();
            std::copy(trainer->adam_v[slot].begin(), trainer->adam_v[slot].end(), data.begin() + payload);
            payload += weights.size();
        }
        return checkpoint;
    };

    builtins["ai_restore"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "restore";
        if (args.size() != 2 || args[1].type != Value::F64Array || !args[1].f64_array_val) {
            throw std::runtime_error("ai::restore expects (trainer, checkpoint_f64_array)");
        }
        auto trainer = find_trainer(args, 0, op);
        for (const Value& param : trainer->params) {
            if (shares_storage(param, args[1])) {
                throw std::runtime_error("ai::restore expects the checkpoint to have independent storage from model parameters");
            }
        }
        const auto& data = *args[1].f64_array_val;
        if (data.size() < 2 || data[0] != kCheckpointMagic) {
            throw std::runtime_error("ai::restore invalid checkpoint header or unsupported version");
        }
        if (data[1] == kAccumulationCheckpointVersion) {
            if (data.size() < 11) throw std::runtime_error("ai::restore truncated accumulation checkpoint header");
            const std::size_t count = checkpoint_integer(data[2], op, "parameter count");
            const std::size_t kind_value = checkpoint_integer(data[3], op, "optimizer kind");
            const std::size_t high = checkpoint_integer(data[4], op, "step high word");
            const std::size_t low = checkpoint_integer(data[5], op, "step low word");
            const double momentum = data[6];
            const std::size_t accumulation_count = checkpoint_integer(data[7], op, "accumulated microbatch count");
            const double accumulation_loss = data[8];
            const std::size_t signature_high = checkpoint_integer(data[9], op, "signature high word");
            const std::size_t signature_low = checkpoint_integer(data[10], op, "signature low word");
            const std::uint64_t signature = (static_cast<std::uint64_t>(signature_high) << 32) |
                                            static_cast<std::uint64_t>(signature_low);
            if (count != trainer->params.size() || kind_value > static_cast<std::size_t>(TrainerEntry::OptimizerKind::SgdMomentum) ||
                high > 0xffffffffULL || low > 0xffffffffULL || signature_high > 0xffffffffULL || signature_low > 0xffffffffULL ||
                !std::isfinite(momentum) || (kind_value == static_cast<std::size_t>(TrainerEntry::OptimizerKind::SgdMomentum) && (momentum < 0.0 || momentum >= 1.0)) ||
                !std::isfinite(accumulation_loss) || accumulation_count == 0 || signature != trainer_signature(*trainer)) {
                throw std::runtime_error("ai::restore accumulation checkpoint does not match the trainer");
            }
            if (count > data.size() - 11) throw std::runtime_error("ai::restore truncated accumulation parameter table");
            std::size_t total = 11 + count;
            std::vector<std::size_t> sizes(count);
            for (std::size_t slot = 0; slot < count; ++slot) {
                const std::size_t size = checkpoint_integer(data[11 + slot], op, "parameter size");
                const std::size_t expected = trainer->params[slot].f64_array_val->size();
                if (size != expected || size > (data.size() - total) / 4) {
                    throw std::runtime_error("ai::restore accumulation parameter shape mismatch or truncated data");
                }
                sizes[slot] = size;
                total += size * 4;
            }
            if (total != data.size()) throw std::runtime_error("ai::restore accumulation checkpoint has unexpected trailing data");

            std::vector<std::vector<double>> saved_weights(count), state1(count), state2(count), accumulated(count);
            std::size_t payload = 11 + count;
            for (std::size_t slot = 0; slot < count; ++slot) {
                const std::size_t size = sizes[slot];
                saved_weights[slot].assign(data.begin() + payload, data.begin() + payload + size);
                payload += size;
                state1[slot].assign(data.begin() + payload, data.begin() + payload + size);
                payload += size;
                state2[slot].assign(data.begin() + payload, data.begin() + payload + size);
                payload += size;
                accumulated[slot].assign(data.begin() + payload, data.begin() + payload + size);
                payload += size;
            }
            const auto kind = static_cast<TrainerEntry::OptimizerKind>(kind_value);
            trainer->optimizer_kind = kind;
            trainer->optimizer_step = (static_cast<std::uint64_t>(high) << 32) | static_cast<std::uint64_t>(low);
            trainer->momentum = momentum;
            trainer->accumulated_microbatches = accumulation_count;
            trainer->accumulated_loss = accumulation_loss;
            trainer->accumulated_grads = std::move(accumulated);
            trainer->adam_m.clear();
            trainer->adam_v.clear();
            trainer->momentum_velocity.clear();
            if (kind == TrainerEntry::OptimizerKind::AdamW) {
                trainer->adam_m = std::move(state1);
                trainer->adam_v = std::move(state2);
            } else if (kind == TrainerEntry::OptimizerKind::SgdMomentum) {
                trainer->momentum_velocity = std::move(state1);
            }
            for (std::size_t slot = 0; slot < count; ++slot) {
                auto& weights = *trainer->params[slot].f64_array_val;
                std::copy(saved_weights[slot].begin(), saved_weights[slot].end(), weights.begin());
            }
            if (trainer->cuda_context) {
                sync_trainer_state_to_cuda(*trainer, op);
                std::vector<double> flat_gradients;
                for (const auto& slot : trainer->accumulated_grads)
                    flat_gradients.insert(flat_gradients.end(), slot.begin(), slot.end());
                std::string error;
                if (ai_cuda_graph_accumulated_import(trainer->cuda_context, flat_gradients,
                        trainer->accumulated_microbatches, trainer->accumulated_loss, error) != 0)
                    throw std::runtime_error(std::string("ai::restore CUDA accumulated-state import failed: ") + error);
            }
            return Value::make_none();
        }
        if (data[1] == kMomentumCheckpointVersion) {
            if (data.size() < 9) throw std::runtime_error("ai::restore truncated SGD momentum checkpoint header");
            const std::size_t count = checkpoint_integer(data[2], op, "parameter count");
            const std::size_t kind = checkpoint_integer(data[3], op, "optimizer kind");
            const double momentum = data[4];
            const std::size_t high = checkpoint_integer(data[5], op, "step high word");
            const std::size_t low = checkpoint_integer(data[6], op, "step low word");
            const std::size_t signature_high = checkpoint_integer(data[7], op, "signature high word");
            const std::size_t signature_low = checkpoint_integer(data[8], op, "signature low word");
            const std::uint64_t signature = (static_cast<std::uint64_t>(signature_high) << 32) |
                                            static_cast<std::uint64_t>(signature_low);
            if (count != trainer->params.size() || kind != static_cast<std::size_t>(TrainerEntry::OptimizerKind::SgdMomentum) ||
                !std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0 || high > 0xffffffffULL ||
                low > 0xffffffffULL || signature_high > 0xffffffffULL || signature_low > 0xffffffffULL ||
                signature != trainer_signature(*trainer)) {
                throw std::runtime_error("ai::restore SGD momentum checkpoint does not match the trainer");
            }
            if (count > data.size() - 9) throw std::runtime_error("ai::restore truncated checkpoint parameter table");
            std::size_t total = 9 + count;
            for (std::size_t slot = 0; slot < count; ++slot) {
                const std::size_t size = checkpoint_integer(data[9 + slot], op, "parameter size");
                const std::size_t expected = trainer->params[slot].f64_array_val->size();
                if (size != expected || size > (data.size() - total) / 2) {
                    throw std::runtime_error("ai::restore checkpoint parameter shape mismatch or truncated data");
                }
                total += size * 2;
            }
            if (total != data.size()) throw std::runtime_error("ai::restore checkpoint has unexpected trailing data");

            trainer->momentum_velocity.resize(count);
            for (std::size_t slot = 0; slot < count; ++slot) {
                trainer->momentum_velocity[slot].resize(trainer->params[slot].f64_array_val->size());
            }
            trainer->adam_m.clear();
            trainer->adam_v.clear();
            trainer->optimizer_kind = TrainerEntry::OptimizerKind::SgdMomentum;
            trainer->momentum = momentum;
            trainer->optimizer_step = (static_cast<std::uint64_t>(high) << 32) | static_cast<std::uint64_t>(low);
            std::size_t payload = 9 + count;
            for (std::size_t slot = 0; slot < count; ++slot) {
                auto& weights = *trainer->params[slot].f64_array_val;
                const std::size_t size = weights.size();
                std::copy(data.begin() + payload, data.begin() + payload + size, weights.begin());
                payload += size;
                std::copy(data.begin() + payload, data.begin() + payload + size, trainer->momentum_velocity[slot].begin());
                payload += size;
            }
            clear_accumulation(*trainer);
            if (trainer->cuda_context) sync_trainer_state_to_cuda(*trainer, op);
            return Value::make_none();
        }
        if (data.size() < 7 || data[1] != kCheckpointVersion) {
            throw std::runtime_error("ai::restore invalid checkpoint header or unsupported version");
        }
        const std::size_t count = checkpoint_integer(data[2], op, "parameter count");
        const std::size_t high = checkpoint_integer(data[3], op, "step high word");
        const std::size_t low = checkpoint_integer(data[4], op, "step low word");
        const std::size_t signature_high = checkpoint_integer(data[5], op, "signature high word");
        const std::size_t signature_low = checkpoint_integer(data[6], op, "signature low word");
        const std::uint64_t signature = (static_cast<std::uint64_t>(signature_high) << 32) |
                                        static_cast<std::uint64_t>(signature_low);
        if (count != trainer->params.size() || high > 0xffffffffULL || low > 0xffffffffULL ||
            signature_high > 0xffffffffULL || signature_low > 0xffffffffULL ||
            signature != trainer_signature(*trainer)) {
            throw std::runtime_error("ai::restore checkpoint does not match the trainer");
        }
        if (count > (data.size() - 7)) {
            throw std::runtime_error("ai::restore truncated checkpoint parameter table");
        }
        std::size_t total = 7 + count;
        for (std::size_t slot = 0; slot < count; ++slot) {
            const std::size_t size = checkpoint_integer(data[7 + slot], op, "parameter size");
            const std::size_t expected = trainer->params[slot].f64_array_val->size();
            if (size != expected || size > (data.size() - total) / 3) {
                throw std::runtime_error("ai::restore checkpoint parameter shape mismatch or truncated data");
            }
            total += size * 3;
        }
        if (total != data.size()) throw std::runtime_error("ai::restore checkpoint has unexpected trailing data");

        ensure_adam_state(*trainer);
        trainer->optimizer_step = (static_cast<std::uint64_t>(high) << 32) | static_cast<std::uint64_t>(low);
        trainer->optimizer_kind = trainer->optimizer_step > 0 ? TrainerEntry::OptimizerKind::AdamW : TrainerEntry::OptimizerKind::Unselected;
        trainer->momentum_velocity.clear();
        trainer->momentum = 0.0;
        clear_accumulation(*trainer);
        std::size_t payload = 7 + count;
        for (std::size_t slot = 0; slot < count; ++slot) {
            auto& weights = *trainer->params[slot].f64_array_val;
            const std::size_t size = weights.size();
            std::copy(data.begin() + payload, data.begin() + payload + size, weights.begin());
            payload += size;
            std::copy(data.begin() + payload, data.begin() + payload + size, trainer->adam_m[slot].begin());
            payload += size;
            std::copy(data.begin() + payload, data.begin() + payload + size, trainer->adam_v[slot].begin());
            payload += size;
        }
        if (trainer->cuda_context) sync_trainer_state_to_cuda(*trainer, op);
        return Value::make_none();
    };

    builtins["ai_loss"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "loss";
        if (args.size() != 3) throw std::runtime_error("ai::loss expects (trainer, input, target)");
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);
        return Value::make_float(trainer->program->loss(input.data(), target.data(), ai_run_threads()));
    };

    builtins["ai_loss_train"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "loss_train";
        if (args.size() != 3) throw std::runtime_error("ai::loss_train expects (trainer, input, target)");
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);
        return Value::make_float(trainer->program->loss_train(input.data(), target.data(), ai_run_threads()));
    };

    builtins["ai_forward"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "forward";
        if (args.size() != 2) throw std::runtime_error("ai::forward expects (trainer, input)");
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        const auto& input = require_batch_input(*trainer, args, 1, op);
        require_independent(*trainer, args[1], nullptr, op);
        check_inputs(*trainer, input.data(), op);
        const double* values = trainer->program->forward(input.data(), ai_run_threads());
        Value result = Value::make_f64_array(trainer->program->output_size());
        std::copy(values, values + trainer->program->output_size(), result.f64_array_val->begin());
        return result;
    };

    builtins["ai_grads"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "grads";
        if (args.size() != 3) throw std::runtime_error("ai::grads expects (trainer, input, target)");
        auto trainer = find_trainer(args, 0, op);
        require_cpu_trainer(*trainer, op);
        const auto& input = require_batch_input(*trainer, args, 1, op);
        const auto& target = require_batch_target(*trainer, args, 2, op);
        require_independent(*trainer, args[1], &args[2], op);
        check_labels(*trainer, input.data(), target.data(), op);
        std::vector<std::vector<double>> grads;
        trainer->program->grads(input.data(), target.data(), ai_run_threads(), grads);
        std::vector<Value> items;
        for (const auto& g : grads) {
            Value item = Value::make_f64_array(g.size());
            std::copy(g.begin(), g.end(), item.f64_array_val->begin());
            items.push_back(std::move(item));
        }
        return Value::make_vec(std::move(items));
    };

    builtins["ai_round_to"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "round_to";
        if (args.size() != 2 || args[0].type != Value::F64Array || !args[0].f64_array_val ||
            args[1].type != Value::Str || !args[1].str_val) {
            throw std::runtime_error("ai::round_to expects (array, format) where format is \"f64\", \"bf16\", or \"fp16\"");
        }
        const aig::Precision format = parse_precision(*args[1].str_val, op);
        Value result = Value::make_f64_array(args[0].f64_array_val->size());
        for (std::size_t i = 0; i < args[0].f64_array_val->size(); ++i) {
            (*result.f64_array_val)[i] = aig::round_value(format, (*args[0].f64_array_val)[i]);
        }
        return result;
    };

    builtins["ai_precision"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "precision";
        if (args.size() < 2 || args.size() > 3 || args[1].type != Value::Str || !args[1].str_val) {
            throw std::runtime_error("ai::precision expects (trainer, format[, options]) where format is \"f64\", \"bf16\", or \"fp16\"");
        }
        auto trainer = find_trainer(args, 0, op);
        if (trainer->cuda_context) {
            throw std::runtime_error("ai::precision is only available for CPU trainers; CUDA trainers compute in single precision");
        }
        if (trainer->accumulated_microbatches != 0) {
            throw std::runtime_error("ai::precision cannot change while accumulated gradients are pending; call ai::apply_accumulated");
        }
        const aig::Precision format = parse_precision(*args[1].str_val, op);
        aig::PrecisionOptions options;
        if (args.size() == 3) {
            if (args[2].type != Value::Dict || !args[2].dict_val) {
                throw std::runtime_error("ai::precision options must be a dictionary");
            }
            for (const auto& entry : *args[2].dict_val) {
                const Value& v = entry.second;
                if (entry.first == "loss_scale") {
                    const double scale = v.type == Value::Int ? static_cast<double>(v.int_val) : v.float_val;
                    if ((v.type != Value::Int && v.type != Value::Float) || !std::isfinite(scale) || scale < 1.0 || scale > 16777216.0) {
                        throw std::runtime_error("ai::precision loss_scale must be a number from 1 to 16777216");
                    }
                    options.loss_scale = scale;
                } else if (entry.first == "dynamic") {
                    if (v.type != Value::Bool) throw std::runtime_error("ai::precision dynamic must be true or false");
                    options.dynamic = v.bool_val ? 1 : 0;
                } else if (entry.first == "growth_interval") {
                    if (v.type != Value::Int || v.int_val < 1) {
                        throw std::runtime_error("ai::precision growth_interval must be a positive integer");
                    }
                    options.growth_interval = static_cast<std::size_t>(v.int_val);
                } else {
                    throw std::runtime_error("ai::precision does not know the option '" + entry.first + "'");
                }
            }
        }
        trainer->program->set_precision(format, options);
        return Value::make_str(*args[1].str_val);
    };

    builtins["ai_precision_info"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::precision_info expects (trainer)");
        auto trainer = find_trainer(args, 0, "precision_info");
        const aig::PrecisionInfo info = trainer->program->precision_info();
        DictMap result;
        result["format"] = Value::make_str(info.format == aig::Precision::BF16 ? "bf16" : info.format == aig::Precision::FP16 ? "fp16" : "f64");
        result["loss_scale"] = Value::make_float(info.loss_scale);
        result["dynamic"] = Value::make_bool(info.dynamic);
        result["overflow_retries"] = Value::make_int(static_cast<long long>(info.overflow_retries));
        result["skipped_steps"] = Value::make_int(static_cast<long long>(info.skipped_steps));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_plan"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::plan expects (trainer)");
        auto trainer = find_trainer(args, 0, "plan");
        const aig::PlanInfo info = trainer->program->info();
        std::vector<Value> items;
        items.push_back(Value::make_int(static_cast<long long>(info.nodes)));
        items.push_back(Value::make_int(static_cast<long long>(info.steps)));
        items.push_back(Value::make_int(static_cast<long long>(info.buffers)));
        items.push_back(Value::make_int(static_cast<long long>(info.arena_bytes)));
        items.push_back(Value::make_int(static_cast<long long>(info.separate_bytes)));
        return Value::make_vec(std::move(items));
    };

    builtins["ai_trainer_info"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::trainer_info expects (trainer)");
        auto trainer = find_trainer(args, 0, "trainer_info");
        DictMap result;
        if (trainer->cuda_context) {
            std::string device, error;
            std::uint64_t bytes = 0, steps = 0;
            if (ai_cuda_graph_info(trainer->cuda_context, device, bytes, steps, error) != 0)
                throw std::runtime_error("ai::trainer_info CUDA backend failed: " + error);
            if (bytes > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) ||
                steps > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()))
                throw std::runtime_error("ai::trainer_info metadata exceeds the CSy integer range");
            result["backend"] = Value::make_str("cuda");
            result["device"] = Value::make_str(device);
            result["device_bytes"] = Value::make_int(static_cast<long long>(bytes));
            result["step"] = Value::make_int(static_cast<long long>(steps));
        } else {
            result["backend"] = Value::make_str("cpu");
            result["device"] = Value::make_str("cpu");
            result["device_bytes"] = Value::make_int(0);
            result["step"] = Value::make_int(static_cast<long long>(trainer->optimizer_step));
        }
        return Value::make_dict(std::move(result));
    };

    const BuiltinFn base_checkpoint = builtins.at("ai_checkpoint");
    builtins["ai_checkpoint"] = [base_checkpoint](VM& vm, std::vector<Value>& args) -> Value {
        Value checkpoint = base_checkpoint(vm, args);
        auto trainer = find_trainer(args, 0, "checkpoint");
        if (trainer->program->state_size() == 0) return checkpoint;
        std::vector<double> state;
        trainer->program->export_state(state);
        auto& data = *checkpoint.f64_array_val;
        data.insert(data.end(), state.begin(), state.end());
        data.push_back(static_cast<double>(state.size()));
        data.push_back(kStateMagic);
        return checkpoint;
    };

    const BuiltinFn base_restore = builtins.at("ai_restore");
    builtins["ai_restore"] = [base_restore](VM& vm, std::vector<Value>& args) -> Value {
        if (args.size() != 2 || args[1].type != Value::F64Array || !args[1].f64_array_val) return base_restore(vm, args);
        auto trainer = find_trainer(args, 0, "restore");
        const std::size_t expected = trainer->program->state_size();
        if (expected == 0) return base_restore(vm, args);
        const auto& data = *args[1].f64_array_val;
        if (data.size() < expected + 2 || data.back() != kStateMagic ||
            data[data.size() - 2] != static_cast<double>(expected)) {
            throw std::runtime_error("ai::restore checkpoint does not carry the layer state this model needs");
        }
        const std::vector<double> state(data.end() - 2 - static_cast<std::ptrdiff_t>(expected), data.end() - 2);
        std::vector<double> before;
        trainer->program->export_state(before);
        Value body = Value::make_f64_array(data.size() - 2 - expected);
        std::copy(data.begin(), data.end() - 2 - static_cast<std::ptrdiff_t>(expected), body.f64_array_val->begin());
        trainer->program->import_state(state);
        try {
            std::vector<Value> inner{args[0], body};
            return base_restore(vm, inner);
        } catch (...) {
            trainer->program->import_state(before);
            throw;
        }
    };

    builtins["ai_release"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1 || args[0].type != Value::Int) {
            throw std::runtime_error("ai::release expects a model or trainer handle");
        }
        Registry& reg = registry();
        std::lock_guard<std::mutex> guard(reg.lock);
        const long long handle = args[0].int_val;
        if (reg.models.erase(handle) == 0 && reg.trainers.erase(handle) == 0) {
            throw std::runtime_error("ai::release expects a model or trainer handle, got " + std::to_string(handle));
        }
        return Value::make_none();
    };
}

std::shared_ptr<ModelEntry> ai_find_model(const std::vector<Value>& args, std::size_t index, const char* op) {
    return find_model(args, index, op);
}

long long ai_register_model(std::shared_ptr<ModelEntry> entry) {
    Registry& reg = registry();
    std::lock_guard<std::mutex> guard(reg.lock);
    const long long handle = add_handle(reg);
    reg.models[handle] = std::move(entry);
    return handle;
}

WeightsRef ai_weights_of(const std::vector<Value>& args, std::size_t index, const char* op, bool sync) {
    const long long handle = handle_of(args, index, op, "a model or trainer handle");
    std::shared_ptr<TrainerEntry> trainer;
    std::shared_ptr<ModelEntry> model;
    {
        Registry& reg = registry();
        std::lock_guard<std::mutex> guard(reg.lock);
        const auto t = reg.trainers.find(handle);
        if (t != reg.trainers.end()) trainer = t->second;
        else {
            const auto m = reg.models.find(handle);
            if (m != reg.models.end()) model = m->second;
        }
    }
    WeightsRef ref;
    ref.handle = handle;
    if (trainer) {
        if (sync && trainer->cuda_context) sync_cuda_state_to_trainer(*trainer, op);
        ref.spec = trainer->spec;
        ref.params = trainer->params;
        ref.shape = {trainer->spec.current_width()};
        if (trainer->program->state_size() > 0) trainer->program->export_state(ref.state);
        ref.trainer = true;
        return ref;
    }
    if (!model) {
        throw std::runtime_error(std::string("ai::") + op + " expects a model or trainer handle, got " + std::to_string(handle));
    }
    ref.spec = model->spec;
    ref.params = model->params;
    ref.shape = model->shape;
    ref.state = model->state;
    return ref;
}

void ai_weights_updated(const WeightsRef& ref, const char* op) {
    if (!ref.trainer) return;
    std::shared_ptr<TrainerEntry> trainer;
    {
        Registry& reg = registry();
        std::lock_guard<std::mutex> guard(reg.lock);
        const auto t = reg.trainers.find(ref.handle);
        if (t != reg.trainers.end()) trainer = t->second;
    }
    if (trainer && trainer->cuda_context) sync_trainer_state_to_cuda(*trainer, op);
}

}
