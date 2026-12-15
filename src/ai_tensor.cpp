#include "ai_tensor.hpp"

#include "ai_gemm.hpp"
#include "ai_ops.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace csy {
namespace {

std::atomic<long long> next_tensor_id{1};

std::vector<std::size_t> parse_shape(const Value& value, const char* op) {
    if (value.type != Value::Vec || !value.vec_val || value.vec_val->empty()) {
        throw std::runtime_error(std::string("ai::") + op + " expects shape to be a non-empty vector of positive integers");
    }
    std::vector<std::size_t> shape;
    shape.reserve(value.vec_val->size());
    std::size_t count = 1;
    for (const Value& dim_value : *value.vec_val) {
        if (dim_value.type != Value::Int || dim_value.int_val <= 0) {
            throw std::runtime_error(std::string("ai::") + op + " expects every shape dimension to be a positive integer");
        }
        const auto dim = static_cast<unsigned long long>(dim_value.int_val);
        if (dim > std::numeric_limits<std::size_t>::max() ||
            count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim)) {
            throw std::runtime_error(std::string("ai::") + op + " shape is too large");
        }
        count *= static_cast<std::size_t>(dim);
        shape.push_back(static_cast<std::size_t>(dim));
    }
    return shape;
}

std::size_t shape_size(const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (std::size_t dim : shape) {
        if (dim != 0 && count > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::runtime_error("tensor shape is too large");
        }
        count *= dim;
    }
    return count;
}

Value shape_value(const std::vector<std::size_t>& shape) {
    std::vector<Value> dimensions;
    dimensions.reserve(shape.size());
    for (std::size_t dim : shape) dimensions.push_back(Value::make_int(static_cast<long long>(dim)));
    return Value::make_vec(std::move(dimensions));
}

Value make_tensor(Value data, const std::vector<std::size_t>& shape,
                  bool requires_grad = false, const char* op = "leaf",
                  std::vector<Value> parents = {}, std::vector<Value> saved = {}) {
    DictMap fields;
    fields["data"] = std::move(data);
    fields["shape"] = shape_value(shape);
    fields["dtype"] = Value::make_str("f64");
    fields["device"] = Value::make_str("cpu");
    fields["requires_grad"] = Value::make_bool(requires_grad);
    fields["_id"] = Value::make_int(next_tensor_id.fetch_add(1, std::memory_order_relaxed));
    fields["_op"] = Value::make_str(op);
    fields["_parents"] = Value::make_vec(std::move(parents));
    if (!saved.empty()) fields["_saved"] = Value::make_vec(std::move(saved));
    return Value::make_dict(std::move(fields));
}

const Value& tensor_data(const Value& tensor, const char* op) {
    if (tensor.type != Value::Dict || !tensor.dict_val) {
        throw std::runtime_error(std::string("ai::") + op + " expects a tensor dict from ai::tensor");
    }
    const auto found = tensor.dict_val->find("data");
    if (found == tensor.dict_val->end() || found->second.type != Value::F64Array || !found->second.f64_array_val) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with invalid data; expected f64_array storage");
    }
    return found->second;
}

std::vector<std::size_t> tensor_shape(const Value& tensor, const char* op) {
    if (tensor.type != Value::Dict || !tensor.dict_val) {
        throw std::runtime_error(std::string("ai::") + op + " expects a tensor dict from ai::tensor");
    }
    const auto found = tensor.dict_val->find("shape");
    if (found == tensor.dict_val->end()) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with no shape");
    }
    const auto dtype = tensor.dict_val->find("dtype");
    if (dtype == tensor.dict_val->end() || dtype->second.type != Value::Str ||
        !dtype->second.str_val || *dtype->second.str_val != "f64") {
        throw std::runtime_error(std::string("ai::") + op + " supports only f64 tensors");
    }
    const auto device = tensor.dict_val->find("device");
    if (device == tensor.dict_val->end() || device->second.type != Value::Str ||
        !device->second.str_val || *device->second.str_val != "cpu") {
        throw std::runtime_error(std::string("ai::") + op + " supports only cpu tensors");
    }
    std::vector<std::size_t> shape = parse_shape(found->second, op);
    const Value& data = tensor_data(tensor, op);
    if (shape_size(shape) != data.f64_array_val->size()) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor whose shape does not match its data size");
    }
    return shape;
}

const Value& tensor_field(const Value& tensor, const char* key, const char* op) {
    if (tensor.type != Value::Dict || !tensor.dict_val) {
        throw std::runtime_error(std::string("ai::") + op + " expects a tensor dict from ai::tensor");
    }
    const auto found = tensor.dict_val->find(key);
    if (found == tensor.dict_val->end()) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with no " + key);
    }
    return found->second;
}

long long tensor_id(const Value& tensor, const char* op) {
    const Value& id = tensor_field(tensor, "_id", op);
    if (id.type != Value::Int || id.int_val <= 0) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with an invalid identity");
    }
    return id.int_val;
}

bool tensor_requires_grad(const Value& tensor, const char* op) {
    const Value& flag = tensor_field(tensor, "requires_grad", op);
    if (flag.type != Value::Bool) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with an invalid requires_grad flag");
    }
    return flag.bool_val;
}

std::string tensor_op(const Value& tensor, const char* op) {
    const Value& value = tensor_field(tensor, "_op", op);
    if (value.type != Value::Str || !value.str_val) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with invalid operation metadata");
    }
    return *value.str_val;
}

const std::vector<Value>& tensor_parents(const Value& tensor, const char* op) {
    const Value& value = tensor_field(tensor, "_parents", op);
    if (value.type != Value::Vec || !value.vec_val) {
        throw std::runtime_error(std::string("ai::") + op + " got a tensor with invalid parent metadata");
    }
    return *value.vec_val;
}

Value save_operand(const std::vector<double>& data) {
    Value saved = Value::make_f64_array(0);
    *saved.f64_array_val = data;
    return saved;
}

const std::vector<double>& saved_operand(const Value& node, size_t index, size_t size, const char* op) {
    const Value& saved = tensor_field(node, "_saved", op);
    if (saved.type == Value::Vec && index < saved.vec_val->size()) {
        const Value& operand = (*saved.vec_val)[index];
        if (operand.type == Value::F64Array && operand.f64_array_val->size() == size)
            return *operand.f64_array_val;
    }
    throw std::runtime_error(std::string("ai::") + op + " got a tensor with invalid saved operands");
}

Value tensor_from_data_shape(const Value& data, const Value& shape_arg, const char* op,
                             bool requires_grad = false) {
    if (data.type != Value::F64Array || !data.f64_array_val) {
        throw std::runtime_error(std::string("ai::") + op + " expects data to be an f64_array");
    }
    const auto shape = parse_shape(shape_arg, op);
    if (shape_size(shape) != data.f64_array_val->size()) {
        throw std::runtime_error(std::string("ai::") + op + " shape has " +
            std::to_string(shape_size(shape)) + " elements, but data has " +
            std::to_string(data.f64_array_val->size()));
    }
    return make_tensor(data, shape, requires_grad);
}

struct BroadcastPlan {
    std::vector<std::size_t> shape;
    std::vector<std::size_t> a_strides;
    std::vector<std::size_t> b_strides;
};

std::vector<std::size_t> broadcast_strides(const std::vector<std::size_t>& shape,
                                           std::size_t rank) {
    std::vector<std::size_t> strides(rank);
    const std::size_t lead = rank - shape.size();
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[lead + i] = shape[i] == 1 ? 0 : stride;
        stride *= shape[i];
    }
    return strides;
}

BroadcastPlan broadcast_plan(const std::vector<std::size_t>& a,
                             const std::vector<std::size_t>& b, const char* op) {
    BroadcastPlan plan;
    const std::size_t rank = std::max(a.size(), b.size());
    plan.shape.resize(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        const std::size_t ai = d < rank - a.size() ? 1 : a[d - (rank - a.size())];
        const std::size_t bi = d < rank - b.size() ? 1 : b[d - (rank - b.size())];
        if (ai != bi && ai != 1 && bi != 1) {
            throw std::runtime_error(std::string("ai::") + op + " cannot broadcast shapes " +
                Value::make_vec({shape_value(a), shape_value(b)}).to_display());
        }
        plan.shape[d] = std::max(ai, bi);
    }
    (void)shape_size(plan.shape); // Validate the broadcasted element count before allocation.
    plan.a_strides = broadcast_strides(a, rank);
    plan.b_strides = broadcast_strides(b, rank);
    return plan;
}

template <class Visit>
void for_each_broadcast_offset(const BroadcastPlan& plan, std::size_t count, Visit&& visit) {
    std::vector<std::size_t> coordinate(plan.shape.size());
    std::size_t a = 0, b = 0;
    for (std::size_t i = 0; i < count; ++i) {
        visit(i, a, b);
        for (std::size_t d = coordinate.size(); d-- > 0;) {
            a += plan.a_strides[d];
            b += plan.b_strides[d];
            if (++coordinate[d] < plan.shape[d]) break;
            a -= plan.shape[d] * plan.a_strides[d];
            b -= plan.shape[d] * plan.b_strides[d];
            coordinate[d] = 0;
        }
    }
}

Value elementwise_tensor(const Value& a, const Value& b, const char* op) {
    const auto a_shape = tensor_shape(a, op);
    const auto b_shape = tensor_shape(b, op);
    const BroadcastPlan plan = broadcast_plan(a_shape, b_shape, op);
    const auto& a_data = *tensor_data(a, op).f64_array_val;
    const auto& b_data = *tensor_data(b, op).f64_array_val;
    const std::size_t count = shape_size(plan.shape);
    Value result = Value::make_f64_array(count);
    const bool mul = std::string(op) == "tensor_mul";
    auto& output = *result.f64_array_val;
    if (a_shape == b_shape) {
        if (mul) std::transform(a_data.begin(), a_data.end(), b_data.begin(), output.begin(), std::multiplies<double>{});
        else std::transform(a_data.begin(), a_data.end(), b_data.begin(), output.begin(), std::plus<double>{});
    } else {
        for_each_broadcast_offset(plan, count, [&](std::size_t i, std::size_t ai, std::size_t bi) {
            output[i] = mul ? a_data[ai] * b_data[bi] : a_data[ai] + b_data[bi];
        });
    }
    const bool track = tensor_requires_grad(a, op) || tensor_requires_grad(b, op);
    std::vector<Value> saved;
    if (track && mul) {
        saved.push_back(save_operand(a_data));
        saved.push_back(&a_data == &b_data ? saved.front() : save_operand(b_data));
    }
    return make_tensor(std::move(result), plan.shape, track,
        track ? op : "leaf", track ? std::vector<Value>{a, b} : std::vector<Value>{}, std::move(saved));
}

void add_gradient(std::unordered_map<long long, std::vector<double>>& grads,
                  const Value& target, const std::vector<double>& contribution, const char* op) {
    const long long id = tensor_id(target, op);
    const std::size_t count = shape_size(tensor_shape(target, op));
    if (contribution.size() != count) {
        throw std::runtime_error(std::string("ai::") + op + " internal gradient shape mismatch");
    }
    auto& destination = grads[id];
    if (destination.empty()) destination.assign(count, 0.0);
    for (std::size_t i = 0; i < count; ++i) destination[i] += contribution[i];
}

void collect_graph(const Value& tensor, std::set<long long>& visiting,
                   std::set<long long>& visited, std::vector<Value>& order, const char* op) {
    const long long id = tensor_id(tensor, op);
    if (visited.count(id)) return;
    if (!visiting.insert(id).second) {
        throw std::runtime_error(std::string("ai::") + op + " found a cycle in tensor graph metadata");
    }
    for (const Value& parent : tensor_parents(tensor, op)) {
        tensor_shape(parent, op);
        collect_graph(parent, visiting, visited, order, op);
    }
    visiting.erase(id);
    visited.insert(id);
    order.push_back(tensor);
}

std::vector<Value> gradients_for(const Value& output, const std::vector<Value>& targets,
                                 const char* op) {
    const auto output_shape = tensor_shape(output, op);
    if (shape_size(output_shape) != 1) {
        throw std::runtime_error(std::string("ai::") + op + " expects a one-element loss tensor");
    }
    if (!tensor_requires_grad(output, op)) {
        throw std::runtime_error(std::string("ai::") + op + " loss does not depend on any trainable tensor");
    }

    std::set<long long> visiting, visited;
    std::vector<Value> order;
    collect_graph(output, visiting, visited, order, op);
    std::unordered_map<long long, std::vector<double>> grads;
    grads[tensor_id(output, op)] = {1.0};

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const Value& node = *it;
        const long long id = tensor_id(node, op);
        auto grad_it = grads.find(id);
        if (grad_it == grads.end()) continue;
        if (!tensor_requires_grad(node, op)) continue;
        const std::string kind = tensor_op(node, op);
        if (kind == "leaf") continue;
        const auto& parents = tensor_parents(node, op);
        const auto out_shape = tensor_shape(node, op);
        const auto& upstream = grad_it->second;

        if (kind == "tensor_add" || kind == "tensor_mul") {
            if (parents.size() != 2) throw std::runtime_error(std::string("ai::") + op + " found invalid binary operation metadata");
            const auto a_shape = tensor_shape(parents[0], op);
            const auto b_shape = tensor_shape(parents[1], op);
            const BroadcastPlan plan = broadcast_plan(a_shape, b_shape, op);
            const size_t a_size = shape_size(a_shape), b_size = shape_size(b_shape);
            const auto* a_data = kind == "tensor_mul" ? &saved_operand(node, 0, a_size, op) : nullptr;
            const auto* b_data = kind == "tensor_mul" ? &saved_operand(node, 1, b_size, op) : nullptr;
            std::vector<double> da(a_size, 0.0), db(b_size, 0.0);
            const auto accumulate = [&](std::size_t i, std::size_t ai, std::size_t bi) {
                da[ai] += b_data ? upstream[i] * (*b_data)[bi] : upstream[i];
                db[bi] += a_data ? upstream[i] * (*a_data)[ai] : upstream[i];
            };
            if (a_shape == b_shape) {
                for (std::size_t i = 0; i < upstream.size(); ++i) accumulate(i, i, i);
            } else for_each_broadcast_offset(plan, upstream.size(), accumulate);
            if (tensor_requires_grad(parents[0], op)) add_gradient(grads, parents[0], da, op);
            if (tensor_requires_grad(parents[1], op)) add_gradient(grads, parents[1], db, op);
        } else if (kind == "tensor_sum") {
            if (parents.size() != 1 || upstream.size() != 1) throw std::runtime_error(std::string("ai::") + op + " found invalid sum metadata");
            if (tensor_requires_grad(parents[0], op)) {
                std::vector<double> dx(shape_size(tensor_shape(parents[0], op)), upstream[0]);
                add_gradient(grads, parents[0], dx, op);
            }
        } else if (kind == "tensor_relu") {
            if (parents.size() != 1) throw std::runtime_error(std::string("ai::") + op + " found invalid relu metadata");
            if (tensor_requires_grad(parents[0], op)) {
                const auto& input = saved_operand(node, 0, upstream.size(), op);
                std::vector<double> dx(upstream.size());
                for (std::size_t i = 0; i < dx.size(); ++i) dx[i] = input[i] > 0.0 ? upstream[i] : 0.0;
                add_gradient(grads, parents[0], dx, op);
            }
        } else if (kind == "tensor_reshape") {
            if (parents.size() != 1) throw std::runtime_error(std::string("ai::") + op + " found invalid reshape metadata");
            if (tensor_requires_grad(parents[0], op)) add_gradient(grads, parents[0], upstream, op);
        } else if (kind == "tensor_transpose") {
            if (parents.size() != 1) throw std::runtime_error(std::string("ai::") + op + " found invalid transpose metadata");
            if (tensor_requires_grad(parents[0], op)) {
                const auto parent_shape = tensor_shape(parents[0], op);
                std::vector<double> dx(upstream.size());
                for (std::size_t row = 0; row < parent_shape[0]; ++row)
                    for (std::size_t col = 0; col < parent_shape[1]; ++col)
                        dx[row * parent_shape[1] + col] = upstream[col * parent_shape[0] + row];
                add_gradient(grads, parents[0], dx, op);
            }
        } else if (kind == "tensor_matmul") {
            if (parents.size() != 2) throw std::runtime_error(std::string("ai::") + op + " found invalid matmul metadata");
            const auto a_shape = tensor_shape(parents[0], op);
            const auto b_shape = tensor_shape(parents[1], op);
            if (a_shape.size() != 2 || b_shape.size() != 2 || out_shape.size() != 2) {
                throw std::runtime_error(std::string("ai::") + op + " found invalid matmul shapes");
            }
            const std::size_t m = a_shape[0], k = a_shape[1], n = b_shape[1];
            if (tensor_requires_grad(parents[0], op)) {
                const auto& b_data = saved_operand(node, 1, k * n, op);
                std::vector<double> da(m * k, 0.0);
                aik::gemm(m, k, n, upstream.data(), static_cast<std::ptrdiff_t>(n), 1,
                          b_data.data(), 1, static_cast<std::ptrdiff_t>(n), da.data(),
                          static_cast<std::ptrdiff_t>(k), false, ai_run_threads());
                add_gradient(grads, parents[0], da, op);
            }
            if (tensor_requires_grad(parents[1], op)) {
                const auto& a_data = saved_operand(node, 0, m * k, op);
                std::vector<double> db(k * n, 0.0);
                aik::gemm(k, n, m, a_data.data(), 1, static_cast<std::ptrdiff_t>(k),
                          upstream.data(), static_cast<std::ptrdiff_t>(n), 1, db.data(),
                          static_cast<std::ptrdiff_t>(n), false, ai_run_threads());
                add_gradient(grads, parents[1], db, op);
            }
        } else {
            throw std::runtime_error(std::string("ai::") + op + " cannot differentiate operation '" + kind + "'");
        }
    }

    std::vector<Value> result;
    result.reserve(targets.size());
    for (const Value& target : targets) {
        const auto target_shape = tensor_shape(target, op);
        if (!tensor_requires_grad(target, op)) {
            throw std::runtime_error(std::string("ai::") + op + " expects every requested tensor to have requires_grad=true");
        }
        if (tensor_op(target, op) != "leaf") {
            throw std::runtime_error(std::string("ai::") + op + " expects requested tensors to be trainable leaves");
        }
        const auto found = grads.find(tensor_id(target, op));
        Value data = Value::make_f64_array(shape_size(target_shape));
        if (found != grads.end()) *data.f64_array_val = found->second;
        result.push_back(make_tensor(std::move(data), target_shape));
    }
    return result;
}

} // namespace

Value ai_make_tensor(Value data, const std::vector<std::size_t>& shape, bool requires_grad) {
    if (data.type != Value::F64Array || !data.f64_array_val || shape.empty() || shape_size(shape) != data.f64_array_val->size()) {
        throw std::runtime_error("ai::tensor got invalid data or shape for tensor construction");
    }
    return make_tensor(std::move(data), shape, requires_grad);
}

void register_ai_tensor_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();
    builtins["ai_tensor"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 ||
            (args.size() == 3 && args[2].type != Value::Bool)) {
            throw std::runtime_error("ai::tensor expects (f64_array_data, shape[, requires_grad_bool])");
        }
        return tensor_from_data_shape(args[0], args[1], "tensor", args.size() == 3 && args[2].bool_val);
    };

    builtins["ai_tensor_reshape"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::tensor_reshape expects (tensor, shape)");
        const Value& data = tensor_data(args[0], "tensor_reshape");
        const auto old_shape = tensor_shape(args[0], "tensor_reshape");
        const auto new_shape = parse_shape(args[1], "tensor_reshape");
        if (shape_size(old_shape) != shape_size(new_shape)) {
            throw std::runtime_error("ai::tensor_reshape shape changes the number of elements");
        }
        const bool track = tensor_requires_grad(args[0], "tensor_reshape");
        return make_tensor(data, new_shape, track,
            track ? "tensor_reshape" : "leaf", track ? std::vector<Value>{args[0]} : std::vector<Value>{});
    };

    builtins["ai_tensor_transpose"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::tensor_transpose expects (rank_2_tensor)");
        const auto shape = tensor_shape(args[0], "tensor_transpose");
        if (shape.size() != 2) throw std::runtime_error("ai::tensor_transpose expects a rank-2 tensor");
        const auto& input = *tensor_data(args[0], "tensor_transpose").f64_array_val;
        const std::size_t rows = shape[0], cols = shape[1];
        Value result = Value::make_f64_array(input.size());
        auto& output = *result.f64_array_val;
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                output[col * rows + row] = input[row * cols + col];
            }
        }
        const bool track = tensor_requires_grad(args[0], "tensor_transpose");
        return make_tensor(std::move(result), {cols, rows}, track,
            track ? "tensor_transpose" : "leaf", track ? std::vector<Value>{args[0]} : std::vector<Value>{});
    };

    builtins["ai_tensor_matmul"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::tensor_matmul expects (rank_2_tensor, rank_2_tensor)");
        const auto a_shape = tensor_shape(args[0], "tensor_matmul");
        const auto b_shape = tensor_shape(args[1], "tensor_matmul");
        if (a_shape.size() != 2 || b_shape.size() != 2) {
            throw std::runtime_error("ai::tensor_matmul expects both tensors to have rank 2");
        }
        const std::size_t rows = a_shape[0], inner = a_shape[1], cols = b_shape[1];
        if (inner != b_shape[0]) {
            throw std::runtime_error("ai::tensor_matmul shape mismatch: left inner dimension " +
                std::to_string(inner) + " does not match right row count " + std::to_string(b_shape[0]));
        }
        if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
            throw std::runtime_error("ai::tensor_matmul output shape is too large");
        }
        const auto& a = *tensor_data(args[0], "tensor_matmul").f64_array_val;
        const auto& b = *tensor_data(args[1], "tensor_matmul").f64_array_val;
        Value result = Value::make_f64_array(rows * cols);
        aik::gemm(rows, cols, inner, a.data(), static_cast<std::ptrdiff_t>(inner), 1,
                  b.data(), static_cast<std::ptrdiff_t>(cols), 1, result.f64_array_val->data(),
                  static_cast<std::ptrdiff_t>(cols), false, ai_run_threads());
        const bool grad_a = tensor_requires_grad(args[0], "tensor_matmul");
        const bool grad_b = tensor_requires_grad(args[1], "tensor_matmul");
        const bool track = grad_a || grad_b;
        std::vector<Value> saved;
        if (track) {
            saved.push_back(grad_b ? save_operand(a) : Value{});
            saved.push_back(grad_a ? (&a == &b && grad_b ? saved.front() : save_operand(b)) : Value{});
        }
        return make_tensor(std::move(result), {rows, cols}, track,
            track ? "tensor_matmul" : "leaf", track ? std::vector<Value>{args[0], args[1]} : std::vector<Value>{}, std::move(saved));
    };

    builtins["ai_tensor_add"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::tensor_add expects (tensor, tensor)");
        return elementwise_tensor(args[0], args[1], "tensor_add");
    };

    builtins["ai_tensor_mul"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::tensor_mul expects (tensor, tensor)");
        return elementwise_tensor(args[0], args[1], "tensor_mul");
    };

    builtins["ai_tensor_relu"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::tensor_relu expects (tensor)");
        const auto shape = tensor_shape(args[0], "tensor_relu");
        const auto& input = *tensor_data(args[0], "tensor_relu").f64_array_val;
        Value result = Value::make_f64_array(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            (*result.f64_array_val)[i] = input[i] > 0.0 ? input[i] : 0.0;
        }
        const bool track = tensor_requires_grad(args[0], "tensor_relu");
        return make_tensor(std::move(result), shape, track,
            track ? "tensor_relu" : "leaf", track ? std::vector<Value>{args[0]} : std::vector<Value>{},
            track ? std::vector<Value>{save_operand(input)} : std::vector<Value>{});
    };

    builtins["ai_tensor_sum"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::tensor_sum expects (tensor)");
        tensor_shape(args[0], "tensor_sum");
        const auto& input = *tensor_data(args[0], "tensor_sum").f64_array_val;
        double sum = 0.0;
        for (double value : input) sum += value;
        Value result = Value::make_f64_array(1);
        (*result.f64_array_val)[0] = sum;
        const bool track = tensor_requires_grad(args[0], "tensor_sum");
        return make_tensor(std::move(result), {1}, track,
            track ? "tensor_sum" : "leaf", track ? std::vector<Value>{args[0]} : std::vector<Value>{});
    };

    builtins["ai_tensor_grads"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2 || args[1].type != Value::Vec || !args[1].vec_val) {
            throw std::runtime_error("ai::tensor_grads expects (one_element_loss, vector_of_trainable_tensors)");
        }
        const std::vector<Value> result = gradients_for(args[0], *args[1].vec_val, "tensor_grads");
        return Value::make_vec(result);
    };
}

} // namespace csy
