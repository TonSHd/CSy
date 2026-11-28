#include "ai_ml.hpp"

#include "ai_ops.hpp"
#include "ai_tensor.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace csy {
namespace ml {

void fail(const std::string& op, const std::string& message) {
    throw std::runtime_error("ai::" + op + " " + message);
}

std::string format_number(double value) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.12g", value);
    return buf;
}

namespace {

std::vector<std::string> split_choices(const char* text) {
    std::vector<std::string> out;
    std::string current;
    for (const char* p = text; *p; ++p) {
        if (*p == '|') { out.push_back(current); current.clear(); }
        else current.push_back(*p);
    }
    out.push_back(current);
    return out;
}

const Value& option(const Value& options, const char* name) {
    if (options.type != Value::Dict || !options.dict_val) {
        throw std::runtime_error("ai:: model options are missing");
    }
    const auto it = options.dict_val->find(name);
    if (it == options.dict_val->end()) {
        throw std::runtime_error(std::string("ai:: model option '") + name + "' is missing");
    }
    return it->second;
}

}

Value make_options(const char* op, const std::vector<Value>& args, std::size_t index,
                   const std::vector<OptionSpec>& specs) {
    if (args.size() > index + 1) fail(op, "takes at most one options dictionary");
    const Value* given = nullptr;
    if (args.size() == index + 1) {
        if (args[index].type != Value::Dict || !args[index].dict_val) {
            fail(op, std::string("expects an options dictionary, got ") + args[index].type_name());
        }
        given = &args[index];
    }
    if (given) {
        for (const auto& entry : *given->dict_val) {
            bool known = false;
            for (const OptionSpec& spec : specs) if (entry.first == spec.name) known = true;
            if (!known) {
                std::string allowed;
                for (const OptionSpec& spec : specs) {
                    if (!allowed.empty()) allowed += ", ";
                    allowed += spec.name;
                }
                fail(op, "does not know the option '" + entry.first + "'; its options are " + allowed);
            }
        }
    }
    DictMap result;
    for (const OptionSpec& spec : specs) {
        const Value* provided = nullptr;
        if (given) {
            const auto it = given->dict_val->find(spec.name);
            if (it != given->dict_val->end()) provided = &it->second;
        }
        const std::string label = std::string("option '") + spec.name + "'";
        Value value;
        switch (spec.kind) {
            case 'i': {
                long long chosen = static_cast<long long>(spec.number);
                if (provided) {
                    if (provided->type != Value::Int) fail(op, label + " expects an integer, got " + provided->type_name());
                    chosen = provided->int_val;
                }
                if (static_cast<double>(chosen) < spec.min || static_cast<double>(chosen) > spec.max) {
                    fail(op, label + " must be between " + format_number(spec.min) + " and " + format_number(spec.max));
                }
                value = Value::make_int(chosen);
                break;
            }
            case 'n': {
                double chosen = spec.number;
                if (provided) {
                    if (provided->type == Value::Float) chosen = provided->float_val;
                    else if (provided->type == Value::Int) chosen = static_cast<double>(provided->int_val);
                    else fail(op, label + " expects a number, got " + provided->type_name());
                }
                if (!std::isfinite(chosen) || chosen < spec.min || chosen > spec.max) {
                    fail(op, label + " must be a number between " + format_number(spec.min) + " and " + format_number(spec.max));
                }
                value = Value::make_float(chosen);
                break;
            }
            case 'b': {
                bool chosen = spec.number != 0.0;
                if (provided) {
                    if (provided->type != Value::Bool) fail(op, label + " expects true or false, got " + provided->type_name());
                    chosen = provided->bool_val;
                }
                value = Value::make_bool(chosen);
                break;
            }
            default: {
                const std::vector<std::string> choices = split_choices(spec.text);
                std::string chosen = choices.front();
                if (provided) {
                    if (provided->type != Value::Str || !provided->str_val) fail(op, label + " expects a string, got " + provided->type_name());
                    chosen = *provided->str_val;
                }
                if (std::find(choices.begin(), choices.end(), chosen) == choices.end()) {
                    std::string allowed;
                    for (const std::string& choice : choices) {
                        if (!allowed.empty()) allowed += ", ";
                        allowed += "'" + choice + "'";
                    }
                    fail(op, label + " must be one of " + allowed);
                }
                value = Value::make_str(chosen);
                break;
            }
        }
        result[spec.name] = std::move(value);
    }
    return Value::make_dict(std::move(result));
}

long long opt_int(const Value& options, const char* name) {
    const Value& v = option(options, name);
    if (v.type != Value::Int) throw std::runtime_error(std::string("ai:: model option '") + name + "' must be an integer");
    return v.int_val;
}

double opt_num(const Value& options, const char* name) {
    const Value& v = option(options, name);
    if (v.type == Value::Float) return v.float_val;
    if (v.type == Value::Int) return static_cast<double>(v.int_val);
    throw std::runtime_error(std::string("ai:: model option '") + name + "' must be a number");
}

bool opt_bool(const Value& options, const char* name) {
    const Value& v = option(options, name);
    if (v.type != Value::Bool) throw std::runtime_error(std::string("ai:: model option '") + name + "' must be true or false");
    return v.bool_val;
}

std::string opt_str(const Value& options, const char* name) {
    const Value& v = option(options, name);
    if (v.type != Value::Str || !v.str_val) throw std::runtime_error(std::string("ai:: model option '") + name + "' must be a string");
    return *v.str_val;
}

const Value& field(const Value& model, const char* key, const char* op) {
    if (model.type != Value::Dict || !model.dict_val) fail(op, "expects a model dictionary");
    const auto it = model.dict_val->find(key);
    if (it == model.dict_val->end()) fail(op, std::string("model is missing '") + key + "'");
    return it->second;
}

const std::vector<double>& f64_field(const Value& model, const char* key, const char* op) {
    const Value& v = field(model, key, op);
    if (v.type != Value::F64Array || !v.f64_array_val) fail(op, std::string("model field '") + key + "' must be a number array");
    return *v.f64_array_val;
}

double num_field(const Value& model, const char* key, const char* op) {
    const Value& v = field(model, key, op);
    if (v.type == Value::Float) return v.float_val;
    if (v.type == Value::Int) return static_cast<double>(v.int_val);
    fail(op, std::string("model field '") + key + "' must be a number");
}

long long int_field(const Value& model, const char* key, const char* op) {
    const Value& v = field(model, key, op);
    if (v.type != Value::Int) fail(op, std::string("model field '") + key + "' must be an integer");
    return v.int_val;
}

std::string str_field(const Value& model, const char* key, const char* op) {
    const Value& v = field(model, key, op);
    if (v.type != Value::Str || !v.str_val) fail(op, std::string("model field '") + key + "' must be a string");
    return *v.str_val;
}

std::size_t dim_field(const Value& model, const char* key, const char* op) {
    const long long v = int_field(model, key, op);
    if (v < 0 || static_cast<unsigned long long>(v) > kMaxCells) fail(op, std::string("model field '") + key + "' is out of range");
    return static_cast<std::size_t>(v);
}

Value f64_value(std::vector<double> values) {
    Value out = Value::make_f64_array(0);
    *out.f64_array_val = std::move(values);
    return out;
}

Value tensor_value(Matrix m) {
    const std::size_t rows = m.rows;
    const std::size_t cols = m.cols;
    return ai_make_tensor(f64_value(std::move(m.v)), {rows, cols});
}

Matrix matrix_from_tensor(const Value& tensor, const char* op, const char* name) {
    const std::string label = std::string(name);
    if (tensor.type != Value::Dict || !tensor.dict_val) fail(op, "expects " + label + " to be a tensor from ai::tensor");
    const auto data = tensor.dict_val->find("data");
    const auto shape = tensor.dict_val->find("shape");
    if (data == tensor.dict_val->end() || shape == tensor.dict_val->end() ||
        data->second.type != Value::F64Array || !data->second.f64_array_val ||
        shape->second.type != Value::Vec || !shape->second.vec_val) {
        fail(op, "expects " + label + " to be a tensor from ai::tensor");
    }
    const auto device = tensor.dict_val->find("device");
    if (device != tensor.dict_val->end() && device->second.type == Value::Str && device->second.str_val &&
        *device->second.str_val != "cpu") {
        fail(op, "accepts CPU tensors only; " + label + " is on " + *device->second.str_val);
    }
    if (shape->second.vec_val->size() != 2) fail(op, "expects " + label + " to be a rank-2 tensor");
    const Value& rows_value = (*shape->second.vec_val)[0];
    const Value& cols_value = (*shape->second.vec_val)[1];
    if (rows_value.type != Value::Int || cols_value.type != Value::Int || rows_value.int_val <= 0 || cols_value.int_val <= 0) {
        fail(op, label + " has an invalid shape");
    }
    const std::size_t rows = static_cast<std::size_t>(rows_value.int_val);
    const std::size_t cols = static_cast<std::size_t>(cols_value.int_val);
    if (rows > kMaxCells / cols || data->second.f64_array_val->size() != rows * cols) {
        fail(op, label + " data does not match its shape");
    }
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.v = *data->second.f64_array_val;
    return m;
}

Dataset read_dataset(const Value& source, bool need_targets, const char* op) {
    if (source.type != Value::Dict || !source.dict_val) {
        fail(op, std::string("expects a batch from ai::batch or a rank-2 feature tensor, got ") + source.type_name());
    }
    Dataset out;
    const auto features = source.dict_val->find("features");
    if (features == source.dict_val->end()) {
        out.x = matrix_from_tensor(source, op, "features");
        if (need_targets) fail(op, "needs targets: pass a batch made with ai::batch(features, targets)");
        return out;
    }
    out.x = matrix_from_tensor(features->second, op, "features");
    if (need_targets) {
        const auto targets = source.dict_val->find("targets");
        if (targets == source.dict_val->end() || targets->second.type == Value::None) {
            fail(op, "needs targets: pass a batch made with ai::batch(features, targets)");
        }
        out.y = matrix_from_tensor(targets->second, op, "targets");
        if (out.y.rows != out.x.rows) {
            fail(op, "batch features have " + std::to_string(out.x.rows) + " rows but targets have " + std::to_string(out.y.rows));
        }
        out.has_y = true;
    }
    return out;
}

void require_finite(const Matrix& m, const char* op, const char* name) {
    for (std::size_t i = 0; i < m.v.size(); ++i) {
        if (!std::isfinite(m.v[i])) {
            fail(op, std::string("expects finite ") + name + " values; found a non-finite value at row " +
                         std::to_string(i / m.cols) + ", column " + std::to_string(i % m.cols));
        }
    }
}

std::vector<double> column_values(const Value& value, const char* op, const char* name) {
    std::vector<double> out;
    if (value.type == Value::F64Array && value.f64_array_val) {
        out = *value.f64_array_val;
    } else if (value.type == Value::I64Array && value.i64_array_val) {
        out.reserve(value.i64_array_val->size());
        for (long long v : *value.i64_array_val) out.push_back(static_cast<double>(v));
    } else if (value.type == Value::Vec && value.vec_val) {
        out.reserve(value.vec_val->size());
        for (const Value& item : *value.vec_val) {
            if (item.type == Value::Int) out.push_back(static_cast<double>(item.int_val));
            else if (item.type == Value::Float) out.push_back(item.float_val);
            else fail(op, std::string("expects ") + name + " to hold numbers only");
        }
    } else if (value.type == Value::Dict && value.dict_val) {
        const auto data = value.dict_val->find("data");
        const auto shape = value.dict_val->find("shape");
        if (data == value.dict_val->end() || shape == value.dict_val->end() ||
            data->second.type != Value::F64Array || !data->second.f64_array_val ||
            shape->second.type != Value::Vec || !shape->second.vec_val) {
            fail(op, std::string("expects ") + name + " to be a number array or a tensor");
        }
        const auto& dims = *shape->second.vec_val;
        const bool single = dims.size() == 1 || (dims.size() == 2 && dims[1].type == Value::Int && dims[1].int_val == 1);
        if (!single) fail(op, std::string("expects ") + name + " to be a single column");
        out = *data->second.f64_array_val;
    } else {
        fail(op, std::string("expects ") + name + " to be a number array or a tensor, got " + value.type_name());
    }
    if (out.empty()) fail(op, std::string("expects ") + name + " to have at least one value");
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) fail(op, std::string("expects finite ") + name + " values; found a non-finite value at position " + std::to_string(i));
    }
    return out;
}

std::vector<double> sorted_unique(const std::vector<double>& values) {
    std::vector<double> out = values;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::size_t class_index(const std::vector<double>& classes, double label) {
    const auto it = std::lower_bound(classes.begin(), classes.end(), label);
    return static_cast<std::size_t>(it - classes.begin());
}

std::vector<double> class_labels(const Matrix& y, const char* op) {
    if (y.cols != 1) fail(op, "expects classification targets to have one column, got " + std::to_string(y.cols));
    require_finite(y, op, "target");
    std::vector<double> classes = sorted_unique(y.v);
    if (classes.size() < 2) fail(op, "needs at least two distinct class labels in the targets");
    if (classes.size() > kMaxClasses) fail(op, "found more than " + std::to_string(kMaxClasses) + " distinct class labels; are these regression targets?");
    return classes;
}

Value new_model(const Family& family, const Value& options) {
    DictMap model;
    model["kind"] = Value::make_str(family.kind);
    model["task"] = Value::make_str(family.task);
    model["fitted"] = Value::make_bool(false);
    model["options"] = options;
    return Value::make_dict(std::move(model));
}

Value fitted_model(const Value& estimator, std::vector<std::pair<std::string, Value>> learned) {
    DictMap model;
    model["kind"] = field(estimator, "kind", "ml_fit");
    model["task"] = field(estimator, "task", "ml_fit");
    model["fitted"] = Value::make_bool(true);
    model["options"] = field(estimator, "options", "ml_fit");
    for (auto& entry : learned) model[entry.first] = std::move(entry.second);
    return Value::make_dict(std::move(model));
}

bool model_is_fitted(const Value& model) {
    if (model.type != Value::Dict || !model.dict_val) return false;
    const auto it = model.dict_val->find("fitted");
    return it != model.dict_val->end() && it->second.type == Value::Bool && it->second.bool_val;
}

const std::vector<Family>& all_families() {
    static const std::vector<Family> families = [] {
        std::vector<Family> out;
        add_linear_families(out);
        add_neighbor_families(out);
        add_tree_families(out);
        add_cluster_families(out);
        return out;
    }();
    return families;
}

const Family* find_family(const std::string& kind) {
    for (const Family& family : all_families()) if (kind == family.kind) return &family;
    return nullptr;
}

const Family& model_family(const Value& model, const char* op) {
    const std::string kind = str_field(model, "kind", op);
    const Family* family = find_family(kind);
    if (!family) fail(op, "does not know the model kind '" + kind + "'");
    return *family;
}

unsigned worker_threads() {
    const unsigned n = ai_run_threads();
    return n == 0 ? 1u : n;
}

}
}
