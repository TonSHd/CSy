#include "ai_ml.hpp"

#include "json.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace csy {
namespace ml {
namespace {

constexpr long long kFormatVersion = 1;

const Family& require_estimator(const Value& value, const char* op) {
    if (value.type != Value::Dict || !value.dict_val || value.dict_val->find("kind") == value.dict_val->end()) {
        fail(op, std::string("expects a model made by one of the ai:: model constructors, got ") + value.type_name());
    }
    return model_family(value, op);
}

const Family& require_fitted(const Value& value, const char* op) {
    const Family& family = require_estimator(value, op);
    if (!model_is_fitted(value)) fail(op, std::string("expects a fitted ") + family.kind + "; call ai::ml_fit first");
    return family;
}

Value fit_value(const Value& estimator, const Value& data, const char* op) {
    const Family& family = require_estimator(estimator, op);
    const Dataset set = read_dataset(data, family.needs_targets, op);
    return family.fit(estimator, set.x, family.needs_targets ? &set.y : nullptr);
}

std::vector<double> single_column(const Matrix& y, const char* op) {
    if (y.cols != 1) fail(op, "scores one target column at a time; got " + std::to_string(y.cols) + " columns");
    return y.v;
}

Value normalize(const Value& v) {
    if (v.type == Value::Vec && v.vec_val) {
        bool numeric = true;
        for (const Value& item : *v.vec_val) if (item.type != Value::Int && item.type != Value::Float) numeric = false;
        if (numeric) {
            std::vector<double> numbers;
            numbers.reserve(v.vec_val->size());
            for (const Value& item : *v.vec_val) numbers.push_back(item.type == Value::Int ? static_cast<double>(item.int_val) : item.float_val);
            return f64_value(std::move(numbers));
        }
        std::vector<Value> items;
        items.reserve(v.vec_val->size());
        for (const Value& item : *v.vec_val) items.push_back(normalize(item));
        return Value::make_vec(std::move(items));
    }
    if (v.type == Value::Dict && v.dict_val) {
        DictMap out;
        for (const auto& entry : *v.dict_val) out[entry.first] = normalize(entry.second);
        return Value::make_dict(std::move(out));
    }
    return v;
}

std::string model_text(const Value& model) {
    require_fitted(model, "ml_to_json");
    DictMap wrapper;
    wrapper["format"] = Value::make_str("csy-ml-model");
    wrapper["version"] = Value::make_int(kFormatVersion);
    wrapper["model"] = model;
    return json::stringify(Value::make_dict(std::move(wrapper)), false);
}

Value model_from_text(const std::string& text, const char* op) {
    Value parsed;
    try {
        parsed = json::parse(text);
    } catch (const std::exception& e) {
        fail(op, std::string("could not read the model: ") + e.what());
    }
    const Value wrapper = normalize(parsed);
    if (wrapper.type != Value::Dict || !wrapper.dict_val) fail(op, "expects a saved CSy model");
    const auto format = wrapper.dict_val->find("format");
    const auto version = wrapper.dict_val->find("version");
    const auto model_it = wrapper.dict_val->find("model");
    if (format == wrapper.dict_val->end() || format->second.type != Value::Str || !format->second.str_val ||
        *format->second.str_val != "csy-ml-model" || model_it == wrapper.dict_val->end()) {
        fail(op, "expects a saved CSy model (format 'csy-ml-model')");
    }
    if (version == wrapper.dict_val->end() || version->second.type != Value::Int || version->second.int_val != kFormatVersion) {
        fail(op, "can only read model format version " + std::to_string(kFormatVersion));
    }
    const Value& model = model_it->second;
    const Family& family = require_estimator(model, op);
    if (str_field(model, "task", op) != family.task) fail(op, "model task does not match its kind");
    if (!model_is_fitted(model)) fail(op, "expects a fitted model");
    const Value& options = field(model, "options", op);
    if (options.type != Value::Dict || !options.dict_val) fail(op, "model options must be a dictionary");
    std::vector<Value> option_args{options};
    const Value clean = make_options(op, option_args, 0, family.options);
    DictMap rebuilt;
    for (const auto& entry : *model.dict_val) rebuilt[entry.first] = entry.first == "options" ? clean : entry.second;
    Value result = Value::make_dict(std::move(rebuilt));
    try {
        family.check(result);
    } catch (const std::runtime_error& e) {
        std::string message = e.what();
        const std::string prefix = "ai::ml_load";
        if (message.compare(0, prefix.size(), prefix) == 0) message = std::string("ai::") + op + message.substr(prefix.size());
        throw std::runtime_error(message);
    }
    return result;
}

Matrix gather(const Matrix& m, const std::vector<std::size_t>& rows) {
    Matrix out(rows.size(), m.cols);
    for (std::size_t i = 0; i < rows.size(); ++i) std::copy(m.row(rows[i]), m.row(rows[i]) + m.cols, out.row(i));
    return out;
}

}

}

void register_ai_ml_builtins(VM& vm) {
    using namespace ml;
    auto& builtins = vm.builtins_table();
    ml::register_ml_metric_builtins(vm);

    for (const Family& family : all_families()) {
        const Family* f = &family;
        builtins[std::string("ai_") + family.kind] = [f](VM&, std::vector<Value>& args) -> Value {
            const std::string op = f->kind;
            const Value options = make_options(op.c_str(), args, 0, f->options);
            return new_model(*f, options);
        };
    }

    builtins["ai_ml_fit"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("ml_fit", "expects (model, batch)");
        return fit_value(args[0], args[1], "ml_fit");
    };

    builtins["ai_ml_predict"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("ml_predict", "expects (model, features)");
        const Family& family = require_fitted(args[0], "ml_predict");
        if (!family.predict) fail("ml_predict", std::string(family.kind) + " has no predictions; use ai::ml_transform");
        return tensor_value(family.predict(args[0], read_dataset(args[1], false, "ml_predict").x));
    };

    builtins["ai_ml_predict_proba"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("ml_predict_proba", "expects (model, features)");
        const Family& family = require_fitted(args[0], "ml_predict_proba");
        if (!family.predict_proba) fail("ml_predict_proba", std::string(family.kind) + " does not give class probabilities");
        return tensor_value(family.predict_proba(args[0], read_dataset(args[1], false, "ml_predict_proba").x));
    };

    builtins["ai_ml_transform"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("ml_transform", "expects (model, features)");
        const Family& family = require_fitted(args[0], "ml_transform");
        if (!family.transform) fail("ml_transform", std::string(family.kind) + " has no transform; use ai::ml_predict");
        return tensor_value(family.transform(args[0], read_dataset(args[1], false, "ml_transform").x));
    };

    builtins["ai_ml_inverse_transform"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) fail("ml_inverse_transform", "expects (model, components)");
        const Family& family = require_fitted(args[0], "ml_inverse_transform");
        if (!family.inverse_transform) fail("ml_inverse_transform", std::string(family.kind) + " has no inverse transform");
        return tensor_value(family.inverse_transform(args[0], read_dataset(args[1], false, "ml_inverse_transform").x));
    };

    builtins["ai_ml_evaluate"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "ml_evaluate";
        if (args.size() != 2) fail(op, "expects (model, batch)");
        const Family& family = require_fitted(args[0], op);
        const std::string task = family.task;
        const Dataset set = read_dataset(args[1], family.needs_targets, op);
        if (task == "regression" || task == "classification") {
            const std::vector<double> truth = single_column(set.y, op);
            const Matrix predicted = family.predict(args[0], set.x);
            if (predicted.cols != 1) fail(op, "scores one target column at a time; the model predicts " + std::to_string(predicted.cols));
            return task == "regression" ? regression_metrics_value(truth, predicted.v) : classification_metrics_value(truth, predicted.v);
        }
        DictMap out;
        out["rows"] = Value::make_int(static_cast<long long>(set.x.rows));
        if (task == "clustering") {
            const Matrix distances = family.transform(args[0], set.x);
            double inertia = 0.0;
            for (std::size_t r = 0; r < distances.rows; ++r) {
                double best = distances.row(r)[0];
                for (std::size_t c = 1; c < distances.cols; ++c) best = std::min(best, distances.row(r)[c]);
                inertia += best * best;
            }
            out["inertia"] = Value::make_float(inertia);
        } else {
            const Matrix back = family.inverse_transform(args[0], family.transform(args[0], set.x));
            double sum = 0.0;
            for (std::size_t i = 0; i < back.v.size(); ++i) sum += (back.v[i] - set.x.v[i]) * (back.v[i] - set.x.v[i]);
            out["reconstruction_mse"] = Value::make_float(sum / static_cast<double>(back.v.size()));
            double ratio = 0.0;
            for (double v : f64_field(args[0], "explained_variance_ratio", op)) ratio += v;
            out["explained_variance_ratio"] = Value::make_float(ratio);
        }
        return Value::make_dict(std::move(out));
    };

    builtins["ai_ml_cross_validate"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "ml_cross_validate";
        if (args.size() < 4 || args.size() > 5) fail(op, "expects (model, batch, k, seed[, stratified])");
        const Family& family = require_estimator(args[0], op);
        const std::string task = family.task;
        if (task != "regression" && task != "classification") fail(op, std::string("supports regression and classification models, not ") + family.kind);
        if (args[2].type != Value::Int || args[2].int_val < 2) fail(op, "expects k to be an integer of at least 2");
        if (args[3].type != Value::Int || args[3].int_val < 0) fail(op, "expects seed to be a non-negative integer");
        bool stratified = task == "classification";
        if (args.size() == 5) {
            if (args[4].type != Value::Bool) fail(op, "expects stratified to be true or false");
            stratified = args[4].bool_val;
        }
        const Dataset set = read_dataset(args[1], true, op);
        const std::vector<double> truth_all = single_column(set.y, op);
        const std::size_t rows = set.x.rows;
        const std::size_t k = static_cast<std::size_t>(args[2].int_val);
        const auto validation = kfold_validation_sets(rows, k, static_cast<std::uint64_t>(args[3].int_val),
                                                      stratified ? &truth_all : nullptr, op);
        std::vector<double> scores;
        for (const auto& fold : validation) {
            std::vector<char> held(rows, 0);
            for (std::size_t i : fold) held[i] = 1;
            std::vector<std::size_t> train;
            for (std::size_t i = 0; i < rows; ++i) if (!held[i]) train.push_back(i);
            const Matrix train_x = gather(set.x, train), train_y = gather(set.y, train);
            const Value model = family.fit(args[0], train_x, &train_y);
            const Matrix predicted = family.predict(model, gather(set.x, fold));
            const Matrix truth = gather(set.y, fold);
            scores.push_back(task == "regression" ? r2_value(truth.v, predicted.v) : accuracy_value(truth.v, predicted.v));
        }
        double mean = 0.0;
        for (double s : scores) mean += s;
        mean /= static_cast<double>(scores.size());
        double spread = 0.0;
        for (double s : scores) spread += (s - mean) * (s - mean);
        DictMap out;
        out["metric"] = Value::make_str(task == "regression" ? "r2" : "accuracy");
        out["folds"] = Value::make_int(static_cast<long long>(k));
        out["scores"] = f64_value(std::move(scores));
        out["mean"] = Value::make_float(mean);
        out["std"] = Value::make_float(std::sqrt(spread / static_cast<double>(k)));
        out["stratified"] = Value::make_bool(stratified);
        return Value::make_dict(std::move(out));
    };

    builtins["ai_ml_to_json"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) fail("ml_to_json", "expects (model)");
        return Value::make_str(model_text(args[0]));
    };

    builtins["ai_ml_from_json"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1 || args[0].type != Value::Str || !args[0].str_val) fail("ml_from_json", "expects (json_text)");
        return model_from_text(*args[0].str_val, "ml_from_json");
    };

    builtins["ai_ml_save"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2 || args[1].type != Value::Str || !args[1].str_val) fail("ml_save", "expects (model, path)");
        const std::string text = model_text(args[0]);
        const std::string path = *args[1].str_val;
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file) fail("ml_save", "could not open '" + path + "' for writing");
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();
        if (!file) fail("ml_save", "could not write '" + path + "'");
        return Value::make_int(static_cast<long long>(text.size()));
    };

    builtins["ai_ml_load"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1 || args[0].type != Value::Str || !args[0].str_val) fail("ml_load", "expects (path)");
        const std::string path = *args[0].str_val;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) fail("ml_load", "could not open '" + path + "'");
        const std::streamoff size = file.tellg();
        if (size < 0 || static_cast<unsigned long long>(size) > json::kMaxTextBytes) fail("ml_load", "'" + path + "' is too large to be a model");
        file.seekg(0);
        std::string text(static_cast<std::size_t>(size), '\0');
        file.read(&text[0], size);
        if (!file) fail("ml_load", "could not read '" + path + "'");
        return model_from_text(text, "ml_load");
    };
}

}
