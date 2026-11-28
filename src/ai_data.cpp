#include "ai_data.hpp"
#include "ai_tensor.hpp"
#include "ai_rng.hpp"

#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace csy {
namespace {

constexpr long long kMaxRows = 10000000;
constexpr std::size_t kMaxBatchCells = 10000000;

[[noreturn]] void data_error(const char* op, const std::string& message) {
    throw std::runtime_error(std::string("ai::") + op + " " + message);
}

long long require_nonnegative_int(const Value& value, const char* op, const char* label) {
    if (value.type != Value::Int || value.int_val < 0) {
        data_error(op, std::string("expects ") + label + " to be a non-negative integer");
    }
    return value.int_val;
}

std::vector<Value> int_values(const std::vector<long long>& values) {
    std::vector<Value> out;
    out.reserve(values.size());
    for (long long value : values) out.push_back(Value::make_int(value));
    return out;
}

Value f64_values(std::vector<double> values) {
    Value out = Value::make_f64_array(values.size());
    *out.f64_array_val = std::move(values);
    return out;
}

Value split_indices(std::vector<Value>& args) {
    constexpr const char* op = "split_indices";
    if (args.size() != 4) data_error(op, "expects (row_count, train_ratio, validation_ratio, seed)");
    const long long rows = require_nonnegative_int(args[0], op, "row_count");
    const long long seed = require_nonnegative_int(args[3], op, "seed");
    if (rows > kMaxRows) data_error(op, "row_count exceeds the 10000000 index safety limit");
    if (args[1].type != Value::Float && args[1].type != Value::Int) data_error(op, "expects train_ratio to be numeric");
    if (args[2].type != Value::Float && args[2].type != Value::Int) data_error(op, "expects validation_ratio to be numeric");
    const double train_ratio = args[1].type == Value::Float ? args[1].float_val : static_cast<double>(args[1].int_val);
    const double validation_ratio = args[2].type == Value::Float ? args[2].float_val : static_cast<double>(args[2].int_val);
    if (!std::isfinite(train_ratio) || !std::isfinite(validation_ratio) || train_ratio <= 0.0 || validation_ratio < 0.0 ||
        train_ratio + validation_ratio > 1.0) {
        data_error(op, "expects finite ratios with train_ratio > 0, validation_ratio >= 0, and their sum <= 1");
    }

    std::vector<long long> indices(static_cast<std::size_t>(rows));
    for (long long i = 0; i < rows; ++i) indices[static_cast<std::size_t>(i)] = i;
    deterministic_shuffle(indices, static_cast<uint64_t>(seed));

    const std::size_t train_count = static_cast<std::size_t>(std::floor(rows * train_ratio));
    const std::size_t validation_count = static_cast<std::size_t>(std::floor(rows * validation_ratio));
    const std::size_t test_start = train_count + validation_count;
    std::vector<long long> train(indices.begin(), indices.begin() + train_count);
    std::vector<long long> validation(indices.begin() + train_count, indices.begin() + test_start);
    std::vector<long long> test(indices.begin() + test_start, indices.end());
    DictMap result;
    result["train"] = Value::make_vec(int_values(train));
    result["validation"] = Value::make_vec(int_values(validation));
    result["test"] = Value::make_vec(int_values(test));
    return Value::make_dict(std::move(result));
}

Value shuffle_indices(std::vector<Value>& args) {
    constexpr const char* op = "shuffle_indices";
    if (args.size() != 2 || args[0].type != Value::Vec || !args[0].vec_val) {
        data_error(op, "expects (vector_of_indices, seed)");
    }
    const long long seed = require_nonnegative_int(args[1], op, "seed");
    if (args[0].vec_val->size() > static_cast<std::size_t>(kMaxRows)) {
        data_error(op, "input exceeds the 10000000 index safety limit");
    }
    std::vector<long long> indices;
    indices.reserve(args[0].vec_val->size());
    for (const Value& value : *args[0].vec_val) {
        indices.push_back(require_nonnegative_int(value, op, "each index"));
    }
    deterministic_shuffle(indices, static_cast<uint64_t>(seed));
    return Value::make_vec(int_values(indices));
}

const Value& required_field(const Value& value, const char* key, const char* op) {
    if (value.type != Value::Dict || !value.dict_val) data_error(op, "expects a standardizer dictionary");
    const auto it = value.dict_val->find(key);
    if (it == value.dict_val->end()) data_error(op, std::string("got a standardizer without '") + key + "'");
    return it->second;
}

long long standardizer_count(const Value& state, const char* op) {
    const Value& count = required_field(state, "count", op);
    if (count.type != Value::Int || count.int_val < 0) data_error(op, "got an invalid standardizer row count");
    return count.int_val;
}

std::size_t standardizer_width(const Value& state, const char* op) {
    const Value& width = required_field(state, "width", op);
    if (width.type != Value::Int || width.int_val <= 0 || width.int_val > kMaxRows) {
        data_error(op, "got an invalid standardizer feature width");
    }
    return static_cast<std::size_t>(width.int_val);
}

const std::vector<double>& standardizer_array(const Value& state, const char* key, const char* op) {
    const Value& value = required_field(state, key, op);
    if (value.type != Value::F64Array || !value.f64_array_val) data_error(op, std::string("got invalid standardizer '") + key + "' data");
    return *value.f64_array_val;
}

std::size_t require_matrix_size(const Value& data, long long rows, std::size_t width, const char* op) {
    if (data.type != Value::F64Array || !data.f64_array_val) data_error(op, "expects data to be an f64_array");
    if (rows < 1) data_error(op, "expects rows to be a positive integer");
    if (static_cast<unsigned long long>(rows) > std::numeric_limits<std::size_t>::max() / width) {
        data_error(op, "matrix dimensions are too large");
    }
    const std::size_t count = static_cast<std::size_t>(rows) * width;
    if (data.f64_array_val->size() != count) data_error(op, "data length does not match rows * feature_width");
    return count;
}

Value standardizer_new(std::vector<Value>& args) {
    constexpr const char* op = "standardizer_new";
    if (args.size() != 1) data_error(op, "expects (feature_width)");
    const long long width = require_nonnegative_int(args[0], op, "feature_width");
    if (width < 1 || width > kMaxRows) data_error(op, "feature_width must be between 1 and 10000000");
    DictMap state;
    state["width"] = Value::make_int(width);
    state["count"] = Value::make_int(0);
    state["mean"] = Value::make_f64_array(static_cast<std::size_t>(width));
    state["m2"] = Value::make_f64_array(static_cast<std::size_t>(width));
    return Value::make_dict(std::move(state));
}

Value standardizer_update(std::vector<Value>& args) {
    constexpr const char* op = "standardizer_update";
    if (args.size() != 4) data_error(op, "expects (state, f64_array_data, rows, feature_width)");
    const std::size_t width = standardizer_width(args[0], op);
    const long long supplied_width = require_nonnegative_int(args[3], op, "feature_width");
    if (static_cast<unsigned long long>(supplied_width) != width) data_error(op, "feature_width does not match the state");
    const long long rows = require_nonnegative_int(args[2], op, "rows");
    const std::size_t elements = require_matrix_size(args[1], rows, width, op);
    const long long old_count = standardizer_count(args[0], op);
    if (rows > std::numeric_limits<long long>::max() - old_count) data_error(op, "total row count is too large");
    const auto& old_mean = standardizer_array(args[0], "mean", op);
    const auto& old_m2 = standardizer_array(args[0], "m2", op);
    if (old_mean.size() != width || old_m2.size() != width) data_error(op, "state arrays do not match feature_width");

    std::vector<double> mean = old_mean;
    std::vector<double> m2 = old_m2;
    long long count = old_count;
    const auto& data = *args[1].f64_array_val;
    for (long long row = 0; row < rows; ++row) {
        ++count;
        for (std::size_t col = 0; col < width; ++col) {
            const double value = data[static_cast<std::size_t>(row) * width + col];
            if (!std::isfinite(value)) data_error(op, "requires finite feature values");
            const double delta = value - mean[col];
            mean[col] += delta / static_cast<double>(count);
            m2[col] += delta * (value - mean[col]);
        }
    }
    DictMap updated;
    updated["width"] = Value::make_int(static_cast<long long>(width));
    updated["count"] = Value::make_int(count);
    updated["mean"] = f64_values(std::move(mean));
    updated["m2"] = f64_values(std::move(m2));
    return Value::make_dict(std::move(updated));
}

Value standardizer_finalize(std::vector<Value>& args) {
    constexpr const char* op = "standardizer_finalize";
    if (args.size() != 1) data_error(op, "expects (state)");
    const std::size_t width = standardizer_width(args[0], op);
    const long long count = standardizer_count(args[0], op);
    if (count == 0) data_error(op, "cannot finalize before any rows have been added");
    const auto& mean = standardizer_array(args[0], "mean", op);
    const auto& m2 = standardizer_array(args[0], "m2", op);
    if (mean.size() != width || m2.size() != width) data_error(op, "state arrays do not match feature_width");
    std::vector<double> scale(width);
    for (std::size_t col = 0; col < width; ++col) {
        const double variance = std::max(0.0, m2[col] / static_cast<double>(count));
        scale[col] = variance > 0.0 ? std::sqrt(variance) : 1.0;
    }
    DictMap stats;
    stats["count"] = Value::make_int(count);
    stats["mean"] = f64_values(mean);
    stats["scale"] = f64_values(std::move(scale));
    return Value::make_dict(std::move(stats));
}

Value standardizer_apply(std::vector<Value>& args) {
    constexpr const char* op = "standardizer_apply";
    if (args.size() != 4) data_error(op, "expects (f64_array_data, rows, feature_width, stats)");
    const long long rows = require_nonnegative_int(args[1], op, "rows");
    const long long supplied_width = require_nonnegative_int(args[2], op, "feature_width");
    if (supplied_width < 1 || supplied_width > kMaxRows) data_error(op, "feature_width must be between 1 and 10000000");
    const std::size_t width = static_cast<std::size_t>(supplied_width);
    const std::size_t elements = require_matrix_size(args[0], rows, width, op);
    const auto& mean = standardizer_array(args[3], "mean", op);
    const auto& scale = standardizer_array(args[3], "scale", op);
    if (mean.size() != width || scale.size() != width) data_error(op, "statistics do not match feature_width");
    Value result = Value::make_f64_array(elements);
    for (std::size_t row = 0; row < static_cast<std::size_t>(rows); ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            const double value = (*args[0].f64_array_val)[row * width + col];
            if (!std::isfinite(value) || !std::isfinite(mean[col]) || !std::isfinite(scale[col]) || scale[col] <= 0.0) {
                data_error(op, "requires finite input/statistics and positive scales");
            }
            (*result.f64_array_val)[row * width + col] = (value - mean[col]) / scale[col];
        }
    }
    return result;
}

Value label_encoder_fit(std::vector<Value>& args) {
    constexpr const char* op = "label_encoder_fit";
    if (args.size() != 1 || args[0].type != Value::Vec || !args[0].vec_val) {
        data_error(op, "expects a vector of string labels");
    }
    if (args[0].vec_val->size() > static_cast<std::size_t>(kMaxRows)) data_error(op, "label vector exceeds the 10000000 entry safety limit");
    std::map<std::string, bool> unique;
    for (const Value& label : *args[0].vec_val) {
        if (label.type != Value::Str || !label.str_val) data_error(op, "expects every label to be a string");
        unique[*label.str_val] = true;
    }
    std::vector<Value> classes;
    classes.reserve(unique.size());
    for (const auto& item : unique) classes.push_back(Value::make_str(item.first));
    DictMap encoder;
    encoder["classes"] = Value::make_vec(std::move(classes));
    return Value::make_dict(std::move(encoder));
}

Value label_encoder_encode(std::vector<Value>& args) {
    constexpr const char* op = "label_encoder_encode";
    if (args.size() != 2 || args[0].type != Value::Vec || !args[0].vec_val) {
        data_error(op, "expects (vector_of_string_labels, encoder)");
    }
    const Value& classes_value = required_field(args[1], "classes", op);
    if (classes_value.type != Value::Vec || !classes_value.vec_val) data_error(op, "got an invalid class vocabulary");
    if (args[0].vec_val->size() > static_cast<std::size_t>(kMaxRows) ||
        classes_value.vec_val->size() > static_cast<std::size_t>(kMaxRows)) {
        data_error(op, "labels or vocabulary exceeds the 10000000 entry safety limit");
    }
    std::map<std::string, long long> lookup;
    long long index = 0;
    for (const Value& label : *classes_value.vec_val) {
        if (label.type != Value::Str || !label.str_val) data_error(op, "got an invalid class vocabulary");
        if (!lookup.emplace(*label.str_val, index++).second) data_error(op, "got duplicate classes in the vocabulary");
    }
    Value encoded = Value::make_i64_array(args[0].vec_val->size(), -1);
    for (std::size_t i = 0; i < args[0].vec_val->size(); ++i) {
        const Value& label = (*args[0].vec_val)[i];
        if (label.type != Value::Str || !label.str_val) data_error(op, "expects every label to be a string");
        const auto found = lookup.find(*label.str_val);
        if (found != lookup.end()) (*encoded.i64_array_val)[i] = found->second;
    }
    return encoded;
}

Value batch_indices(std::vector<Value>& args) {
    constexpr const char* op = "batch_indices";
    if (args.size() < 2 || args.size() > 3 || args[0].type != Value::Vec || !args[0].vec_val) {
        data_error(op, "expects (vector_of_indices, positive_batch_size[, drop_last_bool])");
    }
    const long long batch_size = require_nonnegative_int(args[1], op, "batch_size");
    if (batch_size < 1 || batch_size > kMaxRows) data_error(op, "batch_size must be between 1 and 10000000");
    const bool drop_last = args.size() == 3 && args[2].type == Value::Bool && args[2].bool_val;
    if (args.size() == 3 && args[2].type != Value::Bool) data_error(op, "expects drop_last to be a bool");
    const auto& indices = *args[0].vec_val;
    if (indices.size() > static_cast<std::size_t>(kMaxRows)) data_error(op, "input exceeds the 10000000 index safety limit");
    for (const Value& index : indices) require_nonnegative_int(index, op, "each index");
    std::vector<Value> batches;
    const std::size_t size = static_cast<std::size_t>(batch_size);
    for (std::size_t begin = 0; begin < indices.size(); begin += size) {
        const std::size_t end = std::min(indices.size(), begin + size);
        if (drop_last && end - begin < size) break;
        std::vector<Value> batch;
        batch.reserve(end - begin);
        for (std::size_t i = begin; i < end; ++i) batch.push_back(indices[i]);
        batches.push_back(Value::make_vec(std::move(batch)));
    }
    return Value::make_vec(std::move(batches));
}

const Value& dict_field(const Value& value, const char* key, const char* op) {
    if (value.type != Value::Dict || !value.dict_val) data_error(op, "expects a dictionary batch");
    const auto found = value.dict_val->find(key);
    if (found == value.dict_val->end()) data_error(op, std::string("batch is missing '") + key + "'");
    return found->second;
}

double numeric_value(const Value& value, const char* op) {
    switch (value.type) {
        case Value::Int: return static_cast<double>(value.int_val);
        case Value::Float: return value.float_val;
        case Value::Bool: return value.bool_val ? 1.0 : 0.0;
        default: data_error(op, "selected feature and target values must be numeric");
    }
}

std::size_t checked_batch_cells(std::size_t rows, std::size_t width, const char* op) {
    if (width == 0 || rows == 0) data_error(op, "requires at least one row and one selected column");
    if (rows > kMaxBatchCells / width) data_error(op, "selected batch exceeds the 10000000 cell safety limit");
    return rows * width;
}

std::vector<double> select_table_columns(const std::vector<const Value*>& columns,
                                        const std::vector<std::size_t>& rows,
                                        const char* op) {
    const std::size_t cells = checked_batch_cells(rows.size(), columns.size(), op);
    std::vector<double> result(cells);
    for (std::size_t c = 0; c < columns.size(); ++c) {
        const Value& column = *columns[c];
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const std::size_t row = rows[r];
            if (column.type == Value::F64Array && column.f64_array_val && row < column.f64_array_val->size()) {
                result[r * columns.size() + c] = (*column.f64_array_val)[row];
            } else if (column.type == Value::I64Array && column.i64_array_val && row < column.i64_array_val->size()) {
                result[r * columns.size() + c] = static_cast<double>((*column.i64_array_val)[row]);
            } else if (column.type == Value::Vec && column.vec_val && row < column.vec_val->size()) {
                result[r * columns.size() + c] = numeric_value((*column.vec_val)[row], op);
            } else {
                data_error(op, "selected columns must be row-aligned numeric vectors");
            }
            if (!std::isfinite(result[r * columns.size() + c])) data_error(op, "selected values must be finite");
        }
        const std::size_t length = column.type == Value::F64Array && column.f64_array_val ? column.f64_array_val->size() :
            column.type == Value::I64Array && column.i64_array_val ? column.i64_array_val->size() :
            column.type == Value::Vec && column.vec_val ? column.vec_val->size() : 0;
        if (length != rows.size()) data_error(op, "selected columns have different row counts");
    }
    return result;
}

std::vector<const Value*> table_columns(const Value& raw, const Value& selectors,
                                        std::size_t rows, const char* op) {
    if (selectors.type != Value::Vec || !selectors.vec_val || selectors.vec_val->empty()) {
        data_error(op, "field selectors must be a non-empty vector of column names");
    }
    std::vector<const Value*> columns;
    columns.reserve(selectors.vec_val->size());
    if (raw.type == Value::Dict && raw.dict_val->count("columns")) {
        const Value& column_dict = dict_field(raw, "columns", op);
        if (column_dict.type != Value::Dict || !column_dict.dict_val) data_error(op, "table 'columns' must be a dictionary");
        const Value& table_rows = dict_field(raw, "rows", op);
        if (table_rows.type != Value::Int || table_rows.int_val < 0 || static_cast<std::size_t>(table_rows.int_val) != rows) {
            data_error(op, "table row count is invalid");
        }
        for (const Value& selector : *selectors.vec_val) {
            if (selector.type != Value::Str || !selector.str_val) data_error(op, "table selectors must be strings");
            const auto found = column_dict.dict_val->find(*selector.str_val);
            if (found == column_dict.dict_val->end()) data_error(op, std::string("table has no column '") + *selector.str_val + "'");
            columns.push_back(&found->second);
        }
        return columns;
    }
    data_error(op, "expects a CSV/Parquet table or a vector of JSONL row dictionaries");
}

std::vector<double> select_jsonl_columns(const Value& raw, const Value& selectors, const char* op) {
    if (raw.type != Value::Vec || !raw.vec_val || selectors.type != Value::Vec || !selectors.vec_val || selectors.vec_val->empty()) {
        data_error(op, "expects JSONL rows and non-empty string field selectors");
    }
    const std::size_t rows = raw.vec_val->size();
    const std::size_t width = selectors.vec_val->size();
    std::vector<std::string> names;
    names.reserve(width);
    for (const Value& selector : *selectors.vec_val) {
        if (selector.type != Value::Str || !selector.str_val) data_error(op, "record selectors must be strings");
        names.push_back(*selector.str_val);
    }
    std::vector<double> values(checked_batch_cells(rows, width, op));
    for (std::size_t r = 0; r < rows; ++r) {
        const Value& row = (*raw.vec_val)[r];
        if (row.type != Value::Dict || !row.dict_val) data_error(op, "JSONL batch rows must be dictionaries");
        for (std::size_t c = 0; c < width; ++c) {
            const auto found = row.dict_val->find(names[c]);
            if (found == row.dict_val->end()) data_error(op, std::string("record is missing field '") + names[c] + "'");
            const double value = numeric_value(found->second, op);
            if (!std::isfinite(value)) data_error(op, "selected values must be finite");
            values[r * width + c] = value;
        }
    }
    return values;
}

Value make_batch(Value features, Value targets, std::size_t rows) {
    DictMap result;
    result["features"] = std::move(features);
    result["targets"] = std::move(targets);
    result["rows"] = Value::make_int(static_cast<long long>(rows));
    return Value::make_dict(std::move(result));
}

std::vector<std::size_t> tensor_matrix_shape(const Value& tensor, const char* op) {
    const Value& shape = dict_field(tensor, "shape", op);
    if (shape.type != Value::Vec || !shape.vec_val || shape.vec_val->size() != 2) data_error(op, "expects rank-2 feature and target tensors");
    std::vector<std::size_t> dims;
    for (const Value& dim : *shape.vec_val) {
        if (dim.type != Value::Int || dim.int_val <= 0) data_error(op, "tensor dimensions must be positive integers");
        dims.push_back(static_cast<std::size_t>(dim.int_val));
    }
    const Value& data = dict_field(tensor, "data", op);
    if (data.type != Value::F64Array || !data.f64_array_val || dims[0] > kMaxBatchCells / dims[1] || data.f64_array_val->size() != dims[0] * dims[1]) {
        data_error(op, "tensor data does not match its shape");
    }
    return dims;
}

Value batch_tensors(std::vector<Value>& args) {
    constexpr const char* op = "batch";
    if (args.size() != 2) data_error(op, "expects (rank_2_feature_tensor, rank_2_target_tensor)");
    const auto features = tensor_matrix_shape(args[0], op);
    const auto targets = tensor_matrix_shape(args[1], op);
    if (features[0] != targets[0]) data_error(op, "feature and target tensors have different row counts");
    return make_batch(args[0], args[1], features[0]);
}

Value batch_from_table(std::vector<Value>& args) {
    constexpr const char* op = "batch_from_table";
    if (args.size() != 3) data_error(op, "expects (table_or_jsonl_rows, feature_fields, target_fields)");
    std::size_t rows;
    if (args[0].type == Value::Dict) {
        const Value& row_count = dict_field(args[0], "rows", op);
        if (row_count.type != Value::Int || row_count.int_val <= 0 || row_count.int_val > kMaxRows) data_error(op, "table must contain a positive row count");
        rows = static_cast<std::size_t>(row_count.int_val);
    } else if (args[0].type == Value::Vec && args[0].vec_val) {
        rows = args[0].vec_val->size();
    } else data_error(op, "expects a table dictionary or JSONL row vector");
    std::vector<double> features, targets;
    if (args[0].type == Value::Vec) {
        features = select_jsonl_columns(args[0], args[1], op);
        targets = select_jsonl_columns(args[0], args[2], op);
    } else {
        const std::vector<std::size_t> row_ids = [&] { std::vector<std::size_t> ids(rows); for (std::size_t i=0;i<rows;++i) ids[i]=i; return ids; }();
        const auto feature_columns = table_columns(args[0], args[1], rows, op);
        const auto target_columns = table_columns(args[0], args[2], rows, op);
        features = select_table_columns(feature_columns, row_ids, op);
        targets = select_table_columns(target_columns, row_ids, op);
    }
    const std::size_t feature_width = features.size() / rows;
    const std::size_t target_width = targets.size() / rows;
    return make_batch(ai_make_tensor(f64_values(std::move(features)), {rows, feature_width}),
                      ai_make_tensor(f64_values(std::move(targets)), {rows, target_width}), rows);
}

Value batch_from_bin(std::vector<Value>& args) {
    constexpr const char* op = "batch_from_bin";
    if (args.size() != 3) data_error(op, "expects (binary_batch, feature_indices, target_indices)");
    const Value& shape_value = dict_field(args[0], "shape", op);
    const Value& data = dict_field(args[0], "data", op);
    if (shape_value.type != Value::Vec || !shape_value.vec_val || shape_value.vec_val->size() < 2 ||
        data.type != Value::F64Array || !data.f64_array_val) data_error(op, "expects a binary batch with rank-2-or-higher shape and f64_array data");
    std::size_t rows = 1, row_width = 1;
    for (std::size_t i = 0; i < shape_value.vec_val->size(); ++i) {
        const Value& dim_value = (*shape_value.vec_val)[i];
        if (dim_value.type != Value::Int || dim_value.int_val <= 0) data_error(op, "binary batch dimensions must be positive integers");
        const std::size_t dim = static_cast<std::size_t>(dim_value.int_val);
        std::size_t& product = i == 0 ? rows : row_width;
        if (product > kMaxBatchCells / dim) data_error(op, "binary batch shape exceeds the safety limit");
        product *= dim;
    }
    if (data.f64_array_val->size() != rows * row_width) data_error(op, "binary batch data does not match its shape");
    auto select = [&](const Value& selectors, const char* label) {
        if (selectors.type != Value::Vec || !selectors.vec_val || selectors.vec_val->empty()) data_error(op, std::string(label) + " indices must be a non-empty vector");
        std::vector<std::size_t> indices;
        for (const Value& value : *selectors.vec_val) {
            const long long index = require_nonnegative_int(value, op, label);
            if (static_cast<unsigned long long>(index) >= row_width) data_error(op, std::string(label) + " index is outside each row");
            indices.push_back(static_cast<std::size_t>(index));
        }
        std::vector<double> out(checked_batch_cells(rows, indices.size(), op));
        for (std::size_t r = 0; r < rows; ++r) for (std::size_t c = 0; c < indices.size(); ++c)
            out[r * indices.size() + c] = (*data.f64_array_val)[r * row_width + indices[c]];
        return out;
    };
    std::vector<double> features = select(args[1], "feature");
    std::vector<double> targets = select(args[2], "target");
    const std::size_t feature_width = features.size() / rows;
    const std::size_t target_width = targets.size() / rows;
    return make_batch(ai_make_tensor(f64_values(std::move(features)), {rows, feature_width}),
                      ai_make_tensor(f64_values(std::move(targets)), {rows, target_width}), rows);
}

Value indices_in_range(std::vector<Value>& args) {
    constexpr const char* op = "indices_in_range";
    if (args.size() != 3 || args[0].type != Value::Vec || !args[0].vec_val) data_error(op, "expects (global_indices, stream_offset, batch_rows)");
    const long long offset = require_nonnegative_int(args[1], op, "stream_offset");
    const long long count = require_nonnegative_int(args[2], op, "batch_rows");
    if (count < 1 || count > kMaxRows || offset > std::numeric_limits<long long>::max() - count) data_error(op, "batch range is invalid");
    if (args[0].vec_val->size() > static_cast<std::size_t>(kMaxRows)) data_error(op, "index vector exceeds the 10000000 entry safety limit");
    std::vector<Value> local;
    const long long end = offset + count;
    for (const Value& value : *args[0].vec_val) {
        const long long index = require_nonnegative_int(value, op, "each global index");
        if (index >= offset && index < end) local.push_back(Value::make_int(index - offset));
    }
    return Value::make_vec(std::move(local));
}

Value batch_select_rows(std::vector<Value>& args) {
    constexpr const char* op = "batch_select_rows";
    if (args.size() != 2 || args[1].type != Value::Vec || !args[1].vec_val) data_error(op, "expects (batch, local_row_indices)");
    const Value& feature_tensor = dict_field(args[0], "features", op);
    const Value& target_tensor = dict_field(args[0], "targets", op);
    const auto feature_shape = tensor_matrix_shape(feature_tensor, op);
    const auto target_shape = tensor_matrix_shape(target_tensor, op);
    if (feature_shape[0] != target_shape[0]) data_error(op, "batch feature and target row counts differ");
    if (args[1].vec_val->empty()) data_error(op, "cannot build an empty tensor batch");
    std::vector<std::size_t> selected;
    selected.reserve(args[1].vec_val->size());
    for (const Value& value : *args[1].vec_val) {
        const long long row = require_nonnegative_int(value, op, "each local index");
        if (static_cast<unsigned long long>(row) >= feature_shape[0]) data_error(op, "local row index is outside the batch");
        selected.push_back(static_cast<std::size_t>(row));
    }
    const auto& feature_data = *dict_field(feature_tensor, "data", op).f64_array_val;
    const auto& target_data = *dict_field(target_tensor, "data", op).f64_array_val;
    std::vector<double> features(checked_batch_cells(selected.size(), feature_shape[1], op));
    std::vector<double> targets(checked_batch_cells(selected.size(), target_shape[1], op));
    for (std::size_t out_row = 0; out_row < selected.size(); ++out_row) {
        const std::size_t in_row = selected[out_row];
        std::copy_n(feature_data.begin() + in_row * feature_shape[1], feature_shape[1], features.begin() + out_row * feature_shape[1]);
        std::copy_n(target_data.begin() + in_row * target_shape[1], target_shape[1], targets.begin() + out_row * target_shape[1]);
    }
    return make_batch(ai_make_tensor(f64_values(std::move(features)), {selected.size(), feature_shape[1]}),
                      ai_make_tensor(f64_values(std::move(targets)), {selected.size(), target_shape[1]}), selected.size());
}

} // namespace

void register_ai_data_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();
    builtins["ai_split_indices"] = [](VM&, std::vector<Value>& args) { return split_indices(args); };
    builtins["ai_shuffle_indices"] = [](VM&, std::vector<Value>& args) { return shuffle_indices(args); };
    builtins["ai_standardizer_new"] = [](VM&, std::vector<Value>& args) { return standardizer_new(args); };
    builtins["ai_standardizer_update"] = [](VM&, std::vector<Value>& args) { return standardizer_update(args); };
    builtins["ai_standardizer_finalize"] = [](VM&, std::vector<Value>& args) { return standardizer_finalize(args); };
    builtins["ai_standardizer_apply"] = [](VM&, std::vector<Value>& args) { return standardizer_apply(args); };
    builtins["ai_label_encoder_fit"] = [](VM&, std::vector<Value>& args) { return label_encoder_fit(args); };
    builtins["ai_label_encoder_encode"] = [](VM&, std::vector<Value>& args) { return label_encoder_encode(args); };
    builtins["ai_batch_indices"] = [](VM&, std::vector<Value>& args) { return batch_indices(args); };
    builtins["ai_batch"] = [](VM&, std::vector<Value>& args) { return batch_tensors(args); };
    builtins["ai_batch_from_table"] = [](VM&, std::vector<Value>& args) { return batch_from_table(args); };
    builtins["ai_batch_from_bin"] = [](VM&, std::vector<Value>& args) { return batch_from_bin(args); };
    builtins["ai_indices_in_range"] = [](VM&, std::vector<Value>& args) { return indices_in_range(args); };
    builtins["ai_batch_select_rows"] = [](VM&, std::vector<Value>& args) { return batch_select_rows(args); };
}

} // namespace csy
