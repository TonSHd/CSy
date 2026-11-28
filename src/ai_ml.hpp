#pragma once

#include "value.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace csy {

class VM;
void register_ai_ml_builtins(VM& vm);

namespace ml {

constexpr std::size_t kMaxCells = 100000000;
constexpr std::size_t kMaxClasses = 4096;

struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> v;
    Matrix() = default;
    Matrix(std::size_t r, std::size_t c) : rows(r), cols(c), v(r * c, 0.0) {}
    double* row(std::size_t r) { return v.data() + r * cols; }
    const double* row(std::size_t r) const { return v.data() + r * cols; }
};

struct Dataset {
    Matrix x;
    Matrix y;
    bool has_y = false;
};

struct OptionSpec {
    const char* name;
    char kind;
    double number;
    const char* text;
    double min;
    double max;
};

struct Family {
    const char* kind;
    const char* task;
    bool needs_targets;
    std::vector<OptionSpec> options;
    void (*validate_options)(const Value& options);
    Value (*fit)(const Value& estimator, const Matrix& x, const Matrix* y);
    Matrix (*predict)(const Value& model, const Matrix& x);
    Matrix (*predict_proba)(const Value& model, const Matrix& x);
    Matrix (*transform)(const Value& model, const Matrix& x);
    Matrix (*inverse_transform)(const Value& model, const Matrix& x);
    void (*check)(const Value& model);
};

[[noreturn]] void fail(const std::string& op, const std::string& message);
std::string format_number(double value);

Value make_options(const char* op, const std::vector<Value>& args, std::size_t index,
                   const std::vector<OptionSpec>& specs);
long long opt_int(const Value& options, const char* name);
double opt_num(const Value& options, const char* name);
bool opt_bool(const Value& options, const char* name);
std::string opt_str(const Value& options, const char* name);

const Value& field(const Value& model, const char* key, const char* op);
const std::vector<double>& f64_field(const Value& model, const char* key, const char* op);
double num_field(const Value& model, const char* key, const char* op);
long long int_field(const Value& model, const char* key, const char* op);
std::string str_field(const Value& model, const char* key, const char* op);
std::size_t dim_field(const Value& model, const char* key, const char* op);

Value f64_value(std::vector<double> values);
Value tensor_value(Matrix m);
Matrix matrix_from_tensor(const Value& tensor, const char* op, const char* name);
Dataset read_dataset(const Value& source, bool need_targets, const char* op);
void require_finite(const Matrix& m, const char* op, const char* name);
std::vector<double> column_values(const Value& value, const char* op, const char* name);

std::vector<double> sorted_unique(const std::vector<double>& values);
std::size_t class_index(const std::vector<double>& classes, double label);
std::vector<double> class_labels(const Matrix& y, const char* op);

Value new_model(const Family& family, const Value& options);
Value fitted_model(const Value& estimator, std::vector<std::pair<std::string, Value>> learned);
bool model_is_fitted(const Value& model);

const Family* find_family(const std::string& kind);
const std::vector<Family>& all_families();
const Family& model_family(const Value& model, const char* op);

void add_linear_families(std::vector<Family>& out);
void add_neighbor_families(std::vector<Family>& out);
void add_tree_families(std::vector<Family>& out);
void add_cluster_families(std::vector<Family>& out);

Value regression_metrics_value(const std::vector<double>& truth, const std::vector<double>& predicted);
Value classification_metrics_value(const std::vector<double>& truth, const std::vector<double>& predicted);
double r2_value(const std::vector<double>& truth, const std::vector<double>& predicted);
double accuracy_value(const std::vector<double>& truth, const std::vector<double>& predicted);

void register_ml_metric_builtins(VM& vm);
std::vector<std::vector<std::size_t>> kfold_validation_sets(std::size_t rows, std::size_t k, std::uint64_t seed,
                                                             const std::vector<double>* stratify, const char* op);

unsigned worker_threads();

}
}
