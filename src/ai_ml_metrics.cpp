#include "ai_ml.hpp"

#include "ai_rng.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace csy {
namespace ml {
namespace {

constexpr long long kMaxFoldRows = 10000000;

struct Pair {
    std::vector<double> truth;
    std::vector<double> predicted;
};

Pair read_pair(const std::vector<Value>& args, const char* op, const char* usage) {
    if (args.size() < 2) fail(op, std::string("expects ") + usage);
    Pair pair;
    pair.truth = column_values(args[0], op, "y_true");
    pair.predicted = column_values(args[1], op, "y_pred");
    if (pair.truth.size() != pair.predicted.size()) {
        fail(op, "shape mismatch: y_true has " + std::to_string(pair.truth.size()) + " values but y_pred has " +
                     std::to_string(pair.predicted.size()));
    }
    return pair;
}

double mean_squared(const std::vector<double>& t, const std::vector<double>& p) {
    double sum = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double d = t[i] - p[i];
        sum += d * d;
    }
    return sum / static_cast<double>(t.size());
}

double mean_absolute(const std::vector<double>& t, const std::vector<double>& p) {
    double sum = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) sum += std::fabs(t[i] - p[i]);
    return sum / static_cast<double>(t.size());
}

struct Scores {
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
};

double safe_ratio(double a, double b) { return b > 0.0 ? a / b : 0.0; }

double f1_of(double precision, double recall) {
    return precision + recall > 0.0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
}

std::vector<double> label_union(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> all = a;
    all.insert(all.end(), b.begin(), b.end());
    return sorted_unique(all);
}

Scores averaged_scores(const std::vector<double>& truth, const std::vector<double>& predicted,
                       const std::string& average, const char* op) {
    const std::vector<double> labels = label_union(truth, predicted);
    const std::size_t k = labels.size();
    if (k > kMaxClasses) fail(op, "found more than " + std::to_string(kMaxClasses) + " distinct labels; are these regression values?");
    std::vector<double> tp(k, 0.0), fp(k, 0.0), fn(k, 0.0);
    for (std::size_t i = 0; i < truth.size(); ++i) {
        const std::size_t t = class_index(labels, truth[i]);
        const std::size_t p = class_index(labels, predicted[i]);
        if (t == p) tp[t] += 1.0;
        else { fn[t] += 1.0; fp[p] += 1.0; }
    }
    Scores out;
    if (average == "binary") {
        for (double label : labels) {
            if (label != 0.0 && label != 1.0) fail(op, "average 'binary' needs labels 0 and 1; use 'macro', 'micro' or 'weighted' for other labels");
        }
        const auto it = std::lower_bound(labels.begin(), labels.end(), 1.0);
        if (it == labels.end() || *it != 1.0) return out;
        const std::size_t c = static_cast<std::size_t>(it - labels.begin());
        out.precision = safe_ratio(tp[c], tp[c] + fp[c]);
        out.recall = safe_ratio(tp[c], tp[c] + fn[c]);
        out.f1 = f1_of(out.precision, out.recall);
        return out;
    }
    if (average == "micro") {
        double TP = 0.0, FP = 0.0, FN = 0.0;
        for (std::size_t c = 0; c < k; ++c) { TP += tp[c]; FP += fp[c]; FN += fn[c]; }
        out.precision = safe_ratio(TP, TP + FP);
        out.recall = safe_ratio(TP, TP + FN);
        out.f1 = f1_of(out.precision, out.recall);
        return out;
    }
    double weight_total = 0.0;
    for (std::size_t c = 0; c < k; ++c) {
        const double precision = safe_ratio(tp[c], tp[c] + fp[c]);
        const double recall = safe_ratio(tp[c], tp[c] + fn[c]);
        const double weight = average == "weighted" ? tp[c] + fn[c] : 1.0;
        out.precision += weight * precision;
        out.recall += weight * recall;
        out.f1 += weight * f1_of(precision, recall);
        weight_total += weight;
    }
    out.precision /= weight_total;
    out.recall /= weight_total;
    out.f1 /= weight_total;
    return out;
}

std::string average_argument(const std::vector<Value>& args, const char* op) {
    if (args.size() > 3) fail(op, "expects (y_true, y_pred[, average])");
    if (args.size() < 3) return "macro";
    if (args[2].type != Value::Str || !args[2].str_val) fail(op, "expects average to be a string");
    const std::string average = *args[2].str_val;
    if (average != "macro" && average != "micro" && average != "weighted" && average != "binary") {
        fail(op, "average must be 'macro', 'micro', 'weighted', or 'binary'");
    }
    return average;
}

Value confusion_value(const std::vector<double>& truth, const std::vector<double>& predicted,
                      const std::vector<double>& labels, const char* op) {
    const std::size_t k = labels.size();
    Matrix counts(k, k);
    for (std::size_t i = 0; i < truth.size(); ++i) {
        const auto t = std::lower_bound(labels.begin(), labels.end(), truth[i]);
        const auto p = std::lower_bound(labels.begin(), labels.end(), predicted[i]);
        if (t == labels.end() || *t != truth[i]) fail(op, "found the label " + format_number(truth[i]) + " in y_true that is not in labels");
        if (p == labels.end() || *p != predicted[i]) fail(op, "found the label " + format_number(predicted[i]) + " in y_pred that is not in labels");
        counts.v[static_cast<std::size_t>(t - labels.begin()) * k + static_cast<std::size_t>(p - labels.begin())] += 1.0;
    }
    DictMap result;
    result["labels"] = f64_value(labels);
    result["matrix"] = tensor_value(std::move(counts));
    return Value::make_dict(std::move(result));
}

}

double r2_value(const std::vector<double>& truth, const std::vector<double>& predicted) {
    double mean = 0.0;
    for (double v : truth) mean += v;
    mean /= static_cast<double>(truth.size());
    double residual = 0.0, total = 0.0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
        residual += (truth[i] - predicted[i]) * (truth[i] - predicted[i]);
        total += (truth[i] - mean) * (truth[i] - mean);
    }
    if (total == 0.0) return residual == 0.0 ? 1.0 : 0.0;
    return 1.0 - residual / total;
}

double accuracy_value(const std::vector<double>& truth, const std::vector<double>& predicted) {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) if (truth[i] == predicted[i]) ++correct;
    return static_cast<double>(correct) / static_cast<double>(truth.size());
}

Value regression_metrics_value(const std::vector<double>& truth, const std::vector<double>& predicted) {
    const double mse = mean_squared(truth, predicted);
    DictMap out;
    out["mse"] = Value::make_float(mse);
    out["rmse"] = Value::make_float(std::sqrt(mse));
    out["mae"] = Value::make_float(mean_absolute(truth, predicted));
    out["r2"] = Value::make_float(r2_value(truth, predicted));
    out["rows"] = Value::make_int(static_cast<long long>(truth.size()));
    return Value::make_dict(std::move(out));
}

Value classification_metrics_value(const std::vector<double>& truth, const std::vector<double>& predicted) {
    const Scores macro = averaged_scores(truth, predicted, "macro", "classification_metrics");
    const std::vector<double> labels = label_union(truth, predicted);
    DictMap out;
    out["accuracy"] = Value::make_float(accuracy_value(truth, predicted));
    out["precision"] = Value::make_float(macro.precision);
    out["recall"] = Value::make_float(macro.recall);
    out["f1"] = Value::make_float(macro.f1);
    out["labels"] = f64_value(labels);
    out["confusion"] = confusion_value(truth, predicted, labels, "classification_metrics");
    out["rows"] = Value::make_int(static_cast<long long>(truth.size()));
    return Value::make_dict(std::move(out));
}

std::vector<std::vector<std::size_t>> kfold_validation_sets(std::size_t rows, std::size_t k, std::uint64_t seed,
                                                             const std::vector<double>* stratify, const char* op) {
    if (k < 2 || k > rows) fail(op, "expects 2 <= k <= rows, got k=" + std::to_string(k) + " and rows=" + std::to_string(rows));
    std::vector<std::vector<std::size_t>> folds(k);
    if (!stratify) {
        std::vector<std::size_t> order(rows);
        std::iota(order.begin(), order.end(), std::size_t{0});
        deterministic_shuffle(order, seed);
        const std::size_t base = rows / k;
        const std::size_t extra = rows % k;
        std::size_t cursor = 0;
        for (std::size_t f = 0; f < k; ++f) {
            const std::size_t size = base + (f < extra ? 1 : 0);
            folds[f].assign(order.begin() + static_cast<std::ptrdiff_t>(cursor),
                            order.begin() + static_cast<std::ptrdiff_t>(cursor + size));
            cursor += size;
        }
    } else {
        const std::vector<double> classes = sorted_unique(*stratify);
        std::vector<std::vector<std::size_t>> members(classes.size());
        for (std::size_t i = 0; i < stratify->size(); ++i) members[class_index(classes, (*stratify)[i])].push_back(i);
        for (std::size_t c = 0; c < classes.size(); ++c) {
            if (members[c].size() < k) {
                fail(op, "needs every class to have at least k rows; the label " + format_number(classes[c]) + " has " +
                             std::to_string(members[c].size()) + " and k is " + std::to_string(k));
            }
        }
        std::uint64_t seed_state = seed;
        std::size_t counter = 0;
        for (std::size_t c = 0; c < classes.size(); ++c) {
            deterministic_shuffle(members[c], splitmix64(seed_state));
            for (std::size_t index : members[c]) folds[counter++ % k].push_back(index);
        }
    }
    for (auto& fold : folds) std::sort(fold.begin(), fold.end());
    return folds;
}

namespace {

Value folds_value(std::size_t rows, const std::vector<std::vector<std::size_t>>& validation) {
    std::vector<Value> out;
    out.reserve(validation.size());
    for (const auto& fold : validation) {
        std::vector<char> held(rows, 0);
        std::vector<Value> val;
        val.reserve(fold.size());
        for (std::size_t index : fold) { held[index] = 1; val.push_back(Value::make_int(static_cast<long long>(index))); }
        std::vector<Value> train;
        train.reserve(rows - fold.size());
        for (std::size_t i = 0; i < rows; ++i) if (!held[i]) train.push_back(Value::make_int(static_cast<long long>(i)));
        DictMap entry;
        entry["train"] = Value::make_vec(std::move(train));
        entry["validation"] = Value::make_vec(std::move(val));
        out.push_back(Value::make_dict(std::move(entry)));
    }
    return Value::make_vec(std::move(out));
}

long long checked_nonneg(const Value& v, const char* op, const char* name) {
    if (v.type != Value::Int || v.int_val < 0) fail(op, std::string("expects ") + name + " to be a non-negative integer");
    return v.int_val;
}

}

void register_ml_metric_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_mean_squared_error"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "mean_squared_error", "(y_true, y_pred)");
        if (args.size() != 2) fail("mean_squared_error", "expects (y_true, y_pred)");
        return Value::make_float(mean_squared(p.truth, p.predicted));
    };
    builtins["ai_root_mean_squared_error"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "root_mean_squared_error", "(y_true, y_pred)");
        if (args.size() != 2) fail("root_mean_squared_error", "expects (y_true, y_pred)");
        return Value::make_float(std::sqrt(mean_squared(p.truth, p.predicted)));
    };
    builtins["ai_mean_absolute_error"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "mean_absolute_error", "(y_true, y_pred)");
        if (args.size() != 2) fail("mean_absolute_error", "expects (y_true, y_pred)");
        return Value::make_float(mean_absolute(p.truth, p.predicted));
    };
    builtins["ai_r2_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "r2_score", "(y_true, y_pred)");
        if (args.size() != 2) fail("r2_score", "expects (y_true, y_pred)");
        return Value::make_float(r2_value(p.truth, p.predicted));
    };
    builtins["ai_regression_metrics"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "regression_metrics", "(y_true, y_pred)");
        if (args.size() != 2) fail("regression_metrics", "expects (y_true, y_pred)");
        return regression_metrics_value(p.truth, p.predicted);
    };
    builtins["ai_accuracy_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "accuracy_score", "(y_true, y_pred)");
        if (args.size() != 2) fail("accuracy_score", "expects (y_true, y_pred)");
        return Value::make_float(accuracy_value(p.truth, p.predicted));
    };
    builtins["ai_precision_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "precision_score", "(y_true, y_pred[, average])");
        return Value::make_float(averaged_scores(p.truth, p.predicted, average_argument(args, "precision_score"), "precision_score").precision);
    };
    builtins["ai_recall_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "recall_score", "(y_true, y_pred[, average])");
        return Value::make_float(averaged_scores(p.truth, p.predicted, average_argument(args, "recall_score"), "recall_score").recall);
    };
    builtins["ai_f1_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "f1_score", "(y_true, y_pred[, average])");
        return Value::make_float(averaged_scores(p.truth, p.predicted, average_argument(args, "f1_score"), "f1_score").f1);
    };
    builtins["ai_classification_metrics"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "classification_metrics", "(y_true, y_pred)");
        if (args.size() != 2) fail("classification_metrics", "expects (y_true, y_pred)");
        return classification_metrics_value(p.truth, p.predicted);
    };
    builtins["ai_confusion_matrix"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "confusion_matrix", "(y_true, y_pred[, labels])");
        if (args.size() > 3) fail("confusion_matrix", "expects (y_true, y_pred[, labels])");
        std::vector<double> labels;
        if (args.size() == 3) {
            labels = column_values(args[2], "confusion_matrix", "labels");
            std::vector<double> check = sorted_unique(labels);
            if (check.size() != labels.size()) fail("confusion_matrix", "expects labels without repeats");
            labels = check;
        } else {
            labels = label_union(p.truth, p.predicted);
        }
        if (labels.size() > kMaxClasses) fail("confusion_matrix", "found too many distinct labels; are these regression values?");
        return confusion_value(p.truth, p.predicted, labels, "confusion_matrix");
    };
    builtins["ai_log_loss"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "log_loss";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (y_true, probabilities[, classes])");
        const std::vector<double> truth = column_values(args[0], op, "y_true");
        const Matrix proba = matrix_from_tensor(args[1], op, "probabilities");
        require_finite(proba, op, "probability");
        if (proba.rows != truth.size()) fail(op, "shape mismatch: y_true has " + std::to_string(truth.size()) + " values but probabilities has " + std::to_string(proba.rows) + " rows");
        std::vector<double> classes = args.size() == 3 ? sorted_unique(column_values(args[2], op, "classes")) : sorted_unique(truth);
        if (classes.size() != proba.cols) fail(op, "needs one probability column per class: " + std::to_string(classes.size()) + " classes but " + std::to_string(proba.cols) + " columns");
        double total = 0.0;
        for (std::size_t i = 0; i < truth.size(); ++i) {
            const auto it = std::lower_bound(classes.begin(), classes.end(), truth[i]);
            if (it == classes.end() || *it != truth[i]) fail(op, "found a y_true label that is not in classes");
            double row_sum = 0.0;
            for (std::size_t c = 0; c < proba.cols; ++c) {
                const double p = proba.row(i)[c];
                if (p < 0.0 || p > 1.0) fail(op, "expects probabilities between 0 and 1");
                row_sum += p;
            }
            if (std::fabs(row_sum - 1.0) > 1e-6) fail(op, "expects every probability row to sum to 1");
            const double p = std::min(1.0 - 1e-15, std::max(1e-15, proba.row(i)[it - classes.begin()]));
            total -= std::log(p);
        }
        return Value::make_float(total / static_cast<double>(truth.size()));
    };
    builtins["ai_roc_auc_score"] = [](VM&, std::vector<Value>& args) -> Value {
        const Pair p = read_pair(args, "roc_auc_score", "(y_true, scores)");
        if (args.size() != 2) fail("roc_auc_score", "expects (y_true, scores)");
        std::size_t positives = 0;
        for (double label : p.truth) {
            if (label != 0.0 && label != 1.0) fail("roc_auc_score", "expects y_true labels to be 0 or 1");
            if (label == 1.0) ++positives;
        }
        const std::size_t negatives = p.truth.size() - positives;
        if (positives == 0 || negatives == 0) fail("roc_auc_score", "needs both classes present in y_true");
        std::vector<std::size_t> order(p.truth.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return p.predicted[a] < p.predicted[b]; });
        double rank_sum = 0.0;
        std::size_t i = 0;
        while (i < order.size()) {
            std::size_t j = i;
            while (j + 1 < order.size() && p.predicted[order[j + 1]] == p.predicted[order[i]]) ++j;
            const double rank = (static_cast<double>(i) + static_cast<double>(j)) / 2.0 + 1.0;
            for (std::size_t m = i; m <= j; ++m) if (p.truth[order[m]] == 1.0) rank_sum += rank;
            i = j + 1;
        }
        const double np = static_cast<double>(positives);
        const double nn = static_cast<double>(negatives);
        return Value::make_float((rank_sum - np * (np + 1.0) / 2.0) / (np * nn));
    };
    builtins["ai_kfold_indices"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "kfold_indices";
        if (args.size() != 3) fail(op, "expects (row_count, k, seed)");
        const long long rows = checked_nonneg(args[0], op, "row_count");
        const long long k = checked_nonneg(args[1], op, "k");
        const long long seed = checked_nonneg(args[2], op, "seed");
        if (rows > kMaxFoldRows) fail(op, "row_count exceeds the 10000000 index safety limit");
        const auto sets = kfold_validation_sets(static_cast<std::size_t>(rows), static_cast<std::size_t>(k),
                                                static_cast<std::uint64_t>(seed), nullptr, op);
        return folds_value(static_cast<std::size_t>(rows), sets);
    };
    builtins["ai_stratified_kfold_indices"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "stratified_kfold_indices";
        if (args.size() != 3) fail(op, "expects (labels, k, seed)");
        const std::vector<double> labels = column_values(args[0], op, "labels");
        const long long k = checked_nonneg(args[1], op, "k");
        const long long seed = checked_nonneg(args[2], op, "seed");
        if (labels.size() > static_cast<std::size_t>(kMaxFoldRows)) fail(op, "labels exceed the 10000000 index safety limit");
        const auto sets = kfold_validation_sets(labels.size(), static_cast<std::size_t>(k),
                                                static_cast<std::uint64_t>(seed), &labels, op);
        return folds_value(labels.size(), sets);
    };
}

}
}
