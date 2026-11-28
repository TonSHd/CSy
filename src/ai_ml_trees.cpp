#include "ai_ml.hpp"

#include "ai_pool.hpp"
#include "ai_rng.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace csy {
namespace ml {
namespace {

struct Params {
    std::size_t max_depth = 0;
    std::size_t min_split = 2;
    std::size_t min_leaf = 1;
    std::size_t max_features = 0;
    bool classification = true;
    bool entropy = false;
    std::size_t k = 0;
};

struct Tree {
    std::vector<double> feature, threshold, left, right, value, samples;
};

double impurity(const std::vector<double>& counts, double total, bool entropy) {
    if (total <= 0.0) return 0.0;
    double out = entropy ? 0.0 : 1.0;
    for (double c : counts) {
        if (c <= 0.0) continue;
        const double p = c / total;
        if (entropy) out -= p * std::log(p);
        else out -= p * p;
    }
    return out;
}

Tree build_tree(const Matrix& x, const std::vector<double>& target, std::vector<std::size_t> root,
                const Params& P, std::uint64_t& rng, std::vector<double>& importance) {
    const std::size_t d = x.cols;
    Tree tree;
    auto add_node = [&](const std::vector<std::size_t>& idx) {
        const std::size_t id = tree.feature.size();
        tree.feature.push_back(-1.0);
        tree.threshold.push_back(0.0);
        tree.left.push_back(0.0);
        tree.right.push_back(0.0);
        tree.samples.push_back(static_cast<double>(idx.size()));
        if (P.classification) {
            std::vector<double> counts(P.k, 0.0);
            for (std::size_t i : idx) counts[static_cast<std::size_t>(target[i])] += 1.0;
            for (double c : counts) tree.value.push_back(c / static_cast<double>(idx.size()));
        } else {
            double sum = 0.0;
            for (std::size_t i : idx) sum += target[i];
            tree.value.push_back(sum / static_cast<double>(idx.size()));
        }
        return id;
    };
    struct Work {
        std::size_t node;
        std::vector<std::size_t> idx;
        std::size_t depth;
    };
    std::vector<Work> stack;
    {
        const std::size_t node = add_node(root);
        stack.push_back(Work{node, std::move(root), 0});
    }
    std::vector<std::size_t> features(d);
    std::vector<double> total_counts(P.k), left_counts(P.k), right_counts(P.k);
    while (!stack.empty()) {
        Work work = std::move(stack.back());
        stack.pop_back();
        const std::vector<std::size_t>& idx = work.idx;
        const std::size_t n = idx.size();
        if (n < P.min_split || n < 2 * P.min_leaf) continue;
        if (P.max_depth != 0 && work.depth >= P.max_depth) continue;
        double parent_cost = 0.0;
        double shift = 0.0;
        if (P.classification) {
            std::fill(total_counts.begin(), total_counts.end(), 0.0);
            for (std::size_t i : idx) total_counts[static_cast<std::size_t>(target[i])] += 1.0;
            if (*std::max_element(total_counts.begin(), total_counts.end()) == static_cast<double>(n)) continue;
            parent_cost = static_cast<double>(n) * impurity(total_counts, static_cast<double>(n), P.entropy);
        } else {
            double lo = target[idx[0]], hi = lo, sum = 0.0;
            for (std::size_t i : idx) { lo = std::min(lo, target[i]); hi = std::max(hi, target[i]); sum += target[i]; }
            if (lo == hi) continue;
            shift = sum / static_cast<double>(n);
            double total = 0.0, squares = 0.0;
            for (std::size_t i : idx) { const double v = target[i] - shift; total += v; squares += v * v; }
            parent_cost = squares - total * total / static_cast<double>(n);
        }
        std::iota(features.begin(), features.end(), std::size_t{0});
        const std::size_t want = P.max_features == 0 ? d : P.max_features;
        if (want < d) {
            for (std::size_t i = 0; i < want; ++i) {
                const std::size_t j = i + static_cast<std::size_t>(random_below(rng, d - i));
                std::swap(features[i], features[j]);
            }
        }
        double best_gain = 1e-12;
        long long best_feature = -1;
        double best_threshold = 0.0;
        std::size_t evaluated = 0;
        std::vector<std::size_t> sorted;
        for (std::size_t f : features) {
            if (evaluated >= want && best_feature >= 0) break;
            sorted = idx;
            std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
                const double va = x.row(a)[f], vb = x.row(b)[f];
                return va < vb || (va == vb && a < b);
            });
            if (x.row(sorted.front())[f] == x.row(sorted.back())[f]) continue;
            ++evaluated;
            std::fill(left_counts.begin(), left_counts.end(), 0.0);
            double left_sum = 0.0, left_sq = 0.0, total_sum = 0.0, total_sq = 0.0;
            if (!P.classification) {
                for (std::size_t i : idx) { const double v = target[i] - shift; total_sum += v; total_sq += v * v; }
            }
            for (std::size_t i = 0; i + 1 < n; ++i) {
                const std::size_t row = sorted[i];
                if (P.classification) {
                    left_counts[static_cast<std::size_t>(target[row])] += 1.0;
                } else {
                    const double v = target[row] - shift;
                    left_sum += v;
                    left_sq += v * v;
                }
                const double a = x.row(row)[f], b = x.row(sorted[i + 1])[f];
                if (a == b) continue;
                const std::size_t nl = i + 1, nr = n - nl;
                if (nl < P.min_leaf || nr < P.min_leaf) continue;
                double gain;
                if (P.classification) {
                    for (std::size_t c = 0; c < P.k; ++c) right_counts[c] = total_counts[c] - left_counts[c];
                    gain = parent_cost - static_cast<double>(nl) * impurity(left_counts, static_cast<double>(nl), P.entropy) -
                           static_cast<double>(nr) * impurity(right_counts, static_cast<double>(nr), P.entropy);
                } else {
                    const double sse_left = left_sq - left_sum * left_sum / static_cast<double>(nl);
                    const double right_sum = total_sum - left_sum, right_sq = total_sq - left_sq;
                    const double sse_right = right_sq - right_sum * right_sum / static_cast<double>(nr);
                    gain = parent_cost - sse_left - sse_right;
                }
                if (gain > best_gain) {
                    best_gain = gain;
                    best_feature = static_cast<long long>(f);
                    double mid = a + (b - a) / 2.0;
                    if (!(mid < b)) mid = a;
                    best_threshold = mid;
                }
            }
        }
        if (best_feature < 0) continue;
        std::vector<std::size_t> left_idx, right_idx;
        for (std::size_t i : idx) {
            if (x.row(i)[static_cast<std::size_t>(best_feature)] <= best_threshold) left_idx.push_back(i);
            else right_idx.push_back(i);
        }
        importance[static_cast<std::size_t>(best_feature)] += best_gain;
        const std::size_t left_id = add_node(left_idx);
        const std::size_t right_id = add_node(right_idx);
        tree.feature[work.node] = static_cast<double>(best_feature);
        tree.threshold[work.node] = best_threshold;
        tree.left[work.node] = static_cast<double>(left_id);
        tree.right[work.node] = static_cast<double>(right_id);
        stack.push_back(Work{right_id, std::move(right_idx), work.depth + 1});
        stack.push_back(Work{left_id, std::move(left_idx), work.depth + 1});
    }
    return tree;
}

Value tree_value(const Tree& t) {
    DictMap out;
    out["n_nodes"] = Value::make_int(static_cast<long long>(t.feature.size()));
    out["feature"] = f64_value(t.feature);
    out["threshold"] = f64_value(t.threshold);
    out["left"] = f64_value(t.left);
    out["right"] = f64_value(t.right);
    out["value"] = f64_value(t.value);
    out["samples"] = f64_value(t.samples);
    return Value::make_dict(std::move(out));
}

struct TreeView {
    const std::vector<double>* feature;
    const std::vector<double>* threshold;
    const std::vector<double>* left;
    const std::vector<double>* right;
    const std::vector<double>* value;
    std::size_t nodes;
    std::size_t vdim;
};

TreeView decode_tree(const Value& tree, std::size_t features, std::size_t vdim, const char* op) {
    TreeView v;
    v.nodes = dim_field(tree, "n_nodes", op);
    v.vdim = vdim;
    v.feature = &f64_field(tree, "feature", op);
    v.threshold = &f64_field(tree, "threshold", op);
    v.left = &f64_field(tree, "left", op);
    v.right = &f64_field(tree, "right", op);
    v.value = &f64_field(tree, "value", op);
    if (v.nodes == 0 || v.feature->size() != v.nodes || v.threshold->size() != v.nodes || v.left->size() != v.nodes ||
        v.right->size() != v.nodes || v.value->size() != v.nodes * vdim) {
        fail(op, "tree arrays do not match the node count");
    }
    for (std::size_t i = 0; i < v.nodes; ++i) {
        const double f = (*v.feature)[i];
        if (f == -1.0) continue;
        const double l = (*v.left)[i], r = (*v.right)[i];
        const bool ok = f >= 0.0 && f < static_cast<double>(features) && f == std::floor(f) &&
                        l == std::floor(l) && r == std::floor(r) && l > static_cast<double>(i) && r > static_cast<double>(i) &&
                        l < static_cast<double>(v.nodes) && r < static_cast<double>(v.nodes) && std::isfinite((*v.threshold)[i]);
        if (!ok) fail(op, "tree holds an invalid split");
    }
    for (double value : *v.value) if (!std::isfinite(value)) fail(op, "tree holds a non-finite value");
    return v;
}

const double* leaf_of(const TreeView& v, const double* row) {
    std::size_t node = 0;
    while ((*v.feature)[node] >= 0.0) {
        const std::size_t f = static_cast<std::size_t>((*v.feature)[node]);
        node = static_cast<std::size_t>(row[f] <= (*v.threshold)[node] ? (*v.left)[node] : (*v.right)[node]);
    }
    return v.value->data() + node * v.vdim;
}

std::vector<double> normalized(std::vector<double> importance) {
    double total = 0.0;
    for (double v : importance) total += v;
    if (total > 0.0) for (double& v : importance) v /= total;
    return importance;
}

Params read_params(const Value& options, bool classification, std::size_t k, std::size_t d, bool forest, const char* op) {
    Params P;
    P.classification = classification;
    P.k = k;
    P.max_depth = static_cast<std::size_t>(opt_int(options, "max_depth"));
    P.min_split = static_cast<std::size_t>(opt_int(options, "min_samples_split"));
    P.min_leaf = static_cast<std::size_t>(opt_int(options, "min_samples_leaf"));
    P.max_features = static_cast<std::size_t>(opt_int(options, "max_features"));
    if (classification) P.entropy = opt_str(options, "criterion") == "entropy";
    if (P.max_features > d) fail(op, "needs max_features <= the number of features; max_features is " + std::to_string(P.max_features) + " and there are " + std::to_string(d) + " features");
    if (forest && P.max_features == 0) {
        P.max_features = classification ? static_cast<std::size_t>(std::max(1.0, std::floor(std::sqrt(static_cast<double>(d)))))
                                        : std::max<std::size_t>(1, d / 3);
    }
    return P;
}

std::vector<double> targets_for(const Matrix& y, bool classification, const std::vector<double>& classes, const char* op) {
    std::vector<double> out(y.rows);
    if (classification) {
        for (std::size_t r = 0; r < y.rows; ++r) out[r] = static_cast<double>(class_index(classes, y.v[r]));
    } else {
        if (y.cols != 1) fail(op, "supports one target column, got " + std::to_string(y.cols));
        require_finite(y, op, "target");
        out = y.v;
    }
    return out;
}

Value fit_single(const Value& estimator, const Matrix& x, const Matrix* y, bool classification, const char* op) {
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    std::vector<double> classes;
    if (classification) classes = class_labels(*y, op);
    const Params P = read_params(options, classification, classes.size(), x.cols, false, op);
    const std::vector<double> target = targets_for(*y, classification, classes, op);
    std::vector<std::size_t> all(x.rows);
    std::iota(all.begin(), all.end(), std::size_t{0});
    std::uint64_t rng = static_cast<std::uint64_t>(opt_int(options, "seed"));
    std::vector<double> importance(x.cols, 0.0);
    const Tree tree = build_tree(x, target, std::move(all), P, rng, importance);
    std::vector<std::pair<std::string, Value>> learned;
    learned.push_back({"n_features", Value::make_int(static_cast<long long>(x.cols))});
    if (classification) learned.push_back({"classes", f64_value(classes)});
    const Value t = tree_value(tree);
    for (const auto& entry : *t.dict_val) learned.push_back({entry.first, entry.second});
    learned.push_back({"importances", f64_value(normalized(std::move(importance)))});
    return fitted_model(estimator, std::move(learned));
}

Value fit_tree_classifier(const Value& e, const Matrix& x, const Matrix* y) { return fit_single(e, x, y, true, "ml_fit decision_tree_classifier"); }
Value fit_tree_regressor(const Value& e, const Matrix& x, const Matrix* y) { return fit_single(e, x, y, false, "ml_fit decision_tree_regressor"); }

struct SingleParts {
    TreeView tree;
    const std::vector<double>* classes;
    std::size_t features;
};

SingleParts decode_single(const Value& model, bool classification, const char* op) {
    SingleParts p;
    p.features = dim_field(model, "n_features", op);
    p.classes = nullptr;
    std::size_t vdim = 1;
    if (classification) {
        p.classes = &f64_field(model, "classes", op);
        vdim = p.classes->size();
        if (vdim < 2) fail(op, "model needs at least two classes");
    }
    if (p.features == 0) fail(op, "model has no features");
    p.tree = decode_tree(model, p.features, vdim, op);
    return p;
}

void check_tree_classifier(const Value& m) { decode_single(m, true, "ml_load"); }
void check_tree_regressor(const Value& m) { decode_single(m, false, "ml_load"); }

Matrix proba_tree(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict_proba";
    const SingleParts p = decode_single(model, true, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.tree.vdim);
    for (std::size_t r = 0; r < x.rows; ++r) {
        const double* leaf = leaf_of(p.tree, x.row(r));
        std::copy(leaf, leaf + p.tree.vdim, out.row(r));
    }
    return out;
}

Matrix label_from_proba(const Matrix& proba, const std::vector<double>& classes) {
    Matrix out(proba.rows, 1);
    for (std::size_t r = 0; r < proba.rows; ++r) {
        std::size_t best = 0;
        for (std::size_t c = 1; c < proba.cols; ++c) if (proba.row(r)[c] > proba.row(r)[best]) best = c;
        out.v[r] = classes[best];
    }
    return out;
}

Matrix predict_tree_classifier(const Value& model, const Matrix& x) {
    return label_from_proba(proba_tree(model, x), f64_field(model, "classes", "ml_predict"));
}

Matrix predict_tree_regressor(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict";
    const SingleParts p = decode_single(model, false, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, 1);
    for (std::size_t r = 0; r < x.rows; ++r) out.v[r] = *leaf_of(p.tree, x.row(r));
    return out;
}

Value fit_forest(const Value& estimator, const Matrix& x, const Matrix* y, bool classification, const char* op) {
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    std::vector<double> classes;
    if (classification) classes = class_labels(*y, op);
    const Params P = read_params(options, classification, classes.size(), x.cols, true, op);
    const std::vector<double> target = targets_for(*y, classification, classes, op);
    const std::size_t trees = static_cast<std::size_t>(opt_int(options, "n_trees"));
    const bool bootstrap = opt_bool(options, "bootstrap");
    const std::uint64_t seed = static_cast<std::uint64_t>(opt_int(options, "seed"));
    const std::size_t n = x.rows;
    std::vector<Tree> built(trees);
    std::vector<std::vector<double>> importances(trees, std::vector<double>(x.cols, 0.0));
    const unsigned threads = static_cast<unsigned>(std::min<std::size_t>(worker_threads(), trees));
    aik::parallel_for(trees, threads, [&](std::size_t t) {
        std::uint64_t rng = seed + (static_cast<std::uint64_t>(t) + 1) * 0x9e3779b97f4a7c15ULL;
        std::vector<std::size_t> sample(n);
        if (bootstrap) for (std::size_t i = 0; i < n; ++i) sample[i] = static_cast<std::size_t>(random_below(rng, n));
        else std::iota(sample.begin(), sample.end(), std::size_t{0});
        built[t] = build_tree(x, target, std::move(sample), P, rng, importances[t]);
    });
    std::vector<Value> tree_values;
    tree_values.reserve(trees);
    std::vector<double> importance(x.cols, 0.0);
    for (std::size_t t = 0; t < trees; ++t) {
        tree_values.push_back(tree_value(built[t]));
        const std::vector<double> norm = normalized(importances[t]);
        for (std::size_t j = 0; j < x.cols; ++j) importance[j] += norm[j];
    }
    for (double& v : importance) v /= static_cast<double>(trees);
    std::vector<std::pair<std::string, Value>> learned;
    learned.push_back({"n_features", Value::make_int(static_cast<long long>(x.cols))});
    if (classification) learned.push_back({"classes", f64_value(classes)});
    learned.push_back({"trees", Value::make_vec(std::move(tree_values))});
    learned.push_back({"importances", f64_value(normalized(std::move(importance)))});
    return fitted_model(estimator, std::move(learned));
}

Value fit_forest_classifier(const Value& e, const Matrix& x, const Matrix* y) { return fit_forest(e, x, y, true, "ml_fit random_forest_classifier"); }
Value fit_forest_regressor(const Value& e, const Matrix& x, const Matrix* y) { return fit_forest(e, x, y, false, "ml_fit random_forest_regressor"); }

struct ForestParts {
    std::vector<TreeView> trees;
    const std::vector<double>* classes;
    std::size_t features;
    std::size_t vdim;
};

ForestParts decode_forest(const Value& model, bool classification, const char* op) {
    ForestParts p;
    p.features = dim_field(model, "n_features", op);
    p.classes = nullptr;
    p.vdim = 1;
    if (classification) {
        p.classes = &f64_field(model, "classes", op);
        p.vdim = p.classes->size();
        if (p.vdim < 2) fail(op, "model needs at least two classes");
    }
    if (p.features == 0) fail(op, "model has no features");
    const Value& trees = field(model, "trees", op);
    if (trees.type != Value::Vec || !trees.vec_val || trees.vec_val->empty()) fail(op, "model has no trees");
    for (const Value& tree : *trees.vec_val) p.trees.push_back(decode_tree(tree, p.features, p.vdim, op));
    return p;
}

void check_forest_classifier(const Value& m) { decode_forest(m, true, "ml_load"); }
void check_forest_regressor(const Value& m) { decode_forest(m, false, "ml_load"); }

Matrix average_forest(const ForestParts& p, const Matrix& x) {
    Matrix out(x.rows, p.vdim);
    const double inv = 1.0 / static_cast<double>(p.trees.size());
    for (std::size_t r = 0; r < x.rows; ++r) {
        for (const TreeView& tree : p.trees) {
            const double* leaf = leaf_of(tree, x.row(r));
            for (std::size_t c = 0; c < p.vdim; ++c) out.row(r)[c] += leaf[c];
        }
        for (std::size_t c = 0; c < p.vdim; ++c) out.row(r)[c] *= inv;
    }
    return out;
}

Matrix proba_forest(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict_proba";
    const ForestParts p = decode_forest(model, true, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    return average_forest(p, x);
}

Matrix predict_forest_classifier(const Value& model, const Matrix& x) {
    return label_from_proba(proba_forest(model, x), f64_field(model, "classes", "ml_predict"));
}

Matrix predict_forest_regressor(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict";
    const ForestParts p = decode_forest(model, false, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    return average_forest(p, x);
}

}

void add_tree_families(std::vector<Family>& out) {
    const std::vector<OptionSpec> shared = {{"max_depth", 'i', 0, nullptr, 0, 1000000},
                                            {"min_samples_split", 'i', 2, nullptr, 2, 1000000000},
                                            {"min_samples_leaf", 'i', 1, nullptr, 1, 1000000000},
                                            {"max_features", 'i', 0, nullptr, 0, 1000000},
                                            {"seed", 'i', 0, nullptr, 0, 4611686018427387904.0}};
    auto with = [&](std::vector<OptionSpec> extra, bool forest) {
        std::vector<OptionSpec> specs;
        if (forest) specs.push_back({"n_trees", 'i', 100, nullptr, 1, 10000});
        for (const OptionSpec& s : shared) specs.push_back(s);
        if (forest) specs.push_back({"bootstrap", 'b', 1.0, nullptr, 0, 1});
        for (const OptionSpec& s : extra) specs.push_back(s);
        return specs;
    };
    const std::vector<OptionSpec> criterion = {{"criterion", 's', 0, "gini|entropy", 0, 0}};
    out.push_back(Family{"decision_tree_classifier", "classification", true, with(criterion, false), nullptr, fit_tree_classifier,
                         predict_tree_classifier, proba_tree, nullptr, nullptr, check_tree_classifier});
    out.push_back(Family{"decision_tree_regressor", "regression", true, with({}, false), nullptr, fit_tree_regressor,
                         predict_tree_regressor, nullptr, nullptr, nullptr, check_tree_regressor});
    out.push_back(Family{"random_forest_classifier", "classification", true, with(criterion, true), nullptr, fit_forest_classifier,
                         predict_forest_classifier, proba_forest, nullptr, nullptr, check_forest_classifier});
    out.push_back(Family{"random_forest_regressor", "regression", true, with({}, true), nullptr, fit_forest_regressor,
                         predict_forest_regressor, nullptr, nullptr, nullptr, check_forest_regressor});
}

}
}
