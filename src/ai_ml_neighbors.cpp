#include "ai_ml.hpp"

#include "ai_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>

namespace csy {
namespace ml {
namespace {

struct KnnParts {
    const std::vector<double>* train_x;
    const std::vector<double>* train_y;
    const std::vector<double>* classes;
    std::size_t samples;
    std::size_t features;
    std::size_t targets;
    std::size_t k;
    bool distance_weights;
};

KnnParts decode_knn(const Value& model, bool classifier, const char* op) {
    KnnParts p;
    const Value& options = field(model, "options", op);
    p.k = static_cast<std::size_t>(opt_int(options, "k"));
    p.distance_weights = opt_str(options, "weights") == "distance";
    p.samples = dim_field(model, "n_samples", op);
    p.features = dim_field(model, "n_features", op);
    p.targets = classifier ? 1 : dim_field(model, "n_targets", op);
    p.train_x = &f64_field(model, "train_x", op);
    p.train_y = &f64_field(model, "train_y", op);
    p.classes = nullptr;
    if (classifier) p.classes = &f64_field(model, "classes", op);
    if (p.samples == 0 || p.features == 0 || p.targets == 0 || p.k == 0 || p.k > p.samples ||
        p.train_x->size() != p.samples * p.features || p.train_y->size() != p.samples * p.targets) {
        fail(op, "model data does not match its sample, feature, and target counts");
    }
    return p;
}

void check_knn_classifier(const Value& model) { decode_knn(model, true, "ml_load"); }
void check_knn_regressor(const Value& model) { decode_knn(model, false, "ml_load"); }

Value fit_knn(const Value& estimator, const Matrix& x, const Matrix* y, bool classifier, const char* op) {
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    require_finite(*y, op, "target");
    if (static_cast<std::size_t>(opt_int(options, "k")) > x.rows) {
        fail(op, "needs k <= the number of training rows; k is " + std::to_string(opt_int(options, "k")) + " and there are " + std::to_string(x.rows) + " rows");
    }
    std::vector<std::pair<std::string, Value>> learned;
    learned.push_back({"n_samples", Value::make_int(static_cast<long long>(x.rows))});
    learned.push_back({"n_features", Value::make_int(static_cast<long long>(x.cols))});
    learned.push_back({"train_x", f64_value(x.v)});
    learned.push_back({"train_y", f64_value(y->v)});
    if (classifier) learned.push_back({"classes", f64_value(class_labels(*y, op))});
    else learned.push_back({"n_targets", Value::make_int(static_cast<long long>(y->cols))});
    return fitted_model(estimator, std::move(learned));
}

Value fit_knn_classifier(const Value& e, const Matrix& x, const Matrix* y) { return fit_knn(e, x, y, true, "ml_fit knn_classifier"); }
Value fit_knn_regressor(const Value& e, const Matrix& x, const Matrix* y) { return fit_knn(e, x, y, false, "ml_fit knn_regressor"); }

struct Neighbor {
    double distance;
    std::size_t index;
};

void find_neighbors(const KnnParts& p, const double* query, std::vector<Neighbor>& all, std::vector<Neighbor>& chosen) {
    for (std::size_t i = 0; i < p.samples; ++i) {
        const double* row = p.train_x->data() + i * p.features;
        double sum = 0.0;
        for (std::size_t j = 0; j < p.features; ++j) {
            const double d = query[j] - row[j];
            sum += d * d;
        }
        all[i] = Neighbor{sum, i};
    }
    const auto less = [](const Neighbor& a, const Neighbor& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.index < b.index);
    };
    std::nth_element(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(p.k - 1), all.end(), less);
    chosen.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(p.k));
    std::sort(chosen.begin(), chosen.end(), less);
}

void neighbor_weights(const KnnParts& p, const std::vector<Neighbor>& chosen, std::vector<double>& weights) {
    weights.assign(chosen.size(), 1.0);
    if (!p.distance_weights) return;
    bool exact = false;
    for (const Neighbor& n : chosen) if (n.distance == 0.0) exact = true;
    for (std::size_t i = 0; i < chosen.size(); ++i) {
        if (exact) weights[i] = chosen[i].distance == 0.0 ? 1.0 : 0.0;
        else weights[i] = 1.0 / std::sqrt(chosen[i].distance);
    }
}

template <class Body>
void over_rows(std::size_t rows, Body&& body) {
    constexpr std::size_t kBlock = 32;
    const std::size_t blocks = (rows + kBlock - 1) / kBlock;
    const unsigned threads = static_cast<unsigned>(std::min<std::size_t>(worker_threads(), blocks));
    aik::parallel_for(blocks, threads, [&](std::size_t b) {
        std::vector<Neighbor> all, chosen;
        std::vector<double> weights;
        for (std::size_t r = b * kBlock; r < std::min(rows, (b + 1) * kBlock); ++r) body(r, all, chosen, weights);
    });
}

Matrix proba_knn(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict_proba";
    const KnnParts p = decode_knn(model, true, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    const std::size_t k = p.classes->size();
    Matrix out(x.rows, k);
    std::atomic<bool> bad_label{false};
    over_rows(x.rows, [&](std::size_t r, std::vector<Neighbor>& all, std::vector<Neighbor>& chosen, std::vector<double>& weights) {
        all.resize(p.samples);
        find_neighbors(p, x.row(r), all, chosen);
        neighbor_weights(p, chosen, weights);
        double total = 0.0;
        for (std::size_t i = 0; i < chosen.size(); ++i) {
            const double label = (*p.train_y)[chosen[i].index];
            const std::size_t c = class_index(*p.classes, label);
            if (c >= k || (*p.classes)[c] != label) { bad_label = true; continue; }
            out.row(r)[c] += weights[i];
            total += weights[i];
        }
        if (total > 0.0) for (std::size_t c = 0; c < k; ++c) out.row(r)[c] /= total;
    });
    if (bad_label) fail(op, "model holds a training label that is not in its classes");
    return out;
}

Matrix predict_knn_classifier(const Value& model, const Matrix& x) {
    const Matrix proba = proba_knn(model, x);
    const std::vector<double>& classes = f64_field(model, "classes", "ml_predict");
    Matrix out(x.rows, 1);
    for (std::size_t r = 0; r < x.rows; ++r) {
        std::size_t best = 0;
        for (std::size_t c = 1; c < proba.cols; ++c) if (proba.row(r)[c] > proba.row(r)[best]) best = c;
        out.v[r] = classes[best];
    }
    return out;
}

Matrix predict_knn_regressor(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict";
    const KnnParts p = decode_knn(model, false, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.targets);
    over_rows(x.rows, [&](std::size_t r, std::vector<Neighbor>& all, std::vector<Neighbor>& chosen, std::vector<double>& weights) {
        all.resize(p.samples);
        find_neighbors(p, x.row(r), all, chosen);
        neighbor_weights(p, chosen, weights);
        double total = 0.0;
        for (double w : weights) total += w;
        for (std::size_t i = 0; i < chosen.size(); ++i) {
            for (std::size_t t = 0; t < p.targets; ++t) {
                out.row(r)[t] += weights[i] * (*p.train_y)[chosen[i].index * p.targets + t];
            }
        }
        for (std::size_t t = 0; t < p.targets; ++t) out.row(r)[t] /= total;
    });
    return out;
}

struct BayesParts {
    const std::vector<double>* classes;
    const std::vector<double>* prior;
    const std::vector<double>* theta;
    const std::vector<double>* var;
    std::size_t features;
    std::size_t k;
};

BayesParts decode_bayes(const Value& model, const char* op) {
    BayesParts p;
    p.features = dim_field(model, "n_features", op);
    p.k = dim_field(model, "n_classes", op);
    p.classes = &f64_field(model, "classes", op);
    p.prior = &f64_field(model, "prior", op);
    p.theta = &f64_field(model, "theta", op);
    p.var = &f64_field(model, "var", op);
    if (p.features == 0 || p.k < 2 || p.classes->size() != p.k || p.prior->size() != p.k ||
        p.theta->size() != p.k * p.features || p.var->size() != p.k * p.features) {
        fail(op, "model parameters do not match its feature and class counts");
    }
    for (double v : *p.var) if (!(v > 0.0) || !std::isfinite(v)) fail(op, "model holds a non-positive variance");
    for (double v : *p.prior) if (!(v > 0.0) || !std::isfinite(v)) fail(op, "model holds a non-positive class prior");
    return p;
}

void check_bayes(const Value& model) { decode_bayes(model, "ml_load"); }

Value fit_bayes(const Value& estimator, const Matrix& x, const Matrix* y) {
    constexpr const char* op = "ml_fit gaussian_nb";
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    const std::vector<double> classes = class_labels(*y, op);
    const std::size_t n = x.rows, d = x.cols, k = classes.size();
    std::vector<double> count(k, 0.0), theta(k * d, 0.0), var(k * d, 0.0);
    std::vector<std::size_t> label(n);
    for (std::size_t r = 0; r < n; ++r) {
        label[r] = class_index(classes, y->v[r]);
        count[label[r]] += 1.0;
        for (std::size_t j = 0; j < d; ++j) theta[label[r] * d + j] += x.row(r)[j];
    }
    for (std::size_t c = 0; c < k; ++c) for (std::size_t j = 0; j < d; ++j) theta[c * d + j] /= count[c];
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t j = 0; j < d; ++j) {
            const double diff = x.row(r)[j] - theta[label[r] * d + j];
            var[label[r] * d + j] += diff * diff;
        }
    }
    for (std::size_t c = 0; c < k; ++c) for (std::size_t j = 0; j < d; ++j) var[c * d + j] /= count[c];
    double widest = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
        double mean = 0.0, spread = 0.0;
        for (std::size_t r = 0; r < n; ++r) mean += x.row(r)[j];
        mean /= static_cast<double>(n);
        for (std::size_t r = 0; r < n; ++r) spread += (x.row(r)[j] - mean) * (x.row(r)[j] - mean);
        widest = std::max(widest, spread / static_cast<double>(n));
    }
    const double epsilon = opt_num(options, "var_smoothing") * widest;
    for (double& v : var) {
        v += epsilon;
        if (!(v > 0.0)) fail(op, "found a feature with zero variance inside a class; raise var_smoothing or drop the constant feature");
    }
    std::vector<double> prior(k);
    for (std::size_t c = 0; c < k; ++c) prior[c] = count[c] / static_cast<double>(n);
    return fitted_model(estimator, {{"n_features", Value::make_int(static_cast<long long>(d))},
                                    {"n_classes", Value::make_int(static_cast<long long>(k))},
                                    {"classes", f64_value(classes)},
                                    {"prior", f64_value(std::move(prior))},
                                    {"theta", f64_value(std::move(theta))},
                                    {"var", f64_value(std::move(var))}});
}

Matrix proba_bayes(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict_proba";
    const BayesParts p = decode_bayes(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    Matrix out(x.rows, p.k);
    for (std::size_t r = 0; r < x.rows; ++r) {
        double* o = out.row(r);
        for (std::size_t c = 0; c < p.k; ++c) {
            double score = std::log((*p.prior)[c]);
            for (std::size_t j = 0; j < p.features; ++j) {
                const double v = (*p.var)[c * p.features + j];
                const double diff = x.row(r)[j] - (*p.theta)[c * p.features + j];
                score -= 0.5 * (std::log(kTwoPi * v) + diff * diff / v);
            }
            o[c] = score;
        }
        double zmax = o[0];
        for (std::size_t c = 1; c < p.k; ++c) zmax = std::max(zmax, o[c]);
        double sum = 0.0;
        for (std::size_t c = 0; c < p.k; ++c) { o[c] = std::exp(o[c] - zmax); sum += o[c]; }
        for (std::size_t c = 0; c < p.k; ++c) o[c] /= sum;
    }
    return out;
}

Matrix predict_bayes(const Value& model, const Matrix& x) {
    const Matrix proba = proba_bayes(model, x);
    const std::vector<double>& classes = f64_field(model, "classes", "ml_predict");
    Matrix out(x.rows, 1);
    for (std::size_t r = 0; r < x.rows; ++r) {
        std::size_t best = 0;
        for (std::size_t c = 1; c < proba.cols; ++c) if (proba.row(r)[c] > proba.row(r)[best]) best = c;
        out.v[r] = classes[best];
    }
    return out;
}

}

void add_neighbor_families(std::vector<Family>& out) {
    const std::vector<OptionSpec> knn_options = {{"k", 'i', 5, nullptr, 1, 1000000},
                                                 {"weights", 's', 0, "uniform|distance", 0, 0}};
    out.push_back(Family{"knn_classifier", "classification", true, knn_options, nullptr, fit_knn_classifier,
                         predict_knn_classifier, proba_knn, nullptr, nullptr, check_knn_classifier});
    out.push_back(Family{"knn_regressor", "regression", true, knn_options, nullptr, fit_knn_regressor,
                         predict_knn_regressor, nullptr, nullptr, nullptr, check_knn_regressor});
    out.push_back(Family{"gaussian_nb", "classification", true, {{"var_smoothing", 'n', 1e-9, nullptr, 0.0, 1e6}},
                         nullptr, fit_bayes, predict_bayes, proba_bayes, nullptr, nullptr, check_bayes});
}

}
}
