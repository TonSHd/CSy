#include "ai_ml.hpp"

#include "ai_rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace csy {
namespace ml {
namespace {

constexpr std::size_t kMaxPcaFeatures = 600;

struct CenterParts {
    const std::vector<double>* centers;
    std::size_t k;
    std::size_t features;
};

CenterParts decode_centers(const Value& model, const char* op) {
    CenterParts p;
    p.k = dim_field(model, "n_clusters", op);
    p.features = dim_field(model, "n_features", op);
    p.centers = &f64_field(model, "centers", op);
    if (p.k == 0 || p.features == 0 || p.centers->size() != p.k * p.features) {
        fail(op, "model centers do not match its cluster and feature counts");
    }
    return p;
}

void check_kmeans(const Value& model) {
    decode_centers(model, "ml_load");
    const Value& labels = field(model, "labels", "ml_load");
    if (labels.type != Value::F64Array) fail("ml_load", "model field 'labels' must be a number array");
}

double squared_distance(const double* a, const double* b, std::size_t d) {
    double sum = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
        const double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
}

std::size_t nearest(const std::vector<double>& centers, std::size_t k, std::size_t d, const double* row, double& best_distance) {
    std::size_t best = 0;
    best_distance = squared_distance(row, centers.data(), d);
    for (std::size_t c = 1; c < k; ++c) {
        const double dist = squared_distance(row, centers.data() + c * d, d);
        if (dist < best_distance) { best_distance = dist; best = c; }
    }
    return best;
}

struct Run {
    std::vector<double> centers;
    std::vector<std::size_t> labels;
    double inertia = 0.0;
    long long iterations = 0;
    bool converged = false;
};

void init_centers(const Matrix& x, std::size_t k, bool plus_plus, std::uint64_t& rng, std::vector<double>& centers) {
    const std::size_t n = x.rows, d = x.cols;
    centers.assign(k * d, 0.0);
    if (!plus_plus) {
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        for (std::size_t i = 0; i < k; ++i) {
            const std::size_t j = i + static_cast<std::size_t>(random_below(rng, n - i));
            std::swap(order[i], order[j]);
            std::copy(x.row(order[i]), x.row(order[i]) + d, centers.begin() + static_cast<std::ptrdiff_t>(i * d));
        }
        return;
    }
    std::vector<double> closest(n);
    std::size_t first = static_cast<std::size_t>(random_below(rng, n));
    std::copy(x.row(first), x.row(first) + d, centers.begin());
    for (std::size_t i = 0; i < n; ++i) closest[i] = squared_distance(x.row(i), centers.data(), d);
    for (std::size_t c = 1; c < k; ++c) {
        double total = 0.0;
        for (double v : closest) total += v;
        std::size_t pick = 0;
        if (total <= 0.0) {
            pick = static_cast<std::size_t>(random_below(rng, n));
        } else {
            const double target = random_unit(rng) * total;
            double cumulative = 0.0;
            pick = n - 1;
            for (std::size_t i = 0; i < n; ++i) {
                cumulative += closest[i];
                if (cumulative > target && closest[i] > 0.0) { pick = i; break; }
            }
        }
        std::copy(x.row(pick), x.row(pick) + d, centers.begin() + static_cast<std::ptrdiff_t>(c * d));
        for (std::size_t i = 0; i < n; ++i) {
            closest[i] = std::min(closest[i], squared_distance(x.row(i), centers.data() + c * d, d));
        }
    }
}

Run lloyd(const Matrix& x, std::size_t k, bool plus_plus, long long max_iter, double tol, std::uint64_t& rng) {
    const std::size_t n = x.rows, d = x.cols;
    Run run;
    init_centers(x, k, plus_plus, rng, run.centers);
    run.labels.assign(n, 0);
    std::vector<double> distance(n), sums(k * d), next(k * d);
    std::vector<std::size_t> counts(k);
    for (long long iter = 0; iter < max_iter; ++iter) {
        run.iterations = iter + 1;
        for (std::size_t i = 0; i < n; ++i) run.labels[i] = nearest(run.centers, k, d, x.row(i), distance[i]);
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i < n; ++i) {
            ++counts[run.labels[i]];
            for (std::size_t j = 0; j < d; ++j) sums[run.labels[i] * d + j] += x.row(i)[j];
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (std::size_t j = 0; j < d; ++j) next[c * d + j] = sums[c * d + j] / static_cast<double>(counts[c]);
            } else {
                std::size_t far = 0;
                for (std::size_t i = 1; i < n; ++i) if (distance[i] > distance[far]) far = i;
                std::copy(x.row(far), x.row(far) + d, next.begin() + static_cast<std::ptrdiff_t>(c * d));
                distance[far] = 0.0;
            }
        }
        const double shift = squared_distance(next.data(), run.centers.data(), k * d);
        run.centers = next;
        if (shift <= tol) { run.converged = true; break; }
    }
    run.inertia = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double dist;
        run.labels[i] = nearest(run.centers, k, d, x.row(i), dist);
        run.inertia += dist;
    }
    return run;
}

Value fit_kmeans(const Value& estimator, const Matrix& x, const Matrix*) {
    constexpr const char* op = "ml_fit kmeans";
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    const std::size_t k = static_cast<std::size_t>(opt_int(options, "k"));
    if (k > x.rows) fail(op, "needs k <= the number of rows; k is " + std::to_string(k) + " and there are " + std::to_string(x.rows) + " rows");
    const bool plus_plus = opt_str(options, "init") == "kmeans++";
    const std::uint64_t seed = static_cast<std::uint64_t>(opt_int(options, "seed"));
    const long long attempts = opt_int(options, "n_init");
    Run best;
    bool have = false;
    for (long long a = 0; a < attempts; ++a) {
        std::uint64_t rng = seed + (static_cast<std::uint64_t>(a) + 1) * 0x9e3779b97f4a7c15ULL;
        Run run = lloyd(x, k, plus_plus, opt_int(options, "max_iter"), opt_num(options, "tol"), rng);
        if (!have || run.inertia < best.inertia) { best = std::move(run); have = true; }
    }
    std::vector<double> labels(x.rows);
    for (std::size_t i = 0; i < x.rows; ++i) labels[i] = static_cast<double>(best.labels[i]);
    for (double v : best.centers) if (!std::isfinite(v)) fail(op, "produced non-finite centers; scale the features first");
    return fitted_model(estimator, {{"n_features", Value::make_int(static_cast<long long>(x.cols))},
                                    {"n_clusters", Value::make_int(static_cast<long long>(k))},
                                    {"centers", f64_value(std::move(best.centers))},
                                    {"labels", f64_value(std::move(labels))},
                                    {"inertia", Value::make_float(best.inertia)},
                                    {"n_iter", Value::make_int(best.iterations)},
                                    {"converged", Value::make_bool(best.converged)}});
}

Matrix predict_kmeans(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict";
    const CenterParts p = decode_centers(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, 1);
    for (std::size_t r = 0; r < x.rows; ++r) {
        double dist;
        out.v[r] = static_cast<double>(nearest(*p.centers, p.k, p.features, x.row(r), dist));
    }
    return out;
}

Matrix transform_kmeans(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_transform";
    const CenterParts p = decode_centers(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.k);
    for (std::size_t r = 0; r < x.rows; ++r) {
        for (std::size_t c = 0; c < p.k; ++c) out.row(r)[c] = std::sqrt(squared_distance(x.row(r), p.centers->data() + c * p.features, p.features));
    }
    return out;
}

void jacobi_eigen(std::vector<double>& a, std::size_t n, std::vector<double>& values, std::vector<double>& vectors) {
    vectors.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) vectors[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            diag += a[p * n + p] * a[p * n + p];
            for (std::size_t q = p + 1; q < n; ++q) off += a[p * n + q] * a[p * n + q];
        }
        if (off == 0.0 || off <= 1e-30 * (diag + off)) break;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = vectors[k * n + p], vkq = vectors[k * n + q];
                    vectors[k * n + p] = c * vkp - s * vkq;
                    vectors[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    values.resize(n);
    for (std::size_t i = 0; i < n; ++i) values[i] = a[i * n + i];
}

struct PcaParts {
    const std::vector<double>* mean;
    const std::vector<double>* components;
    const std::vector<double>* variance;
    std::size_t features;
    std::size_t count;
    bool whiten;
};

PcaParts decode_pca(const Value& model, const char* op) {
    PcaParts p;
    p.features = dim_field(model, "n_features", op);
    p.count = dim_field(model, "n_components", op);
    p.mean = &f64_field(model, "mean", op);
    p.components = &f64_field(model, "components", op);
    p.variance = &f64_field(model, "explained_variance", op);
    p.whiten = opt_bool(field(model, "options", op), "whiten");
    if (p.features == 0 || p.count == 0 || p.count > p.features || p.mean->size() != p.features ||
        p.components->size() != p.count * p.features || p.variance->size() != p.count) {
        fail(op, "model parameters do not match its feature and component counts");
    }
    if (p.whiten) for (double v : *p.variance) if (!(v > 0.0)) fail(op, "model whitens a component with zero variance");
    return p;
}

void check_pca(const Value& model) { decode_pca(model, "ml_load"); }

Value fit_pca(const Value& estimator, const Matrix& x, const Matrix*) {
    constexpr const char* op = "ml_fit pca";
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    const std::size_t n = x.rows, d = x.cols;
    if (n < 2) fail(op, "needs at least two rows");
    if (d > kMaxPcaFeatures) fail(op, "supports at most " + std::to_string(kMaxPcaFeatures) + " features");
    const std::size_t limit = std::min(n, d);
    std::size_t count = static_cast<std::size_t>(opt_int(options, "n_components"));
    if (count == 0) count = limit;
    if (count > limit) fail(op, "needs n_components <= min(rows, features) = " + std::to_string(limit) + ", got " + std::to_string(count));
    std::vector<double> mean(d, 0.0);
    for (std::size_t r = 0; r < n; ++r) for (std::size_t j = 0; j < d; ++j) mean[j] += x.row(r)[j];
    for (double& v : mean) v /= static_cast<double>(n);
    std::vector<double> cov(d * d, 0.0), centered(d);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t j = 0; j < d; ++j) centered[j] = x.row(r)[j] - mean[j];
        for (std::size_t j = 0; j < d; ++j) for (std::size_t k = 0; k <= j; ++k) cov[j * d + k] += centered[j] * centered[k];
    }
    const double scale = 1.0 / static_cast<double>(n - 1);
    for (std::size_t j = 0; j < d; ++j) {
        for (std::size_t k = 0; k <= j; ++k) {
            cov[j * d + k] *= scale;
            cov[k * d + j] = cov[j * d + k];
        }
    }
    double total = 0.0;
    for (std::size_t j = 0; j < d; ++j) total += cov[j * d + j];
    std::vector<double> values, vectors;
    jacobi_eigen(cov, d, values, vectors);
    std::vector<std::size_t> order(d);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] > values[b]; });
    std::vector<double> components(count * d), variance(count), ratio(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t col = order[i];
        std::size_t big = 0;
        for (std::size_t j = 1; j < d; ++j) if (std::fabs(vectors[j * d + col]) > std::fabs(vectors[big * d + col])) big = j;
        const double sign = vectors[big * d + col] < 0.0 ? -1.0 : 1.0;
        for (std::size_t j = 0; j < d; ++j) components[i * d + j] = sign * vectors[j * d + col];
        variance[i] = std::max(0.0, values[col]);
        ratio[i] = total > 0.0 ? variance[i] / total : 0.0;
    }
    if (opt_bool(options, "whiten")) {
        for (double v : variance) if (!(v > 0.0)) fail(op, "cannot whiten a component with zero variance; use fewer components");
    }
    return fitted_model(estimator, {{"n_features", Value::make_int(static_cast<long long>(d))},
                                    {"n_components", Value::make_int(static_cast<long long>(count))},
                                    {"mean", f64_value(std::move(mean))},
                                    {"components", f64_value(std::move(components))},
                                    {"explained_variance", f64_value(std::move(variance))},
                                    {"explained_variance_ratio", f64_value(std::move(ratio))},
                                    {"total_variance", Value::make_float(total)}});
}

Matrix transform_pca(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_transform";
    const PcaParts p = decode_pca(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.count);
    for (std::size_t r = 0; r < x.rows; ++r) {
        for (std::size_t c = 0; c < p.count; ++c) {
            double sum = 0.0;
            for (std::size_t j = 0; j < p.features; ++j) sum += (x.row(r)[j] - (*p.mean)[j]) * (*p.components)[c * p.features + j];
            out.row(r)[c] = p.whiten ? sum / std::sqrt((*p.variance)[c]) : sum;
        }
    }
    return out;
}

Matrix inverse_pca(const Value& model, const Matrix& z) {
    constexpr const char* op = "ml_inverse_transform";
    const PcaParts p = decode_pca(model, op);
    if (z.cols != p.count) fail(op, "model has " + std::to_string(p.count) + " components but got " + std::to_string(z.cols) + " columns");
    require_finite(z, op, "component");
    Matrix out(z.rows, p.features);
    for (std::size_t r = 0; r < z.rows; ++r) {
        for (std::size_t j = 0; j < p.features; ++j) out.row(r)[j] = (*p.mean)[j];
        for (std::size_t c = 0; c < p.count; ++c) {
            const double v = p.whiten ? z.row(r)[c] * std::sqrt((*p.variance)[c]) : z.row(r)[c];
            for (std::size_t j = 0; j < p.features; ++j) out.row(r)[j] += v * (*p.components)[c * p.features + j];
        }
    }
    return out;
}

}

void add_cluster_families(std::vector<Family>& out) {
    out.push_back(Family{"kmeans", "clustering", false,
                         {{"k", 'i', 8, nullptr, 1, 100000},
                          {"max_iter", 'i', 300, nullptr, 1, 100000},
                          {"tol", 'n', 1e-4, nullptr, 0.0, 1e12},
                          {"n_init", 'i', 5, nullptr, 1, 1000},
                          {"seed", 'i', 0, nullptr, 0, 4611686018427387904.0},
                          {"init", 's', 0, "kmeans++|random", 0, 0}},
                         nullptr, fit_kmeans, predict_kmeans, nullptr, transform_kmeans, nullptr, check_kmeans});
    out.push_back(Family{"pca", "decomposition", false,
                         {{"n_components", 'i', 0, nullptr, 0, 100000}, {"whiten", 'b', 0.0, nullptr, 0, 1}},
                         nullptr, fit_pca, nullptr, nullptr, transform_pca, inverse_pca, check_pca});
}

}
}
