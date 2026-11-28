#include "ai_ml.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace csy {
namespace ml {
namespace {

constexpr std::size_t kMaxNormalFeatures = 2048;

bool cholesky_solve(std::vector<double>& a, std::size_t n, std::vector<double>& b, std::size_t m) {
    double max_diag = 0.0;
    for (std::size_t i = 0; i < n; ++i) max_diag = std::max(max_diag, a[i * n + i]);
    if (!(max_diag > 0.0)) return false;
    const double floor_value = 1e-12 * max_diag;
    for (std::size_t j = 0; j < n; ++j) {
        double diag = a[j * n + j];
        for (std::size_t k = 0; k < j; ++k) diag -= a[j * n + k] * a[j * n + k];
        if (!(diag > floor_value)) return false;
        const double pivot = std::sqrt(diag);
        a[j * n + j] = pivot;
        for (std::size_t i = j + 1; i < n; ++i) {
            double sum = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k) sum -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = sum / pivot;
        }
    }
    for (std::size_t c = 0; c < m; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            double sum = b[i * m + c];
            for (std::size_t k = 0; k < i; ++k) sum -= a[i * n + k] * b[k * m + c];
            b[i * m + c] = sum / a[i * n + i];
        }
        for (std::size_t ii = n; ii > 0; --ii) {
            const std::size_t i = ii - 1;
            double sum = b[i * m + c];
            for (std::size_t k = i + 1; k < n; ++k) sum -= a[k * n + i] * b[k * m + c];
            b[i * m + c] = sum / a[i * n + i];
        }
    }
    return true;
}

struct LinearParts {
    const std::vector<double>* coef;
    const std::vector<double>* intercept;
    std::size_t features;
    std::size_t targets;
};

LinearParts decode_linear(const Value& model, const char* op) {
    LinearParts p;
    p.features = dim_field(model, "n_features", op);
    p.targets = dim_field(model, "n_targets", op);
    p.coef = &f64_field(model, "coef", op);
    p.intercept = &f64_field(model, "intercept", op);
    if (p.features == 0 || p.targets == 0 || p.coef->size() != p.features * p.targets || p.intercept->size() != p.targets) {
        fail(op, "model parameters do not match its feature and target counts");
    }
    return p;
}

void check_linear(const Value& model) { decode_linear(model, "ml_load"); }

Value fit_linear(const Value& estimator, const Matrix& x, const Matrix* y) {
    constexpr const char* op = "ml_fit linear_regression";
    const Value& options = field(estimator, "options", op);
    const bool intercept = opt_bool(options, "fit_intercept");
    const double l2 = opt_num(options, "l2");
    require_finite(x, op, "feature");
    require_finite(*y, op, "target");
    const std::size_t n = x.rows, d = x.cols, t = y->cols;
    if (d > kMaxNormalFeatures) fail(op, "supports at most " + std::to_string(kMaxNormalFeatures) + " features");
    std::vector<double> xm(d, 0.0), ym(t, 0.0);
    if (intercept) {
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t j = 0; j < d; ++j) xm[j] += x.row(r)[j];
            for (std::size_t j = 0; j < t; ++j) ym[j] += y->row(r)[j];
        }
        for (double& v : xm) v /= static_cast<double>(n);
        for (double& v : ym) v /= static_cast<double>(n);
    }
    std::vector<double> a(d * d, 0.0), b(d * t, 0.0), centered(d);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t j = 0; j < d; ++j) centered[j] = x.row(r)[j] - xm[j];
        for (std::size_t j = 0; j < d; ++j) {
            const double cj = centered[j];
            for (std::size_t k = 0; k <= j; ++k) a[j * d + k] += cj * centered[k];
            for (std::size_t k = 0; k < t; ++k) b[j * t + k] += cj * (y->row(r)[k] - ym[k]);
        }
    }
    for (std::size_t j = 0; j < d; ++j) {
        a[j * d + j] += l2;
        for (std::size_t k = j + 1; k < d; ++k) a[j * d + k] = a[k * d + j];
    }
    if (!cholesky_solve(a, d, b, t)) {
        fail(op, "cannot solve: the features are collinear or constant (singular normal equations); drop redundant columns or set l2 above 0");
    }
    std::vector<double> bias(t, 0.0);
    if (intercept) {
        for (std::size_t k = 0; k < t; ++k) {
            double v = ym[k];
            for (std::size_t j = 0; j < d; ++j) v -= xm[j] * b[j * t + k];
            bias[k] = v;
        }
    }
    for (double v : b) if (!std::isfinite(v)) fail(op, "produced non-finite coefficients; scale the features first");
    for (double v : bias) if (!std::isfinite(v)) fail(op, "produced a non-finite intercept; scale the features first");
    return fitted_model(estimator, {{"n_features", Value::make_int(static_cast<long long>(d))},
                                    {"n_targets", Value::make_int(static_cast<long long>(t))},
                                    {"coef", f64_value(std::move(b))},
                                    {"intercept", f64_value(std::move(bias))}});
}

Matrix predict_linear(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict";
    const LinearParts p = decode_linear(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.targets);
    for (std::size_t r = 0; r < x.rows; ++r) {
        double* o = out.row(r);
        for (std::size_t k = 0; k < p.targets; ++k) o[k] = (*p.intercept)[k];
        for (std::size_t j = 0; j < p.features; ++j) {
            const double v = x.row(r)[j];
            for (std::size_t k = 0; k < p.targets; ++k) o[k] += v * (*p.coef)[j * p.targets + k];
        }
    }
    return out;
}

struct LogisticParts {
    const std::vector<double>* classes;
    const std::vector<double>* coef;
    const std::vector<double>* intercept;
    std::size_t features;
    std::size_t k;
};

LogisticParts decode_logistic(const Value& model, const char* op) {
    LogisticParts p;
    p.features = dim_field(model, "n_features", op);
    p.k = dim_field(model, "n_classes", op);
    p.classes = &f64_field(model, "classes", op);
    p.coef = &f64_field(model, "coef", op);
    p.intercept = &f64_field(model, "intercept", op);
    if (p.features == 0 || p.k < 2 || p.classes->size() != p.k || p.coef->size() != p.features * p.k || p.intercept->size() != p.k) {
        fail(op, "model parameters do not match its feature and class counts");
    }
    return p;
}

void check_logistic(const Value& model) { decode_logistic(model, "ml_load"); }

struct Problem {
    const Matrix* x;
    const std::vector<std::size_t>* labels;
    std::size_t k;
    bool intercept;
    double l2;
};

double objective(const Problem& pr, const std::vector<double>& theta, std::vector<double>& grad) {
    const std::size_t n = pr.x->rows, d = pr.x->cols, k = pr.k;
    const std::size_t bias_at = d * k;
    std::fill(grad.begin(), grad.end(), 0.0);
    std::vector<double> z(k);
    double loss = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
        const double* xr = pr.x->row(r);
        for (std::size_t c = 0; c < k; ++c) z[c] = pr.intercept ? theta[bias_at + c] : 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double v = xr[j];
            if (v == 0.0) continue;
            for (std::size_t c = 0; c < k; ++c) z[c] += v * theta[j * k + c];
        }
        double zmax = z[0];
        for (std::size_t c = 1; c < k; ++c) zmax = std::max(zmax, z[c]);
        double sum = 0.0;
        for (std::size_t c = 0; c < k; ++c) { z[c] = std::exp(z[c] - zmax); sum += z[c]; }
        const std::size_t label = (*pr.labels)[r];
        loss -= std::log(z[label] / sum);
        for (std::size_t c = 0; c < k; ++c) z[c] = z[c] / sum - (c == label ? 1.0 : 0.0);
        for (std::size_t j = 0; j < d; ++j) {
            const double v = xr[j];
            if (v == 0.0) continue;
            for (std::size_t c = 0; c < k; ++c) grad[j * k + c] += v * z[c];
        }
        if (pr.intercept) for (std::size_t c = 0; c < k; ++c) grad[bias_at + c] += z[c];
    }
    const double inv = 1.0 / static_cast<double>(n);
    loss *= inv;
    for (double& g : grad) g *= inv;
    double penalty = 0.0;
    for (std::size_t i = 0; i < bias_at; ++i) {
        penalty += theta[i] * theta[i];
        grad[i] += pr.l2 * theta[i];
    }
    return loss + 0.5 * pr.l2 * penalty;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double max_abs(const std::vector<double>& a) {
    double m = 0.0;
    for (double v : a) m = std::max(m, std::fabs(v));
    return m;
}

struct LbfgsResult {
    double loss = 0.0;
    long long iterations = 0;
    bool converged = false;
};

LbfgsResult lbfgs(const Problem& pr, std::vector<double>& theta, long long max_iter, double tol) {
    const std::size_t size = theta.size();
    constexpr std::size_t kHistory = 10;
    std::vector<std::vector<double>> s_hist, y_hist;
    std::vector<double> rho_hist;
    std::vector<double> grad(size), grad_new(size), direction(size), trial(size), alpha(kHistory);
    LbfgsResult result;
    double f = objective(pr, theta, grad);
    for (long long iter = 0; iter < max_iter; ++iter) {
        result.loss = f;
        result.iterations = iter;
        if (max_abs(grad) <= tol) { result.converged = true; return result; }
        bool fresh = s_hist.empty();
        for (int attempt = 0; attempt < 2; ++attempt) {
            for (std::size_t i = 0; i < size; ++i) direction[i] = -grad[i];
            if (!fresh) {
                const std::size_t h = s_hist.size();
                for (std::size_t ii = h; ii > 0; --ii) {
                    const std::size_t i = ii - 1;
                    alpha[i] = rho_hist[i] * dot(s_hist[i], direction);
                    for (std::size_t j = 0; j < size; ++j) direction[j] -= alpha[i] * y_hist[i][j];
                }
                const double gamma = dot(s_hist[h - 1], y_hist[h - 1]) / dot(y_hist[h - 1], y_hist[h - 1]);
                for (double& v : direction) v *= gamma;
                for (std::size_t i = 0; i < h; ++i) {
                    const double beta = rho_hist[i] * dot(y_hist[i], direction);
                    for (std::size_t j = 0; j < size; ++j) direction[j] += s_hist[i][j] * (alpha[i] - beta);
                }
            }
            double slope = dot(grad, direction);
            if (!(slope < 0.0)) {
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                fresh = true;
                continue;
            }
            double step = fresh ? std::min(1.0, 1.0 / std::sqrt(dot(grad, grad))) : 1.0;
            double f_new = 0.0;
            bool accepted = false;
            for (int t = 0; t < 50; ++t) {
                for (std::size_t i = 0; i < size; ++i) trial[i] = theta[i] + step * direction[i];
                f_new = objective(pr, trial, grad_new);
                if (std::isfinite(f_new) && f_new <= f + 1e-4 * step * slope) { accepted = true; break; }
                step *= 0.5;
            }
            if (accepted) {
                std::vector<double> s(size), y(size);
                for (std::size_t i = 0; i < size; ++i) { s[i] = trial[i] - theta[i]; y[i] = grad_new[i] - grad[i]; }
                const double sy = dot(s, y);
                if (sy > 1e-10 * std::sqrt(dot(s, s) * dot(y, y))) {
                    if (s_hist.size() == kHistory) {
                        s_hist.erase(s_hist.begin()); y_hist.erase(y_hist.begin()); rho_hist.erase(rho_hist.begin());
                    }
                    s_hist.push_back(std::move(s)); y_hist.push_back(std::move(y)); rho_hist.push_back(1.0 / sy);
                }
                theta = trial;
                grad = grad_new;
                f = f_new;
                break;
            }
            if (fresh) { result.loss = f; return result; }
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            fresh = true;
        }
        result.iterations = iter + 1;
    }
    result.loss = f;
    result.converged = max_abs(grad) <= tol;
    return result;
}

Value fit_logistic(const Value& estimator, const Matrix& x, const Matrix* y) {
    constexpr const char* op = "ml_fit logistic_regression";
    const Value& options = field(estimator, "options", op);
    require_finite(x, op, "feature");
    const std::vector<double> classes = class_labels(*y, op);
    const std::size_t n = x.rows, d = x.cols, k = classes.size();
    if (d * k > 20000000 / 8) fail(op, "has too many parameters (features times classes)");
    std::vector<std::size_t> labels(n);
    for (std::size_t r = 0; r < n; ++r) labels[r] = class_index(classes, y->v[r]);
    Problem pr{&x, &labels, k, opt_bool(options, "fit_intercept"), opt_num(options, "l2")};
    std::vector<double> theta(d * k + (pr.intercept ? k : 0), 0.0);
    const LbfgsResult res = lbfgs(pr, theta, opt_int(options, "max_iter"), opt_num(options, "tol"));
    for (double v : theta) if (!std::isfinite(v)) fail(op, "produced non-finite weights; scale the features first");
    std::vector<double> coef(theta.begin(), theta.begin() + static_cast<std::ptrdiff_t>(d * k));
    std::vector<double> bias(k, 0.0);
    if (pr.intercept) bias.assign(theta.begin() + static_cast<std::ptrdiff_t>(d * k), theta.end());
    return fitted_model(estimator, {{"n_features", Value::make_int(static_cast<long long>(d))},
                                    {"n_classes", Value::make_int(static_cast<long long>(k))},
                                    {"classes", f64_value(classes)},
                                    {"coef", f64_value(std::move(coef))},
                                    {"intercept", f64_value(std::move(bias))},
                                    {"n_iter", Value::make_int(res.iterations)},
                                    {"converged", Value::make_bool(res.converged)},
                                    {"loss", Value::make_float(res.loss)}});
}

Matrix proba_logistic(const Value& model, const Matrix& x) {
    constexpr const char* op = "ml_predict_proba";
    const LogisticParts p = decode_logistic(model, op);
    if (x.cols != p.features) fail(op, "model was fitted on " + std::to_string(p.features) + " features but got " + std::to_string(x.cols));
    require_finite(x, op, "feature");
    Matrix out(x.rows, p.k);
    for (std::size_t r = 0; r < x.rows; ++r) {
        double* o = out.row(r);
        for (std::size_t c = 0; c < p.k; ++c) o[c] = (*p.intercept)[c];
        for (std::size_t j = 0; j < p.features; ++j) {
            const double v = x.row(r)[j];
            for (std::size_t c = 0; c < p.k; ++c) o[c] += v * (*p.coef)[j * p.k + c];
        }
        double zmax = o[0];
        for (std::size_t c = 1; c < p.k; ++c) zmax = std::max(zmax, o[c]);
        double sum = 0.0;
        for (std::size_t c = 0; c < p.k; ++c) { o[c] = std::exp(o[c] - zmax); sum += o[c]; }
        for (std::size_t c = 0; c < p.k; ++c) o[c] /= sum;
    }
    return out;
}

Matrix predict_logistic(const Value& model, const Matrix& x) {
    const LogisticParts p = decode_logistic(model, "ml_predict");
    const Matrix proba = proba_logistic(model, x);
    Matrix out(x.rows, 1);
    for (std::size_t r = 0; r < x.rows; ++r) {
        std::size_t best = 0;
        for (std::size_t c = 1; c < p.k; ++c) if (proba.row(r)[c] > proba.row(r)[best]) best = c;
        out.v[r] = (*p.classes)[best];
    }
    return out;
}

}

void add_linear_families(std::vector<Family>& out) {
    out.push_back(Family{"linear_regression", "regression", true,
                         {{"l2", 'n', 0.0, nullptr, 0.0, 1e12}, {"fit_intercept", 'b', 1.0, nullptr, 0, 1}},
                         nullptr, fit_linear, predict_linear, nullptr, nullptr, nullptr, check_linear});
    out.push_back(Family{"logistic_regression", "classification", true,
                         {{"l2", 'n', 0.001, nullptr, 0.0, 1e12},
                          {"max_iter", 'i', 200, nullptr, 1, 100000},
                          {"tol", 'n', 1e-6, nullptr, 0.0, 1.0},
                          {"fit_intercept", 'b', 1.0, nullptr, 0, 1}},
                         nullptr, fit_logistic, predict_logistic, proba_logistic, nullptr, nullptr, check_logistic});
}

}
}
