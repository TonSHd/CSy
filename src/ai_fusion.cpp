#include "ai_layers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace aig {
namespace {

Nl dense_nl(aik::Act act) {
    switch (act) {
        case aik::Act::Relu: return Nl::Relu;
        case aik::Act::Sigmoid: return Nl::Sigmoid;
        case aik::Act::Tanh: return Nl::Tanh;
        default: return Nl::Linear;
    }
}

LayerSpec as_kernel(const LayerSpec& layer) {
    if (layer.kind != LayerSpec::Dense) return layer;
    LayerSpec out;
    out.kind = LayerSpec::Kernel;
    out.op = KernelKind::TokenLinear;
    out.in = layer.in;
    out.out = layer.out;
    out.geo = {1, layer.in, layer.out};
    out.nl = dense_nl(layer.act);
    out.param_sizes = {layer.in * layer.out, layer.out};
    return out;
}

class FusionLayer final : public Layer {
public:
    FusionLayer(const LayerSpec& spec, std::size_t batch) : batch_(batch) {
        if (spec.geo.empty() || spec.branches.size() != spec.geo[0] || spec.geo.size() != 1 + 2 * spec.geo[0]) {
            throw std::runtime_error("ai::compile fusion layer is malformed");
        }
        std::size_t in_at = 0, out_at = 0, param_at = 0;
        for (std::size_t i = 0; i < spec.branches.size(); ++i) {
            Branch branch;
            const ModelSpec& sub = *spec.branches[i];
            branch.in_off = in_at;
            branch.in_w = spec.geo[1 + 2 * i];
            branch.out_off = out_at;
            branch.out_w = spec.geo[2 + 2 * i];
            if (sub.width != branch.in_w || sub.current_width() != branch.out_w) {
                throw std::runtime_error("ai::compile fusion branch widths do not match its layers");
            }
            std::size_t tap_slot = 0;
            branch.taps.emplace_back(batch_ * branch.in_w, 0.0);
            branch.grads.emplace_back(batch_ * branch.in_w, 0.0);
            std::size_t width = branch.in_w;
            for (const LayerSpec& original : sub.layers) {
                const LayerSpec layer = as_kernel(original);
                Step step;
                step.param_first = param_at;
                step.tap = original.tap;
                step.residual = layer.kind == LayerSpec::Residual;
                if (!step.residual) {
                    step.impl = make_layer(layer, batch_);
                    step.param_count = layer.param_sizes.size();
                    param_at += step.param_count;
                    scratch_ += step.impl->scratch_doubles();
                    if (step.impl->stochastic()) stochastic_ = true;
                    if (step.impl->state_size() > 0) stateful_ = true;
                    if (layer.op == KernelKind::Embedding && tap_slot == 0) branch.checked = true;
                }
                width = layer.out;
                branch.taps.emplace_back(batch_ * width, 0.0);
                branch.grads.emplace_back(batch_ * width, 0.0);
                branch.max_width = std::max(branch.max_width, width);
                branch.steps.push_back(std::move(step));
                ++tap_slot;
            }
            branch.max_width = std::max(branch.max_width, branch.in_w);
            branch.dx.assign(batch_ * branch.max_width, 0.0);
            scratch_ += branch.dx.size();
            for (const auto& t : branch.taps) scratch_ += t.size();
            for (const auto& g : branch.grads) scratch_ += g.size();
            in_at += branch.in_w;
            out_at += branch.out_w;
            branches_.push_back(std::move(branch));
        }
        total_in_ = in_at;
        total_out_ = out_at;
        row_in_ = in_at + branches_.size();
        param_total_ = param_at;
        active_.assign(branches_.size(), 1);
    }

    std::size_t scratch_doubles() const override { return scratch_; }

    bool stochastic() const override { return stochastic_; }

    std::size_t state_size() const override {
        std::size_t total = 0;
        for (const Branch& branch : branches_) {
            for (const Step& step : branch.steps) {
                if (step.impl) total += step.impl->state_size();
            }
        }
        return total;
    }

    void export_state(double* out) const override {
        std::size_t at = 0;
        for (const Branch& branch : branches_) {
            for (const Step& step : branch.steps) {
                if (!step.impl) continue;
                step.impl->export_state(out + at);
                at += step.impl->state_size();
            }
        }
    }

    void import_state(const double* in) override {
        std::size_t at = 0;
        for (Branch& branch : branches_) {
            for (Step& step : branch.steps) {
                if (!step.impl) continue;
                step.impl->import_state(in + at);
                at += step.impl->state_size();
            }
        }
    }

    void commit() override {
        for (Branch& branch : branches_) {
            for (Step& step : branch.steps) {
                if (step.impl) step.impl->commit();
            }
        }
    }

    void check_input(const double* input) const override {
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t i = 0; i < branches_.size(); ++i) {
                const double m = input[b * row_in_ + total_in_ + i];
                if (!(m == 0.0 || m == 1.0)) {
                    char text[40];
                    std::snprintf(text, sizeof(text), "%g", m);
                    throw std::invalid_argument(std::string("modality mask ") + text + " for input " + std::to_string(i) +
                                                " in row " + std::to_string(b) + " is not 0 or 1");
                }
            }
        }
        for (const Branch& branch : branches_) {
            if (!branch.checked) continue;
            std::vector<double> slice(batch_ * branch.in_w);
            for (std::size_t b = 0; b < batch_; ++b) {
                std::copy(input + b * row_in_ + branch.in_off, input + b * row_in_ + branch.in_off + branch.in_w,
                          slice.begin() + static_cast<std::ptrdiff_t>(b * branch.in_w));
            }
            branch.steps.front().impl->check_input(slice.data());
        }
    }

    void forward(const double* x, double* y, const double* const* params, const LayerContext& ctx) override {
        for (std::size_t i = 0; i < branches_.size(); ++i) {
            Branch& branch = branches_[i];
            bool any = false;
            for (std::size_t b = 0; b < batch_; ++b) {
                if (x[b * row_in_ + total_in_ + i] != 0.0) any = true;
            }
            active_[i] = any ? 1 : 0;
            if (!any) {
                for (std::size_t b = 0; b < batch_; ++b) {
                    std::fill(y + b * total_out_ + branch.out_off, y + b * total_out_ + branch.out_off + branch.out_w, 0.0);
                }
                continue;
            }
            std::vector<double>& input = branch.taps[0];
            for (std::size_t b = 0; b < batch_; ++b) {
                std::copy(x + b * row_in_ + branch.in_off, x + b * row_in_ + branch.in_off + branch.in_w,
                          input.begin() + static_cast<std::ptrdiff_t>(b * branch.in_w));
            }
            for (std::size_t l = 0; l < branch.steps.size(); ++l) {
                Step& step = branch.steps[l];
                std::vector<double>& out = branch.taps[l + 1];
                const std::vector<double>& in = branch.taps[l];
                if (step.residual) {
                    const std::vector<double>& other = branch.taps[step.tap];
                    for (std::size_t k = 0; k < out.size(); ++k) out[k] = in[k] + other[k];
                } else {
                    step.impl->forward(in.data(), out.data(), params + step.param_first, ctx);
                }
            }
            const std::vector<double>& result = branch.taps.back();
            for (std::size_t b = 0; b < batch_; ++b) {
                const double m = x[b * row_in_ + total_in_ + i];
                double* row = y + b * total_out_ + branch.out_off;
                const double* src = result.data() + b * branch.out_w;
                for (std::size_t j = 0; j < branch.out_w; ++j) row[j] = m * src[j];
            }
        }
    }

    void backward(const double* x, const double*, const double* dy, double* dx, const double* const* params,
                  double* const* grads, const LayerContext& ctx) override {
        if (dx) std::fill(dx, dx + batch_ * row_in_, 0.0);
        for (std::size_t i = 0; i < branches_.size(); ++i) {
            Branch& branch = branches_[i];
            if (!active_[i]) {
                for (const Step& step : branch.steps) {
                    if (step.residual) continue;
                    for (std::size_t p = 0; p < step.param_count; ++p) zero_grad(step, p, grads);
                }
                continue;
            }
            for (auto& g : branch.grads) std::fill(g.begin(), g.end(), 0.0);
            std::vector<double>& top = branch.grads.back();
            for (std::size_t b = 0; b < batch_; ++b) {
                const double m = x[b * row_in_ + total_in_ + i];
                const double* up = dy + b * total_out_ + branch.out_off;
                double* dst = top.data() + b * branch.out_w;
                for (std::size_t j = 0; j < branch.out_w; ++j) dst[j] = m * up[j];
            }
            for (std::size_t l = branch.steps.size(); l-- > 0;) {
                Step& step = branch.steps[l];
                std::vector<double>& up = branch.grads[l + 1];
                std::vector<double>& below = branch.grads[l];
                if (step.residual) {
                    for (std::size_t k = 0; k < up.size(); ++k) {
                        below[k] += up[k];
                        branch.grads[step.tap][k] += up[k];
                    }
                    continue;
                }
                const bool need_input = l > 0 || dx != nullptr;
                step.impl->backward(branch.taps[l].data(), branch.taps[l + 1].data(), up.data(),
                                    need_input ? branch.dx.data() : nullptr, params + step.param_first,
                                    grads + step.param_first, ctx_training(ctx));
                if (need_input) {
                    for (std::size_t k = 0; k < below.size(); ++k) below[k] += branch.dx[k];
                }
            }
            if (dx) {
                const std::vector<double>& first = branch.grads[0];
                for (std::size_t b = 0; b < batch_; ++b) {
                    std::copy(first.begin() + static_cast<std::ptrdiff_t>(b * branch.in_w),
                              first.begin() + static_cast<std::ptrdiff_t>((b + 1) * branch.in_w),
                              dx + b * row_in_ + branch.in_off);
                }
            }
        }
    }

private:
    struct Step {
        std::unique_ptr<Layer> impl;
        bool residual = false;
        std::size_t tap = 0;
        std::size_t param_first = 0;
        std::size_t param_count = 0;
    };

    struct Branch {
        std::size_t in_off = 0, in_w = 0, out_off = 0, out_w = 0, max_width = 0;
        bool checked = false;
        std::vector<Step> steps;
        std::vector<std::vector<double>> taps;
        std::vector<std::vector<double>> grads;
        std::vector<double> dx;
    };

    static LayerContext ctx_training(const LayerContext& ctx) {
        LayerContext out = ctx;
        out.training = true;
        return out;
    }

    void zero_grad(const Step& step, std::size_t p, double* const* grads) const {
        const std::size_t index = step.param_first + p;
        const std::size_t size = sizes_.empty() ? 0 : sizes_[index];
        if (size > 0) std::fill(grads[index], grads[index] + size, 0.0);
    }

public:
    void set_sizes(const std::vector<std::size_t>& sizes) { sizes_ = sizes; }

private:
    std::size_t batch_;
    std::size_t scratch_ = 0;
    std::size_t total_in_ = 0, total_out_ = 0, row_in_ = 0, param_total_ = 0;
    bool stochastic_ = false;
    bool stateful_ = false;
    std::vector<Branch> branches_;
    std::vector<char> active_;
    std::vector<std::size_t> sizes_;
};

}

std::unique_ptr<Layer> make_fusion_layer(const LayerSpec& spec, std::size_t batch) {
    auto layer = std::unique_ptr<FusionLayer>(new FusionLayer(spec, batch));
    layer->set_sizes(spec.param_sizes);
    return layer;
}

}
}
