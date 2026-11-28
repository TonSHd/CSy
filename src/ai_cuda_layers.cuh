#include "ai_permute.hpp"
__device__ inline std::size_t global_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ float nl_apply(float z, int nl) {
    switch (nl) {
        case 1: return z > 0.0f ? z : 0.0f;
        case 2: return 1.0f / (1.0f + expf(-z));
        case 3: return tanhf(z);
        case 4: return 0.5f * z * (1.0f + erff(z * 0.70710678118654752f));
        case 5: return z / (1.0f + expf(-z));
        case 6: return z > 0.0f ? z : 0.01f * z;
        default: return z;
    }
}

__device__ float nl_slope(float z, float y, int nl) {
    switch (nl) {
        case 1: return z > 0.0f ? 1.0f : 0.0f;
        case 2: return y * (1.0f - y);
        case 3: return 1.0f - y * y;
        case 4: return 0.5f * (1.0f + erff(z * 0.70710678118654752f)) + z * expf(-0.5f * z * z) * 0.39894228040143268f;
        case 5: {
            const float s = 1.0f / (1.0f + expf(-z));
            return s * (1.0f + z * (1.0f - s));
        }
        case 6: return z > 0.0f ? 1.0f : 0.01f;
        default: return 1.0f;
    }
}

__global__ void nl_forward_kernel(const float* z, float* y, std::size_t count, int nl) {
    const std::size_t i = global_index();
    if (i < count) y[i] = nl_apply(z[i], nl);
}

__global__ void nl_backward_kernel(const float* z, const float* y, const float* dy, float* dz, std::size_t count, int nl) {
    const std::size_t i = global_index();
    if (i < count) dz[i] = dy[i] * nl_slope(z[i], y[i], nl);
}

__global__ void activation_back(const float* x, const float* y, const float* dy, float* dx, std::size_t count, int nl) {
    const std::size_t i = global_index();
    if (i < count) dx[i] += dy[i] * nl_slope(x[i], y[i], nl);
}

__global__ void add_bias_rows(float* values, const float* bias, std::size_t count, std::size_t width) {
    const std::size_t i = global_index();
    if (i < count) values[i] += bias[i % width];
}

__global__ void column_sum(const float* values, float* result, std::size_t rows, std::size_t width) {
    const std::size_t j = global_index();
    if (j >= width) return;
    float sum = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) sum += values[r * width + j];
    result[j] = sum;
}

__global__ void add_table(const float* x, const float* table, float* y, std::size_t count, std::size_t period) {
    const std::size_t i = global_index();
    if (i < count) y[i] = x[i] + table[i % period];
}

struct PermuteShape {
    std::size_t g[8];
};

__global__ void permute_forward(const float* x, float* y, std::size_t count, std::size_t width, PermuteShape shape) {
    const std::size_t i = global_index();
    if (i >= count) return;
    const std::size_t row = i / width;
    y[i] = x[row * width + csy::ai::permute::source_index(shape.g, i % width)];
}

__global__ void permute_backward(const float* dy, float* dx, std::size_t count, std::size_t width, PermuteShape shape) {
    const std::size_t i = global_index();
    if (i >= count) return;
    const std::size_t row = i / width;
    dx[row * width + csy::ai::permute::source_index(shape.g, i % width)] += dy[i];
}

__global__ void layer_norm_forward(const float* x, const float* gamma, const float* beta, float* y, float* mean_out,
                                   float* rstd_out, std::size_t rows, std::size_t d, float eps) {
    const std::size_t r = global_index();
    if (r >= rows) return;
    const float* in = x + r * d;
    float mean = 0.0f;
    for (std::size_t j = 0; j < d; ++j) mean += in[j];
    mean /= static_cast<float>(d);
    float spread = 0.0f;
    for (std::size_t j = 0; j < d; ++j) {
        const float c = in[j] - mean;
        spread += c * c;
    }
    const float rstd = 1.0f / sqrtf(spread / static_cast<float>(d) + eps);
    mean_out[r] = mean;
    rstd_out[r] = rstd;
    for (std::size_t j = 0; j < d; ++j) y[r * d + j] = gamma[j] * (in[j] - mean) * rstd + beta[j];
}

__global__ void layer_norm_input_grad(const float* x, const float* gamma, const float* dy, const float* mean_in,
                                      const float* rstd_in, float* dx, std::size_t rows, std::size_t d) {
    const std::size_t r = global_index();
    if (r >= rows) return;
    const float mean = mean_in[r], rstd = rstd_in[r];
    float m1 = 0.0f, m2 = 0.0f;
    for (std::size_t j = 0; j < d; ++j) {
        const float xhat = (x[r * d + j] - mean) * rstd;
        const float dxhat = dy[r * d + j] * gamma[j];
        m1 += dxhat;
        m2 += dxhat * xhat;
    }
    m1 /= static_cast<float>(d);
    m2 /= static_cast<float>(d);
    for (std::size_t j = 0; j < d; ++j) {
        const float xhat = (x[r * d + j] - mean) * rstd;
        const float dxhat = dy[r * d + j] * gamma[j];
        dx[r * d + j] += rstd * (dxhat - m1 - xhat * m2);
    }
}

__global__ void layer_norm_param_grad(const float* x, const float* dy, const float* mean_in, const float* rstd_in,
                                      float* gamma_grad, float* beta_grad, std::size_t rows, std::size_t d) {
    const std::size_t j = global_index();
    if (j >= d) return;
    float sum_scale = 0.0f, sum_shift = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) {
        const float xhat = (x[r * d + j] - mean_in[r]) * rstd_in[r];
        sum_scale += dy[r * d + j] * xhat;
        sum_shift += dy[r * d + j];
    }
    gamma_grad[j] = sum_scale;
    beta_grad[j] = sum_shift;
}

__global__ void seq_pool_forward(const float* x, float* y, std::size_t batch, std::size_t t, std::size_t d, std::size_t mode) {
    const std::size_t i = global_index();
    if (i >= batch * d) return;
    const std::size_t b = i / d, j = i % d;
    float value = 0.0f;
    if (mode == 0) {
        for (std::size_t s = 0; s < t; ++s) value += x[(b * t + s) * d + j];
        value /= static_cast<float>(t);
    } else {
        value = x[(b * t + (mode == 1 ? 0 : t - 1)) * d + j];
    }
    y[i] = value;
}

__global__ void seq_pool_backward(const float* dy, float* dx, std::size_t batch, std::size_t t, std::size_t d, std::size_t mode) {
    const std::size_t i = global_index();
    if (i >= batch * t * d) return;
    const std::size_t j = i % d, s = (i / d) % t, b = i / (d * t);
    const float up = dy[b * d + j];
    if (mode == 0) dx[i] += up / static_cast<float>(t);
    else if (s == (mode == 1 ? 0 : t - 1)) dx[i] += up;
}

__global__ void attention_rows(const float* q, const float* k, const float* v, float* probs, float* context,
                               std::size_t batch, std::size_t t, std::size_t d, std::size_t heads, int causal) {
    const std::size_t task = global_index();
    if (task >= batch * heads * t) return;
    const std::size_t i = task % t, h = (task / t) % heads, b = task / (t * heads);
    const std::size_t dh = d / heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(dh));
    const float* qi = q + (b * t + i) * d + h * dh;
    float* prob = probs + ((b * heads + h) * t + i) * t;
    const std::size_t limit = causal ? i + 1 : t;
    float top = -3.402823466e38f;
    for (std::size_t j = 0; j < limit; ++j) {
        const float* kj = k + (b * t + j) * d + h * dh;
        float s = 0.0f;
        for (std::size_t e = 0; e < dh; ++e) s += qi[e] * kj[e];
        prob[j] = s * scale;
        if (prob[j] > top) top = prob[j];
    }
    float sum = 0.0f;
    for (std::size_t j = 0; j < limit; ++j) {
        prob[j] = expf(prob[j] - top);
        sum += prob[j];
    }
    for (std::size_t j = 0; j < limit; ++j) prob[j] /= sum;
    for (std::size_t j = limit; j < t; ++j) prob[j] = 0.0f;
    float* out = context + (b * t + i) * d + h * dh;
    for (std::size_t e = 0; e < dh; ++e) out[e] = 0.0f;
    for (std::size_t j = 0; j < limit; ++j) {
        const float* vj = v + (b * t + j) * d + h * dh;
        for (std::size_t e = 0; e < dh; ++e) out[e] += prob[j] * vj[e];
    }
}

__global__ void attention_back_rows(const float* probs, const float* dctx, const float* k, const float* v, float* dscore,
                                    float* dq, std::size_t batch, std::size_t t, std::size_t d, std::size_t heads, int causal) {
    const std::size_t task = global_index();
    if (task >= batch * heads * t) return;
    const std::size_t i = task % t, h = (task / t) % heads, b = task / (t * heads);
    const std::size_t dh = d / heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(dh));
    const float* prob = probs + ((b * heads + h) * t + i) * t;
    float* ds = dscore + ((b * heads + h) * t + i) * t;
    const float* dc = dctx + (b * t + i) * d + h * dh;
    const std::size_t limit = causal ? i + 1 : t;
    float weighted = 0.0f;
    for (std::size_t j = 0; j < limit; ++j) {
        const float* vj = v + (b * t + j) * d + h * dh;
        float s = 0.0f;
        for (std::size_t e = 0; e < dh; ++e) s += dc[e] * vj[e];
        ds[j] = s;
        weighted += prob[j] * s;
    }
    float* dqi = dq + (b * t + i) * d + h * dh;
    for (std::size_t e = 0; e < dh; ++e) dqi[e] = 0.0f;
    for (std::size_t j = 0; j < limit; ++j) {
        ds[j] = prob[j] * (ds[j] - weighted) * scale;
        const float* kj = k + (b * t + j) * d + h * dh;
        for (std::size_t e = 0; e < dh; ++e) dqi[e] += ds[j] * kj[e];
    }
    for (std::size_t j = limit; j < t; ++j) ds[j] = 0.0f;
}

__global__ void attention_back_keys(const float* probs, const float* dscore, const float* dctx, const float* q, float* dk,
                                    float* dv, std::size_t batch, std::size_t t, std::size_t d, std::size_t heads) {
    const std::size_t index = global_index();
    if (index >= batch * t * d) return;
    const std::size_t col = index % d, j = (index / d) % t, b = index / (d * t);
    const std::size_t dh = d / heads, h = col / dh;
    float key_sum = 0.0f, value_sum = 0.0f;
    for (std::size_t i = 0; i < t; ++i) {
        const std::size_t at = ((b * heads + h) * t + i) * t + j;
        key_sum += dscore[at] * q[(b * t + i) * d + col];
        value_sum += probs[at] * dctx[(b * t + i) * d + col];
    }
    dk[index] = key_sum;
    dv[index] = value_sum;
}

__global__ void context_gather(const float* tap, float* out, std::size_t batch, std::size_t width, std::size_t offset,
                               std::size_t used) {
    const std::size_t i = global_index();
    if (i >= batch * used) return;
    out[i] = tap[(i / used) * width + offset + i % used];
}

__global__ void context_scatter_add(const float* source, float* tap_delta, std::size_t batch, std::size_t width,
                                    std::size_t offset, std::size_t used) {
    const std::size_t i = global_index();
    if (i >= batch * used) return;
    tap_delta[(i / used) * width + offset + i % used] += source[i];
}

__global__ void cross_attention_rows(const float* q, const float* k, const float* v, float* probs, float* context,
                                     std::size_t batch, std::size_t tq, std::size_t tk, std::size_t d, std::size_t heads) {
    const std::size_t task = global_index();
    if (task >= batch * heads * tq) return;
    const std::size_t i = task % tq, h = (task / tq) % heads, b = task / (tq * heads);
    const std::size_t dh = d / heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(dh));
    const float* qi = q + (b * tq + i) * d + h * dh;
    float* prob = probs + ((b * heads + h) * tq + i) * tk;
    float top = -3.402823466e38f;
    for (std::size_t j = 0; j < tk; ++j) {
        const float* kj = k + (b * tk + j) * d + h * dh;
        float s = 0.0f;
        for (std::size_t e = 0; e < dh; ++e) s += qi[e] * kj[e];
        prob[j] = s * scale;
        if (prob[j] > top) top = prob[j];
    }
    float sum = 0.0f;
    for (std::size_t j = 0; j < tk; ++j) {
        prob[j] = expf(prob[j] - top);
        sum += prob[j];
    }
    for (std::size_t j = 0; j < tk; ++j) prob[j] /= sum;
    float* out = context + (b * tq + i) * d + h * dh;
    for (std::size_t e = 0; e < dh; ++e) out[e] = 0.0f;
    for (std::size_t j = 0; j < tk; ++j) {
        const float* vj = v + (b * tk + j) * d + h * dh;
        for (std::size_t e = 0; e < dh; ++e) out[e] += prob[j] * vj[e];
    }
}

__global__ void cross_attention_back_rows(const float* probs, const float* dctx, const float* k, const float* v,
                                          float* dscore, float* dq, std::size_t batch, std::size_t tq, std::size_t tk,
                                          std::size_t d, std::size_t heads) {
    const std::size_t task = global_index();
    if (task >= batch * heads * tq) return;
    const std::size_t i = task % tq, h = (task / tq) % heads, b = task / (tq * heads);
    const std::size_t dh = d / heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(dh));
    const float* prob = probs + ((b * heads + h) * tq + i) * tk;
    float* ds = dscore + ((b * heads + h) * tq + i) * tk;
    const float* dc = dctx + (b * tq + i) * d + h * dh;
    float weighted = 0.0f;
    for (std::size_t j = 0; j < tk; ++j) {
        const float* vj = v + (b * tk + j) * d + h * dh;
        float s = 0.0f;
        for (std::size_t e = 0; e < dh; ++e) s += dc[e] * vj[e];
        ds[j] = s;
        weighted += prob[j] * s;
    }
    float* dqi = dq + (b * tq + i) * d + h * dh;
    for (std::size_t e = 0; e < dh; ++e) dqi[e] = 0.0f;
    for (std::size_t j = 0; j < tk; ++j) {
        ds[j] = prob[j] * (ds[j] - weighted) * scale;
        const float* kj = k + (b * tk + j) * d + h * dh;
        for (std::size_t e = 0; e < dh; ++e) dqi[e] += ds[j] * kj[e];
    }
}

__global__ void cross_attention_back_keys(const float* probs, const float* dscore, const float* dctx, const float* q,
                                          float* dk, float* dv, std::size_t batch, std::size_t tq, std::size_t tk,
                                          std::size_t d, std::size_t heads) {
    const std::size_t index = global_index();
    if (index >= batch * tk * d) return;
    const std::size_t col = index % d, j = (index / d) % tk, b = index / (d * tk);
    const std::size_t dh = d / heads, h = col / dh;
    float key_sum = 0.0f, value_sum = 0.0f;
    for (std::size_t i = 0; i < tq; ++i) {
        const std::size_t at = ((b * heads + h) * tq + i) * tk + j;
        key_sum += dscore[at] * q[(b * tq + i) * d + col];
        value_sum += probs[at] * dctx[(b * tq + i) * d + col];
    }
    dk[index] = key_sum;
    dv[index] = value_sum;
}

struct ConvShape {
    int batch, channels, frames, height, width, out_channels, kernel_t, kernel, stride_t, stride, pad_t, pad;
    int out_frames, out_height, out_width;
};

__global__ void conv_forward(const float* x, const float* w, const float* bias, float* y, ConvShape s) {
    const long long total = static_cast<long long>(s.batch) * s.out_channels * s.out_frames * s.out_height * s.out_width;
    const long long index = static_cast<long long>(global_index());
    if (index >= total) return;
    long long rest = index;
    const int ow = static_cast<int>(rest % s.out_width);
    rest /= s.out_width;
    const int oh = static_cast<int>(rest % s.out_height);
    rest /= s.out_height;
    const int ot = static_cast<int>(rest % s.out_frames);
    rest /= s.out_frames;
    const int o = static_cast<int>(rest % s.out_channels);
    const int b = static_cast<int>(rest / s.out_channels);
    float sum = bias[o];
    for (int c = 0; c < s.channels; ++c) {
        for (int kt = 0; kt < s.kernel_t; ++kt) {
            const int it = ot * s.stride_t + kt - s.pad_t;
            if (it < 0 || it >= s.frames) continue;
            for (int ki = 0; ki < s.kernel; ++ki) {
                const int ih = oh * s.stride + ki - s.pad;
                if (ih < 0 || ih >= s.height) continue;
                for (int kj = 0; kj < s.kernel; ++kj) {
                    const int iw = ow * s.stride + kj - s.pad;
                    if (iw < 0 || iw >= s.width) continue;
                    const long long weight_at = ((static_cast<long long>(o) * s.channels + c) * s.kernel_t + kt) * s.kernel * s.kernel +
                                                static_cast<long long>(ki) * s.kernel + kj;
                    const long long input_at = (((static_cast<long long>(b) * s.channels + c) * s.frames + it) * s.height + ih) * s.width + iw;
                    sum += w[weight_at] * x[input_at];
                }
            }
        }
    }
    y[index] = sum;
}

__global__ void conv_weight_grad(const float* x, const float* dz, float* gw, ConvShape s) {
    const long long total = static_cast<long long>(s.out_channels) * s.channels * s.kernel_t * s.kernel * s.kernel;
    const long long index = static_cast<long long>(global_index());
    if (index >= total) return;
    long long rest = index;
    const int kj = static_cast<int>(rest % s.kernel);
    rest /= s.kernel;
    const int ki = static_cast<int>(rest % s.kernel);
    rest /= s.kernel;
    const int kt = static_cast<int>(rest % s.kernel_t);
    rest /= s.kernel_t;
    const int c = static_cast<int>(rest % s.channels);
    const int o = static_cast<int>(rest / s.channels);
    float sum = 0.0f;
    for (int b = 0; b < s.batch; ++b) {
        for (int ot = 0; ot < s.out_frames; ++ot) {
            const int it = ot * s.stride_t + kt - s.pad_t;
            if (it < 0 || it >= s.frames) continue;
            for (int oh = 0; oh < s.out_height; ++oh) {
                const int ih = oh * s.stride + ki - s.pad;
                if (ih < 0 || ih >= s.height) continue;
                for (int ow = 0; ow < s.out_width; ++ow) {
                    const int iw = ow * s.stride + kj - s.pad;
                    if (iw < 0 || iw >= s.width) continue;
                    const long long up_at = (((static_cast<long long>(b) * s.out_channels + o) * s.out_frames + ot) * s.out_height + oh) * s.out_width + ow;
                    const long long input_at = (((static_cast<long long>(b) * s.channels + c) * s.frames + it) * s.height + ih) * s.width + iw;
                    sum += dz[up_at] * x[input_at];
                }
            }
        }
    }
    gw[index] = sum;
}

__global__ void conv_bias_grad(const float* dz, float* gb, ConvShape s) {
    const int o = static_cast<int>(global_index());
    if (o >= s.out_channels) return;
    const long long plane = static_cast<long long>(s.out_frames) * s.out_height * s.out_width;
    float sum = 0.0f;
    for (int b = 0; b < s.batch; ++b) {
        const float* up = dz + (static_cast<long long>(b) * s.out_channels + o) * plane;
        for (long long i = 0; i < plane; ++i) sum += up[i];
    }
    gb[o] = sum;
}

__global__ void conv_input_grad(const float* w, const float* dz, float* dx, ConvShape s) {
    const long long total = static_cast<long long>(s.batch) * s.channels * s.frames * s.height * s.width;
    const long long index = static_cast<long long>(global_index());
    if (index >= total) return;
    long long rest = index;
    const int iw = static_cast<int>(rest % s.width);
    rest /= s.width;
    const int ih = static_cast<int>(rest % s.height);
    rest /= s.height;
    const int it = static_cast<int>(rest % s.frames);
    rest /= s.frames;
    const int c = static_cast<int>(rest % s.channels);
    const int b = static_cast<int>(rest / s.channels);
    float sum = 0.0f;
    for (int o = 0; o < s.out_channels; ++o) {
        for (int kt = 0; kt < s.kernel_t; ++kt) {
            const int span_t = it + s.pad_t - kt;
            if (span_t < 0 || span_t % s.stride_t != 0) continue;
            const int ot = span_t / s.stride_t;
            if (ot >= s.out_frames) continue;
            for (int ki = 0; ki < s.kernel; ++ki) {
                const int span_h = ih + s.pad - ki;
                if (span_h < 0 || span_h % s.stride != 0) continue;
                const int oh = span_h / s.stride;
                if (oh >= s.out_height) continue;
                for (int kj = 0; kj < s.kernel; ++kj) {
                    const int span_w = iw + s.pad - kj;
                    if (span_w < 0 || span_w % s.stride != 0) continue;
                    const int ow = span_w / s.stride;
                    if (ow >= s.out_width) continue;
                    const long long weight_at = ((static_cast<long long>(o) * s.channels + c) * s.kernel_t + kt) * s.kernel * s.kernel +
                                                static_cast<long long>(ki) * s.kernel + kj;
                    const long long up_at = (((static_cast<long long>(b) * s.out_channels + o) * s.out_frames + ot) * s.out_height + oh) * s.out_width + ow;
                    sum += w[weight_at] * dz[up_at];
                }
            }
        }
    }
    dx[index] += sum;
}

struct PoolShape {
    int planes, height, width, kernel, stride, out_height, out_width;
};

__global__ void pool_forward(const float* x, float* y, PoolShape s, int use_max) {
    const long long total = static_cast<long long>(s.planes) * s.out_height * s.out_width;
    const long long index = static_cast<long long>(global_index());
    if (index >= total) return;
    const int ow = static_cast<int>(index % s.out_width);
    const int oh = static_cast<int>((index / s.out_width) % s.out_height);
    const long long plane = index / (static_cast<long long>(s.out_width) * s.out_height);
    const float* in = x + plane * s.height * s.width;
    float best = -3.402823466e38f, sum = 0.0f;
    for (int i = 0; i < s.kernel; ++i) {
        for (int j = 0; j < s.kernel; ++j) {
            const float value = in[(oh * s.stride + i) * s.width + ow * s.stride + j];
            sum += value;
            if (value > best) best = value;
        }
    }
    y[index] = use_max ? best : sum / static_cast<float>(s.kernel * s.kernel);
}

__global__ void pool_backward(const float* x, const float* dy, float* dx, PoolShape s, int use_max) {
    const long long total = static_cast<long long>(s.planes) * s.height * s.width;
    const long long index = static_cast<long long>(global_index());
    if (index >= total) return;
    const int iw = static_cast<int>(index % s.width);
    const int ih = static_cast<int>((index / s.width) % s.height);
    const long long plane = index / (static_cast<long long>(s.width) * s.height);
    const float* in = x + plane * s.height * s.width;
    const float* up = dy + plane * s.out_height * s.out_width;
    int first_h = ih - s.kernel + 1;
    first_h = first_h <= 0 ? 0 : (first_h + s.stride - 1) / s.stride;
    int last_h = ih / s.stride;
    if (last_h > s.out_height - 1) last_h = s.out_height - 1;
    int first_w = iw - s.kernel + 1;
    first_w = first_w <= 0 ? 0 : (first_w + s.stride - 1) / s.stride;
    int last_w = iw / s.stride;
    if (last_w > s.out_width - 1) last_w = s.out_width - 1;
    const float inverse = 1.0f / static_cast<float>(s.kernel * s.kernel);
    float sum = 0.0f;
    for (int oh = first_h; oh <= last_h; ++oh) {
        for (int ow = first_w; ow <= last_w; ++ow) {
            if (!use_max) {
                sum += up[oh * s.out_width + ow] * inverse;
                continue;
            }
            float best = -3.402823466e38f;
            int where = -1;
            for (int i = 0; i < s.kernel; ++i) {
                for (int j = 0; j < s.kernel; ++j) {
                    const int at = (oh * s.stride + i) * s.width + ow * s.stride + j;
                    if (in[at] > best) {
                        best = in[at];
                        where = at;
                    }
                }
            }
            if (where == ih * s.width + iw) sum += up[oh * s.out_width + ow];
        }
    }
    dx[index] += sum;
}

__global__ void fusion_gather(const float* x, float* tap, std::size_t batch, std::size_t row_in, std::size_t offset,
                              std::size_t width) {
    const std::size_t i = global_index();
    if (i >= batch * width) return;
    const std::size_t b = i / width, j = i % width;
    tap[i] = x[b * row_in + offset + j];
}

__global__ void fusion_scatter(const float* result, const float* x, float* y, std::size_t batch, std::size_t row_in,
                               std::size_t mask_at, std::size_t offset, std::size_t width, std::size_t row_out) {
    const std::size_t i = global_index();
    if (i >= batch * width) return;
    const std::size_t b = i / width, j = i % width;
    y[b * row_out + offset + j] = x[b * row_in + mask_at] * result[i];
}

__global__ void fusion_top_grad(const float* dy, const float* x, float* top, std::size_t batch, std::size_t row_in,
                                std::size_t mask_at, std::size_t offset, std::size_t width, std::size_t row_out) {
    const std::size_t i = global_index();
    if (i >= batch * width) return;
    const std::size_t b = i / width, j = i % width;
    top[i] += x[b * row_in + mask_at] * dy[b * row_out + offset + j];
}
