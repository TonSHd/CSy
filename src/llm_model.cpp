#include "llm_model.hpp"
#include "ai_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace csy {
namespace llm {

namespace {

using DotFn = float (*)(const unsigned char*, const float*, std::size_t);

float dot_f32(const unsigned char* row, const float* x, std::size_t n) {
    const float* w = reinterpret_cast<const float*>(row);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a0 += w[i] * x[i];
        a1 += w[i + 1] * x[i + 1];
        a2 += w[i + 2] * x[i + 2];
        a3 += w[i + 3] * x[i + 3];
    }
    float tail = 0;
    for (; i < n; ++i) tail += w[i] * x[i];
    return ((a0 + a1) + (a2 + a3)) + tail;
}

float dot_bf16_scalar(const unsigned char* row, const float* x, std::size_t n) {
    const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a0 += bf16_to_float(w[i]) * x[i];
        a1 += bf16_to_float(w[i + 1]) * x[i + 1];
        a2 += bf16_to_float(w[i + 2]) * x[i + 2];
        a3 += bf16_to_float(w[i + 3]) * x[i + 3];
    }
    float tail = 0;
    for (; i < n; ++i) tail += bf16_to_float(w[i]) * x[i];
    return ((a0 + a1) + (a2 + a3)) + tail;
}

float dot_f16_scalar(const unsigned char* row, const float* x, std::size_t n) {
    const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
    float acc = 0;
    for (std::size_t i = 0; i < n; ++i) acc += f16_to_float(w[i]) * x[i];
    return acc;
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) float dot_bf16_avx2(const unsigned char* row, const float* x, std::size_t n) {
    const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw0), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw1), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    const __m256 total = _mm256_add_ps(acc0, acc1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float result = _mm_cvtss_f32(sum);
    float tail = 0;
    for (; i < n; ++i) tail += bf16_to_float(w[i]) * x[i];
    return result + tail;
}

bool cpu_has_avx2() {
    static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return yes;
}
#endif

DotFn dot_for(DType dtype) {
    switch (dtype) {
        case DType::F32: return dot_f32;
        case DType::F16: return dot_f16_scalar;
        case DType::BF16:
#if defined(__x86_64__)
            if (cpu_has_avx2()) return dot_bf16_avx2;
#endif
            return dot_bf16_scalar;
        default: throw std::runtime_error("matrix has a data type that is not F32, F16 or BF16");
    }
}

std::size_t element_bytes(DType dtype) { return dtype == DType::F32 ? 4 : 2; }

void matvec(const Matrix& w, const float* x, float* y, unsigned threads) {
    const DotFn fn = dot_for(w.dtype);
    const std::size_t stride = w.cols * element_bytes(w.dtype);
    const std::size_t block = 8;
    const std::size_t tasks = (w.rows + block - 1) / block;
    const unsigned use = (w.rows * w.cols >= 200000) ? threads : 1;
    const std::size_t rows = w.rows;
    const std::size_t cols = w.cols;
    const unsigned char* base = w.data;
    auto body = [&](std::size_t t) {
        const std::size_t r0 = t * block;
        const std::size_t r1 = std::min(r0 + block, rows);
        for (std::size_t r = r0; r < r1; ++r) y[r] = fn(base + r * stride, x, cols);
    };
    aik::parallel_for(tasks, use, body);
}

void embed_row(const Matrix& m, std::size_t row, float* out) {
    const std::size_t stride = m.cols * element_bytes(m.dtype);
    const unsigned char* p = m.data + row * stride;
    for (std::size_t i = 0; i < m.cols; ++i) {
        if (m.dtype == DType::F32) {
            float v;
            std::memcpy(&v, p + i * 4, 4);
            out[i] = v;
        } else {
            unsigned short bits;
            std::memcpy(&bits, p + i * 2, 2);
            out[i] = m.dtype == DType::BF16 ? bf16_to_float(bits) : f16_to_float(bits);
        }
    }
}

void rmsnorm_centered(const float* x, const std::vector<float>& w, float* out, std::size_t n, float eps) {
    double ss = 0;
    for (std::size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }
float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }
float softplus(float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); }

constexpr std::size_t kMaxHeadWidth = 512;

}

void Model::load(const std::string& dir) {
    config_ = load_config(dir);
    const Config& c = config_;
    if (c.conv_kernel < 2) throw std::runtime_error("linear_conv_kernel_dim must be at least 2");
    if (c.lin_key_dim > kMaxHeadWidth || c.lin_value_dim > kMaxHeadWidth) {
        throw std::runtime_error("linear attention head sizes above 512 are not supported");
    }
    store_.open(dir);

    std::string prefix;
    bool found = false;
    const std::string suffix = "embed_tokens.weight";
    for (const std::string& name : store_.names()) {
        if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0 &&
            name.find("visual") == std::string::npos && name.find("mtp") == std::string::npos) {
            prefix = name.substr(0, name.size() - suffix.size());
            found = true;
            break;
        }
    }
    if (!found) throw std::runtime_error("no embed_tokens.weight in the safetensors files");

    parameter_bytes_ = 0;
    auto matrix = [&](const std::string& name, std::size_t rows, std::size_t cols) {
        const Tensor* t = store_.find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        if (t->dtype == DType::Other) throw std::runtime_error("tensor " + name + " is not F32, F16 or BF16");
        if (t->shape.size() != 2 || (rows != 0 && t->shape[0] != rows) || t->shape[1] != cols) {
            throw std::runtime_error("tensor " + name + " has an unexpected shape");
        }
        Matrix m;
        m.data = t->data;
        m.dtype = t->dtype;
        m.rows = t->shape[0];
        m.cols = t->shape[1];
        parameter_bytes_ += t->bytes;
        return m;
    };
    auto vector_of = [&](const std::string& name, std::size_t n) {
        const Tensor* t = store_.find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        if (t->elements() != n) throw std::runtime_error("tensor " + name + " has an unexpected size");
        parameter_bytes_ += t->bytes;
        return tensor_to_floats(*t);
    };

    embed_ = matrix(prefix + "embed_tokens.weight", 0, c.hidden);
    final_norm_ = vector_of(prefix + "norm.weight", c.hidden);
    if (store_.find("lm_head.weight")) head_ = matrix("lm_head.weight", 0, c.hidden);
    else head_ = embed_;

    layers_.assign(c.layers, LayerWeights());
    state_.assign(c.layers, LayerState());
    for (std::size_t i = 0; i < c.layers; ++i) {
        const std::string base = prefix + "layers." + std::to_string(i) + ".";
        LayerWeights& w = layers_[i];
        w.full = c.full_attention[i];
        w.input_norm = vector_of(base + "input_layernorm.weight", c.hidden);
        w.post_norm = vector_of(base + "post_attention_layernorm.weight", c.hidden);
        w.gate_proj = matrix(base + "mlp.gate_proj.weight", c.intermediate, c.hidden);
        w.up_proj = matrix(base + "mlp.up_proj.weight", c.intermediate, c.hidden);
        w.down_proj = matrix(base + "mlp.down_proj.weight", c.hidden, c.intermediate);
        if (w.full) {
            w.q_proj = matrix(base + "self_attn.q_proj.weight", c.heads * c.head_dim * 2, c.hidden);
            w.k_proj = matrix(base + "self_attn.k_proj.weight", c.kv_heads * c.head_dim, c.hidden);
            w.v_proj = matrix(base + "self_attn.v_proj.weight", c.kv_heads * c.head_dim, c.hidden);
            w.o_proj = matrix(base + "self_attn.o_proj.weight", c.hidden, c.heads * c.head_dim);
            w.q_norm = vector_of(base + "self_attn.q_norm.weight", c.head_dim);
            w.k_norm = vector_of(base + "self_attn.k_norm.weight", c.head_dim);
        } else {
            w.in_qkv = matrix(base + "linear_attn.in_proj_qkv.weight", c.conv_dim(), c.hidden);
            w.in_z = matrix(base + "linear_attn.in_proj_z.weight", c.value_dim(), c.hidden);
            w.in_b = matrix(base + "linear_attn.in_proj_b.weight", c.lin_value_heads, c.hidden);
            w.in_a = matrix(base + "linear_attn.in_proj_a.weight", c.lin_value_heads, c.hidden);
            w.out_proj = matrix(base + "linear_attn.out_proj.weight", c.hidden, c.value_dim());
            w.conv = vector_of(base + "linear_attn.conv1d.weight", c.conv_dim() * c.conv_kernel);
            w.dt_bias = vector_of(base + "linear_attn.dt_bias", c.lin_value_heads);
            w.a_log = vector_of(base + "linear_attn.A_log", c.lin_value_heads);
            w.gated_norm = vector_of(base + "linear_attn.norm.weight", c.lin_value_dim);
        }
    }

    threads_ = std::max(1u, aik::default_pool_threads());
    if (const char* env = std::getenv("CSY_LLM_THREADS")) {
        char* end = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && value >= 1 && value <= 1024) threads_ = static_cast<unsigned>(value);
    }
    const std::size_t hd = c.head_dim;
    x_.assign(c.hidden, 0.0f);
    h_.assign(c.hidden, 0.0f);
    y_.assign(c.hidden, 0.0f);
    qkv_.assign(c.conv_dim(), 0.0f);
    z_.assign(c.value_dim(), 0.0f);
    b_.assign(c.lin_value_heads, 0.0f);
    a_.assign(c.lin_value_heads, 0.0f);
    conv_out_.assign(c.conv_dim(), 0.0f);
    core_.assign(c.value_dim(), 0.0f);
    gated_.assign(c.value_dim(), 0.0f);
    qg_.assign(c.heads * hd * 2, 0.0f);
    kk_.assign(c.kv_heads * hd, 0.0f);
    vv_.assign(c.kv_heads * hd, 0.0f);
    attn_.assign(c.heads * hd, 0.0f);
    gate_.assign(c.intermediate, 0.0f);
    up_.assign(c.intermediate, 0.0f);
    act_.assign(c.intermediate, 0.0f);
    logits_.assign(head_.rows, 0.0f);
    reset();
}

void Model::reset() {
    const Config& c = config_;
    position_ = 0;
    for (std::size_t i = 0; i < state_.size(); ++i) {
        LayerState& s = state_[i];
        if (layers_[i].full) {
            s.keys.clear();
            s.values.clear();
        } else {
            s.conv.assign(c.conv_dim() * (c.conv_kernel - 1), 0.0f);
            s.recurrent.assign(c.lin_value_heads * c.lin_key_dim * c.lin_value_dim, 0.0f);
        }
    }
}

void Model::mixer_linear(std::size_t li, const float* h, float* y) {
    const Config& c = config_;
    LayerWeights& w = layers_[li];
    LayerState& s = state_[li];
    const std::size_t kd = c.lin_key_dim;
    const std::size_t vd = c.lin_value_dim;
    const std::size_t kh = c.lin_key_heads;
    const std::size_t vh = c.lin_value_heads;
    const std::size_t key_dim = kh * kd;
    const std::size_t conv_dim = c.conv_dim();
    const std::size_t K = c.conv_kernel;

    matvec(w.in_qkv, h, qkv_.data(), threads_);
    matvec(w.in_z, h, z_.data(), threads_);
    matvec(w.in_b, h, b_.data(), threads_);
    matvec(w.in_a, h, a_.data(), threads_);

    for (std::size_t ch = 0; ch < conv_dim; ++ch) {
        float* st = s.conv.data() + ch * (K - 1);
        const float* wt = w.conv.data() + ch * K;
        float acc = 0;
        for (std::size_t j = 0; j + 1 < K; ++j) acc += wt[j] * st[j];
        acc += wt[K - 1] * qkv_[ch];
        for (std::size_t j = 0; j + 2 < K; ++j) st[j] = st[j + 1];
        st[K - 2] = qkv_[ch];
        conv_out_[ch] = silu(acc);
    }

    const float* qall = conv_out_.data();
    const float* kall = qall + key_dim;
    const float* vall = kall + key_dim;
    const std::size_t rep = vh / kh;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kd));
    const float eps = c.eps;
    float* recurrent = s.recurrent.data();
    float* core = core_.data();
    float* gated = gated_.data();
    const float* zv = z_.data();
    const float* bv = b_.data();
    const float* av = a_.data();
    const std::vector<float>& a_log = w.a_log;
    const std::vector<float>& dt_bias = w.dt_bias;
    const std::vector<float>& gnorm = w.gated_norm;

    auto head_body = [&](std::size_t hd_index) {
        const std::size_t kg = hd_index / rep;
        float qn[kMaxHeadWidth];
        float kn[kMaxHeadWidth];
        float kvmem[kMaxHeadWidth];
        float delta[kMaxHeadWidth];
        const float* qs = qall + kg * kd;
        const float* ks = kall + kg * kd;
        float qss = 0, kss = 0;
        for (std::size_t i = 0; i < kd; ++i) {
            qss += qs[i] * qs[i];
            kss += ks[i] * ks[i];
        }
        const float qinv = (1.0f / std::sqrt(qss + 1e-6f)) * q_scale;
        const float kinv = 1.0f / std::sqrt(kss + 1e-6f);
        for (std::size_t i = 0; i < kd; ++i) {
            qn[i] = qs[i] * qinv;
            kn[i] = ks[i] * kinv;
        }
        const float beta = sigmoid(bv[hd_index]);
        const float g = -std::exp(a_log[hd_index]) * softplus(av[hd_index] + dt_bias[hd_index]);
        const float decay = std::exp(g);
        float* S = recurrent + hd_index * kd * vd;
        const float* vs = vall + hd_index * vd;
        for (std::size_t i = 0; i < kd * vd; ++i) S[i] *= decay;
        for (std::size_t i = 0; i < vd; ++i) kvmem[i] = 0.0f;
        for (std::size_t k = 0; k < kd; ++k) {
            const float kc = kn[k];
            const float* row = S + k * vd;
            for (std::size_t i = 0; i < vd; ++i) kvmem[i] += row[i] * kc;
        }
        for (std::size_t i = 0; i < vd; ++i) delta[i] = (vs[i] - kvmem[i]) * beta;
        for (std::size_t k = 0; k < kd; ++k) {
            const float kc = kn[k];
            float* row = S + k * vd;
            for (std::size_t i = 0; i < vd; ++i) row[i] += kc * delta[i];
        }
        float* o = core + hd_index * vd;
        for (std::size_t i = 0; i < vd; ++i) o[i] = 0.0f;
        for (std::size_t k = 0; k < kd; ++k) {
            const float qc = qn[k];
            const float* row = S + k * vd;
            for (std::size_t i = 0; i < vd; ++i) o[i] += row[i] * qc;
        }
        double ss = 0;
        for (std::size_t i = 0; i < vd; ++i) ss += static_cast<double>(o[i]) * o[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(vd) + eps));
        for (std::size_t i = 0; i < vd; ++i) {
            gated[hd_index * vd + i] = (o[i] * inv) * gnorm[i] * silu(zv[hd_index * vd + i]);
        }
    };
    aik::parallel_for(vh, threads_, head_body);

    matvec(w.out_proj, gated_.data(), y, threads_);
}

void Model::mixer_full(std::size_t li, const float* h, float* y) {
    const Config& c = config_;
    LayerWeights& w = layers_[li];
    LayerState& s = state_[li];
    const std::size_t hd = c.head_dim;
    const std::size_t H = c.heads;
    const std::size_t KV = c.kv_heads;
    const std::size_t rd = c.rope_dim();
    const std::size_t half = rd / 2;

    matvec(w.q_proj, h, qg_.data(), threads_);
    matvec(w.k_proj, h, kk_.data(), threads_);
    matvec(w.v_proj, h, vv_.data(), threads_);

    for (std::size_t i = 0; i < H; ++i) {
        float* q = qg_.data() + i * hd * 2;
        rmsnorm_centered(q, w.q_norm, q, hd, c.eps);
    }
    for (std::size_t i = 0; i < KV; ++i) {
        float* k = kk_.data() + i * hd;
        rmsnorm_centered(k, w.k_norm, k, hd, c.eps);
    }

    std::vector<float> cosv(half), sinv(half);
    for (std::size_t i = 0; i < half; ++i) {
        const double freq = std::pow(c.rope_theta, -2.0 * static_cast<double>(i) / static_cast<double>(rd));
        const double angle = static_cast<double>(position_) * freq;
        cosv[i] = static_cast<float>(std::cos(angle));
        sinv[i] = static_cast<float>(std::sin(angle));
    }
    auto rotate = [&](float* v) {
        for (std::size_t i = 0; i < half; ++i) {
            const float x1 = v[i];
            const float x2 = v[i + half];
            v[i] = x1 * cosv[i] - x2 * sinv[i];
            v[i + half] = x2 * cosv[i] + x1 * sinv[i];
        }
    };
    for (std::size_t i = 0; i < H; ++i) rotate(qg_.data() + i * hd * 2);
    for (std::size_t i = 0; i < KV; ++i) rotate(kk_.data() + i * hd);

    s.keys.insert(s.keys.end(), kk_.begin(), kk_.end());
    s.values.insert(s.values.end(), vv_.begin(), vv_.end());

    const std::size_t T = position_ + 1;
    const std::size_t group = H / KV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> scores(H * T);
    const float* keys = s.keys.data();
    const float* values = s.values.data();
    const float* qbase = qg_.data();
    float* out = attn_.data();
    float* sc_base = scores.data();

    auto head_body = [&](std::size_t hh) {
        const std::size_t kvh = hh / group;
        const float* q = qbase + hh * hd * 2;
        const float* gate = q + hd;
        float* sc = sc_base + hh * T;
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < T; ++j) {
            const float* kp = keys + (j * KV + kvh) * hd;
            float d = 0;
            for (std::size_t i = 0; i < hd; ++i) d += q[i] * kp[i];
            d *= scale;
            sc[j] = d;
            if (d > maxv) maxv = d;
        }
        float sum = 0;
        for (std::size_t j = 0; j < T; ++j) {
            sc[j] = std::exp(sc[j] - maxv);
            sum += sc[j];
        }
        float* o = out + hh * hd;
        for (std::size_t i = 0; i < hd; ++i) o[i] = 0.0f;
        for (std::size_t j = 0; j < T; ++j) {
            const float p = sc[j] / sum;
            const float* vp = values + (j * KV + kvh) * hd;
            for (std::size_t i = 0; i < hd; ++i) o[i] += p * vp[i];
        }
        for (std::size_t i = 0; i < hd; ++i) o[i] *= sigmoid(gate[i]);
    };
    aik::parallel_for(H, threads_, head_body);

    matvec(w.o_proj, attn_.data(), y, threads_);
}

void Model::mlp(std::size_t li, const float* h, float* y) {
    LayerWeights& w = layers_[li];
    matvec(w.gate_proj, h, gate_.data(), threads_);
    matvec(w.up_proj, h, up_.data(), threads_);
    const std::size_t n = config_.intermediate;
    for (std::size_t i = 0; i < n; ++i) act_[i] = silu(gate_[i]) * up_[i];
    matvec(w.down_proj, act_.data(), y, threads_);
}

const std::vector<float>& Model::step(long long token, bool want_logits) {
    const Config& c = config_;
    if (token < 0 || static_cast<std::size_t>(token) >= embed_.rows) {
        throw std::runtime_error("token id " + std::to_string(token) + " is outside the embedding table");
    }
    if (position_ >= c.max_context) {
        throw std::runtime_error("the context is full (" + std::to_string(c.max_context) + " tokens)");
    }
    embed_row(embed_, static_cast<std::size_t>(token), x_.data());
    for (std::size_t i = 0; i < c.layers; ++i) {
        LayerWeights& w = layers_[i];
        rmsnorm_centered(x_.data(), w.input_norm, h_.data(), c.hidden, c.eps);
        if (w.full) mixer_full(i, h_.data(), y_.data());
        else mixer_linear(i, h_.data(), y_.data());
        for (std::size_t k = 0; k < c.hidden; ++k) x_[k] += y_[k];
        rmsnorm_centered(x_.data(), w.post_norm, h_.data(), c.hidden, c.eps);
        mlp(i, h_.data(), y_.data());
        for (std::size_t k = 0; k < c.hidden; ++k) x_[k] += y_[k];
        if (trace_) trace_->push_back(x_);
    }
    ++position_;
    if (want_logits) {
        rmsnorm_centered(x_.data(), final_norm_, h_.data(), c.hidden, c.eps);
        matvec(head_, h_.data(), logits_.data(), threads_);
    }
    return logits_;
}

namespace {

std::uint64_t splitmix(std::uint64_t& z) {
    z += 0x9E3779B97F4A7C15ULL;
    std::uint64_t x = z;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

}

Sampler::Sampler(const SamplerOptions& options) : options_(options) {
    std::uint64_t z = options.seed;
    for (int i = 0; i < 4; ++i) state_[i] = splitmix(z);
}

std::uint64_t Sampler::next() {
    const std::uint64_t result = rotl(state_[1] * 5, 7) * 9;
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
}

long long Sampler::pick(const std::vector<float>& logits, std::size_t limit) {
    limit = std::min(limit, logits.size());
    if (limit == 0) throw std::runtime_error("the model produced no logits");
    if (options_.temperature <= 0.0) {
        std::size_t best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < limit; ++i) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        return static_cast<long long>(best);
    }
    std::vector<std::pair<float, std::size_t>> cand;
    const bool need_sort = options_.top_k > 0 || options_.top_p < 1.0;
    cand.reserve(limit);
    for (std::size_t i = 0; i < limit; ++i) {
        if (std::isfinite(logits[i])) cand.emplace_back(logits[i], i);
    }
    if (cand.empty()) throw std::runtime_error("every logit is not a number");
    auto greater = [](const std::pair<float, std::size_t>& a, const std::pair<float, std::size_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    if (options_.top_k > 0 && options_.top_k < cand.size()) {
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(options_.top_k), cand.end(), greater);
        cand.resize(options_.top_k);
    } else if (need_sort) {
        std::sort(cand.begin(), cand.end(), greater);
    }
    float maxv = -std::numeric_limits<float>::infinity();
    for (const auto& p : cand) maxv = std::max(maxv, p.first);
    std::vector<double> prob(cand.size());
    double total = 0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
        prob[i] = std::exp((static_cast<double>(cand[i].first) - maxv) / options_.temperature);
        total += prob[i];
    }
    std::size_t keep = cand.size();
    if (options_.top_p < 1.0) {
        double cumulative = 0;
        for (std::size_t i = 0; i < cand.size(); ++i) {
            cumulative += prob[i] / total;
            if (cumulative >= options_.top_p) {
                keep = i + 1;
                break;
            }
        }
        total = 0;
        for (std::size_t i = 0; i < keep; ++i) total += prob[i];
    }
    const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0) * total;
    double run = 0;
    for (std::size_t i = 0; i < keep; ++i) {
        run += prob[i];
        if (u < run) return static_cast<long long>(cand[i].second);
    }
    return static_cast<long long>(cand[keep - 1].second);
}

}
}
