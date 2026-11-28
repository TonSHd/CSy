#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <new>
#include <memory>
#include <vector>

namespace {

struct AllocFailure {
    std::size_t requested = 0, free_bytes = 0, total_bytes = 0;
    bool known = false;
};

thread_local AllocFailure g_alloc_failure;
thread_local bool g_dry_run = false;

void note_alloc_failure(std::size_t requested) {
    g_alloc_failure = AllocFailure{};
    g_alloc_failure.requested = requested;
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        g_alloc_failure.free_bytes = free_bytes;
        g_alloc_failure.total_bytes = total_bytes;
        g_alloc_failure.known = true;
    }
    cudaGetLastError();
}

struct DeviceArray {
    float* value = nullptr;
    std::size_t bytes = 0;
    ~DeviceArray() { if (value) cudaFree(value); }
    bool allocate(std::size_t count) {
        if (count > static_cast<std::size_t>(-1) / sizeof(float)) {
            g_alloc_failure = AllocFailure{};
            g_alloc_failure.requested = static_cast<std::size_t>(-1);
            return false;
        }
        bytes = count * sizeof(float);
        if (g_dry_run) return true;
        if (cudaMalloc(reinterpret_cast<void**>(&value), bytes) != cudaSuccess) {
            value = nullptr;
            note_alloc_failure(bytes);
            return false;
        }
        if (cudaMemset(value, 0, bytes) != cudaSuccess) {
            cudaFree(value);
            value = nullptr;
            return false;
        }
        return true;
    }
};

struct MlpContext {
    std::size_t batch, inputs, hidden, outputs;
    int hidden_activation, output_activation, loss_kind;
    cublasHandle_t blas = nullptr;
    char device_name[128] = {};
    std::uint64_t device_bytes = 0;
    DeviceArray x, y, w1, b1, w2, b2, h, z, dh, dz, gw1, gb1, gw2, gb2, loss;
    DeviceArray mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2;
    std::uint64_t steps = 0;
};

struct LayerDesc {
    int kind;
    int activation;
    std::size_t in;
    std::size_t out;
    std::size_t tap;
    std::size_t geo[12];
    double real[4];
    std::size_t param_count;
    std::size_t param_sizes[8];
    std::size_t nested;
};

struct ParamBuffer {
    DeviceArray w, g, acc, m, v;
    std::size_t count = 0;
};

struct BranchInfo {
    std::size_t first = 0, count = 0, in_off = 0, in_w = 0, out_off = 0, out_w = 0;
};

struct DenseGpuLayer {
    int kind = 0;
    std::size_t inputs = 0, outputs = 0;
    std::size_t tap = 0;
    int activation = 0;
    bool residual = false;
    std::size_t geo[12] = {};
    double real[4] = {};
    DeviceArray output, delta;
    std::vector<std::unique_ptr<ParamBuffer>> owned;
    std::vector<ParamBuffer*> params;
    std::vector<std::unique_ptr<DeviceArray>> scratch;
    std::vector<std::unique_ptr<DenseGpuLayer>> sub;
    std::vector<BranchInfo> branches;
    std::size_t mask_at = 0;
};

struct GraphContext {
    std::size_t batch = 0, inputs = 0, outputs = 0;
    std::size_t tokens = 0, vocab = 0;
    int loss_kind = 0;
    int optimizer_kind = 0;
    std::uint64_t steps = 0, accumulated_microbatches = 0, device_bytes = 0;
    std::size_t building_layer = 0;
    int building_kind = -1;
    float accumulated_loss = 0.0f;
    float momentum = 0.0f;
    char device_name[128] = {};
    cublasHandle_t blas = nullptr;
    DeviceArray x, y, loss, gradient_norm, valid;
    std::vector<std::unique_ptr<DenseGpuLayer>> layers;
    float denominator() const { return loss_kind == 2 ? 1.0f : static_cast<float>(batch); }
    ~GraphContext() { if (blas) cublasDestroy(blas); }
};

__device__ float act(float x, int kind) {
    if (kind == 1) return fmaxf(x, 0.0f);
    if (kind == 2) return 1.0f / (1.0f + expf(-x));
    if (kind == 3) return tanhf(x);
    return x;
}

__device__ float dact(float y, int kind) {
    if (kind == 1) return y > 0.0f ? 1.0f : 0.0f;
    if (kind == 2) return y * (1.0f - y);
    if (kind == 3) return 1.0f - y * y;
    return 1.0f;
}

__global__ void bias_act(float* a, const float* b, std::size_t rows,
                         std::size_t width, int activation) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < rows * width) a[i] = act(a[i] + b[i % width], activation);
}

__global__ void output_delta(const float* prediction, const float* target,
                             float* delta, std::size_t count, int activation,
                             float* loss) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float error = prediction[i] - target[i];
    atomicAdd(loss, 0.5f * error * error);
    delta[i] = error * dact(prediction[i], activation);
}

__global__ void output_delta_raw(const float* prediction, const float* target,
                                 float* delta, std::size_t count, float* loss) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float error = prediction[i] - target[i];
    atomicAdd(loss, 0.5f * error * error);
    delta[i] = error;
}

__global__ void add_values(float* destination, const float* source, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) destination[i] += source[i];
}

__global__ void add_residual(float* output, const float* current, const float* tap, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = current[i] + tap[i];
}

__global__ void softmax_ce_delta(const float* logits, const float* labels,
                                 float* delta, std::size_t rows,
                                 std::size_t width, float* loss) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const std::size_t base = row * width;
    float maximum = logits[base];
    for (std::size_t col = 1; col < width; ++col) maximum = fmaxf(maximum, logits[base + col]);
    float normalizer = 0.0f;
    for (std::size_t col = 0; col < width; ++col) normalizer += expf(logits[base + col] - maximum);
    const std::size_t label = static_cast<std::size_t>(labels[row]);
    atomicAdd(loss, logf(normalizer) + maximum - logits[base + label]);
    for (std::size_t col = 0; col < width; ++col) {
        const float probability = expf(logits[base + col] - maximum) / normalizer;
        delta[base + col] = probability - (col == label ? 1.0f : 0.0f);
    }
}

__global__ void hidden_delta(float* delta, const float* activation,
                             std::size_t count, int kind) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) delta[i] *= dact(activation[i], kind);
}

__global__ void bias_gradient(const float* delta, float* gradient,
                              std::size_t rows, std::size_t width) {
    const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= width) return;
    float sum = 0.0f;
    for (std::size_t i = 0; i < rows; ++i) sum += delta[i * width + j];
    gradient[j] = sum;
}

__global__ void adamw(float* parameter, float* first, float* second,
                      const float* gradient, std::size_t count, float rate,
                      float inverse_batch, float decay, float correction1,
                      float correction2, float gradient_scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = inverse_batch * gradient_scale * gradient[i];
    first[i] = 0.9f * first[i] + 0.1f * g;
    second[i] = 0.999f * second[i] + 0.001f * g * g;
    const float update = (first[i] / correction1) / (sqrtf(second[i] / correction2) + 1e-8f);
    parameter[i] -= rate * (update + decay * parameter[i]);
}

__global__ void sgd_momentum(float* parameter, float* velocity, const float* gradient,
                             std::size_t count, float rate, float inverse_batch,
                             float decay, float momentum, float gradient_scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    velocity[i] = momentum * velocity[i] + inverse_batch * gradient_scale * gradient[i];
    parameter[i] -= rate * (velocity[i] + decay * parameter[i]);
}

__global__ void add_squared_norm(const float* gradient, std::size_t count, float* sum) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(sum, gradient[i] * gradient[i]);
}

__global__ void add_gradient(float* accumulated, const float* gradient, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) accumulated[i] += gradient[i];
}

void error_text(char* error, std::size_t size, const char* message) {
    if (error && size) std::snprintf(error, size, "%s", message);
}

const char* layer_kind_name(int kind) {
    static const char* names[] = {"dense", "residual", "embedding", "rms_norm", "linear", "causal_attention", "swiglu",
                                  "activation", "layer_norm", "positional_encoding", "conv2d", "max_pool2d", "avg_pool2d",
                                  "sequence_pool", "attention", "conv3d", "fusion", "fusion_branch", "permute", "learned_positions",
                                  "cross_attention"};
    return kind >= 0 && kind < 21 ? names[kind] : "layer";
}

void alloc_error(const GraphContext& c, char* error, std::size_t size, const char* what) {
    if (!error || !size) return;
    const double mib = 1024.0 * 1024.0;
    const AllocFailure& f = g_alloc_failure;
    char where[96] = "";
    if (c.building_kind >= 0) std::snprintf(where, sizeof(where), " in layer %zu (%s)", c.building_layer + 1, layer_kind_name(c.building_kind));
    if (f.known) {
        std::snprintf(error, size, "%s%s: requested %zu bytes (%.2f MiB) with %.2f MiB free of %.2f MiB; %.2f MiB were already planned for this model at batch %zu",
                      what, where, f.requested, static_cast<double>(f.requested) / mib, static_cast<double>(f.free_bytes) / mib,
                      static_cast<double>(f.total_bytes) / mib, static_cast<double>(c.device_bytes) / mib, c.batch);
    } else {
        std::snprintf(error, size, "%s%s: requested %zu bytes (%.2f MiB; free memory could not be read); %.2f MiB were already planned for this model at batch %zu",
                      what, where, f.requested, static_cast<double>(f.requested) / mib, static_cast<double>(c.device_bytes) / mib, c.batch);
    }
}

bool allocate(MlpContext& c) {
    const auto n = c.batch;
    const std::size_t target_count = c.loss_kind == 0 ? n * c.outputs : n;
    const std::size_t counts[] = {n * c.inputs, target_count, c.inputs * c.hidden,
        c.hidden, c.hidden * c.outputs, c.outputs, n * c.hidden, n * c.outputs,
        n * c.hidden, n * c.outputs, c.inputs * c.hidden, c.hidden, c.hidden * c.outputs,
        c.outputs, 1, c.inputs * c.hidden, c.inputs * c.hidden, c.hidden, c.hidden,
        c.hidden * c.outputs, c.hidden * c.outputs, c.outputs, c.outputs};
    DeviceArray* arrays[] = {&c.x,&c.y,&c.w1,&c.b1,&c.w2,&c.b2,&c.h,&c.z,
        &c.dh,&c.dz,&c.gw1,&c.gb1,&c.gw2,&c.gb2,&c.loss,
        &c.mw1,&c.vw1,&c.mb1,&c.vb1,&c.mw2,&c.vw2,&c.mb2,&c.vb2};
    for (std::size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i)
        if (!arrays[i]->allocate(counts[i])) return false;
        else c.device_bytes += arrays[i]->bytes;
    return true;
}

bool upload(float* destination, const double* source, std::size_t count) {
    std::vector<float> converted(count);
    for (std::size_t i = 0; i < count; ++i) converted[i] = static_cast<float>(source[i]);
    return cudaMemcpy(destination, converted.data(), count * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool forward(MlpContext& c, char* error, std::size_t error_size) {
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(c.hidden), static_cast<int>(c.batch), static_cast<int>(c.inputs),
            &alpha, c.w1.value, static_cast<int>(c.hidden), c.x.value,
            static_cast<int>(c.inputs), &beta, c.h.value, static_cast<int>(c.hidden)) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "CUDA first dense multiply failed"); return false;
    }
    constexpr int threads = 256;
    bias_act<<<static_cast<unsigned>((c.batch * c.hidden + threads - 1) / threads), threads>>>(
        c.h.value, c.b1.value, c.batch, c.hidden, c.hidden_activation);
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA hidden activation failed"); return false; }
    if (cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(c.outputs), static_cast<int>(c.batch), static_cast<int>(c.hidden),
            &alpha, c.w2.value, static_cast<int>(c.outputs), c.h.value,
            static_cast<int>(c.hidden), &beta, c.z.value, static_cast<int>(c.outputs)) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "CUDA output dense multiply failed"); return false;
    }
    bias_act<<<static_cast<unsigned>((c.batch * c.outputs + threads - 1) / threads), threads>>>(
        c.z.value, c.b2.value, c.batch, c.outputs, c.output_activation);
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA output activation failed"); return false; }
    return true;
}

__device__ float block_sum(float* red, float value) {
    red[threadIdx.x] = value;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    return total;
}

__device__ float block_max(float* red, float value) {
    red[threadIdx.x] = value;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const float peak = red[0];
    __syncthreads();
    return peak;
}

__device__ long long clamp_token(float raw, std::size_t vocab) {
    long long id = static_cast<long long>(raw);
    if (id < 0) id = 0;
    if (id >= static_cast<long long>(vocab)) id = static_cast<long long>(vocab) - 1;
    return id;
}

__global__ void embed_gather(const float* ids, const float* table, float* out, std::size_t rows, std::size_t dim, std::size_t vocab) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    const std::size_t r = i / dim, j = i % dim;
    out[i] = table[static_cast<std::size_t>(clamp_token(ids[r], vocab)) * dim + j];
}

__global__ void embed_scatter(float* grad, const float* delta, const float* ids, std::size_t rows, std::size_t dim, std::size_t vocab) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    const std::size_t r = i / dim, j = i % dim;
    atomicAdd(grad + static_cast<std::size_t>(clamp_token(ids[r], vocab)) * dim + j, delta[i]);
}

__global__ void rms_forward(const float* x, const float* w, float* out, float* inv, std::size_t dim, float eps, float base) {
    extern __shared__ float shared[];
    const std::size_t r = blockIdx.x;
    const float* row = x + r * dim;
    float partial = 0.0f;
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) partial += row[j] * row[j];
    const float total = block_sum(shared, partial);
    const float scale = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);
    if (threadIdx.x == 0) inv[r] = scale;
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) out[r * dim + j] = row[j] * scale * (base + w[j]);
}

__global__ void rms_backward(const float* x, const float* w, const float* dy, const float* inv, float* dx, std::size_t dim, float base) {
    extern __shared__ float shared[];
    const std::size_t r = blockIdx.x;
    const float scale = inv[r];
    float partial = 0.0f;
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) partial += dy[r * dim + j] * (base + w[j]) * x[r * dim + j] * scale;
    const float dot = block_sum(shared, partial) / static_cast<float>(dim);
    for (std::size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        dx[r * dim + j] += scale * (dy[r * dim + j] * (base + w[j]) - x[r * dim + j] * scale * dot);
    }
}

__global__ void rms_weight_grad(const float* x, const float* dy, const float* inv, float* gw, std::size_t rows, std::size_t dim) {
    const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    float sum = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) sum += dy[r * dim + j] * x[r * dim + j] * inv[r];
    gw[j] = sum;
}

__global__ void swiglu_act(const float* gate, const float* up, float* act, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    act[i] = g / (1.0f + expf(-g)) * up[i];
}

__global__ void swiglu_back(const float* gate, const float* up, const float* dact, float* dgate, float* dup, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float s = 1.0f / (1.0f + expf(-g));
    dgate[i] = dact[i] * up[i] * s * (1.0f + g * (1.0f - s));
    dup[i] = dact[i] * g * s;
}

__global__ void attn_prepare(const float* qg, const float* kraw, const float* qw, const float* kw, const float* cs,
                             const float* sn, float* qrot, float* krot, float* qinv, float* kinv, std::size_t t,
                             std::size_t heads, std::size_t kv, std::size_t hd, std::size_t rd, float eps) {
    extern __shared__ float shared[];
    float* norm = shared;
    float* red = shared + hd;
    const std::size_t units = heads + kv;
    const std::size_t task = blockIdx.x;
    const std::size_t r = task / units;
    const std::size_t u = task % units;
    const bool is_q = u < heads;
    const std::size_t h = is_q ? u : u - heads;
    const float* src = is_q ? qg + r * heads * hd * 2 + h * hd * 2 : kraw + r * kv * hd + h * hd;
    const float* w = is_q ? qw : kw;
    float* dst = is_q ? qrot + r * heads * hd + h * hd : krot + r * kv * hd + h * hd;
    float partial = 0.0f;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) partial += src[e] * src[e];
    const float total = block_sum(red, partial);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(hd) + eps);
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) norm[e] = src[e] * inv * (1.0f + w[e]);
    __syncthreads();
    const std::size_t half = rd / 2;
    const std::size_t pos = r % t;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        float value = norm[e];
        if (e < half) {
            value = norm[e] * cs[pos * half + e] - norm[e + half] * sn[pos * half + e];
        } else if (e < rd) {
            const std::size_t i = e - half;
            value = norm[e] * cs[pos * half + i] + norm[i] * sn[pos * half + i];
        }
        dst[e] = value;
    }
    if (threadIdx.x == 0) {
        if (is_q) qinv[r * heads + h] = inv;
        else kinv[r * kv + h] = inv;
    }
}

__host__ __device__ inline std::size_t attn_limit(std::size_t i, std::size_t prefix) {
    return i < prefix ? prefix : i + 1;
}

__global__ void attn_probs(const float* qrot, const float* krot, float* probs, std::size_t t, std::size_t heads,
                           std::size_t kv, std::size_t hd, float scale, std::size_t prefix) {
    extern __shared__ float shared[];
    const std::size_t task = blockIdx.x;
    const std::size_t i = task % t;
    const std::size_t h = (task / t) % heads;
    const std::size_t b = task / (t * heads);
    const std::size_t kvh = h / (heads / kv);
    const float* q = qrot + (b * t + i) * heads * hd + h * hd;
    float* row = probs + ((b * heads + h) * t + i) * t;
    const std::size_t lim = attn_limit(i, prefix);
    float top = -1e30f;
    for (std::size_t j = threadIdx.x; j < lim; j += blockDim.x) {
        const float* key = krot + (b * t + j) * kv * hd + kvh * hd;
        float s = 0.0f;
        for (std::size_t e = 0; e < hd; ++e) s += q[e] * key[e];
        s *= scale;
        row[j] = s;
        top = fmaxf(top, s);
    }
    const float peak = block_max(shared, top);
    float partial = 0.0f;
    for (std::size_t j = threadIdx.x; j < lim; j += blockDim.x) {
        const float p = expf(row[j] - peak);
        row[j] = p;
        partial += p;
    }
    const float total = block_sum(shared, partial);
    for (std::size_t j = threadIdx.x; j < t; j += blockDim.x) row[j] = j < lim ? row[j] / total : 0.0f;
}

__global__ void attn_context(const float* probs, const float* v, const float* qg, float* octx, float* gated,
                             std::size_t t, std::size_t heads, std::size_t kv, std::size_t hd, std::size_t prefix) {
    const std::size_t task = blockIdx.x;
    const std::size_t i = task % t;
    const std::size_t h = (task / t) % heads;
    const std::size_t b = task / (t * heads);
    const std::size_t kvh = h / (heads / kv);
    const std::size_t r = b * t + i;
    const std::size_t lim = attn_limit(i, prefix);
    const float* row = probs + ((b * heads + h) * t + i) * t;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        float o = 0.0f;
        for (std::size_t j = 0; j < lim; ++j) o += row[j] * v[(b * t + j) * kv * hd + kvh * hd + e];
        octx[r * heads * hd + h * hd + e] = o;
        const float gate = qg[r * heads * hd * 2 + h * 2 * hd + hd + e];
        gated[r * heads * hd + h * hd + e] = o / (1.0f + expf(-gate));
    }
}

__global__ void gate_backward(const float* qg, const float* octx, const float* dgated, float* dqg, float* doctx,
                              std::size_t total, std::size_t heads, std::size_t hd) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t r = i / (heads * hd);
    const std::size_t rem = i % (heads * hd);
    const std::size_t h = rem / hd, e = rem % hd;
    const std::size_t at = r * heads * hd * 2 + h * 2 * hd + hd + e;
    const float sg = 1.0f / (1.0f + expf(-qg[at]));
    dqg[at] = dgated[i] * octx[i] * sg * (1.0f - sg);
    doctx[i] = dgated[i] * sg;
}

__global__ void attn_back_scores(const float* probs, const float* doctx, const float* v, const float* krot,
                                 float* dscore, float* dqrot, std::size_t t, std::size_t heads, std::size_t kv,
                                 std::size_t hd, float scale, std::size_t prefix) {
    extern __shared__ float shared[];
    const std::size_t task = blockIdx.x;
    const std::size_t i = task % t;
    const std::size_t h = (task / t) % heads;
    const std::size_t b = task / (t * heads);
    const std::size_t kvh = h / (heads / kv);
    const std::size_t r = b * t + i;
    const std::size_t lim = attn_limit(i, prefix);
    const float* dc = doctx + r * heads * hd + h * hd;
    const float* row = probs + ((b * heads + h) * t + i) * t;
    float* ds = dscore + ((b * heads + h) * t + i) * t;
    float partial = 0.0f;
    for (std::size_t j = threadIdx.x; j < lim; j += blockDim.x) {
        const float* value = v + (b * t + j) * kv * hd + kvh * hd;
        float s = 0.0f;
        for (std::size_t e = 0; e < hd; ++e) s += dc[e] * value[e];
        ds[j] = s;
        partial += row[j] * s;
    }
    const float weighted = block_sum(shared, partial);
    for (std::size_t j = threadIdx.x; j < lim; j += blockDim.x) ds[j] = row[j] * (ds[j] - weighted) * scale;
    __syncthreads();
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        float acc = 0.0f;
        for (std::size_t j = 0; j < lim; ++j) acc += ds[j] * krot[(b * t + j) * kv * hd + kvh * hd + e];
        dqrot[r * heads * hd + h * hd + e] = acc;
    }
}

__global__ void attn_back_kv(const float* probs, const float* dscore, const float* doctx, const float* qrot,
                             float* dkrot, float* dv, std::size_t t, std::size_t heads, std::size_t kv, std::size_t hd, std::size_t prefix) {
    const std::size_t task = blockIdx.x;
    const std::size_t j = task % t;
    const std::size_t kvh = (task / t) % kv;
    const std::size_t b = task / (t * kv);
    const std::size_t group = heads / kv;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        float dk = 0.0f, dvv = 0.0f;
        for (std::size_t m = 0; m < group; ++m) {
            const std::size_t h = kvh * group + m;
            for (std::size_t i = j < prefix ? 0 : j; i < t; ++i) {
                const std::size_t at = ((b * heads + h) * t + i) * t + j;
                dvv += probs[at] * doctx[(b * t + i) * heads * hd + h * hd + e];
                dk += dscore[at] * qrot[(b * t + i) * heads * hd + h * hd + e];
            }
        }
        dkrot[(b * t + j) * kv * hd + kvh * hd + e] = dk;
        dv[(b * t + j) * kv * hd + kvh * hd + e] = dvv;
    }
}

__global__ void attn_norm_back(float* dqrot, float* dkrot, const float* qg, const float* kraw, const float* qinv,
                               const float* kinv, const float* qw, const float* kw, const float* cs, const float* sn,
                               float* dqg, float* dkraw, std::size_t t, std::size_t heads, std::size_t kv,
                               std::size_t hd, std::size_t rd) {
    extern __shared__ float shared[];
    float* du = shared;
    float* red = shared + hd;
    const std::size_t units = heads + kv;
    const std::size_t task = blockIdx.x;
    const std::size_t r = task / units;
    const std::size_t u = task % units;
    const bool is_q = u < heads;
    const std::size_t h = is_q ? u : u - heads;
    float* up = is_q ? dqrot + r * heads * hd + h * hd : dkrot + r * kv * hd + h * hd;
    const float* raw = is_q ? qg + r * heads * hd * 2 + h * hd * 2 : kraw + r * kv * hd + h * hd;
    const float inv = is_q ? qinv[r * heads + h] : kinv[r * kv + h];
    const float* w = is_q ? qw : kw;
    float* out = is_q ? dqg + r * heads * hd * 2 + h * hd * 2 : dkraw + r * kv * hd + h * hd;
    const std::size_t half = rd / 2;
    const std::size_t pos = r % t;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        float value = up[e];
        if (e < half) {
            value = up[e] * cs[pos * half + e] + up[e + half] * sn[pos * half + e];
        } else if (e < rd) {
            const std::size_t i = e - half;
            value = up[e] * cs[pos * half + i] - up[i] * sn[pos * half + i];
        }
        du[e] = value;
    }
    __syncthreads();
    float partial = 0.0f;
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) partial += du[e] * (1.0f + w[e]) * raw[e] * inv;
    const float dot = block_sum(red, partial) / static_cast<float>(hd);
    for (std::size_t e = threadIdx.x; e < hd; e += blockDim.x) {
        out[e] = inv * (du[e] * (1.0f + w[e]) - raw[e] * inv * dot);
        up[e] = du[e];
    }
}

__global__ void norm_weight_grad(const float* unrot, const float* raw, const float* inv, float* gw, std::size_t tasks,
                                 std::size_t raw_step, std::size_t hd) {
    const std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= hd) return;
    float sum = 0.0f;
    for (std::size_t t = 0; t < tasks; ++t) sum += unrot[t * hd + e] * raw[t * raw_step + e] * inv[t];
    gw[e] = sum;
}

__global__ void count_valid(const float* target, std::size_t n, float* valid) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && target[i] >= 0.0f) atomicAdd(valid, 1.0f);
}

__global__ void token_ce_delta(const float* logits, const float* target, float* delta, std::size_t vocab,
                               const float* valid, float* loss) {
    extern __shared__ float shared[];
    const std::size_t position = blockIdx.x;
    const float* row = logits + position * vocab;
    float* out = delta + position * vocab;
    const float label = target[position];
    if (label < 0.0f) {
        for (std::size_t j = threadIdx.x; j < vocab; j += blockDim.x) out[j] = 0.0f;
        return;
    }
    const std::size_t hit = static_cast<std::size_t>(label);
    float top = -1e30f;
    for (std::size_t j = threadIdx.x; j < vocab; j += blockDim.x) top = fmaxf(top, row[j]);
    const float peak = block_max(shared, top);
    float partial = 0.0f;
    for (std::size_t j = threadIdx.x; j < vocab; j += blockDim.x) partial += expf(row[j] - peak);
    const float total = block_sum(shared, partial);
    const float count = valid[0];
    const float scale = count > 0.0f ? 1.0f / count : 0.0f;
    for (std::size_t j = threadIdx.x; j < vocab; j += blockDim.x) {
        out[j] = (expf(row[j] - peak) / total - (j == hit ? 1.0f : 0.0f)) * scale;
    }
    if (threadIdx.x == 0) atomicAdd(loss, -((row[hit] - peak) - logf(total)) * scale);
}

std::size_t graph_target_count(const GraphContext& c);

#include "ai_cuda_layers.cuh"

constexpr int kind_stub = 100;

ConvShape conv_shape_of(const DenseGpuLayer& layer, std::size_t batch) {
    ConvShape s{};
    s.batch = static_cast<int>(batch);
    if (layer.kind == 10) {
        s.channels = static_cast<int>(layer.geo[0]); s.frames = 1;
        s.height = static_cast<int>(layer.geo[1]); s.width = static_cast<int>(layer.geo[2]);
        s.out_channels = static_cast<int>(layer.geo[3]);
        s.kernel_t = 1; s.kernel = static_cast<int>(layer.geo[4]);
        s.stride_t = 1; s.stride = static_cast<int>(layer.geo[5]);
        s.pad_t = 0; s.pad = static_cast<int>(layer.geo[6]);
    } else {
        s.channels = static_cast<int>(layer.geo[0]); s.frames = static_cast<int>(layer.geo[1]);
        s.height = static_cast<int>(layer.geo[2]); s.width = static_cast<int>(layer.geo[3]);
        s.out_channels = static_cast<int>(layer.geo[4]);
        s.kernel_t = static_cast<int>(layer.geo[5]); s.kernel = static_cast<int>(layer.geo[6]);
        s.stride_t = static_cast<int>(layer.geo[7]); s.stride = static_cast<int>(layer.geo[8]);
        s.pad_t = static_cast<int>(layer.geo[9]); s.pad = static_cast<int>(layer.geo[10]);
    }
    s.out_frames = (s.frames + 2 * s.pad_t - s.kernel_t) / s.stride_t + 1;
    s.out_height = (s.height + 2 * s.pad - s.kernel) / s.stride + 1;
    s.out_width = (s.width + 2 * s.pad - s.kernel) / s.stride + 1;
    return s;
}

PoolShape pool_shape_of(const DenseGpuLayer& layer, std::size_t batch) {
    PoolShape s{};
    s.planes = static_cast<int>(batch * layer.geo[0]);
    s.height = static_cast<int>(layer.geo[1]); s.width = static_cast<int>(layer.geo[2]);
    s.kernel = static_cast<int>(layer.geo[3]); s.stride = static_cast<int>(layer.geo[4]);
    s.out_height = (s.height - s.kernel) / s.stride + 1;
    s.out_width = (s.width - s.kernel) / s.stride + 1;
    return s;
}

bool add_scratch(GraphContext& c, DenseGpuLayer& layer, std::size_t size, char* error, std::size_t error_size) {
    auto array = std::make_unique<DeviceArray>();
    if (!array->allocate(size ? size : 1)) {
        alloc_error(c, error, error_size, "could not allocate CUDA layer scratch buffers"); return false;
    }
    c.device_bytes += array->bytes;
    layer.scratch.push_back(std::move(array));
    return true;
}

ParamBuffer* add_param(GraphContext& c, DenseGpuLayer& owner, std::size_t count, char* error, std::size_t error_size) {
    auto param = std::make_unique<ParamBuffer>();
    param->count = count;
    DeviceArray* arrays[] = {&param->w, &param->g, &param->m, &param->v};
    for (DeviceArray* array : arrays) {
        if (!array->allocate(count)) {
            alloc_error(c, error, error_size, "could not allocate CUDA layer parameter buffers"); return nullptr;
        }
        c.device_bytes += array->bytes;
    }
    ParamBuffer* raw = param.get();
    owner.owned.push_back(std::move(param));
    owner.params.push_back(raw);
    return raw;
}

bool configure_layer(GraphContext& c, DenseGpuLayer& layer, const LayerDesc& desc, char* error, std::size_t error_size) {
    layer.kind = desc.kind;
    layer.inputs = desc.in; layer.outputs = desc.out; layer.activation = desc.activation;
    layer.residual = desc.kind == 1; layer.tap = desc.tap;
    for (int j = 0; j < 12; ++j) layer.geo[j] = desc.geo[j];
    for (int j = 0; j < 4; ++j) layer.real[j] = desc.real[j];
    const std::size_t batch_output = c.batch * layer.outputs;
    if (!layer.output.allocate(batch_output) || !layer.delta.allocate(batch_output)) {
        alloc_error(c, error, error_size, "could not allocate CUDA graph activation buffers"); return false;
    }
    c.device_bytes += layer.output.bytes + layer.delta.bytes;
    std::vector<std::size_t> sizes;
    const std::size_t rows = c.batch * layer.geo[0];
    if (layer.kind == 3) {
        sizes = {rows};
    } else if (layer.kind == 4) {
        if (layer.activation != 0) sizes = {rows * layer.geo[2], rows * layer.geo[2]};
    } else if (layer.kind == 5) {
        const std::size_t t = layer.geo[0], heads = layer.geo[2], kv = layer.geo[3], hd = layer.geo[4];
        const std::size_t adim = heads * hd, kvdim = kv * hd;
        sizes = {rows * adim * 2, rows * kvdim, rows * kvdim, rows * adim, rows * kvdim, rows * heads, rows * kv,
                 c.batch * heads * t * t, rows * adim, rows * adim, rows * adim, rows * adim, rows * adim * 2,
                 rows * adim, rows * kvdim, rows * kvdim, rows * kvdim, c.batch * heads * t * t,
                 t * (layer.geo[5] / 2), t * (layer.geo[5] / 2)};
    } else if (layer.kind == 6) {
        const std::size_t ff = layer.geo[2];
        sizes = {rows * ff, rows * ff, rows * ff, rows * ff, rows * ff, rows * ff};
    } else if (layer.kind == 8) {
        sizes = {rows, rows};
    } else if (layer.kind == 9) {
        sizes = {layer.geo[0] * layer.geo[1]};
    } else if (layer.kind == 10 || layer.kind == 15) {
        if (layer.activation != 0) sizes = {c.batch * layer.outputs, c.batch * layer.outputs};
    } else if (layer.kind == 14) {
        const std::size_t t = layer.geo[0], d = layer.geo[1], heads = layer.geo[2];
        sizes = {rows * d, rows * d, rows * d, rows * d, c.batch * heads * t * t, rows * d, rows * d, rows * d, rows * d,
                 c.batch * heads * t * t};
    } else if (layer.kind == 20) {
        const std::size_t tq = layer.geo[0], d = layer.geo[1], heads = layer.geo[2], tk = layer.geo[3], dc = layer.geo[4];
        const std::size_t rows_k = c.batch * tk;
        sizes = {rows * d, rows_k * d, rows_k * d, c.batch * heads * tq * tk, rows * d, rows * d, rows * d, rows_k * d,
                 rows_k * d, c.batch * heads * tq * tk, rows_k * dc, rows_k * dc};
    }
    for (std::size_t size : sizes) {
        if (!add_scratch(c, layer, size, error, error_size)) return false;
    }
    if (layer.kind == 5) {
        const std::size_t t = layer.geo[0], rd = layer.geo[5], half = rd / 2;
        std::vector<float> cosine(t * half), sine(t * half);
        for (std::size_t pos = 0; pos < t; ++pos) {
            for (std::size_t k = 0; k < half; ++k) {
                const double freq = std::pow(layer.real[0], -2.0 * static_cast<double>(k) / static_cast<double>(rd));
                const double angle = static_cast<double>(pos) * freq;
                cosine[pos * half + k] = static_cast<float>(std::cos(angle));
                sine[pos * half + k] = static_cast<float>(std::sin(angle));
            }
        }
        if (!g_dry_run && half > 0 && (cudaMemcpy(layer.scratch[18]->value, cosine.data(), cosine.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                         cudaMemcpy(layer.scratch[19]->value, sine.data(), sine.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            error_text(error, error_size, "could not upload CUDA rotary tables"); return false;
        }
    }
    if (layer.kind == 9) {
        const std::size_t t = layer.geo[0], d = layer.geo[1];
        const std::vector<double> exact = csy::ai::permute::position_table(t, d, layer.geo[2]);
        std::vector<float> table(exact.begin(), exact.end());
        if (!g_dry_run && cudaMemcpy(layer.scratch[0]->value, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            error_text(error, error_size, "could not upload CUDA position table"); return false;
        }
    }
    return true;
}

bool build_fusion(GraphContext& c, DenseGpuLayer& fusion, const LayerDesc* descs, std::size_t& cursor, char* error,
                  std::size_t error_size) {
    const LayerDesc& head = descs[cursor];
    const std::size_t end = cursor + 1 + head.nested;
    ++cursor;
    std::size_t in_total = 0;
    while (cursor < end) {
        const LayerDesc& branch_desc = descs[cursor++];
        BranchInfo info;
        info.first = fusion.sub.size();
        info.count = branch_desc.geo[0];
        info.in_off = branch_desc.geo[1];
        info.in_w = branch_desc.in;
        info.out_off = branch_desc.geo[2];
        info.out_w = branch_desc.out;
        in_total += info.in_w;
        auto stub = std::make_unique<DenseGpuLayer>();
        stub->kind = kind_stub;
        stub->inputs = stub->outputs = info.in_w;
        if (!stub->output.allocate(c.batch * info.in_w) || !stub->delta.allocate(c.batch * info.in_w)) {
            alloc_error(c, error, error_size, "could not allocate CUDA fusion branch buffers"); return false;
        }
        c.device_bytes += stub->output.bytes + stub->delta.bytes;
        fusion.sub.push_back(std::move(stub));
        for (std::size_t s = 0; s < info.count; ++s) {
            const LayerDesc& step_desc = descs[cursor++];
            auto step = std::make_unique<DenseGpuLayer>();
            if (!configure_layer(c, *step, step_desc, error, error_size)) return false;
            for (std::size_t j = 0; j < step_desc.param_count; ++j) {
                ParamBuffer* param = add_param(c, fusion, step_desc.param_sizes[j], error, error_size);
                if (!param) return false;
                step->params.push_back(param);
            }
            fusion.sub.push_back(std::move(step));
        }
        fusion.branches.push_back(info);
    }
    fusion.mask_at = in_total;
    return true;
}

bool ensure_accumulators(GraphContext& c, char* error, std::size_t error_size) {
    std::size_t index = 0;
    for (auto& layer : c.layers) {
        c.building_layer = index++;
        c.building_kind = layer->kind;
        for (auto& param : layer->params) {
            if (param->acc.value) continue;
            if (!param->acc.allocate(param->count)) {
                alloc_error(c, error, error_size, "could not allocate CUDA gradient accumulation buffers");
                return false;
            }
            c.device_bytes += param->acc.bytes;
        }
    }
    return true;
}

bool allocate_graph(GraphContext& c, const LayerDesc* descs, std::size_t layer_count, char* error, std::size_t error_size) {
    const std::size_t target_count = graph_target_count(c);
    if (!c.x.allocate(c.batch * c.inputs) || !c.y.allocate(target_count) ||
        !c.loss.allocate(1) || !c.gradient_norm.allocate(1) || (c.loss_kind == 2 && !c.valid.allocate(1))) {
        alloc_error(c, error, error_size, "could not allocate CUDA graph input/target buffers"); return false;
    }
    c.device_bytes += c.x.bytes + c.y.bytes + c.loss.bytes + c.gradient_norm.bytes + c.valid.bytes;
    std::size_t cursor = 0;
    while (cursor < layer_count) {
        const LayerDesc& desc = descs[cursor];
        c.building_layer = c.layers.size();
        c.building_kind = desc.kind;
        auto layer = std::make_unique<DenseGpuLayer>();
        if (!configure_layer(c, *layer, desc, error, error_size)) return false;
        if (desc.kind == 16) {
            if (!build_fusion(c, *layer, descs, cursor, error, error_size)) return false;
        } else {
            for (std::size_t j = 0; j < desc.param_count; ++j) {
                if (!add_param(c, *layer, desc.param_sizes[j], error, error_size)) return false;
            }
            ++cursor;
        }
        c.layers.push_back(std::move(layer));
    }
    return true;
}

bool blas_ok(cublasStatus_t status, char* error, std::size_t error_size, const char* what) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    error_text(error, error_size, what);
    return false;
}

bool sgemm_forward(GraphContext& c, std::size_t rows, std::size_t in, std::size_t out, const float* w, const float* x,
                   float* y, char* error, std::size_t error_size) {
    const float alpha = 1.0f, beta = 0.0f;
    return blas_ok(cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(out), static_cast<int>(rows),
                               static_cast<int>(in), &alpha, w, static_cast<int>(out), x, static_cast<int>(in), &beta, y,
                               static_cast<int>(out)), error, error_size, "CUDA language-model multiply failed");
}

bool sgemm_weight_grad(GraphContext& c, std::size_t rows, std::size_t in, std::size_t out, const float* x,
                       const float* delta, float* gw, char* error, std::size_t error_size) {
    const float alpha = 1.0f, beta = 0.0f;
    return blas_ok(cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(out), static_cast<int>(in),
                               static_cast<int>(rows), &alpha, delta, static_cast<int>(out), x, static_cast<int>(in), &beta,
                               gw, static_cast<int>(out)), error, error_size, "CUDA language-model weight gradient failed");
}

bool sgemm_input_grad(GraphContext& c, std::size_t rows, std::size_t in, std::size_t out, const float* w,
                      const float* delta, float* dprev, char* error, std::size_t error_size) {
    if (!dprev) return true;
    const float alpha = 1.0f, beta = 1.0f;
    return blas_ok(cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(in), static_cast<int>(rows),
                               static_cast<int>(out), &alpha, w, static_cast<int>(out), delta, static_cast<int>(out), &beta,
                               dprev, static_cast<int>(in)), error, error_size, "CUDA language-model input gradient failed");
}

unsigned blocks_for(std::size_t count) { return static_cast<unsigned>((count + 255) / 256); }

bool launch_ok(char* error, std::size_t error_size, const char* what) {
    if (cudaGetLastError() == cudaSuccess) return true;
    error_text(error, error_size, what);
    return false;
}

bool sgemm_input_value(GraphContext& c, std::size_t rows, std::size_t in, std::size_t out, const float* w,
                       const float* delta, float* destination, char* error, std::size_t error_size) {
    const float alpha = 1.0f, beta = 0.0f;
    return blas_ok(cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(in), static_cast<int>(rows),
                               static_cast<int>(out), &alpha, w, static_cast<int>(out), delta, static_cast<int>(out), &beta,
                               destination, static_cast<int>(in)), error, error_size, "CUDA input value multiply failed");
}

bool op_forward(GraphContext& c, DenseGpuLayer& layer, const float* x, char* error, std::size_t error_size);
bool op_backward(GraphContext& c, DenseGpuLayer& layer, const float* x, float* dprev, char* error, std::size_t error_size);

bool fusion_forward(GraphContext& c, DenseGpuLayer& fusion, const float* x, char* error, std::size_t error_size) {
    constexpr int block = 256;
    const std::size_t row_in = fusion.inputs, row_out = fusion.outputs;
    for (std::size_t bi = 0; bi < fusion.branches.size(); ++bi) {
        const BranchInfo& info = fusion.branches[bi];
        DenseGpuLayer& stub = *fusion.sub[info.first];
        fusion_gather<<<blocks_for(c.batch * info.in_w), block>>>(x, stub.output.value, c.batch, row_in, info.in_off, info.in_w);
        if (!launch_ok(error, error_size, "CUDA fusion input gather failed")) return false;
        for (std::size_t s = 0; s < info.count; ++s) {
            DenseGpuLayer& below = *fusion.sub[info.first + s];
            DenseGpuLayer& step = *fusion.sub[info.first + 1 + s];
            if (step.residual) {
                const std::size_t count = c.batch * step.outputs;
                add_residual<<<blocks_for(count), block>>>(step.output.value, below.output.value,
                                                           fusion.sub[info.first + step.tap]->output.value, count);
                if (!launch_ok(error, error_size, "CUDA fusion residual failed")) return false;
            } else if (!op_forward(c, step, below.output.value, error, error_size)) {
                return false;
            }
        }
        const DenseGpuLayer& top = *fusion.sub[info.first + info.count];
        fusion_scatter<<<blocks_for(c.batch * info.out_w), block>>>(top.output.value, x, fusion.output.value, c.batch, row_in,
                                                                   fusion.mask_at + bi, info.out_off, info.out_w, row_out);
        if (!launch_ok(error, error_size, "CUDA fusion output scatter failed")) return false;
    }
    return true;
}

bool fusion_backward(GraphContext& c, DenseGpuLayer& fusion, const float* x, char* error, std::size_t error_size) {
    constexpr int block = 256;
    const std::size_t row_in = fusion.inputs, row_out = fusion.outputs;
    const float* dy = fusion.delta.value;
    for (auto& sub : fusion.sub) {
        if (cudaMemset(sub->delta.value, 0, sub->delta.bytes) != cudaSuccess) {
            error_text(error, error_size, "could not reset CUDA fusion gradients"); return false;
        }
    }
    for (std::size_t bi = 0; bi < fusion.branches.size(); ++bi) {
        const BranchInfo& info = fusion.branches[bi];
        DenseGpuLayer& top = *fusion.sub[info.first + info.count];
        fusion_top_grad<<<blocks_for(c.batch * info.out_w), block>>>(dy, x, top.delta.value, c.batch, row_in,
                                                                    fusion.mask_at + bi, info.out_off, info.out_w, row_out);
        if (!launch_ok(error, error_size, "CUDA fusion output gradient failed")) return false;
        for (std::size_t s = info.count; s-- > 0;) {
            DenseGpuLayer& below = *fusion.sub[info.first + s];
            DenseGpuLayer& step = *fusion.sub[info.first + 1 + s];
            if (step.residual) {
                const std::size_t count = c.batch * step.outputs;
                add_values<<<blocks_for(count), block>>>(below.delta.value, step.delta.value, count);
                add_values<<<blocks_for(count), block>>>(fusion.sub[info.first + step.tap]->delta.value, step.delta.value, count);
                if (!launch_ok(error, error_size, "CUDA fusion residual gradient failed")) return false;
                continue;
            }
            if (!op_backward(c, step, below.output.value, s > 0 ? below.delta.value : nullptr, error, error_size)) return false;
        }
    }
    return true;
}

bool lm_forward(GraphContext& c, std::size_t index, char* error, std::size_t error_size) {
    return op_forward(c, *c.layers[index], index == 0 ? c.x.value : c.layers[index - 1]->output.value, error, error_size);
}

bool lm_backward(GraphContext& c, std::size_t index, char* error, std::size_t error_size) {
    return op_backward(c, *c.layers[index], index == 0 ? c.x.value : c.layers[index - 1]->output.value,
                       index == 0 ? nullptr : c.layers[index - 1]->delta.value, error, error_size);
}

bool op_forward(GraphContext& c, DenseGpuLayer& layer, const float* x, char* error, std::size_t error_size) {
    const std::size_t rows = c.batch * layer.geo[0];
    constexpr int block = 256;
    if (layer.kind == 2) {
        const std::size_t dim = layer.geo[2];
        embed_gather<<<blocks_for(rows * dim), block>>>(x, layer.params[0]->w.value, layer.output.value, rows, dim, layer.geo[1]);
        return launch_ok(error, error_size, "CUDA embedding lookup failed");
    }
    if (layer.kind == 3) {
        const std::size_t dim = layer.geo[1];
        rms_forward<<<static_cast<unsigned>(rows), block, block * sizeof(float)>>>(
            x, layer.params[0]->w.value, layer.output.value, layer.scratch[0]->value, dim, static_cast<float>(layer.real[0]),
            layer.geo[2] != 0 ? 1.0f : 0.0f);
        return launch_ok(error, error_size, "CUDA rms norm failed");
    }
    if (layer.kind == 4) {
        const std::size_t in = layer.geo[1], out = layer.geo[2];
        const int nl = layer.activation;
        float* target = nl != 0 ? layer.scratch[0]->value : layer.output.value;
        if (!sgemm_forward(c, rows, in, out, layer.params[0]->w.value, x, target, error, error_size)) return false;
        if (layer.geo[3] == 0) {
            add_bias_rows<<<blocks_for(rows * out), block>>>(target, layer.params[1]->w.value, rows * out, out);
            if (!launch_ok(error, error_size, "CUDA linear bias failed")) return false;
        }
        if (nl != 0) {
            nl_forward_kernel<<<blocks_for(rows * out), block>>>(target, layer.output.value, rows * out, nl);
            return launch_ok(error, error_size, "CUDA linear activation failed");
        }
        return true;
    }
    if (layer.kind == 7) {
        const std::size_t count = c.batch * layer.inputs;
        nl_forward_kernel<<<blocks_for(count), block>>>(x, layer.output.value, count, layer.activation);
        return launch_ok(error, error_size, "CUDA activation failed");
    }
    if (layer.kind == 8) {
        const std::size_t d = layer.geo[1];
        layer_norm_forward<<<blocks_for(rows), block>>>(x, layer.params[0]->w.value, layer.params[1]->w.value, layer.output.value,
                                                       layer.scratch[0]->value, layer.scratch[1]->value, rows, d,
                                                       static_cast<float>(layer.real[0]));
        return launch_ok(error, error_size, "CUDA layer norm failed");
    }
    if (layer.kind == 9) {
        const std::size_t count = c.batch * layer.inputs;
        add_table<<<blocks_for(count), block>>>(x, layer.scratch[0]->value, layer.output.value, count, layer.geo[0] * layer.geo[1]);
        return launch_ok(error, error_size, "CUDA positional encoding failed");
    }
    if (layer.kind == 18) {
        const std::size_t count = c.batch * layer.inputs;
        PermuteShape shape{};
        for (int i = 0; i < 8; ++i) shape.g[i] = layer.geo[i];
        permute_forward<<<blocks_for(count), block>>>(x, layer.output.value, count, layer.inputs, shape);
        return launch_ok(error, error_size, "CUDA permute failed");
    }
    if (layer.kind == 19) {
        const std::size_t count = c.batch * layer.inputs;
        add_table<<<blocks_for(count), block>>>(x, layer.params[0]->w.value, layer.output.value, count, layer.inputs);
        return launch_ok(error, error_size, "CUDA learned positions failed");
    }
    if (layer.kind == 10 || layer.kind == 15) {
        const ConvShape s = conv_shape_of(layer, c.batch);
        const std::size_t total = c.batch * layer.outputs;
        float* target = layer.activation != 0 ? layer.scratch[0]->value : layer.output.value;
        conv_forward<<<blocks_for(total), block>>>(x, layer.params[0]->w.value, layer.params[1]->w.value, target, s);
        if (!launch_ok(error, error_size, "CUDA convolution failed")) return false;
        if (layer.activation != 0) {
            nl_forward_kernel<<<blocks_for(total), block>>>(target, layer.output.value, total, layer.activation);
            return launch_ok(error, error_size, "CUDA convolution activation failed");
        }
        return true;
    }
    if (layer.kind == 11 || layer.kind == 12) {
        const PoolShape s = pool_shape_of(layer, c.batch);
        const std::size_t total = c.batch * layer.outputs;
        pool_forward<<<blocks_for(total), block>>>(x, layer.output.value, s, layer.kind == 11 ? 1 : 0);
        return launch_ok(error, error_size, "CUDA pooling failed");
    }
    if (layer.kind == 13) {
        seq_pool_forward<<<blocks_for(c.batch * layer.geo[1]), block>>>(x, layer.output.value, c.batch, layer.geo[0], layer.geo[1], layer.geo[2]);
        return launch_ok(error, error_size, "CUDA sequence pooling failed");
    }
    if (layer.kind == 14) {
        const std::size_t t = layer.geo[0], d = layer.geo[1], heads = layer.geo[2];
        auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
        for (std::size_t i = 0; i < 3; ++i) {
            if (!sgemm_forward(c, rows, d, d, layer.params[2 * i]->w.value, x, s(i), error, error_size)) return false;
            add_bias_rows<<<blocks_for(rows * d), block>>>(s(i), layer.params[2 * i + 1]->w.value, rows * d, d);
        }
        attention_rows<<<blocks_for(c.batch * heads * t), block>>>(s(0), s(1), s(2), s(4), s(3), c.batch, t, d, heads,
                                                                  layer.geo[3] != 0 ? 1 : 0);
        if (!launch_ok(error, error_size, "CUDA attention failed")) return false;
        if (!sgemm_forward(c, rows, d, d, layer.params[6]->w.value, s(3), layer.output.value, error, error_size)) return false;
        add_bias_rows<<<blocks_for(rows * d), block>>>(layer.output.value, layer.params[7]->w.value, rows * d, d);
        return launch_ok(error, error_size, "CUDA attention projection failed");
    }
    if (layer.kind == 20) {
        const std::size_t tq = layer.geo[0], d = layer.geo[1], heads = layer.geo[2], tk = layer.geo[3], dc = layer.geo[4];
        const std::size_t tap = layer.geo[5], offset = layer.geo[6], width = layer.geo[7];
        const std::size_t used = tk * dc, rows_k = c.batch * tk;
        const float* tapped = tap == 0 ? c.x.value : c.layers[tap - 1]->output.value;
        auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
        context_gather<<<blocks_for(c.batch * used), block>>>(tapped, s(10), c.batch, width, offset, used);
        if (!launch_ok(error, error_size, "CUDA cross-attention context failed")) return false;
        if (!sgemm_forward(c, rows, d, d, layer.params[0]->w.value, x, s(0), error, error_size) ||
            !sgemm_forward(c, rows_k, dc, d, layer.params[2]->w.value, s(10), s(1), error, error_size) ||
            !sgemm_forward(c, rows_k, dc, d, layer.params[4]->w.value, s(10), s(2), error, error_size)) return false;
        add_bias_rows<<<blocks_for(rows * d), block>>>(s(0), layer.params[1]->w.value, rows * d, d);
        add_bias_rows<<<blocks_for(rows_k * d), block>>>(s(1), layer.params[3]->w.value, rows_k * d, d);
        add_bias_rows<<<blocks_for(rows_k * d), block>>>(s(2), layer.params[5]->w.value, rows_k * d, d);
        cross_attention_rows<<<blocks_for(c.batch * heads * tq), block>>>(s(0), s(1), s(2), s(3), s(4), c.batch, tq, tk, d, heads);
        if (!launch_ok(error, error_size, "CUDA cross-attention failed")) return false;
        if (!sgemm_forward(c, rows, d, d, layer.params[6]->w.value, s(4), layer.output.value, error, error_size)) return false;
        add_bias_rows<<<blocks_for(rows * d), block>>>(layer.output.value, layer.params[7]->w.value, rows * d, d);
        return launch_ok(error, error_size, "CUDA cross-attention projection failed");
    }
    if (layer.kind == 16) return fusion_forward(c, layer, x, error, error_size);
    if (layer.kind == 6) {
        const std::size_t d = layer.geo[1], ff = layer.geo[2];
        float* gate = layer.scratch[0]->value;
        float* up = layer.scratch[1]->value;
        float* act = layer.scratch[2]->value;
        if (!sgemm_forward(c, rows, d, ff, layer.params[0]->w.value, x, gate, error, error_size) ||
            !sgemm_forward(c, rows, d, ff, layer.params[1]->w.value, x, up, error, error_size)) return false;
        swiglu_act<<<blocks_for(rows * ff), block>>>(gate, up, act, rows * ff);
        if (!launch_ok(error, error_size, "CUDA swiglu activation failed")) return false;
        return sgemm_forward(c, rows, ff, d, layer.params[2]->w.value, act, layer.output.value, error, error_size);
    }
    const std::size_t t = layer.geo[0], d = layer.geo[1], heads = layer.geo[2], kv = layer.geo[3], hd = layer.geo[4], rd = layer.geo[5];
    const std::size_t adim = heads * hd, kvdim = kv * hd;
    auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
    if (!sgemm_forward(c, rows, d, adim * 2, layer.params[0]->w.value, x, s(0), error, error_size) ||
        !sgemm_forward(c, rows, d, kvdim, layer.params[1]->w.value, x, s(1), error, error_size) ||
        !sgemm_forward(c, rows, d, kvdim, layer.params[2]->w.value, x, s(2), error, error_size)) return false;
    attn_prepare<<<static_cast<unsigned>(rows * (heads + kv)), 128, (hd + 128) * sizeof(float)>>>(
        s(0), s(1), layer.params[4]->w.value, layer.params[5]->w.value, s(18), s(19), s(3), s(4), s(5), s(6),
        t, heads, kv, hd, rd, static_cast<float>(layer.real[1]));
    if (!launch_ok(error, error_size, "CUDA attention preparation failed")) return false;
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    attn_probs<<<static_cast<unsigned>(c.batch * heads * t), 128, 128 * sizeof(float)>>>(s(3), s(4), s(7), t, heads, kv, hd, scale, layer.geo[6]);
    if (!launch_ok(error, error_size, "CUDA attention scores failed")) return false;
    attn_context<<<static_cast<unsigned>(c.batch * heads * t), 128>>>(s(7), s(2), s(0), s(8), s(9), t, heads, kv, hd, layer.geo[6]);
    if (!launch_ok(error, error_size, "CUDA attention context failed")) return false;
    return sgemm_forward(c, rows, adim, d, layer.params[3]->w.value, s(9), layer.output.value, error, error_size);
}

bool op_backward(GraphContext& c, DenseGpuLayer& layer, const float* x, float* dprev, char* error, std::size_t error_size) {
    const float* dy = layer.delta.value;
    const std::size_t rows = c.batch * layer.geo[0];
    constexpr int block = 256;
    if (layer.kind == 2) {
        const std::size_t dim = layer.geo[2];
        if (cudaMemset(layer.params[0]->g.value, 0, layer.params[0]->g.bytes) != cudaSuccess) {
            error_text(error, error_size, "could not clear CUDA embedding gradient"); return false;
        }
        embed_scatter<<<blocks_for(rows * dim), block>>>(layer.params[0]->g.value, dy, x, rows, dim, layer.geo[1]);
        return launch_ok(error, error_size, "CUDA embedding gradient failed");
    }
    if (layer.kind == 3) {
        const std::size_t dim = layer.geo[1];
        if (dprev) {
            rms_backward<<<static_cast<unsigned>(rows), block, block * sizeof(float)>>>(
                x, layer.params[0]->w.value, dy, layer.scratch[0]->value, dprev, dim, layer.geo[2] != 0 ? 1.0f : 0.0f);
        }
        rms_weight_grad<<<blocks_for(dim), block>>>(x, dy, layer.scratch[0]->value, layer.params[0]->g.value, rows, dim);
        return launch_ok(error, error_size, "CUDA rms norm gradient failed");
    }
    if (layer.kind == 4) {
        const std::size_t d = layer.geo[1], v = layer.geo[2];
        const int nl = layer.activation;
        const float* dz = dy;
        if (nl != 0) {
            nl_backward_kernel<<<blocks_for(rows * v), block>>>(layer.scratch[0]->value, layer.output.value, dy,
                                                               layer.scratch[1]->value, rows * v, nl);
            if (!launch_ok(error, error_size, "CUDA linear activation gradient failed")) return false;
            dz = layer.scratch[1]->value;
        }
        if (layer.geo[3] == 0) {
            column_sum<<<blocks_for(v), block>>>(dz, layer.params[1]->g.value, rows, v);
            if (!launch_ok(error, error_size, "CUDA linear bias gradient failed")) return false;
        }
        return sgemm_weight_grad(c, rows, d, v, x, dz, layer.params[0]->g.value, error, error_size) &&
               sgemm_input_grad(c, rows, d, v, layer.params[0]->w.value, dz, dprev, error, error_size);
    }
    if (layer.kind == 7) {
        const std::size_t count = c.batch * layer.inputs;
        if (dprev) activation_back<<<blocks_for(count), block>>>(x, layer.output.value, dy, dprev, count, layer.activation);
        return launch_ok(error, error_size, "CUDA activation gradient failed");
    }
    if (layer.kind == 8) {
        const std::size_t d = layer.geo[1];
        if (dprev) {
            layer_norm_input_grad<<<blocks_for(rows), block>>>(x, layer.params[0]->w.value, dy, layer.scratch[0]->value,
                                                              layer.scratch[1]->value, dprev, rows, d);
        }
        layer_norm_param_grad<<<blocks_for(d), block>>>(x, dy, layer.scratch[0]->value, layer.scratch[1]->value,
                                                       layer.params[0]->g.value, layer.params[1]->g.value, rows, d);
        return launch_ok(error, error_size, "CUDA layer norm gradient failed");
    }
    if (layer.kind == 9) {
        const std::size_t count = c.batch * layer.inputs;
        if (dprev) add_values<<<blocks_for(count), block>>>(dprev, dy, count);
        return launch_ok(error, error_size, "CUDA positional encoding gradient failed");
    }
    if (layer.kind == 18) {
        const std::size_t count = c.batch * layer.inputs;
        PermuteShape shape{};
        for (int i = 0; i < 8; ++i) shape.g[i] = layer.geo[i];
        if (dprev) permute_backward<<<blocks_for(count), block>>>(dy, dprev, count, layer.inputs, shape);
        return launch_ok(error, error_size, "CUDA permute gradient failed");
    }
    if (layer.kind == 19) {
        const std::size_t count = c.batch * layer.inputs;
        bias_gradient<<<blocks_for(layer.inputs), block>>>(dy, layer.params[0]->g.value, c.batch, layer.inputs);
        if (dprev) add_values<<<blocks_for(count), block>>>(dprev, dy, count);
        return launch_ok(error, error_size, "CUDA learned positions gradient failed");
    }
    if (layer.kind == 10 || layer.kind == 15) {
        const ConvShape s = conv_shape_of(layer, c.batch);
        const std::size_t total = c.batch * layer.outputs;
        const float* dz = dy;
        if (layer.activation != 0) {
            nl_backward_kernel<<<blocks_for(total), block>>>(layer.scratch[0]->value, layer.output.value, dy,
                                                            layer.scratch[1]->value, total, layer.activation);
            if (!launch_ok(error, error_size, "CUDA convolution activation gradient failed")) return false;
            dz = layer.scratch[1]->value;
        }
        const std::size_t weight_count = static_cast<std::size_t>(s.out_channels) * s.channels * s.kernel_t * s.kernel * s.kernel;
        conv_weight_grad<<<blocks_for(weight_count), block>>>(x, dz, layer.params[0]->g.value, s);
        conv_bias_grad<<<blocks_for(static_cast<std::size_t>(s.out_channels)), block>>>(dz, layer.params[1]->g.value, s);
        if (dprev) conv_input_grad<<<blocks_for(c.batch * layer.inputs), block>>>(layer.params[0]->w.value, dz, dprev, s);
        return launch_ok(error, error_size, "CUDA convolution gradient failed");
    }
    if (layer.kind == 11 || layer.kind == 12) {
        const PoolShape s = pool_shape_of(layer, c.batch);
        if (dprev) pool_backward<<<blocks_for(c.batch * layer.inputs), block>>>(x, dy, dprev, s, layer.kind == 11 ? 1 : 0);
        return launch_ok(error, error_size, "CUDA pooling gradient failed");
    }
    if (layer.kind == 13) {
        if (dprev) {
            seq_pool_backward<<<blocks_for(c.batch * layer.inputs), block>>>(dy, dprev, c.batch, layer.geo[0], layer.geo[1], layer.geo[2]);
        }
        return launch_ok(error, error_size, "CUDA sequence pooling gradient failed");
    }
    if (layer.kind == 14) {
        const std::size_t t = layer.geo[0], d = layer.geo[1], heads = layer.geo[2];
        auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
        if (!sgemm_weight_grad(c, rows, d, d, s(3), dy, layer.params[6]->g.value, error, error_size)) return false;
        column_sum<<<blocks_for(d), block>>>(dy, layer.params[7]->g.value, rows, d);
        if (!sgemm_input_value(c, rows, d, d, layer.params[6]->w.value, dy, s(5), error, error_size)) return false;
        attention_back_rows<<<blocks_for(c.batch * heads * t), block>>>(s(4), s(5), s(1), s(2), s(9), s(6), c.batch, t, d, heads,
                                                                       layer.geo[3] != 0 ? 1 : 0);
        attention_back_keys<<<blocks_for(c.batch * t * d), block>>>(s(4), s(9), s(5), s(0), s(7), s(8), c.batch, t, d, heads);
        if (!launch_ok(error, error_size, "CUDA attention gradient failed")) return false;
        const std::size_t ups[3] = {6, 7, 8};
        for (std::size_t i = 0; i < 3; ++i) {
            column_sum<<<blocks_for(d), block>>>(s(ups[i]), layer.params[2 * i + 1]->g.value, rows, d);
            if (!launch_ok(error, error_size, "CUDA attention bias gradient failed")) return false;
            if (!sgemm_weight_grad(c, rows, d, d, x, s(ups[i]), layer.params[2 * i]->g.value, error, error_size) ||
                !sgemm_input_grad(c, rows, d, d, layer.params[2 * i]->w.value, s(ups[i]), dprev, error, error_size)) return false;
        }
        return true;
    }
    if (layer.kind == 20) {
        const std::size_t tq = layer.geo[0], d = layer.geo[1], heads = layer.geo[2], tk = layer.geo[3], dc = layer.geo[4];
        const std::size_t tap = layer.geo[5], offset = layer.geo[6], width = layer.geo[7];
        const std::size_t used = tk * dc, rows_k = c.batch * tk;
        auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
        if (!sgemm_weight_grad(c, rows, d, d, s(4), dy, layer.params[6]->g.value, error, error_size)) return false;
        column_sum<<<blocks_for(d), block>>>(dy, layer.params[7]->g.value, rows, d);
        if (!sgemm_input_value(c, rows, d, d, layer.params[6]->w.value, dy, s(5), error, error_size)) return false;
        cross_attention_back_rows<<<blocks_for(c.batch * heads * tq), block>>>(s(3), s(5), s(1), s(2), s(9), s(6), c.batch, tq, tk, d, heads);
        cross_attention_back_keys<<<blocks_for(c.batch * tk * d), block>>>(s(3), s(9), s(5), s(0), s(7), s(8), c.batch, tq, tk, d, heads);
        if (!launch_ok(error, error_size, "CUDA cross-attention gradient failed")) return false;
        column_sum<<<blocks_for(d), block>>>(s(6), layer.params[1]->g.value, rows, d);
        column_sum<<<blocks_for(d), block>>>(s(7), layer.params[3]->g.value, rows_k, d);
        column_sum<<<blocks_for(d), block>>>(s(8), layer.params[5]->g.value, rows_k, d);
        if (!launch_ok(error, error_size, "CUDA cross-attention bias gradient failed")) return false;
        if (!sgemm_weight_grad(c, rows, d, d, x, s(6), layer.params[0]->g.value, error, error_size) ||
            !sgemm_weight_grad(c, rows_k, dc, d, s(10), s(7), layer.params[2]->g.value, error, error_size) ||
            !sgemm_weight_grad(c, rows_k, dc, d, s(10), s(8), layer.params[4]->g.value, error, error_size) ||
            !sgemm_input_grad(c, rows, d, d, layer.params[0]->w.value, s(6), dprev, error, error_size)) return false;
        if (tap == 0) return true;
        if (!sgemm_input_value(c, rows_k, dc, d, layer.params[2]->w.value, s(7), s(11), error, error_size) ||
            !sgemm_input_grad(c, rows_k, dc, d, layer.params[4]->w.value, s(8), s(11), error, error_size)) return false;
        context_scatter_add<<<blocks_for(c.batch * used), block>>>(s(11), c.layers[tap - 1]->delta.value, c.batch, width, offset, used);
        return launch_ok(error, error_size, "CUDA cross-attention context gradient failed");
    }
    if (layer.kind == 16) return fusion_backward(c, layer, x, error, error_size);
    if (layer.kind == 6) {
        const std::size_t d = layer.geo[1], ff = layer.geo[2];
        float* gate = layer.scratch[0]->value;
        float* up = layer.scratch[1]->value;
        float* act = layer.scratch[2]->value;
        float* dact = layer.scratch[3]->value;
        float* dgate = layer.scratch[4]->value;
        float* dup = layer.scratch[5]->value;
        if (!sgemm_weight_grad(c, rows, ff, d, act, dy, layer.params[2]->g.value, error, error_size)) return false;
        const float alpha = 1.0f, beta = 0.0f;
        if (!blas_ok(cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(ff), static_cast<int>(rows), static_cast<int>(d),
                                 &alpha, layer.params[2]->w.value, static_cast<int>(d), dy, static_cast<int>(d), &beta, dact,
                                 static_cast<int>(ff)), error, error_size, "CUDA swiglu activation gradient failed")) return false;
        swiglu_back<<<blocks_for(rows * ff), block>>>(gate, up, dact, dgate, dup, rows * ff);
        if (!launch_ok(error, error_size, "CUDA swiglu gradient failed")) return false;
        return sgemm_weight_grad(c, rows, d, ff, x, dgate, layer.params[0]->g.value, error, error_size) &&
               sgemm_weight_grad(c, rows, d, ff, x, dup, layer.params[1]->g.value, error, error_size) &&
               sgemm_input_grad(c, rows, d, ff, layer.params[0]->w.value, dgate, dprev, error, error_size) &&
               sgemm_input_grad(c, rows, d, ff, layer.params[1]->w.value, dup, dprev, error, error_size);
    }
    const std::size_t t = layer.geo[0], d = layer.geo[1], heads = layer.geo[2], kv = layer.geo[3], hd = layer.geo[4], rd = layer.geo[5];
    const std::size_t adim = heads * hd, kvdim = kv * hd;
    auto s = [&](std::size_t k) { return layer.scratch[k]->value; };
    const float alpha = 1.0f, beta = 0.0f;
    if (!sgemm_weight_grad(c, rows, adim, d, s(9), dy, layer.params[3]->g.value, error, error_size)) return false;
    if (!blas_ok(cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(adim), static_cast<int>(rows), static_cast<int>(d),
                             &alpha, layer.params[3]->w.value, static_cast<int>(d), dy, static_cast<int>(d), &beta, s(10),
                             static_cast<int>(adim)), error, error_size, "CUDA attention output gradient failed")) return false;
    gate_backward<<<blocks_for(rows * adim), block>>>(s(0), s(8), s(10), s(12), s(11), rows * adim, heads, hd);
    if (!launch_ok(error, error_size, "CUDA attention gate gradient failed")) return false;
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    attn_back_scores<<<static_cast<unsigned>(c.batch * heads * t), 128, 128 * sizeof(float)>>>(
        s(7), s(11), s(2), s(4), s(17), s(13), t, heads, kv, hd, scale, layer.geo[6]);
    if (!launch_ok(error, error_size, "CUDA attention score gradient failed")) return false;
    attn_back_kv<<<static_cast<unsigned>(c.batch * kv * t), 128>>>(s(7), s(17), s(11), s(3), s(14), s(16), t, heads, kv, hd, layer.geo[6]);
    if (!launch_ok(error, error_size, "CUDA attention key gradient failed")) return false;
    attn_norm_back<<<static_cast<unsigned>(rows * (heads + kv)), 128, (hd + 128) * sizeof(float)>>>(
        s(13), s(14), s(0), s(1), s(5), s(6), layer.params[4]->w.value, layer.params[5]->w.value, s(18), s(19), s(12), s(15),
        t, heads, kv, hd, rd);
    if (!launch_ok(error, error_size, "CUDA attention norm gradient failed")) return false;
    norm_weight_grad<<<blocks_for(hd), block>>>(s(13), s(0), s(5), layer.params[4]->g.value, rows * heads, hd * 2, hd);
    norm_weight_grad<<<blocks_for(hd), block>>>(s(14), s(1), s(6), layer.params[5]->g.value, rows * kv, hd, hd);
    if (!launch_ok(error, error_size, "CUDA attention norm weight gradient failed")) return false;
    return sgemm_weight_grad(c, rows, d, adim * 2, x, s(12), layer.params[0]->g.value, error, error_size) &&
           sgemm_weight_grad(c, rows, d, kvdim, x, s(15), layer.params[1]->g.value, error, error_size) &&
           sgemm_weight_grad(c, rows, d, kvdim, x, s(16), layer.params[2]->g.value, error, error_size) &&
           sgemm_input_grad(c, rows, d, adim * 2, layer.params[0]->w.value, s(12), dprev, error, error_size) &&
           sgemm_input_grad(c, rows, d, kvdim, layer.params[1]->w.value, s(15), dprev, error, error_size) &&
           sgemm_input_grad(c, rows, d, kvdim, layer.params[2]->w.value, s(16), dprev, error, error_size);
}

bool token_ce_step(GraphContext& c, DenseGpuLayer& last, char* error, std::size_t error_size) {
    const std::size_t positions = c.batch * c.tokens;
    if (cudaMemset(c.valid.value, 0, sizeof(float)) != cudaSuccess) {
        error_text(error, error_size, "could not reset CUDA token counter"); return false;
    }
    count_valid<<<blocks_for(positions), 256>>>(c.y.value, positions, c.valid.value);
    token_ce_delta<<<static_cast<unsigned>(positions), 256, 256 * sizeof(float)>>>(
        last.output.value, c.y.value, last.delta.value, c.vocab, c.valid.value, c.loss.value);
    return launch_ok(error, error_size, "CUDA token loss failed");
}

bool graph_forward(GraphContext& c, char* error, std::size_t error_size) {
    constexpr int threads = 256;
    const float alpha = 1.0f, beta = 0.0f;
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        auto& layer = *c.layers[i];
        const float* previous = i == 0 ? c.x.value : c.layers[i - 1]->output.value;
        const std::size_t count = c.batch * layer.outputs;
        if (layer.residual) {
            const float* tapped = layer.tap == 0 ? c.x.value : c.layers[layer.tap - 1]->output.value;
            add_residual<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
                layer.output.value, previous, tapped, count);
            if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA residual addition failed"); return false; }
            continue;
        }
        if (layer.kind != 0) {
            if (!lm_forward(c, i, error, error_size)) return false;
            continue;
        }
        if (cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_N,
                static_cast<int>(layer.outputs), static_cast<int>(c.batch), static_cast<int>(layer.inputs),
                &alpha, layer.params[0]->w.value, static_cast<int>(layer.outputs), previous,
                static_cast<int>(layer.inputs), &beta, layer.output.value,
                static_cast<int>(layer.outputs)) != CUBLAS_STATUS_SUCCESS) {
            error_text(error, error_size, "CUDA graph dense multiply failed"); return false;
        }
        bias_act<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
            layer.output.value, layer.params[1]->w.value, c.batch, layer.outputs, layer.activation);
        if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph activation failed"); return false; }
    }
    return true;
}

std::size_t graph_target_count(const GraphContext& c) {
    if (c.loss_kind == 0) return c.batch * c.outputs;
    if (c.loss_kind == 2) return c.batch * c.tokens;
    return c.batch;
}

std::size_t graph_state_size(const GraphContext& c) {
    std::size_t count = 0;
    for (const auto& layer : c.layers) for (const auto& param : layer->params) count += 3 * param->count;
    return count;
}

std::size_t graph_parameter_count(const GraphContext& c) {
    std::size_t count = 0;
    for (const auto& layer : c.layers) for (const auto& param : layer->params) count += param->count;
    return count;
}

void graph_state_arrays(GraphContext& c, std::vector<DeviceArray*>& arrays,
                        std::vector<std::size_t>& counts) {
    for (auto& layer : c.layers) {
        for (auto& param : layer->params) {
            arrays.insert(arrays.end(), {&param->w, &param->m, &param->v});
            counts.insert(counts.end(), {param->count, param->count, param->count});
        }
    }
}

bool graph_backward(GraphContext& c, char* error, std::size_t error_size) {
    if (cudaMemset(c.loss.value, 0, sizeof(float)) != cudaSuccess) {
        error_text(error, error_size, "could not reset CUDA graph loss accumulator"); return false;
    }
    constexpr int threads = 256;
    for (auto& layer : c.layers) {
        if (cudaMemset(layer->delta.value, 0, layer->delta.bytes) != cudaSuccess) {
            error_text(error, error_size, "could not reset CUDA graph gradients"); return false;
        }
    }
    auto& last = *c.layers.back();
    const std::size_t output_count = c.batch * c.outputs;
    if (c.loss_kind == 2) {
        if (!token_ce_step(c, last, error, error_size)) return false;
    } else if (c.loss_kind == 0) {
        output_delta_raw<<<static_cast<unsigned>((output_count + threads - 1) / threads), threads>>>(
            last.output.value, c.y.value, last.delta.value, output_count, c.loss.value);
    } else {
        softmax_ce_delta<<<static_cast<unsigned>((c.batch + threads - 1) / threads), threads>>>(
            last.output.value, c.y.value, last.delta.value, c.batch, c.outputs, c.loss.value);
    }
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph output gradient failed"); return false; }
    const float alpha = 1.0f, beta = 1.0f, clear = 0.0f;
    for (std::size_t reverse = c.layers.size(); reverse-- > 0;) {
        auto& layer = c.layers[reverse];
        const std::size_t count = c.batch * layer->outputs;
        if (layer->residual) {
            if (reverse > 0) {
                add_values<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
                    c.layers[reverse - 1]->delta.value, layer->delta.value, count);
            }
            if (layer->tap > 0) {
                add_values<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
                    c.layers[layer->tap - 1]->delta.value, layer->delta.value, count);
            }
            if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA residual gradient accumulation failed"); return false; }
            continue;
        }
        if (layer->kind != 0) {
            if (!lm_backward(c, reverse, error, error_size)) return false;
            continue;
        }
        hidden_delta<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
            layer->delta.value, layer->output.value, count, layer->activation);
        if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph activation gradient failed"); return false; }
        const float* previous = reverse == 0 ? c.x.value : c.layers[reverse - 1]->output.value;
        if (cublasSgemm(c.blas, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(layer->outputs), static_cast<int>(layer->inputs), static_cast<int>(c.batch),
                &alpha, layer->delta.value, static_cast<int>(layer->outputs), previous,
                static_cast<int>(layer->inputs), &clear, layer->params[0]->g.value,
                static_cast<int>(layer->outputs)) != CUBLAS_STATUS_SUCCESS) {
            error_text(error, error_size, "CUDA graph weight-gradient multiply failed"); return false;
        }
        bias_gradient<<<static_cast<unsigned>((layer->outputs + threads - 1) / threads), threads>>>(
            layer->delta.value, layer->params[1]->g.value, c.batch, layer->outputs);
        if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph bias gradient failed"); return false; }
        if (reverse > 0) {
            auto& previous_layer = *c.layers[reverse - 1];
            if (cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(layer->inputs), static_cast<int>(c.batch), static_cast<int>(layer->outputs),
                    &alpha, layer->params[0]->w.value, static_cast<int>(layer->outputs), layer->delta.value,
                    static_cast<int>(layer->outputs), &beta, previous_layer.delta.value,
                    static_cast<int>(layer->inputs)) != CUBLAS_STATUS_SUCCESS) {
                error_text(error, error_size, "CUDA graph hidden-gradient multiply failed"); return false;
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph backward pass failed"); return false; }
    return true;
}

bool graph_gradients(GraphContext& c, const double* input, const double* target,
                     char* error, std::size_t error_size) {
    if (!upload(c.x.value, input, c.batch * c.inputs) || !upload(c.y.value, target, graph_target_count(c))) {
        error_text(error, error_size, "could not upload CUDA graph minibatch"); return false;
    }
    if (!graph_forward(c, error, error_size)) return false;
    return graph_backward(c, error, error_size);
}

} // namespace

extern "C" int csy_ai_cuda_runtime_create(
    std::size_t batch, std::size_t inputs, std::size_t hidden, std::size_t outputs,
    int hidden_activation, int output_activation, int loss_kind,
    const double* w1, const double* b1, const double* w2, const double* b2,
    void** result, char* error, std::size_t error_size) {
    if (!result || !w1 || !b1 || !w2 || !b2 || !batch || !inputs || !hidden || !outputs ||
        hidden_activation < 0 || hidden_activation > 3 || output_activation < 0 || output_activation > 3 ||
        loss_kind < 0 || loss_kind > 1 || (loss_kind == 1 && output_activation != 0) ||
        batch > INT_MAX || inputs > INT_MAX || hidden > INT_MAX || outputs > INT_MAX) {
        error_text(error, error_size, "invalid persistent CUDA MLP dimensions or arguments"); return 1;
    }
    MlpContext* context = new (std::nothrow) MlpContext{};
    if (!context) { error_text(error, error_size, "could not allocate CUDA trainer context"); return 2; }
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count < 1) {
        char message[256];
        std::snprintf(message, sizeof(message), "CUDA device unavailable: %s",
                      device_status == cudaSuccess ? "no CUDA device was found" : cudaGetErrorString(device_status));
        error_text(error, error_size, message);
        delete context; return 3;
    }
    int device_id = 0;
    cudaDeviceProp properties{};
    if (cudaGetDevice(&device_id) != cudaSuccess || cudaGetDeviceProperties(&properties, device_id) != cudaSuccess) {
        error_text(error, error_size, "CUDA device information could not be read");
        delete context; return 4;
    }
    std::snprintf(context->device_name, sizeof(context->device_name), "%s", properties.name);
    context->batch = batch; context->inputs = inputs; context->hidden = hidden;
    context->outputs = outputs; context->hidden_activation = hidden_activation;
    context->output_activation = output_activation; context->loss_kind = loss_kind;
    if (!allocate(*context) || !upload(context->w1.value, w1, inputs * hidden) ||
        !upload(context->b1.value, b1, hidden) || !upload(context->w2.value, w2, hidden * outputs) ||
        !upload(context->b2.value, b2, outputs) ||
        cublasCreate(&context->blas) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "could not initialize persistent CUDA model/optimizer buffers");
        delete context; return 3;
    }
    *result = context;
    return 0;
}

extern "C" int csy_ai_cuda_runtime_train_step(void* handle, const double* input,
    const double* target, double learning_rate, double weight_decay, double* loss, std::uint64_t* step,
    char* error, std::size_t error_size) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c || !input || !target || !loss || !step || !std::isfinite(learning_rate) || learning_rate <= 0.0 ||
        !std::isfinite(weight_decay) || weight_decay < 0.0 || c->steps == UINT64_MAX) {
        error_text(error, error_size, "invalid persistent CUDA train_step arguments"); return 1;
    }
    const std::size_t target_count = c->loss_kind == 0 ? c->batch * c->outputs : c->batch;
    if (!upload(c->x.value, input, c->batch * c->inputs) || !upload(c->y.value, target, target_count)) {
        error_text(error, error_size, "could not upload CUDA minibatch"); return 2;
    }
    if (!forward(*c, error, error_size)) return 3;
    if (cudaMemset(c->loss.value, 0, sizeof(float)) != cudaSuccess) {
        error_text(error, error_size, "could not reset CUDA loss accumulator"); return 4;
    }
    constexpr int threads = 256;
    const std::size_t output_count = c->batch * c->outputs;
    const std::size_t hidden_count = c->batch * c->hidden;
    if (c->loss_kind == 0) {
        output_delta<<<static_cast<unsigned>((output_count + threads - 1) / threads), threads>>>(
            c->z.value, c->y.value, c->dz.value, output_count, c->output_activation, c->loss.value);
    } else {
        softmax_ce_delta<<<static_cast<unsigned>((c->batch + threads - 1) / threads), threads>>>(
            c->z.value, c->y.value, c->dz.value, c->batch, c->outputs, c->loss.value);
    }
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA output gradient failed"); return 5; }
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasSgemm(c->blas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(c->hidden), static_cast<int>(c->batch), static_cast<int>(c->outputs),
            &alpha, c->w2.value, static_cast<int>(c->outputs), c->dz.value,
            static_cast<int>(c->outputs), &beta, c->dh.value, static_cast<int>(c->hidden)) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "CUDA hidden gradient multiply failed"); return 6;
    }
    hidden_delta<<<static_cast<unsigned>((hidden_count + threads - 1) / threads), threads>>>(
        c->dh.value, c->h.value, hidden_count, c->hidden_activation);
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA hidden gradient failed"); return 7; }
    if (cublasSgemm(c->blas, CUBLAS_OP_N, CUBLAS_OP_T,
            static_cast<int>(c->hidden), static_cast<int>(c->inputs), static_cast<int>(c->batch),
            &alpha, c->dh.value, static_cast<int>(c->hidden), c->x.value,
            static_cast<int>(c->inputs), &beta, c->gw1.value, static_cast<int>(c->hidden)) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemm(c->blas, CUBLAS_OP_N, CUBLAS_OP_T,
            static_cast<int>(c->outputs), static_cast<int>(c->hidden), static_cast<int>(c->batch),
            &alpha, c->dz.value, static_cast<int>(c->outputs), c->h.value,
            static_cast<int>(c->hidden), &beta, c->gw2.value, static_cast<int>(c->outputs)) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "CUDA parameter gradient multiply failed"); return 8;
    }
    bias_gradient<<<static_cast<unsigned>((c->hidden + threads - 1) / threads), threads>>>(c->dh.value, c->gb1.value, c->batch, c->hidden);
    bias_gradient<<<static_cast<unsigned>((c->outputs + threads - 1) / threads), threads>>>(c->dz.value, c->gb2.value, c->batch, c->outputs);
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA bias gradient failed"); return 9; }
    const std::uint64_t next_step = c->steps + 1;
    const float rate = static_cast<float>(learning_rate), inverse_batch = 1.0f / static_cast<float>(c->batch);
    const float decay = static_cast<float>(weight_decay);
    const float correction1 = static_cast<float>(1.0 - std::pow(0.9, static_cast<double>(next_step)));
    const float correction2 = static_cast<float>(1.0 - std::pow(0.999, static_cast<double>(next_step)));
    auto apply = [&](DeviceArray& p, DeviceArray& m, DeviceArray& v, DeviceArray& g, std::size_t count) {
        adamw<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
            p.value, m.value, v.value, g.value, count, rate, inverse_batch, decay, correction1, correction2, 1.0f);
    };
    apply(c->w1, c->mw1, c->vw1, c->gw1, c->inputs * c->hidden);
    apply(c->b1, c->mb1, c->vb1, c->gb1, c->hidden);
    apply(c->w2, c->mw2, c->vw2, c->gw2, c->hidden * c->outputs);
    apply(c->b2, c->mb2, c->vb2, c->gb2, c->outputs);
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA AdamW parameter update failed"); return 10; }
    float loss_value = 0.0f;
    if (cudaMemcpy(&loss_value, c->loss.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        !std::isfinite(loss_value)) { error_text(error, error_size, "CUDA loss readback failed"); return 10; }
    *loss = static_cast<double>(loss_value / static_cast<float>(c->batch));
    *step = c->steps = next_step;
    return 0;
}

extern "C" int csy_ai_cuda_runtime_evaluate(void* handle, const double* input,
    const double* target, double* predictions, double* loss, char* error, std::size_t error_size) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c || !input || !target || !predictions || !loss) {
        error_text(error, error_size, "invalid persistent CUDA evaluate arguments"); return 1;
    }
    const std::size_t target_count = c->loss_kind == 0 ? c->batch * c->outputs : c->batch;
    if (!upload(c->x.value, input, c->batch * c->inputs) || !upload(c->y.value, target, target_count) ||
        !forward(*c, error, error_size)) return 2;
    if (cudaMemset(c->loss.value, 0, sizeof(float)) != cudaSuccess) {
        error_text(error, error_size, "could not reset CUDA loss accumulator"); return 3;
    }
    constexpr int threads = 256;
    const std::size_t count = c->batch * c->outputs;
    if (c->loss_kind == 0) {
        output_delta<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
            c->z.value, c->y.value, c->dz.value, count, c->output_activation, c->loss.value);
    } else {
        softmax_ce_delta<<<static_cast<unsigned>((c->batch + threads - 1) / threads), threads>>>(
            c->z.value, c->y.value, c->dz.value, c->batch, c->outputs, c->loss.value);
    }
    std::vector<float> values(count);
    float loss_value = 0.0f;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(values.data(), c->z.value, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&loss_value, c->loss.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        error_text(error, error_size, "CUDA evaluation readback failed"); return 4;
    }
    for (std::size_t i = 0; i < count; ++i) predictions[i] = values[i];
    *loss = static_cast<double>(loss_value / static_cast<float>(c->batch));
    return 0;
}

extern "C" int csy_ai_cuda_runtime_destroy(void* handle) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c) return 0;
    if (c->blas) cublasDestroy(c->blas);
    c->blas = nullptr;
    delete c;
    return 0;
}

extern "C" int csy_ai_cuda_runtime_info(void* handle, char* device_name,
    std::size_t device_name_size, std::uint64_t* device_bytes, std::uint64_t* steps) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c || !device_name || !device_name_size || !device_bytes || !steps) return 1;
    std::snprintf(device_name, device_name_size, "%s", c->device_name);
    *device_bytes = c->device_bytes;
    *steps = c->steps;
    return 0;
}

extern "C" std::size_t csy_ai_cuda_runtime_state_size(void* handle) {
    auto* c = static_cast<MlpContext*>(handle);
    return c ? 3 * (c->inputs * c->hidden + c->hidden + c->hidden * c->outputs + c->outputs) : 0;
}

extern "C" int csy_ai_cuda_runtime_export(void* handle, double* state,
    std::size_t capacity, std::uint64_t* steps, char* error, std::size_t error_size) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c || !state || !steps || capacity != csy_ai_cuda_runtime_state_size(handle)) {
        error_text(error, error_size, "invalid CUDA trainer export buffer"); return 1;
    }
    DeviceArray* arrays[] = {&c->w1,&c->mw1,&c->vw1,&c->b1,&c->mb1,&c->vb1,
        &c->w2,&c->mw2,&c->vw2,&c->b2,&c->mb2,&c->vb2};
    const std::size_t counts[] = {c->inputs*c->hidden,c->inputs*c->hidden,c->inputs*c->hidden,
        c->hidden,c->hidden,c->hidden,c->hidden*c->outputs,c->hidden*c->outputs,c->hidden*c->outputs,
        c->outputs,c->outputs,c->outputs};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < sizeof(counts)/sizeof(counts[0]); ++i) {
        std::vector<float> values(counts[i]);
        if (cudaMemcpy(values.data(), arrays[i]->value, counts[i]*sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            error_text(error, error_size, "CUDA trainer state download failed"); return 2;
        }
        for (std::size_t j = 0; j < counts[i]; ++j) state[offset++] = values[j];
    }
    *steps = c->steps;
    return 0;
}

extern "C" int csy_ai_cuda_runtime_import(void* handle, const double* state,
    std::size_t count, std::uint64_t steps, char* error, std::size_t error_size) {
    auto* c = static_cast<MlpContext*>(handle);
    if (!c || !state || count != csy_ai_cuda_runtime_state_size(handle)) {
        error_text(error, error_size, "invalid CUDA trainer restore buffer"); return 1;
    }
    for (std::size_t i = 0; i < count; ++i) if (!std::isfinite(state[i])) {
        error_text(error, error_size, "CUDA trainer restore state contains a non-finite value"); return 2;
    }
    DeviceArray* arrays[] = {&c->w1,&c->mw1,&c->vw1,&c->b1,&c->mb1,&c->vb1,
        &c->w2,&c->mw2,&c->vw2,&c->b2,&c->mb2,&c->vb2};
    const std::size_t counts[] = {c->inputs*c->hidden,c->inputs*c->hidden,c->inputs*c->hidden,
        c->hidden,c->hidden,c->hidden,c->hidden*c->outputs,c->hidden*c->outputs,c->hidden*c->outputs,
        c->outputs,c->outputs,c->outputs};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < sizeof(counts)/sizeof(counts[0]); ++i) {
        std::vector<float> values(counts[i]);
        for (std::size_t j = 0; j < counts[i]; ++j) values[j] = static_cast<float>(state[offset++]);
        if (cudaMemcpy(arrays[i]->value, values.data(), counts[i]*sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            error_text(error, error_size, "CUDA trainer state upload failed"); return 3;
        }
    }
    c->steps = steps;
    return 0;
}

static bool valid_layer(const LayerDesc& d, std::size_t previous_width, const std::vector<std::size_t>& tap_widths, std::size_t batch) {
    if (d.in != previous_width || !d.out || d.in > INT_MAX || d.out > INT_MAX ||
        d.in > static_cast<std::size_t>(-1) / batch || d.out > static_cast<std::size_t>(-1) / batch ||
        d.param_count > 8 || batch * d.in > INT_MAX || batch * d.out > INT_MAX) return false;
    bool valid = false;
    const std::size_t* g = d.geo;
    const std::size_t* p = d.param_sizes;
    if (d.kind == 0) {
        valid = d.activation >= 0 && d.activation <= 3 && d.param_count == 2 && p[0] == d.in * d.out && p[1] == d.out;
    } else if (d.kind == 1) {
        valid = d.activation == 0 && d.tap < tap_widths.size() && d.in == d.out && d.param_count == 0 && tap_widths[d.tap] == d.in;
    } else if (d.kind == 2) {
        valid = g[0] && g[1] && g[2] && d.in == g[0] && d.out == g[0] * g[2] && d.param_count == 1 && p[0] == g[1] * g[2];
    } else if (d.kind == 3) {
        valid = g[0] && g[1] && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 1 && p[0] == g[1] && d.real[0] > 0.0;
    } else if (d.kind == 4) {
        valid = g[0] && g[1] && g[2] && d.in == g[0] * g[1] && d.out == g[0] * g[2] && d.activation >= 0 && d.activation <= 6 &&
                (g[3] != 0 ? (d.param_count == 1 && p[0] == g[1] * g[2]) :
                             (d.param_count == 2 && p[0] == g[1] * g[2] && p[1] == g[2]));
    } else if (d.kind == 5) {
        const std::size_t t = g[0], dim = g[1], heads = g[2], kv = g[3], hd = g[4], rd = g[5];
        valid = t && dim && heads && kv && hd && heads % kv == 0 && rd >= 2 && rd % 2 == 0 && rd <= hd &&
                d.in == t * dim && d.out == d.in && d.param_count == 6 && d.real[0] > 1.0 && d.real[1] > 0.0 && g[6] <= t &&
                p[0] == dim * heads * hd * 2 && p[1] == dim * kv * hd && p[2] == dim * kv * hd && p[3] == heads * hd * dim &&
                p[4] == hd && p[5] == hd && hd <= INT_MAX && heads * hd <= INT_MAX / 2 && t <= INT_MAX / (heads ? heads : 1);
    } else if (d.kind == 6) {
        valid = g[0] && g[1] && g[2] && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 3 && p[0] == g[1] * g[2] &&
                p[1] == g[1] * g[2] && p[2] == g[1] * g[2];
    } else if (d.kind == 7) {
        valid = d.activation >= 0 && d.activation <= 6 && d.in == d.out && d.param_count == 0;
    } else if (d.kind == 8) {
        valid = g[0] && g[1] && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 2 && p[0] == g[1] && p[1] == g[1] &&
                d.real[0] > 0.0;
    } else if (d.kind == 9) {
        valid = g[0] && g[1] && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 0;
        if (valid && g[2] != 0) valid = g[0] % g[2] == 0 && g[1] % 4 == 0;
    } else if (d.kind == 18) {
        valid = d.out == d.in && d.in && d.param_count == 0 && d.in <= INT_MAX;
        if (valid && g[0] == 0) valid = g[1] && g[2] && g[1] * g[2] == d.in;
        else if (valid && g[0] == 1) {
            valid = g[1] && g[2] && g[3] && g[4] && g[5] && g[6] && g[7] && g[2] % g[5] == 0 && g[3] % g[6] == 0 && g[4] % g[7] == 0 &&
                    g[1] * g[2] * g[3] * g[4] == d.in;
        } else valid = false;
    } else if (d.kind == 19) {
        valid = g[0] && g[1] && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 1 && p[0] == d.in;
    } else if (d.kind == 10) {
        valid = g[0] && g[1] && g[2] && g[3] && g[4] && g[5] && g[1] + 2 * g[6] >= g[4] && g[2] + 2 * g[6] >= g[4] &&
                g[0] <= INT_MAX && g[1] <= INT_MAX && g[2] <= INT_MAX && g[3] <= INT_MAX && g[4] <= INT_MAX && g[5] <= INT_MAX &&
                g[6] <= INT_MAX && d.activation >= 0 && d.activation <= 6;
        if (valid) {
            const std::size_t oh = (g[1] + 2 * g[6] - g[4]) / g[5] + 1, ow = (g[2] + 2 * g[6] - g[4]) / g[5] + 1;
            valid = d.in == g[0] * g[1] * g[2] && d.out == g[3] * oh * ow && d.param_count == 2 &&
                    p[0] == g[3] * g[0] * g[4] * g[4] && p[1] == g[3];
        }
    } else if (d.kind == 11 || d.kind == 12) {
        valid = g[0] && g[1] && g[2] && g[3] && g[4] && g[1] >= g[3] && g[2] >= g[3] && g[0] <= INT_MAX && g[1] <= INT_MAX &&
                g[2] <= INT_MAX && g[3] <= INT_MAX && g[4] <= INT_MAX && d.param_count == 0;
        if (valid) {
            const std::size_t oh = (g[1] - g[3]) / g[4] + 1, ow = (g[2] - g[3]) / g[4] + 1;
            valid = d.in == g[0] * g[1] * g[2] && d.out == g[0] * oh * ow;
        }
    } else if (d.kind == 13) {
        valid = g[0] && g[1] && g[2] <= 2 && d.in == g[0] * g[1] && d.out == g[1] && d.param_count == 0;
    } else if (d.kind == 14) {
        valid = g[0] && g[1] && g[2] && g[1] % g[2] == 0 && d.in == g[0] * g[1] && d.out == d.in && d.param_count == 8 &&
                p[0] == g[1] * g[1] && p[1] == g[1] && p[2] == g[1] * g[1] && p[3] == g[1] && p[4] == g[1] * g[1] &&
                p[5] == g[1] && p[6] == g[1] * g[1] && p[7] == g[1];
    } else if (d.kind == 15) {
        valid = g[0] && g[1] && g[2] && g[3] && g[4] && g[5] && g[6] && g[7] && g[8] && g[1] + 2 * g[9] >= g[5] &&
                g[2] + 2 * g[10] >= g[6] && g[3] + 2 * g[10] >= g[6] && d.activation >= 0 && d.activation <= 6;
        for (int i = 0; i < 11; ++i) valid = valid && g[i] <= INT_MAX;
        if (valid) {
            const std::size_t ot = (g[1] + 2 * g[9] - g[5]) / g[7] + 1, oh = (g[2] + 2 * g[10] - g[6]) / g[8] + 1,
                              ow = (g[3] + 2 * g[10] - g[6]) / g[8] + 1;
            valid = d.in == g[0] * g[1] * g[2] * g[3] && d.out == g[4] * ot * oh * ow && d.param_count == 2 &&
                    p[0] == g[4] * g[0] * g[5] * g[6] * g[6] && p[1] == g[4];
        }
    } else if (d.kind == 16) {
        valid = g[0] >= 1 && g[0] <= 16 && d.nested >= g[0] && d.param_count == 0;
    } else if (d.kind == 20) {
        const std::size_t tq = g[0], dim = g[1], heads = g[2], tk = g[3], dc = g[4], tap = g[5], offset = g[6], width = g[7];
        valid = tq && dim && heads && tk && dc && dim % heads == 0 && d.in == tq * dim && d.out == d.in && d.param_count == 8 &&
                tap == d.tap && tap < tap_widths.size() && tap_widths[tap] == width && offset <= width &&
                tk <= INT_MAX / dc && tk * dc <= width - offset && dim <= INT_MAX && tk <= INT_MAX / dim &&
                tq <= INT_MAX / heads && dc <= INT_MAX / dim &&
                p[0] == dim * dim && p[1] == dim && p[2] == dc * dim && p[3] == dim && p[4] == dc * dim && p[5] == dim &&
                p[6] == dim * dim && p[7] == dim;
        if (valid && (batch > INT_MAX / (tk * dim) || batch > INT_MAX / (heads * tq * tk))) valid = false;
    }
    if (d.kind >= 2 && d.kind <= 6 && valid && (batch > INT_MAX / g[0] || g[0] > INT_MAX)) valid = false;
    return valid;
}

static int create_or_estimate(std::size_t batch, std::size_t inputs,
    std::size_t layer_count, const void* layer_descriptions, int loss_kind,
    const double* const* parameters, void** result, std::uint64_t* estimate, char* error, std::size_t error_size) {
    const LayerDesc* descs = static_cast<const LayerDesc*>(layer_descriptions);
    const bool planning = estimate != nullptr;
    if (!batch || !inputs || !layer_count || !descs || (!planning && !parameters) || (!planning && !result) ||
        loss_kind < 0 || loss_kind > 2 || batch > INT_MAX || inputs > INT_MAX) {
        error_text(error, error_size, "invalid CUDA graph dimensions or arguments"); return 1;
    }
    std::size_t parameter_total = 0;
    bool has_parameters = false;
    std::size_t tokens = 0, vocab = 0;
    std::size_t top_layers = 0;
    const LayerDesc* tail = nullptr;
    std::vector<std::size_t> top_widths{inputs};
    auto check_parameters = [&](const LayerDesc& d) {
        parameter_total += d.param_count;
        for (std::size_t j = 0; j < d.param_count; ++j) {
            if ((!planning && !parameters[parameter_total - d.param_count + j]) || !d.param_sizes[j] || d.param_sizes[j] > INT_MAX * 4ULL) return false;
        }
        if (d.param_count) has_parameters = true;
        return true;
    };
    for (std::size_t i = 0; i < layer_count;) {
        const LayerDesc& d = descs[i];
        if (d.kind == 17 || (d.kind == 16 && top_layers != 0) || (d.kind != 16 && d.nested != 0)) {
            error_text(error, error_size, "invalid CUDA graph layer description"); return 1;
        }
        if (!valid_layer(d, top_widths.back(), top_widths, batch)) {
            error_text(error, error_size, "invalid CUDA graph layer description"); return 1;
        }
        if (!check_parameters(d)) {
            error_text(error, error_size, "invalid CUDA graph layer or parameter buffers"); return 1;
        }
        std::size_t next = i + 1;
        if (d.kind == 16) {
            next = i + 1 + d.nested;
            if (next > layer_count) { error_text(error, error_size, "invalid CUDA graph layer description"); return 1; }
            std::size_t in_total = 0, out_total = 0, cursor = i + 1;
            for (std::size_t b = 0; b < d.geo[0]; ++b) {
                if (cursor >= next || descs[cursor].kind != 17) {
                    error_text(error, error_size, "invalid CUDA graph fusion description"); return 1;
                }
                const LayerDesc& branch = descs[cursor++];
                if (!branch.in || !branch.out || branch.param_count != 0 || branch.in > INT_MAX || branch.out > INT_MAX ||
                    branch.geo[1] != in_total || branch.geo[2] != out_total || branch.geo[0] > next - cursor) {
                    error_text(error, error_size, "invalid CUDA graph fusion description"); return 1;
                }
                std::vector<std::size_t> widths{branch.in};
                for (std::size_t s = 0; s < branch.geo[0]; ++s) {
                    const LayerDesc& step = descs[cursor++];
                    if (step.kind >= 16 || step.nested != 0 || !valid_layer(step, widths.back(), widths, batch) || !check_parameters(step)) {
                        error_text(error, error_size, "invalid CUDA graph fusion layer description"); return 1;
                    }
                    widths.push_back(step.out);
                }
                if (widths.back() != branch.out) { error_text(error, error_size, "invalid CUDA graph fusion description"); return 1; }
                in_total += branch.in;
                out_total += branch.out;
            }
            if (cursor != next || d.in != in_total + d.geo[0] || d.out != out_total) {
                error_text(error, error_size, "invalid CUDA graph fusion description"); return 1;
            }
        }
        top_widths.push_back(d.out);
        tail = &d;
        ++top_layers;
        i = next;
        if (next == layer_count && d.kind == 4) { tokens = d.geo[0]; vocab = d.geo[2]; }
    }
    if (!tail) { error_text(error, error_size, "invalid CUDA graph layer description"); return 1; }
    if (!has_parameters) {
        error_text(error, error_size, "CUDA graph needs at least one layer with parameters"); return 1;
    }
    if (loss_kind == 1 && ((tail->kind != 0 && tail->kind != 4) || tail->activation != 0)) {
        error_text(error, error_size, "CUDA softmax cross-entropy requires a linear output layer"); return 1;
    }
    if (loss_kind == 2 && (tail->kind != 4 || vocab < 2)) {
        error_text(error, error_size, "CUDA token cross-entropy requires a language-model head as the last layer"); return 1;
    }
    if (loss_kind != 2 && (tail->kind == 5 || tail->kind == 6 || tail->kind == 16)) {
        error_text(error, error_size, "CUDA graph cannot end with this layer for the selected loss"); return 1;
    }
    auto* context = new (std::nothrow) GraphContext{};
    if (!context) { error_text(error, error_size, "could not allocate CUDA graph context"); return 2; }
    context->batch = batch; context->inputs = inputs; context->outputs = tail->out; context->loss_kind = loss_kind;
    context->tokens = tokens; context->vocab = vocab;
    if (planning) {
        g_dry_run = true;
        const bool planned = allocate_graph(*context, descs, layer_count, error, error_size);
        g_dry_run = false;
        if (!planned) { delete context; return 5; }
        std::uint64_t parameter_bytes = 0;
        for (const auto& layer : context->layers) {
            for (const auto& param : layer->params) parameter_bytes += param->count * sizeof(float);
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) { free_bytes = 0; total_bytes = 0; cudaGetLastError(); }
        estimate[0] = context->device_bytes;
        estimate[1] = parameter_bytes;
        estimate[2] = free_bytes;
        estimate[3] = total_bytes;
        delete context;
        return 0;
    }
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count < 1) {
        char message[256];
        std::snprintf(message, sizeof(message), "CUDA device unavailable: %s",
                      device_status == cudaSuccess ? "no CUDA device was found" : cudaGetErrorString(device_status));
        error_text(error, error_size, message); delete context; return 3;
    }
    int device_id = 0;
    cudaDeviceProp properties{};
    if (cudaGetDevice(&device_id) != cudaSuccess || cudaGetDeviceProperties(&properties, device_id) != cudaSuccess) {
        error_text(error, error_size, "CUDA device information could not be read"); delete context; return 4;
    }
    std::snprintf(context->device_name, sizeof(context->device_name), "%s", properties.name);
    if (!allocate_graph(*context, descs, layer_count, error, error_size)) { delete context; return 5; }
    std::size_t parameter_index = 0;
    for (std::size_t i = 0; i < context->layers.size(); ++i) {
        for (auto& param : context->layers[i]->params) {
            if (!upload(param->w.value, parameters[parameter_index++], param->count)) {
                error_text(error, error_size, "could not upload CUDA graph parameters"); delete context; return 6;
            }
        }
    }
    if (cublasCreate(&context->blas) != CUBLAS_STATUS_SUCCESS) {
        error_text(error, error_size, "could not create cuBLAS handle for CUDA graph"); delete context; return 7;
    }
    *result = context;
    return 0;
}

extern "C" int csy_ai_cuda_graph_create_layers(std::size_t batch, std::size_t inputs,
    std::size_t layer_count, const void* layer_descriptions, int loss_kind,
    const double* const* parameters, void** result, char* error, std::size_t error_size) {
    return create_or_estimate(batch, inputs, layer_count, layer_descriptions, loss_kind, parameters, result, nullptr, error, error_size);
}

extern "C" int csy_ai_cuda_graph_estimate_layers(std::size_t batch, std::size_t inputs,
    std::size_t layer_count, const void* layer_descriptions, int loss_kind,
    std::uint64_t* estimate, char* error, std::size_t error_size) {
    if (!estimate) { error_text(error, error_size, "invalid CUDA estimate arguments"); return 1; }
    return create_or_estimate(batch, inputs, layer_count, layer_descriptions, loss_kind, nullptr, nullptr, estimate, error, error_size);
}

extern "C" int csy_ai_cuda_graph_train_step(void* handle, const double* input,
    const double* target, double learning_rate, double weight_decay, double max_grad_norm,
    int optimizer_kind, double momentum, double* loss,
    std::uint64_t* step, char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !input || !target || !loss || !step || !std::isfinite(learning_rate) || learning_rate <= 0.0 ||
        !std::isfinite(weight_decay) || weight_decay < 0.0 ||
        !std::isfinite(max_grad_norm) || max_grad_norm < 0.0 ||
        (optimizer_kind != 1 && optimizer_kind != 2) || !std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0 ||
        (optimizer_kind == 1 && momentum != 0.0) ||
        (c->optimizer_kind != 0 && c->optimizer_kind != optimizer_kind) ||
        (optimizer_kind == 2 && c->optimizer_kind == 2 && c->momentum != static_cast<float>(momentum)) ||
        c->steps == UINT64_MAX) {
        error_text(error, error_size, "invalid CUDA graph train_step arguments"); return 1;
    }
    if (!graph_gradients(*c, input, target, error, error_size)) return 2;
    constexpr int threads = 256;
    float gradient_scale = 1.0f;
    if (max_grad_norm > 0.0) {
        if (cudaMemset(c->gradient_norm.value, 0, sizeof(float)) != cudaSuccess) {
            error_text(error, error_size, "could not reset CUDA graph gradient norm"); return 10;
        }
        for (auto& layer : c->layers) {
            for (auto& param : layer->params) {
                add_squared_norm<<<static_cast<unsigned>((param->count + threads - 1) / threads), threads>>>(
                    param->g.value, param->count, c->gradient_norm.value);
            }
        }
        if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph gradient norm reduction failed"); return 10; }
        float squared_norm = 0.0f;
        if (cudaMemcpy(&squared_norm, c->gradient_norm.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            !std::isfinite(squared_norm) || squared_norm < 0.0f) {
            error_text(error, error_size, "CUDA graph gradient norm readback failed"); return 10;
        }
        const float norm = std::sqrt(squared_norm) / c->denominator();
        if (norm > static_cast<float>(max_grad_norm)) gradient_scale = static_cast<float>(max_grad_norm) / norm;
    }
    const std::uint64_t next_step = c->steps + 1;
    const float rate = static_cast<float>(learning_rate), inverse_batch = 1.0f / c->denominator();
    const float decay = static_cast<float>(weight_decay);
    const float correction1 = static_cast<float>(1.0 - std::pow(0.9, static_cast<double>(next_step)));
    const float correction2 = static_cast<float>(1.0 - std::pow(0.999, static_cast<double>(next_step)));
    for (auto& layer : c->layers) {
        for (auto& param : layer->params) {
            const unsigned grid = static_cast<unsigned>((param->count + threads - 1) / threads);
            if (optimizer_kind == 1) {
                adamw<<<grid, threads>>>(param->w.value, param->m.value, param->v.value, param->g.value, param->count,
                    rate, inverse_batch, decay, correction1, correction2, gradient_scale);
            } else {
                sgd_momentum<<<grid, threads>>>(param->w.value, param->m.value, param->g.value, param->count, rate,
                    inverse_batch, decay, static_cast<float>(momentum), gradient_scale);
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph AdamW update failed"); return 10; }
    float loss_value = 0.0f;
    if (cudaMemcpy(&loss_value, c->loss.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess || !std::isfinite(loss_value)) {
        error_text(error, error_size, "CUDA graph loss readback failed"); return 11;
    }
    *loss = static_cast<double>(loss_value / c->denominator());
    *step = c->steps = next_step;
    c->optimizer_kind = optimizer_kind;
    if (optimizer_kind == 2) c->momentum = static_cast<float>(momentum);
    return 0;
}

extern "C" int csy_ai_cuda_graph_accumulate(void* handle, const double* input,
    const double* target, double* loss, std::uint64_t* microbatches,
    char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !input || !target || !loss || !microbatches || c->accumulated_microbatches == UINT64_MAX) {
        error_text(error, error_size, "invalid CUDA graph accumulation arguments"); return 1;
    }
    if (!upload(c->x.value, input, c->batch * c->inputs) || !upload(c->y.value, target, graph_target_count(*c))) {
        error_text(error, error_size, "could not upload CUDA graph accumulation minibatch"); return 2;
    }
    if (!ensure_accumulators(*c, error, error_size)) return 4;
    if (!graph_forward(*c, error, error_size)) return 3;
    constexpr int threads = 256;
    if (!graph_backward(*c, error, error_size)) return 5;
    for (auto& layer : c->layers) {
        for (auto& param : layer->params) {
            add_gradient<<<static_cast<unsigned>((param->count + threads - 1) / threads), threads>>>(
                param->acc.value, param->g.value, param->count);
        }
    }
    float loss_value = 0.0f;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(&loss_value, c->loss.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        !std::isfinite(loss_value)) {
        error_text(error, error_size, "CUDA graph accumulation failed"); return 10;
    }
    c->accumulated_loss += loss_value / c->denominator();
    ++c->accumulated_microbatches;
    *loss = static_cast<double>(loss_value / c->denominator());
    *microbatches = c->accumulated_microbatches;
    return 0;
}

extern "C" int csy_ai_cuda_graph_apply_accumulated(void* handle,
    double learning_rate, double weight_decay, double max_grad_norm,
    int optimizer_kind, double momentum, double* loss,
    std::uint64_t* step, std::uint64_t* microbatches, char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !loss || !step || !microbatches || !c->accumulated_microbatches ||
        !std::isfinite(learning_rate) || learning_rate <= 0.0 ||
        !std::isfinite(weight_decay) || weight_decay < 0.0 ||
        !std::isfinite(max_grad_norm) || max_grad_norm < 0.0 ||
        (optimizer_kind != 1 && optimizer_kind != 2) || !std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0 ||
        (optimizer_kind == 1 && momentum != 0.0) ||
        (c->optimizer_kind != 0 && c->optimizer_kind != optimizer_kind) ||
        (optimizer_kind == 2 && c->optimizer_kind == 2 && c->momentum != static_cast<float>(momentum)) ||
        c->steps == UINT64_MAX) {
        error_text(error, error_size, "invalid CUDA graph apply_accumulated arguments"); return 1;
    }
    constexpr int threads = 256;
    float gradient_scale = 1.0f;
    if (max_grad_norm > 0.0) {
        if (cudaMemset(c->gradient_norm.value, 0, sizeof(float)) != cudaSuccess) {
            error_text(error, error_size, "could not reset CUDA graph accumulated gradient norm"); return 2;
        }
        for (auto& layer : c->layers) {
            for (auto& param : layer->params) {
                add_squared_norm<<<static_cast<unsigned>((param->count + threads - 1) / threads), threads>>>(
                    param->acc.value, param->count, c->gradient_norm.value);
            }
        }
        float squared_norm = 0.0f;
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(&squared_norm, c->gradient_norm.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            !std::isfinite(squared_norm) || squared_norm < 0.0f) {
            error_text(error, error_size, "CUDA graph accumulated gradient norm failed"); return 2;
        }
        const float denominator = c->denominator() * static_cast<float>(c->accumulated_microbatches);
        const float norm = std::sqrt(squared_norm) / denominator;
        if (norm > static_cast<float>(max_grad_norm)) gradient_scale = static_cast<float>(max_grad_norm) / norm;
    }
    const std::uint64_t next_step = c->steps + 1;
    const float rate = static_cast<float>(learning_rate);
    const float inverse_batch = 1.0f / (c->denominator() * static_cast<float>(c->accumulated_microbatches));
    const float decay = static_cast<float>(weight_decay);
    const float correction1 = static_cast<float>(1.0 - std::pow(0.9, static_cast<double>(next_step)));
    const float correction2 = static_cast<float>(1.0 - std::pow(0.999, static_cast<double>(next_step)));
    for (auto& layer : c->layers) {
        for (auto& param : layer->params) {
            const unsigned grid = static_cast<unsigned>((param->count + threads - 1) / threads);
            if (optimizer_kind == 1) {
                adamw<<<grid, threads>>>(param->w.value, param->m.value, param->v.value, param->acc.value, param->count,
                    rate, inverse_batch, decay, correction1, correction2, gradient_scale);
            } else {
                sgd_momentum<<<grid, threads>>>(param->w.value, param->m.value, param->acc.value, param->count, rate,
                    inverse_batch, decay, static_cast<float>(momentum), gradient_scale);
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { error_text(error, error_size, "CUDA graph accumulated AdamW update failed"); return 3; }
    const float mean_loss = c->accumulated_loss / static_cast<float>(c->accumulated_microbatches);
    if (!std::isfinite(mean_loss)) { error_text(error, error_size, "CUDA graph accumulated loss is not finite"); return 4; }
    *loss = mean_loss;
    *step = c->steps = next_step;
    *microbatches = c->accumulated_microbatches;
    c->optimizer_kind = optimizer_kind;
    if (optimizer_kind == 2) c->momentum = static_cast<float>(momentum);
    for (auto& layer : c->layers) {
        for (auto& param : layer->params) {
            if (param->acc.value && cudaMemset(param->acc.value, 0, param->acc.bytes) != cudaSuccess) {
                error_text(error, error_size, "could not clear CUDA graph accumulated gradients"); return 5;
            }
        }
    }
    c->accumulated_microbatches = 0;
    c->accumulated_loss = 0.0f;
    return 0;
}

extern "C" std::size_t csy_ai_cuda_graph_accumulated_size(void* handle) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c) return 0;
    return graph_parameter_count(*c);
}

extern "C" int csy_ai_cuda_graph_accumulated_export(void* handle, double* gradients,
    std::size_t capacity, std::uint64_t* microbatches, double* loss,
    char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !gradients || !microbatches || !loss || !c->accumulated_microbatches ||
        capacity != csy_ai_cuda_graph_accumulated_size(handle)) {
        error_text(error, error_size, "invalid CUDA graph accumulated-state export"); return 1;
    }
    std::size_t offset = 0;
    for (const auto& layer : c->layers) {
        for (const auto& param : layer->params) {
            std::vector<float> values(param->count);
            if (cudaMemcpy(values.data(), param->acc.value, param->count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                error_text(error, error_size, "CUDA graph accumulated gradients download failed"); return 2;
            }
            for (float value : values) gradients[offset++] = value;
        }
    }
    *microbatches = c->accumulated_microbatches;
    *loss = c->accumulated_loss;
    return 0;
}

extern "C" int csy_ai_cuda_graph_accumulated_import(void* handle, const double* gradients,
    std::size_t count, std::uint64_t microbatches, double loss,
    char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !gradients || !microbatches || microbatches == UINT64_MAX ||
        count != csy_ai_cuda_graph_accumulated_size(handle) || !std::isfinite(loss) || loss < 0.0) {
        error_text(error, error_size, "invalid CUDA graph accumulated-state import"); return 1;
    }
    if (!ensure_accumulators(*c, error, error_size)) return 4;
    std::size_t offset = 0;
    for (auto& layer : c->layers) {
        for (auto& param : layer->params) {
            std::vector<double> values(gradients + offset, gradients + offset + param->count);
            for (double value : values) {
                if (!std::isfinite(value)) { error_text(error, error_size, "CUDA graph accumulated gradient is not finite"); return 2; }
            }
            if (!upload(param->acc.value, values.data(), param->count)) {
                error_text(error, error_size, "CUDA graph accumulated gradients upload failed"); return 3;
            }
            offset += param->count;
        }
    }
    c->accumulated_microbatches = microbatches;
    c->accumulated_loss = static_cast<float>(loss);
    return 0;
}

extern "C" int csy_ai_cuda_graph_evaluate(void* handle, const double* input,
    const double* target, double* predictions, double* loss, char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !input || !target || !predictions || !loss) {
        error_text(error, error_size, "invalid CUDA graph evaluate arguments"); return 1;
    }
    if (!upload(c->x.value, input, c->batch * c->inputs) || !upload(c->y.value, target, graph_target_count(*c)) ||
        !graph_forward(*c, error, error_size)) {
        if (!error || !error[0]) error_text(error, error_size, "could not upload CUDA graph evaluation batch");
        return 2;
    }
    if (cudaMemset(c->loss.value, 0, sizeof(float)) != cudaSuccess) {
        error_text(error, error_size, "could not reset CUDA graph loss accumulator"); return 3;
    }
    constexpr int threads = 256;
    auto& last = *c->layers.back();
    const std::size_t count = c->batch * c->outputs;
    if (c->loss_kind == 2) {
        if (!token_ce_step(*c, last, error, error_size)) return 4;
    } else if (c->loss_kind == 0) {
        output_delta<<<static_cast<unsigned>((count + threads - 1) / threads), threads>>>(
            last.output.value, c->y.value, last.delta.value, count, last.activation, c->loss.value);
    } else {
        softmax_ce_delta<<<static_cast<unsigned>((c->batch + threads - 1) / threads), threads>>>(
            last.output.value, c->y.value, last.delta.value, c->batch, c->outputs, c->loss.value);
    }
    std::vector<float> output(count);
    float loss_value = 0.0f;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(output.data(), last.output.value, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&loss_value, c->loss.value, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        error_text(error, error_size, "CUDA graph evaluation readback failed"); return 4;
    }
    for (std::size_t i = 0; i < count; ++i) predictions[i] = output[i];
    *loss = static_cast<double>(loss_value / c->denominator());
    return 0;
}

extern "C" int csy_ai_cuda_graph_info(void* handle, char* device_name,
    std::size_t device_name_size, std::uint64_t* device_bytes, std::uint64_t* steps) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !device_name || !device_name_size || !device_bytes || !steps) return 1;
    std::snprintf(device_name, device_name_size, "%s", c->device_name);
    *device_bytes = c->device_bytes; *steps = c->steps; return 0;
}

extern "C" std::size_t csy_ai_cuda_graph_state_size(void* handle) {
    auto* c = static_cast<GraphContext*>(handle);
    return c ? graph_state_size(*c) : 0;
}

extern "C" int csy_ai_cuda_graph_export(void* handle, double* state, std::size_t capacity,
    std::uint64_t* steps, int* optimizer_kind, double* momentum,
    char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !state || !steps || !optimizer_kind || !momentum || capacity != graph_state_size(*c)) {
        error_text(error, error_size, "invalid CUDA graph export buffer"); return 1;
    }
    std::vector<DeviceArray*> arrays; std::vector<std::size_t> counts;
    graph_state_arrays(*c, arrays, counts);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < arrays.size(); ++i) {
        std::vector<float> data(counts[i]);
        if (cudaMemcpy(data.data(), arrays[i]->value, counts[i] * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            error_text(error, error_size, "CUDA graph state download failed"); return 2;
        }
        for (float value : data) state[offset++] = value;
    }
    *steps = c->steps;
    *optimizer_kind = c->optimizer_kind;
    *momentum = c->momentum;
    return 0;
}

extern "C" int csy_ai_cuda_graph_import(void* handle, const double* state, std::size_t count,
    std::uint64_t steps, int optimizer_kind, double momentum, char* error, std::size_t error_size) {
    auto* c = static_cast<GraphContext*>(handle);
    if (!c || !state || count != graph_state_size(*c) || optimizer_kind < 0 || optimizer_kind > 2 ||
        !std::isfinite(momentum) || momentum < 0.0 || momentum >= 1.0 ||
        (optimizer_kind == 1 && momentum != 0.0)) {
        error_text(error, error_size, "invalid CUDA graph restore buffer"); return 1;
    }
    std::vector<DeviceArray*> arrays; std::vector<std::size_t> counts;
    graph_state_arrays(*c, arrays, counts);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < arrays.size(); ++i) {
        std::vector<float> data(counts[i]);
        for (std::size_t j = 0; j < counts[i]; ++j) {
            const double value = state[offset++];
            if (!std::isfinite(value) || !std::isfinite(static_cast<float>(value))) {
                error_text(error, error_size, "CUDA graph restore state contains a non-finite value"); return 2;
            }
            data[j] = static_cast<float>(value);
        }
        if (cudaMemcpy(arrays[i]->value, data.data(), counts[i] * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            error_text(error, error_size, "CUDA graph state upload failed"); return 3;
        }
    }
    c->steps = steps;
    c->optimizer_kind = optimizer_kind;
    c->momentum = static_cast<float>(momentum);
    return 0;
}

extern "C" int csy_ai_cuda_graph_destroy(void* handle) {
    delete static_cast<GraphContext*>(handle); return 0;
}
