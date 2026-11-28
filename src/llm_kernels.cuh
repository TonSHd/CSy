#ifdef CSY_KERNEL_EMULATION
#define CSY_DEVICE static inline
#define CSY_UNROLL
#define CSY_GLOBAL static
#define CSY_DYN_SHARED(type, name) type* name = reinterpret_cast<type*>(csy_emu_dynamic_shared())
#else
#define CSY_DEVICE __device__ __forceinline__
#define CSY_UNROLL _Pragma("unroll")
#define CSY_GLOBAL extern "C" __global__
#define CSY_DYN_SHARED(type, name) extern __shared__ type name[]
CSY_DEVICE float h2f(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}
CSY_DEVICE unsigned short f2h(float f) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(f));
    return bits;
}
CSY_DEVICE unsigned pack_half2(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
CSY_DEVICE void mma16816(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#define CSY_GROUP 32

CSY_DEVICE float silu_f(float v) { return v / (1.0f + expf(-v)); }

CSY_DEVICE float sigmoid_f(float v) { return 1.0f / (1.0f + expf(-v)); }

CSY_DEVICE float softplus_f(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

CSY_DEVICE int swz8(int c) { return c + (c >> 3); }

CSY_DEVICE int swz16(int c) { return c + (c >> 4); }

CSY_DEVICE int swz32(int c) { return c + (c >> 5); }

CSY_DEVICE float bf2f(unsigned int bits) { return __uint_as_float(bits << 16); }

CSY_DEVICE float warp_sum(float v) {
    __syncwarp();
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

CSY_DEVICE float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int w = 0; w < warps; ++w) r += scratch[w];
    __syncthreads();
    return r;
}

CSY_DEVICE float block_max(float v, float* scratch) {
    __syncwarp();
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = scratch[0];
    for (int w = 1; w < warps; ++w) r = fmaxf(r, scratch[w]);
    __syncthreads();
    return r;
}

CSY_GLOBAL void embed(const void* w, const unsigned short* sc, const unsigned short* mn, int fmt, const int* ctl,
                      float* x, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const size_t row = (size_t)ctl[0];
    float value;
    if (fmt == 0) {
        value = bf2f(((const unsigned short*)w)[row * cols + c]);
    } else if (fmt == 1) {
        const int q = ((const signed char*)w)[row * cols + c];
        value = (float)q * h2f(sc[row * (cols / CSY_GROUP) + c / CSY_GROUP]);
    } else {
        const unsigned int byte = ((const unsigned char*)w)[row * (cols / 2) + c / 2];
        const unsigned int nib = (c & 1) ? (byte >> 4) : (byte & 15u);
        const size_t g = row * (cols / CSY_GROUP) + c / CSY_GROUP;
        value = (float)nib * h2f(sc[g]) + h2f(mn[g]);
    }
    x[c] = value;
}

CSY_GLOBAL void rmsnorm0(const float* x, const float* w, float* out, int n, int stride, float eps) {
    CSY_DYN_SHARED(float, scratch);
    const float* xi = x + (size_t)blockIdx.x * stride;
    float* oi = out + (size_t)blockIdx.x * stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xi[i] * xi[i];
    ss = block_sum(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) oi[i] = xi[i] * inv * (1.0f + w[i]);
}

CSY_DEVICE void load_x(float* xs, const float* x, const float* x2, int cols, int shift) {
    const int cols4 = cols >> 2;
    for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
        float4 a = reinterpret_cast<const float4*>(x)[i];
        if (x2) {
            const float4 b = reinterpret_cast<const float4*>(x2)[i];
            a.x = silu_f(a.x) * b.x;
            a.y = silu_f(a.y) * b.y;
            a.z = silu_f(a.z) * b.z;
            a.w = silu_f(a.w) * b.w;
        }
        const int c = i * 4;
        xs[c + (c >> shift)] = a.x;
        xs[(c + 1) + ((c + 1) >> shift)] = a.y;
        xs[(c + 2) + ((c + 2) >> shift)] = a.z;
        xs[(c + 3) + ((c + 3) >> shift)] = a.w;
    }
}

CSY_GLOBAL void gemv_bf16(const unsigned short* w, const unsigned short* sc, const unsigned short* mn,
                          const float* x, const float* x2, float* y, int rows, int cols, int acc) {
    CSY_DYN_SHARED(float, xs);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    load_x(xs, x, x2, cols, 3);
    __syncthreads();
    const int row = blockIdx.x * wpb + warp;
    float sum = 0.0f;
    if (row < rows) {
        const unsigned short* wr = w + (size_t)row * cols;
        for (int base = 0; base < cols; base += 1024) {
            uint4 v[4];
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int c = base + j * 256 + lane * 8;
                if (c < cols) {
                    v[j] = *reinterpret_cast<const uint4*>(wr + c);
                } else {
                    v[j].x = 0u;
                    v[j].y = 0u;
                    v[j].z = 0u;
                    v[j].w = 0u;
                }
            }
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int c0 = base + j * 256 + lane * 8;
                if (c0 < cols) {
                    const unsigned int u[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
                    for (int k = 0; k < 4; ++k) {
                        sum += bf2f(u[k] & 0xffffu) * xs[swz8(c0 + 2 * k)];
                        sum += bf2f(u[k] >> 16) * xs[swz8(c0 + 2 * k + 1)];
                    }
                }
            }
        }
    }
    sum = warp_sum(sum);
    if (lane == 0 && row < rows) {
        if (acc) y[row] += sum;
        else y[row] = sum;
    }
}

CSY_GLOBAL void gemv_q8(const signed char* w, const unsigned short* sc, const unsigned short* mn, const float* x,
                        const float* x2, float* y, int rows, int cols, int acc) {
    CSY_DYN_SHARED(float, xs);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    load_x(xs, x, x2, cols, 4);
    __syncthreads();
    const int row = blockIdx.x * wpb + warp;
    float sum = 0.0f;
    if (row < rows) {
        const signed char* wr = w + (size_t)row * cols;
        const unsigned short* sr = sc + (size_t)row * (cols / CSY_GROUP);
        for (int base = 0; base < cols; base += 2048) {
            uint4 v[4];
            float s[4];
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int c = base + j * 512 + lane * 16;
                if (c < cols) {
                    v[j] = *reinterpret_cast<const uint4*>(wr + c);
                    s[j] = h2f(sr[c / CSY_GROUP]);
                } else {
                    v[j].x = 0u;
                    v[j].y = 0u;
                    v[j].z = 0u;
                    v[j].w = 0u;
                    s[j] = 0.0f;
                }
            }
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int c0 = base + j * 512 + lane * 16;
                if (c0 < cols) {
                    const unsigned int u[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
                    float part = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        for (int b = 0; b < 4; ++b) {
                            const int q = (int)(signed char)((u[k] >> (8 * b)) & 0xffu);
                            part += (float)q * xs[swz16(c0 + 4 * k + b)];
                        }
                    }
                    sum += s[j] * part;
                }
            }
        }
    }
    sum = warp_sum(sum);
    if (lane == 0 && row < rows) {
        if (acc) y[row] += sum;
        else y[row] = sum;
    }
}

CSY_GLOBAL void gemv_q4(const unsigned char* w, const unsigned short* sc, const unsigned short* mn, const float* x,
                        const float* x2, float* y, int rows, int cols, int acc) {
    CSY_DYN_SHARED(float, xs);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    load_x(xs, x, x2, cols, 5);
    __syncthreads();
    const int row = blockIdx.x * wpb + warp;
    float sum = 0.0f;
    if (row < rows) {
        const int groups = cols / CSY_GROUP;
        const unsigned char* wr = w + (size_t)row * (cols / 2);
        const unsigned short* sr = sc + (size_t)row * groups;
        const unsigned short* mr = mn + (size_t)row * groups;
        for (int gb = 0; gb < groups; gb += 128) {
            uint4 v[4];
            float s[4];
            float m[4];
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int g = gb + j * 32 + lane;
                if (g < groups) {
                    v[j] = *reinterpret_cast<const uint4*>(wr + (size_t)g * 16);
                    s[j] = h2f(sr[g]);
                    m[j] = h2f(mr[g]);
                } else {
                    v[j].x = 0u;
                    v[j].y = 0u;
                    v[j].z = 0u;
                    v[j].w = 0u;
                    s[j] = 0.0f;
                    m[j] = 0.0f;
                }
            }
            CSY_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int g = gb + j * 32 + lane;
                if (g < groups) {
                    const unsigned int u[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
                    const int c0 = g * CSY_GROUP;
                    float partq = 0.0f;
                    float partx = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        for (int b = 0; b < 4; ++b) {
                            const unsigned int byte = (u[k] >> (8 * b)) & 0xffu;
                            const int col = c0 + 8 * k + 2 * b;
                            const float x0 = xs[swz32(col)];
                            const float x1 = xs[swz32(col + 1)];
                            partq += (float)(byte & 15u) * x0 + (float)(byte >> 4) * x1;
                            partx += x0 + x1;
                        }
                    }
                    sum += s[j] * partq + m[j] * partx;
                }
            }
        }
    }
    sum = warp_sum(sum);
    if (lane == 0 && row < rows) {
        if (acc) y[row] += sum;
        else y[row] = sum;
    }
}

CSY_GLOBAL void conv_step(const float* qkv, float* state, const float* w, float* out, int conv_dim, int kernel) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float* st = state + (size_t)ch * (kernel - 1);
    const float* wt = w + (size_t)ch * kernel;
    float acc = 0.0f;
    for (int j = 0; j + 1 < kernel; ++j) acc += wt[j] * st[j];
    acc += wt[kernel - 1] * qkv[ch];
    for (int j = 0; j + 2 < kernel; ++j) st[j] = st[j + 1];
    st[kernel - 2] = qkv[ch];
    out[ch] = silu_f(acc);
}

CSY_DEVICE void delta_body(const float* conv_out, const float* z, const float* bproj, const float* aproj,
                           const float* a_log, const float* dt_bias, const float* gnorm, float* S, float* gated,
                           int kh, int kd, int vh, int vd, float eps, float* sh) {
    float* qn = sh;
    float* kn = sh + kd;
    float* ov = sh + 2 * kd;
    float* scratch = sh + 2 * kd + vd;
    const int h = blockIdx.x;
    const int kg = h / (vh / kh);
    const int key_dim = kh * kd;
    const float* q = conv_out + kg * kd;
    const float* k = conv_out + key_dim + kg * kd;
    const float* v = conv_out + 2 * key_dim + h * vd;
    float qss = 0.0f;
    float kss = 0.0f;
    for (int i = threadIdx.x; i < kd; i += blockDim.x) {
        qss += q[i] * q[i];
        kss += k[i] * k[i];
    }
    qss = block_sum(qss, scratch);
    kss = block_sum(kss, scratch);
    const float qinv = (1.0f / sqrtf(qss + 1e-6f)) * (1.0f / sqrtf((float)kd));
    const float kinv = 1.0f / sqrtf(kss + 1e-6f);
    for (int i = threadIdx.x; i < kd; i += blockDim.x) {
        qn[i] = q[i] * qinv;
        kn[i] = k[i] * kinv;
    }
    __syncthreads();
    const float beta = sigmoid_f(bproj[h]);
    const float g = -expf(a_log[h]) * softplus_f(aproj[h] + dt_bias[h]);
    const float decay = expf(g);
    float* Sh = S + (size_t)h * kd * vd;
    for (int i = threadIdx.x; i < vd; i += blockDim.x) {
        float kvmem = 0.0f;
        for (int j = 0; j < kd; ++j) {
            const float s = Sh[(size_t)j * vd + i] * decay;
            kvmem += s * kn[j];
        }
        const float delta = (v[i] - kvmem) * beta;
        float o = 0.0f;
        for (int j = 0; j < kd; ++j) {
            float s = Sh[(size_t)j * vd + i] * decay;
            s += kn[j] * delta;
            Sh[(size_t)j * vd + i] = s;
            o += s * qn[j];
        }
        ov[i] = o;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int i = threadIdx.x; i < vd; i += blockDim.x) ss += ov[i] * ov[i];
    ss = block_sum(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / (float)vd + eps);
    for (int i = threadIdx.x; i < vd; i += blockDim.x) {
        gated[h * vd + i] = (ov[i] * inv) * gnorm[i] * silu_f(z[h * vd + i]);
    }
}


CSY_DEVICE void delta_regs(const float* conv_out, const float* z, const float* ba, const float* a_log,
                           const float* dt_bias, const float* gnorm, float* S, float* gated, int kh, int vh, float eps,
                           int nb, int conv_stride, int z_stride, int ba_stride, int gated_stride, float* sh) {
    float* qn = sh;
    float* kn = sh + 128;
    float* scratch = sh + 384;
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int kg = h / (vh / kh);
    const int key_dim = kh * 128;
    float* Sh = S + (size_t)h * 128 * 128;
    float col[128];
    CSY_UNROLL
    for (int j = 0; j < 128; ++j) col[j] = Sh[j * 128 + i];
    for (int b = 0; b < nb; ++b) {
        const float* cb = conv_out + (size_t)b * conv_stride;
        const float* q = cb + kg * 128;
        const float* k = cb + key_dim + kg * 128;
        const float* v = cb + 2 * key_dim + h * 128;
        const float* zb = z + (size_t)b * z_stride;
        const float* bp = ba + (size_t)b * ba_stride;
        const float qv = q[i];
        const float kv = k[i];
        const float qss = block_sum(qv * qv, scratch);
        const float kss = block_sum(kv * kv, scratch);
        const float qinv = (1.0f / sqrtf(qss + 1e-6f)) * (1.0f / sqrtf(128.0f));
        const float kinv = 1.0f / sqrtf(kss + 1e-6f);
        qn[i] = qv * qinv;
        kn[i] = kv * kinv;
        __syncthreads();
        const float beta = sigmoid_f(bp[h]);
        const float g = -expf(a_log[h]) * softplus_f(bp[vh + h] + dt_bias[h]);
        const float decay = expf(g);
        float kvmem = 0.0f;
        CSY_UNROLL
        for (int j = 0; j < 128; ++j) {
            col[j] = col[j] * decay;
            kvmem += col[j] * kn[j];
        }
        const float delta = (v[i] - kvmem) * beta;
        float o = 0.0f;
        CSY_UNROLL
        for (int j = 0; j < 128; ++j) {
            col[j] += kn[j] * delta;
            o += col[j] * qn[j];
        }
        const float ss = block_sum(o * o, scratch);
        const float inv = 1.0f / sqrtf(ss / 128.0f + eps);
        gated[(size_t)b * gated_stride + h * 128 + i] = (o * inv) * gnorm[i] * silu_f(zb[h * 128 + i]);
        __syncthreads();
    }
    CSY_UNROLL
    for (int j = 0; j < 128; ++j) Sh[j * 128 + i] = col[j];
}

CSY_GLOBAL void delta_step(const float* conv_out, const float* z, const float* bproj, const float* aproj,
                           const float* a_log, const float* dt_bias, const float* gnorm, float* S, float* gated,
                           int kh, int kd, int vh, int vd, float eps) {
    CSY_DYN_SHARED(float, sh);
    delta_body(conv_out, z, bproj, aproj, a_log, dt_bias, gnorm, S, gated, kh, kd, vh, vd, eps, sh);
}

CSY_GLOBAL void delta_step_regs(const float* conv_out, const float* z, const float* ba, const float* a_log,
                                const float* dt_bias, const float* gnorm, float* S, float* gated, int kh, int vh,
                                float eps) {
    CSY_DYN_SHARED(float, sh);
    delta_regs(conv_out, z, ba, a_log, dt_bias, gnorm, S, gated, kh, vh, eps, 1, 0, 0, 0, 0, sh);
}

CSY_GLOBAL void delta_batch_regs(const float* conv_out, const float* z, const float* ba, const float* a_log,
                                 const float* dt_bias, const float* gnorm, float* S, float* gated, int kh, int vh,
                                 float eps, int nb, int conv_stride, int z_stride, int ba_stride, int gated_stride) {
    CSY_DYN_SHARED(float, sh);
    delta_regs(conv_out, z, ba, a_log, dt_bias, gnorm, S, gated, kh, vh, eps, nb, conv_stride, z_stride, ba_stride,
               gated_stride, sh);
}

CSY_GLOBAL void delta_batch(const float* conv_out, const float* z, const float* ba, const float* a_log,
                            const float* dt_bias, const float* gnorm, float* S, float* gated, int kh, int kd, int vh,
                            int vd, float eps, int nb, int conv_stride, int z_stride, int ba_stride,
                            int gated_stride) {
    CSY_DYN_SHARED(float, sh);
    for (int b = 0; b < nb; ++b) {
        const float* bp = ba + (size_t)b * ba_stride;
        delta_body(conv_out + (size_t)b * conv_stride, z + (size_t)b * z_stride, bp, bp + vh, a_log, dt_bias, gnorm, S,
                   gated + (size_t)b * gated_stride, kh, kd, vh, vd, eps, sh);
        __syncthreads();
    }
}

CSY_GLOBAL void rope_cache(float* qg, float* kk, const float* vv, unsigned short* kc, unsigned short* vc,
                           const float* inv_freq, const int* ctl, int H, int KV, int hd, int rd) {
    const int pos = ctl[1];
    const int half = rd / 2;
    const int b = blockIdx.x;
    if (b < H) {
        float* p = qg + (size_t)b * 2 * hd;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float angle = (float)pos * inv_freq[i];
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float x1 = p[i];
            const float x2 = p[i + half];
            p[i] = x1 * c - x2 * s;
            p[i + half] = x2 * c + x1 * s;
        }
    } else {
        const int kvh = b - H;
        float* p = kk + (size_t)kvh * hd;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float angle = (float)pos * inv_freq[i];
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float x1 = p[i];
            const float x2 = p[i + half];
            p[i] = x1 * c - x2 * s;
            p[i + half] = x2 * c + x1 * s;
        }
        __syncthreads();
        const size_t base = ((size_t)pos * KV + kvh) * hd;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            kc[base + i] = f2h(p[i]);
            vc[base + i] = f2h(vv[(size_t)kvh * hd + i]);
        }
    }
}

CSY_DEVICE void attn_body(const float* q, const unsigned short* kc, const unsigned short* vc, float* sc, float* out,
                          int T, int KV, int kvh, int hd, float* sh) {
    float* qs = sh;
    float* scratch = sh + hd;
    float* red = sh + hd + 32;
    const float* gate = q + hd;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)hd);
    for (int j = warp; j < T; j += warps) {
        const unsigned short* kp = kc + ((size_t)j * KV + kvh) * hd;
        float d = 0.0f;
        for (int d0 = lane * 8; d0 < hd; d0 += 256) {
            const uint4 v = *reinterpret_cast<const uint4*>(kp + d0);
            const unsigned int u[4] = {v.x, v.y, v.z, v.w};
            CSY_UNROLL
            for (int k = 0; k < 4; ++k) {
                d += qs[d0 + 2 * k] * h2f((unsigned short)(u[k] & 0xffffu));
                d += qs[d0 + 2 * k + 1] * h2f((unsigned short)(u[k] >> 16));
            }
        }
        d = warp_sum(d);
        if (lane == 0) sc[j] = d * scale;
    }
    __syncthreads();
    float mx = -3.0e38f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) mx = fmaxf(mx, sc[j]);
    mx = block_max(mx, scratch);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum(sum, scratch);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int d0 = lane * 8;
    for (int j = warp; j < T; j += warps) {
        const float p = sc[j] / sum;
        if (d0 < hd) {
            const uint4 v = *reinterpret_cast<const uint4*>(vc + ((size_t)j * KV + kvh) * hd + d0);
            const unsigned int u[4] = {v.x, v.y, v.z, v.w};
            CSY_UNROLL
            for (int k = 0; k < 4; ++k) {
                acc[2 * k] += p * h2f((unsigned short)(u[k] & 0xffffu));
                acc[2 * k + 1] += p * h2f((unsigned short)(u[k] >> 16));
            }
        }
    }
    if (d0 < hd) {
        CSY_UNROLL
        for (int k = 0; k < 8; ++k) red[warp * hd + d0 + k] = acc[k];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += red[w * hd + i];
        out[i] = total * sigmoid_f(gate[i]);
    }
}

CSY_GLOBAL void attn_decode(const float* qg, const unsigned short* kc, const unsigned short* vc, float* scores,
                            float* out, const int* ctl, int H, int KV, int hd, int max_t) {
    CSY_DYN_SHARED(float, sh);
    const int hh = blockIdx.x;
    attn_body(qg + (size_t)hh * 2 * hd, kc, vc, scores + (size_t)hh * max_t, out + (size_t)hh * hd, ctl[1] + 1, KV,
              hh / (H / KV), hd, sh);
}

CSY_GLOBAL void attn_batch(const float* qkv, const unsigned short* kc, const unsigned short* vc, float* scores,
                           float* out, const int* ctl, int H, int KV, int hd, int max_t, int tok_stride) {
    CSY_DYN_SHARED(float, sh);
    const int b = blockIdx.x / H;
    const int hh = blockIdx.x - b * H;
    attn_body(qkv + (size_t)b * tok_stride + (size_t)hh * 2 * hd, kc, vc, scores + ((size_t)b * H + hh) * max_t,
              out + ((size_t)b * H + hh) * hd, ctl[1] + b + 1, KV, hh / (H / KV), hd, sh);
}

CSY_GLOBAL void rope_batch(float* qkv, unsigned short* kc, unsigned short* vc, const float* inv_freq, const int* ctl,
                           int H, int KV, int hd, int rd, int tok_stride) {
    const int per = H + KV;
    const int b = blockIdx.x / per;
    const int r = blockIdx.x - b * per;
    const int pos = ctl[1] + b;
    const int half = rd / 2;
    float* tok = qkv + (size_t)b * tok_stride;
    float* p = r < H ? tok + (size_t)r * 2 * hd : tok + (size_t)H * 2 * hd + (size_t)(r - H) * hd;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float angle = (float)pos * inv_freq[i];
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x1 = p[i];
        const float x2 = p[i + half];
        p[i] = x1 * c - x2 * s;
        p[i + half] = x2 * c + x1 * s;
    }
    if (r >= H) {
        __syncthreads();
        const int kvh = r - H;
        const float* vv = tok + (size_t)H * 2 * hd + (size_t)KV * hd + (size_t)kvh * hd;
        const size_t base = ((size_t)pos * KV + kvh) * hd;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            kc[base + i] = f2h(p[i]);
            vc[base + i] = f2h(vv[i]);
        }
    }
}

CSY_GLOBAL void embed_batch(const void* w, const unsigned short* sc, const unsigned short* mn, int fmt,
                            const int* tokens, float* x, int cols, int nb) {
    const int chunks = (cols + blockDim.x - 1) / blockDim.x;
    const int b = blockIdx.x / chunks;
    const int c = (blockIdx.x - b * chunks) * blockDim.x + threadIdx.x;
    if (b >= nb || c >= cols) return;
    const size_t row = (size_t)tokens[b];
    float value;
    if (fmt == 0) {
        value = bf2f(((const unsigned short*)w)[row * cols + c]);
    } else if (fmt == 1) {
        const int q = ((const signed char*)w)[row * cols + c];
        value = (float)q * h2f(sc[row * (cols / CSY_GROUP) + c / CSY_GROUP]);
    } else {
        const unsigned int byte = ((const unsigned char*)w)[row * (cols / 2) + c / 2];
        const unsigned int nib = (c & 1) ? (byte >> 4) : (byte & 15u);
        const size_t g = row * (cols / CSY_GROUP) + c / CSY_GROUP;
        value = (float)nib * h2f(sc[g]) + h2f(mn[g]);
    }
    x[(size_t)b * cols + c] = value;
}

CSY_GLOBAL void rmsnorm_batch(const float* x, const float* w, float* out, int n, int head_stride, int heads,
                              int batch_stride, float eps) {
    CSY_DYN_SHARED(float, scratch);
    const int b = blockIdx.x / heads;
    const int h = blockIdx.x - b * heads;
    const size_t off = (size_t)b * batch_stride + (size_t)h * head_stride;
    const float* xi = x + off;
    float* oi = out + off;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xi[i] * xi[i];
    ss = block_sum(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) oi[i] = xi[i] * inv * (1.0f + w[i]);
}

CSY_GLOBAL void conv_batch(const float* qkvz, float* state, const float* w, float* out, int conv_dim, int kernel,
                           int nb, int in_stride, int out_stride) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float* st = state + (size_t)ch * (kernel - 1);
    const float* wt = w + (size_t)ch * kernel;
    for (int b = 0; b < nb; ++b) {
        const float cur = qkvz[(size_t)b * in_stride + ch];
        float acc = 0.0f;
        for (int j = 0; j + 1 < kernel; ++j) acc += wt[j] * st[j];
        acc += wt[kernel - 1] * cur;
        for (int j = 0; j + 2 < kernel; ++j) st[j] = st[j + 1];
        st[kernel - 2] = cur;
        out[(size_t)b * out_stride + ch] = silu_f(acc);
    }
}

CSY_GLOBAL void swiglu_batch(const float* gu, float* act, int inter, int nb) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nb * inter) return;
    const int b = idx / inter;
    const int i = idx - b * inter;
    const float* row = gu + (size_t)b * 2 * inter;
    act[idx] = silu_f(row[i]) * row[inter + i];
}

#define CSY_XROW 544

CSY_DEVICE void gemm_load_x(float* xs, const float* x, const float* x2, int cols, int k0, int nb, int x_stride) {
    const int width = (cols - k0) < 512 ? (cols - k0) : 512;
    const int w4 = width >> 2;
    for (int idx = threadIdx.x; idx < nb * w4; idx += blockDim.x) {
        const int b = idx / w4;
        const int c4 = idx - b * w4;
        const size_t off = (size_t)b * x_stride + k0 + c4 * 4;
        float4 a = *reinterpret_cast<const float4*>(x + off);
        if (x2) {
            const float4 g = *reinterpret_cast<const float4*>(x2 + off);
            a.x = silu_f(a.x) * g.x;
            a.y = silu_f(a.y) * g.y;
            a.z = silu_f(a.z) * g.z;
            a.w = silu_f(a.w) * g.w;
        }
        const int c = c4 * 4;
        float* dst = xs + b * CSY_XROW + c + (c >> 4);
        dst[0] = a.x;
        dst[1] = a.y;
        dst[2] = a.z;
        dst[3] = a.w;
    }
}

CSY_DEVICE void gemm_accumulate(float* sum, const float* xr, const float* w16, int nb) {
    CSY_UNROLL
    for (int b = 0; b < 16; ++b) {
        if (b < nb) {
            float a = 0.0f;
            CSY_UNROLL
            for (int j = 0; j < 16; ++j) a += w16[j] * xr[b * CSY_XROW + j];
            sum[b] += a;
        }
    }
}

CSY_DEVICE void gemm_store(float* sum, float* y, int row, int rows, int nb, int y_stride, int acc, int lane) {
    CSY_UNROLL
    for (int b = 0; b < 16; ++b) {
        if (b < nb) {
            const float t = warp_sum(sum[b]);
            if (lane == 0 && row < rows) {
                const size_t at = (size_t)b * y_stride + row;
                if (acc) y[at] += t;
                else y[at] = t;
            }
        }
    }
}

CSY_GLOBAL void gemm_bf16(const unsigned short* w, const unsigned short* sc, const unsigned short* mn, const float* x,
                          const float* x2, float* y, int rows, int cols, int acc, int nb, int x_stride, int y_stride) {
    CSY_DYN_SHARED(float, xs);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    float sum[16];
    CSY_UNROLL
    for (int b = 0; b < 16; ++b) sum[b] = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += 512) {
        __syncthreads();
        gemm_load_x(xs, x, x2, cols, k0, nb, x_stride);
        __syncthreads();
        const int c0 = k0 + lane * 16;
        if (row < rows && c0 < cols) {
            const unsigned short* wp = w + (size_t)row * cols + c0;
            const uint4 v0 = *reinterpret_cast<const uint4*>(wp);
            const uint4 v1 = *reinterpret_cast<const uint4*>(wp + 8);
            const unsigned int u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float w16[16];
            for (int k = 0; k < 8; ++k) {
                w16[2 * k] = bf2f(u[k] & 0xffffu);
                w16[2 * k + 1] = bf2f(u[k] >> 16);
            }
            gemm_accumulate(sum, xs + 17 * lane, w16, nb);
        }
    }
    gemm_store(sum, y, row, rows, nb, y_stride, acc, lane);
}

CSY_DEVICE void tc_load_x(unsigned short* xt, const float* x, const float* x2, int k0, int width, int nb,
                          int x_stride) {
    for (int idx = threadIdx.x; idx < 16 * 32; idx += blockDim.x) {
        const int b = idx >> 5;
        const int c = (idx & 31) * 4;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        if (b < nb && c < width) {
            const size_t off = (size_t)b * x_stride + k0 + c;
            float4 v = *reinterpret_cast<const float4*>(x + off);
            if (x2) {
                const float4 g = *reinterpret_cast<const float4*>(x2 + off);
                v.x = silu_f(v.x) * g.x;
                v.y = silu_f(v.y) * g.y;
                v.z = silu_f(v.z) * g.z;
                v.w = silu_f(v.w) * g.w;
            }
            a0 = v.x;
            a1 = v.y;
            a2 = v.z;
            a3 = v.w;
        }
        unsigned* dst = reinterpret_cast<unsigned*>(xt + b * 136 + c);
        dst[0] = pack_half2(a0, a1);
        dst[1] = pack_half2(a2, a3);
    }
}

CSY_DEVICE void tc_store(const float* acc0, const float* acc1, float* y, int row0, int rows, int nb, int y_stride,
                         int acc, int g, int t) {
    for (int tile = 0; tile < 2; ++tile) {
        const float* a = tile == 0 ? acc0 : acc1;
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + g + (i >= 2 ? 8 : 0);
            const int token = tile * 8 + 2 * t + (i & 1);
            if (row < rows && token < nb) {
                const size_t at = (size_t)token * y_stride + row;
                if (acc) y[at] += a[i];
                else y[at] = a[i];
            }
        }
    }
}

CSY_GLOBAL void gemm_q8(const signed char* w, const unsigned short* sc, const unsigned short* mn, const float* x,
                        const float* x2, float* y, int rows, int cols, int acc, int nb, int x_stride, int y_stride) {
    CSY_DYN_SHARED(unsigned char, sm);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int brows = (blockDim.x >> 5) * 16;
    const int row0 = blockIdx.x * brows;
    unsigned char* wt = sm;
    unsigned short* ws = reinterpret_cast<unsigned short*>(sm + brows * 132);
    unsigned short* xt = ws + brows * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < cols; k0 += 128) {
        const int width = (cols - k0) < 128 ? (cols - k0) : 128;
        __syncthreads();
        for (int idx = threadIdx.x; idx < brows * 8; idx += blockDim.x) {
            const int r = idx >> 3;
            const int c16 = (idx & 7) * 16;
            const int gr = row0 + r;
            uint4 v;
            v.x = 0u;
            v.y = 0u;
            v.z = 0u;
            v.w = 0u;
            if (gr < rows && c16 < width) v = *reinterpret_cast<const uint4*>(w + (size_t)gr * cols + k0 + c16);
            unsigned* d = reinterpret_cast<unsigned*>(wt + r * 132 + c16);
            d[0] = v.x;
            d[1] = v.y;
            d[2] = v.z;
            d[3] = v.w;
        }
        for (int idx = threadIdx.x; idx < brows * 4; idx += blockDim.x) {
            const int r = idx >> 2;
            const int gi = idx & 3;
            const int gr = row0 + r;
            unsigned short sv = 0;
            if (gr < rows && gi * 32 < width) sv = sc[(size_t)gr * (cols / CSY_GROUP) + k0 / CSY_GROUP + gi];
            ws[idx] = sv;
        }
        tc_load_x(xt, x, x2, k0, width, nb, x_stride);
        __syncthreads();
        const int ra = warp * 16 + g;
        const int rb = ra + 8;
        for (int ks = 0; ks < (width >> 4); ++ks) {
            const int kk = ks * 16;
            const int gi = ks >> 1;
            const float sa = h2f(ws[ra * 4 + gi]);
            const float sb = h2f(ws[rb * 4 + gi]);
            const unsigned pa0 = *reinterpret_cast<const unsigned short*>(wt + ra * 132 + kk + 2 * t);
            const unsigned pa1 = *reinterpret_cast<const unsigned short*>(wt + ra * 132 + kk + 2 * t + 8);
            const unsigned pb0 = *reinterpret_cast<const unsigned short*>(wt + rb * 132 + kk + 2 * t);
            const unsigned pb1 = *reinterpret_cast<const unsigned short*>(wt + rb * 132 + kk + 2 * t + 8);
            const unsigned a0 = pack_half2((float)(int)(signed char)(pa0 & 0xffu) * sa, (float)(int)(signed char)(pa0 >> 8) * sa);
            const unsigned a1 = pack_half2((float)(int)(signed char)(pb0 & 0xffu) * sb, (float)(int)(signed char)(pb0 >> 8) * sb);
            const unsigned a2 = pack_half2((float)(int)(signed char)(pa1 & 0xffu) * sa, (float)(int)(signed char)(pa1 >> 8) * sa);
            const unsigned a3 = pack_half2((float)(int)(signed char)(pb1 & 0xffu) * sb, (float)(int)(signed char)(pb1 >> 8) * sb);
            const unsigned* x0 = reinterpret_cast<const unsigned*>(xt + g * 136 + kk + 2 * t);
            const unsigned* x1 = reinterpret_cast<const unsigned*>(xt + (g + 8) * 136 + kk + 2 * t);
            mma16816(acc0, a0, a1, a2, a3, x0[0], x0[4]);
            mma16816(acc1, a0, a1, a2, a3, x1[0], x1[4]);
        }
    }
    tc_store(acc0, acc1, y, row0 + warp * 16, rows, nb, y_stride, acc, g, t);
}

CSY_GLOBAL void gemm_q4(const unsigned char* w, const unsigned short* sc, const unsigned short* mn, const float* x,
                        const float* x2, float* y, int rows, int cols, int acc, int nb, int x_stride, int y_stride) {
    CSY_DYN_SHARED(unsigned char, sm);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int brows = (blockDim.x >> 5) * 16;
    const int row0 = blockIdx.x * brows;
    unsigned char* wt = sm;
    unsigned short* ws = reinterpret_cast<unsigned short*>(sm + brows * 68);
    unsigned short* wm = ws + brows * 4;
    unsigned short* xt = wm + brows * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < cols; k0 += 128) {
        const int width = (cols - k0) < 128 ? (cols - k0) : 128;
        __syncthreads();
        for (int idx = threadIdx.x; idx < brows * 4; idx += blockDim.x) {
            const int r = idx >> 2;
            const int c16 = (idx & 3) * 16;
            const int gr = row0 + r;
            uint4 v;
            v.x = 0u;
            v.y = 0u;
            v.z = 0u;
            v.w = 0u;
            if (gr < rows && (idx & 3) * 32 < width) {
                v = *reinterpret_cast<const uint4*>(w + (size_t)gr * (cols / 2) + k0 / 2 + c16);
            }
            unsigned* d = reinterpret_cast<unsigned*>(wt + r * 68 + c16);
            d[0] = v.x;
            d[1] = v.y;
            d[2] = v.z;
            d[3] = v.w;
        }
        for (int idx = threadIdx.x; idx < brows * 4; idx += blockDim.x) {
            const int r = idx >> 2;
            const int gi = idx & 3;
            const int gr = row0 + r;
            unsigned short sv = 0;
            unsigned short mv = 0;
            if (gr < rows && gi * 32 < width) {
                const size_t at = (size_t)gr * (cols / CSY_GROUP) + k0 / CSY_GROUP + gi;
                sv = sc[at];
                mv = mn[at];
            }
            ws[idx] = sv;
            wm[idx] = mv;
        }
        tc_load_x(xt, x, x2, k0, width, nb, x_stride);
        __syncthreads();
        const int ra = warp * 16 + g;
        const int rb = ra + 8;
        for (int ks = 0; ks < (width >> 4); ++ks) {
            const int kk = ks * 16;
            const int gi = ks >> 1;
            const float sa = h2f(ws[ra * 4 + gi]);
            const float ma = h2f(wm[ra * 4 + gi]);
            const float sb = h2f(ws[rb * 4 + gi]);
            const float mb = h2f(wm[rb * 4 + gi]);
            const unsigned ba0 = wt[ra * 68 + (kk >> 1) + t];
            const unsigned ba1 = wt[ra * 68 + (kk >> 1) + t + 4];
            const unsigned bb0 = wt[rb * 68 + (kk >> 1) + t];
            const unsigned bb1 = wt[rb * 68 + (kk >> 1) + t + 4];
            const unsigned a0 = pack_half2((float)(ba0 & 15u) * sa + ma, (float)(ba0 >> 4) * sa + ma);
            const unsigned a1 = pack_half2((float)(bb0 & 15u) * sb + mb, (float)(bb0 >> 4) * sb + mb);
            const unsigned a2 = pack_half2((float)(ba1 & 15u) * sa + ma, (float)(ba1 >> 4) * sa + ma);
            const unsigned a3 = pack_half2((float)(bb1 & 15u) * sb + mb, (float)(bb1 >> 4) * sb + mb);
            const unsigned* x0 = reinterpret_cast<const unsigned*>(xt + g * 136 + kk + 2 * t);
            const unsigned* x1 = reinterpret_cast<const unsigned*>(xt + (g + 8) * 136 + kk + 2 * t);
            mma16816(acc0, a0, a1, a2, a3, x0[0], x0[4]);
            mma16816(acc1, a0, a1, a2, a3, x1[0], x1[4]);
        }
    }
    tc_store(acc0, acc1, y, row0 + warp * 16, rows, nb, y_stride, acc, g, t);
}
