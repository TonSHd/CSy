#include "llm_gpu.hpp"
#include "llm_quant.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

#include <ucontext.h>

namespace csy {
namespace llm {

namespace emu {

struct Dim {
    unsigned x = 0;
    unsigned y = 0;
    unsigned z = 0;
};

struct uint4 {
    unsigned x;
    unsigned y;
    unsigned z;
    unsigned w;
};

struct uint2 {
    unsigned x;
    unsigned y;
};

struct float4 {
    float x;
    float y;
    float z;
    float w;
};

struct Fiber {
    ucontext_t context;
    bool done = false;
    std::vector<char> stack;
};

Dim threadIdx;
Dim blockIdx;
Dim blockDim;
Dim gridDim;
std::vector<unsigned char> shared_memory;
std::vector<Fiber> fibers;
ucontext_t scheduler;
const std::function<void()>* current_job = nullptr;
float shuffle_slots[1024];

void* csy_emu_dynamic_shared() { return shared_memory.data(); }

void __syncthreads() { swapcontext(&fibers[threadIdx.x].context, &scheduler); }

float __shfl_down_sync(unsigned, float value, int delta) {
    shuffle_slots[threadIdx.x] = value;
    __syncthreads();
    const unsigned lane = threadIdx.x & 31u;
    const float result = (lane + static_cast<unsigned>(delta) < 32u) ? shuffle_slots[threadIdx.x + delta] : value;
    __syncthreads();
    return result;
}

void __syncwarp() {}

float __uint_as_float(unsigned bits) {
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float h2f(unsigned short bits) { return f16_to_float(bits); }

unsigned short f2h(float value) { return float_to_f16(value); }

unsigned pack_half2(float lo, float hi) {
    return static_cast<unsigned>(float_to_f16(lo)) | (static_cast<unsigned>(float_to_f16(hi)) << 16);
}

struct MmaSlot {
    unsigned a[4];
    unsigned b[2];
};

MmaSlot mma_slots[1024];

float half_of(unsigned reg, int which) { return f16_to_float(static_cast<unsigned short>(which ? (reg >> 16) : (reg & 0xffffu))); }

void mma16816(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    MmaSlot& mine = mma_slots[threadIdx.x];
    mine.a[0] = a0;
    mine.a[1] = a1;
    mine.a[2] = a2;
    mine.a[3] = a3;
    mine.b[0] = b0;
    mine.b[1] = b1;
    __syncthreads();
    const int base = static_cast<int>(threadIdx.x & ~31u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        const int row = g + (i >= 2 ? 8 : 0);
        const int col = 2 * t + (i & 1);
        float dot = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const int a_lane = base + (row & 7) * 4 + ((k & 7) >> 1);
            const int a_reg = (row >= 8 ? 1 : 0) + (k >= 8 ? 2 : 0);
            const int b_lane = base + col * 4 + ((k & 7) >> 1);
            const int b_reg = k >= 8 ? 1 : 0;
            dot += half_of(mma_slots[a_lane].a[a_reg], k & 1) * half_of(mma_slots[b_lane].b[b_reg], k & 1);
        }
        out[i] = d[i] + dot;
    }
    __syncthreads();
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}

#define CSY_KERNEL_EMULATION 1
#include "llm_kernels.cuh"

void fiber_entry() {
    (*current_job)();
    fibers[threadIdx.x].done = true;
}

void run_kernel(unsigned grid, unsigned block, std::size_t shared_bytes, const std::function<void()>& job) {
    if (block == 0 || block > 1024 || block % 32 != 0) throw std::runtime_error("emulated block size must be a multiple of 32 up to 1024");
    shared_memory.assign(shared_bytes + 64, 0);
    if (fibers.size() < block) fibers.resize(block);
    for (unsigned t = 0; t < block; ++t) {
        if (fibers[t].stack.empty()) fibers[t].stack.resize(128 * 1024);
    }
    current_job = &job;
    gridDim.x = grid;
    blockDim.x = block;
    for (unsigned b = 0; b < grid; ++b) {
        blockIdx.x = b;
        for (unsigned t = 0; t < block; ++t) {
            Fiber& f = fibers[t];
            getcontext(&f.context);
            f.context.uc_stack.ss_sp = f.stack.data();
            f.context.uc_stack.ss_size = f.stack.size();
            f.context.uc_link = &scheduler;
            makecontext(&f.context, fiber_entry, 0);
            f.done = false;
        }
        unsigned alive = block;
        while (alive > 0) {
            for (unsigned t = 0; t < block; ++t) {
                if (fibers[t].done) continue;
                threadIdx.x = t;
                swapcontext(&scheduler, &fibers[t].context);
                if (fibers[t].done) --alive;
            }
        }
    }
}

}

namespace {

class EmulatedBackend : public GpuBackend {
public:
    ~EmulatedBackend() override {
        for (void* p : live_) std::free(p);
    }

    void* allocate(std::size_t bytes) override {
        void* p = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
        if (!p) throw std::runtime_error("out of memory in the emulated GPU");
        live_.push_back(p);
        return p;
    }

    void release(void* ptr) override {
        for (std::size_t i = 0; i < live_.size(); ++i) {
            if (live_[i] == ptr) {
                live_.erase(live_.begin() + static_cast<std::ptrdiff_t>(i));
                std::free(ptr);
                return;
            }
        }
    }

    void upload(void* dst, const void* src, std::size_t bytes) override { std::memcpy(dst, src, bytes); }
    void download(void* dst, const void* src, std::size_t bytes) override { std::memcpy(dst, src, bytes); }
    void clear(void* dst, std::size_t bytes) override { std::memset(dst, 0, bytes); }

    void launch(KernelId kernel, unsigned grid, unsigned block, std::size_t shared_bytes,
                const std::vector<KernelArg>& a) override {
        using namespace emu;
        auto ptr = [&](std::size_t i) { return a[i].p; };
        switch (kernel) {
            case KernelId::Embed:
                run_kernel(grid, block, shared_bytes, [&] {
                    embed(ptr(0), static_cast<const unsigned short*>(ptr(1)), static_cast<const unsigned short*>(ptr(2)), a[3].i,
                          static_cast<const int*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i);
                });
                break;
            case KernelId::Rmsnorm0:
                run_kernel(grid, block, shared_bytes, [&] {
                    rmsnorm0(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                             static_cast<float*>(const_cast<void*>(ptr(2))), a[3].i, a[4].i, a[5].f);
                });
                break;
            case KernelId::GemvBf16:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemv_bf16(static_cast<const unsigned short*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                              static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                              static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                              a[7].i, a[8].i);
                });
                break;
            case KernelId::GemvQ8:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemv_q8(static_cast<const signed char*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                            static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                            static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                            a[7].i, a[8].i);
                });
                break;
            case KernelId::GemvQ4:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemv_q4(static_cast<const unsigned char*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                            static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                            static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                            a[7].i, a[8].i);
                });
                break;
            case KernelId::ConvStep:
                run_kernel(grid, block, shared_bytes, [&] {
                    conv_step(static_cast<const float*>(ptr(0)), static_cast<float*>(const_cast<void*>(ptr(1))),
                              static_cast<const float*>(ptr(2)), static_cast<float*>(const_cast<void*>(ptr(3))), a[4].i,
                              a[5].i);
                });
                break;
            case KernelId::DeltaStep:
                run_kernel(grid, block, shared_bytes, [&] {
                    delta_step(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                               static_cast<const float*>(ptr(2)), static_cast<const float*>(ptr(3)),
                               static_cast<const float*>(ptr(4)), static_cast<const float*>(ptr(5)),
                               static_cast<const float*>(ptr(6)), static_cast<float*>(const_cast<void*>(ptr(7))),
                               static_cast<float*>(const_cast<void*>(ptr(8))), a[9].i, a[10].i, a[11].i, a[12].i, a[13].f);
                });
                break;
            case KernelId::RopeCache:
                run_kernel(grid, block, shared_bytes, [&] {
                    rope_cache(static_cast<float*>(const_cast<void*>(ptr(0))), static_cast<float*>(const_cast<void*>(ptr(1))),
                               static_cast<const float*>(ptr(2)), static_cast<unsigned short*>(const_cast<void*>(ptr(3))),
                               static_cast<unsigned short*>(const_cast<void*>(ptr(4))), static_cast<const float*>(ptr(5)),
                               static_cast<const int*>(ptr(6)), a[7].i, a[8].i, a[9].i, a[10].i);
                });
                break;
            case KernelId::EmbedBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    embed_batch(ptr(0), static_cast<const unsigned short*>(ptr(1)), static_cast<const unsigned short*>(ptr(2)),
                                a[3].i, static_cast<const int*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))),
                                a[6].i, a[7].i);
                });
                break;
            case KernelId::RmsnormBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    rmsnorm_batch(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                                  static_cast<float*>(const_cast<void*>(ptr(2))), a[3].i, a[4].i, a[5].i, a[6].i, a[7].f);
                });
                break;
            case KernelId::GemmBf16:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemm_bf16(static_cast<const unsigned short*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                              static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                              static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                              a[7].i, a[8].i, a[9].i, a[10].i, a[11].i);
                });
                break;
            case KernelId::GemmQ8:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemm_q8(static_cast<const signed char*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                            static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                            static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                            a[7].i, a[8].i, a[9].i, a[10].i, a[11].i);
                });
                break;
            case KernelId::GemmQ4:
                run_kernel(grid, block, shared_bytes, [&] {
                    gemm_q4(static_cast<const unsigned char*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                            static_cast<const unsigned short*>(ptr(2)), static_cast<const float*>(ptr(3)),
                            static_cast<const float*>(ptr(4)), static_cast<float*>(const_cast<void*>(ptr(5))), a[6].i,
                            a[7].i, a[8].i, a[9].i, a[10].i, a[11].i);
                });
                break;
            case KernelId::ConvBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    conv_batch(static_cast<const float*>(ptr(0)), static_cast<float*>(const_cast<void*>(ptr(1))),
                               static_cast<const float*>(ptr(2)), static_cast<float*>(const_cast<void*>(ptr(3))), a[4].i,
                               a[5].i, a[6].i, a[7].i, a[8].i);
                });
                break;
            case KernelId::DeltaBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    delta_batch(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                                static_cast<const float*>(ptr(2)), static_cast<const float*>(ptr(3)),
                                static_cast<const float*>(ptr(4)), static_cast<const float*>(ptr(5)),
                                static_cast<float*>(const_cast<void*>(ptr(6))), static_cast<float*>(const_cast<void*>(ptr(7))),
                                a[8].i, a[9].i, a[10].i, a[11].i, a[12].f, a[13].i, a[14].i, a[15].i, a[16].i, a[17].i);
                });
                break;
            case KernelId::RopeBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    rope_batch(static_cast<float*>(const_cast<void*>(ptr(0))), static_cast<unsigned short*>(const_cast<void*>(ptr(1))),
                               static_cast<unsigned short*>(const_cast<void*>(ptr(2))), static_cast<const float*>(ptr(3)),
                               static_cast<const int*>(ptr(4)), a[5].i, a[6].i, a[7].i, a[8].i, a[9].i);
                });
                break;
            case KernelId::AttnBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    attn_batch(static_cast<const float*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                               static_cast<const unsigned short*>(ptr(2)), static_cast<float*>(const_cast<void*>(ptr(3))),
                               static_cast<float*>(const_cast<void*>(ptr(4))), static_cast<const int*>(ptr(5)), a[6].i,
                               a[7].i, a[8].i, a[9].i, a[10].i);
                });
                break;
            case KernelId::DeltaStepRegs:
                run_kernel(grid, block, shared_bytes, [&] {
                    delta_step_regs(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                                    static_cast<const float*>(ptr(2)), static_cast<const float*>(ptr(3)),
                                    static_cast<const float*>(ptr(4)), static_cast<const float*>(ptr(5)),
                                    static_cast<float*>(const_cast<void*>(ptr(6))),
                                    static_cast<float*>(const_cast<void*>(ptr(7))), a[8].i, a[9].i, a[10].f);
                });
                break;
            case KernelId::DeltaBatchRegs:
                run_kernel(grid, block, shared_bytes, [&] {
                    delta_batch_regs(static_cast<const float*>(ptr(0)), static_cast<const float*>(ptr(1)),
                                     static_cast<const float*>(ptr(2)), static_cast<const float*>(ptr(3)),
                                     static_cast<const float*>(ptr(4)), static_cast<const float*>(ptr(5)),
                                     static_cast<float*>(const_cast<void*>(ptr(6))),
                                     static_cast<float*>(const_cast<void*>(ptr(7))), a[8].i, a[9].i, a[10].f, a[11].i,
                                     a[12].i, a[13].i, a[14].i, a[15].i);
                });
                break;
            case KernelId::SwigluBatch:
                run_kernel(grid, block, shared_bytes, [&] {
                    swiglu_batch(static_cast<const float*>(ptr(0)), static_cast<float*>(const_cast<void*>(ptr(1))), a[2].i,
                                 a[3].i);
                });
                break;
            case KernelId::AttnDecode:
                run_kernel(grid, block, shared_bytes, [&] {
                    attn_decode(static_cast<const float*>(ptr(0)), static_cast<const unsigned short*>(ptr(1)),
                                static_cast<const unsigned short*>(ptr(2)), static_cast<float*>(const_cast<void*>(ptr(3))),
                                static_cast<float*>(const_cast<void*>(ptr(4))), static_cast<const int*>(ptr(5)), a[6].i,
                                a[7].i, a[8].i, a[9].i);
                });
                break;
        }
    }

    unsigned block_size() const override { return 32; }
    std::size_t free_bytes() const override { return 0; }
    std::string name() const override { return "emulated gpu"; }

private:
    std::vector<void*> live_;
};

}

std::unique_ptr<GpuBackend> make_emulated_backend() { return std::unique_ptr<GpuBackend>(new EmulatedBackend()); }

}
}
