#pragma once

#include "llm_model.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace csy {
namespace llm {

class QuantFile;

enum class KernelId {
    Embed,
    Rmsnorm0,
    GemvBf16,
    GemvQ8,
    GemvQ4,
    ConvStep,
    DeltaStep,
    RopeCache,
    AttnDecode,
    EmbedBatch,
    RmsnormBatch,
    GemmBf16,
    GemmQ8,
    GemmQ4,
    ConvBatch,
    DeltaBatch,
    RopeBatch,
    AttnBatch,
    DeltaStepRegs,
    DeltaBatchRegs,
    SwigluBatch
};

struct KernelArg {
    enum Kind { Pointer, Integer, Real };
    Kind kind = Integer;
    union {
        const void* p;
        int i;
        float f;
    };

    KernelArg() : p(nullptr) {}
    static KernelArg pointer(const void* v) {
        KernelArg a;
        a.kind = Pointer;
        a.p = v;
        return a;
    }
    static KernelArg integer(int v) {
        KernelArg a;
        a.kind = Integer;
        a.i = v;
        return a;
    }
    static KernelArg real(float v) {
        KernelArg a;
        a.kind = Real;
        a.f = v;
        return a;
    }
};

class GpuBackend {
public:
    virtual ~GpuBackend() = default;
    virtual void* allocate(std::size_t bytes) = 0;
    virtual void release(void* ptr) = 0;
    virtual void upload(void* dst, const void* src, std::size_t bytes) = 0;
    virtual void download(void* dst, const void* src, std::size_t bytes) = 0;
    virtual void clear(void* dst, std::size_t bytes) = 0;
    virtual void launch(KernelId kernel, unsigned grid, unsigned block, std::size_t shared_bytes,
                        const std::vector<KernelArg>& args) = 0;
    virtual unsigned block_size() const = 0;
    virtual std::size_t free_bytes() const = 0;
    virtual std::string name() const = 0;
    virtual bool profiling() const { return false; }
    virtual double last_kernel_ms() const { return 0.0; }
};

inline std::size_t gemv_shared_bytes(int format, std::size_t cols) {
    const std::size_t shift = format == 0 ? 3 : (format == 1 ? 4 : 5);
    return (cols + (cols >> shift) + 1) * sizeof(float);
}

std::unique_ptr<GpuBackend> make_cuda_backend();
std::unique_ptr<GpuBackend> make_emulated_backend();

struct GpuOptions {
    std::string device = "gpu";
    int bits = 8;
    std::size_t context = 8192;
};

std::unique_ptr<Engine> make_gpu_engine(const std::string& path, const GpuOptions& options);
std::unique_ptr<Engine> make_gpu_engine_from_file(std::shared_ptr<QuantFile> file, const GpuOptions& options);
std::size_t export_quantized(const std::string& dir, const std::string& out, int bits, bool progress);

}
}
