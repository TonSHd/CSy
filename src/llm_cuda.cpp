#include "llm_gpu.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <dlfcn.h>

namespace csy {
namespace llm {

namespace {

const char kPtx[] =
#include "llm_kernels_ptx.inc"
    ;

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUdeviceptr = unsigned long long;

struct CudaApi {
    void* handle = nullptr;
    CUresult (*cuInit)(unsigned) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, std::size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, std::size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, std::size_t) = nullptr;
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, std::size_t) = nullptr;
    CUresult (*cuMemGetInfo)(std::size_t*, std::size_t*) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*,
                               void**, void**) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
    CUresult (*cuEventCreate)(void**, unsigned) = nullptr;
    CUresult (*cuEventRecord)(void*, void*) = nullptr;
    CUresult (*cuEventSynchronize)(void*) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, void*, void*) = nullptr;
    CUresult (*cuEventDestroy)(void*) = nullptr;
};

template <class F>
void bind(void* handle, const char* name, F& out, bool required = true) {
    out = reinterpret_cast<F>(dlsym(handle, name));
    if (!out && required) throw std::runtime_error(std::string("the NVIDIA driver library has no ") + name);
}

class CudaBackend : public GpuBackend {
public:
    CudaBackend() {
        api_.handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!api_.handle) throw std::runtime_error("could not load libcuda.so.1; is the NVIDIA driver installed?");
        bind(api_.handle, "cuInit", api_.cuInit);
        bind(api_.handle, "cuDeviceGetCount", api_.cuDeviceGetCount);
        bind(api_.handle, "cuDeviceGet", api_.cuDeviceGet);
        bind(api_.handle, "cuDeviceGetName", api_.cuDeviceGetName);
        bind(api_.handle, "cuDeviceGetAttribute", api_.cuDeviceGetAttribute);
        bind(api_.handle, "cuDevicePrimaryCtxRetain", api_.cuDevicePrimaryCtxRetain);
        bind(api_.handle, "cuDevicePrimaryCtxRelease_v2", api_.cuDevicePrimaryCtxRelease, false);
        if (!api_.cuDevicePrimaryCtxRelease) bind(api_.handle, "cuDevicePrimaryCtxRelease", api_.cuDevicePrimaryCtxRelease);
        bind(api_.handle, "cuCtxSetCurrent", api_.cuCtxSetCurrent);
        bind(api_.handle, "cuMemAlloc_v2", api_.cuMemAlloc);
        bind(api_.handle, "cuMemFree_v2", api_.cuMemFree);
        bind(api_.handle, "cuMemcpyHtoD_v2", api_.cuMemcpyHtoD);
        bind(api_.handle, "cuMemcpyDtoH_v2", api_.cuMemcpyDtoH);
        bind(api_.handle, "cuMemsetD8_v2", api_.cuMemsetD8);
        bind(api_.handle, "cuMemGetInfo_v2", api_.cuMemGetInfo);
        bind(api_.handle, "cuModuleLoadDataEx", api_.cuModuleLoadDataEx);
        bind(api_.handle, "cuModuleUnload", api_.cuModuleUnload);
        bind(api_.handle, "cuModuleGetFunction", api_.cuModuleGetFunction);
        bind(api_.handle, "cuLaunchKernel", api_.cuLaunchKernel);
        bind(api_.handle, "cuGetErrorString", api_.cuGetErrorString, false);

        const char* profile = std::getenv("CSY_LLM_PROFILE");
        profile_ = profile && *profile && std::strcmp(profile, "0") != 0;
        if (profile_) {
            bind(api_.handle, "cuEventCreate", api_.cuEventCreate);
            bind(api_.handle, "cuEventRecord", api_.cuEventRecord);
            bind(api_.handle, "cuEventSynchronize", api_.cuEventSynchronize);
            bind(api_.handle, "cuEventElapsedTime", api_.cuEventElapsedTime);
            bind(api_.handle, "cuEventDestroy_v2", api_.cuEventDestroy);
        }

        check(api_.cuInit(0), "cuInit");
        int count = 0;
        check(api_.cuDeviceGetCount(&count), "cuDeviceGetCount");
        if (count < 1) throw std::runtime_error("the NVIDIA driver reports no GPU");
        check(api_.cuDeviceGet(&device_, 0), "cuDeviceGet");
        char name[128] = {0};
        check(api_.cuDeviceGetName(name, sizeof(name), device_), "cuDeviceGetName");
        int major = 0;
        int minor = 0;
        check(api_.cuDeviceGetAttribute(&major, 75, device_), "cuDeviceGetAttribute");
        check(api_.cuDeviceGetAttribute(&minor, 76, device_), "cuDeviceGetAttribute");
        if (major < 8) {
            throw std::runtime_error(std::string("GPU ") + name + " has compute capability " + std::to_string(major) + "." +
                                     std::to_string(minor) + "; the kernels need 8.0 or newer");
        }
        name_ = std::string(name) + " (compute " + std::to_string(major) + "." + std::to_string(minor) + ")";
        check(api_.cuDevicePrimaryCtxRetain(&context_, device_), "cuDevicePrimaryCtxRetain");
        retained_ = true;
        check(api_.cuCtxSetCurrent(context_), "cuCtxSetCurrent");

        char error_log[4096] = {0};
        int options[2] = {5, 6};
        void* values[2] = {error_log, reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof(error_log)))};
        CUresult r = api_.cuModuleLoadDataEx(&module_, kPtx, 2, options, values);
        if (r != 0) {
            throw std::runtime_error(std::string("the driver could not compile the GPU kernels (") + describe(r) + "): " + error_log);
        }
        if (profile_) {
            check(api_.cuEventCreate(&start_event_, 0), "cuEventCreate");
            check(api_.cuEventCreate(&stop_event_, 0), "cuEventCreate");
        }
        static const char* const names[] = {"embed",    "rmsnorm0",  "gemv_bf16", "gemv_q8",   "gemv_q4",
                                            "conv_step", "delta_step", "rope_cache", "attn_decode",
                                            "embed_batch", "rmsnorm_batch", "gemm_bf16", "gemm_q8", "gemm_q4",
                                            "conv_batch", "delta_batch", "rope_batch", "attn_batch",
                                            "delta_step_regs", "delta_batch_regs", "swiglu_batch"};
        for (std::size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            check(api_.cuModuleGetFunction(&functions_[i], module_, names[i]), names[i]);
        }
    }

    ~CudaBackend() override {
        if (start_event_) api_.cuEventDestroy(start_event_);
        if (stop_event_) api_.cuEventDestroy(stop_event_);
        if (module_) api_.cuModuleUnload(module_);
        if (retained_) api_.cuDevicePrimaryCtxRelease(device_);
        if (api_.handle) dlclose(api_.handle);
    }

    void* allocate(std::size_t bytes) override {
        CUdeviceptr p = 0;
        const CUresult r = api_.cuMemAlloc(&p, bytes);
        if (r != 0) throw std::runtime_error("the GPU ran out of memory (" + describe(r) + ")");
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(p));
    }

    void release(void* ptr) override { api_.cuMemFree(static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(ptr))); }

    void upload(void* dst, const void* src, std::size_t bytes) override {
        check(api_.cuMemcpyHtoD(static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(dst)), src, bytes), "cuMemcpyHtoD");
    }

    void download(void* dst, const void* src, std::size_t bytes) override {
        check(api_.cuMemcpyDtoH(dst, static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(src)), bytes), "cuMemcpyDtoH");
    }

    void clear(void* dst, std::size_t bytes) override {
        check(api_.cuMemsetD8(static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(dst)), 0, bytes), "cuMemsetD8");
    }

    void launch(KernelId kernel, unsigned grid, unsigned block, std::size_t shared_bytes,
                const std::vector<KernelArg>& args) override {
        std::vector<void*> params(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) params[i] = const_cast<void*>(static_cast<const void*>(&args[i].p));
        if (profile_) check(api_.cuEventRecord(start_event_, nullptr), "cuEventRecord");
        const CUresult r = api_.cuLaunchKernel(functions_[static_cast<std::size_t>(kernel)], grid, 1, 1, block, 1, 1,
                                               static_cast<unsigned>(shared_bytes), nullptr, params.data(), nullptr);
        check(r, "cuLaunchKernel");
        if (profile_) {
            check(api_.cuEventRecord(stop_event_, nullptr), "cuEventRecord");
            check(api_.cuEventSynchronize(stop_event_), "cuEventSynchronize");
            float ms = 0.0f;
            check(api_.cuEventElapsedTime(&ms, start_event_, stop_event_), "cuEventElapsedTime");
            last_ms_ = ms;
        }
    }

    unsigned block_size() const override { return 256; }

    std::size_t free_bytes() const override {
        std::size_t free_mem = 0;
        std::size_t total = 0;
        if (api_.cuMemGetInfo(&free_mem, &total) != 0) return 0;
        return free_mem;
    }

    std::string name() const override { return name_ + ", kernels " + std::to_string(sizeof(kPtx)); }

    bool profiling() const override { return profile_; }
    double last_kernel_ms() const override { return last_ms_; }

private:
    std::string describe(CUresult r) const {
        const char* text = nullptr;
        if (api_.cuGetErrorString && api_.cuGetErrorString(r, &text) == 0 && text) return text;
        return "error " + std::to_string(r);
    }

    void check(CUresult r, const char* what) const {
        if (r != 0) throw std::runtime_error(std::string("CUDA call ") + what + " failed: " + describe(r));
    }

    CudaApi api_;
    CUdevice device_ = 0;
    CUcontext context_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction functions_[21] = {nullptr};
    bool retained_ = false;
    bool profile_ = false;
    double last_ms_ = 0.0;
    void* start_event_ = nullptr;
    void* stop_event_ = nullptr;
    std::string name_;
};

}

std::unique_ptr<GpuBackend> make_cuda_backend() { return std::unique_ptr<GpuBackend>(new CudaBackend()); }

}
}
