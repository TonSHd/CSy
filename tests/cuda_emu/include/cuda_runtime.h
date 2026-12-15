#pragma once

#include "emu.hpp"

typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorInvalidValue = 1;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

struct cudaDeviceProp {
    char name[128];
    std::size_t totalGlobalMem;
};

namespace emu {
struct Budget {
    std::size_t limit = 0;
    std::size_t fail_after = 0;
    std::size_t used = 0;
    std::map<void*, std::size_t> sizes;
    Budget() {
        const char* text = std::getenv("CSY_EMU_CUDA_MEMORY");
        if (text && *text) limit = static_cast<std::size_t>(std::strtoull(text, nullptr, 10));
        const char* after = std::getenv("CSY_EMU_CUDA_FAIL_AFTER");
        if (after && *after) fail_after = static_cast<std::size_t>(std::strtoull(after, nullptr, 10));
    }
};
inline Budget& budget() {
    static Budget* instance = new Budget();
    return *instance;
}
}

inline cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
    emu::Budget& b = emu::budget();
    if ((b.limit && b.used + bytes > b.limit) || (b.fail_after && b.used + bytes > b.fail_after)) {
        *pointer = nullptr;
        return cudaErrorMemoryAllocation;
    }
    *pointer = std::calloc(bytes ? bytes : 1, 1);
    if (!*pointer) return cudaErrorMemoryAllocation;
    b.used += bytes;
    b.sizes[*pointer] = bytes;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* pointer) {
    emu::Budget& b = emu::budget();
    const auto it = b.sizes.find(pointer);
    if (it != b.sizes.end()) {
        b.used -= it->second;
        b.sizes.erase(it);
    }
    std::free(pointer);
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
    emu::Budget& b = emu::budget();
    const std::size_t total = b.limit ? b.limit : static_cast<std::size_t>(8) << 30;
    *total_bytes = total;
    *free_bytes = total > b.used ? total - b.used : 0;
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* pointer, int value, std::size_t bytes) { std::memset(pointer, value, bytes); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* to, const void* from, std::size_t bytes, cudaMemcpyKind) { std::memcpy(to, from, bytes); return cudaSuccess; }
inline cudaError_t cudaGetLastError() { const int e = emu::g_last_error; emu::g_last_error = 0; return e; }
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "emulated CUDA error"; }
inline cudaError_t cudaGetDeviceCount(int* count) { *count = 1; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* id) { *id = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::snprintf(p->name, sizeof(p->name), "Emulated CPU device");
    p->totalGlobalMem = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
