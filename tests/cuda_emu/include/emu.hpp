#pragma once

#include <ucontext.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

namespace emu {

inline dim3 g_block_idx, g_thread_idx, g_block_dim, g_grid_dim;
inline std::vector<unsigned char> g_shared;
inline int g_last_error = 0;

struct Fiber {
    ucontext_t context;
    std::vector<unsigned char> stack;
    bool done = false;
};

inline ucontext_t g_scheduler;
inline Fiber* g_current = nullptr;
inline const std::function<void()>* g_body = nullptr;

inline void fiber_entry() {
    (*g_body)();
    g_current->done = true;
}

inline void barrier() {
    if (!g_current) {
        std::fprintf(stderr, "emulator: __syncthreads outside a fiber launch\n");
        std::abort();
    }
    swapcontext(&g_current->context, &g_scheduler);
}

inline float* shared_memory() { return reinterpret_cast<float*>(g_shared.data()); }

inline void launch_plain(dim3 grid, dim3 block, std::size_t shared, const std::function<void()>& body) {
    g_grid_dim = grid;
    g_block_dim = block;
    g_shared.assign(shared + 16, 0);
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                g_block_idx = dim3(bx, by, bz);
                for (unsigned tz = 0; tz < block.z; ++tz)
                    for (unsigned ty = 0; ty < block.y; ++ty)
                        for (unsigned tx = 0; tx < block.x; ++tx) {
                            g_thread_idx = dim3(tx, ty, tz);
                            body();
                        }
            }
}

inline void launch_fibers(dim3 grid, dim3 block, std::size_t shared, const std::function<void()>& body) {
    g_grid_dim = grid;
    g_block_dim = block;
    g_shared.assign(shared + 16, 0);
    const std::size_t threads = static_cast<std::size_t>(block.x) * block.y * block.z;
    std::vector<Fiber> fibers(threads);
    for (Fiber& f : fibers) f.stack.resize(128 * 1024);
    g_body = &body;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                g_block_idx = dim3(bx, by, bz);
                std::fill(g_shared.begin(), g_shared.end(), 0);
                for (std::size_t t = 0; t < threads; ++t) {
                    Fiber& f = fibers[t];
                    f.done = false;
                    getcontext(&f.context);
                    f.context.uc_stack.ss_sp = f.stack.data();
                    f.context.uc_stack.ss_size = f.stack.size();
                    f.context.uc_link = &g_scheduler;
                    makecontext(&f.context, fiber_entry, 0);
                }
                std::size_t alive = threads;
                while (alive > 0) {
                    for (std::size_t t = 0; t < threads; ++t) {
                        Fiber& f = fibers[t];
                        if (f.done) continue;
                        g_thread_idx = dim3(static_cast<unsigned>(t % block.x),
                                            static_cast<unsigned>((t / block.x) % block.y),
                                            static_cast<unsigned>(t / (static_cast<std::size_t>(block.x) * block.y)));
                        g_current = &f;
                        swapcontext(&g_scheduler, &f.context);
                        g_current = nullptr;
                        if (f.done) --alive;
                    }
                }
            }
    g_body = nullptr;
}

}

#define blockIdx (emu::g_block_idx)
#define threadIdx (emu::g_thread_idx)
#define blockDim (emu::g_block_dim)
#define gridDim (emu::g_grid_dim)
#define __syncthreads() emu::barrier()

inline float atomicAdd(float* address, float value) {
    const float old = *address;
    *address = old + value;
    return old;
}
