#pragma once

#include <cstddef>
#include <type_traits>

namespace csy {
namespace aik {

void pool_run(std::size_t tasks, unsigned threads, void* context, void (*task)(void*, std::size_t));

double pool_dispatch_microseconds();

unsigned available_cpus();

unsigned default_pool_threads();

template <class F>
void parallel_for(std::size_t tasks, unsigned threads, F&& body) {
    using Body = typename std::remove_reference<F>::type;
    pool_run(tasks, threads, const_cast<void*>(static_cast<const void*>(&body)),
             [](void* context, std::size_t index) { (*static_cast<Body*>(context))(index); });
}

}
}
