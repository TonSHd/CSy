#include "ai_pool.hpp"
#include "resource.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#define CSY_CPU_RELAX() _mm_pause()
#else
#define CSY_CPU_RELAX() std::this_thread::yield()
#endif

namespace csy {
namespace aik {

namespace {

constexpr unsigned kMaxWorkers = 255;
constexpr double kSpinMicroseconds = 30.0;

thread_local int t_depth = 0;

double quota_cpus() {
    {
        std::ifstream file("/sys/fs/cgroup/cpu.max");
        std::string quota;
        double period = 0.0;
        if (file >> quota >> period && quota != "max" && period > 0.0) {
            const double q = std::strtod(quota.c_str(), nullptr);
            if (q > 0.0) return q / period;
        }
    }
    std::ifstream quota_file("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    std::ifstream period_file("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    double quota = 0.0, period = 0.0;
    if (quota_file >> quota && period_file >> period && quota > 0.0 && period > 0.0) return quota / period;
    return 0.0;
}

unsigned physical_cores() {
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::set<std::string> groups;
        unsigned unknown = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string siblings;
            if (file >> siblings) groups.insert(siblings);
            else ++unknown;
        }
        const unsigned count = static_cast<unsigned>(groups.size()) + unknown;
        if (count > 0) return count;
    }
#endif
    return res::hardware_threads();
}

struct Job {
    void* context = nullptr;
    void (*task)(void*, std::size_t) = nullptr;
    std::size_t tasks = 0;
    unsigned limit = 0;
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> completed{0};
    std::atomic<unsigned> joined{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::exception_ptr error;

    void reset(void* ctx, void (*fn)(void*, std::size_t), std::size_t count, unsigned workers) {
        context = ctx;
        task = fn;
        tasks = count;
        limit = workers;
        next.store(0, std::memory_order_relaxed);
        completed.store(0, std::memory_order_relaxed);
        joined.store(0, std::memory_order_relaxed);
        failed.store(false, std::memory_order_relaxed);
        error = nullptr;
    }

    void work() {
        for (;;) {
            const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks) break;
            if (!failed.load(std::memory_order_relaxed)) {
                try {
                    task(context, i);
                } catch (...) {
                    std::lock_guard<std::mutex> guard(error_mutex);
                    if (!error) error = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            completed.fetch_add(1, std::memory_order_release);
        }
    }
};

template <class Ready>
bool spin_until(Ready&& ready, double microseconds) {
    const auto start = std::chrono::steady_clock::now();
    unsigned count = 0;
    while (!ready()) {
        CSY_CPU_RELAX();
        if ((++count & 31u) == 0) {
            std::this_thread::yield();
            const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (elapsed > microseconds) return false;
        }
    }
    return true;
}

class Pool {
public:
    ~Pool() {
        {
            std::lock_guard<std::mutex> guard(wake_mutex_);
            stop_ = true;
            epoch_.fetch_add(1, std::memory_order_release);
        }
        wake_cv_.notify_all();
        for (std::thread& worker : workers_) worker.join();
    }

    void run(std::size_t tasks, unsigned threads, void* context, void (*task)(void*, std::size_t)) {
        std::lock_guard<std::mutex> job_guard(job_mutex_);
        const unsigned wanted = std::min<unsigned>(threads > 0 ? threads - 1 : 0, kMaxWorkers);
        grow(wanted);
        std::shared_ptr<Job> job = acquire_job();
        job->reset(context, task, tasks, wanted);
        {
            std::lock_guard<std::mutex> guard(wake_mutex_);
            current_ = job;
            epoch_.fetch_add(1, std::memory_order_release);
        }
        if (sleepers_.load(std::memory_order_acquire) > 0) wake_cv_.notify_all();
        ++t_depth;
        job->work();
        --t_depth;
        spin_until([&] { return job->completed.load(std::memory_order_acquire) >= tasks; }, 1e12);
        std::exception_ptr failure = job->error;
        job->error = nullptr;
        if (failure) std::rethrow_exception(failure);
    }

private:
    std::shared_ptr<Job> acquire_job() {
        for (std::shared_ptr<Job>& candidate : jobs_) {
            if (candidate.use_count() == 1) return candidate;
        }
        jobs_.push_back(std::make_shared<Job>());
        return jobs_.back();
    }

    void grow(unsigned wanted) {
        while (workers_.size() < wanted) {
            const unsigned long long start_epoch = epoch_.load(std::memory_order_acquire);
            workers_.emplace_back([this, start_epoch] { loop(start_epoch); });
        }
    }

    void loop(unsigned long long seen) {
        t_depth = 1;
        for (;;) {
            const bool ready = spin_until([&] { return epoch_.load(std::memory_order_acquire) != seen; }, kSpinMicroseconds);
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(wake_mutex_);
                if (!ready) {
                    sleepers_.fetch_add(1, std::memory_order_release);
                    wake_cv_.wait(lock, [&] { return epoch_.load(std::memory_order_acquire) != seen; });
                    sleepers_.fetch_sub(1, std::memory_order_release);
                }
                if (stop_) return;
                seen = epoch_.load(std::memory_order_acquire);
                job = current_;
            }
            if (!job) continue;
            if (job->joined.fetch_add(1, std::memory_order_acq_rel) < job->limit) {
                job->work();
                res::flush_thread();
            }
        }
    }

    std::mutex job_mutex_;
    std::vector<std::thread> workers_;
    std::vector<std::shared_ptr<Job>> jobs_;
    std::mutex wake_mutex_;
    std::condition_variable wake_cv_;
    std::atomic<unsigned long long> epoch_{0};
    std::atomic<unsigned> sleepers_{0};
    bool stop_ = false;
    std::shared_ptr<Job> current_;
};

Pool& pool() {
    static Pool instance;
    return instance;
}

}

unsigned available_cpus() {
    static const unsigned value = [] {
        unsigned n = res::hardware_threads();
        const double quota = quota_cpus();
        if (quota > 0.0) {
            const unsigned allowed = static_cast<unsigned>(quota + 0.5);
            n = std::min(n, std::max(1u, allowed));
        }
        return n < 1 ? 1u : n;
    }();
    return value;
}

unsigned default_pool_threads() {
    static const unsigned value = [] {
        unsigned n = std::min(physical_cores(), available_cpus());
        return n < 1 ? 1u : n;
    }();
    return value;
}

void pool_run(std::size_t tasks, unsigned threads, void* context, void (*task)(void*, std::size_t)) {
    if (tasks == 0) return;
    if (threads > tasks) threads = static_cast<unsigned>(tasks);
    if (threads <= 1 || t_depth > 0) {
        for (std::size_t i = 0; i < tasks; ++i) task(context, i);
        return;
    }
    pool().run(tasks, threads, context, task);
}

double pool_dispatch_microseconds() {
    static const double measured = [] {
        const unsigned cpus = available_cpus();
        if (cpus < 2) return 1000.0;
        const unsigned threads = std::min(cpus, 8u);
        std::vector<double> samples;
        auto noop = [](void*, std::size_t) {};
        for (int round = 0; round < 16; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            pool_run(threads, threads, nullptr, noop);
            const auto t1 = std::chrono::steady_clock::now();
            if (round >= 4) samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }();
    return measured;
}

}
}
