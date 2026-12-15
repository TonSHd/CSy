#include "ai_ops.hpp"
#include "vm.hpp"
#include "value.hpp"
#include "resource.hpp"
#include "ai_args.hpp"
#include "ai_gemm.hpp"
#include "ai_tensor.hpp"
#include "userdirs.hpp"
#include "ai_data.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace csy {

static std::atomic<unsigned> g_run_threads{0};

void set_ai_run_threads(unsigned threads) { g_run_threads.store(threads, std::memory_order_relaxed); }

static unsigned ai_threads() {
    unsigned n = g_run_threads.load(std::memory_order_relaxed);
    if (n == 0) {
        if (const char* env = std::getenv("CSY_RUN_THREADS")) {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env, &end, 10);
            if (end != env && *end == '\0' && v <= 256) n = static_cast<unsigned>(v);
        }
    }
    if (n == 0) n = aik::default_thread_count();
    return n < 1 ? 1 : n;
}

unsigned ai_run_threads() { return ai_threads(); }

static void matmul_kernel(const double* a, const double* b, double* c,
                          std::size_t rows, std::size_t inner, std::size_t cols) {
    aik::gemm(rows, cols, inner, a, static_cast<std::ptrdiff_t>(inner), 1,
              b, static_cast<std::ptrdiff_t>(cols), 1, c, static_cast<std::ptrdiff_t>(cols),
              false, ai_threads());
}

namespace {

enum class Activation { Linear, Relu, Sigmoid, Tanh };

using CudaTrainFn = int (*)(const double*, const double*, double*, double*, double*, double*,
                            std::size_t, std::size_t, std::size_t, std::size_t,
                            std::size_t, double, int, double*, char*, std::size_t);
using CudaRuntimeCreateFn = int (*)(std::size_t, std::size_t, std::size_t, std::size_t, int, int, int,
                                    const double*, const double*, const double*, const double*,
                                    void**, char*, std::size_t);
using CudaRuntimeTrainFn = int (*)(void*, const double*, const double*, double, double, double*, std::uint64_t*, char*, std::size_t);
using CudaRuntimeEvaluateFn = int (*)(void*, const double*, const double*, double*, double*, char*, std::size_t);
using CudaRuntimeDestroyFn = int (*)(void*);
using CudaRuntimeInfoFn = int (*)(void*, char*, std::size_t, std::uint64_t*, std::uint64_t*);
using CudaRuntimeStateSizeFn = std::size_t (*)(void*);
using CudaRuntimeExportFn = int (*)(void*, double*, std::size_t, std::uint64_t*, char*, std::size_t);
using CudaRuntimeImportFn = int (*)(void*, const double*, std::size_t, std::uint64_t, char*, std::size_t);
using CudaGraphCreateFn = int (*)(std::size_t, std::size_t, std::size_t, const CudaLayerDesc*, int,
                                  const double* const*, void**, char*, std::size_t);
using CudaGraphEstimateFn = int (*)(std::size_t, std::size_t, std::size_t, const CudaLayerDesc*, int,
                                    std::uint64_t*, char*, std::size_t);
using CudaGraphTrainFn = int (*)(void*, const double*, const double*, double, double, double, int, double,
                                 double*, std::uint64_t*, char*, std::size_t);
using CudaGraphAccumulateFn = int (*)(void*, const double*, const double*, double*, std::uint64_t*, char*, std::size_t);
using CudaGraphApplyAccumulatedFn = int (*)(void*, double, double, double, int, double, double*, std::uint64_t*,
                                            std::uint64_t*, char*, std::size_t);
using CudaGraphAccumulatedSizeFn = std::size_t (*)(void*);
using CudaGraphAccumulatedExportFn = int (*)(void*, double*, std::size_t, std::uint64_t*, double*, char*, std::size_t);
using CudaGraphAccumulatedImportFn = int (*)(void*, const double*, std::size_t, std::uint64_t, double, char*, std::size_t);
using CudaGraphEvaluateFn = CudaRuntimeEvaluateFn;
using CudaGraphDestroyFn = CudaRuntimeDestroyFn;
using CudaGraphInfoFn = CudaRuntimeInfoFn;
using CudaGraphStateSizeFn = CudaRuntimeStateSizeFn;
using CudaGraphExportFn = int (*)(void*, double*, std::size_t, std::uint64_t*, int*, double*, char*, std::size_t);
using CudaGraphImportFn = int (*)(void*, const double*, std::size_t, std::uint64_t, int, double, char*, std::size_t);
void* load_cuda_library();
std::string cuda_unavailable_message(const std::string& subject);

struct CudaRuntimeApi {
    void* library = nullptr;
    CudaRuntimeCreateFn create = nullptr;
    CudaRuntimeTrainFn train = nullptr;
    CudaRuntimeEvaluateFn evaluate = nullptr;
    CudaRuntimeDestroyFn destroy = nullptr;
    CudaRuntimeInfoFn info = nullptr;
    CudaRuntimeStateSizeFn state_size = nullptr;
    CudaRuntimeExportFn export_state = nullptr;
    CudaRuntimeImportFn import_state = nullptr;
    CudaGraphCreateFn graph_create = nullptr;
    CudaGraphEstimateFn graph_estimate = nullptr;
    CudaGraphTrainFn graph_train = nullptr;
    CudaGraphAccumulateFn graph_accumulate = nullptr;
    CudaGraphApplyAccumulatedFn graph_apply_accumulated = nullptr;
    CudaGraphAccumulatedSizeFn graph_accumulated_size = nullptr;
    CudaGraphAccumulatedExportFn graph_accumulated_export = nullptr;
    CudaGraphAccumulatedImportFn graph_accumulated_import = nullptr;
    CudaGraphEvaluateFn graph_evaluate = nullptr;
    CudaGraphDestroyFn graph_destroy = nullptr;
    CudaGraphInfoFn graph_info = nullptr;
    CudaGraphStateSizeFn graph_state_size = nullptr;
    CudaGraphExportFn graph_export = nullptr;
    CudaGraphImportFn graph_import = nullptr;
    std::string error;
};

CudaRuntimeApi& cuda_runtime_api() {
    static CudaRuntimeApi api;
    static std::once_flag once;
    std::call_once(once, [&] {
        api.library = load_cuda_library();
        if (!api.library) { api.error = cuda_unavailable_message("CUDA AI runtime plugin"); return; }
        api.create = reinterpret_cast<CudaRuntimeCreateFn>(dlsym(api.library, "csy_ai_cuda_runtime_create"));
        api.train = reinterpret_cast<CudaRuntimeTrainFn>(dlsym(api.library, "csy_ai_cuda_runtime_train_step"));
        api.evaluate = reinterpret_cast<CudaRuntimeEvaluateFn>(dlsym(api.library, "csy_ai_cuda_runtime_evaluate"));
        api.destroy = reinterpret_cast<CudaRuntimeDestroyFn>(dlsym(api.library, "csy_ai_cuda_runtime_destroy"));
        api.info = reinterpret_cast<CudaRuntimeInfoFn>(dlsym(api.library, "csy_ai_cuda_runtime_info"));
        api.state_size = reinterpret_cast<CudaRuntimeStateSizeFn>(dlsym(api.library, "csy_ai_cuda_runtime_state_size"));
        api.export_state = reinterpret_cast<CudaRuntimeExportFn>(dlsym(api.library, "csy_ai_cuda_runtime_export"));
        api.import_state = reinterpret_cast<CudaRuntimeImportFn>(dlsym(api.library, "csy_ai_cuda_runtime_import"));
        api.graph_create = reinterpret_cast<CudaGraphCreateFn>(dlsym(api.library, "csy_ai_cuda_graph_create_layers"));
        api.graph_estimate = reinterpret_cast<CudaGraphEstimateFn>(dlsym(api.library, "csy_ai_cuda_graph_estimate_layers"));
        api.graph_train = reinterpret_cast<CudaGraphTrainFn>(dlsym(api.library, "csy_ai_cuda_graph_train_step"));
        api.graph_accumulate = reinterpret_cast<CudaGraphAccumulateFn>(dlsym(api.library, "csy_ai_cuda_graph_accumulate"));
        api.graph_apply_accumulated = reinterpret_cast<CudaGraphApplyAccumulatedFn>(dlsym(api.library, "csy_ai_cuda_graph_apply_accumulated"));
        api.graph_accumulated_size = reinterpret_cast<CudaGraphAccumulatedSizeFn>(dlsym(api.library, "csy_ai_cuda_graph_accumulated_size"));
        api.graph_accumulated_export = reinterpret_cast<CudaGraphAccumulatedExportFn>(dlsym(api.library, "csy_ai_cuda_graph_accumulated_export"));
        api.graph_accumulated_import = reinterpret_cast<CudaGraphAccumulatedImportFn>(dlsym(api.library, "csy_ai_cuda_graph_accumulated_import"));
        api.graph_evaluate = reinterpret_cast<CudaGraphEvaluateFn>(dlsym(api.library, "csy_ai_cuda_graph_evaluate"));
        api.graph_destroy = reinterpret_cast<CudaGraphDestroyFn>(dlsym(api.library, "csy_ai_cuda_graph_destroy"));
        api.graph_info = reinterpret_cast<CudaGraphInfoFn>(dlsym(api.library, "csy_ai_cuda_graph_info"));
        api.graph_state_size = reinterpret_cast<CudaGraphStateSizeFn>(dlsym(api.library, "csy_ai_cuda_graph_state_size"));
        api.graph_export = reinterpret_cast<CudaGraphExportFn>(dlsym(api.library, "csy_ai_cuda_graph_export"));
        api.graph_import = reinterpret_cast<CudaGraphImportFn>(dlsym(api.library, "csy_ai_cuda_graph_import"));
        if (!api.create || !api.train || !api.evaluate || !api.destroy || !api.info ||
            !api.state_size || !api.export_state || !api.import_state || !api.graph_create ||
            !api.graph_train || !api.graph_accumulate || !api.graph_apply_accumulated ||
            !api.graph_accumulated_size || !api.graph_accumulated_export || !api.graph_accumulated_import ||
            !api.graph_evaluate || !api.graph_destroy || !api.graph_info ||
            !api.graph_state_size || !api.graph_export || !api.graph_import)
            api.error = "CUDA AI runtime plugin is missing persistent trainer entry points; run 'make cuda'";
    });
    return api;
}

struct CudaRuntimeTrainer {
    std::size_t batch = 0, input_width = 0, output_width = 0;
    void* context = nullptr;
    bool closed = false;
    std::mutex lock;
};

struct CudaRuntimeRegistry {
    std::mutex lock;
    long long next = 1;
    std::map<long long, std::shared_ptr<CudaRuntimeTrainer>> trainers;
    ~CudaRuntimeRegistry() {
        CudaRuntimeApi& api = cuda_runtime_api();
        if (!api.destroy) return;
        for (auto& entry : trainers) {
            auto& trainer = *entry.second;
            std::lock_guard<std::mutex> guard(trainer.lock);
            if (trainer.context && !trainer.closed) api.destroy(trainer.context);
            trainer.context = nullptr;
            trainer.closed = true;
        }
    }
};

CudaRuntimeRegistry& cuda_runtime_registry() {
    static CudaRuntimeRegistry registry;
    return registry;
}

std::shared_ptr<CudaRuntimeTrainer> find_cuda_runtime_trainer(const Value& value, const char* op) {
    if (value.type != Value::Int) throw std::runtime_error(std::string("ai::") + op + " expects a CUDA trainer handle");
    auto& registry = cuda_runtime_registry();
    std::lock_guard<std::mutex> guard(registry.lock);
    const auto it = registry.trainers.find(value.int_val);
    if (it == registry.trainers.end()) throw std::runtime_error(std::string("ai::") + op + " got an unknown CUDA trainer handle");
    return it->second;
}

struct RuntimeBatchView {
    const std::vector<double>* features = nullptr;
    const std::vector<double>* targets = nullptr;
    std::size_t rows = 0, feature_width = 0, target_width = 0;
};

RuntimeBatchView require_runtime_batch(const Value& batch, const CudaRuntimeTrainer& trainer, const char* op) {
    if (batch.type != Value::Dict || !batch.dict_val) throw std::runtime_error(std::string("ai::") + op + " expects a common batch dictionary");
    const auto rows = batch.dict_val->find("rows");
    const auto features = batch.dict_val->find("features");
    const auto targets = batch.dict_val->find("targets");
    if (rows == batch.dict_val->end() || rows->second.type != Value::Int || rows->second.int_val <= 0 ||
        features == batch.dict_val->end() || targets == batch.dict_val->end())
        throw std::runtime_error(std::string("ai::") + op + " expects batch fields features, targets, and positive rows");
    auto tensor_data = [&](const Value& tensor, const char* name, std::size_t& width) -> const std::vector<double>* {
        if (tensor.type != Value::Dict || !tensor.dict_val) throw std::runtime_error(std::string("ai::") + op + " batch " + name + " must be a tensor");
        const auto shape = tensor.dict_val->find("shape"), data = tensor.dict_val->find("data");
        const auto dtype = tensor.dict_val->find("dtype"), device = tensor.dict_val->find("device");
        if (shape == tensor.dict_val->end() || shape->second.type != Value::Vec || !shape->second.vec_val || shape->second.vec_val->size() != 2 ||
            data == tensor.dict_val->end() || data->second.type != Value::F64Array || !data->second.f64_array_val ||
            dtype == tensor.dict_val->end() || dtype->second.type != Value::Str || !dtype->second.str_val || *dtype->second.str_val != "f64" ||
            device == tensor.dict_val->end() || device->second.type != Value::Str || !device->second.str_val || *device->second.str_val != "cpu")
            throw std::runtime_error(std::string("ai::") + op + " accepts rank-2 CPU f64 tensors in the batch");
        const Value& n = (*shape->second.vec_val)[0];
        const Value& w = (*shape->second.vec_val)[1];
        if (n.type != Value::Int || w.type != Value::Int || n.int_val != rows->second.int_val || w.int_val <= 0 ||
            static_cast<unsigned long long>(n.int_val) * static_cast<unsigned long long>(w.int_val) != data->second.f64_array_val->size())
            throw std::runtime_error(std::string("ai::") + op + " batch tensor shape does not match its data");
        width = static_cast<std::size_t>(w.int_val);
        return data->second.f64_array_val.get();
    };
    RuntimeBatchView view;
    view.rows = static_cast<std::size_t>(rows->second.int_val);
    view.features = tensor_data(features->second, "features", view.feature_width);
    view.targets = tensor_data(targets->second, "targets", view.target_width);
    if (view.rows != trainer.batch || view.feature_width != trainer.input_width || view.target_width != trainer.output_width)
        throw std::runtime_error(std::string("ai::") + op + " batch shape does not match the compiled CUDA trainer");
    for (double value : *view.features) if (!std::isfinite(value))
        throw std::runtime_error(std::string("ai::") + op + " features must be finite");
    for (double value : *view.targets) if (!std::isfinite(value))
        throw std::runtime_error(std::string("ai::") + op + " targets must be finite");
    return view;
}

std::string executable_directory() {
    char path[4096];
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0) return {};
    path[length] = '\0';
    std::string result(path);
    const std::size_t slash = result.find_last_of('/');
    return slash == std::string::npos ? std::string{} : result.substr(0, slash);
}

std::string& cuda_load_note() {
    static std::string note;
    return note;
}

std::string cuda_unavailable_message(const std::string& subject) {
    std::string message = subject + " is unavailable";
    if (!cuda_load_note().empty()) message += " (found it but it failed to load: " + cuda_load_note() + ")";
    message += "; run 'make cuda'";
    const std::string plugin = user_cuda_plugin_path();
    if (!plugin.empty()) message += " to install it to " + plugin;
    return message + ", and ensure an NVIDIA CUDA runtime is installed";
}

void* load_cuda_library() {
    const bool debug = std::getenv("CSY_CUDA_DEBUG") != nullptr;
    std::vector<std::string> paths;
    if (const char* configured = std::getenv("CSY_AI_CUDA_LIBRARY")) {
        if (*configured) paths.emplace_back(configured);
    }
    if (const char* allow = std::getenv("CSY_ALLOW_CWD_LIBS")) {
        if (allow[0] == '1') paths.emplace_back("third_party/csy_ai_cuda/libcsy_ai_cuda.so");
    }
    const std::string user_plugin = user_cuda_plugin_path();
    if (!user_plugin.empty()) {
        if (is_trusted_user_library(user_plugin)) paths.push_back(user_plugin);
        else if (debug && ::access(user_plugin.c_str(), F_OK) == 0)
            std::cerr << "[csy][cuda-debug] ignoring '" << user_plugin
                      << "': it must be a regular file owned by you that others cannot write to\n";
    }
    const std::string exe_dir = executable_directory();
    if (!exe_dir.empty()) {
        paths.emplace_back(exe_dir + "/third_party/csy_ai_cuda/libcsy_ai_cuda.so");
        paths.emplace_back(exe_dir + "/../third_party/csy_ai_cuda/libcsy_ai_cuda.so");
    }
    cuda_load_note().clear();
    for (const std::string& path : paths) {
        if (void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
            if (debug) std::cerr << "[csy][cuda-debug] loaded '" << path << "'\n";
            return handle;
        }
        const char* reason = dlerror();
        if (debug) std::cerr << "[csy][cuda-debug] dlopen('" << path << "') failed: " << (reason ? reason : "unknown") << "\n";
        if (cuda_load_note().empty() && ::access(path.c_str(), F_OK) == 0)
            cuda_load_note() = path + ": " + (reason ? reason : "unknown error");
    }
    return nullptr;
}

template <Activation A>
inline double activate(double x) {
    if constexpr (A == Activation::Linear) return x;
    if constexpr (A == Activation::Relu) return x > 0.0 ? x : (x != x ? x : 0.0);
    if constexpr (A == Activation::Tanh) return std::tanh(x);
    return 1.0 / (1.0 + std::exp(-x));
}

template <Activation A>
inline double activation_derivative(double y) {
    if constexpr (A == Activation::Linear) return 1.0;
    if constexpr (A == Activation::Relu) return y > 0.0 ? 1.0 : 0.0;
    if constexpr (A == Activation::Tanh) return 1.0 - y * y;
    return y * (1.0 - y);
}

template <Activation A>
constexpr aik::Act act_of() {
    if constexpr (A == Activation::Linear) return aik::Act::Linear;
    if constexpr (A == Activation::Relu) return aik::Act::Relu;
    if constexpr (A == Activation::Tanh) return aik::Act::Tanh;
    return aik::Act::Sigmoid;
}

template <Activation A>
void dense_kernel(const std::vector<double>& input,
                  const std::vector<double>& weights,
                  const std::vector<double>& bias,
                  std::vector<double>& output,
                  std::size_t batch, std::size_t input_width,
                  std::size_t output_width) {
    double* output_data = output.data();
    const double* bias_data = bias.data();
    aik::gemm(batch, output_width, input_width,
              input.data(), static_cast<std::ptrdiff_t>(input_width), 1,
              weights.data(), static_cast<std::ptrdiff_t>(output_width), 1,
              output_data, static_cast<std::ptrdiff_t>(output_width), false, ai_threads());
    for (std::size_t row = 0; row < batch; ++row) {
        double* out_row = output_data + row * output_width;
        for (std::size_t j = 0; j < output_width; ++j) out_row[j] += bias_data[j];
    }
    aik::activate(act_of<A>(), output_data, batch * output_width);
}

template <Activation A>
void dense_backward_kernel(const std::vector<double>& input,
                           const std::vector<double>& weights,
                           const std::vector<double>& output,
                           const std::vector<double>& grad_output,
                           std::vector<double>& grad_weights,
                           std::vector<double>& grad_bias,
                           std::vector<double>& grad_input,
                           std::size_t batch, std::size_t input_width,
                           std::size_t output_width) {
    std::vector<double> delta(batch * output_width);
    for (std::size_t i = 0; i < delta.size(); ++i) {
        delta[i] = grad_output[i] * activation_derivative<A>(output[i]);
    }
    for (std::size_t row = 0; row < batch; ++row) {
        const double* delta_row = delta.data() + row * output_width;
        for (std::size_t j = 0; j < output_width; ++j) {
            grad_bias[j] += delta_row[j];
        }
    }
    const unsigned threads = ai_threads();
    aik::gemm(input_width, output_width, batch,
              input.data(), 1, static_cast<std::ptrdiff_t>(input_width),
              delta.data(), static_cast<std::ptrdiff_t>(output_width), 1,
              grad_weights.data(), static_cast<std::ptrdiff_t>(output_width), false, threads);
    aik::gemm(batch, input_width, output_width,
              delta.data(), static_cast<std::ptrdiff_t>(output_width), 1,
              weights.data(), 1, static_cast<std::ptrdiff_t>(output_width),
              grad_input.data(), static_cast<std::ptrdiff_t>(input_width), false, threads);
}

template <Activation A, bool ScalarOutput>
double mlp_train_kernel(const std::vector<double>& input,
                        const std::vector<double>& target,
                        std::vector<double>& w1,
                        std::vector<double>& b1,
                        std::vector<double>& w2,
                        std::vector<double>& b2,
                        std::size_t batch, std::size_t input_width,
                        std::size_t hidden_width, std::size_t output_width,
                        std::size_t epochs, double learning_rate, double* first_loss) {
    const std::size_t hidden_size = batch * hidden_width;
    const std::size_t output_size = batch * output_width;
    std::vector<double> hidden(hidden_size), output(output_size);
    std::vector<double> delta_hidden(hidden_size), delta_output(output_size);
    std::vector<double> grad_w1(w1.size()), grad_b1(b1.size());
    std::vector<double> grad_w2(w2.size()), grad_b2(b2.size());
    const double* __restrict__ input_data = input.data();
    const double* __restrict__ target_data = target.data();
    double* __restrict__ w1_data = w1.data();
    double* __restrict__ b1_data = b1.data();
    double* __restrict__ w2_data = w2.data();
    double* __restrict__ b2_data = b2.data();
    double* __restrict__ hidden_data = hidden.data();
    double* __restrict__ output_data = output.data();
    double* __restrict__ delta_hidden_data = delta_hidden.data();
    double* __restrict__ delta_output_data = delta_output.data();
    double* __restrict__ grad_w1_data = grad_w1.data();
    double* __restrict__ grad_b1_data = grad_b1.data();
    double* __restrict__ grad_w2_data = grad_w2.data();
    double* __restrict__ grad_b2_data = grad_b2.data();
    double final_loss = 0.0;

    const unsigned threads = ai_threads();
    constexpr aik::Act kind = act_of<A>();
    const std::ptrdiff_t in_w = static_cast<std::ptrdiff_t>(input_width);
    const std::ptrdiff_t hid_w = static_cast<std::ptrdiff_t>(hidden_width);
    const std::ptrdiff_t out_w = static_cast<std::ptrdiff_t>(output_width);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        aik::gemm(batch, hidden_width, input_width, input_data, in_w, 1,
                  w1_data, hid_w, 1, hidden_data, hid_w, false, threads);
        for (std::size_t row = 0; row < batch; ++row) {
            double* h_row = hidden_data + row * hidden_width;
            for (std::size_t j = 0; j < hidden_width; ++j) h_row[j] += b1_data[j];
        }
        aik::activate(kind, hidden_data, hidden_size);
        if constexpr (ScalarOutput) {
            for (std::size_t row = 0; row < batch; ++row) {
                output_data[row] = b2_data[0] +
                    aik::dot(hidden_data + row * hidden_width, w2_data, hidden_width);
            }
        } else {
            aik::gemm(batch, output_width, hidden_width, hidden_data, hid_w, 1,
                      w2_data, out_w, 1, output_data, out_w, false, threads);
            for (std::size_t row = 0; row < batch; ++row) {
                double* y_row = output_data + row * output_width;
                for (std::size_t k = 0; k < output_width; ++k) y_row[k] += b2_data[k];
            }
        }
        aik::activate(kind, output_data, output_size);

        final_loss = 0.0;
        for (std::size_t i = 0; i < output_size; ++i) {
            const double error = output_data[i] - target_data[i];
            final_loss += 0.5 * error * error;
            delta_output_data[i] = error * activation_derivative<A>(output_data[i]);
        }
        if (epoch == 0 && first_loss) *first_loss = final_loss / static_cast<double>(batch);

        if constexpr (ScalarOutput) {
            for (std::size_t row = 0; row < batch; ++row) {
                const double delta = delta_output_data[row];
                double* dh_row = delta_hidden_data + row * hidden_width;
                const double* h_row = hidden_data + row * hidden_width;
                for (std::size_t j = 0; j < hidden_width; ++j) {
                    dh_row[j] = (delta * w2_data[j]) * activation_derivative<A>(h_row[j]);
                }
            }
        } else {
            aik::gemm(batch, hidden_width, output_width, delta_output_data, out_w, 1,
                      w2_data, 1, out_w, delta_hidden_data, hid_w, false, threads);
            for (std::size_t i = 0; i < hidden_size; ++i) {
                delta_hidden_data[i] *= activation_derivative<A>(hidden_data[i]);
            }
        }

        aik::gemm(input_width, hidden_width, batch, input_data, 1, in_w,
                  delta_hidden_data, hid_w, 1, grad_w1_data, hid_w, false, threads);
        std::fill(grad_b1.begin(), grad_b1.end(), 0.0);
        std::fill(grad_b2.begin(), grad_b2.end(), 0.0);
        if constexpr (ScalarOutput) {
            std::fill(grad_w2.begin(), grad_w2.end(), 0.0);
            for (std::size_t row = 0; row < batch; ++row) {
                const double* h_row = hidden_data + row * hidden_width;
                const double* dh_row = delta_hidden_data + row * hidden_width;
                const double delta = delta_output_data[row];
                for (std::size_t j = 0; j < hidden_width; ++j) {
                    grad_b1_data[j] += dh_row[j];
                    grad_w2_data[j] += h_row[j] * delta;
                }
                grad_b2_data[0] += delta;
            }
        } else {
            aik::gemm(hidden_width, output_width, batch, hidden_data, 1, hid_w,
                      delta_output_data, out_w, 1, grad_w2_data, out_w, false, threads);
            for (std::size_t row = 0; row < batch; ++row) {
                const double* dh_row = delta_hidden_data + row * hidden_width;
                const double* dy_row = delta_output_data + row * output_width;
                for (std::size_t j = 0; j < hidden_width; ++j) grad_b1_data[j] += dh_row[j];
                for (std::size_t k = 0; k < output_width; ++k) grad_b2_data[k] += dy_row[k];
            }
        }
        for (std::size_t i = 0; i < w1.size(); ++i) w1_data[i] -= learning_rate * grad_w1_data[i];
        for (std::size_t i = 0; i < b1.size(); ++i) b1_data[i] -= learning_rate * grad_b1_data[i];
        for (std::size_t i = 0; i < w2.size(); ++i) w2_data[i] -= learning_rate * grad_w2_data[i];
        for (std::size_t i = 0; i < b2.size(); ++i) b2_data[i] -= learning_rate * grad_b2_data[i];
    }
    return final_loss / static_cast<double>(batch);
}

template <Activation A>
double dispatch_mlp_train(const std::vector<double>& input,
                          const std::vector<double>& target,
                          std::vector<double>& w1,
                          std::vector<double>& b1,
                          std::vector<double>& w2,
                          std::vector<double>& b2,
                          std::size_t batch, std::size_t input_width,
                          std::size_t hidden_width, std::size_t output_width,
                          std::size_t epochs, double learning_rate, double* first_loss) {
    if (output_width == 1) {
        return mlp_train_kernel<A, true>(input, target, w1, b1, w2, b2, batch,
            input_width, hidden_width, output_width, epochs, learning_rate, first_loss);
    }
    return mlp_train_kernel<A, false>(input, target, w1, b1, w2, b2, batch,
        input_width, hidden_width, output_width, epochs, learning_rate, first_loss);
}

}

void* ai_cuda_runtime_create(std::size_t batch, std::size_t inputs, std::size_t hidden,
                             std::size_t outputs, int hidden_activation,
                             int output_activation, int loss_kind,
                             const double* w1, const double* b1,
                             const double* w2, const double* b2,
                             std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.create) { error = api.error; return nullptr; }
    void* context = nullptr;
    char buffer[512] = {};
    const int status = api.create(batch, inputs, hidden, outputs, hidden_activation,
                                  output_activation, loss_kind, w1, b1, w2, b2,
                                  &context, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA context creation failed";
    return status == 0 ? context : nullptr;
}

int ai_cuda_runtime_train_step(void* context, const double* input, const double* target,
                               double learning_rate, double weight_decay,
                               double& loss, std::uint64_t& step, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.train) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.train(context, input, target, learning_rate, weight_decay,
                                 &loss, &step, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA update failed";
    return status;
}

int ai_cuda_runtime_evaluate(void* context, const double* input, const double* target,
                             double* predictions, double& loss, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.evaluate) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.evaluate(context, input, target, predictions, &loss, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA evaluation failed";
    return status;
}

void ai_cuda_runtime_destroy(void* context) noexcept {
    if (!context) return;
    CudaRuntimeApi& api = cuda_runtime_api();
    if (api.destroy) api.destroy(context);
}

std::size_t ai_cuda_runtime_state_size(void* context) {
    CudaRuntimeApi& api = cuda_runtime_api();
    return api.state_size ? api.state_size(context) : 0;
}

int ai_cuda_runtime_export(void* context, std::vector<double>& state,
                           std::uint64_t& steps, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.export_state || !api.state_size) { error = api.error; return 1; }
    state.resize(api.state_size(context));
    char buffer[512] = {};
    const int status = api.export_state(context, state.data(), state.size(), &steps, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA trainer state download failed";
    return status;
}

int ai_cuda_runtime_import(void* context, const std::vector<double>& state,
                           std::uint64_t steps, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.import_state || !api.state_size || api.state_size(context) != state.size()) {
        error = "CUDA trainer restore state shape mismatch"; return 1;
    }
    char buffer[512] = {};
    const int status = api.import_state(context, state.data(), state.size(), steps, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA trainer state upload failed";
    return status;
}

void* ai_cuda_graph_create(std::size_t batch, std::size_t inputs, const std::vector<CudaLayerDesc>& layers, int loss_kind,
                           const std::vector<const double*>& parameters, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_create) { error = api.error; return nullptr; }
    std::size_t expected = 0;
    for (const CudaLayerDesc& layer : layers) expected += layer.param_count;
    if (layers.empty() || parameters.size() != expected) {
        error = "CUDA graph shape is invalid";
        return nullptr;
    }
    void* context = nullptr;
    char buffer[512] = {};
    const int status = api.graph_create(batch, inputs, layers.size(), layers.data(), loss_kind,
        parameters.data(), &context, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph creation failed";
    return status == 0 ? context : nullptr;
}

int ai_cuda_graph_estimate(std::size_t batch, std::size_t inputs, const std::vector<CudaLayerDesc>& layers, int loss_kind,
                           CudaEstimate& result, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_estimate) { error = api.error.empty() ? "CUDA AI runtime plugin has no memory estimate entry point; run 'make cuda'" : api.error; return 1; }
    char buffer[512] = {};
    std::uint64_t values[4] = {};
    const int status = api.graph_estimate(batch, inputs, layers.size(), layers.data(), loss_kind, values, buffer, sizeof(buffer));
    if (status != 0) { error = buffer[0] ? buffer : "CUDA memory estimate failed"; return status; }
    result.device_bytes = values[0];
    result.parameter_bytes = values[1];
    result.free_bytes = values[2];
    result.total_bytes = values[3];
    return 0;
}

int ai_cuda_graph_train_step(void* context, const double* input, const double* target,
                             double learning_rate, double weight_decay, double max_grad_norm,
                             int optimizer_kind, double momentum,
                             double& loss, std::uint64_t& step, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_train) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.graph_train(context, input, target, learning_rate, weight_decay, max_grad_norm,
                                       optimizer_kind, momentum,
                                       &loss, &step, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph update failed";
    return status;
}

int ai_cuda_graph_accumulate(void* context, const double* input, const double* target,
                             double& loss, std::uint64_t& microbatches, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_accumulate) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.graph_accumulate(context, input, target, &loss, &microbatches, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph accumulation failed";
    return status;
}

int ai_cuda_graph_apply_accumulated(void* context, double learning_rate, double weight_decay,
                                   double max_grad_norm, int optimizer_kind, double momentum,
                                   double& loss, std::uint64_t& step,
                                   std::uint64_t& microbatches, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_apply_accumulated) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.graph_apply_accumulated(context, learning_rate, weight_decay, max_grad_norm,
        optimizer_kind, momentum,
        &loss, &step, &microbatches, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph accumulated update failed";
    return status;
}

int ai_cuda_graph_accumulated_export(void* context, std::vector<double>& gradients,
                                    std::uint64_t& microbatches, double& loss, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_accumulated_size || !api.graph_accumulated_export) { error = api.error; return 1; }
    gradients.resize(api.graph_accumulated_size(context));
    char buffer[512] = {};
    const int status = api.graph_accumulated_export(context, gradients.data(), gradients.size(),
        &microbatches, &loss, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph accumulated-state export failed";
    return status;
}

int ai_cuda_graph_accumulated_import(void* context, const std::vector<double>& gradients,
                                    std::uint64_t microbatches, double loss, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_accumulated_size || !api.graph_accumulated_import ||
        gradients.size() != api.graph_accumulated_size(context)) {
        error = "CUDA graph accumulated-state restore shape mismatch";
        return 1;
    }
    char buffer[512] = {};
    const int status = api.graph_accumulated_import(context, gradients.data(), gradients.size(),
        microbatches, loss, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph accumulated-state import failed";
    return status;
}

int ai_cuda_graph_evaluate(void* context, const double* input, const double* target,
                           double* predictions, double& loss, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_evaluate) { error = api.error; return 1; }
    char buffer[512] = {};
    const int status = api.graph_evaluate(context, input, target, predictions, &loss, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph evaluation failed";
    return status;
}

int ai_cuda_graph_info(void* context, std::string& device, std::uint64_t& device_bytes,
                       std::uint64_t& steps, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_info) { error = api.error; return 1; }
    char name[128] = {};
    const int status = api.graph_info(context, name, sizeof(name), &device_bytes, &steps);
    if (status != 0) { error = "CUDA graph metadata could not be read"; return status; }
    device = name;
    return 0;
}

void ai_cuda_graph_destroy(void* context) noexcept {
    if (!context) return;
    CudaRuntimeApi& api = cuda_runtime_api();
    if (api.graph_destroy) api.graph_destroy(context);
}

int ai_cuda_graph_export(void* context, std::vector<double>& state,
                         std::uint64_t& steps, int& optimizer_kind, double& momentum, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_export || !api.graph_state_size) { error = api.error; return 1; }
    state.resize(api.graph_state_size(context));
    char buffer[512] = {};
    const int status = api.graph_export(context, state.data(), state.size(), &steps,
                                        &optimizer_kind, &momentum, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph state download failed";
    return status;
}

int ai_cuda_graph_import(void* context, const std::vector<double>& state,
                         std::uint64_t steps, int optimizer_kind, double momentum, std::string& error) {
    CudaRuntimeApi& api = cuda_runtime_api();
    if (!api.graph_import || !api.graph_state_size || api.graph_state_size(context) != state.size()) {
        error = "CUDA graph restore state shape mismatch";
        return 1;
    }
    char buffer[512] = {};
    const int status = api.graph_import(context, state.data(), state.size(), steps,
                                        optimizer_kind, momentum, buffer, sizeof(buffer));
    if (status != 0) error = buffer[0] ? buffer : "CUDA graph state upload failed";
    return status;
}

void register_ai_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();
    register_ai_tensor_builtins(vm);
    register_ai_data_builtins(vm);
    register_ai_ml_builtins(vm);
    register_ai_layer_builtins(vm);

    builtins["ai_matmul"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "matmul";
        if (args.size() != 5) {
            throw std::runtime_error(
                "ai::matmul expects (a, b, rows, inner, cols); matrices use row-major f64_array buffers");
        }
        const auto& a = require_f64(args, 0, op, "a");
        const auto& b = require_f64(args, 1, op, "b");
        const std::size_t rows = require_dim(args, 2, op, "rows", true);
        const std::size_t inner = require_dim(args, 3, op, "inner");
        const std::size_t cols = require_dim(args, 4, op, "cols");
        const std::size_t a_size = checked_product(rows, inner, op);
        const std::size_t b_size = checked_product(inner, cols, op);
        const std::size_t c_size = checked_product(rows, cols, op);
        require_size(a, a_size, op, "a");
        require_size(b, b_size, op, "b");

        Value result = Value::make_f64_array(c_size);
        matmul_kernel(a.data(), b.data(), result.f64_array_val->data(), rows, inner, cols);
        return result;
    };

    builtins["ai_dense"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "dense";
        if (args.size() != 7 || args[6].type != Value::Str) {
            throw std::runtime_error(
                "ai::dense expects (input, weights, bias, batch, input_width, output_width, activation)");
        }
        const auto& input = require_f64(args, 0, op, "input");
        const auto& weights = require_f64(args, 1, op, "weights");
        const auto& bias = require_f64(args, 2, op, "bias");
        const std::size_t batch = require_dim(args, 3, op, "batch", true);
        const std::size_t input_width = require_dim(args, 4, op, "input_width");
        const std::size_t output_width = require_dim(args, 5, op, "output_width");
        const std::string& activation = *args[6].str_val;
        Activation kind;
        if (activation == "linear") kind = Activation::Linear;
        else if (activation == "relu") kind = Activation::Relu;
        else if (activation == "sigmoid") kind = Activation::Sigmoid;
        else if (activation == "tanh") kind = Activation::Tanh;
        else {
            throw std::runtime_error(
                "ai::dense activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");
        }
        const std::size_t input_size = checked_product(batch, input_width, op);
        const std::size_t weight_size = checked_product(input_width, output_width, op);
        const std::size_t output_size = checked_product(batch, output_width, op);
        require_size(input, input_size, op, "input");
        require_size(weights, weight_size, op, "weights");
        require_size(bias, output_width, op, "bias");

        Value result = Value::make_f64_array(output_size);
        auto& output = *result.f64_array_val;
        switch (kind) {
            case Activation::Linear:
                dense_kernel<Activation::Linear>(input, weights, bias, output,
                                                 batch, input_width, output_width);
                break;
            case Activation::Relu:
                dense_kernel<Activation::Relu>(input, weights, bias, output,
                                               batch, input_width, output_width);
                break;
            case Activation::Sigmoid:
                dense_kernel<Activation::Sigmoid>(input, weights, bias, output,
                                                  batch, input_width, output_width);
                break;
            case Activation::Tanh:
                dense_kernel<Activation::Tanh>(input, weights, bias, output,
                                               batch, input_width, output_width);
                break;
        }
        return result;
    };

    builtins["ai_dense_backward"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "dense_backward";
        if (args.size() != 8 || args[7].type != Value::Str) {
            throw std::runtime_error(
                "ai::dense_backward expects (input, weights, output, grad_output, batch, input_width, output_width, activation)");
        }
        const auto& input = require_f64(args, 0, op, "input");
        const auto& weights = require_f64(args, 1, op, "weights");
        const auto& output = require_f64(args, 2, op, "output");
        const auto& grad_output = require_f64(args, 3, op, "grad_output");
        const std::size_t batch = require_dim(args, 4, op, "batch", true);
        const std::size_t input_width = require_dim(args, 5, op, "input_width");
        const std::size_t output_width = require_dim(args, 6, op, "output_width");
        const std::string& activation = *args[7].str_val;
        Activation kind;
        if (activation == "linear") kind = Activation::Linear;
        else if (activation == "relu") kind = Activation::Relu;
        else if (activation == "sigmoid") kind = Activation::Sigmoid;
        else if (activation == "tanh") kind = Activation::Tanh;
        else {
            throw std::runtime_error(
                "ai::dense_backward activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");
        }
        const std::size_t input_size = checked_product(batch, input_width, op);
        const std::size_t output_size = checked_product(batch, output_width, op);
        const std::size_t weight_size = checked_product(input_width, output_width, op);
        require_size(input, input_size, op, "input");
        require_size(weights, weight_size, op, "weights");
        require_size(output, output_size, op, "output");
        require_size(grad_output, output_size, op, "grad_output");

        Value grad_weights = Value::make_f64_array(weight_size);
        Value grad_bias = Value::make_f64_array(output_width);
        Value grad_input = Value::make_f64_array(input_size);
        switch (kind) {
            case Activation::Linear:
                dense_backward_kernel<Activation::Linear>(input, weights, output, grad_output,
                    *grad_weights.f64_array_val, *grad_bias.f64_array_val,
                    *grad_input.f64_array_val, batch, input_width, output_width);
                break;
            case Activation::Relu:
                dense_backward_kernel<Activation::Relu>(input, weights, output, grad_output,
                    *grad_weights.f64_array_val, *grad_bias.f64_array_val,
                    *grad_input.f64_array_val, batch, input_width, output_width);
                break;
            case Activation::Sigmoid:
                dense_backward_kernel<Activation::Sigmoid>(input, weights, output, grad_output,
                    *grad_weights.f64_array_val, *grad_bias.f64_array_val,
                    *grad_input.f64_array_val, batch, input_width, output_width);
                break;
            case Activation::Tanh:
                dense_backward_kernel<Activation::Tanh>(input, weights, output, grad_output,
                    *grad_weights.f64_array_val, *grad_bias.f64_array_val,
                    *grad_input.f64_array_val, batch, input_width, output_width);
                break;
        }
        std::vector<Value> result;
        result.reserve(3);
        result.push_back(std::move(grad_weights));
        result.push_back(std::move(grad_bias));
        result.push_back(std::move(grad_input));
        return Value::make_vec(std::move(result));
    };

    builtins["ai_sgd_step"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "sgd_step";
        if (args.size() != 3 || (args[2].type != Value::Float && args[2].type != Value::Int)) {
            throw std::runtime_error("ai::sgd_step expects (parameters, gradients, learning_rate)");
        }
        const auto& gradients = require_f64(args, 1, op, "gradients");
        if (args[0].type != Value::F64Array || !args[0].f64_array_val) {
            throw std::runtime_error("ai::sgd_step expects parameters to be a f64_array");
        }
        auto& parameters = *args[0].f64_array_val;
        require_size(gradients, parameters.size(), op, "gradients");
        const double learning_rate = args[2].type == Value::Int
            ? static_cast<double>(args[2].int_val) : args[2].float_val;
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            parameters[i] -= learning_rate * gradients[i];
        }
        return Value::make_none();
    };

    builtins["ai_mlp_train"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "mlp_train";
        if ((args.size() != 13 && args.size() != 14) || args[12].type != Value::Str ||
            (args[11].type != Value::Float && args[11].type != Value::Int) ||
            (args.size() == 14 && args[13].type != Value::Str)) {
            throw std::runtime_error(
                "ai::mlp_train expects (input, target, W1, b1, W2, b2, batch, input_width, hidden_width, output_width, epochs, learning_rate, activation[, reduction])");
        }
        bool mean_reduction = false;
        if (args.size() == 14) {
            const std::string& reduction = *args[13].str_val;
            if (reduction == "mean") mean_reduction = true;
            else if (reduction != "sum") throw std::runtime_error("ai::mlp_train reduction must be 'sum' or 'mean'");
        }
        const auto& input = require_f64(args, 0, op, "input");
        const auto& target = require_f64(args, 1, op, "target");
        if (args[2].type != Value::F64Array || !args[2].f64_array_val ||
            args[3].type != Value::F64Array || !args[3].f64_array_val ||
            args[4].type != Value::F64Array || !args[4].f64_array_val ||
            args[5].type != Value::F64Array || !args[5].f64_array_val) {
            throw std::runtime_error("ai::mlp_train expects W1, b1, W2, and b2 to be f64_array buffers");
        }
        auto& w1 = *args[2].f64_array_val;
        auto& b1 = *args[3].f64_array_val;
        auto& w2 = *args[4].f64_array_val;
        auto& b2 = *args[5].f64_array_val;
        const Rc<std::vector<double>>& w1_ref = args[2].f64_array_val;
        const Rc<std::vector<double>>& b1_ref = args[3].f64_array_val;
        const Rc<std::vector<double>>& w2_ref = args[4].f64_array_val;
        const Rc<std::vector<double>>& b2_ref = args[5].f64_array_val;
        if (w1_ref == b1_ref || w1_ref == w2_ref || w1_ref == b2_ref ||
            b1_ref == w2_ref || b1_ref == b2_ref || w2_ref == b2_ref ||
            w1_ref == args[0].f64_array_val || w1_ref == args[1].f64_array_val ||
            b1_ref == args[0].f64_array_val || b1_ref == args[1].f64_array_val ||
            w2_ref == args[0].f64_array_val || w2_ref == args[1].f64_array_val ||
            b2_ref == args[0].f64_array_val || b2_ref == args[1].f64_array_val) {
            throw std::runtime_error(
                "ai::mlp_train expects inputs, targets, and each parameter buffer to have independent storage");
        }
        const std::size_t batch = require_dim(args, 6, op, "batch");
        const std::size_t input_width = require_dim(args, 7, op, "input_width");
        const std::size_t hidden_width = require_dim(args, 8, op, "hidden_width");
        const std::size_t output_width = require_dim(args, 9, op, "output_width");
        const std::size_t epochs = require_dim(args, 10, op, "epochs");
        double learning_rate = args[11].type == Value::Int
            ? static_cast<double>(args[11].int_val) : args[11].float_val;
        const double requested_learning_rate = learning_rate;
        if (mean_reduction) learning_rate /= static_cast<double>(batch);
        const std::string& activation = *args[12].str_val;
        Activation kind;
        if (activation == "linear") kind = Activation::Linear;
        else if (activation == "relu") kind = Activation::Relu;
        else if (activation == "sigmoid") kind = Activation::Sigmoid;
        else if (activation == "tanh") kind = Activation::Tanh;
        else {
            throw std::runtime_error(
                "ai::mlp_train activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");
        }
        const std::size_t input_size = checked_product(batch, input_width, op);
        checked_product(batch, hidden_width, op);
        const std::size_t target_size = checked_product(batch, output_width, op);
        const std::size_t w1_size = checked_product(input_width, hidden_width, op);
        const std::size_t w2_size = checked_product(hidden_width, output_width, op);
        require_size(input, input_size, op, "input");
        require_size(target, target_size, op, "target");
        require_size(w1, w1_size, op, "W1");
        require_size(b1, hidden_width, op, "b1");
        require_size(w2, w2_size, op, "W2");
        require_size(b2, output_width, op, "b2");

        double loss = 0.0;
        double first_loss = 0.0;
        switch (kind) {
            case Activation::Linear:
                loss = dispatch_mlp_train<Activation::Linear>(input, target, w1, b1, w2, b2,
                    batch, input_width, hidden_width, output_width, epochs, learning_rate, &first_loss);
                break;
            case Activation::Relu:
                loss = dispatch_mlp_train<Activation::Relu>(input, target, w1, b1, w2, b2,
                    batch, input_width, hidden_width, output_width, epochs, learning_rate, &first_loss);
                break;
            case Activation::Sigmoid:
                loss = dispatch_mlp_train<Activation::Sigmoid>(input, target, w1, b1, w2, b2,
                    batch, input_width, hidden_width, output_width, epochs, learning_rate, &first_loss);
                break;
            case Activation::Tanh:
                loss = dispatch_mlp_train<Activation::Tanh>(input, target, w1, b1, w2, b2,
                    batch, input_width, hidden_width, output_width, epochs, learning_rate, &first_loss);
                break;
        }
        if (epochs >= 2 && (!std::isfinite(loss) || loss > first_loss)) {
            std::cerr << "[csy] warning: ai::mlp_train finished with a loss of " << loss << ", which is not lower than the starting loss of "
                      << first_loss << ". Gradients are summed over the " << batch << " rows of the batch, so a learning rate of "
                      << requested_learning_rate << " may be too large; try " << requested_learning_rate / static_cast<double>(batch)
                      << " or pass \"mean\" as the last argument.\n";
        }
        return Value::make_float(loss);
    };

    builtins["ai_mlp_train_gpu"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "mlp_train_gpu";
        if (args.size() != 13 || args[12].type != Value::Str) {
            throw std::runtime_error(
                "ai::mlp_train_gpu expects (input, target, W1, b1, W2, b2, batch, input_width, hidden_width, output_width, epochs, learning_rate, activation)");
        }
        const auto& input = require_f64(args, 0, op, "input");
        const auto& target = require_f64(args, 1, op, "target");
        for (std::size_t i = 2; i <= 5; ++i) {
            if (args[i].type != Value::F64Array || !args[i].f64_array_val) {
                throw std::runtime_error("ai::mlp_train_gpu expects W1, b1, W2, and b2 to be f64_array buffers");
            }
        }
        auto& w1 = *args[2].f64_array_val;
        auto& b1 = *args[3].f64_array_val;
        auto& w2 = *args[4].f64_array_val;
        auto& b2 = *args[5].f64_array_val;
        const Rc<std::vector<double>>& wr1 = args[2].f64_array_val;
        const Rc<std::vector<double>>& br1 = args[3].f64_array_val;
        const Rc<std::vector<double>>& wr2 = args[4].f64_array_val;
        const Rc<std::vector<double>>& br2 = args[5].f64_array_val;
        if (wr1 == br1 || wr1 == wr2 || wr1 == br2 || br1 == wr2 || br1 == br2 || wr2 == br2 ||
            wr1 == args[0].f64_array_val || wr1 == args[1].f64_array_val ||
            br1 == args[0].f64_array_val || br1 == args[1].f64_array_val ||
            wr2 == args[0].f64_array_val || wr2 == args[1].f64_array_val ||
            br2 == args[0].f64_array_val || br2 == args[1].f64_array_val) {
            throw std::runtime_error("ai::mlp_train_gpu expects inputs, targets, and each parameter buffer to have independent storage");
        }
        const std::size_t batch = require_dim(args, 6, op, "batch");
        const std::size_t input_width = require_dim(args, 7, op, "input_width");
        const std::size_t hidden_width = require_dim(args, 8, op, "hidden_width");
        const std::size_t output_width = require_dim(args, 9, op, "output_width");
        const std::size_t epochs = require_dim(args, 10, op, "epochs");
        const double learning_rate = args[11].type == Value::Int
            ? static_cast<double>(args[11].int_val) : args[11].float_val;
        const std::string& activation = *args[12].str_val;
        int activation_id;
        if (activation == "linear") activation_id = 0;
        else if (activation == "relu") activation_id = 1;
        else if (activation == "sigmoid") activation_id = 2;
        else if (activation == "tanh") activation_id = 3;
        else throw std::runtime_error("ai::mlp_train_gpu activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");

        const std::size_t cublas_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (batch > cublas_limit || input_width > cublas_limit ||
            hidden_width > cublas_limit || output_width > cublas_limit) {
            throw std::runtime_error("ai::mlp_train_gpu dimensions exceed the cuBLAS integer limit");
        }

        require_size(input, checked_product(batch, input_width, op), op, "input");
        require_size(target, checked_product(batch, output_width, op), op, "target");
        require_size(w1, checked_product(input_width, hidden_width, op), op, "W1");
        require_size(b1, hidden_width, op, "b1");
        require_size(w2, checked_product(hidden_width, output_width, op), op, "W2");
        require_size(b2, output_width, op, "b2");

        static void* cuda_handle = load_cuda_library();
        if (!cuda_handle) {
            throw std::runtime_error(cuda_unavailable_message("ai::mlp_train_gpu CUDA backend"));
        }
        auto train = reinterpret_cast<CudaTrainFn>(dlsym(cuda_handle, "csy_ai_cuda_mlp_train"));
        if (!train) throw std::runtime_error("ai::mlp_train_gpu CUDA plugin is missing csy_ai_cuda_mlp_train");
        double loss = 0.0;
        char error[512] = {};
        const int status = train(input.data(), target.data(), w1.data(), b1.data(), w2.data(), b2.data(),
            batch, input_width, hidden_width, output_width, epochs, learning_rate,
            activation_id, &loss, error, sizeof(error));
        if (status != 0) {
            throw std::runtime_error(std::string("ai::mlp_train_gpu failed: ") +
                                     (error[0] ? error : "CUDA backend returned an unspecified error"));
        }
        return Value::make_float(loss);
    };

    builtins["ai_gpu_mlp_new"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "gpu_mlp_new";
        if (args.size() != 9 || args[8].type != Value::Str || !args[8].str_val)
            throw std::runtime_error("ai::gpu_mlp_new expects (batch, input_width, hidden_width, output_width, W1, b1, W2, b2, activation)");
        const std::size_t batch = require_dim(args, 0, op, "batch");
        const std::size_t inputs = require_dim(args, 1, op, "input_width");
        const std::size_t hidden = require_dim(args, 2, op, "hidden_width");
        const std::size_t outputs = require_dim(args, 3, op, "output_width");
        const auto& w1 = require_f64(args, 4, op, "W1");
        const auto& b1 = require_f64(args, 5, op, "b1");
        const auto& w2 = require_f64(args, 6, op, "W2");
        const auto& b2 = require_f64(args, 7, op, "b2");
        if (args[4].f64_array_val == args[5].f64_array_val || args[4].f64_array_val == args[6].f64_array_val ||
            args[4].f64_array_val == args[7].f64_array_val || args[5].f64_array_val == args[6].f64_array_val ||
            args[5].f64_array_val == args[7].f64_array_val || args[6].f64_array_val == args[7].f64_array_val)
            throw std::runtime_error("ai::gpu_mlp_new expects each parameter buffer to have independent storage");
        require_size(w1, checked_product(inputs, hidden, op), op, "W1");
        require_size(b1, hidden, op, "b1");
        require_size(w2, checked_product(hidden, outputs, op), op, "W2");
        require_size(b2, outputs, op, "b2");
        for (const auto* values : {&w1, &b1, &w2, &b2}) for (double value : *values)
            if (!std::isfinite(value)) throw std::runtime_error("ai::gpu_mlp_new parameters must be finite");
        const std::size_t cublas_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (batch > cublas_limit || inputs > cublas_limit || hidden > cublas_limit || outputs > cublas_limit)
            throw std::runtime_error("ai::gpu_mlp_new dimensions exceed the cuBLAS integer limit");
        (void)checked_product(batch, inputs, op);
        (void)checked_product(batch, hidden, op);
        (void)checked_product(batch, outputs, op);
        int activation = -1;
        const auto& name = *args[8].str_val;
        if (name == "linear") activation = 0;
        else if (name == "relu") activation = 1;
        else if (name == "sigmoid") activation = 2;
        else if (name == "tanh") activation = 3;
        else throw std::runtime_error("ai::gpu_mlp_new activation must be 'linear', 'relu', 'sigmoid', or 'tanh'");
        CudaRuntimeApi& api = cuda_runtime_api();
        if (!api.create) throw std::runtime_error(api.error);
        auto trainer = std::make_shared<CudaRuntimeTrainer>();
        trainer->batch = batch; trainer->input_width = inputs; trainer->output_width = outputs;
        char error[512] = {};
        const int status = api.create(batch, inputs, hidden, outputs, activation, activation, 0,
                                      w1.data(), b1.data(), w2.data(), b2.data(),
                                      &trainer->context, error, sizeof(error));
        if (status != 0) throw std::runtime_error(std::string("ai::gpu_mlp_new failed: ") + (error[0] ? error : "CUDA context creation failed"));
        auto& registry = cuda_runtime_registry();
        std::lock_guard<std::mutex> guard(registry.lock);
        if (registry.next == std::numeric_limits<long long>::max()) {
            api.destroy(trainer->context);
            throw std::runtime_error("ai::gpu_mlp_new handle space is exhausted");
        }
        const long long id = registry.next++;
        registry.trainers.emplace(id, std::move(trainer));
        return Value::make_int(id);
    };

    builtins["ai_gpu_mlp_train_step"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "gpu_mlp_train_step";
        if (args.size() < 3 || args.size() > 4) throw std::runtime_error("ai::gpu_mlp_train_step expects (trainer, batch, learning_rate[, weight_decay])");
        auto trainer = find_cuda_runtime_trainer(args[0], op);
        const RuntimeBatchView batch = require_runtime_batch(args[1], *trainer, op);
        const double rate = args[2].type == Value::Int ? static_cast<double>(args[2].int_val) :
            (args[2].type == Value::Float ? args[2].float_val : std::numeric_limits<double>::quiet_NaN());
        if (!std::isfinite(rate) || rate <= 0.0) throw std::runtime_error("ai::gpu_mlp_train_step learning_rate must be finite and positive");
        const double decay = args.size() == 4 ?
            (args[3].type == Value::Int ? static_cast<double>(args[3].int_val) :
             (args[3].type == Value::Float ? args[3].float_val : std::numeric_limits<double>::quiet_NaN())) : 0.0;
        if (!std::isfinite(decay) || decay < 0.0) throw std::runtime_error("ai::gpu_mlp_train_step weight_decay must be finite and non-negative");
        CudaRuntimeApi& api = cuda_runtime_api();
        if (!api.train) throw std::runtime_error(api.error);
        double loss = 0.0; std::uint64_t step = 0; char error[512] = {};
        std::lock_guard<std::mutex> guard(trainer->lock);
        if (trainer->closed || !trainer->context) throw std::runtime_error("ai::gpu_mlp_train_step CUDA trainer has been closed");
        const int status = api.train(trainer->context, batch.features->data(), batch.targets->data(), rate, decay,
                                     &loss, &step, error, sizeof(error));
        if (status != 0) throw std::runtime_error(std::string("ai::gpu_mlp_train_step failed: ") + (error[0] ? error : "CUDA update failed"));
        DictMap result;
        result["loss"] = Value::make_float(loss);
        result["step"] = Value::make_int(static_cast<long long>(step));
        result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_gpu_mlp_evaluate"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "gpu_mlp_evaluate";
        if (args.size() != 2) throw std::runtime_error("ai::gpu_mlp_evaluate expects (trainer, batch)");
        auto trainer = find_cuda_runtime_trainer(args[0], op);
        const RuntimeBatchView batch = require_runtime_batch(args[1], *trainer, op);
        CudaRuntimeApi& api = cuda_runtime_api();
        if (!api.evaluate) throw std::runtime_error(api.error);
        Value predictions = Value::make_f64_array(batch.rows * batch.target_width);
        double loss = 0.0; char error[512] = {};
        std::lock_guard<std::mutex> guard(trainer->lock);
        if (trainer->closed || !trainer->context) throw std::runtime_error("ai::gpu_mlp_evaluate CUDA trainer has been closed");
        const int status = api.evaluate(trainer->context, batch.features->data(), batch.targets->data(),
            predictions.f64_array_val->data(), &loss, error, sizeof(error));
        if (status != 0) throw std::runtime_error(std::string("ai::gpu_mlp_evaluate failed: ") + (error[0] ? error : "CUDA evaluation failed"));
        if (!std::isfinite(loss)) throw std::runtime_error("ai::gpu_mlp_evaluate produced a non-finite loss");
        for (double value : *predictions.f64_array_val) if (!std::isfinite(value))
            throw std::runtime_error("ai::gpu_mlp_evaluate produced a non-finite prediction");
        DictMap metrics;
        metrics["mse"] = Value::make_float(2.0 * loss / static_cast<double>(batch.target_width));
        DictMap result;
        result["loss"] = Value::make_float(loss);
        result["predictions"] = std::move(predictions);
        result["rows"] = Value::make_int(static_cast<long long>(batch.rows));
        result["metrics"] = Value::make_dict(std::move(metrics));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_gpu_mlp_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "gpu_mlp_info";
        if (args.size() != 1) throw std::runtime_error("ai::gpu_mlp_info expects a trainer handle");
        auto trainer = find_cuda_runtime_trainer(args[0], op);
        CudaRuntimeApi& api = cuda_runtime_api();
        if (!api.info) throw std::runtime_error(api.error);
        char device_name[128] = {};
        std::uint64_t bytes = 0, steps = 0;
        std::lock_guard<std::mutex> guard(trainer->lock);
        if (trainer->closed || !trainer->context) throw std::runtime_error("ai::gpu_mlp_info CUDA trainer has been closed");
        if (api.info(trainer->context, device_name, sizeof(device_name), &bytes, &steps) != 0)
            throw std::runtime_error("ai::gpu_mlp_info could not read CUDA trainer metadata");
        if (bytes > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) ||
            steps > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()))
            throw std::runtime_error("ai::gpu_mlp_info metadata exceeds the CSy integer range");
        DictMap result;
        result["device"] = Value::make_str(device_name);
        result["backend"] = Value::make_str("cuda");
        result["device_bytes"] = Value::make_int(static_cast<long long>(bytes));
        result["step"] = Value::make_int(static_cast<long long>(steps));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_gpu_mlp_close"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "gpu_mlp_close";
        if (args.size() != 1) throw std::runtime_error("ai::gpu_mlp_close expects a trainer handle");
        if (args[0].type != Value::Int) throw std::runtime_error("ai::gpu_mlp_close expects a CUDA trainer handle");
        auto& registry = cuda_runtime_registry();
        std::shared_ptr<CudaRuntimeTrainer> trainer;
        {
            std::lock_guard<std::mutex> guard(registry.lock);
            const auto it = registry.trainers.find(args[0].int_val);
            if (it == registry.trainers.end()) throw std::runtime_error("ai::gpu_mlp_close got an unknown CUDA trainer handle");
            trainer = std::move(it->second);
            registry.trainers.erase(it);
        }
        CudaRuntimeApi& api = cuda_runtime_api();
        std::lock_guard<std::mutex> guard(trainer->lock);
        if (trainer->context && !trainer->closed) api.destroy(trainer->context);
        trainer->context = nullptr;
        trainer->closed = true;
        return Value::make_none();
    };
    register_ai_graph_builtins(vm);
    register_ai_lm_builtins(vm);
    register_ai_interop_builtins(vm);
    register_ai_media_builtins(vm);
    register_llm_builtins(vm);
}

}
