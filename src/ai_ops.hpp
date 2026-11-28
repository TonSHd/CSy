#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace csy {

class VM;
void register_ai_builtins(VM& vm);

void set_ai_run_threads(unsigned threads);
unsigned ai_run_threads();
void register_ai_graph_builtins(VM& vm);
void register_ai_layer_builtins(VM& vm);
void register_ai_ml_builtins(VM& vm);
void register_llm_builtins(VM& vm);
void register_ai_lm_builtins(VM& vm);
void register_ai_interop_builtins(VM& vm);
void register_ai_media_builtins(VM& vm);


void* ai_cuda_runtime_create(std::size_t batch, std::size_t inputs, std::size_t hidden,
                             std::size_t outputs, int hidden_activation,
                             int output_activation, int loss_kind,
                             const double* w1, const double* b1,
                             const double* w2, const double* b2,
                             std::string& error);
int ai_cuda_runtime_train_step(void* context, const double* input, const double* target,
                               double learning_rate, double weight_decay,
                               double& loss, std::uint64_t& step, std::string& error);
int ai_cuda_runtime_evaluate(void* context, const double* input, const double* target,
                             double* predictions, double& loss, std::string& error);
void ai_cuda_runtime_destroy(void* context) noexcept;
std::size_t ai_cuda_runtime_state_size(void* context);
int ai_cuda_runtime_export(void* context, std::vector<double>& state,
                           std::uint64_t& steps, std::string& error);
int ai_cuda_runtime_import(void* context, const std::vector<double>& state,
                           std::uint64_t steps, std::string& error);

struct CudaLayerDesc {
    int kind = 0;
    int activation = 0;
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t tap = 0;
    std::size_t geo[12] = {};
    double real[4] = {};
    std::size_t param_count = 0;
    std::size_t param_sizes[8] = {};
    std::size_t nested = 0;
};

struct CudaEstimate {
    std::uint64_t device_bytes = 0;
    std::uint64_t parameter_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint64_t total_bytes = 0;
};

int ai_cuda_graph_estimate(std::size_t batch, std::size_t inputs, const std::vector<CudaLayerDesc>& layers, int loss_kind,
                           CudaEstimate& result, std::string& error);
void* ai_cuda_graph_create(std::size_t batch, std::size_t inputs, const std::vector<CudaLayerDesc>& layers, int loss_kind,
                           const std::vector<const double*>& parameters, std::string& error);
int ai_cuda_graph_train_step(void* context, const double* input, const double* target,
                             double learning_rate, double weight_decay, double max_grad_norm,
                             int optimizer_kind, double momentum,
                             double& loss, std::uint64_t& step, std::string& error);
int ai_cuda_graph_accumulate(void* context, const double* input, const double* target,
                             double& loss, std::uint64_t& microbatches, std::string& error);
int ai_cuda_graph_apply_accumulated(void* context, double learning_rate, double weight_decay,
                                    double max_grad_norm, int optimizer_kind, double momentum,
                                    double& loss, std::uint64_t& step,
                                    std::uint64_t& microbatches, std::string& error);
int ai_cuda_graph_accumulated_export(void* context, std::vector<double>& gradients,
                                     std::uint64_t& microbatches, double& loss, std::string& error);
int ai_cuda_graph_accumulated_import(void* context, const std::vector<double>& gradients,
                                     std::uint64_t microbatches, double loss, std::string& error);
int ai_cuda_graph_evaluate(void* context, const double* input, const double* target,
                           double* predictions, double& loss, std::string& error);
int ai_cuda_graph_info(void* context, std::string& device, std::uint64_t& device_bytes,
                       std::uint64_t& steps, std::string& error);
void ai_cuda_graph_destroy(void* context) noexcept;
int ai_cuda_graph_export(void* context, std::vector<double>& state,
                         std::uint64_t& steps, int& optimizer_kind, double& momentum, std::string& error);
int ai_cuda_graph_import(void* context, const std::vector<double>& state,
                         std::uint64_t steps, int optimizer_kind, double momentum, std::string& error);

}
