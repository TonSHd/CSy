#pragma once

#include "ai_graph.hpp"
#include "value.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace csy {

struct ModelEntry {
    aig::ModelSpec spec;
    std::vector<Value> params;
    std::vector<std::size_t> shape;
    std::vector<double> state;
};

std::shared_ptr<ModelEntry> ai_find_model(const std::vector<Value>& args, std::size_t index, const char* op);
long long ai_register_model(std::shared_ptr<ModelEntry> entry);

struct WeightsRef {
    aig::ModelSpec spec;
    std::vector<Value> params;
    std::vector<std::size_t> shape;
    std::vector<double> state;
    long long handle = 0;
    bool trainer = false;
};

WeightsRef ai_weights_of(const std::vector<Value>& args, std::size_t index, const char* op, bool sync = true);
void ai_weights_updated(const WeightsRef& ref, const char* op);

}
