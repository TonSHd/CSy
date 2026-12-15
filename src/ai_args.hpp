#pragma once

#include "value.hpp"
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {

inline const std::vector<double>& require_f64(const std::vector<Value>& args,
                                       std::size_t index,
                                       const char* operation,
                                       const char* parameter) {
    if (index >= args.size() || args[index].type != Value::F64Array ||
        !args[index].f64_array_val) {
        std::string got = index < args.size() ? args[index].type_name() : std::string("nothing");
        throw std::runtime_error(std::string("ai::") + operation + " expects " +
                                 parameter + " to be a f64_array, got " + got);
    }
    return *args[index].f64_array_val;
}

inline std::size_t require_dim(const std::vector<Value>& args, std::size_t index,
                        const char* operation, const char* name,
                        bool allow_zero = false) {
    if (index >= args.size() || args[index].type != Value::Int ||
        args[index].int_val < (allow_zero ? 0 : 1)) {
        std::string got = index < args.size() ? args[index].type_name() : std::string("nothing");
        if (index < args.size() && args[index].type == Value::Int) got = std::to_string(args[index].int_val);
        throw std::runtime_error(std::string("ai::") + operation + " expects " +
                                 name + " to be a " +
                                 (allow_zero ? "non-negative" : "positive") + " integer, got " + got);
    }
    return static_cast<std::size_t>(args[index].int_val);
}

inline std::size_t checked_product(std::size_t a, std::size_t b, const char* operation) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("ai::") + operation + " shape is too large");
    }
    const std::size_t product = a * b;
    if (product > std::vector<double>().max_size()) {
        throw std::runtime_error(std::string("ai::") + operation + " shape is too large");
    }
    return product;
}

inline void require_size(const std::vector<double>& values, std::size_t expected,
                  const char* operation, const char* parameter) {
    if (values.size() != expected) {
        throw std::runtime_error(std::string("ai::") + operation + " shape mismatch: " +
                                 parameter + " has " + std::to_string(values.size()) +
                                 " values, expected " + std::to_string(expected));
    }
}

inline double require_number(const std::vector<Value>& args, std::size_t index,
                             const char* operation, const char* name) {
    if (index < args.size()) {
        if (args[index].type == Value::Float) return args[index].float_val;
        if (args[index].type == Value::Int) return static_cast<double>(args[index].int_val);
    }
    std::string got = index < args.size() ? args[index].type_name() : std::string("nothing");
    throw std::runtime_error(std::string("ai::") + operation + " expects " + name + " to be a number, got " + got);
}

}
