#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace csy {
namespace llm {

struct Config {
    std::size_t hidden = 0;
    std::size_t intermediate = 0;
    std::size_t layers = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t vocab = 0;
    float eps = 1e-6f;
    std::size_t lin_key_heads = 0;
    std::size_t lin_value_heads = 0;
    std::size_t lin_key_dim = 0;
    std::size_t lin_value_dim = 0;
    std::size_t conv_kernel = 4;
    std::vector<bool> full_attention;
    double rope_theta = 10000.0;
    double partial_rotary = 1.0;
    bool tie_embeddings = false;
    std::size_t max_context = 32768;

    std::size_t rope_dim() const { return static_cast<std::size_t>(static_cast<double>(head_dim) * partial_rotary); }
    std::size_t key_dim() const { return lin_key_heads * lin_key_dim; }
    std::size_t value_dim() const { return lin_value_heads * lin_value_dim; }
    std::size_t conv_dim() const { return key_dim() * 2 + value_dim(); }
};

Config load_config(const std::string& dir);
Config parse_config(const std::string& text);

std::string read_text_file(const std::string& path);

}
}
