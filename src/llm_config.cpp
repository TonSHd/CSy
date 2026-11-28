#include "llm_config.hpp"
#include "json.hpp"
#include "value.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace csy {
namespace llm {

namespace {

const Value* member(const Value& dict, const char* key) {
    if (dict.type != Value::Dict) return nullptr;
    auto it = dict.dict_val->find(key);
    return it == dict.dict_val->end() ? nullptr : &it->second;
}

bool number_of(const Value* v, double& out) {
    if (!v) return false;
    if (v->type == Value::Int) {
        out = static_cast<double>(v->int_val);
        return true;
    }
    if (v->type == Value::Float) {
        out = v->float_val;
        return true;
    }
    return false;
}

std::size_t need_size(const Value& root, const char* key) {
    double d = 0;
    if (!number_of(member(root, key), d) || d < 1 || d != static_cast<double>(static_cast<long long>(d))) {
        throw std::runtime_error(std::string("config.json is missing a positive whole number for ") + key);
    }
    return static_cast<std::size_t>(d);
}

std::size_t size_or(const Value& root, const char* key, std::size_t fallback) {
    double d = 0;
    if (!number_of(member(root, key), d)) return fallback;
    if (d < 1 || d != static_cast<double>(static_cast<long long>(d))) {
        throw std::runtime_error(std::string("config.json has a bad number for ") + key);
    }
    return static_cast<std::size_t>(d);
}

}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not read " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

Config load_config(const std::string& dir) {
    const std::string path = (std::filesystem::path(dir) / "config.json").string();
    return parse_config(read_text_file(path));
}

Config parse_config(const std::string& text) {
    Value whole = json::parse(text);
    if (whole.type != Value::Dict) throw std::runtime_error("config.json is not an object");
    const Value* nested = member(whole, "text_config");
    const Value& root = (nested && nested->type == Value::Dict) ? *nested : whole;

    Config c;
    c.hidden = need_size(root, "hidden_size");
    c.intermediate = need_size(root, "intermediate_size");
    c.layers = need_size(root, "num_hidden_layers");
    c.heads = need_size(root, "num_attention_heads");
    c.kv_heads = size_or(root, "num_key_value_heads", c.heads);
    c.head_dim = size_or(root, "head_dim", c.hidden / c.heads);
    c.vocab = need_size(root, "vocab_size");
    double d = 0;
    if (number_of(member(root, "rms_norm_eps"), d)) c.eps = static_cast<float>(d);
    c.lin_key_heads = size_or(root, "linear_num_key_heads", 16);
    c.lin_value_heads = size_or(root, "linear_num_value_heads", 32);
    c.lin_key_dim = size_or(root, "linear_key_head_dim", 128);
    c.lin_value_dim = size_or(root, "linear_value_head_dim", 128);
    c.conv_kernel = size_or(root, "linear_conv_kernel_dim", 4);

    const Value* tie = member(root, "tie_word_embeddings");
    if (!tie) tie = member(whole, "tie_word_embeddings");
    c.tie_embeddings = tie && tie->type == Value::Bool && tie->bool_val;

    const Value* rope = member(root, "rope_parameters");
    if (rope && rope->type == Value::Dict) {
        if (number_of(member(*rope, "rope_theta"), d)) c.rope_theta = d;
        if (number_of(member(*rope, "partial_rotary_factor"), d)) c.partial_rotary = d;
        else c.partial_rotary = 0.25;
    } else {
        if (number_of(member(root, "rope_theta"), d)) c.rope_theta = d;
        if (number_of(member(root, "partial_rotary_factor"), d)) c.partial_rotary = d;
        else c.partial_rotary = 0.25;
    }
    if (number_of(member(root, "partial_rotary_factor"), d)) c.partial_rotary = d;

    const Value* types = member(root, "layer_types");
    c.full_attention.assign(c.layers, false);
    if (types && types->type == Value::Vec) {
        if (types->vec_val->size() != c.layers) throw std::runtime_error("config.json layer_types does not match num_hidden_layers");
        for (std::size_t i = 0; i < c.layers; ++i) {
            const Value& t = (*types->vec_val)[i];
            if (t.type != Value::Str) throw std::runtime_error("config.json layer_types has a non-string entry");
            if (*t.str_val == "full_attention") c.full_attention[i] = true;
            else if (*t.str_val != "linear_attention") throw std::runtime_error("config.json layer_types has an unknown entry: " + *t.str_val);
        }
    } else {
        const std::size_t interval = size_or(root, "full_attention_interval", 4);
        for (std::size_t i = 0; i < c.layers; ++i) c.full_attention[i] = ((i + 1) % interval) == 0;
    }

    const Value* act = member(root, "hidden_act");
    if (act && act->type == Value::Str && *act->str_val != "silu") {
        throw std::runtime_error("config.json hidden_act is " + *act->str_val + ", only silu is supported");
    }

    if (c.heads % c.kv_heads != 0) throw std::runtime_error("config.json num_attention_heads is not a multiple of num_key_value_heads");
    if (c.lin_value_heads % c.lin_key_heads != 0) throw std::runtime_error("config.json linear value heads are not a multiple of key heads");
    if (c.rope_dim() == 0 || c.rope_dim() > c.head_dim || (c.rope_dim() % 2) != 0) {
        throw std::runtime_error("config.json gives a rotary size that does not fit the head size");
    }
    return c;
}

}
}
