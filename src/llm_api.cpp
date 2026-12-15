#include "ai_ops.hpp"
#include "llm_gpu.hpp"
#include "llm_model.hpp"
#include "llm_qfile.hpp"
#include "llm_tokenizer.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <map>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace csy {

namespace {

struct LlmEntry {
    std::unique_ptr<llm::Engine> engine;
    llm::Tokenizer tokenizer;
    std::vector<long long> stop_ids;
    long long prompt_tokens = 0;
    long long new_tokens = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    double load_ms = 0;
};

struct LlmRegistry {
    std::mutex mutex;
    std::map<long long, std::shared_ptr<LlmEntry>> entries;
    long long next_id = 1;
};

LlmRegistry& llm_registry() {
    static LlmRegistry r;
    return r;
}

std::shared_ptr<LlmEntry> llm_get(const std::vector<Value>& args, std::size_t index, const char* op) {
    if (index >= args.size() || args[index].type != Value::Int) {
        throw std::runtime_error(std::string("ai::") + op + " expects a model handle from ai::llm_load");
    }
    LlmRegistry& r = llm_registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    auto it = r.entries.find(args[index].int_val);
    if (it == r.entries.end()) throw std::runtime_error(std::string("ai::") + op + " got a model handle that is not loaded");
    return it->second;
}

std::string llm_string(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    if (index >= args.size() || args[index].type != Value::Str) {
        throw std::runtime_error(std::string("ai::") + op + " expects " + what + " to be a string");
    }
    return *args[index].str_val;
}

std::vector<long long> llm_ids(const std::vector<Value>& args, std::size_t index, const char* op) {
    std::vector<long long> ids;
    if (index < args.size() && args[index].type == Value::I64Array && args[index].i64_array_val) {
        ids = *args[index].i64_array_val;
    } else if (index < args.size() && args[index].type == Value::Vec && args[index].vec_val) {
        for (const Value& v : *args[index].vec_val) {
            if (v.type != Value::Int) throw std::runtime_error(std::string("ai::") + op + " expects token ids to be integers");
            ids.push_back(v.int_val);
        }
    } else {
        throw std::runtime_error(std::string("ai::") + op + " expects token ids as an i64_array or a vec of integers");
    }
    return ids;
}

double option_number(const Value& opts, const char* key, double fallback) {
    if (opts.type != Value::Dict) return fallback;
    auto it = opts.dict_val->find(key);
    if (it == opts.dict_val->end()) return fallback;
    if (it->second.type == Value::Int) return static_cast<double>(it->second.int_val);
    if (it->second.type == Value::Float) return it->second.float_val;
    throw std::runtime_error(std::string("option ") + key + " must be a number");
}

std::uint64_t option_count(const Value& opts, const char* key, std::uint64_t fallback) {
    if (opts.type != Value::Dict) return fallback;
    const auto it = opts.dict_val->find(key);
    if (it == opts.dict_val->end()) return fallback;
    const Value& value = it->second;
    if (value.type == Value::Int && value.int_val >= 0) return static_cast<std::uint64_t>(value.int_val);
    if (value.type == Value::Float && value.float_val >= 0.0 &&
        value.float_val < std::ldexp(1.0, 64) && std::trunc(value.float_val) == value.float_val)
        return static_cast<std::uint64_t>(value.float_val);
    throw std::runtime_error(std::string("option ") + key + " must be a non-negative whole number in range");
}

std::size_t option_context(const Value& opts, std::size_t fallback) {
    const auto count = option_count(opts, "context", fallback);
    if (!count || count > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("option context must be a positive whole number in range");
    return static_cast<std::size_t>(count);
}

int option_bits(const Value& opts) {
    const auto bits = option_count(opts, "bits", 8);
    if (bits != 4 && bits != 8 && bits != 16) throw std::runtime_error("the bits option must be 4, 8 or 16");
    return static_cast<int>(bits);
}

bool option_bool(const Value& opts, const char* key, bool fallback) {
    if (opts.type != Value::Dict) return fallback;
    auto it = opts.dict_val->find(key);
    if (it == opts.dict_val->end()) return fallback;
    if (it->second.type == Value::Bool) return it->second.bool_val;
    throw std::runtime_error(std::string("ai::llm_generate option ") + key + " must be true or false");
}

std::size_t complete_utf8_prefix(const std::string& s) {
    std::size_t end = s.size();
    std::size_t back = 0;
    while (back < 3 && back < end && (static_cast<unsigned char>(s[end - 1 - back]) & 0xC0) == 0x80) ++back;
    if (back >= end) return end;
    const unsigned char lead = static_cast<unsigned char>(s[end - 1 - back]);
    std::size_t need = 1;
    if (lead >= 0xF0) need = 4;
    else if (lead >= 0xE0) need = 3;
    else if (lead >= 0xC0) need = 2;
    if (need > back + 1) return end - 1 - back;
    return end;
}

double elapsed_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

}

void register_llm_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_llm_load"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() < 1 || args.size() > 2) throw std::runtime_error("ai::llm_load expects (directory, options)");
        const std::string dir = llm_string(args, 0, "llm_load", "directory");
        const Value none;
        const Value& opts = args.size() == 2 ? args[1] : none;
        if (args.size() == 2 && opts.type != Value::Dict && opts.type != Value::None) {
            throw std::runtime_error("ai::llm_load expects options to be a dict");
        }
        const bool packed = llm::QuantFile::looks_like(dir);
        if (!packed && std::filesystem::is_regular_file(dir)) {
            throw std::runtime_error(dir + " is a file but not a quantized model; pass a model folder or a file made by ai::llm_quantize");
        }
        std::string device = packed ? "gpu" : "cpu";
        if (opts.type == Value::Dict) {
            auto it = opts.dict_val->find("device");
            if (it != opts.dict_val->end()) {
                if (it->second.type != Value::Str) throw std::runtime_error("ai::llm_load option device must be a string");
                device = *it->second.str_val;
            }
        }
        if (device != "cpu" && device != "gpu" && device != "emulate") {
            throw std::runtime_error("ai::llm_load option device must be \"cpu\", \"gpu\" or \"emulate\"");
        }
        if (packed && device == "cpu") {
            throw std::runtime_error("a quantized model file runs on the GPU; use {\"device\": \"gpu\"}");
        }
        const auto load_start = std::chrono::steady_clock::now();
        auto entry = std::make_shared<LlmEntry>();
        std::string tokenizer_text;
        if (device == "cpu") {
            auto cpu = std::make_unique<llm::Model>();
            cpu->load(dir);
            cpu->limit_context(option_context(opts, cpu->context_capacity()));
            entry->engine = std::move(cpu);
        } else {
            llm::GpuOptions go;
            go.device = device;
            go.bits = option_bits(opts);
            if (packed) {
                llm::QuantFile file;
                file.open(dir);
                if (opts.type == Value::Dict && opts.dict_val->find("bits") != opts.dict_val->end() && go.bits != file.bits()) {
                    throw std::runtime_error("the quantized file holds " + std::to_string(file.bits()) +
                                             "-bit weights, which differs from the bits option");
                }
                go.bits = file.bits();
                tokenizer_text = file.blob("tokenizer.json");
            }
            go.context = option_context(opts, go.context);
            entry->engine = llm::make_gpu_engine(dir, go);
        }
        if (packed) entry->tokenizer.load_text(tokenizer_text);
        else entry->tokenizer.load(dir);
        entry->load_ms = elapsed_ms(load_start);
        for (const char* name : {"<|im_end|>", "<|endoftext|>"}) {
            const long long id = entry->tokenizer.token_id(name);
            if (id >= 0) entry->stop_ids.push_back(id);
        }
        LlmRegistry& r = llm_registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        const long long id = r.next_id++;
        r.entries[id] = entry;
        return Value::make_int(id);
    };

    builtins["ai_llm_load_embedded"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() > 1) throw std::runtime_error("ai::llm_load_embedded expects (options)");
        const Value none;
        const Value& opts = args.size() == 1 ? args[0] : none;
        if (args.size() == 1 && opts.type != Value::Dict && opts.type != Value::None) {
            throw std::runtime_error("ai::llm_load_embedded expects options to be a dict");
        }
        std::size_t offset = 0;
        std::size_t length = 0;
        if (!llm::find_embedded_model(offset, length)) {
            throw std::runtime_error("this program has no embedded model; build it with --exe --embed-model <file>");
        }
        std::string device = "gpu";
        if (opts.type == Value::Dict) {
            auto it = opts.dict_val->find("device");
            if (it != opts.dict_val->end()) {
                if (it->second.type != Value::Str) throw std::runtime_error("ai::llm_load_embedded option device must be a string");
                device = *it->second.str_val;
            }
        }
        if (device != "gpu" && device != "emulate") {
            throw std::runtime_error("an embedded model runs on the GPU; use {\"device\": \"gpu\"}");
        }
        const auto load_start = std::chrono::steady_clock::now();
        auto file = std::make_shared<llm::QuantFile>();
        file->open("/proc/self/exe", offset, length);
        llm::GpuOptions go;
        go.device = device;
        go.bits = file->bits();
        go.context = option_context(opts, go.context);
        auto entry = std::make_shared<LlmEntry>();
        entry->tokenizer.load_text(file->blob("tokenizer.json"));
        entry->engine = llm::make_gpu_engine_from_file(file, go);
        entry->load_ms = elapsed_ms(load_start);
        for (const char* name : {"<|im_end|>", "<|endoftext|>"}) {
            const long long id = entry->tokenizer.token_id(name);
            if (id >= 0) entry->stop_ids.push_back(id);
        }
        LlmRegistry& r = llm_registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        const long long id = r.next_id++;
        r.entries[id] = entry;
        return Value::make_int(id);
    };

    builtins["ai_llm_quantize"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3) throw std::runtime_error("ai::llm_quantize expects (directory, output_file, options)");
        const std::string dir = llm_string(args, 0, "llm_quantize", "directory");
        const std::string out = llm_string(args, 1, "llm_quantize", "output_file");
        const Value none;
        const Value& opts = args.size() == 3 ? args[2] : none;
        if (args.size() == 3 && opts.type != Value::Dict && opts.type != Value::None) {
            throw std::runtime_error("ai::llm_quantize expects options to be a dict");
        }
        const int bits = option_bits(opts);
        const bool progress = opts.type == Value::Dict && opts.dict_val->find("progress") != opts.dict_val->end()
                                  ? option_bool(opts, "progress", true)
                                  : true;
        const std::size_t bytes = llm::export_quantized(dir, out, bits, progress);
        return Value::make_int(static_cast<long long>(bytes));
    };

    builtins["ai_llm_release"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1 || args[0].type != Value::Int) throw std::runtime_error("ai::llm_release expects (model)");
        LlmRegistry& r = llm_registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        r.entries.erase(args[0].int_val);
        return Value::make_none();
    };

    builtins["ai_llm_encode"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::llm_encode expects (model, text)");
        auto entry = llm_get(args, 0, "llm_encode");
        const std::string text = llm_string(args, 1, "llm_encode", "text");
        const std::vector<long long> ids = entry->tokenizer.encode(text, true);
        Value out = Value::make_i64_array(ids.size());
        *out.i64_array_val = ids;
        return out;
    };

    builtins["ai_llm_decode"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::llm_decode expects (model, ids)");
        auto entry = llm_get(args, 0, "llm_decode");
        return Value::make_str(entry->tokenizer.decode(llm_ids(args, 1, "llm_decode")));
    };

    builtins["ai_llm_chat_prompt"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 4) throw std::runtime_error("ai::llm_chat_prompt expects (model, system, user, thinking)");
        llm_get(args, 0, "llm_chat_prompt");
        std::string system;
        if (args[1].type == Value::Str) system = *args[1].str_val;
        else if (args[1].type != Value::None) throw std::runtime_error("ai::llm_chat_prompt expects system to be a string or none");
        const std::string user = llm_string(args, 2, "llm_chat_prompt", "user");
        if (args[3].type != Value::Bool) throw std::runtime_error("ai::llm_chat_prompt expects thinking to be true or false");
        std::string prompt;
        if (!system.empty()) prompt += "<|im_start|>system\n" + system + "<|im_end|>\n";
        prompt += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
        prompt += args[3].bool_val ? "<think>\n" : "<think>\n\n</think>\n\n";
        return Value::make_str(prompt);
    };

    builtins["ai_llm_reset"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::llm_reset expects (model)");
        llm_get(args, 0, "llm_reset")->engine->reset();
        return Value::make_none();
    };

    builtins["ai_llm_logits"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw std::runtime_error("ai::llm_logits expects (model, ids)");
        auto entry = llm_get(args, 0, "llm_logits");
        const std::vector<long long> ids = llm_ids(args, 1, "llm_logits");
        if (ids.empty()) throw std::runtime_error("ai::llm_logits needs at least one token id");
        const std::vector<float>* logits = &entry->engine->feed(ids);
        Value out = Value::make_f64_array(logits->size());
        std::vector<double>& dst = *out.f64_array_val;
        for (std::size_t i = 0; i < logits->size(); ++i) dst[i] = static_cast<double>((*logits)[i]);
        return out;
    };

    builtins["ai_llm_generate"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() < 3 || args.size() > 4) {
            throw std::runtime_error("ai::llm_generate expects (model, prompt, max_new_tokens, options)");
        }
        auto entry = llm_get(args, 0, "llm_generate");
        const std::string prompt = llm_string(args, 1, "llm_generate", "prompt");
        if (args[2].type != Value::Int || args[2].int_val < 1) {
            throw std::runtime_error("ai::llm_generate expects max_new_tokens to be a positive integer");
        }
        const long long max_new = args[2].int_val;
        const Value none;
        const Value& opts = args.size() == 4 ? args[3] : none;
        if (args.size() == 4 && opts.type != Value::Dict && opts.type != Value::None) {
            throw std::runtime_error("ai::llm_generate expects options to be a dict");
        }
        llm::SamplerOptions so;
        so.temperature = option_number(opts, "temperature", 0.0);
        so.top_k = std::min<std::uint64_t>(option_count(opts, "top_k", 0), entry->tokenizer.vocab_size());
        so.top_p = option_number(opts, "top_p", 1.0);
        so.seed = option_count(opts, "seed", 0);
        const bool stream = option_bool(opts, "stream", false);
        if (!std::isfinite(so.temperature) || !std::isfinite(so.top_p) ||
            so.temperature < 0 || so.top_p <= 0 || so.top_p > 1) {
            throw std::runtime_error("ai::llm_generate needs temperature >= 0 and top_p in (0, 1]");
        }

        std::vector<long long> ids = entry->tokenizer.encode(prompt, true);
        if (ids.empty()) throw std::runtime_error("ai::llm_generate got an empty prompt");
        const size_t context_limit = entry->engine->context_capacity();
        if (ids.size() > context_limit) {
            throw std::runtime_error("ai::llm_generate: the prompt is " + std::to_string(ids.size()) +
                                     " tokens but the model was loaded with a context of " +
                                     std::to_string(context_limit) + "; shorten the prompt or raise the context option");
        }

        entry->engine->reset();
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<float>* logits = &entry->engine->feed(ids);
        entry->prefill_ms = elapsed_ms(t0);
        entry->prompt_tokens = static_cast<long long>(ids.size());

        llm::Sampler sampler(so);
        const std::size_t limit = entry->tokenizer.vocab_size();
        std::vector<long long> generated;
        std::string pending_utf8;
        const auto t1 = std::chrono::steady_clock::now();
        for (long long n = 0; n < max_new; ++n) {
            const long long next = sampler.pick(*logits, limit);
            bool stop = false;
            for (long long s : entry->stop_ids) {
                if (s == next) stop = true;
            }
            if (stop) break;
            generated.push_back(next);
            if (stream) {
                entry->tokenizer.append_decoded_bytes(next, pending_utf8);
                const std::size_t upto = complete_utf8_prefix(pending_utf8);
                if (upto) {
                    const std::string chunk = llm::sanitize_utf8(pending_utf8.substr(0, upto));
                    std::fwrite(chunk.data(), 1, chunk.size(), stdout);
                    std::fflush(stdout);
                    pending_utf8.erase(0, upto);
                }
            }
            if (n + 1 == max_new) break;
            if (ids.size() + generated.size() >= context_limit) break;
            logits = &entry->engine->step(next, true);
        }
        entry->decode_ms = elapsed_ms(t1);
        entry->new_tokens = static_cast<long long>(generated.size());
        if (stream) {
            if (!pending_utf8.empty()) {
                const std::string chunk = llm::sanitize_utf8(pending_utf8);
                std::fwrite(chunk.data(), 1, chunk.size(), stdout);
            }
            std::fflush(stdout);
        }
        return Value::make_str(entry->tokenizer.decode(generated));
    };

    builtins["ai_llm_stats"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw std::runtime_error("ai::llm_stats expects (model)");
        auto entry = llm_get(args, 0, "llm_stats");
        DictMap m;
        m["prompt_tokens"] = Value::make_int(entry->prompt_tokens);
        m["new_tokens"] = Value::make_int(entry->new_tokens);
        m["prefill_ms"] = Value::make_float(entry->prefill_ms);
        m["decode_ms"] = Value::make_float(entry->decode_ms);
        const double tps = entry->decode_ms > 0 ? static_cast<double>(entry->new_tokens) * 1000.0 / entry->decode_ms : 0.0;
        m["tokens_per_second"] = Value::make_float(tps);
        m["weight_bytes"] = Value::make_int(static_cast<long long>(entry->engine->parameter_bytes()));
        m["vocab_size"] = Value::make_int(static_cast<long long>(entry->tokenizer.vocab_size()));
        m["device"] = Value::make_str(entry->engine->describe());
        m["load_ms"] = Value::make_float(entry->load_ms);
        return Value::make_dict(std::move(m));
    };
}

}
