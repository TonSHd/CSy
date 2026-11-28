#include "ai_args.hpp"
#include "ai_graph_model.hpp"
#include "ai_ops.hpp"
#include "ai_tensor.hpp"
#include "json.hpp"
#include "llm_config.hpp"
#include "llm_quant.hpp"
#include "llm_tensors.hpp"
#include "llm_tokenizer.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace {

namespace fs = std::filesystem;
using aig::KernelKind;
using aig::LayerSpec;

constexpr std::size_t kMaxPackCells = 400000000;

[[noreturn]] void fail(const std::string& op, const std::string& message) {
    throw std::runtime_error("ai::" + op + " " + message);
}

std::string type_of(const std::vector<Value>& args, std::size_t index) {
    return index < args.size() ? args[index].type_name() : std::string("nothing");
}

bool read_ids(const Value& value, std::vector<long long>& out) {
    out.clear();
    if (value.type == Value::I64Array && value.i64_array_val) {
        out = *value.i64_array_val;
        return true;
    }
    if (value.type == Value::F64Array && value.f64_array_val) {
        for (const double v : *value.f64_array_val) {
            if (!(v == std::floor(v)) || !std::isfinite(v)) return false;
            out.push_back(static_cast<long long>(v));
        }
        return true;
    }
    if (value.type == Value::Vec && value.vec_val) {
        for (const Value& v : *value.vec_val) {
            if (v.type != Value::Int) return false;
            out.push_back(v.int_val);
        }
        return true;
    }
    return false;
}

std::vector<long long> require_ids(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    std::vector<long long> ids;
    if (index >= args.size() || !read_ids(args[index], ids)) {
        fail(op, std::string("expects ") + what + " to be an i64_array, a f64_array of whole numbers, or a vec of integers, got " +
                     type_of(args, index));
    }
    return ids;
}

Value tensor_of(std::vector<double> values, std::size_t rows, std::size_t cols) {
    Value data = Value::make_f64_array(0);
    *data.f64_array_val = std::move(values);
    return ai_make_tensor(std::move(data), {rows, cols});
}

const Value& dict_get(const Value& dict, const char* key, const char* op, const char* what) {
    if (dict.type != Value::Dict || !dict.dict_val) fail(op, std::string("expects ") + what + " from ai::lm_pack");
    const auto it = dict.dict_val->find(key);
    if (it == dict.dict_val->end()) fail(op, std::string("expects ") + what + " from ai::lm_pack");
    return it->second;
}

struct Pack {
    const std::vector<double>* inputs = nullptr;
    const std::vector<double>* targets = nullptr;
    std::size_t rows = 0;
    std::size_t seq = 0;
};

Pack require_pack(const std::vector<Value>& args, std::size_t index, const char* op) {
    if (index >= args.size()) fail(op, "expects a packed dataset from ai::lm_pack");
    const Value& pack = args[index];
    const Value& rows = dict_get(pack, "rows", op, "a packed dataset");
    const Value& seq = dict_get(pack, "seq_len", op, "a packed dataset");
    const Value& inputs = dict_get(pack, "inputs", op, "a packed dataset");
    const Value& targets = dict_get(pack, "targets", op, "a packed dataset");
    if (rows.type != Value::Int || seq.type != Value::Int || rows.int_val <= 0 || seq.int_val <= 0) {
        fail(op, "expects a packed dataset from ai::lm_pack");
    }
    Pack out;
    out.rows = static_cast<std::size_t>(rows.int_val);
    out.seq = static_cast<std::size_t>(seq.int_val);
    for (const Value* tensor : {&inputs, &targets}) {
        if (tensor->type != Value::Dict || !tensor->dict_val) fail(op, "expects a packed dataset from ai::lm_pack");
        const auto data = tensor->dict_val->find("data");
        if (data == tensor->dict_val->end() || data->second.type != Value::F64Array || !data->second.f64_array_val ||
            data->second.f64_array_val->size() != out.rows * out.seq) {
            fail(op, "expects a packed dataset from ai::lm_pack");
        }
        (tensor == &inputs ? out.inputs : out.targets) = data->second.f64_array_val.get();
    }
    return out;
}

Value make_lm_batch(const Pack& pack, const std::vector<long long>& indices) {
    const std::size_t rows = indices.size();
    std::vector<double> x(rows * pack.seq, 0.0);
    std::vector<double> y(rows * pack.seq, -1.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const long long at = indices[r];
        if (at < 0 || static_cast<std::size_t>(at) >= pack.rows) continue;
        std::copy(pack.inputs->begin() + static_cast<std::ptrdiff_t>(at) * static_cast<std::ptrdiff_t>(pack.seq),
                  pack.inputs->begin() + (static_cast<std::ptrdiff_t>(at) + 1) * static_cast<std::ptrdiff_t>(pack.seq),
                  x.begin() + static_cast<std::ptrdiff_t>(r * pack.seq));
        std::copy(pack.targets->begin() + static_cast<std::ptrdiff_t>(at) * static_cast<std::ptrdiff_t>(pack.seq),
                  pack.targets->begin() + (static_cast<std::ptrdiff_t>(at) + 1) * static_cast<std::ptrdiff_t>(pack.seq),
                  y.begin() + static_cast<std::ptrdiff_t>(r * pack.seq));
    }
    DictMap batch;
    batch["features"] = tensor_of(std::move(x), rows, pack.seq);
    batch["targets"] = tensor_of(std::move(y), rows, pack.seq);
    batch["rows"] = Value::make_int(static_cast<long long>(rows));
    return Value::make_dict(std::move(batch));
}

struct TokenizerEntry {
    llm::Tokenizer tokenizer;
};

struct TokenizerRegistry {
    std::mutex lock;
    long long next = 1;
    std::map<long long, std::shared_ptr<TokenizerEntry>> entries;
};

TokenizerRegistry& tokenizers() {
    static TokenizerRegistry instance;
    return instance;
}

std::shared_ptr<TokenizerEntry> find_tokenizer(const std::vector<Value>& args, std::size_t index, const char* op) {
    if (index >= args.size() || args[index].type != Value::Int) {
        fail(op, "expects a tokenizer from ai::tokenizer_load, got " + type_of(args, index));
    }
    TokenizerRegistry& reg = tokenizers();
    std::lock_guard<std::mutex> guard(reg.lock);
    const auto it = reg.entries.find(args[index].int_val);
    if (it == reg.entries.end()) fail(op, "expects a tokenizer from ai::tokenizer_load that is still loaded");
    return it->second;
}

std::string require_string(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    if (index >= args.size() || args[index].type != Value::Str || !args[index].str_val) {
        fail(op, std::string("expects ") + what + " to be a string, got " + type_of(args, index));
    }
    return *args[index].str_val;
}

std::string read_file_text(const std::string& path, const char* op) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(op, "could not read " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string tokenizer_text_from(const std::string& source, const char* op) {
    std::size_t first = 0;
    while (first < source.size() && std::isspace(static_cast<unsigned char>(source[first]))) ++first;
    if (first < source.size() && source[first] == '{') return source;
    std::error_code ec;
    if (fs::is_directory(source, ec)) return read_file_text((fs::path(source) / "tokenizer.json").string(), op);
    if (fs::is_regular_file(source, ec)) return read_file_text(source, op);
    fail(op, "expects a folder with tokenizer.json, a tokenizer.json file, or tokenizer JSON text; got " + source);
}

struct LmStructure {
    std::size_t seq = 0;
    std::size_t vocab = 0;
    std::size_t hidden = 0;
    std::size_t layers = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t intermediate = 0;
    std::size_t rope_dim = 0;
    double theta = 0.0;
    double eps = 0.0;
    std::vector<std::size_t> block_slot;
    std::size_t norm_slot = 0;
    std::size_t head_slot = 0;
};

[[noreturn]] void not_lm(const char* op, const std::string& why) {
    fail(op, "expects a language model built by ai::language_model (embedding, decoder blocks, a final centered rms_norm, and an lm_head); " + why);
}

LmStructure analyze(const aig::ModelSpec& spec, const char* op) {
    LmStructure s;
    const std::vector<LayerSpec>& layers = spec.layers;
    if (layers.size() < 3) not_lm(op, "the model has too few layers");
    const LayerSpec& embed = layers[0];
    if (embed.kind != LayerSpec::Kernel || embed.op != KernelKind::Embedding) not_lm(op, "the first layer is not an embedding");
    s.seq = embed.geo[0];
    s.vocab = embed.geo[1];
    s.hidden = embed.geo[2];
    std::size_t slot = 1;
    std::size_t at = 1;
    bool first = true;
    while (layers.size() - at > 2) {
        if (layers.size() - at < 8) not_lm(op, "a decoder block is incomplete");
        const std::size_t base = at;
        const LayerSpec& n1 = layers[base];
        const LayerSpec& attn = layers[base + 1];
        const LayerSpec& r1 = layers[base + 2];
        const LayerSpec& n2 = layers[base + 3];
        const LayerSpec& ff = layers[base + 4];
        const LayerSpec& r2 = layers[base + 5];
        const auto centered = [](const LayerSpec& l) {
            return l.kind == LayerSpec::Kernel && l.op == KernelKind::RmsNorm && l.geo.size() > 2 && l.geo[2] != 0;
        };
        if (!centered(n1) || !centered(n2)) not_lm(op, "a decoder block does not start with a centered rms_norm");
        if (attn.kind != LayerSpec::Kernel || attn.op != KernelKind::CausalAttention) not_lm(op, "a decoder block has no causal_attention");
        if (attn.geo.size() > 6) not_lm(op, "a decoder block uses a prefix or bidirectional mask, which cached generation does not support");
        if (ff.kind != LayerSpec::Kernel || ff.op != KernelKind::SwiGlu) not_lm(op, "a decoder block has no swiglu");
        if (r1.kind != LayerSpec::Residual || r1.tap != base || r2.kind != LayerSpec::Residual || r2.tap != base + 3) {
            not_lm(op, "a decoder block does not use its residual connections in the standard way");
        }
        if (n1.geo[1] != s.hidden || n2.geo[1] != s.hidden || attn.geo[1] != s.hidden || ff.geo[1] != s.hidden) {
            not_lm(op, "a layer width differs from the embedding width");
        }
        if (first) {
            s.heads = attn.geo[2];
            s.kv_heads = attn.geo[3];
            s.head_dim = attn.geo[4];
            s.rope_dim = attn.geo[5];
            s.theta = attn.real[0];
            s.eps = attn.real[1];
            s.intermediate = ff.geo[2];
            first = false;
        } else if (attn.geo[2] != s.heads || attn.geo[3] != s.kv_heads || attn.geo[4] != s.head_dim || attn.geo[5] != s.rope_dim ||
                   attn.real[0] != s.theta || attn.real[1] != s.eps || ff.geo[2] != s.intermediate) {
            not_lm(op, "the decoder blocks do not share one geometry");
        }
        if (n1.real[0] != s.eps || n2.real[0] != s.eps) not_lm(op, "the norm eps differs from the attention eps");
        s.block_slot.push_back(slot);
        slot += 11;
        at += 6;
        ++s.layers;
    }
    if (s.layers == 0) not_lm(op, "the model has no decoder blocks");
    const LayerSpec& norm = layers[at];
    const LayerSpec& head = layers[at + 1];
    if (norm.kind != LayerSpec::Kernel || norm.op != KernelKind::RmsNorm || norm.geo.size() < 3 || norm.geo[2] == 0 ||
        norm.real[0] != s.eps) {
        not_lm(op, "the final norm is not a centered rms_norm with the same eps");
    }
    if (head.kind != LayerSpec::Kernel || head.op != KernelKind::TokenLinear || head.geo.size() < 4 || head.geo[3] == 0 ||
        head.geo[2] != s.vocab || head.nl != aig::Nl::Linear) {
        not_lm(op, "the last layer is not an lm_head over the embedding vocabulary");
    }
    s.norm_slot = slot;
    s.head_slot = slot + 1;
    return s;
}

double rotary_factor(std::size_t head_dim, std::size_t rope_dim) {
    double factor = static_cast<double>(rope_dim) / static_cast<double>(head_dim);
    for (int i = 0; i < 8 && static_cast<std::size_t>(static_cast<double>(head_dim) * factor) < rope_dim; ++i) {
        factor = std::nextafter(factor, 2.0);
    }
    return factor;
}

struct OutTensor {
    std::string name;
    std::vector<std::size_t> shape;
    std::vector<float> values;
};

void add_vector(std::vector<OutTensor>& out, const std::string& name, const Value& param) {
    OutTensor t;
    t.name = name;
    t.shape = {param.f64_array_val->size()};
    t.values.assign(param.f64_array_val->begin(), param.f64_array_val->end());
    out.push_back(std::move(t));
}

void add_matrix(std::vector<OutTensor>& out, const std::string& name, const Value& param, std::size_t in, std::size_t width,
                bool transpose) {
    OutTensor t;
    t.name = name;
    const std::vector<double>& w = *param.f64_array_val;
    t.values.resize(in * width);
    if (transpose) {
        t.shape = {width, in};
        for (std::size_t i = 0; i < in; ++i) {
            for (std::size_t o = 0; o < width; ++o) t.values[o * in + i] = static_cast<float>(w[i * width + o]);
        }
    } else {
        t.shape = {in, width};
        for (std::size_t i = 0; i < in * width; ++i) t.values[i] = static_cast<float>(w[i]);
    }
    out.push_back(std::move(t));
}

void put_u64(std::string& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

std::string safetensors_bytes(const std::vector<OutTensor>& tensors, bool bf16) {
    std::vector<const OutTensor*> sorted;
    for (const OutTensor& t : tensors) sorted.push_back(&t);
    std::sort(sorted.begin(), sorted.end(), [](const OutTensor* a, const OutTensor* b) { return a->name < b->name; });
    const std::size_t width = bf16 ? 2 : 4;
    DictMap header;
    DictMap meta;
    meta["format"] = Value::make_str("pt");
    header["__metadata__"] = Value::make_dict(std::move(meta));
    std::size_t offset = 0;
    for (const OutTensor* t : sorted) {
        DictMap entry;
        entry["dtype"] = Value::make_str(bf16 ? "BF16" : "F32");
        std::vector<Value> shape;
        for (const std::size_t d : t->shape) shape.push_back(Value::make_int(static_cast<long long>(d)));
        entry["shape"] = Value::make_vec(std::move(shape));
        const std::size_t bytes = t->values.size() * width;
        std::vector<Value> range{Value::make_int(static_cast<long long>(offset)), Value::make_int(static_cast<long long>(offset + bytes))};
        entry["data_offsets"] = Value::make_vec(std::move(range));
        header[t->name] = Value::make_dict(std::move(entry));
        offset += bytes;
    }
    std::string text = json::stringify(Value::make_dict(std::move(header)), false);
    while (text.size() % 8 != 0) text.push_back(' ');
    std::string out;
    out.reserve(8 + text.size() + offset);
    put_u64(out, text.size());
    out += text;
    for (const OutTensor* t : sorted) {
        for (const float v : t->values) {
            if (bf16) {
                const unsigned short bits = llm::float_to_bf16(v);
                out.push_back(static_cast<char>(bits & 0xff));
                out.push_back(static_cast<char>(bits >> 8));
            } else {
                char raw[4];
                std::memcpy(raw, &v, 4);
                out.append(raw, 4);
            }
        }
    }
    return out;
}

void write_file(const fs::path& path, const std::string& bytes, const char* op) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) fail(op, "could not write " + path.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) fail(op, "could not write " + path.string());
}

std::string layer_prefix(std::size_t i) { return "model.layers." + std::to_string(i) + "."; }

}

void register_ai_lm_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_lm_concat"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_concat";
        if (args.size() != 2 || args[0].type != Value::Vec || !args[0].vec_val) fail(op, "expects (documents, separator_id)");
        if (args[1].type != Value::Int || args[1].int_val < 0) fail(op, "expects separator_id to be a non-negative integer");
        std::vector<long long> all;
        for (const Value& doc : *args[0].vec_val) {
            std::vector<long long> ids;
            if (!read_ids(doc, ids)) fail(op, "expects every document to be an i64_array or a vec of integers");
            all.insert(all.end(), ids.begin(), ids.end());
            all.push_back(args[1].int_val);
        }
        Value out = Value::make_i64_array(all.size());
        *out.i64_array_val = std::move(all);
        return out;
    };

    builtins["ai_lm_pack"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_pack";
        if (args.size() < 2 || args.size() > 4) fail(op, "expects (ids, seq_len[, stride[, pad_id]])");
        const std::vector<long long> ids = require_ids(args, 0, op, "ids");
        const std::size_t seq = require_dim(args, 1, op, "seq_len");
        const std::size_t stride = args.size() >= 3 ? require_dim(args, 2, op, "stride") : seq;
        long long pad = 0;
        if (args.size() == 4) {
            if (args[3].type != Value::Int || args[3].int_val < 0) fail(op, "expects pad_id to be a non-negative integer");
            pad = args[3].int_val;
        }
        if (ids.size() < 2) fail(op, "needs at least 2 token ids to form an input and a target");
        for (const long long id : ids) {
            if (id < 0) fail(op, "expects token ids to be non-negative, got " + std::to_string(id));
        }
        const std::size_t rows = (ids.size() - 2) / stride + 1;
        if (rows > kMaxPackCells / seq) fail(op, "would create more than " + std::to_string(kMaxPackCells) + " values");
        std::vector<double> x(rows * seq, static_cast<double>(pad));
        std::vector<double> y(rows * seq, -1.0);
        std::size_t valid = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t start = r * stride;
            for (std::size_t k = 0; k < seq; ++k) {
                const std::size_t pos = start + k;
                if (pos < ids.size()) x[r * seq + k] = static_cast<double>(ids[pos]);
                if (pos + 1 < ids.size()) {
                    y[r * seq + k] = static_cast<double>(ids[pos + 1]);
                    ++valid;
                }
            }
        }
        DictMap result;
        result["inputs"] = tensor_of(std::move(x), rows, seq);
        result["targets"] = tensor_of(std::move(y), rows, seq);
        result["rows"] = Value::make_int(static_cast<long long>(rows));
        result["seq_len"] = Value::make_int(static_cast<long long>(seq));
        result["tokens"] = Value::make_int(static_cast<long long>(valid));
        return Value::make_dict(std::move(result));
    };

    builtins["ai_lm_batch"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_batch";
        if (args.size() != 2) fail(op, "expects (pack, row_indices)");
        const Pack pack = require_pack(args, 0, op);
        const std::vector<long long> indices = require_ids(args, 1, op, "row_indices");
        if (indices.empty()) fail(op, "needs at least one row index");
        return make_lm_batch(pack, indices);
    };

    builtins["ai_lm_perplexity"] = [](VM& vm, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_perplexity";
        if (args.size() != 2) fail(op, "expects (trainer, pack)");
        const WeightsRef ref = ai_weights_of(args, 0, op, false);
        if (!ref.trainer) fail(op, "expects a trainer from ai::compile with the 'token_ce' loss");
        const Pack pack = require_pack(args, 1, op);
        if (pack.seq != ref.spec.width) {
            fail(op, "the packed dataset has sequences of " + std::to_string(pack.seq) + " tokens, the trainer expects " + std::to_string(ref.spec.width));
        }
        const std::size_t batch = ref.spec.batch;
        const auto evaluate = vm.builtins_table().find("ai_evaluate_batch");
        if (evaluate == vm.builtins_table().end()) fail(op, "needs ai::evaluate_batch");
        double loss_sum = 0.0;
        long long tokens = 0, correct = 0, batches = 0;
        for (std::size_t start = 0; start < pack.rows; start += batch) {
            std::vector<long long> indices(batch);
            for (std::size_t i = 0; i < batch; ++i) indices[i] = static_cast<long long>(start + i);
            std::vector<Value> call{args[0], make_lm_batch(pack, indices)};
            const Value result = evaluate->second(vm, call);
            const Value& metrics = result.dict_val->at("metrics");
            const auto count = metrics.dict_val->find("tokens");
            const auto hits = metrics.dict_val->find("correct");
            const auto ppl = metrics.dict_val->find("perplexity");
            if (count == metrics.dict_val->end() || ppl == metrics.dict_val->end()) {
                fail(op, "expects a trainer compiled with the 'token_ce' loss");
            }
            const long long valid = count->second.int_val;
            loss_sum += std::log(ppl->second.float_val) * static_cast<double>(valid);
            tokens += valid;
            correct += hits->second.int_val;
            ++batches;
        }
        if (tokens == 0) fail(op, "found no target tokens to score");
        const double loss = loss_sum / static_cast<double>(tokens);
        DictMap out;
        out["loss"] = Value::make_float(loss);
        out["perplexity"] = Value::make_float(std::exp(loss));
        out["tokens"] = Value::make_int(tokens);
        out["accuracy"] = Value::make_float(static_cast<double>(correct) / static_cast<double>(tokens));
        out["sequences"] = Value::make_int(static_cast<long long>(pack.rows));
        out["batches"] = Value::make_int(batches);
        return Value::make_dict(std::move(out));
    };

    builtins["ai_tokenizer_train"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "tokenizer_train";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (texts, vocab_size[, special_tokens])");
        std::vector<std::string> texts;
        if (args[0].type == Value::Str && args[0].str_val) {
            texts.push_back(*args[0].str_val);
        } else if (args[0].type == Value::Vec && args[0].vec_val) {
            for (const Value& v : *args[0].vec_val) {
                if (v.type != Value::Str || !v.str_val) fail(op, "expects every text to be a string");
                texts.push_back(*v.str_val);
            }
        } else {
            fail(op, "expects texts to be a string or a vec of strings, got " + type_of(args, 0));
        }
        if (texts.empty()) fail(op, "needs at least one text");
        const std::size_t vocab = require_dim(args, 1, op, "vocab_size");
        std::vector<std::string> special{"<|endoftext|>"};
        if (args.size() == 3) {
            special.clear();
            if (args[2].type != Value::Vec || !args[2].vec_val) fail(op, "expects special_tokens to be a vec of strings");
            for (const Value& v : *args[2].vec_val) {
                if (v.type != Value::Str || !v.str_val || v.str_val->empty()) fail(op, "expects every special token to be a non-empty string");
                special.push_back(*v.str_val);
            }
        }
        try {
            return Value::make_str(llm::Tokenizer::train(texts, vocab, special));
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
    };

    builtins["ai_tokenizer_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "tokenizer_load";
        if (args.size() != 1) fail(op, "expects (folder_file_or_json_text)");
        const std::string text = tokenizer_text_from(require_string(args, 0, op, "the source"), op);
        auto entry = std::make_shared<TokenizerEntry>();
        try {
            entry->tokenizer.load_text(text);
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        TokenizerRegistry& reg = tokenizers();
        std::lock_guard<std::mutex> guard(reg.lock);
        const long long handle = reg.next++;
        reg.entries[handle] = entry;
        return Value::make_int(handle);
    };

    builtins["ai_tokenizer_encode"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "tokenizer_encode";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (tokenizer, text[, parse_special])");
        auto entry = find_tokenizer(args, 0, op);
        const std::string text = require_string(args, 1, op, "text");
        bool special = true;
        if (args.size() == 3) {
            if (args[2].type != Value::Bool) fail(op, "expects parse_special to be true or false");
            special = args[2].bool_val;
        }
        std::vector<long long> ids = entry->tokenizer.encode(text, special);
        Value out = Value::make_i64_array(ids.size());
        *out.i64_array_val = std::move(ids);
        return out;
    };

    builtins["ai_tokenizer_decode"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "tokenizer_decode";
        if (args.size() != 2) fail(op, "expects (tokenizer, ids)");
        auto entry = find_tokenizer(args, 0, op);
        return Value::make_str(entry->tokenizer.decode(require_ids(args, 1, op, "ids")));
    };

    builtins["ai_tokenizer_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "tokenizer_info";
        if (args.size() != 1) fail(op, "expects (tokenizer)");
        auto entry = find_tokenizer(args, 0, op);
        DictMap out;
        out["vocab"] = Value::make_int(static_cast<long long>(entry->tokenizer.vocab_size()));
        const long long eot = entry->tokenizer.token_id("<|endoftext|>");
        out["endoftext"] = Value::make_int(eot);
        return Value::make_dict(std::move(out));
    };

    builtins["ai_tokenizer_release"] = [](VM&, std::vector<Value>& args) -> Value {
        if (args.size() != 1 || args[0].type != Value::Int) fail("tokenizer_release", "expects (tokenizer)");
        TokenizerRegistry& reg = tokenizers();
        std::lock_guard<std::mutex> guard(reg.lock);
        reg.entries.erase(args[0].int_val);
        return Value::make_none();
    };

    builtins["ai_lm_config"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_config";
        if (args.size() != 1) fail(op, "expects (folder)");
        const std::string dir = require_string(args, 0, op, "folder");
        llm::Config c;
        try {
            c = llm::load_config(dir);
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        for (const bool full : c.full_attention) {
            if (!full) fail(op, "found linear-attention layers; only models made of full attention layers can be trained");
        }
        DictMap out;
        out["vocab"] = Value::make_int(static_cast<long long>(c.vocab));
        out["hidden"] = Value::make_int(static_cast<long long>(c.hidden));
        out["layers"] = Value::make_int(static_cast<long long>(c.layers));
        out["heads"] = Value::make_int(static_cast<long long>(c.heads));
        out["kv_heads"] = Value::make_int(static_cast<long long>(c.kv_heads));
        out["head_dim"] = Value::make_int(static_cast<long long>(c.head_dim));
        out["intermediate"] = Value::make_int(static_cast<long long>(c.intermediate));
        out["rope_theta"] = Value::make_float(c.rope_theta);
        out["partial_rotary"] = Value::make_float(c.partial_rotary);
        char text[32];
        std::snprintf(text, sizeof(text), "%.7g", static_cast<double>(c.eps));
        out["eps"] = Value::make_float(std::strtod(text, nullptr));
        return Value::make_dict(std::move(out));
    };

    builtins["ai_lm_save"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_save";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (model_or_trainer, folder[, options])");
        const std::string dir = require_string(args, 1, op, "folder");
        bool bf16 = false;
        std::string tokenizer_source;
        if (args.size() == 3) {
            if (args[2].type != Value::Dict || !args[2].dict_val) fail(op, "expects options to be a dict");
            for (const auto& entry : *args[2].dict_val) {
                if (entry.first == "dtype") {
                    if (entry.second.type != Value::Str || !entry.second.str_val || (*entry.second.str_val != "f32" && *entry.second.str_val != "bf16")) {
                        fail(op, "expects dtype to be 'f32' or 'bf16'");
                    }
                    bf16 = *entry.second.str_val == "bf16";
                } else if (entry.first == "tokenizer") {
                    if (entry.second.type != Value::Str || !entry.second.str_val) fail(op, "expects tokenizer to be a string");
                    tokenizer_source = *entry.second.str_val;
                } else {
                    fail(op, "does not know the option '" + entry.first + "'");
                }
            }
        }
        const WeightsRef ref = ai_weights_of(args, 0, op);
        const LmStructure s = analyze(ref.spec, op);
        std::string tokenizer_text;
        if (!tokenizer_source.empty()) {
            tokenizer_text = tokenizer_text_from(tokenizer_source, op);
            llm::Tokenizer check;
            try {
                check.load_text(tokenizer_text);
            } catch (const std::runtime_error& e) {
                fail(op, std::string("could not use the tokenizer: ") + e.what());
            }
            if (check.vocab_size() > s.vocab) {
                fail(op, "the tokenizer has " + std::to_string(check.vocab_size()) + " tokens but the model vocabulary is " + std::to_string(s.vocab));
            }
        }
        const std::vector<Value>& p = ref.params;
        std::vector<OutTensor> tensors;
        add_matrix(tensors, "model.embed_tokens.weight", p[0], s.vocab, s.hidden, false);
        const std::size_t adim = s.heads * s.head_dim;
        const std::size_t kvdim = s.kv_heads * s.head_dim;
        for (std::size_t i = 0; i < s.layers; ++i) {
            const std::size_t b = s.block_slot[i];
            const std::string name = layer_prefix(i);
            add_vector(tensors, name + "input_layernorm.weight", p[b]);
            add_matrix(tensors, name + "self_attn.q_proj.weight", p[b + 1], s.hidden, adim * 2, true);
            add_matrix(tensors, name + "self_attn.k_proj.weight", p[b + 2], s.hidden, kvdim, true);
            add_matrix(tensors, name + "self_attn.v_proj.weight", p[b + 3], s.hidden, kvdim, true);
            add_matrix(tensors, name + "self_attn.o_proj.weight", p[b + 4], adim, s.hidden, true);
            add_vector(tensors, name + "self_attn.q_norm.weight", p[b + 5]);
            add_vector(tensors, name + "self_attn.k_norm.weight", p[b + 6]);
            add_vector(tensors, name + "post_attention_layernorm.weight", p[b + 7]);
            add_matrix(tensors, name + "mlp.gate_proj.weight", p[b + 8], s.hidden, s.intermediate, true);
            add_matrix(tensors, name + "mlp.up_proj.weight", p[b + 9], s.hidden, s.intermediate, true);
            add_matrix(tensors, name + "mlp.down_proj.weight", p[b + 10], s.intermediate, s.hidden, true);
        }
        add_vector(tensors, "model.norm.weight", p[s.norm_slot]);
        add_matrix(tensors, "lm_head.weight", p[s.head_slot], s.hidden, s.vocab, true);
        for (const OutTensor& t : tensors) {
            for (const float v : t.values) {
                if (!std::isfinite(v)) fail(op, "found a value that is not finite in " + t.name + "; nothing was written");
            }
        }
        DictMap config;
        config["model_type"] = Value::make_str("qwen3_5_text");
        config["hidden_size"] = Value::make_int(static_cast<long long>(s.hidden));
        config["intermediate_size"] = Value::make_int(static_cast<long long>(s.intermediate));
        config["num_hidden_layers"] = Value::make_int(static_cast<long long>(s.layers));
        config["num_attention_heads"] = Value::make_int(static_cast<long long>(s.heads));
        config["num_key_value_heads"] = Value::make_int(static_cast<long long>(s.kv_heads));
        config["head_dim"] = Value::make_int(static_cast<long long>(s.head_dim));
        config["vocab_size"] = Value::make_int(static_cast<long long>(s.vocab));
        config["rms_norm_eps"] = Value::make_float(s.eps);
        config["hidden_act"] = Value::make_str("silu");
        config["tie_word_embeddings"] = Value::make_bool(false);
        config["max_position_embeddings"] = Value::make_int(static_cast<long long>(s.seq));
        std::vector<Value> types(s.layers, Value::make_str("full_attention"));
        config["layer_types"] = Value::make_vec(std::move(types));
        DictMap rope;
        rope["rope_theta"] = Value::make_float(s.theta);
        rope["partial_rotary_factor"] = Value::make_float(rotary_factor(s.head_dim, s.rope_dim));
        rope["rope_type"] = Value::make_str("default");
        config["rope_parameters"] = Value::make_dict(std::move(rope));
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec) fail(op, "could not create " + dir + ": " + ec.message());
        const std::string weights = safetensors_bytes(tensors, bf16);
        write_file(fs::path(dir) / "model.safetensors", weights, op);
        write_file(fs::path(dir) / "config.json", json::stringify(Value::make_dict(std::move(config)), true) + "\n", op);
        if (!tokenizer_text.empty()) write_file(fs::path(dir) / "tokenizer.json", tokenizer_text, op);
        DictMap out;
        out["directory"] = Value::make_str(dir);
        out["tensors"] = Value::make_int(static_cast<long long>(tensors.size()));
        out["bytes"] = Value::make_int(static_cast<long long>(weights.size()));
        out["dtype"] = Value::make_str(bf16 ? "bf16" : "f32");
        out["tokenizer"] = Value::make_bool(!tokenizer_text.empty());
        return Value::make_dict(std::move(out));
    };

    builtins["ai_lm_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "lm_load";
        if (args.size() != 2) fail(op, "expects (model_or_trainer, folder)");
        const std::string dir = require_string(args, 1, op, "folder");
        const WeightsRef ref = ai_weights_of(args, 0, op);
        const LmStructure s = analyze(ref.spec, op);
        llm::Config c;
        try {
            c = llm::load_config(dir);
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        const auto mismatch = [&](const char* what, std::size_t have, std::size_t want) {
            fail(op, std::string("the folder has ") + what + " " + std::to_string(want) + " but the model has " + std::to_string(have));
        };
        if (c.vocab != s.vocab) mismatch("vocab_size", s.vocab, c.vocab);
        if (c.hidden != s.hidden) mismatch("hidden_size", s.hidden, c.hidden);
        if (c.layers != s.layers) mismatch("num_hidden_layers", s.layers, c.layers);
        if (c.heads != s.heads) mismatch("num_attention_heads", s.heads, c.heads);
        if (c.kv_heads != s.kv_heads) mismatch("num_key_value_heads", s.kv_heads, c.kv_heads);
        if (c.head_dim != s.head_dim) mismatch("head_dim", s.head_dim, c.head_dim);
        if (c.intermediate != s.intermediate) mismatch("intermediate_size", s.intermediate, c.intermediate);
        if (c.rope_dim() != s.rope_dim) mismatch("a rotary size of", s.rope_dim, c.rope_dim());
        for (const bool full : c.full_attention) {
            if (!full) fail(op, "the folder has linear-attention layers, which a trainable model does not have");
        }
        llm::TensorStore store;
        try {
            store.open(dir);
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        std::vector<std::vector<double>> staged(ref.params.size());
        const auto fetch = [&](const std::string& name, std::size_t slot, std::size_t in, std::size_t width, bool transpose) {
            const llm::Tensor* tensor = store.find(name);
            if (!tensor) fail(op, "the folder has no tensor named " + name);
            const std::size_t count = in * width;
            if (tensor->elements() != count) {
                fail(op, "the tensor " + name + " has " + std::to_string(tensor->elements()) + " values, expected " + std::to_string(count));
            }
            std::vector<float> values;
            try {
                values = llm::tensor_to_floats(*tensor);
            } catch (const std::runtime_error& e) {
                fail(op, "could not read " + name + ": " + e.what());
            }
            std::vector<double>& out = staged[slot];
            out.assign(count, 0.0);
            if (transpose) {
                for (std::size_t i = 0; i < in; ++i) {
                    for (std::size_t o = 0; o < width; ++o) out[i * width + o] = static_cast<double>(values[o * in + i]);
                }
            } else {
                for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<double>(values[i]);
            }
            for (const double v : out) {
                if (!std::isfinite(v)) fail(op, "the tensor " + name + " holds a value that is not finite");
            }
        };
        const std::size_t adim = s.heads * s.head_dim;
        const std::size_t kvdim = s.kv_heads * s.head_dim;
        std::string embed_name = "model.embed_tokens.weight";
        if (!store.find(embed_name)) embed_name = "model.language_model.embed_tokens.weight";
        const std::string prefix = embed_name.substr(0, embed_name.size() - std::string("embed_tokens.weight").size());
        fetch(embed_name, 0, s.vocab, s.hidden, false);
        for (std::size_t i = 0; i < s.layers; ++i) {
            const std::size_t b = s.block_slot[i];
            const std::string name = prefix + "layers." + std::to_string(i) + ".";
            fetch(name + "input_layernorm.weight", b, 1, s.hidden, false);
            fetch(name + "self_attn.q_proj.weight", b + 1, s.hidden, adim * 2, true);
            fetch(name + "self_attn.k_proj.weight", b + 2, s.hidden, kvdim, true);
            fetch(name + "self_attn.v_proj.weight", b + 3, s.hidden, kvdim, true);
            fetch(name + "self_attn.o_proj.weight", b + 4, adim, s.hidden, true);
            fetch(name + "self_attn.q_norm.weight", b + 5, 1, s.head_dim, false);
            fetch(name + "self_attn.k_norm.weight", b + 6, 1, s.head_dim, false);
            fetch(name + "post_attention_layernorm.weight", b + 7, 1, s.hidden, false);
            fetch(name + "mlp.gate_proj.weight", b + 8, s.hidden, s.intermediate, true);
            fetch(name + "mlp.up_proj.weight", b + 9, s.hidden, s.intermediate, true);
            fetch(name + "mlp.down_proj.weight", b + 10, s.intermediate, s.hidden, true);
        }
        fetch(prefix + "norm.weight", s.norm_slot, 1, s.hidden, false);
        if (store.find("lm_head.weight")) {
            fetch("lm_head.weight", s.head_slot, s.hidden, s.vocab, true);
        } else if (c.tie_embeddings) {
            fetch(embed_name, s.head_slot, s.hidden, s.vocab, true);
        } else {
            fail(op, "the folder has no tensor named lm_head.weight");
        }
        for (std::size_t slot = 0; slot < staged.size(); ++slot) {
            std::copy(staged[slot].begin(), staged[slot].end(), ref.params[slot].f64_array_val->begin());
        }
        ai_weights_updated(ref, op);
        DictMap out;
        out["directory"] = Value::make_str(dir);
        out["tensors"] = Value::make_int(static_cast<long long>(staged.size()));
        return Value::make_dict(std::move(out));
    };
}

}
