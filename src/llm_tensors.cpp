#include "llm_tensors.hpp"
#include "json.hpp"
#include "value.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace csy {
namespace llm {

namespace fs = std::filesystem;

namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not read " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

DType parse_dtype(const std::string& name) {
    if (name == "F32") return DType::F32;
    if (name == "F16") return DType::F16;
    if (name == "BF16") return DType::BF16;
    return DType::Other;
}

long long as_integer(const Value& v, const std::string& what) {
    if (v.type == Value::Int) return v.int_val;
    if (v.type == Value::Float && v.float_val >= 0 && v.float_val == std::floor(v.float_val)) {
        return static_cast<long long>(v.float_val);
    }
    throw std::runtime_error("safetensors header has a bad number in " + what);
}

}

float bf16_to_float(unsigned short bits) {
    std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float out;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

float f16_to_float(unsigned short bits) {
    const std::uint32_t sign = (bits >> 15) & 1u;
    const std::uint32_t exponent = (bits >> 10) & 0x1Fu;
    const std::uint32_t mantissa = bits & 0x3FFu;
    std::uint32_t wide;
    if (exponent == 0) {
        if (mantissa == 0) {
            wide = sign << 31;
        } else {
            int e = -1;
            std::uint32_t m = mantissa;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            wide = (sign << 31) | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 31) {
        wide = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        wide = (sign << 31) | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float out;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

TensorStore::~TensorStore() {
    for (const Mapping& m : maps_) {
        if (m.base && m.size) munmap(m.base, m.size);
    }
}

void TensorStore::open(const std::string& path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) {
        open_file(path);
        return;
    }
    const fs::path dir(path);
    const fs::path single = dir / "model.safetensors";
    const fs::path index = dir / "model.safetensors.index.json";
    if (fs::exists(single, ec)) {
        open_file(single.string());
        return;
    }
    if (fs::exists(index, ec)) {
        const std::string text = slurp(index.string());
        Value root = json::parse(text);
        if (root.type != Value::Dict) throw std::runtime_error("model.safetensors.index.json is not an object");
        auto map_it = root.dict_val->find("weight_map");
        if (map_it == root.dict_val->end() || map_it->second.type != Value::Dict) {
            throw std::runtime_error("model.safetensors.index.json has no weight_map");
        }
        std::set<std::string> files;
        for (const auto& kv : *map_it->second.dict_val) {
            if (kv.second.type == Value::Str) files.insert(*kv.second.str_val);
        }
        for (const std::string& file : files) open_file((dir / file).string());
        return;
    }
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().extension() == ".safetensors") found.push_back(entry.path().string());
    }
    std::sort(found.begin(), found.end());
    if (found.empty()) throw std::runtime_error("no .safetensors files in " + path);
    for (const std::string& file : found) open_file(file);
}

void TensorStore::open_file(const std::string& file) {
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("could not open " + file);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error(file + " is too small to be a safetensors file");
    }
    const std::size_t size = static_cast<std::size_t>(st.st_size);
    void* base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("could not map " + file);
    maps_.push_back(Mapping{base, size});
    const unsigned char* bytes = static_cast<const unsigned char*>(base);

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, bytes, sizeof(header_len));
    if (header_len == 0 || header_len > size - 8) {
        throw std::runtime_error(file + " has a bad safetensors header length");
    }
    const std::size_t data_start = 8 + static_cast<std::size_t>(header_len);
    const std::size_t data_size = size - data_start;

    Value header = json::parse(reinterpret_cast<const char*>(bytes + 8), static_cast<std::size_t>(header_len));
    if (header.type != Value::Dict) throw std::runtime_error(file + " has a safetensors header that is not an object");

    for (const auto& kv : *header.dict_val) {
        if (kv.first == "__metadata__") continue;
        const Value& info = kv.second;
        if (info.type != Value::Dict) throw std::runtime_error(file + ": tensor " + kv.first + " has a bad entry");
        auto dtype_it = info.dict_val->find("dtype");
        auto shape_it = info.dict_val->find("shape");
        auto offsets_it = info.dict_val->find("data_offsets");
        if (dtype_it == info.dict_val->end() || shape_it == info.dict_val->end() ||
            offsets_it == info.dict_val->end() || dtype_it->second.type != Value::Str ||
            shape_it->second.type != Value::Vec || offsets_it->second.type != Value::Vec ||
            offsets_it->second.vec_val->size() != 2) {
            throw std::runtime_error(file + ": tensor " + kv.first + " is missing dtype, shape or data_offsets");
        }
        Tensor t;
        t.dtype = parse_dtype(*dtype_it->second.str_val);
        for (const Value& d : *shape_it->second.vec_val) {
            t.shape.push_back(static_cast<std::size_t>(as_integer(d, kv.first)));
        }
        const long long begin = as_integer((*offsets_it->second.vec_val)[0], kv.first);
        const long long end = as_integer((*offsets_it->second.vec_val)[1], kv.first);
        if (begin < 0 || end < begin || static_cast<std::size_t>(end) > data_size) {
            throw std::runtime_error(file + ": tensor " + kv.first + " points outside the file");
        }
        t.data = bytes + data_start + static_cast<std::size_t>(begin);
        t.bytes = static_cast<std::size_t>(end - begin);
        if (t.dtype != DType::Other) {
            const std::size_t width = t.dtype == DType::F32 ? 4 : 2;
            if (t.elements() * width != t.bytes) {
                throw std::runtime_error(file + ": tensor " + kv.first + " has a size that does not match its shape");
            }
        }
        tensors_[kv.first] = std::move(t);
    }
}

const Tensor* TensorStore::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::string> TensorStore::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    return out;
}

std::vector<float> tensor_to_floats(const Tensor& tensor) {
    const std::size_t n = tensor.elements();
    std::vector<float> out(n);
    if (tensor.dtype == DType::F32) {
        std::memcpy(out.data(), tensor.data, n * sizeof(float));
    } else if (tensor.dtype == DType::BF16 || tensor.dtype == DType::F16) {
        const unsigned short* src = reinterpret_cast<const unsigned short*>(tensor.data);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = tensor.dtype == DType::BF16 ? bf16_to_float(src[i]) : f16_to_float(src[i]);
        }
    } else {
        throw std::runtime_error("tensor has a data type that is not F32, F16 or BF16");
    }
    return out;
}

}
}
