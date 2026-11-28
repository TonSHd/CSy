#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace csy {
namespace llm {

enum class DType { F32, F16, BF16, Other };

struct Tensor {
    DType dtype = DType::Other;
    std::vector<std::size_t> shape;
    const unsigned char* data = nullptr;
    std::size_t bytes = 0;

    std::size_t elements() const {
        std::size_t n = 1;
        for (std::size_t d : shape) n *= d;
        return n;
    }
};

class TensorStore {
public:
    TensorStore() = default;
    TensorStore(const TensorStore&) = delete;
    TensorStore& operator=(const TensorStore&) = delete;
    ~TensorStore();

    void open(const std::string& path);
    const Tensor* find(const std::string& name) const;
    std::vector<std::string> names() const;
    std::size_t file_count() const { return maps_.size(); }

private:
    struct Mapping {
        void* base = nullptr;
        std::size_t size = 0;
    };

    void open_file(const std::string& file);

    std::vector<Mapping> maps_;
    std::map<std::string, Tensor> tensors_;
};

std::vector<float> tensor_to_floats(const Tensor& tensor);

float bf16_to_float(unsigned short bits);
float f16_to_float(unsigned short bits);

}
}
