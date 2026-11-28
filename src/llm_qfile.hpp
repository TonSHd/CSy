#pragma once

#include "llm_quant.hpp"

#include <cstddef>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace csy {
namespace llm {

struct QEntry {
    enum Kind { Matrix, Floats, Blob };
    Kind kind = Matrix;
    WeightFormat format = WeightFormat::BF16;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t count = 0;
    const unsigned char* data = nullptr;
    std::size_t data_bytes = 0;
    const unsigned char* scales = nullptr;
    std::size_t scale_bytes = 0;
    const unsigned char* mins = nullptr;
    std::size_t min_bytes = 0;
};

class QuantFile {
public:
    QuantFile() = default;
    QuantFile(const QuantFile&) = delete;
    QuantFile& operator=(const QuantFile&) = delete;
    ~QuantFile();

    static bool looks_like(const std::string& path);

    void open(const std::string& path, std::size_t offset = 0, std::size_t length = 0);
    const QEntry* find(const std::string& name) const;
    std::string blob(const std::string& name) const;
    int bits() const { return bits_; }
    std::size_t file_bytes() const { return size_; }
    std::size_t tensor_bytes() const;

private:
    void* base_ = nullptr;
    std::size_t size_ = 0;
    int bits_ = 0;
    std::map<std::string, QEntry> entries_;
};

bool find_embedded_model(std::size_t& offset, std::size_t& length);

class QuantWriter {
public:
    QuantWriter(const std::string& path, int bits);
    QuantWriter(const QuantWriter&) = delete;
    QuantWriter& operator=(const QuantWriter&) = delete;

    void add_blob(const std::string& name, const std::string& text);
    void add_floats(const std::string& name, const std::vector<float>& values);
    void begin_matrix(const std::string& name, WeightFormat format, std::size_t rows, std::size_t cols);
    void append_data(const void* bytes, std::size_t count);
    void append_scales(const unsigned short* values, std::size_t count);
    void append_mins(const unsigned short* values, std::size_t count);
    void end_matrix();
    void finish();
    std::size_t bytes_written() const { return offset_; }

private:
    void align();
    void write(const void* bytes, std::size_t count);
    std::size_t start_section();
    void add_index(const std::string& text);

    std::ofstream out_;
    std::string path_;
    int bits_ = 0;
    std::size_t offset_ = 0;
    std::vector<std::string> index_;
    std::string matrix_name_;
    WeightFormat matrix_format_ = WeightFormat::BF16;
    std::size_t matrix_rows_ = 0;
    std::size_t matrix_cols_ = 0;
    std::size_t matrix_data_offset_ = 0;
    std::size_t matrix_data_bytes_ = 0;
    std::vector<unsigned short> matrix_scales_;
    std::vector<unsigned short> matrix_mins_;
    bool in_matrix_ = false;
    bool finished_ = false;
};

}
}
