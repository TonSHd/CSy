#include "llm_qfile.hpp"
#include "exe_layout.hpp"
#include "json.hpp"
#include "value.hpp"

#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace csy {
namespace llm {

namespace {

constexpr char kMagic[8] = {'C', 'S', 'Y', 'Q', 'F', 'I', 'L', 'E'};
constexpr std::size_t kHeaderBytes = 64;
constexpr std::uint32_t kVersion = 1;

long long number_at(const Value& dict, const char* key) {
    auto it = dict.dict_val->find(key);
    if (it == dict.dict_val->end() || it->second.type != Value::Int) {
        throw std::runtime_error(std::string("quantized file index is missing ") + key);
    }
    return it->second.int_val;
}

const Value& span_at(const Value& dict, const char* key) {
    auto it = dict.dict_val->find(key);
    if (it == dict.dict_val->end() || it->second.type != Value::Vec || it->second.vec_val->size() != 2) {
        throw std::runtime_error(std::string("quantized file index is missing ") + key);
    }
    return it->second;
}

}

QuantFile::~QuantFile() {
    if (base_ && size_) munmap(base_, size_);
}

bool find_embedded_model(std::size_t& offset, std::size_t& length) {
    std::ifstream self("/proc/self/exe", std::ios::binary);
    if (!self) return false;
    self.seekg(0, std::ios::end);
    const std::uint64_t total = static_cast<std::uint64_t>(self.tellg());
    if (total < 16 + kModelTrailerBytes) return false;
    char tail[16];
    self.seekg(static_cast<std::streamoff>(total - 16));
    self.read(tail, 16);
    if (!self || std::memcmp(tail + 8, kExeMagic, 8) != 0) return false;
    std::uint64_t object_size = 0;
    std::memcpy(&object_size, tail, 8);
    if (object_size > total - 16 - kModelTrailerBytes) return false;
    const std::uint64_t object_start = total - 16 - object_size;
    char trailer[kModelTrailerBytes];
    self.seekg(static_cast<std::streamoff>(object_start - kModelTrailerBytes));
    self.read(trailer, static_cast<std::streamsize>(kModelTrailerBytes));
    if (!self || std::memcmp(trailer, kModelMagic, 8) != 0) return false;
    std::uint64_t off = 0;
    std::uint64_t len = 0;
    std::memcpy(&off, trailer + 8, 8);
    std::memcpy(&len, trailer + 16, 8);
    if (len == 0 || off + len > object_start - kModelTrailerBytes) return false;
    offset = static_cast<std::size_t>(off);
    length = static_cast<std::size_t>(len);
    return true;
}

bool QuantFile::looks_like(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    std::ifstream in(path, std::ios::binary);
    char head[8] = {0};
    in.read(head, sizeof(head));
    return in.gcount() == 8 && std::memcmp(head, kMagic, 8) == 0;
}

void QuantFile::open(const std::string& path, std::size_t offset, std::size_t length) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("could not open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || static_cast<std::size_t>(st.st_size) < offset + kHeaderBytes) {
        ::close(fd);
        throw std::runtime_error(path + " is too small to be a quantized model file");
    }
    if (offset % kModelAlign != 0) {
        ::close(fd);
        throw std::runtime_error("the embedded model is not aligned to a page boundary");
    }
    size_ = length ? length : static_cast<std::size_t>(st.st_size) - offset;
    if (offset + size_ > static_cast<std::size_t>(st.st_size) || size_ < kHeaderBytes) {
        ::close(fd);
        size_ = 0;
        throw std::runtime_error(path + " has a model section that runs past the end of the file");
    }
    base_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(offset));
    ::close(fd);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        size_ = 0;
        throw std::runtime_error("could not map " + path);
    }
    const unsigned char* bytes = static_cast<const unsigned char*>(base_);
    if (std::memcmp(bytes, kMagic, 8) != 0) throw std::runtime_error(path + " is not a quantized model file");
    std::uint32_t version = 0;
    std::uint32_t bits = 0;
    std::uint64_t index_offset = 0;
    std::uint64_t index_bytes = 0;
    std::memcpy(&version, bytes + 8, 4);
    std::memcpy(&bits, bytes + 12, 4);
    std::memcpy(&index_offset, bytes + 16, 8);
    std::memcpy(&index_bytes, bytes + 24, 8);
    if (version != kVersion) throw std::runtime_error(path + " was written by a different version of the quantizer");
    if (index_offset < kHeaderBytes || index_offset > size_ || index_bytes > size_ - index_offset || index_bytes == 0) {
        throw std::runtime_error(path + " has a damaged index; was the quantization interrupted?");
    }
    bits_ = static_cast<int>(bits);

    Value root = json::parse(reinterpret_cast<const char*>(bytes + index_offset), static_cast<std::size_t>(index_bytes));
    if (root.type != Value::Vec) throw std::runtime_error(path + " has a damaged index");
    auto resolve = [&](const Value& span, const unsigned char*& ptr, std::size_t& len) {
        const long long off = (*span.vec_val)[0].int_val;
        const long long n = (*span.vec_val)[1].int_val;
        if (off < 0 || n < 0 || static_cast<std::size_t>(off) > size_ || static_cast<std::size_t>(n) > size_ - static_cast<std::size_t>(off)) {
            throw std::runtime_error(path + " has an index entry outside the file");
        }
        ptr = bytes + off;
        len = static_cast<std::size_t>(n);
    };
    for (const Value& item : *root.vec_val) {
        if (item.type != Value::Dict) throw std::runtime_error(path + " has a damaged index");
        auto name_it = item.dict_val->find("name");
        auto kind_it = item.dict_val->find("kind");
        if (name_it == item.dict_val->end() || kind_it == item.dict_val->end() || name_it->second.type != Value::Str ||
            kind_it->second.type != Value::Str) {
            throw std::runtime_error(path + " has a damaged index");
        }
        QEntry e;
        const std::string& kind = *kind_it->second.str_val;
        resolve(span_at(item, "data"), e.data, e.data_bytes);
        if (kind == "matrix") {
            e.kind = QEntry::Matrix;
            e.format = static_cast<WeightFormat>(number_at(item, "format"));
            e.rows = static_cast<std::size_t>(number_at(item, "rows"));
            e.cols = static_cast<std::size_t>(number_at(item, "cols"));
            if (e.format != WeightFormat::BF16) resolve(span_at(item, "scales"), e.scales, e.scale_bytes);
            if (e.format == WeightFormat::Q4) resolve(span_at(item, "mins"), e.mins, e.min_bytes);
            if (e.data_bytes != packed_data_bytes(e.format, e.rows, e.cols) ||
                e.scale_bytes != packed_scale_count(e.format, e.rows, e.cols) * 2 ||
                e.min_bytes != (e.format == WeightFormat::Q4 ? e.scale_bytes : 0)) {
                throw std::runtime_error(path + ": tensor " + *name_it->second.str_val + " has sizes that do not match its shape");
            }
        } else if (kind == "floats") {
            e.kind = QEntry::Floats;
            e.count = static_cast<std::size_t>(number_at(item, "count"));
            if (e.data_bytes != e.count * sizeof(float)) throw std::runtime_error(path + " has a float entry of the wrong size");
        } else if (kind == "blob") {
            e.kind = QEntry::Blob;
        } else {
            throw std::runtime_error(path + " has an unknown entry kind " + kind);
        }
        entries_[*name_it->second.str_val] = e;
    }
}

const QEntry* QuantFile::find(const std::string& name) const {
    auto it = entries_.find(name);
    return it == entries_.end() ? nullptr : &it->second;
}

std::string QuantFile::blob(const std::string& name) const {
    const QEntry* e = find(name);
    if (!e || e->kind != QEntry::Blob) throw std::runtime_error("the quantized file has no " + name);
    return std::string(reinterpret_cast<const char*>(e->data), e->data_bytes);
}

std::size_t QuantFile::tensor_bytes() const {
    std::size_t total = 0;
    for (const auto& kv : entries_) {
        if (kv.second.kind == QEntry::Blob) continue;
        total += kv.second.data_bytes + kv.second.scale_bytes + kv.second.min_bytes;
    }
    return total;
}

QuantWriter::QuantWriter(const std::string& path, int bits) : path_(path), bits_(bits) {
    out_.open(path, std::ios::binary | std::ios::trunc);
    if (!out_) throw std::runtime_error("could not create " + path);
    const std::vector<char> zeros(kHeaderBytes, 0);
    write(zeros.data(), zeros.size());
}

void QuantWriter::write(const void* bytes, std::size_t count) {
    out_.write(static_cast<const char*>(bytes), static_cast<std::streamsize>(count));
    if (!out_) throw std::runtime_error("could not write to " + path_ + "; is the disk full?");
    offset_ += count;
}

void QuantWriter::align() {
    const std::size_t pad = (64 - offset_ % 64) % 64;
    if (pad) {
        const std::vector<char> zeros(pad, 0);
        write(zeros.data(), pad);
    }
}

std::size_t QuantWriter::start_section() {
    align();
    return offset_;
}

void QuantWriter::add_index(const std::string& text) { index_.push_back(text); }

void QuantWriter::add_blob(const std::string& name, const std::string& text) {
    const std::size_t at = start_section();
    write(text.data(), text.size());
    std::ostringstream s;
    s << "{\"name\":\"" << name << "\",\"kind\":\"blob\",\"data\":[" << at << "," << text.size() << "]}";
    add_index(s.str());
}

void QuantWriter::add_floats(const std::string& name, const std::vector<float>& values) {
    const std::size_t at = start_section();
    write(values.data(), values.size() * sizeof(float));
    std::ostringstream s;
    s << "{\"name\":\"" << name << "\",\"kind\":\"floats\",\"count\":" << values.size() << ",\"data\":[" << at << ","
      << values.size() * sizeof(float) << "]}";
    add_index(s.str());
}

void QuantWriter::begin_matrix(const std::string& name, WeightFormat format, std::size_t rows, std::size_t cols) {
    if (in_matrix_) throw std::runtime_error("a matrix is already being written");
    in_matrix_ = true;
    matrix_name_ = name;
    matrix_format_ = format;
    matrix_rows_ = rows;
    matrix_cols_ = cols;
    matrix_data_offset_ = start_section();
    matrix_data_bytes_ = 0;
    matrix_scales_.clear();
    matrix_mins_.clear();
}

void QuantWriter::append_data(const void* bytes, std::size_t count) {
    write(bytes, count);
    matrix_data_bytes_ += count;
}

void QuantWriter::append_scales(const unsigned short* values, std::size_t count) {
    matrix_scales_.insert(matrix_scales_.end(), values, values + count);
}

void QuantWriter::append_mins(const unsigned short* values, std::size_t count) {
    matrix_mins_.insert(matrix_mins_.end(), values, values + count);
}

void QuantWriter::end_matrix() {
    if (!in_matrix_) throw std::runtime_error("no matrix is being written");
    in_matrix_ = false;
    std::ostringstream s;
    s << "{\"name\":\"" << matrix_name_ << "\",\"kind\":\"matrix\",\"format\":" << static_cast<int>(matrix_format_)
      << ",\"rows\":" << matrix_rows_ << ",\"cols\":" << matrix_cols_ << ",\"data\":[" << matrix_data_offset_ << ","
      << matrix_data_bytes_ << "]";
    if (matrix_format_ != WeightFormat::BF16) {
        const std::size_t at = start_section();
        write(matrix_scales_.data(), matrix_scales_.size() * 2);
        s << ",\"scales\":[" << at << "," << matrix_scales_.size() * 2 << "]";
    }
    if (matrix_format_ == WeightFormat::Q4) {
        const std::size_t at = start_section();
        write(matrix_mins_.data(), matrix_mins_.size() * 2);
        s << ",\"mins\":[" << at << "," << matrix_mins_.size() * 2 << "]";
    }
    s << "}";
    add_index(s.str());
    matrix_scales_.clear();
    matrix_scales_.shrink_to_fit();
    matrix_mins_.clear();
    matrix_mins_.shrink_to_fit();
}

void QuantWriter::finish() {
    if (finished_) return;
    if (in_matrix_) throw std::runtime_error("a matrix was left unfinished");
    const std::size_t index_offset = start_section();
    std::string text = "[";
    for (std::size_t i = 0; i < index_.size(); ++i) {
        if (i) text += ",";
        text += index_[i];
    }
    text += "]";
    write(text.data(), text.size());
    char header[kHeaderBytes] = {0};
    std::memcpy(header, kMagic, 8);
    const std::uint32_t version = kVersion;
    const std::uint32_t bits = static_cast<std::uint32_t>(bits_);
    const std::uint64_t io = index_offset;
    const std::uint64_t ib = text.size();
    std::memcpy(header + 8, &version, 4);
    std::memcpy(header + 12, &bits, 4);
    std::memcpy(header + 16, &io, 8);
    std::memcpy(header + 24, &ib, 8);
    out_.seekp(0);
    out_.write(header, sizeof(header));
    out_.flush();
    if (!out_) throw std::runtime_error("could not finish " + path_);
    out_.close();
    finished_ = true;
}

}
}
