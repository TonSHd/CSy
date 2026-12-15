#include "llm_gpu.hpp"
#include "ai_pool.hpp"
#include "llm_qfile.hpp"
#include "llm_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>

namespace csy {
namespace llm {

namespace {

constexpr std::size_t kMaxSharedBytes = 48 * 1024;

struct DevMat {
    void* data = nullptr;
    void* scales = nullptr;
    void* mins = nullptr;
    WeightFormat format = WeightFormat::BF16;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct GpuLayer {
    bool full = false;
    float* input_norm = nullptr;
    float* post_norm = nullptr;
    DevMat gate_up;
    DevMat down_proj;
    DevMat qkvz;
    DevMat ba;
    DevMat out_proj;
    float* conv = nullptr;
    float* dt_bias = nullptr;
    float* a_log = nullptr;
    float* gated_norm = nullptr;
    float* conv_state = nullptr;
    float* recurrent = nullptr;
    DevMat qkv;
    DevMat o_proj;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    unsigned short* key_cache = nullptr;
    unsigned short* value_cache = nullptr;
};

std::size_t round_up(std::size_t v, std::size_t m) { return (v + m - 1) / m * m; }

std::size_t device_cost(WeightFormat format, std::size_t rows, std::size_t cols) {
    std::size_t bytes = packed_data_bytes(format, rows, cols);
    const std::size_t groups = packed_scale_count(format, rows, cols);
    bytes += groups * 2;
    if (format == WeightFormat::Q4) bytes += groups * 2;
    return bytes;
}

class GpuModel : public Engine {
public:
    GpuModel(const std::string& path, const GpuOptions& options, QuantWriter* exporter = nullptr, bool progress = false,
             std::shared_ptr<QuantFile> opened = nullptr)
        : options_(options) {
        exporter_ = exporter;
        progress_ = progress;
        if (opened || (!exporter_ && QuantFile::looks_like(path))) {
            if (opened) {
                qfile_ = opened;
            } else {
                qfile_.reset(new QuantFile());
                qfile_->open(path);
            }
            options_.bits = qfile_->bits();
            config_ = parse_config(qfile_->blob("config.json"));
        } else {
            cpu_.load(path);
            config_ = cpu_.config();
        }
        if (options_.bits != 4 && options_.bits != 8 && options_.bits != 16) {
            throw std::runtime_error("the bits option must be 4, 8 or 16");
        }
        body_format_ = options_.bits == 16 ? WeightFormat::BF16 : (options_.bits == 8 ? WeightFormat::Q8 : WeightFormat::Q4);
        head_format_ = options_.bits == 16 ? WeightFormat::BF16 : WeightFormat::Q8;
        if (!exporter_) backend_ = options_.device == "emulate" ? make_emulated_backend() : make_cuda_backend();
        context_ = std::max<std::size_t>(1, std::min(options_.context, config_.max_context));
        const char* check = std::getenv("CSY_LLM_GPU_CHECK");
        check_ = check && *check && std::strcmp(check, "0") != 0;
        if (check_ && qfile_) throw std::runtime_error("CSY_LLM_GPU_CHECK needs the original checkpoint folder, not a quantized file");
        if (const char* tol = std::getenv("CSY_LLM_GPU_CHECK_TOL")) check_tolerance_ = std::atof(tol);
        threads_ = std::max(1u, aik::default_pool_threads());
        profile_ = backend_ && backend_->profiling();
        delta_regs_ = config_.lin_key_dim == 128 && config_.lin_value_dim == 128;
        if (config_.head_dim % 8 != 0) throw std::runtime_error("the GPU kernels need the attention head size to be a multiple of 8");
        try {
            build();
        } catch (...) {
            free_all();
            throw;
        }
    }

    ~GpuModel() override {
        print_profile();
        free_all();
    }

    void reset() override {
        cpu_.reset();
        position_ = 0;
        for (GpuLayer& l : layers_) {
            if (l.full) continue;
            backend_->clear(l.conv_state, config_.conv_dim() * (config_.conv_kernel - 1) * sizeof(float));
            backend_->clear(l.recurrent,
                            config_.lin_value_heads * config_.lin_key_dim * config_.lin_value_dim * sizeof(float));
        }
    }

    const std::vector<float>& step(long long token, bool want_logits) override {
        const Config& c = config_;
        if (token < 0 || static_cast<std::size_t>(token) >= embed_.rows) {
            throw std::runtime_error("token id " + std::to_string(token) + " is outside the embedding table");
        }
        if (position_ >= context_) {
            throw std::runtime_error("the context is full (" + std::to_string(context_) + " tokens); raise the context option");
        }
        if (check_) {
            trace_.clear();
            cpu_.set_trace(&trace_);
            cpu_.step(token, false);
            cpu_.set_trace(nullptr);
        }
        const int ctl[2] = {static_cast<int>(token), static_cast<int>(position_)};
        backend_->upload(ctl_, ctl, sizeof(ctl));
        launch_embed();
        for (std::size_t i = 0; i < c.layers; ++i) {
            run_layer(layers_[i]);
            if (check_) compare_layer(i);
        }
        ++position_;
        ++steps_;
        if (want_logits) {
            launch_rmsnorm(x_, final_norm_, h_, c.hidden, c.hidden, 1);
            gemv("head", head_, h_, nullptr, logits_dev_, false);
            backend_->download(logits_.data(), logits_dev_, logits_.size() * sizeof(float));
        }
        return logits_;
    }

    const std::vector<float>& feed(const std::vector<long long>& tokens) override {
        if (tokens.empty()) throw std::runtime_error("the model was given no tokens");
        if (tokens.size() > context_ - position_) {
            throw std::runtime_error("the context is full (" + std::to_string(context_) + " tokens); raise the context option");
        }
        for (long long t : tokens) {
            if (t < 0 || static_cast<std::size_t>(t) >= embed_.rows) {
                throw std::runtime_error("token id " + std::to_string(t) + " is outside the embedding table");
            }
        }
        std::size_t i = 0;
        while (i < tokens.size()) {
            const std::size_t n = std::min(batch_, tokens.size() - i);
            if (n == 1 || batch_ < 2 || check_) {
                for (std::size_t j = 0; j < n; ++j) step(tokens[i + j], i + j + 1 == tokens.size());
            } else {
                run_block(&tokens[i], n);
            }
            i += n;
        }
        return logits_;
    }

    std::size_t position() const override { return position_; }
    std::size_t context_capacity() const override { return context_; }
    std::size_t parameter_bytes() const override { return device_bytes_; }
    const Config& config() const override { return config_; }
    std::string describe() const override {
        return backend_->name() + ", " + std::to_string(options_.bits) + "-bit weights, context " + std::to_string(context_);
    }

private:
    struct ProfileRow {
        std::size_t launches = 0;
        double ms = 0.0;
        double bytes = 0.0;
    };

    void tally(const char* label, double bytes) {
        if (!profile_) return;
        ProfileRow& row = profile_rows_[label];
        ++row.launches;
        row.ms += backend_->last_kernel_ms();
        row.bytes += bytes;
    }

    void print_profile() {
        if (!profile_ || steps_ == 0) return;
        const double steps = static_cast<double>(steps_);
        double total = 0.0;
        std::fprintf(stderr, "gpu profile over %zu steps (per step)\n", steps_);
        std::fprintf(stderr, "  %-16s %9s %10s %10s %10s\n", "kernel group", "launches", "ms", "MB", "GB/s");
        for (const auto& kv : profile_rows_) {
            const ProfileRow& r = kv.second;
            total += r.ms;
            const double gbs = r.ms > 0 ? (r.bytes / 1e9) / (r.ms / 1e3) : 0.0;
            std::fprintf(stderr, "  %-16s %9.1f %10.3f %10.1f %10.1f\n", kv.first.c_str(), static_cast<double>(r.launches) / steps,
                         r.ms / steps, r.bytes / 1e6 / steps, gbs);
        }
        std::fprintf(stderr, "  %-16s %9s %10.3f\n", "total kernel ms", "", total / steps);
    }

    template <class T>
    T* device(std::size_t count) {
        const std::size_t bytes = std::max<std::size_t>(count * sizeof(T), 16);
        void* p = backend_->allocate(bytes);
        allocations_.push_back(p);
        device_bytes_ += bytes;
        backend_->clear(p, bytes);
        return static_cast<T*>(p);
    }

    float* device_floats(const std::vector<float>& v) {
        float* p = device<float>(v.size());
        backend_->upload(p, v.data(), v.size() * sizeof(float));
        return p;
    }

    void free_all() {
        if (!backend_) return;
        for (void* p : allocations_) backend_->release(p);
        allocations_.clear();
    }

    DevMat upload_matrix(const Matrix& m, WeightFormat format) { return upload_stack({&m}, format); }

    template <class Emit>
    void stream_stack(const std::vector<const Matrix*>& mats, WeightFormat format, std::size_t& total_rows, std::size_t& cols,
                      Emit&& emit) {
        cols = mats[0]->cols;
        total_rows = 0;
        std::size_t tallest = 0;
        for (const Matrix* m : mats) {
            if (m->cols != cols) throw std::runtime_error("stacked GPU matrices need the same column count");
            total_rows += m->rows;
            tallest = std::max(tallest, m->rows);
        }
        if (gemv_shared_bytes(static_cast<int>(format), cols) > kMaxSharedBytes) {
            throw std::runtime_error("a matrix with " + std::to_string(cols) + " columns is too wide for the GPU kernels");
        }
        if (cols % 8 != 0) throw std::runtime_error("GPU weights need the column count to be a multiple of 8");
        if (format != WeightFormat::BF16 && cols % kQuantGroup != 0) {
            throw std::runtime_error("quantized GPU weights need the column count to be a multiple of 32");
        }
        const std::size_t row_bytes = packed_data_bytes(format, 1, cols);
        const std::size_t row_groups = format == WeightFormat::BF16 ? 0 : cols / kQuantGroup;
        const std::size_t chunk_rows = std::max<std::size_t>(16, (std::size_t{48} << 20) / std::max<std::size_t>(row_bytes, 1));
        const std::size_t buffer_rows = std::min(chunk_rows, tallest);
        std::vector<unsigned char> data(row_bytes * buffer_rows);
        std::vector<unsigned short> scales(row_groups * buffer_rows);
        std::vector<unsigned short> mins(format == WeightFormat::Q4 ? scales.size() : 0);
        std::size_t offset = 0;
        for (const Matrix* mp : mats) {
            const Matrix& m = *mp;
            for (std::size_t r = 0; r < m.rows; r += chunk_rows) {
                const std::size_t end = std::min(m.rows, r + chunk_rows);
                pack_rows(m, r, end, format, data.data(), format == WeightFormat::BF16 ? nullptr : scales.data(),
                          format == WeightFormat::Q4 ? mins.data() : nullptr, threads_);
                emit(offset + r, end - r, data.data(), scales.data(), mins.data());
            }
            offset += m.rows;
        }
    }

    DevMat upload_stack(const std::vector<const Matrix*>& mats, WeightFormat format) {
        DevMat d;
        d.format = format;
        std::size_t rows = 0;
        std::size_t cols = 0;
        bool allocated = false;
        const std::size_t row_bytes = packed_data_bytes(format, 1, mats[0]->cols);
        const std::size_t row_groups = format == WeightFormat::BF16 ? 0 : mats[0]->cols / kQuantGroup;
        auto emit = [&](std::size_t at, std::size_t count, const unsigned char* data, const unsigned short* scales,
                        const unsigned short* mins) {
            if (!allocated) {
                allocated = true;
                std::size_t all_rows = 0;
                for (const Matrix* m : mats) all_rows += m->rows;
                d.rows = all_rows;
                d.cols = mats[0]->cols;
                d.data = device<unsigned char>(row_bytes * all_rows);
                if (format != WeightFormat::BF16) d.scales = device<unsigned short>(row_groups * all_rows);
                if (format == WeightFormat::Q4) d.mins = device<unsigned short>(row_groups * all_rows);
            }
            backend_->upload(static_cast<unsigned char*>(d.data) + at * row_bytes, data, count * row_bytes);
            if (format != WeightFormat::BF16) {
                backend_->upload(static_cast<unsigned char*>(d.scales) + at * row_groups * 2, scales, count * row_groups * 2);
            }
            if (format == WeightFormat::Q4) {
                backend_->upload(static_cast<unsigned char*>(d.mins) + at * row_groups * 2, mins, count * row_groups * 2);
            }
        };
        stream_stack(mats, format, rows, cols, emit);
        return d;
    }

    void export_stack(const std::string& name, const std::vector<const Matrix*>& mats, WeightFormat format) {
        std::size_t rows = 0;
        std::size_t cols = 0;
        std::size_t total = 0;
        for (const Matrix* m : mats) total += m->rows;
        exporter_->begin_matrix(name, format, total, mats[0]->cols);
        const std::size_t row_bytes = packed_data_bytes(format, 1, mats[0]->cols);
        const std::size_t row_groups = format == WeightFormat::BF16 ? 0 : mats[0]->cols / kQuantGroup;
        auto emit = [&](std::size_t, std::size_t count, const unsigned char* data, const unsigned short* scales,
                        const unsigned short* mins) {
            exporter_->append_data(data, count * row_bytes);
            if (format != WeightFormat::BF16) exporter_->append_scales(scales, count * row_groups);
            if (format == WeightFormat::Q4) exporter_->append_mins(mins, count * row_groups);
        };
        stream_stack(mats, format, rows, cols, emit);
        exporter_->end_matrix();
    }

    void upload_chunked(void* dst, const unsigned char* src, std::size_t bytes) {
        const std::size_t chunk = std::size_t{64} << 20;
        for (std::size_t at = 0; at < bytes; at += chunk) {
            backend_->upload(static_cast<unsigned char*>(dst) + at, src + at, std::min(chunk, bytes - at));
        }
    }

    DevMat upload_packed(const std::string& name, WeightFormat expected) {
        const QEntry* e = qfile_->find(name);
        if (!e || e->kind != QEntry::Matrix) throw std::runtime_error("the quantized file has no tensor " + name);
        if (e->format != expected) throw std::runtime_error("tensor " + name + " in the quantized file has an unexpected format");
        if (gemv_shared_bytes(static_cast<int>(e->format), e->cols) > kMaxSharedBytes) {
            throw std::runtime_error("a matrix with " + std::to_string(e->cols) + " columns is too wide for the GPU kernels");
        }
        DevMat d;
        d.format = e->format;
        d.rows = e->rows;
        d.cols = e->cols;
        d.data = device<unsigned char>(e->data_bytes);
        upload_chunked(d.data, e->data, e->data_bytes);
        if (e->format != WeightFormat::BF16) {
            d.scales = device<unsigned char>(e->scale_bytes);
            upload_chunked(d.scales, e->scales, e->scale_bytes);
        }
        if (e->format == WeightFormat::Q4) {
            d.mins = device<unsigned char>(e->min_bytes);
            upload_chunked(d.mins, e->mins, e->min_bytes);
        }
        return d;
    }

    float* upload_floats_from_file(const std::string& name) {
        const QEntry* e = qfile_->find(name);
        if (!e || e->kind != QEntry::Floats) throw std::runtime_error("the quantized file has no vector " + name);
        float* p = device<float>(e->count);
        upload_chunked(p, e->data, e->data_bytes);
        return p;
    }

    DevMat take_matrix(const std::string& name, WeightFormat format,
                       const std::function<std::vector<const Matrix*>()>& sources) {
        if (exporter_) {
            export_stack(name, sources(), format);
            return DevMat();
        }
        if (qfile_) return upload_packed(name, format);
        return upload_stack(sources(), format);
    }

    float* take_floats(const std::string& name, const std::function<const std::vector<float>&()>& source) {
        if (exporter_) {
            exporter_->add_floats(name, source());
            return nullptr;
        }
        if (qfile_) return upload_floats_from_file(name);
        return device_floats(source());
    }

    std::size_t estimate_checkpoint() const {
        const Config& c = config_;
        std::size_t estimate = device_cost(head_format_, cpu_.embed().rows, cpu_.embed().cols);
        if (cpu_.head().data != cpu_.embed().data) estimate += device_cost(head_format_, cpu_.head().rows, cpu_.head().cols);
        for (const LayerWeights& w : cpu_.layers()) {
            const Matrix* mats[] = {&w.gate_proj, &w.up_proj, &w.down_proj, &w.in_qkv, &w.in_z,
                                    &w.out_proj,  &w.q_proj,  &w.k_proj,    &w.v_proj, &w.o_proj};
            for (const Matrix* m : mats) {
                if (m->rows) estimate += device_cost(body_format_, m->rows, m->cols);
            }
            if (!w.full) estimate += device_cost(WeightFormat::BF16, w.in_b.rows, w.in_b.cols) * 2;
        }
        return estimate;
    }

    void check_memory() {
        const Config& c = config_;
        std::size_t estimate = qfile_ ? qfile_->tensor_bytes() : estimate_checkpoint();
        for (std::size_t i = 0; i < c.layers; ++i) {
            if (c.full_attention[i]) {
                estimate += context_ * c.kv_heads * c.head_dim * 2 * 2;
            } else {
                estimate += (c.lin_value_heads * c.lin_key_dim * c.lin_value_dim + c.conv_dim() * c.conv_kernel) * sizeof(float);
            }
        }
        estimate += c.heads * context_ * sizeof(float);
        const std::size_t tok_stride_estimate = c.heads * c.head_dim * 2 + 2 * c.kv_heads * c.head_dim;
        estimate += 16 * (2 * c.hidden + 2 * c.conv_dim() + 2 * c.value_dim() + 2 * c.lin_value_heads + tok_stride_estimate +
                          c.heads * c.head_dim + 2 * c.intermediate + c.heads * context_) * sizeof(float);
        const std::size_t reserve = std::size_t{48} << 20;
        const std::size_t available = backend_->free_bytes();
        if (available && estimate + reserve > available) {
            throw std::runtime_error("the model needs about " + std::to_string(estimate >> 20) + " MB of GPU memory but only " +
                                     std::to_string(available >> 20) +
                                     " MB are free; close other programs that use the GPU, or try bits 4 or a smaller context");
        }
    }

    void build() {
        const Config& c = config_;
        const bool from_checkpoint = !qfile_;
        if (!exporter_) check_memory();
        const std::vector<LayerWeights>* src = from_checkpoint ? &cpu_.layers() : nullptr;

        embed_ = take_matrix("embed", head_format_, [&] { return std::vector<const Matrix*>{&cpu_.embed()}; });
        const bool tied = from_checkpoint ? cpu_.head().data == cpu_.embed().data : qfile_->find("head") == nullptr;
        if (tied) head_ = embed_;
        else head_ = take_matrix("head", head_format_, [&] { return std::vector<const Matrix*>{&cpu_.head()}; });
        final_norm_ = take_floats("final_norm", [&]() -> const std::vector<float>& { return cpu_.final_norm(); });

        layers_.assign(c.layers, GpuLayer());
        for (std::size_t i = 0; i < c.layers; ++i) {
            const LayerWeights* w = from_checkpoint ? &(*src)[i] : nullptr;
            const std::string n = "L" + std::to_string(i) + ".";
            GpuLayer& l = layers_[i];
            l.full = c.full_attention[i];
            l.input_norm = take_floats(n + "input_norm", [&]() -> const std::vector<float>& { return w->input_norm; });
            l.post_norm = take_floats(n + "post_norm", [&]() -> const std::vector<float>& { return w->post_norm; });
            l.gate_up = take_matrix(n + "gate_up", body_format_, [&] { return std::vector<const Matrix*>{&w->gate_proj, &w->up_proj}; });
            l.down_proj = take_matrix(n + "down", body_format_, [&] { return std::vector<const Matrix*>{&w->down_proj}; });
            if (l.full) {
                l.qkv = take_matrix(n + "qkv", body_format_, [&] { return std::vector<const Matrix*>{&w->q_proj, &w->k_proj, &w->v_proj}; });
                l.o_proj = take_matrix(n + "o", body_format_, [&] { return std::vector<const Matrix*>{&w->o_proj}; });
                l.q_norm = take_floats(n + "q_norm", [&]() -> const std::vector<float>& { return w->q_norm; });
                l.k_norm = take_floats(n + "k_norm", [&]() -> const std::vector<float>& { return w->k_norm; });
                if (!exporter_) {
                    l.key_cache = device<unsigned short>(context_ * c.kv_heads * c.head_dim);
                    l.value_cache = device<unsigned short>(context_ * c.kv_heads * c.head_dim);
                }
            } else {
                l.qkvz = take_matrix(n + "qkvz", body_format_, [&] { return std::vector<const Matrix*>{&w->in_qkv, &w->in_z}; });
                l.ba = take_matrix(n + "ba", WeightFormat::BF16, [&] { return std::vector<const Matrix*>{&w->in_b, &w->in_a}; });
                l.out_proj = take_matrix(n + "out", body_format_, [&] { return std::vector<const Matrix*>{&w->out_proj}; });
                l.conv = take_floats(n + "conv", [&]() -> const std::vector<float>& { return w->conv; });
                l.dt_bias = take_floats(n + "dt_bias", [&]() -> const std::vector<float>& { return w->dt_bias; });
                l.a_log = take_floats(n + "a_log", [&]() -> const std::vector<float>& { return w->a_log; });
                l.gated_norm = take_floats(n + "gated_norm", [&]() -> const std::vector<float>& { return w->gated_norm; });
                if (!exporter_) {
                    l.conv_state = device<float>(c.conv_dim() * (c.conv_kernel - 1));
                    l.recurrent = device<float>(c.lin_value_heads * c.lin_key_dim * c.lin_value_dim);
                }
            }
            if (progress_) std::fprintf(stderr, "[csy] quantized layer %zu of %zu\n", i + 1, c.layers);
        }
        if (exporter_) return;

        const std::size_t hd = c.head_dim;
        x_ = device<float>(c.hidden);
        h_ = device<float>(c.hidden);
        qkv_ = device<float>(c.conv_dim() + c.value_dim());
        z_ = qkv_ + c.conv_dim();
        b_ = device<float>(2 * c.lin_value_heads);
        a_ = b_ + c.lin_value_heads;
        conv_out_ = device<float>(c.conv_dim());
        gated_ = device<float>(c.value_dim());
        qg_ = device<float>(c.heads * hd * 2 + 2 * c.kv_heads * hd);
        kk_ = qg_ + c.heads * hd * 2;
        vv_ = kk_ + c.kv_heads * hd;
        attn_ = device<float>(c.heads * hd);
        gate_ = device<float>(2 * c.intermediate);
        up_ = gate_ + c.intermediate;
        scores_ = device<float>(c.heads * context_);
        logits_dev_ = device<float>(head_.rows);
        ctl_ = device<int>(2);
        logits_.assign(head_.rows, 0.0f);

        batch_ = 16;
        if (const char* env = std::getenv("CSY_LLM_BATCH")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1 && v <= 16) batch_ = static_cast<std::size_t>(v);
        }
        const std::size_t tok_stride = c.heads * hd * 2 + 2 * c.kv_heads * hd;
        const std::size_t strides[] = {c.hidden, c.conv_dim() + c.value_dim(), 2 * c.lin_value_heads, c.value_dim(),
                                       tok_stride, c.heads * hd, 2 * c.intermediate, c.intermediate, c.conv_dim()};
        bool aligned = true;
        for (std::size_t v : strides) {
            if (v % 4 != 0) aligned = false;
        }
        if (c.hidden % 16 != 0 || c.intermediate % 16 != 0 || c.value_dim() % 16 != 0 || (c.heads * hd) % 16 != 0) aligned = false;
        if (!aligned) batch_ = 1;
        if (batch_ > 1) {
            xb_ = device<float>(batch_ * c.hidden);
            hb_ = device<float>(batch_ * c.hidden);
            qkvzb_ = device<float>(batch_ * (c.conv_dim() + c.value_dim()));
            bab_ = device<float>(batch_ * 2 * c.lin_value_heads);
            conv_outb_ = device<float>(batch_ * c.conv_dim());
            gatedb_ = device<float>(batch_ * c.value_dim());
            qkvhb_ = device<float>(batch_ * tok_stride);
            attnb_ = device<float>(batch_ * c.heads * hd);
            gub_ = device<float>(batch_ * 2 * c.intermediate);
            actb_ = device<float>(batch_ * c.intermediate);
            scoresb_ = device<float>(batch_ * c.heads * context_);
            tok_dev_ = device<int>(16);
        }

        const std::size_t half = c.rope_dim() / 2;
        std::vector<float> inv(half);
        for (std::size_t i = 0; i < half; ++i) {
            inv[i] = static_cast<float>(std::pow(c.rope_theta, -2.0 * static_cast<double>(i) / static_cast<double>(c.rope_dim())));
        }
        inv_freq_ = device_floats(inv);
        reset();
    }

    void launch_embed() {
        const unsigned block = backend_->block_size();
        const unsigned grid = static_cast<unsigned>((config_.hidden + block - 1) / block);
        backend_->launch(KernelId::Embed, grid, block, 0,
                         {KernelArg::pointer(embed_.data), KernelArg::pointer(embed_.scales), KernelArg::pointer(embed_.mins),
                          KernelArg::integer(static_cast<int>(embed_.format)), KernelArg::pointer(ctl_),
                          KernelArg::pointer(x_), KernelArg::integer(static_cast<int>(config_.hidden))});
        tally("embed", 0);
    }

    void launch_rmsnorm(const float* x, const float* w, float* out, std::size_t n, std::size_t stride, std::size_t slices) {
        backend_->launch(KernelId::Rmsnorm0, static_cast<unsigned>(slices), backend_->block_size(), 32 * sizeof(float),
                         {KernelArg::pointer(x), KernelArg::pointer(w), KernelArg::pointer(out),
                          KernelArg::integer(static_cast<int>(n)), KernelArg::integer(static_cast<int>(stride)),
                          KernelArg::real(config_.eps)});
        tally("rmsnorm", 0);
    }

    void gemv(const char* role, const DevMat& w, const float* x, const float* x2, float* y, bool accumulate) {
        const KernelId id = w.format == WeightFormat::BF16 ? KernelId::GemvBf16
                            : w.format == WeightFormat::Q8 ? KernelId::GemvQ8
                                                           : KernelId::GemvQ4;
        const unsigned block = backend_->block_size();
        const unsigned per_block = block / 32;
        const unsigned grid = static_cast<unsigned>((w.rows + per_block - 1) / per_block);
        backend_->launch(id, grid, block, gemv_shared_bytes(static_cast<int>(w.format), w.cols),
                         {KernelArg::pointer(w.data), KernelArg::pointer(w.scales), KernelArg::pointer(w.mins),
                          KernelArg::pointer(x), KernelArg::pointer(x2), KernelArg::pointer(y),
                          KernelArg::integer(static_cast<int>(w.rows)), KernelArg::integer(static_cast<int>(w.cols)),
                          KernelArg::integer(accumulate ? 1 : 0)});
        tally(role, static_cast<double>(device_cost(w.format, w.rows, w.cols)));
    }

    void run_mlp(const GpuLayer& l) {
        launch_rmsnorm(x_, l.post_norm, h_, config_.hidden, config_.hidden, 1);
        gemv("mlp.gate_up", l.gate_up, h_, nullptr, gate_, false);
        gemv("mlp.down", l.down_proj, gate_, up_, x_, true);
    }

    void run_linear(const GpuLayer& l) {
        const Config& c = config_;
        const unsigned block = backend_->block_size();
        launch_rmsnorm(x_, l.input_norm, h_, c.hidden, c.hidden, 1);
        gemv("linear.in", l.qkvz, h_, nullptr, qkv_, false);
        gemv("linear.small", l.ba, h_, nullptr, b_, false);
        backend_->launch(KernelId::ConvStep, static_cast<unsigned>((c.conv_dim() + block - 1) / block), block, 0,
                         {KernelArg::pointer(qkv_), KernelArg::pointer(l.conv_state), KernelArg::pointer(l.conv),
                          KernelArg::pointer(conv_out_), KernelArg::integer(static_cast<int>(c.conv_dim())),
                          KernelArg::integer(static_cast<int>(c.conv_kernel))});
        tally("conv", 0);
        const std::size_t shared = (2 * c.lin_key_dim + c.lin_value_dim + 32) * sizeof(float);
        if (delta_regs_) {
            backend_->launch(KernelId::DeltaStepRegs, static_cast<unsigned>(c.lin_value_heads), 128, shared,
                             {KernelArg::pointer(conv_out_), KernelArg::pointer(z_), KernelArg::pointer(b_),
                              KernelArg::pointer(l.a_log), KernelArg::pointer(l.dt_bias), KernelArg::pointer(l.gated_norm),
                              KernelArg::pointer(l.recurrent), KernelArg::pointer(gated_),
                              KernelArg::integer(static_cast<int>(c.lin_key_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_value_heads)), KernelArg::real(c.eps)});
        } else {
            const unsigned delta_block = static_cast<unsigned>(std::min<std::size_t>(block, round_up(c.lin_value_dim, 32)));
            backend_->launch(KernelId::DeltaStep, static_cast<unsigned>(c.lin_value_heads), delta_block, shared,
                             {KernelArg::pointer(conv_out_), KernelArg::pointer(z_), KernelArg::pointer(b_),
                              KernelArg::pointer(a_), KernelArg::pointer(l.a_log), KernelArg::pointer(l.dt_bias),
                              KernelArg::pointer(l.gated_norm), KernelArg::pointer(l.recurrent), KernelArg::pointer(gated_),
                              KernelArg::integer(static_cast<int>(c.lin_key_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_key_dim)),
                              KernelArg::integer(static_cast<int>(c.lin_value_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_value_dim)), KernelArg::real(c.eps)});
        }
        tally("delta", static_cast<double>(c.lin_value_heads * c.lin_key_dim * c.lin_value_dim * sizeof(float) * 2));
        gemv("linear.out", l.out_proj, gated_, nullptr, x_, true);
        run_mlp(l);
    }

    void run_full(const GpuLayer& l) {
        const Config& c = config_;
        const std::size_t hd = c.head_dim;
        const unsigned block = backend_->block_size();
        launch_rmsnorm(x_, l.input_norm, h_, c.hidden, c.hidden, 1);
        gemv("attn.qkv", l.qkv, h_, nullptr, qg_, false);
        launch_rmsnorm(qg_, l.q_norm, qg_, hd, 2 * hd, c.heads);
        launch_rmsnorm(kk_, l.k_norm, kk_, hd, hd, c.kv_heads);
        backend_->launch(KernelId::RopeCache, static_cast<unsigned>(c.heads + c.kv_heads), std::min(block, 128u), 0,
                         {KernelArg::pointer(qg_), KernelArg::pointer(kk_), KernelArg::pointer(vv_),
                          KernelArg::pointer(l.key_cache), KernelArg::pointer(l.value_cache),
                          KernelArg::pointer(inv_freq_), KernelArg::pointer(ctl_),
                          KernelArg::integer(static_cast<int>(c.heads)), KernelArg::integer(static_cast<int>(c.kv_heads)),
                          KernelArg::integer(static_cast<int>(hd)), KernelArg::integer(static_cast<int>(c.rope_dim()))});
        tally("rope", 0);
        backend_->launch(KernelId::AttnDecode, static_cast<unsigned>(c.heads), block, (hd + 32 + (block / 32) * hd) * sizeof(float),
                         {KernelArg::pointer(qg_), KernelArg::pointer(l.key_cache), KernelArg::pointer(l.value_cache),
                          KernelArg::pointer(scores_), KernelArg::pointer(attn_), KernelArg::pointer(ctl_),
                          KernelArg::integer(static_cast<int>(c.heads)), KernelArg::integer(static_cast<int>(c.kv_heads)),
                          KernelArg::integer(static_cast<int>(hd)), KernelArg::integer(static_cast<int>(context_))});
        tally("attn", static_cast<double>((position_ + 1) * c.kv_heads * hd * 2 * 2));
        gemv("attn.out", l.o_proj, attn_, nullptr, x_, true);
        run_mlp(l);
    }

    void run_layer(const GpuLayer& l) {
        if (l.full) run_full(l);
        else run_linear(l);
    }

    void gemm(const char* role, const DevMat& w, const float* x, std::size_t x_stride, const float* x2, float* y,
              std::size_t y_stride, bool accumulate, std::size_t n) {
        const KernelId id = w.format == WeightFormat::BF16 ? KernelId::GemmBf16
                            : w.format == WeightFormat::Q8 ? KernelId::GemmQ8
                                                           : KernelId::GemmQ4;
        unsigned block = backend_->block_size();
        std::size_t shared = n * 544 * sizeof(float);
        unsigned rows_per_block = block / 32;
        if (w.format != WeightFormat::BF16) {
            block = std::min(block, 128u);
            const std::size_t brows = static_cast<std::size_t>(block / 32) * 16;
            shared = brows * (w.format == WeightFormat::Q8 ? 140 : 84) + 16 * 136 * 2;
            rows_per_block = static_cast<unsigned>(brows);
        }
        const unsigned grid = static_cast<unsigned>((w.rows + rows_per_block - 1) / rows_per_block);
        backend_->launch(id, grid, block, shared,
                         {KernelArg::pointer(w.data), KernelArg::pointer(w.scales), KernelArg::pointer(w.mins),
                          KernelArg::pointer(x), KernelArg::pointer(x2), KernelArg::pointer(y),
                          KernelArg::integer(static_cast<int>(w.rows)), KernelArg::integer(static_cast<int>(w.cols)),
                          KernelArg::integer(accumulate ? 1 : 0), KernelArg::integer(static_cast<int>(n)),
                          KernelArg::integer(static_cast<int>(x_stride)), KernelArg::integer(static_cast<int>(y_stride))});
        tally(role, static_cast<double>(device_cost(w.format, w.rows, w.cols)));
    }

    void norm_batch(const float* x, const float* w, float* out, std::size_t width, std::size_t head_stride,
                    std::size_t heads, std::size_t batch_stride, std::size_t n) {
        backend_->launch(KernelId::RmsnormBatch, static_cast<unsigned>(n * heads), backend_->block_size(),
                         32 * sizeof(float),
                         {KernelArg::pointer(x), KernelArg::pointer(w), KernelArg::pointer(out),
                          KernelArg::integer(static_cast<int>(width)), KernelArg::integer(static_cast<int>(head_stride)),
                          KernelArg::integer(static_cast<int>(heads)), KernelArg::integer(static_cast<int>(batch_stride)),
                          KernelArg::real(config_.eps)});
        tally("b.rmsnorm", 0);
    }

    void block_mlp(const GpuLayer& l, std::size_t n) {
        const Config& c = config_;
        norm_batch(xb_, l.post_norm, hb_, c.hidden, c.hidden, 1, c.hidden, n);
        gemm("b.mlp.gate_up", l.gate_up, hb_, c.hidden, nullptr, gub_, 2 * c.intermediate, false, n);
        const unsigned block = backend_->block_size();
        const unsigned grid = static_cast<unsigned>((n * c.intermediate + block - 1) / block);
        backend_->launch(KernelId::SwigluBatch, grid, block, 0,
                         {KernelArg::pointer(gub_), KernelArg::pointer(actb_), KernelArg::integer(static_cast<int>(c.intermediate)),
                          KernelArg::integer(static_cast<int>(n))});
        tally("b.swiglu", 0);
        gemm("b.mlp.down", l.down_proj, actb_, c.intermediate, nullptr, xb_, c.hidden, true, n);
    }

    void block_linear(const GpuLayer& l, std::size_t n) {
        const Config& c = config_;
        const unsigned block = backend_->block_size();
        const std::size_t in_stride = c.conv_dim() + c.value_dim();
        norm_batch(xb_, l.input_norm, hb_, c.hidden, c.hidden, 1, c.hidden, n);
        gemm("b.linear.in", l.qkvz, hb_, c.hidden, nullptr, qkvzb_, in_stride, false, n);
        gemm("b.linear.small", l.ba, hb_, c.hidden, nullptr, bab_, 2 * c.lin_value_heads, false, n);
        backend_->launch(KernelId::ConvBatch, static_cast<unsigned>((c.conv_dim() + block - 1) / block), block, 0,
                         {KernelArg::pointer(qkvzb_), KernelArg::pointer(l.conv_state), KernelArg::pointer(l.conv),
                          KernelArg::pointer(conv_outb_), KernelArg::integer(static_cast<int>(c.conv_dim())),
                          KernelArg::integer(static_cast<int>(c.conv_kernel)), KernelArg::integer(static_cast<int>(n)),
                          KernelArg::integer(static_cast<int>(in_stride)), KernelArg::integer(static_cast<int>(c.conv_dim()))});
        tally("b.conv", 0);
        const std::size_t shared = (2 * c.lin_key_dim + c.lin_value_dim + 32) * sizeof(float);
        if (delta_regs_) {
            backend_->launch(KernelId::DeltaBatchRegs, static_cast<unsigned>(c.lin_value_heads), 128, shared,
                             {KernelArg::pointer(conv_outb_), KernelArg::pointer(qkvzb_ + c.conv_dim()),
                              KernelArg::pointer(bab_), KernelArg::pointer(l.a_log), KernelArg::pointer(l.dt_bias),
                              KernelArg::pointer(l.gated_norm), KernelArg::pointer(l.recurrent), KernelArg::pointer(gatedb_),
                              KernelArg::integer(static_cast<int>(c.lin_key_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_value_heads)), KernelArg::real(c.eps),
                              KernelArg::integer(static_cast<int>(n)), KernelArg::integer(static_cast<int>(c.conv_dim())),
                              KernelArg::integer(static_cast<int>(in_stride)),
                              KernelArg::integer(static_cast<int>(2 * c.lin_value_heads)),
                              KernelArg::integer(static_cast<int>(c.value_dim()))});
        } else {
            const unsigned delta_block = static_cast<unsigned>(std::min<std::size_t>(block, round_up(c.lin_value_dim, 32)));
            backend_->launch(KernelId::DeltaBatch, static_cast<unsigned>(c.lin_value_heads), delta_block, shared,
                             {KernelArg::pointer(conv_outb_), KernelArg::pointer(qkvzb_ + c.conv_dim()), KernelArg::pointer(bab_),
                              KernelArg::pointer(l.a_log), KernelArg::pointer(l.dt_bias), KernelArg::pointer(l.gated_norm),
                              KernelArg::pointer(l.recurrent), KernelArg::pointer(gatedb_),
                              KernelArg::integer(static_cast<int>(c.lin_key_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_key_dim)),
                              KernelArg::integer(static_cast<int>(c.lin_value_heads)),
                              KernelArg::integer(static_cast<int>(c.lin_value_dim)), KernelArg::real(c.eps),
                              KernelArg::integer(static_cast<int>(n)), KernelArg::integer(static_cast<int>(c.conv_dim())),
                              KernelArg::integer(static_cast<int>(in_stride)),
                              KernelArg::integer(static_cast<int>(2 * c.lin_value_heads)),
                              KernelArg::integer(static_cast<int>(c.value_dim()))});
        }
        tally("b.delta", 0);
        gemm("b.linear.out", l.out_proj, gatedb_, c.value_dim(), nullptr, xb_, c.hidden, true, n);
        block_mlp(l, n);
    }

    void block_full(const GpuLayer& l, std::size_t n) {
        const Config& c = config_;
        const std::size_t hd = c.head_dim;
        const unsigned block = backend_->block_size();
        const std::size_t tok_stride = c.heads * hd * 2 + 2 * c.kv_heads * hd;
        norm_batch(xb_, l.input_norm, hb_, c.hidden, c.hidden, 1, c.hidden, n);
        gemm("b.attn.qkv", l.qkv, hb_, c.hidden, nullptr, qkvhb_, tok_stride, false, n);
        norm_batch(qkvhb_, l.q_norm, qkvhb_, hd, 2 * hd, c.heads, tok_stride, n);
        norm_batch(qkvhb_ + c.heads * hd * 2, l.k_norm, qkvhb_ + c.heads * hd * 2, hd, hd, c.kv_heads, tok_stride, n);
        backend_->launch(KernelId::RopeBatch, static_cast<unsigned>(n * (c.heads + c.kv_heads)), std::min(block, 128u), 0,
                         {KernelArg::pointer(qkvhb_), KernelArg::pointer(l.key_cache), KernelArg::pointer(l.value_cache),
                          KernelArg::pointer(inv_freq_), KernelArg::pointer(ctl_),
                          KernelArg::integer(static_cast<int>(c.heads)), KernelArg::integer(static_cast<int>(c.kv_heads)),
                          KernelArg::integer(static_cast<int>(hd)), KernelArg::integer(static_cast<int>(c.rope_dim())),
                          KernelArg::integer(static_cast<int>(tok_stride))});
        tally("b.rope", 0);
        backend_->launch(KernelId::AttnBatch, static_cast<unsigned>(n * c.heads), block, (hd + 32 + (block / 32) * hd) * sizeof(float),
                         {KernelArg::pointer(qkvhb_), KernelArg::pointer(l.key_cache), KernelArg::pointer(l.value_cache),
                          KernelArg::pointer(scoresb_), KernelArg::pointer(attnb_), KernelArg::pointer(ctl_),
                          KernelArg::integer(static_cast<int>(c.heads)), KernelArg::integer(static_cast<int>(c.kv_heads)),
                          KernelArg::integer(static_cast<int>(hd)), KernelArg::integer(static_cast<int>(context_)),
                          KernelArg::integer(static_cast<int>(tok_stride))});
        tally("b.attn", 0);
        gemm("b.attn.out", l.o_proj, attnb_, c.heads * hd, nullptr, xb_, c.hidden, true, n);
        block_mlp(l, n);
    }

    void run_block(const long long* tokens, std::size_t n) {
        const Config& c = config_;
        int ids[16] = {0};
        for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<int>(tokens[i]);
        backend_->upload(tok_dev_, ids, sizeof(ids));
        const int ctl[2] = {0, static_cast<int>(position_)};
        backend_->upload(ctl_, ctl, sizeof(ctl));
        const unsigned block = backend_->block_size();
        const unsigned chunks = static_cast<unsigned>((c.hidden + block - 1) / block);
        backend_->launch(KernelId::EmbedBatch, static_cast<unsigned>(chunks * n), block, 0,
                         {KernelArg::pointer(embed_.data), KernelArg::pointer(embed_.scales), KernelArg::pointer(embed_.mins),
                          KernelArg::integer(static_cast<int>(embed_.format)), KernelArg::pointer(tok_dev_),
                          KernelArg::pointer(xb_), KernelArg::integer(static_cast<int>(c.hidden)),
                          KernelArg::integer(static_cast<int>(n))});
        tally("b.embed", 0);
        for (const GpuLayer& l : layers_) {
            if (l.full) block_full(l, n);
            else block_linear(l, n);
        }
        position_ += n;
        steps_ += n;
        launch_rmsnorm(xb_ + (n - 1) * c.hidden, final_norm_, h_, c.hidden, c.hidden, 1);
        gemv("head", head_, h_, nullptr, logits_dev_, false);
        backend_->download(logits_.data(), logits_dev_, logits_.size() * sizeof(float));
    }

    void compare_layer(std::size_t index) {
        std::vector<float> got(config_.hidden);
        backend_->download(got.data(), x_, got.size() * sizeof(float));
        const std::vector<float>& want = trace_[index];
        double worst = 0;
        double scale = 1.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            worst = std::max(worst, static_cast<double>(std::fabs(got[i] - want[i])));
            scale = std::max(scale, static_cast<double>(std::fabs(want[i])));
        }
        if (!(worst <= check_tolerance_ * scale)) {
            throw std::runtime_error("GPU check failed at layer " + std::to_string(index) + " (" +
                                     (layers_[index].full ? "full attention" : "delta rule") + "): largest difference " +
                                     std::to_string(worst) + " on a scale of " + std::to_string(scale) + " at position " +
                                     std::to_string(position_));
        }
    }

    GpuOptions options_;
    Model cpu_;
    std::shared_ptr<QuantFile> qfile_;
    QuantWriter* exporter_ = nullptr;
    bool progress_ = false;
    Config config_;
    std::unique_ptr<GpuBackend> backend_;
    WeightFormat body_format_ = WeightFormat::Q8;
    WeightFormat head_format_ = WeightFormat::Q8;
    std::size_t context_ = 0;
    std::size_t position_ = 0;
    std::size_t device_bytes_ = 0;
    unsigned threads_ = 1;
    bool check_ = false;
    bool profile_ = false;
    bool delta_regs_ = false;
    std::size_t steps_ = 0;
    std::map<std::string, ProfileRow> profile_rows_;
    double check_tolerance_ = 0.05;
    std::vector<std::vector<float>> trace_;
    std::vector<void*> allocations_;
    std::vector<GpuLayer> layers_;
    DevMat embed_;
    DevMat head_;
    float* final_norm_ = nullptr;
    float* x_ = nullptr;
    float* h_ = nullptr;
    float* qkv_ = nullptr;
    float* z_ = nullptr;
    float* b_ = nullptr;
    float* a_ = nullptr;
    float* conv_out_ = nullptr;
    float* gated_ = nullptr;
    float* qg_ = nullptr;
    float* kk_ = nullptr;
    float* vv_ = nullptr;
    float* attn_ = nullptr;
    float* gate_ = nullptr;
    float* up_ = nullptr;
    float* scores_ = nullptr;
    float* logits_dev_ = nullptr;
    float* inv_freq_ = nullptr;
    int* ctl_ = nullptr;
    std::size_t batch_ = 16;
    float* xb_ = nullptr;
    float* hb_ = nullptr;
    float* qkvzb_ = nullptr;
    float* bab_ = nullptr;
    float* conv_outb_ = nullptr;
    float* gatedb_ = nullptr;
    float* qkvhb_ = nullptr;
    float* attnb_ = nullptr;
    float* gub_ = nullptr;
    float* actb_ = nullptr;
    float* scoresb_ = nullptr;
    int* tok_dev_ = nullptr;
    std::vector<float> logits_;
};

}

std::unique_ptr<Engine> make_gpu_engine(const std::string& path, const GpuOptions& options) {
    return std::unique_ptr<Engine>(new GpuModel(path, options));
}

std::unique_ptr<Engine> make_gpu_engine_from_file(std::shared_ptr<QuantFile> file, const GpuOptions& options) {
    return std::unique_ptr<Engine>(new GpuModel(std::string(), options, nullptr, false, std::move(file)));
}

std::size_t export_quantized(const std::string& dir, const std::string& out, int bits, bool progress) {
    if (bits != 4 && bits != 8 && bits != 16) throw std::runtime_error("the bits option must be 4, 8 or 16");
    const std::filesystem::path base(dir);
    QuantWriter writer(out, bits);
    writer.add_blob("config.json", read_text_file((base / "config.json").string()));
    writer.add_blob("tokenizer.json", read_text_file((base / "tokenizer.json").string()));
    GpuOptions options;
    options.bits = bits;
    {
        GpuModel model(dir, options, &writer, progress);
    }
    writer.finish();
    return writer.bytes_written();
}

}
}
