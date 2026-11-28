#include "ai_args.hpp"
#include "ai_graph_model.hpp"
#include "ai_layers.hpp"
#include "ai_ops.hpp"
#include "media.hpp"
#include "value.hpp"
#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace {

namespace fs = std::filesystem;

constexpr std::uintmax_t kMaxMediaBytes = 1ULL << 30;
constexpr std::size_t kMaxVideoFrames = 100000;

[[noreturn]] void fail(const std::string& op, const std::string& message) {
    throw std::runtime_error("ai::" + op + " " + message);
}

std::string type_of(const std::vector<Value>& args, std::size_t index) {
    return index < args.size() ? args[index].type_name() : std::string("nothing");
}

std::string require_string(const std::vector<Value>& args, std::size_t index, const char* op, const char* what) {
    if (index >= args.size() || args[index].type != Value::Str || !args[index].str_val) {
        fail(op, std::string("expects ") + what + " to be a string, got " + type_of(args, index));
    }
    return *args[index].str_val;
}

std::string read_media(const std::string& path, const char* op) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) fail(op, "could not find the file " + path);
    const std::uintmax_t size = fs::file_size(path, ec);
    if (ec || size == 0) fail(op, "could not read " + path);
    if (size > kMaxMediaBytes) fail(op, path + " is larger than 1 GiB");
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(op, "could not read " + path);
    std::string bytes(static_cast<std::size_t>(size), '\0');
    in.read(&bytes[0], static_cast<std::streamsize>(size));
    if (!in) fail(op, "could not read " + path);
    return bytes;
}

Value int_value(std::size_t v) { return Value::make_int(static_cast<long long>(v)); }

Value shape_value(const std::vector<std::size_t>& shape) {
    std::vector<Value> out;
    for (const std::size_t d : shape) out.push_back(int_value(d));
    return Value::make_vec(std::move(out));
}

Value tensor_value(std::vector<double> data, const std::vector<std::size_t>& shape) {
    Value array = Value::make_f64_array(0);
    *array.f64_array_val = std::move(data);
    DictMap d;
    d["data"] = array;
    d["shape"] = shape_value(shape);
    return Value::make_dict(std::move(d));
}

struct Options {
    const Value* dict = nullptr;
    const char* op;
    std::set<std::string> used;

    const Value* find(const char* key) {
        used.insert(key);
        if (!dict) return nullptr;
        const auto it = dict->dict_val->find(key);
        return it == dict->dict_val->end() ? nullptr : &it->second;
    }
    std::size_t positive(const char* key, std::size_t fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type != Value::Int || v->int_val < 1) fail(op, std::string("expects ") + key + " to be a positive integer");
        return static_cast<std::size_t>(v->int_val);
    }
    double number(const char* key, double fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type == Value::Float) return v->float_val;
        if (v->type == Value::Int) return static_cast<double>(v->int_val);
        fail(op, std::string("expects ") + key + " to be a number");
    }
    bool boolean(const char* key, bool fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type != Value::Bool) fail(op, std::string("expects ") + key + " to be true or false");
        return v->bool_val;
    }
    std::string text(const char* key, const std::string& fallback) {
        const Value* v = find(key);
        if (!v) return fallback;
        if (v->type != Value::Str || !v->str_val) fail(op, std::string("expects ") + key + " to be a string");
        return *v->str_val;
    }
    std::vector<double> numbers(const char* key, bool& present) {
        std::vector<double> out;
        const Value* v = find(key);
        present = v != nullptr;
        if (!v) return out;
        if (v->type == Value::Float) out.push_back(v->float_val);
        else if (v->type == Value::Int) out.push_back(static_cast<double>(v->int_val));
        else if (v->type == Value::F64Array && v->f64_array_val) out = *v->f64_array_val;
        else if (v->type == Value::Vec && v->vec_val) {
            for (const Value& item : *v->vec_val) {
                if (item.type == Value::Float) out.push_back(item.float_val);
                else if (item.type == Value::Int) out.push_back(static_cast<double>(item.int_val));
                else fail(op, std::string("expects ") + key + " to hold numbers");
            }
        } else {
            fail(op, std::string("expects ") + key + " to be a number or a list of numbers");
        }
        for (const double x : out) {
            if (!std::isfinite(x)) fail(op, std::string("expects ") + key + " to hold finite numbers");
        }
        return out;
    }
    std::vector<std::size_t> sizes(const char* key, std::size_t count) {
        std::vector<std::size_t> out;
        const Value* v = find(key);
        if (!v) return out;
        if (v->type != Value::Vec || !v->vec_val || v->vec_val->size() != count) {
            fail(op, std::string("expects ") + key + " to be a list of " + std::to_string(count) + " positive integers");
        }
        for (const Value& item : *v->vec_val) {
            if (item.type != Value::Int || item.int_val < 1 || item.int_val > 100000) {
                fail(op, std::string("expects ") + key + " to hold positive integers up to 100000");
            }
            out.push_back(static_cast<std::size_t>(item.int_val));
        }
        return out;
    }
    void finish() {
        if (!dict) return;
        for (const auto& kv : *dict->dict_val) {
            if (!used.count(kv.first)) fail(op, "does not know the option '" + kv.first + "'");
        }
    }
};

Options options_of(const std::vector<Value>& args, std::size_t index, const char* op) {
    Options o;
    o.op = op;
    if (index < args.size()) {
        if (args[index].type != Value::Dict || !args[index].dict_val) fail(op, "expects options to be a dict");
        o.dict = &args[index];
    }
    return o;
}

media::Resize resize_mode(const std::string& name, const char* op) {
    if (name == "nearest") return media::Resize::Nearest;
    if (name == "bilinear") return media::Resize::Bilinear;
    if (name == "area") return media::Resize::Area;
    fail(op, "expects resize to be 'nearest', 'bilinear', or 'area'");
}

struct ImageRecipe {
    std::vector<std::size_t> size;
    media::Resize mode = media::Resize::Area;
    std::size_t channels = 0;
    std::vector<double> mean, stdev;
    bool hwc = false;
};

ImageRecipe read_recipe(Options& o, bool allow_layout) {
    ImageRecipe r;
    r.size = o.sizes("size", 2);
    r.mode = resize_mode(o.text("resize", "area"), o.op);
    const Value* c = o.find("channels");
    if (c) {
        if (c->type != Value::Int || (c->int_val != 1 && c->int_val != 3)) fail(o.op, "expects channels to be 1 or 3");
        r.channels = static_cast<std::size_t>(c->int_val);
    }
    bool present = false;
    r.mean = o.numbers("mean", present);
    r.stdev = o.numbers("std", present);
    for (const double s : r.stdev) {
        if (!(s > 0.0)) fail(o.op, "expects std to hold positive numbers");
    }
    if (allow_layout) {
        const std::string layout = o.text("layout", "chw");
        if (layout != "chw" && layout != "hwc") fail(o.op, "expects layout to be 'chw' or 'hwc'");
        r.hwc = layout == "hwc";
    }
    return r;
}

media::Image apply_recipe(const media::Image& source, const ImageRecipe& r, const char* op) {
    media::Image image = source;
    try {
        if (r.channels != 0) image = media::convert_channels(image, r.channels);
        if (!r.size.empty()) image = media::resize_image(image, r.size[0], r.size[1], r.mode);
    } catch (const std::runtime_error& e) {
        fail(op, e.what());
    }
    for (const std::vector<double>* list : {&r.mean, &r.stdev}) {
        if (list->size() > 1 && list->size() != image.channels) {
            fail(op, "expects mean and std to be one number or one number per channel (" + std::to_string(image.channels) + " here)");
        }
    }
    return image;
}

void append_image(std::vector<double>& out, const media::Image& image, const ImageRecipe& r) {
    const std::size_t c = image.channels;
    const auto at = [&](const std::vector<double>& list, std::size_t channel, double fallback) {
        if (list.empty()) return fallback;
        return list.size() == 1 ? list[0] : list[channel];
    };
    for (std::size_t k = 0; k < c; ++k) {
        const double mean = at(r.mean, k, 0.0), sd = at(r.stdev, k, 1.0);
        for (std::size_t i = 0; i < image.width * image.height; ++i) out.push_back((static_cast<double>(image.pixels[i * c + k]) - mean) / sd);
    }
}

std::vector<double> hwc_of(const media::Image& image, const ImageRecipe& r) {
    std::vector<double> out;
    const std::size_t c = image.channels;
    for (std::size_t i = 0; i < image.width * image.height; ++i) {
        for (std::size_t k = 0; k < c; ++k) {
            const double mean = r.mean.empty() ? 0.0 : (r.mean.size() == 1 ? r.mean[0] : r.mean[k]);
            const double sd = r.stdev.empty() ? 1.0 : (r.stdev.size() == 1 ? r.stdev[0] : r.stdev[k]);
            out.push_back((static_cast<double>(image.pixels[i * c + k]) - mean) / sd);
        }
    }
    return out;
}

media::Image load_image_file(const std::string& path, const char* op) {
    const std::string bytes = read_media(path, op);
    try {
        return media::decode_image(bytes);
    } catch (const std::runtime_error& e) {
        fail(op, path + ": " + e.what());
    }
}

media::Audio load_audio_file(const std::string& path, const char* op) {
    const std::string bytes = read_media(path, op);
    try {
        return media::decode_wav(bytes);
    } catch (const std::runtime_error& e) {
        fail(op, path + ": " + e.what());
    }
}

media::Video load_video_file(const std::string& path, const char* op) {
    const std::string bytes = read_media(path, op);
    try {
        if (bytes.compare(0, 9, "YUV4MPEG2") == 0) return media::decode_y4m(bytes);
        if (bytes.compare(0, 3, "GIF") == 0) {
            media::Animation anim = media::decode_gif(bytes);
            media::Video video;
            video.format = "gif";
            double total = 0.0;
            for (const double d : anim.delays) total += d;
            video.fps = total > 0.0 ? 1000.0 * static_cast<double>(anim.delays.size()) / total : 10.0;
            video.frames = std::move(anim.frames);
            return video;
        }
    } catch (const std::runtime_error& e) {
        fail(op, path + ": " + e.what());
    }
    fail(op, path + " is not a YUV4MPEG2 (.y4m) or GIF video; decode other formats to image frames and pass the list of frame files");
}

std::vector<std::size_t> pick_frames(std::size_t available, std::size_t wanted) {
    std::vector<std::size_t> out;
    if (wanted == 0) wanted = available;
    for (std::size_t i = 0; i < wanted; ++i) {
        out.push_back(std::min(available - 1, static_cast<std::size_t>((static_cast<double>(i) + 0.5) * static_cast<double>(available) / static_cast<double>(wanted))));
    }
    return out;
}

Value layer(const char* name, DictMap extra = DictMap()) {
    extra["layer"] = Value::make_str(name);
    return Value::make_dict(std::move(extra));
}

Value layer_with(const char* name, std::initializer_list<std::pair<const char*, Value>> items) {
    DictMap d;
    for (const auto& kv : items) d[kv.first] = kv.second;
    return layer(name, std::move(d));
}

std::size_t conv_out(std::size_t extent, std::size_t kernel, std::size_t stride, std::size_t pad) {
    return (extent + 2 * pad - kernel) / stride + 1;
}

std::vector<std::size_t> read_widths(Options& o, std::vector<std::size_t> fallback) {
    const Value* v = o.find("widths");
    if (!v) return fallback;
    if (v->type != Value::Vec || !v->vec_val || v->vec_val->empty() || v->vec_val->size() > 8) {
        fail(o.op, "expects widths to be a list of one to eight positive integers");
    }
    std::vector<std::size_t> out;
    for (const Value& item : *v->vec_val) {
        if (item.type != Value::Int || item.int_val < 1 || item.int_val > 4096) fail(o.op, "expects widths to hold positive integers up to 4096");
        out.push_back(static_cast<std::size_t>(item.int_val));
    }
    return out;
}

std::string read_act(Options& o) {
    const std::string act = o.text("act", "relu");
    if (act != "relu" && act != "sigmoid" && act != "tanh" && act != "gelu" && act != "silu" && act != "leaky_relu") {
        fail(o.op, "expects act to be 'relu', 'sigmoid', 'tanh', 'gelu', 'silu', or 'leaky_relu'");
    }
    return act;
}

Value plane_encoder(const std::vector<Value>& args, const char* op, bool audio) {
    if (args.size() != 1 || args[0].type != Value::Dict || !args[0].dict_val) fail(op, "expects a config dict");
    Options o{&args[0], op, {}};
    const std::vector<std::size_t> shape = o.sizes("shape", 3);
    if (shape.empty()) fail(op, "needs shape: [channels, height, width]" + std::string(audio ? " (use [1, mels, frames])" : ""));
    const std::size_t features = o.positive("features", 32);
    const std::vector<std::size_t> widths = read_widths(o, {8, 16});
    const std::string act = read_act(o);
    const bool norm = o.boolean("batch_norm", false);
    const std::size_t kernel = o.positive("kernel", 3);
    o.finish();
    std::vector<Value> layers;
    std::size_t h = shape[1], w = shape[2];
    const std::size_t pad = kernel / 2;
    for (const std::size_t width : widths) {
        if (h + 2 * pad < kernel || w + 2 * pad < kernel) fail(op, "the input " + std::to_string(shape[1]) + "x" + std::to_string(shape[2]) + " is too small for " + std::to_string(widths.size()) + " conv layers of kernel " + std::to_string(kernel));
        h = conv_out(h, kernel, 1, pad);
        w = conv_out(w, kernel, 1, pad);
        layers.push_back(layer_with("conv2d", {{"out_channels", int_value(width)}, {"kernel", int_value(kernel)}, {"padding", int_value(pad)}, {"act", Value::make_str(norm ? "linear" : act)}}));
        if (norm) {
            layers.push_back(layer("batch_norm"));
            layers.push_back(layer_with("activation", {{"act", Value::make_str(act)}}));
        }
        if (h >= 2 && w >= 2) {
            layers.push_back(layer_with("max_pool2d", {{"kernel", int_value(2)}}));
            h = (h - 2) / 2 + 1;
            w = (w - 2) / 2 + 1;
        }
    }
    layers.push_back(layer("flatten"));
    layers.push_back(layer_with("dense", {{"units", int_value(features)}, {"act", Value::make_str(act)}}));
    return Value::make_vec(std::move(layers));
}

}

void register_ai_media_builtins(VM& vm) {
    auto& builtins = vm.builtins_table();

    builtins["ai_image_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "image_info";
        if (args.size() != 1) fail(op, "expects (path)");
        const std::string path = require_string(args, 0, op, "path");
        const std::string bytes = read_media(path, op);
        media::Image image;
        std::size_t frames = 1;
        try {
            if (media::detect_image_format(bytes) == "gif") {
                media::Animation anim = media::decode_gif(bytes);
                frames = anim.frames.size();
                image = anim.frames.front();
            } else {
                image = media::decode_image(bytes);
            }
        } catch (const std::runtime_error& e) {
            fail(op, path + ": " + e.what());
        }
        DictMap d;
        d["format"] = Value::make_str(image.format);
        d["width"] = int_value(image.width);
        d["height"] = int_value(image.height);
        d["channels"] = int_value(image.channels);
        d["frames"] = int_value(frames);
        return Value::make_dict(std::move(d));
    };

    builtins["ai_image_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "image_load";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (path[, options])");
        const std::string path = require_string(args, 0, op, "path");
        Options o = options_of(args, 1, op);
        const ImageRecipe recipe = read_recipe(o, true);
        o.finish();
        const media::Image image = apply_recipe(load_image_file(path, op), recipe, op);
        std::vector<double> data;
        if (recipe.hwc) data = hwc_of(image, recipe);
        else append_image(data, image, recipe);
        const std::vector<std::size_t> shape = recipe.hwc ? std::vector<std::size_t>{image.height, image.width, image.channels}
                                                          : std::vector<std::size_t>{image.channels, image.height, image.width};
        Value out = tensor_value(std::move(data), shape);
        (*out.dict_val)["format"] = Value::make_str(image.format);
        return out;
    };

    builtins["ai_audio_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "audio_info";
        if (args.size() != 1) fail(op, "expects (path)");
        const media::Audio audio = load_audio_file(require_string(args, 0, op, "path"), op);
        DictMap d;
        d["format"] = Value::make_str(audio.format);
        d["rate"] = int_value(audio.rate);
        d["channels"] = int_value(audio.channels);
        d["frames"] = int_value(audio.frames());
        d["seconds"] = Value::make_float(static_cast<double>(audio.frames()) / static_cast<double>(audio.rate));
        return Value::make_dict(std::move(d));
    };

    builtins["ai_audio_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "audio_load";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (path[, options])");
        const std::string path = require_string(args, 0, op, "path");
        Options o = options_of(args, 1, op);
        const std::size_t rate = o.positive("rate", 0);
        const bool mono = o.boolean("mono", true);
        const std::size_t length = o.positive("frames", 0);
        o.finish();
        const media::Audio audio = load_audio_file(path, op);
        std::size_t out_rate = rate ? rate : audio.rate;
        std::vector<std::vector<double>> channels;
        try {
            if (mono) {
                channels.push_back(media::resample_audio(media::mono_mix(audio), audio.rate, out_rate));
            } else {
                for (std::size_t c = 0; c < audio.channels; ++c) {
                    std::vector<double> one(audio.frames());
                    for (std::size_t f = 0; f < one.size(); ++f) one[f] = audio.samples[f * audio.channels + c];
                    channels.push_back(media::resample_audio(one, audio.rate, out_rate));
                }
            }
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        std::size_t frames = length ? length : channels[0].size();
        std::vector<double> data;
        for (const auto& ch : channels) {
            for (std::size_t i = 0; i < frames; ++i) data.push_back(i < ch.size() ? ch[i] : 0.0);
        }
        Value out = tensor_value(std::move(data), {channels.size(), frames});
        (*out.dict_val)["rate"] = int_value(out_rate);
        return out;
    };

    builtins["ai_audio_features"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "audio_features";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (path_or_audio[, options])");
        Options o = options_of(args, 1, op);
        const std::size_t rate = o.positive("rate", 16000);
        media::MelOptions mel;
        mel.n_fft = o.positive("n_fft", 400);
        mel.hop = o.positive("hop", 160);
        mel.mels = o.positive("mels", 40);
        mel.f_min = o.number("f_min", 0.0);
        mel.f_max = o.number("f_max", 0.0);
        mel.eps = o.number("eps", 1e-10);
        mel.center = o.boolean("center", true);
        const std::size_t fixed = o.positive("frames", 0);
        const bool normalize = o.boolean("normalize", false);
        o.finish();
        if (!(mel.eps > 0.0)) fail(op, "expects eps to be positive");
        std::vector<double> mono;
        std::size_t source_rate = 0;
        if (args[0].type == Value::Str) {
            const media::Audio audio = load_audio_file(*args[0].str_val, op);
            mono = media::mono_mix(audio);
            source_rate = audio.rate;
        } else if (args[0].type == Value::Dict && args[0].dict_val) {
            const auto data = args[0].dict_val->find("data");
            const auto rate_it = args[0].dict_val->find("rate");
            const auto shape = args[0].dict_val->find("shape");
            if (data == args[0].dict_val->end() || rate_it == args[0].dict_val->end() || shape == args[0].dict_val->end() ||
                data->second.type != Value::F64Array || rate_it->second.type != Value::Int || rate_it->second.int_val < 1 ||
                shape->second.type != Value::Vec || !shape->second.vec_val || shape->second.vec_val->size() != 2) {
                fail(op, "expects audio from ai::audio_load (data, shape, rate)");
            }
            const std::size_t chans = static_cast<std::size_t>((*shape->second.vec_val)[0].int_val);
            const std::size_t frames = static_cast<std::size_t>((*shape->second.vec_val)[1].int_val);
            const std::vector<double>& samples = *data->second.f64_array_val;
            if (chans < 1 || samples.size() != chans * frames) fail(op, "expects audio from ai::audio_load (data, shape, rate)");
            mono.assign(frames, 0.0);
            for (std::size_t c = 0; c < chans; ++c) {
                for (std::size_t f = 0; f < frames; ++f) mono[f] += samples[c * frames + f] / static_cast<double>(chans);
            }
            source_rate = static_cast<std::size_t>(rate_it->second.int_val);
        } else {
            fail(op, "expects a path or audio from ai::audio_load, got " + type_of(args, 0));
        }
        std::size_t frames = 0;
        std::vector<double> features;
        try {
            mono = media::resample_audio(mono, source_rate, rate);
            features = media::log_mel(mono, rate, mel, frames);
        } catch (const std::runtime_error& e) {
            fail(op, e.what());
        }
        if (fixed && fixed != frames) {
            std::vector<double> fitted(mel.mels * fixed, std::log(mel.eps));
            for (std::size_t m = 0; m < mel.mels; ++m) {
                for (std::size_t f = 0; f < std::min(frames, fixed); ++f) fitted[m * fixed + f] = features[m * frames + f];
            }
            features = std::move(fitted);
            frames = fixed;
        }
        if (normalize) {
            double sum = 0.0, sq = 0.0;
            for (const double v : features) sum += v;
            const double mean = sum / static_cast<double>(features.size());
            for (const double v : features) sq += (v - mean) * (v - mean);
            const double sd = std::sqrt(sq / static_cast<double>(features.size()));
            for (double& v : features) v = (v - mean) / (sd > 1e-12 ? sd : 1.0);
        }
        Value out = tensor_value(std::move(features), {1, mel.mels, frames});
        (*out.dict_val)["rate"] = int_value(rate);
        (*out.dict_val)["frames"] = int_value(frames);
        return out;
    };

    builtins["ai_video_info"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "video_info";
        if (args.size() != 1) fail(op, "expects (path)");
        const media::Video video = load_video_file(require_string(args, 0, op, "path"), op);
        DictMap d;
        d["format"] = Value::make_str(video.format);
        d["frames"] = int_value(video.frames.size());
        d["width"] = int_value(video.frames[0].width);
        d["height"] = int_value(video.frames[0].height);
        d["channels"] = int_value(video.frames[0].channels);
        d["fps"] = Value::make_float(video.fps);
        return Value::make_dict(std::move(d));
    };

    builtins["ai_video_load"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "video_load";
        if (args.size() < 1 || args.size() > 2) fail(op, "expects (path_or_frame_paths[, options])");
        Options o = options_of(args, 1, op);
        const std::size_t wanted = o.positive("frames", 0);
        const ImageRecipe recipe = read_recipe(o, false);
        o.finish();
        std::vector<media::Image> frames;
        double fps = 0.0;
        if (args[0].type == Value::Str && args[0].str_val) {
            media::Video video = load_video_file(*args[0].str_val, op);
            frames = std::move(video.frames);
            fps = video.fps;
        } else if (args[0].type == Value::Vec && args[0].vec_val && !args[0].vec_val->empty()) {
            if (args[0].vec_val->size() > kMaxVideoFrames) fail(op, "cannot read more than " + std::to_string(kMaxVideoFrames) + " frame files");
            for (const Value& item : *args[0].vec_val) {
                if (item.type != Value::Str || !item.str_val) fail(op, "expects every frame path to be a string");
            }
            std::vector<std::size_t> picks = pick_frames(args[0].vec_val->size(), wanted);
            for (const std::size_t i : picks) frames.push_back(load_image_file(*(*args[0].vec_val)[i].str_val, op));
        } else {
            fail(op, "expects a .y4m or .gif path, or a list of frame image paths, got " + type_of(args, 0));
        }
        const std::size_t available = frames.size();
        std::vector<std::size_t> picks;
        if (args[0].type == Value::Str) picks = pick_frames(available, wanted);
        else for (std::size_t i = 0; i < available; ++i) picks.push_back(i);
        std::vector<media::Image> prepared;
        for (const std::size_t i : picks) {
            if (i < frames.size()) prepared.push_back(apply_recipe(frames[i], recipe, op));
        }
        const media::Image& first = prepared.front();
        for (const media::Image& f : prepared) {
            if (f.width != first.width || f.height != first.height || f.channels != first.channels) {
                fail(op, "the frames have different sizes or channel counts; set size and channels");
            }
        }
        const std::size_t c = first.channels, t = prepared.size();
        std::vector<double> data(c * t * first.width * first.height);
        for (std::size_t ti = 0; ti < t; ++ti) {
            std::vector<double> plane;
            append_image(plane, prepared[ti], recipe);
            for (std::size_t k = 0; k < c; ++k) {
                std::copy(plane.begin() + static_cast<std::ptrdiff_t>(k * first.width * first.height),
                          plane.begin() + static_cast<std::ptrdiff_t>((k + 1) * first.width * first.height),
                          data.begin() + static_cast<std::ptrdiff_t>((k * t + ti) * first.width * first.height));
            }
        }
        Value out = tensor_value(std::move(data), {c, t, first.height, first.width});
        (*out.dict_val)["fps"] = Value::make_float(fps);
        (*out.dict_val)["source_frames"] = int_value(args[0].type == Value::Str ? available : args[0].vec_val->size());
        return out;
    };

    builtins["ai_image_encoder"] = [](VM&, std::vector<Value>& args) -> Value { return plane_encoder(args, "image_encoder", false); };
    builtins["ai_audio_encoder"] = [](VM&, std::vector<Value>& args) -> Value { return plane_encoder(args, "audio_encoder", true); };

    builtins["ai_video_encoder"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "video_encoder";
        if (args.size() != 1 || args[0].type != Value::Dict || !args[0].dict_val) fail(op, "expects a config dict");
        Options o{&args[0], op, {}};
        const std::vector<std::size_t> shape = o.sizes("shape", 4);
        if (shape.empty()) fail(op, "needs shape: [channels, frames, height, width]");
        const std::size_t features = o.positive("features", 32);
        const std::vector<std::size_t> widths = read_widths(o, {8, 16});
        const std::string act = read_act(o);
        const bool norm = o.boolean("batch_norm", false);
        o.finish();
        std::vector<Value> layers;
        std::size_t t = shape[1], h = shape[2], w = shape[3];
        for (const std::size_t width : widths) {
            const std::size_t kt = std::min<std::size_t>(3, t);
            const std::size_t stride = h >= 4 && w >= 4 ? 2 : 1;
            const std::size_t stride_t = t >= 4 ? 2 : 1;
            const std::size_t pad_t = kt / 2;
            if (h + 2 < 3 || w + 2 < 3) fail(op, "the input is too small for the requested conv layers");
            layers.push_back(layer_with("conv3d", {{"out_channels", int_value(width)}, {"kernel", int_value(3)}, {"kernel_t", int_value(kt)},
                                                   {"stride", int_value(stride)}, {"stride_t", int_value(stride_t)}, {"padding", int_value(1)},
                                                   {"padding_t", int_value(pad_t)}, {"act", Value::make_str(norm ? "linear" : act)}}));
            if (norm) {
                layers.push_back(layer("batch_norm"));
                layers.push_back(layer_with("activation", {{"act", Value::make_str(act)}}));
            }
            t = conv_out(t, kt, stride_t, pad_t);
            h = conv_out(h, 3, stride, 1);
            w = conv_out(w, 3, stride, 1);
        }
        layers.push_back(layer("flatten"));
        layers.push_back(layer_with("dense", {{"units", int_value(features)}, {"act", Value::make_str(act)}}));
        return Value::make_vec(std::move(layers));
    };

    builtins["ai_text_encoder"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "text_encoder";
        if (args.size() != 1 || args[0].type != Value::Dict || !args[0].dict_val) fail(op, "expects a config dict");
        Options o{&args[0], op, {}};
        const std::size_t vocab = o.positive("vocab", 0);
        if (vocab == 0) fail(op, "needs vocab");
        const std::size_t dim = o.positive("dim", 32);
        const std::size_t heads = o.positive("heads", 2);
        const std::size_t blocks = o.positive("layers", 1);
        const std::size_t hidden = o.positive("hidden", dim * 2);
        const std::size_t features = o.positive("features", 32);
        const std::string act = read_act(o);
        o.finish();
        if (dim % heads != 0) fail(op, "heads must divide dim");
        if (blocks > 32) fail(op, "cannot build more than 32 blocks");
        std::vector<Value> layers;
        layers.push_back(layer_with("embedding", {{"vocab", int_value(vocab)}, {"dim", int_value(dim)}}));
        layers.push_back(layer("positional_encoding"));
        for (std::size_t i = 0; i < blocks; ++i) {
            layers.push_back(layer_with("transformer_block", {{"heads", int_value(heads)}, {"hidden", int_value(hidden)}}));
        }
        layers.push_back(layer_with("sequence_pool", {{"mode", Value::make_str("mean")}}));
        layers.push_back(layer_with("dense", {{"units", int_value(features)}, {"act", Value::make_str(act)}}));
        return Value::make_vec(std::move(layers));
    };

    builtins["ai_fusion_pack"] = [](VM&, std::vector<Value>& args) -> Value {
        constexpr const char* op = "fusion_pack";
        if (args.size() < 2 || args.size() > 3) fail(op, "expects (model_or_trainer, inputs[, masks])");
        if (args[1].type != Value::Dict || !args[1].dict_val) fail(op, "expects inputs to be a dict from branch name to data");
        if (args.size() == 3 && (args[2].type != Value::Dict || !args[2].dict_val)) fail(op, "expects masks to be a dict from branch name to 0/1 flags");
        const WeightsRef ref = ai_weights_of(args, 0, op, false);
        if (ref.spec.layers.empty() || ref.spec.layers[0].kind != aig::LayerSpec::Kernel || ref.spec.layers[0].op != aig::KernelKind::Fusion) {
            fail(op, "expects a model whose first layer is a fusion layer");
        }
        const aig::LayerSpec& fusion = ref.spec.layers[0];
        const std::size_t n = fusion.branches.size();
        for (const auto& kv : *args[1].dict_val) {
            if (std::find(fusion.labels.begin(), fusion.labels.end(), kv.first) == fusion.labels.end()) {
                fail(op, "inputs has '" + kv.first + "', which is not a branch of this model");
            }
        }
        if (args.size() == 3) {
            for (const auto& kv : *args[2].dict_val) {
                if (std::find(fusion.labels.begin(), fusion.labels.end(), kv.first) == fusion.labels.end()) {
                    fail(op, "masks has '" + kv.first + "', which is not a branch of this model");
                }
            }
        }
        const auto data_of = [&](const Value& v, const std::string& name) -> const std::vector<double>& {
            if (v.type == Value::F64Array && v.f64_array_val) return *v.f64_array_val;
            if (v.type == Value::Dict && v.dict_val) {
                const auto it = v.dict_val->find("data");
                if (it != v.dict_val->end() && it->second.type == Value::F64Array && it->second.f64_array_val) return *it->second.f64_array_val;
            }
            fail(op, "expects the data for '" + name + "' to be a f64_array or a dict with a data array");
        };
        std::size_t total_in = 0;
        for (std::size_t b = 0; b < n; ++b) total_in += fusion.geo[1 + 2 * b];
        std::size_t rows = 0;
        std::vector<const std::vector<double>*> parts(n, nullptr);
        for (std::size_t b = 0; b < n; ++b) {
            const auto it = args[1].dict_val->find(fusion.labels[b]);
            if (it == args[1].dict_val->end()) continue;
            parts[b] = &data_of(it->second, fusion.labels[b]);
            const std::size_t width = fusion.geo[1 + 2 * b];
            if (parts[b]->empty() || parts[b]->size() % width != 0) {
                fail(op, "the data for '" + fusion.labels[b] + "' has " + std::to_string(parts[b]->size()) + " values, which is not a multiple of its width " + std::to_string(width));
            }
            const std::size_t r = parts[b]->size() / width;
            if (rows != 0 && r != rows) fail(op, "the branches hold different row counts (" + std::to_string(rows) + " and " + std::to_string(r) + ")");
            rows = r;
        }
        if (rows == 0) fail(op, "needs data for at least one branch");
        const std::size_t row_width = total_in + n;
        std::vector<double> out(rows * row_width, 0.0);
        std::size_t offset = 0;
        for (std::size_t b = 0; b < n; ++b) {
            const std::size_t width = fusion.geo[1 + 2 * b];
            std::vector<double> flags(rows, parts[b] ? 1.0 : 0.0);
            if (args.size() == 3) {
                const auto it = args[2].dict_val->find(fusion.labels[b]);
                if (it != args[2].dict_val->end()) {
                    const Value& m = it->second;
                    if (m.type == Value::Bool) {
                        std::fill(flags.begin(), flags.end(), m.bool_val ? 1.0 : 0.0);
                    } else if (m.type == Value::F64Array && m.f64_array_val && m.f64_array_val->size() == rows) {
                        for (std::size_t r = 0; r < rows; ++r) {
                            const double f = (*m.f64_array_val)[r];
                            if (f != 0.0 && f != 1.0) fail(op, "the mask for '" + fusion.labels[b] + "' must hold only 0 and 1");
                            flags[r] = f;
                        }
                    } else {
                        fail(op, "the mask for '" + fusion.labels[b] + "' must be true, false, or a f64_array with one 0/1 flag per row");
                    }
                    if (!parts[b]) {
                        for (const double f : flags) {
                            if (f != 0.0) fail(op, "the mask for '" + fusion.labels[b] + "' marks rows present, but inputs has no data for it");
                        }
                    }
                }
            }
            for (std::size_t r = 0; r < rows; ++r) {
                if (flags[r] != 0.0 && parts[b]) {
                    std::copy(parts[b]->begin() + static_cast<std::ptrdiff_t>(r * width), parts[b]->begin() + static_cast<std::ptrdiff_t>((r + 1) * width),
                              out.begin() + static_cast<std::ptrdiff_t>(r * row_width + offset));
                }
                out[r * row_width + total_in + b] = flags[r];
            }
            offset += width;
        }
        Value result = Value::make_f64_array(0);
        *result.f64_array_val = std::move(out);
        return result;
    };
}

}
