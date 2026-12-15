#include "builtins_data.hpp"
#include "vm.hpp"
#include "value.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace csy {

namespace {

using Args = std::vector<Value>;

const double kNaN = std::numeric_limits<double>::quiet_NaN();

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

bool is_num(const Value& v) {
    return v.type == Value::Int || v.type == Value::Float;
}

double as_double(const Value& v, const std::string& who) {
    if (v.type == Value::Int) return static_cast<double>(v.int_val);
    if (v.type == Value::Float) return v.float_val;
    if (v.type == Value::None) return kNaN;
    fail(who + " expects numbers but found " + v.type_name());
}

long long as_whole(const Value& v, const std::string& who) {
    if (v.type == Value::Int) return v.int_val;
    fail(who + " expects an integer but got " + v.type_name());
}

const std::string& as_text(const Value& v, const char* who) {
    if (v.type != Value::Str) fail(std::string(who) + " expects a string but got " + v.type_name());
    return *v.str_val;
}

const std::string& as_text(const Value& v, const std::string& who) {
    if (v.type != Value::Str) fail(who + " expects a string but got " + v.type_name());
    return *v.str_val;
}

void arity(const Args& a, size_t lo, size_t hi, const std::string& who, const std::string& usage) {
    if (a.size() < lo || a.size() > hi) fail(who + " expects " + usage);
}

Value call_fn(VM& vm, const Value& f, std::vector<Value> call_args, const std::string& who) {
    if (f.type != Value::Func || !f.func_val) fail(who + " expects a function as an argument");
    if (f.func_val->is_native) return f.func_val->native(vm, call_args);
    return vm.call_function(f.func_val->func_index, call_args, f.func_val->upvalues);
}

bool is_missing(const Value& v) {
    return v.type == Value::None || (v.type == Value::Float && std::isnan(v.float_val));
}

size_t col_len(const Value& c, const std::string& who) {
    switch (c.type) {
        case Value::Vec: return c.vec_val->size();
        case Value::F64Array: return c.f64_array_val->size();
        case Value::I64Array: return c.i64_array_val->size();
        default: fail(who + " expects a vector or array but got " + c.type_name());
    }
}

Value cell_at(const Value& c, size_t i) {
    switch (c.type) {
        case Value::Vec: return (*c.vec_val)[i];
        case Value::F64Array: return Value::make_float((*c.f64_array_val)[i]);
        default: return Value::make_int((*c.i64_array_val)[i]);
    }
}

std::vector<double> doubles_of(const Value& c, const std::string& who) {
    std::vector<double> out;
    if (c.type == Value::F64Array) return *c.f64_array_val;
    if (c.type == Value::I64Array) {
        out.reserve(c.i64_array_val->size());
        for (long long x : *c.i64_array_val) out.push_back(static_cast<double>(x));
        return out;
    }
    if (c.type == Value::Vec) {
        out.reserve(c.vec_val->size());
        for (const auto& v : *c.vec_val) out.push_back(as_double(v, who));
        return out;
    }
    fail(who + " expects a vector or array of numbers but got " + c.type_name());
}

std::vector<double> present(const std::vector<double>& v) {
    std::vector<double> out;
    out.reserve(v.size());
    for (double x : v) if (!std::isnan(x)) out.push_back(x);
    return out;
}

Value f64_value(const std::vector<double>& v) {
    Value out = Value::make_f64_array(v.size());
    for (size_t i = 0; i < v.size(); i++) (*out.f64_array_val)[i] = v[i];
    return out;
}

bool numeric_column(const Value& c) {
    if (c.type == Value::F64Array || c.type == Value::I64Array) return true;
    if (c.type != Value::Vec) return false;
    bool any = false;
    for (const auto& v : *c.vec_val) {
        if (is_num(v)) any = true;
        else if (v.type != Value::None) return false;
    }
    return any;
}

Value pack_column(const std::vector<Value>& cells) {
    bool all_numbers = true;
    bool any_float = false;
    bool any_number = false;
    for (const auto& v : cells) {
        if (v.type == Value::Float) { any_float = true; any_number = true; }
        else if (v.type == Value::Int) any_number = true;
        else if (v.type != Value::None) all_numbers = false;
    }
    if (all_numbers && any_number && any_float) {
        Value out = Value::make_f64_array(cells.size());
        for (size_t i = 0; i < cells.size(); i++) (*out.f64_array_val)[i] = as_double(cells[i], "column");
        return out;
    }
    return Value::make_vec(cells);
}

Value take_rows(const Value& c, const std::vector<long long>& idx) {
    if (c.type == Value::F64Array) {
        Value out = Value::make_f64_array(idx.size());
        for (size_t i = 0; i < idx.size(); i++)
            (*out.f64_array_val)[i] = idx[i] < 0 ? kNaN : (*c.f64_array_val)[static_cast<size_t>(idx[i])];
        return out;
    }
    if (c.type == Value::I64Array) {
        bool gap = false;
        for (long long i : idx) if (i < 0) gap = true;
        if (!gap) {
            Value out = Value::make_i64_array(idx.size());
            for (size_t i = 0; i < idx.size(); i++) (*out.i64_array_val)[i] = (*c.i64_array_val)[static_cast<size_t>(idx[i])];
            return out;
        }
        std::vector<Value> cells;
        for (long long i : idx) cells.push_back(i < 0 ? Value::make_none() : Value::make_int((*c.i64_array_val)[static_cast<size_t>(i)]));
        return Value::make_vec(std::move(cells));
    }
    std::vector<Value> cells;
    cells.reserve(idx.size());
    for (long long i : idx) cells.push_back(i < 0 ? Value::make_none() : (*c.vec_val)[static_cast<size_t>(i)]);
    return Value::make_vec(std::move(cells));
}

struct Table {
    std::vector<std::string> names;
    std::vector<Value> cols;
    size_t rows = 0;

    int index_of(const std::string& name) const {
        for (size_t i = 0; i < names.size(); i++) if (names[i] == name) return static_cast<int>(i);
        return -1;
    }
    const Value& column(const std::string& name, std::string who) const {
        const int i = index_of(name);
        if (i < 0) fail(who + ": the table has no column '" + name + "' (columns are " + joined() + ")");
        return cols[static_cast<size_t>(i)];
    }
    std::string joined() const {
        std::string out;
        for (size_t i = 0; i < names.size(); i++) out += (i ? ", " : "") + names[i];
        return out.empty() ? "none" : out;
    }
};

bool is_table(const Value& v) {
    if (v.type != Value::Dict) return false;
    return v.dict_val->count("names") > 0 && v.dict_val->count("columns") > 0 && v.dict_val->count("rows") > 0;
}

Table read_table(const Value& v, const std::string& who) {
    if (!is_table(v)) fail(who + " expects a table, like the result of bc::load_csv, bc::load_parquet or data::table");
    const DictMap& d = *v.dict_val;
    const Value& names = d.find("names")->second;
    const Value& cols = d.find("columns")->second;
    if (names.type != Value::Vec || cols.type != Value::Dict) fail(who + ": the table is malformed");
    Table t;
    for (const auto& n : *names.vec_val) {
        const std::string& name = as_text(n, who);
        auto it = cols.dict_val->find(name);
        if (it == cols.dict_val->end()) fail(who + ": the table lists column '" + name + "' but does not contain it");
        t.names.push_back(name);
        t.cols.push_back(it->second);
    }
    const Value& rows = d.find("rows")->second;
    t.rows = rows.type == Value::Int ? static_cast<size_t>(rows.int_val) : 0;
    for (size_t i = 0; i < t.cols.size(); i++) {
        if (col_len(t.cols[i], who) != t.rows)
            fail(who + ": column '" + t.names[i] + "' has " + std::to_string(col_len(t.cols[i], who)) + " values but the table has " +
                 std::to_string(t.rows) + " rows");
    }
    return t;
}

Value make_table(const Table& t) {
    std::vector<Value> names;
    DictMap cols;
    for (size_t i = 0; i < t.names.size(); i++) {
        names.push_back(Value::make_str(t.names[i]));
        cols.emplace(t.names[i], t.cols[i]);
    }
    DictMap d;
    d.emplace("names", Value::make_vec(std::move(names)));
    d.emplace("rows", Value::make_int(static_cast<long long>(t.rows)));
    d.emplace("columns", Value::make_dict(std::move(cols)));
    return Value::make_dict(std::move(d));
}

Table take_table(const Table& t, const std::vector<long long>& idx) {
    Table out;
    out.names = t.names;
    out.rows = idx.size();
    for (const auto& c : t.cols) out.cols.push_back(take_rows(c, idx));
    return out;
}

std::vector<std::string> name_list(const Value& v, const std::string& who) {
    std::vector<std::string> out;
    if (v.type == Value::Str) {
        out.push_back(*v.str_val);
    } else if (v.type == Value::Vec) {
        for (const auto& x : *v.vec_val) out.push_back(as_text(x, who));
    } else {
        fail(who + " expects a column name or a vector of column names");
    }
    return out;
}

std::string key_of(const Value& v) {
    char buf[64];
    switch (v.type) {
        case Value::Int:
            return "i:" + std::to_string(v.int_val);
        case Value::Float:
            if (std::isnan(v.float_val)) return "z:";
            if (std::fabs(v.float_val) < 9.2e18 && v.float_val == std::floor(v.float_val))
                return "i:" + std::to_string(static_cast<long long>(v.float_val));
            std::snprintf(buf, sizeof buf, "n:%.17g", v.float_val);
            return buf;
        case Value::Str: return "s:" + *v.str_val;
        case Value::Bool: return v.is_truthy() ? "b:1" : "b:0";
        case Value::None: return "z:";
        default: return "o:" + v.to_display();
    }
}

int compare_cells(const Value& a, const Value& b) {
    const bool ma = is_missing(a);
    const bool mb = is_missing(b);
    if (ma || mb) return ma == mb ? 0 : (ma ? 1 : -1);
    if (is_num(a) && is_num(b)) {
        if (a.type == Value::Int && b.type == Value::Int) return a.int_val < b.int_val ? -1 : (a.int_val > b.int_val ? 1 : 0);
        const double x = as_double(a, "sort");
        const double y = as_double(b, "sort");
        return x < y ? -1 : (x > y ? 1 : 0);
    }
    if (a.type == Value::Str && b.type == Value::Str) {
        const int c = a.str_val->compare(*b.str_val);
        return c < 0 ? -1 : (c > 0 ? 1 : 0);
    }
    if (a.type == Value::Bool && b.type == Value::Bool) return static_cast<int>(a.is_truthy()) - static_cast<int>(b.is_truthy());
    fail("cannot order " + a.type_name() + " against " + b.type_name() + " in one column");
}

std::string number_text(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

std::string cell_text(const Value& v) {
    if (v.type == Value::Float) return number_text(v.float_val);
    if (v.type == Value::None) return "";
    if (v.type == Value::Str) return *v.str_val;
    return v.to_display();
}

double quantile_of(std::vector<double> d, double q, const std::string& who) {
    if (!std::isfinite(q) || q < 0.0 || q > 1.0) fail(who + " needs a quantile between 0 and 1");
    d = present(d);
    if (d.empty()) return kNaN;
    const double pos = q * static_cast<double>(d.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    std::nth_element(d.begin(), d.begin() + lo, d.end());
    const double a = d[lo];
    if (lo == hi) return a;
    const double b = *std::min_element(d.begin() + hi, d.end());
    if (a == b) return a;
    const double fraction = pos - static_cast<double>(lo);
    if (std::signbit(a) != std::signbit(b) || !std::isfinite(a) || !std::isfinite(b))
        return a * (1.0 - fraction) + b * fraction;
    return a + (b - a) * fraction;
}

double mean_of(const std::vector<double>& d) {
    if (d.empty()) return kNaN;
    double s = 0;
    for (double x : d) s += x;
    return s / static_cast<double>(d.size());
}

double variance_of(const std::vector<double>& d, int ddof) {
    if (d.size() <= static_cast<size_t>(ddof)) return kNaN;
    const double m = mean_of(d);
    double s = 0;
    for (double x : d) s += (x - m) * (x - m);
    return s / static_cast<double>(d.size() - static_cast<size_t>(ddof));
}

Value aggregate(const std::string& how, const std::vector<Value>& cells, const std::string& who) {
    if (how == "count") {
        long long n = 0;
        for (const auto& c : cells) if (!is_missing(c)) n++;
        return Value::make_int(n);
    }
    if (how == "first") return cells.empty() ? Value::make_none() : cells.front();
    if (how == "last") return cells.empty() ? Value::make_none() : cells.back();
    if (how == "nunique") {
        std::unordered_set<std::string> seen;
        for (const auto& c : cells) if (!is_missing(c)) seen.insert(key_of(c));
        return Value::make_int(static_cast<long long>(seen.size()));
    }
    bool all_int = !cells.empty();
    std::vector<double> d;
    long long int_sum = 0;
    long long int_min = 0;
    long long int_max = 0;
    bool int_overflow = false;
    bool first_int = true;
    for (const auto& c : cells) {
        if (is_missing(c)) continue;
        if (!is_num(c)) fail(who + ": '" + how + "' needs a numeric column but found " + c.type_name());
        if (c.type != Value::Int) all_int = false;
        d.push_back(as_double(c, who));
        if (c.type == Value::Int) {
            if (__builtin_add_overflow(int_sum, c.int_val, &int_sum)) int_overflow = true;
            if (first_int) { int_min = int_max = c.int_val; first_int = false; }
            else { int_min = std::min(int_min, c.int_val); int_max = std::max(int_max, c.int_val); }
        }
    }
    if (d.empty()) all_int = false;
    if (how == "sum") {
        if (all_int) {
            if (int_overflow) fail(who + ": the integer sum does not fit in 64 bits; convert the column to floats first");
            return Value::make_int(int_sum);
        }
        double s = 0;
        for (double x : d) s += x;
        return Value::make_float(s);
    }
    if (how == "min" || how == "max") {
        if (d.empty()) return Value::make_float(kNaN);
        if (all_int) return Value::make_int(how == "min" ? int_min : int_max);
        return Value::make_float(how == "min" ? *std::min_element(d.begin(), d.end()) : *std::max_element(d.begin(), d.end()));
    }
    if (how == "mean") return Value::make_float(mean_of(d));
    if (how == "median") return Value::make_float(quantile_of(d, 0.5, who));
    if (how == "std") return Value::make_float(std::sqrt(variance_of(d, 1)));
    if (how == "var") return Value::make_float(variance_of(d, 1));
    fail(who + ": unknown aggregation '" + how + "' (use sum, mean, min, max, count, median, std, var, first, last or nunique)");
}

size_t char_prefix_bytes(const std::string& s, size_t chars) {
    size_t at = 0;
    while (chars > 0 && at < s.size()) {
        at += utf8_step(s, at);
        chars--;
    }
    return at;
}

std::string xml_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

std::vector<double> nice_ticks(double lo, double hi, int target) {
    std::vector<double> out;
    if (!(hi > lo)) {
        out.push_back(lo);
        return out;
    }
    const double span = hi - lo;
    const double raw = span / std::max(1, target);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double norm = raw / mag;
    const double step = (norm < 1.5 ? 1.0 : norm < 3.5 ? 2.0 : norm < 7.5 ? 5.0 : 10.0) * mag;
    for (double v = std::ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push_back(std::fabs(v) < step * 1e-9 ? 0.0 : v);
    return out;
}

struct PlotOptions {
    std::string title;
    std::string xlabel;
    std::string ylabel;
    int width = 640;
    int height = 400;
};

PlotOptions read_options(const Args& a, size_t at, const std::string& who) {
    PlotOptions o;
    if (a.size() <= at || a[at].type == Value::None) return o;
    if (a[at].type != Value::Dict) fail(who + " expects options as a dict like {\"title\": \"Sales\"}");
    for (const auto& kv : *a[at].dict_val) {
        const std::string& k = kv.first;
        const Value& v = kv.second;
        if (k == "title") o.title = as_text(v, who);
        else if (k == "xlabel") o.xlabel = as_text(v, who);
        else if (k == "ylabel") o.ylabel = as_text(v, who);
        else if (k == "width" || k == "height") {
            const long long n = as_whole(v, who);
            if (n < 200 || n > 4000) fail(who + " needs a " + k + " between 200 and 4000");
            (k == "width" ? o.width : o.height) = static_cast<int>(n);
        } else {
            fail(who + " does not know the option '" + k + "' (use title, xlabel, ylabel, width, height)");
        }
    }
    return o;
}

const char* kPalette[] = {"#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7"};

struct Frame {
    double left = 64, right = 0, top = 44, bottom = 0;
    double xlo = 0, xhi = 1, ylo = 0, yhi = 1;
    double px(double x) const { return left + (x - xlo) / (xhi - xlo) * (right - left); }
    double py(double y) const { return bottom - (y - ylo) / (yhi - ylo) * (bottom - top); }
};

std::string fmt(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f", v);
    return buf;
}

void begin_svg(std::ostringstream& out, const PlotOptions& o, Frame& f) {
    f.right = o.width - 24;
    f.bottom = o.height - 56;
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << o.width << "\" height=\"" << o.height << "\" viewBox=\"0 0 "
        << o.width << " " << o.height << "\" font-family=\"sans-serif\" font-size=\"12\">\n";
    out << "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n";
    if (!o.title.empty())
        out << "<text x=\"" << o.width / 2 << "\" y=\"26\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"bold\">" << xml_escape(o.title) << "</text>\n";
}

void draw_axes(std::ostringstream& out, const PlotOptions& o, const Frame& f, bool numeric_x, const std::vector<std::string>* categories, bool integer_y = false) {
    for (double t : nice_ticks(f.ylo, f.yhi, 6)) {
        if (integer_y && std::fabs(t - std::round(t)) > 1e-9) continue;
        const double y = f.py(t);
        out << "<line x1=\"" << fmt(f.left) << "\" y1=\"" << fmt(y) << "\" x2=\"" << fmt(f.right) << "\" y2=\"" << fmt(y)
            << "\" stroke=\"#e0e0e0\"/>\n";
        out << "<text x=\"" << fmt(f.left - 6) << "\" y=\"" << fmt(y + 4) << "\" text-anchor=\"end\">" << number_text(t) << "</text>\n";
    }
    if (numeric_x) {
        for (double t : nice_ticks(f.xlo, f.xhi, 8)) {
            const double x = f.px(t);
            out << "<line x1=\"" << fmt(x) << "\" y1=\"" << fmt(f.top) << "\" x2=\"" << fmt(x) << "\" y2=\"" << fmt(f.bottom)
                << "\" stroke=\"#f0f0f0\"/>\n";
            out << "<text x=\"" << fmt(x) << "\" y=\"" << fmt(f.bottom + 18) << "\" text-anchor=\"middle\">" << number_text(t) << "</text>\n";
        }
    }
    out << "<line x1=\"" << fmt(f.left) << "\" y1=\"" << fmt(f.bottom) << "\" x2=\"" << fmt(f.right) << "\" y2=\"" << fmt(f.bottom)
        << "\" stroke=\"#333333\"/>\n";
    out << "<line x1=\"" << fmt(f.left) << "\" y1=\"" << fmt(f.top) << "\" x2=\"" << fmt(f.left) << "\" y2=\"" << fmt(f.bottom)
        << "\" stroke=\"#333333\"/>\n";
    if (categories) {
        const size_t n = categories->size();
        const double slot = (f.right - f.left) / static_cast<double>(std::max<size_t>(1, n));
        for (size_t i = 0; i < n; i++) {
            std::string label = (*categories)[i];
            if (utf8_count(label) > 14) label = label.substr(0, char_prefix_bytes(label, 13)) + "...";
            const double x = f.left + slot * (static_cast<double>(i) + 0.5);
            if (n > 8)
                out << "<text x=\"" << fmt(x) << "\" y=\"" << fmt(f.bottom + 14) << "\" text-anchor=\"end\" transform=\"rotate(-35 " << fmt(x)
                    << " " << fmt(f.bottom + 14) << ")\">" << xml_escape(label) << "</text>\n";
            else
                out << "<text x=\"" << fmt(x) << "\" y=\"" << fmt(f.bottom + 18) << "\" text-anchor=\"middle\">" << xml_escape(label) << "</text>\n";
        }
    }
    if (!o.xlabel.empty())
        out << "<text x=\"" << fmt((f.left + f.right) / 2) << "\" y=\"" << o.height - 8 << "\" text-anchor=\"middle\">" << xml_escape(o.xlabel) << "</text>\n";
    if (!o.ylabel.empty())
        out << "<text x=\"16\" y=\"" << fmt((f.top + f.bottom) / 2) << "\" text-anchor=\"middle\" transform=\"rotate(-90 16 " << fmt((f.top + f.bottom) / 2)
            << ")\">" << xml_escape(o.ylabel) << "</text>\n";
}

void write_svg(const std::string& path, const std::string& body, const std::string& who) {
    const std::string temp = path + ".part";
    {
        std::ofstream file(temp, std::ios::binary);
        if (!file) fail(who + " cannot write '" + path + "'");
        file << body;
        file.flush();
        if (!file) {
            file.close();
            std::remove(temp.c_str());
            fail(who + " failed while writing '" + path + "'");
        }
    }
    if (std::rename(temp.c_str(), path.c_str()) != 0) {
        std::remove(temp.c_str());
        fail(who + " cannot replace '" + path + "'");
    }
}

void expand_range(double& lo, double& hi) {
    if (!(hi > lo)) {
        const double pad = lo == 0.0 ? 1.0 : std::fabs(lo) * 0.1;
        lo -= pad;
        hi += pad;
    }
}

struct Series {
    std::string name;
    std::vector<double> y;
};

std::vector<Series> read_series(const Value& v, const std::string& who) {
    std::vector<Series> out;
    if (v.type == Value::Dict) {
        for (const auto& kv : *v.dict_val) out.push_back({kv.first, doubles_of(kv.second, who)});
    } else {
        out.push_back({"", doubles_of(v, who)});
    }
    if (out.empty()) fail(who + " needs at least one series of values");
    return out;
}

struct HistogramResult {
    std::vector<double> edges;
    std::vector<long long> counts;
};

HistogramResult histogram_of(const std::vector<double>& raw, long long bins, const std::string& who) {
    if (bins < 1 || bins > 10000) fail(who + " needs a number of bins between 1 and 10000");
    std::vector<double> d = present(raw);
    if (d.empty()) fail(who + " was given no numbers");
    const auto bounds = std::minmax_element(d.begin(), d.end());
    long double lo = *bounds.first;
    long double hi = *bounds.second;
    if (!std::isfinite(lo) || !std::isfinite(hi)) fail(who + " needs finite values");
    if (!(hi > lo)) {
        const long double limit = std::numeric_limits<double>::max();
        const long double radius = std::max(0.5L, std::abs(lo) * (bins + 1) *
                                                   std::numeric_limits<double>::epsilon());
        lo = std::max(-limit, lo - radius);
        hi = std::min(limit, hi + radius);
    }
    HistogramResult r;
    r.edges.reserve(static_cast<size_t>(bins) + 1);
    for (long long i = 0; i <= bins; ++i) {
        const long double fraction = static_cast<long double>(i) / bins;
        r.edges.push_back(static_cast<double>(lo * (1 - fraction) + hi * fraction));
    }
    const long double scale = std::max(std::abs(lo), std::abs(hi));
    const long double width = (hi / scale - lo / scale);
    r.counts.assign(static_cast<size_t>(bins), 0);
    for (long double x : d) {
        const long double ratio = std::isfinite(hi - lo) ? (x - lo) / (hi - lo)
                                                         : (x / scale - lo / scale) / width;
        const auto bin = std::clamp(std::floor(ratio * bins), 0.0L, static_cast<long double>(bins - 1));
        r.counts[static_cast<size_t>(bin)]++;
    }
    return r;
}

std::vector<long long> sorted_order(const Table& t, const std::vector<std::string>& by, bool descending, const std::string& who) {
    std::vector<const Value*> keys;
    for (const auto& n : by) keys.push_back(&t.column(n, who));
    std::vector<long long> order(t.rows);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](long long x, long long y) {
        for (const Value* k : keys) {
            const Value a = cell_at(*k, static_cast<size_t>(x));
            const Value b = cell_at(*k, static_cast<size_t>(y));
            const bool ma = is_missing(a);
            const bool mb = is_missing(b);
            if (ma || mb) {
                if (ma == mb) continue;
                return mb;
            }
            const int c = compare_cells(a, b);
            if (c != 0) return descending ? c > 0 : c < 0;
        }
        return false;
    });
    return order;
}

}

void register_data_builtins(VM& host) {
    auto& b = host.builtins_table();

    b["data_table"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::table", "(dict of columns)");
        if (a[0].type != Value::Dict) fail("data::table expects a dict from column name to column");
        Table t;
        bool first = true;
        for (const auto& kv : *a[0].dict_val) {
            const size_t n = col_len(kv.second, "data::table");
            if (first) { t.rows = n; first = false; }
            else if (n != t.rows) fail("data::table: column '" + kv.first + "' has " + std::to_string(n) + " values but the others have " + std::to_string(t.rows));
            t.names.push_back(kv.first);
            t.cols.push_back(kv.second);
        }
        return make_table(t);
    };

    b["data_shape"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::shape", "(table)");
        Table t = read_table(a[0], "data::shape");
        return Value::make_vec({Value::make_int(static_cast<long long>(t.rows)), Value::make_int(static_cast<long long>(t.cols.size()))});
    };

    b["data_column"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::column", "(table, name)");
        Table t = read_table(a[0], "data::column");
        return t.column(as_text(a[1], "data::column"), "data::column");
    };

    auto ends = [&b](const char* name, bool from_start) {
        const std::string label = std::string("data::") + name;
        b[std::string("data_") + name] = [label, from_start](VM&, Args& a) -> Value {
            arity(a, 1, 2, label, "(table) or (table, count)");
            Table t = read_table(a[0], label);
            const long long n = a.size() == 2 ? as_whole(a[1], label) : 5;
            if (n < 0) fail(label + " needs a count that is not negative");
            const size_t k = std::min<size_t>(static_cast<size_t>(n), t.rows);
            std::vector<long long> idx;
            for (size_t i = 0; i < k; i++) idx.push_back(static_cast<long long>(from_start ? i : t.rows - k + i));
            return make_table(take_table(t, idx));
        };
    };
    ends("head", true);
    ends("tail", false);

    b["data_select"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::select", "(table, names)");
        Table t = read_table(a[0], "data::select");
        Table out;
        out.rows = t.rows;
        for (const auto& n : name_list(a[1], "data::select")) {
            out.cols.push_back(t.column(n, "data::select"));
            out.names.push_back(n);
        }
        return make_table(out);
    };

    b["data_drop"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::drop", "(table, names)");
        Table t = read_table(a[0], "data::drop");
        std::unordered_set<std::string> gone;
        for (const auto& n : name_list(a[1], "data::drop")) {
            t.column(n, "data::drop");
            gone.insert(n);
        }
        Table out;
        out.rows = t.rows;
        for (size_t i = 0; i < t.names.size(); i++) {
            if (gone.count(t.names[i])) continue;
            out.names.push_back(t.names[i]);
            out.cols.push_back(t.cols[i]);
        }
        return make_table(out);
    };

    b["data_rename"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::rename", "(table, {\"old\": \"new\"})");
        Table t = read_table(a[0], "data::rename");
        if (a[1].type != Value::Dict) fail("data::rename expects a dict from old name to new name");
        for (const auto& kv : *a[1].dict_val) {
            const int i = t.index_of(kv.first);
            if (i < 0) fail("data::rename: the table has no column '" + kv.first + "'");
            t.names[static_cast<size_t>(i)] = as_text(kv.second, "data::rename");
        }
        std::unordered_set<std::string> seen;
        for (const auto& n : t.names) if (!seen.insert(n).second) fail("data::rename would give two columns the name '" + n + "'");
        return make_table(t);
    };

    b["data_add_column"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 3, "data::add_column", "(table, name, values)");
        Table t = read_table(a[0], "data::add_column");
        const std::string& name = as_text(a[1], "data::add_column");
        const size_t n = col_len(a[2], "data::add_column");
        if (!t.names.empty() && n != t.rows)
            fail("data::add_column: '" + name + "' has " + std::to_string(n) + " values but the table has " + std::to_string(t.rows) + " rows");
        const int i = t.index_of(name);
        if (i >= 0) {
            t.cols[static_cast<size_t>(i)] = a[2];
        } else {
            t.names.push_back(name);
            t.cols.push_back(a[2]);
        }
        t.rows = n;
        return make_table(t);
    };

    b["data_rows"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::rows", "(table)");
        Table t = read_table(a[0], "data::rows");
        std::vector<Value> out;
        out.reserve(t.rows);
        for (size_t r = 0; r < t.rows; r++) {
            DictMap row;
            for (size_t c = 0; c < t.cols.size(); c++) row.emplace(t.names[c], cell_at(t.cols[c], r));
            out.push_back(Value::make_dict(std::move(row)));
        }
        return Value::make_vec(std::move(out));
    };

    b["data_from_rows"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::from_rows", "(vector of dicts)");
        if (a[0].type != Value::Vec) fail("data::from_rows expects a vector of dicts");
        std::vector<std::string> names;
        std::unordered_set<std::string> seen;
        for (const auto& row : *a[0].vec_val) {
            if (row.type != Value::Dict) fail("data::from_rows expects every row to be a dict but found " + row.type_name());
            for (const auto& kv : *row.dict_val) if (seen.insert(kv.first).second) names.push_back(kv.first);
        }
        Table t;
        t.rows = a[0].vec_val->size();
        for (const auto& n : names) {
            std::vector<Value> cells;
            for (const auto& row : *a[0].vec_val) {
                auto it = row.dict_val->find(n);
                cells.push_back(it == row.dict_val->end() ? Value::make_none() : it->second);
            }
            t.names.push_back(n);
            t.cols.push_back(pack_column(cells));
        }
        return make_table(t);
    };

    b["data_filter"] = [](VM& vm, Args& a) -> Value {
        arity(a, 2, 2, "data::filter", "(table, function that takes a row dict and returns true or false)");
        Table t = read_table(a[0], "data::filter");
        std::vector<long long> keep;
        for (size_t r = 0; r < t.rows; r++) {
            DictMap row;
            for (size_t c = 0; c < t.cols.size(); c++) row.emplace(t.names[c], cell_at(t.cols[c], r));
            Value verdict = call_fn(vm, a[1], {Value::make_dict(std::move(row))}, "data::filter");
            if (verdict.is_truthy()) keep.push_back(static_cast<long long>(r));
        }
        return make_table(take_table(t, keep));
    };

    b["data_map_rows"] = [](VM& vm, Args& a) -> Value {
        arity(a, 2, 2, "data::map_rows", "(table, function that takes a row dict and returns a value)");
        Table t = read_table(a[0], "data::map_rows");
        std::vector<Value> results;
        results.reserve(t.rows);
        for (size_t r = 0; r < t.rows; r++) {
            DictMap row;
            for (size_t c = 0; c < t.cols.size(); c++) row.emplace(t.names[c], cell_at(t.cols[c], r));
            results.push_back(call_fn(vm, a[1], {Value::make_dict(std::move(row))}, "data::map_rows"));
        }
        return pack_column(results);
    };

    b["data_sort"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 3, "data::sort", "(table, column or columns) or (table, column or columns, descending)");
        Table t = read_table(a[0], "data::sort");
        const bool descending = a.size() == 3 && a[2].is_truthy();
        return make_table(take_table(t, sorted_order(t, name_list(a[1], "data::sort"), descending, "data::sort")));
    };

    b["data_value_counts"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::value_counts", "(column)");
        const size_t n = col_len(a[0], "data::value_counts");
        std::vector<Value> values;
        std::vector<long long> counts;
        std::unordered_map<std::string, size_t> where;
        for (size_t i = 0; i < n; i++) {
            Value v = cell_at(a[0], i);
            if (is_missing(v)) continue;
            const std::string k = key_of(v);
            auto it = where.find(k);
            if (it == where.end()) {
                where.emplace(k, values.size());
                values.push_back(v);
                counts.push_back(1);
            } else {
                counts[it->second]++;
            }
        }
        std::vector<size_t> order(values.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return counts[x] > counts[y]; });
        std::vector<Value> out_values;
        std::vector<Value> out_counts;
        for (size_t i : order) {
            out_values.push_back(values[i]);
            out_counts.push_back(Value::make_int(counts[i]));
        }
        Table t;
        t.rows = order.size();
        t.names = {"value", "count"};
        t.cols = {pack_column(out_values), Value::make_vec(std::move(out_counts))};
        return make_table(t);
    };

    b["data_group_by"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 3, "data::group_by", "(table, key column or columns, {\"column\": \"sum\"})");
        Table t = read_table(a[0], "data::group_by");
        const std::vector<std::string> keys = name_list(a[1], "data::group_by");
        if (keys.empty()) fail("data::group_by needs at least one key column");
        if (a[2].type != Value::Dict) fail("data::group_by expects the aggregations as a dict like {\"sales\": \"sum\"}");
        std::vector<const Value*> key_cols;
        for (const auto& k : keys) key_cols.push_back(&t.column(k, "data::group_by"));

        std::vector<std::vector<size_t>> groups;
        std::unordered_map<std::string, size_t> where;
        for (size_t r = 0; r < t.rows; r++) {
            std::string k;
            for (const Value* c : key_cols) k += key_of(cell_at(*c, r)) + "\x1f";
            auto it = where.find(k);
            if (it == where.end()) {
                where.emplace(k, groups.size());
                groups.push_back({r});
            } else {
                groups[it->second].push_back(r);
            }
        }
        std::stable_sort(groups.begin(), groups.end(), [&](const std::vector<size_t>& x, const std::vector<size_t>& y) {
            for (const Value* c : key_cols) {
                const int cmp = compare_cells(cell_at(*c, x[0]), cell_at(*c, y[0]));
                if (cmp != 0) return cmp < 0;
            }
            return false;
        });

        Table out;
        out.rows = groups.size();
        std::vector<long long> firsts;
        for (const auto& g : groups) firsts.push_back(static_cast<long long>(g[0]));
        for (size_t i = 0; i < keys.size(); i++) {
            out.names.push_back(keys[i]);
            out.cols.push_back(take_rows(*key_cols[i], firsts));
        }
        for (const auto& kv : *a[2].dict_val) {
            const Value& source = t.column(kv.first, "data::group_by");
            std::vector<std::string> hows;
            if (kv.second.type == Value::Str) hows.push_back(*kv.second.str_val);
            else if (kv.second.type == Value::Vec) for (const auto& h : *kv.second.vec_val) hows.push_back(as_text(h, "data::group_by"));
            else fail("data::group_by expects an aggregation name or a vector of names for '" + kv.first + "'");
            for (const auto& how : hows) {
                std::vector<Value> results;
                for (const auto& g : groups) {
                    std::vector<Value> cells;
                    cells.reserve(g.size());
                    for (size_t r : g) cells.push_back(cell_at(source, r));
                    results.push_back(aggregate(how, cells, "data::group_by"));
                }
                const std::string name = kv.first + "_" + how;
                if (out.index_of(name) >= 0) fail("data::group_by would create the column '" + name + "' twice");
                out.names.push_back(name);
                out.cols.push_back(pack_column(results));
            }
        }
        return make_table(out);
    };

    b["data_join"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 4, "data::join", "(left, right, key column or columns) or (left, right, key, \"inner\" or \"left\")");
        Table l = read_table(a[0], "data::join");
        Table r = read_table(a[1], "data::join");
        const std::vector<std::string> keys = name_list(a[2], "data::join");
        if (keys.empty()) fail("data::join needs at least one key column");
        const std::string how = a.size() == 4 ? as_text(a[3], "data::join") : "inner";
        if (how != "inner" && how != "left") fail("data::join: the join type has to be \"inner\" or \"left\"");
        std::vector<const Value*> lk;
        std::vector<const Value*> rk;
        for (const auto& k : keys) {
            lk.push_back(&l.column(k, "data::join (left table)"));
            rk.push_back(&r.column(k, "data::join (right table)"));
        }
        std::unordered_map<std::string, std::vector<size_t>> index;
        for (size_t i = 0; i < r.rows; i++) {
            std::string k;
            bool skip = false;
            for (const Value* c : rk) {
                Value v = cell_at(*c, i);
                if (is_missing(v)) skip = true;
                k += key_of(v) + "\x1f";
            }
            if (!skip) index[k].push_back(i);
        }
        std::vector<long long> left_idx;
        std::vector<long long> right_idx;
        for (size_t i = 0; i < l.rows; i++) {
            std::string k;
            bool skip = false;
            for (const Value* c : lk) {
                Value v = cell_at(*c, i);
                if (is_missing(v)) skip = true;
                k += key_of(v) + "\x1f";
            }
            auto it = skip ? index.end() : index.find(k);
            if (it == index.end()) {
                if (how == "left") {
                    left_idx.push_back(static_cast<long long>(i));
                    right_idx.push_back(-1);
                }
                continue;
            }
            for (size_t j : it->second) {
                left_idx.push_back(static_cast<long long>(i));
                right_idx.push_back(static_cast<long long>(j));
            }
        }
        Table out;
        out.rows = left_idx.size();
        for (size_t c = 0; c < l.cols.size(); c++) {
            out.names.push_back(l.names[c]);
            out.cols.push_back(take_rows(l.cols[c], left_idx));
        }
        for (size_t c = 0; c < r.cols.size(); c++) {
            if (std::find(keys.begin(), keys.end(), r.names[c]) != keys.end()) continue;
            std::string name = r.names[c];
            if (out.index_of(name) >= 0) name += "_right";
            if (out.index_of(name) >= 0) fail("data::join cannot name the column '" + name + "' because it already exists");
            out.names.push_back(name);
            out.cols.push_back(take_rows(r.cols[c], right_idx));
        }
        return make_table(out);
    };

    b["data_describe"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::describe", "(table)");
        Table t = read_table(a[0], "data::describe");
        Table out;
        const char* stats[] = {"count", "mean", "std", "min", "25%", "50%", "75%", "max"};
        std::vector<Value> labels;
        for (const char* s : stats) labels.push_back(Value::make_str(s));
        out.names.push_back("stat");
        out.cols.push_back(Value::make_vec(std::move(labels)));
        for (size_t c = 0; c < t.cols.size(); c++) {
            if (!numeric_column(t.cols[c])) continue;
            const std::vector<double> all = doubles_of(t.cols[c], "data::describe");
            const std::vector<double> d = present(all);
            std::vector<double> column = {
                static_cast<double>(d.size()), mean_of(d), std::sqrt(variance_of(d, 1)),
                d.empty() ? kNaN : *std::min_element(d.begin(), d.end()), quantile_of(d, 0.25, "data::describe"),
                quantile_of(d, 0.5, "data::describe"), quantile_of(d, 0.75, "data::describe"),
                d.empty() ? kNaN : *std::max_element(d.begin(), d.end())};
            out.names.push_back(t.names[c]);
            out.cols.push_back(f64_value(column));
        }
        out.rows = 8;
        return make_table(out);
    };

    b["data_matrix"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::matrix", "(table, column names)");
        Table t = read_table(a[0], "data::matrix");
        const std::vector<std::string> names = name_list(a[1], "data::matrix");
        if (names.empty()) fail("data::matrix needs at least one column");
        std::vector<std::vector<double>> cols;
        for (const auto& n : names) cols.push_back(doubles_of(t.column(n, "data::matrix"), "data::matrix"));
        Value out = Value::make_f64_array(t.rows * names.size());
        for (size_t r = 0; r < t.rows; r++)
            for (size_t c = 0; c < names.size(); c++) (*out.f64_array_val)[r * names.size() + c] = cols[c][r];
        return out;
    };

    b["data_missing"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::missing", "(table)");
        Table t = read_table(a[0], "data::missing");
        DictMap out;
        for (size_t c = 0; c < t.cols.size(); c++) {
            long long n = 0;
            for (size_t r = 0; r < t.rows; r++) if (is_missing(cell_at(t.cols[c], r))) n++;
            out.emplace(t.names[c], Value::make_int(n));
        }
        return Value::make_dict(std::move(out));
    };

    b["data_drop_missing"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "data::drop_missing", "(table) or (table, column names)");
        Table t = read_table(a[0], "data::drop_missing");
        std::vector<const Value*> watch;
        if (a.size() == 2) for (const auto& n : name_list(a[1], "data::drop_missing")) watch.push_back(&t.column(n, "data::drop_missing"));
        else for (const auto& c : t.cols) watch.push_back(&c);
        std::vector<long long> keep;
        for (size_t r = 0; r < t.rows; r++) {
            bool ok = true;
            for (const Value* c : watch) if (is_missing(cell_at(*c, r))) { ok = false; break; }
            if (ok) keep.push_back(static_cast<long long>(r));
        }
        return make_table(take_table(t, keep));
    };

    b["data_fill_missing"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::fill_missing", "(table, value) or (table, {\"column\": value})");
        Table t = read_table(a[0], "data::fill_missing");
        for (size_t c = 0; c < t.cols.size(); c++) {
            Value fill = Value::make_none();
            bool has = false;
            if (a[1].type == Value::Dict) {
                auto it = a[1].dict_val->find(t.names[c]);
                if (it != a[1].dict_val->end()) { fill = it->second; has = true; }
            } else {
                fill = a[1];
                has = true;
            }
            if (!has) continue;
            std::vector<Value> cells;
            for (size_t r = 0; r < t.rows; r++) {
                Value v = cell_at(t.cols[c], r);
                cells.push_back(is_missing(v) ? fill : v);
            }
            if (t.cols[c].type == Value::F64Array && is_num(fill)) {
                Value col = Value::make_f64_array(cells.size());
                for (size_t r = 0; r < cells.size(); r++) (*col.f64_array_val)[r] = as_double(cells[r], "data::fill_missing");
                t.cols[c] = col;
            } else {
                t.cols[c] = pack_column(cells);
            }
        }
        return make_table(t);
    };

    b["data_format"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "data::format", "(table) or (table, max rows)");
        Table t = read_table(a[0], "data::format");
        const long long limit = a.size() == 2 ? as_whole(a[1], "data::format") : 20;
        if (limit < 1) fail("data::format needs a row limit of at least 1");
        const size_t shown = std::min<size_t>(static_cast<size_t>(limit), t.rows);
        const size_t head = shown == t.rows ? shown : (shown + 1) / 2;
        const size_t tail = shown - head;
        std::vector<size_t> rows;
        for (size_t i = 0; i < head; i++) rows.push_back(i);
        if (shown < t.rows) rows.push_back(static_cast<size_t>(-1));
        for (size_t i = 0; i < tail; i++) rows.push_back(t.rows - tail + i);
        std::vector<std::vector<std::string>> grid;
        std::vector<size_t> width(t.cols.size());
        std::vector<bool> right(t.cols.size());
        for (size_t c = 0; c < t.cols.size(); c++) {
            width[c] = utf8_count(t.names[c]);
            right[c] = numeric_column(t.cols[c]);
        }
        for (size_t r : rows) {
            std::vector<std::string> line;
            for (size_t c = 0; c < t.cols.size(); c++) {
                std::string text = r == static_cast<size_t>(-1) ? "..." : cell_text(cell_at(t.cols[c], r));
                if (utf8_count(text) > 40) text = text.substr(0, char_prefix_bytes(text, 37)) + "...";
                width[c] = std::max(width[c], static_cast<size_t>(utf8_count(text)));
                line.push_back(std::move(text));
            }
            grid.push_back(std::move(line));
        }
        auto pad = [](const std::string& s, size_t w, bool align_right) {
            const size_t have = utf8_count(s);
            const std::string gap(w > have ? w - have : 0, ' ');
            return align_right ? gap + s : s + gap;
        };
        std::string out;
        for (size_t c = 0; c < t.cols.size(); c++) out += (c ? "  " : "") + pad(t.names[c], width[c], right[c]);
        out += "\n";
        for (size_t c = 0; c < t.cols.size(); c++) out += (c ? "  " : "") + std::string(width[c], '-');
        out += "\n";
        for (const auto& line : grid) {
            for (size_t c = 0; c < line.size(); c++) out += (c ? "  " : "") + pad(line[c], width[c], right[c]);
            out += "\n";
        }
        out += "[" + std::to_string(t.rows) + " rows x " + std::to_string(t.cols.size()) + " columns]";
        return Value::make_str(std::move(out));
    };

    b["data_corr"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::corr", "(x, y)");
        std::vector<double> x = doubles_of(a[0], "data::corr");
        std::vector<double> y = doubles_of(a[1], "data::corr");
        if (x.size() != y.size()) fail("data::corr needs two sequences of the same length");
        std::vector<double> px, py;
        for (size_t i = 0; i < x.size(); i++) if (!std::isnan(x[i]) && !std::isnan(y[i])) { px.push_back(x[i]); py.push_back(y[i]); }
        if (px.size() < 2) return Value::make_float(kNaN);
        const double mx = mean_of(px);
        const double my = mean_of(py);
        double sxy = 0, sxx = 0, syy = 0;
        for (size_t i = 0; i < px.size(); i++) {
            sxy += (px[i] - mx) * (py[i] - my);
            sxx += (px[i] - mx) * (px[i] - mx);
            syy += (py[i] - my) * (py[i] - my);
        }
        if (sxx == 0 || syy == 0) return Value::make_float(kNaN);
        return Value::make_float(sxy / std::sqrt(sxx * syy));
    };

    b["data_cov"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 3, "data::cov", "(x, y) or (x, y, ddof)");
        std::vector<double> x = doubles_of(a[0], "data::cov");
        std::vector<double> y = doubles_of(a[1], "data::cov");
        if (x.size() != y.size()) fail("data::cov needs two sequences of the same length");
        const long long ddof = a.size() == 3 ? as_whole(a[2], "data::cov") : 1;
        if (ddof < 0 || ddof > 1) fail("data::cov needs ddof of 0 or 1");
        std::vector<double> px, py;
        for (size_t i = 0; i < x.size(); i++) if (!std::isnan(x[i]) && !std::isnan(y[i])) { px.push_back(x[i]); py.push_back(y[i]); }
        if (px.size() <= static_cast<size_t>(ddof)) return Value::make_float(kNaN);
        const double mx = mean_of(px);
        const double my = mean_of(py);
        double s = 0;
        for (size_t i = 0; i < px.size(); i++) s += (px[i] - mx) * (py[i] - my);
        return Value::make_float(s / static_cast<double>(px.size() - static_cast<size_t>(ddof)));
    };

    b["data_corr_matrix"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::corr_matrix", "(table)");
        Table t = read_table(a[0], "data::corr_matrix");
        std::vector<size_t> use;
        for (size_t c = 0; c < t.cols.size(); c++) if (numeric_column(t.cols[c])) use.push_back(c);
        std::vector<std::vector<double>> d;
        for (size_t c : use) d.push_back(doubles_of(t.cols[c], "data::corr_matrix"));
        Table out;
        out.rows = use.size();
        std::vector<Value> labels;
        for (size_t c : use) labels.push_back(Value::make_str(t.names[c]));
        out.names.push_back("column");
        out.cols.push_back(Value::make_vec(std::move(labels)));
        for (size_t i = 0; i < use.size(); i++) {
            std::vector<double> col;
            for (size_t j = 0; j < use.size(); j++) {
                std::vector<double> px, py;
                for (size_t r = 0; r < t.rows; r++) if (!std::isnan(d[i][r]) && !std::isnan(d[j][r])) { px.push_back(d[i][r]); py.push_back(d[j][r]); }
                double value = kNaN;
                if (px.size() >= 2) {
                    const double mx = mean_of(px), my = mean_of(py);
                    double sxy = 0, sxx = 0, syy = 0;
                    for (size_t k = 0; k < px.size(); k++) {
                        sxy += (px[k] - mx) * (py[k] - my);
                        sxx += (px[k] - mx) * (px[k] - mx);
                        syy += (py[k] - my) * (py[k] - my);
                    }
                    if (sxx > 0 && syy > 0) value = sxy / std::sqrt(sxx * syy);
                }
                col.push_back(value);
            }
            out.names.push_back(t.names[use[i]]);
            out.cols.push_back(f64_value(col));
        }
        return make_table(out);
    };

    b["data_quantile"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::quantile", "(values, q or vector of q) with q between 0 and 1");
        std::vector<double> d = doubles_of(a[0], "data::quantile");
        if (a[1].type == Value::Vec || a[1].type == Value::F64Array) {
            std::vector<double> out;
            for (double q : doubles_of(a[1], "data::quantile")) out.push_back(quantile_of(d, q, "data::quantile"));
            return f64_value(out);
        }
        return Value::make_float(quantile_of(d, as_double(a[1], "data::quantile"), "data::quantile"));
    };

    b["data_mode"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::mode", "(values)");
        const size_t n = col_len(a[0], "data::mode");
        std::unordered_map<std::string, size_t> count;
        std::vector<Value> firsts;
        std::vector<size_t> counts;
        std::unordered_map<std::string, size_t> where;
        for (size_t i = 0; i < n; i++) {
            Value v = cell_at(a[0], i);
            if (is_missing(v)) continue;
            const std::string k = key_of(v);
            auto it = where.find(k);
            if (it == where.end()) {
                where.emplace(k, firsts.size());
                firsts.push_back(v);
                counts.push_back(1);
            } else {
                counts[it->second]++;
            }
        }
        if (firsts.empty()) return Value::make_none();
        size_t best = 0;
        for (size_t i = 1; i < counts.size(); i++) if (counts[i] > counts[best]) best = i;
        return firsts[best];
    };

    b["data_histogram"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "data::histogram", "(values) or (values, bins)");
        const long long bins = a.size() == 2 ? as_whole(a[1], "data::histogram") : 10;
        HistogramResult h = histogram_of(doubles_of(a[0], "data::histogram"), bins, "data::histogram");
        Value counts = Value::make_i64_array(h.counts.size());
        for (size_t i = 0; i < h.counts.size(); i++) (*counts.i64_array_val)[i] = h.counts[i];
        DictMap out;
        out.emplace("edges", f64_value(h.edges));
        out.emplace("counts", counts);
        return Value::make_dict(std::move(out));
    };

    b["data_rank"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::rank", "(values)");
        std::vector<double> d = doubles_of(a[0], "data::rank");
        std::vector<size_t> order;
        for (size_t i = 0; i < d.size(); i++) if (!std::isnan(d[i])) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return d[x] < d[y]; });
        std::vector<double> out(d.size(), kNaN);
        for (size_t i = 0; i < order.size();) {
            size_t j = i;
            while (j + 1 < order.size() && d[order[j + 1]] == d[order[i]]) j++;
            const double rank = (static_cast<double>(i) + static_cast<double>(j)) / 2.0 + 1.0;
            for (size_t k = i; k <= j; k++) out[order[k]] = rank;
            i = j + 1;
        }
        return f64_value(out);
    };

    b["data_zscore"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::zscore", "(values)");
        std::vector<double> d = doubles_of(a[0], "data::zscore");
        std::vector<double> p = present(d);
        const double m = mean_of(p);
        const double s = std::sqrt(variance_of(p, 0));
        for (double& x : d) x = std::isnan(x) || s == 0 ? kNaN : (x - m) / s;
        return f64_value(d);
    };

    b["data_minmax"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::minmax", "(values)");
        std::vector<double> d = doubles_of(a[0], "data::minmax");
        std::vector<double> p = present(d);
        if (p.empty()) return f64_value(d);
        const double lo = *std::min_element(p.begin(), p.end());
        const double hi = *std::max_element(p.begin(), p.end());
        for (double& x : d) x = std::isnan(x) || hi == lo ? kNaN : (x - lo) / (hi - lo);
        return f64_value(d);
    };

    b["data_diff"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "data::diff", "(values) or (values, lag)");
        std::vector<double> d = doubles_of(a[0], "data::diff");
        const long long lag = a.size() == 2 ? as_whole(a[1], "data::diff") : 1;
        if (lag < 1) fail("data::diff needs a lag of at least 1");
        std::vector<double> out(d.size(), kNaN);
        for (size_t i = static_cast<size_t>(lag); i < d.size(); i++) out[i] = d[i] - d[i - static_cast<size_t>(lag)];
        return f64_value(out);
    };

    b["data_pct_change"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "data::pct_change", "(values) or (values, lag)");
        std::vector<double> d = doubles_of(a[0], "data::pct_change");
        const long long lag = a.size() == 2 ? as_whole(a[1], "data::pct_change") : 1;
        if (lag < 1) fail("data::pct_change needs a lag of at least 1");
        std::vector<double> out(d.size(), kNaN);
        for (size_t i = static_cast<size_t>(lag); i < d.size(); i++) {
            const double before = d[i - static_cast<size_t>(lag)];
            out[i] = before == 0 ? kNaN : (d[i] - before) / before;
        }
        return f64_value(out);
    };

    auto rolling = [&b](const char* name) {
        const std::string label = std::string("data::rolling_") + name;
        const std::string how = name;
        b[std::string("data_rolling_") + name] = [label, how](VM&, Args& a) -> Value {
            arity(a, 2, 2, label, "(values, window)");
            std::vector<double> d = doubles_of(a[0], label);
            const long long w = as_whole(a[1], label);
            if (w < 1) fail(label + " needs a window of at least 1");
            std::vector<double> out(d.size(), kNaN);
            for (size_t i = static_cast<size_t>(w) - 1; i < d.size(); i++) {
                std::vector<double> win(d.begin() + static_cast<std::ptrdiff_t>(i + 1 - static_cast<size_t>(w)), d.begin() + static_cast<std::ptrdiff_t>(i + 1));
                bool gap = false;
                for (double x : win) if (std::isnan(x)) gap = true;
                if (gap) continue;
                if (how == "mean") out[i] = mean_of(win);
                else if (how == "sum") out[i] = mean_of(win) * static_cast<double>(win.size());
                else if (how == "min") out[i] = *std::min_element(win.begin(), win.end());
                else if (how == "max") out[i] = *std::max_element(win.begin(), win.end());
                else out[i] = std::sqrt(variance_of(win, 0));
            }
            return f64_value(out);
        };
    };
    rolling("mean");
    rolling("sum");
    rolling("min");
    rolling("max");
    rolling("std");

    b["data_linear_fit"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "data::linear_fit", "(x, y)");
        std::vector<double> x = doubles_of(a[0], "data::linear_fit");
        std::vector<double> y = doubles_of(a[1], "data::linear_fit");
        if (x.size() != y.size()) fail("data::linear_fit needs two sequences of the same length");
        std::vector<double> px, py;
        for (size_t i = 0; i < x.size(); i++) if (!std::isnan(x[i]) && !std::isnan(y[i])) { px.push_back(x[i]); py.push_back(y[i]); }
        if (px.size() < 2) fail("data::linear_fit needs at least two points");
        const double mx = mean_of(px);
        const double my = mean_of(py);
        double sxy = 0, sxx = 0, syy = 0;
        for (size_t i = 0; i < px.size(); i++) {
            sxy += (px[i] - mx) * (py[i] - my);
            sxx += (px[i] - mx) * (px[i] - mx);
            syy += (py[i] - my) * (py[i] - my);
        }
        if (sxx == 0) fail("data::linear_fit cannot fit a line when every x is the same");
        const double slope = sxy / sxx;
        DictMap out;
        out.emplace("slope", Value::make_float(slope));
        out.emplace("intercept", Value::make_float(my - slope * mx));
        out.emplace("r2", Value::make_float(syy == 0 ? 1.0 : (sxy * sxy) / (sxx * syy)));
        return Value::make_dict(std::move(out));
    };

    b["data_spark"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "data::spark", "(values)");
        std::vector<double> d = doubles_of(a[0], "data::spark");
        std::vector<double> p = present(d);
        static const char* levels[] = {"\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84", "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88"};
        if (p.empty()) return Value::make_str("");
        const double lo = *std::min_element(p.begin(), p.end());
        const double hi = *std::max_element(p.begin(), p.end());
        std::string out;
        for (double x : d) {
            if (std::isnan(x)) { out += " "; continue; }
            int level = hi > lo ? static_cast<int>(std::floor((x - lo) / (hi - lo) * 7.0 + 0.5)) : 3;
            out += levels[std::max(0, std::min(7, level))];
        }
        return Value::make_str(std::move(out));
    };

    b["data_bar_text"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 3, "data::bar_text", "(labels, values) or (labels, values, width)");
        std::vector<Value> labels;
        const size_t n = col_len(a[0], "data::bar_text");
        for (size_t i = 0; i < n; i++) labels.push_back(cell_at(a[0], i));
        std::vector<double> d = doubles_of(a[1], "data::bar_text");
        if (d.size() != labels.size()) fail("data::bar_text needs as many values as labels");
        const long long width = a.size() == 3 ? as_whole(a[2], "data::bar_text") : 40;
        if (width < 1 || width > 500) fail("data::bar_text needs a width between 1 and 500");
        double hi = 0;
        for (double x : d) if (!std::isnan(x)) hi = std::max(hi, x);
        size_t label_width = 0;
        std::vector<std::string> names;
        for (const auto& l : labels) {
            names.push_back(cell_text(l));
            label_width = std::max(label_width, static_cast<size_t>(utf8_count(names.back())));
        }
        std::string out;
        for (size_t i = 0; i < d.size(); i++) {
            const size_t have = utf8_count(names[i]);
            out += names[i] + std::string(label_width - have, ' ') + " | ";
            long long len = 0;
            if (d[i] > 0.0) {
                if (d[i] == hi) len = width;
                else len = static_cast<long long>(std::floor(d[i] / hi * static_cast<double>(width) + 0.5));
            }
            for (long long k = 0; k < len; k++) out += "\xE2\x96\x88";
            out += " " + number_text(d[i]);
            if (i + 1 < d.size()) out += "\n";
        }
        return Value::make_str(std::move(out));
    };

    b["data_svg_line"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 4, "data::svg_line", "(path, x or none, y values or {\"name\": values}, options)");
        const std::string& path = as_text(a[0], "data::svg_line");
        std::vector<Series> series = read_series(a[2], "data::svg_line");
        std::vector<double> x;
        if (a[1].type == Value::None) {
            for (size_t i = 0; i < series[0].y.size(); i++) x.push_back(static_cast<double>(i));
        } else {
            x = doubles_of(a[1], "data::svg_line");
        }
        for (const auto& s : series)
            if (s.y.size() != x.size()) fail("data::svg_line needs x and every series to have the same number of values");
        PlotOptions o = read_options(a, 3, "data::svg_line");
        Frame f;
        double xlo = kNaN, xhi = kNaN, ylo = kNaN, yhi = kNaN;
        for (double v : x) if (!std::isnan(v)) { xlo = std::isnan(xlo) ? v : std::min(xlo, v); xhi = std::isnan(xhi) ? v : std::max(xhi, v); }
        for (const auto& s : series)
            for (double v : s.y) if (!std::isnan(v)) { ylo = std::isnan(ylo) ? v : std::min(ylo, v); yhi = std::isnan(yhi) ? v : std::max(yhi, v); }
        if (std::isnan(xlo) || std::isnan(ylo)) fail("data::svg_line has no numbers to draw");
        expand_range(xlo, xhi);
        expand_range(ylo, yhi);
        const double pad = (yhi - ylo) * 0.05;
        f.xlo = xlo; f.xhi = xhi; f.ylo = ylo - pad; f.yhi = yhi + pad;
        std::ostringstream out;
        begin_svg(out, o, f);
        draw_axes(out, o, f, true, nullptr);
        for (size_t s = 0; s < series.size(); s++) {
            const char* color = kPalette[s % 8];
            std::string points;
            auto flush = [&]() {
                if (!points.empty()) out << "<polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"2\" points=\"" << points << "\"/>\n";
                points.clear();
            };
            for (size_t i = 0; i < x.size(); i++) {
                if (std::isnan(x[i]) || std::isnan(series[s].y[i])) { flush(); continue; }
                points += fmt(f.px(x[i])) + "," + fmt(f.py(series[s].y[i])) + " ";
            }
            flush();
        }
        if (series.size() > 1 || !series[0].name.empty()) {
            double legend_x = f.right;
            for (size_t s = series.size(); s-- > 0;) {
                const double entry = 22.0 + 7.0 * static_cast<double>(utf8_count(series[s].name)) + 12.0;
                legend_x -= entry;
                out << "<rect x=\"" << fmt(legend_x) << "\" y=\"" << fmt(f.top - 24) << "\" width=\"12\" height=\"12\" fill=\"" << kPalette[s % 8] << "\"/>\n";
                out << "<text x=\"" << fmt(legend_x + 17) << "\" y=\"" << fmt(f.top - 14) << "\">" << xml_escape(series[s].name) << "</text>\n";
            }
        }
        out << "</svg>\n";
        write_svg(path, out.str(), "data::svg_line");
        return Value::make_none();
    };

    b["data_svg_scatter"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 4, "data::svg_scatter", "(path, x, y, options)");
        const std::string& path = as_text(a[0], "data::svg_scatter");
        std::vector<double> x = doubles_of(a[1], "data::svg_scatter");
        std::vector<double> y = doubles_of(a[2], "data::svg_scatter");
        if (x.size() != y.size()) fail("data::svg_scatter needs x and y to have the same number of values");
        PlotOptions o = read_options(a, 3, "data::svg_scatter");
        double xlo = kNaN, xhi = kNaN, ylo = kNaN, yhi = kNaN;
        for (size_t i = 0; i < x.size(); i++) {
            if (std::isnan(x[i]) || std::isnan(y[i])) continue;
            xlo = std::isnan(xlo) ? x[i] : std::min(xlo, x[i]);
            xhi = std::isnan(xhi) ? x[i] : std::max(xhi, x[i]);
            ylo = std::isnan(ylo) ? y[i] : std::min(ylo, y[i]);
            yhi = std::isnan(yhi) ? y[i] : std::max(yhi, y[i]);
        }
        if (std::isnan(xlo)) fail("data::svg_scatter has no numbers to draw");
        expand_range(xlo, xhi);
        expand_range(ylo, yhi);
        Frame f;
        const double xpad = (xhi - xlo) * 0.04;
        const double ypad = (yhi - ylo) * 0.05;
        f.xlo = xlo - xpad; f.xhi = xhi + xpad; f.ylo = ylo - ypad; f.yhi = yhi + ypad;
        std::ostringstream out;
        begin_svg(out, o, f);
        draw_axes(out, o, f, true, nullptr);
        for (size_t i = 0; i < x.size(); i++) {
            if (std::isnan(x[i]) || std::isnan(y[i])) continue;
            out << "<circle cx=\"" << fmt(f.px(x[i])) << "\" cy=\"" << fmt(f.py(y[i])) << "\" r=\"3.5\" fill=\"" << kPalette[0] << "\" fill-opacity=\"0.7\"/>\n";
        }
        out << "</svg>\n";
        write_svg(path, out.str(), "data::svg_scatter");
        return Value::make_none();
    };

    b["data_svg_bar"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 4, "data::svg_bar", "(path, labels, values, options)");
        const std::string& path = as_text(a[0], "data::svg_bar");
        const size_t n = col_len(a[1], "data::svg_bar");
        std::vector<std::string> labels;
        for (size_t i = 0; i < n; i++) labels.push_back(cell_text(cell_at(a[1], i)));
        std::vector<double> y = doubles_of(a[2], "data::svg_bar");
        if (y.size() != n) fail("data::svg_bar needs as many values as labels");
        if (n == 0) fail("data::svg_bar has nothing to draw");
        PlotOptions o = read_options(a, 3, "data::svg_bar");
        double lo = 0, hi = 0;
        for (double v : y) if (!std::isnan(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
        expand_range(lo, hi);
        Frame f;
        f.xlo = 0; f.xhi = 1; f.ylo = lo; f.yhi = hi + (hi - lo) * 0.05;
        std::ostringstream out;
        begin_svg(out, o, f);
        if (n > 8) f.bottom -= 24;
        draw_axes(out, o, f, false, &labels);
        const double slot = (f.right - f.left) / static_cast<double>(n);
        const double zero = f.py(0);
        for (size_t i = 0; i < n; i++) {
            if (std::isnan(y[i])) continue;
            const double top = f.py(y[i]);
            out << "<rect x=\"" << fmt(f.left + slot * static_cast<double>(i) + slot * 0.15) << "\" y=\"" << fmt(std::min(top, zero)) << "\" width=\""
                << fmt(slot * 0.7) << "\" height=\"" << fmt(std::fabs(zero - top)) << "\" fill=\"" << kPalette[0] << "\"/>\n";
        }
        out << "</svg>\n";
        write_svg(path, out.str(), "data::svg_bar");
        return Value::make_none();
    };

    b["data_svg_hist"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 4, "data::svg_hist", "(path, values, bins, options)");
        const std::string& path = as_text(a[0], "data::svg_hist");
        const long long bins = a.size() >= 3 && a[2].type == Value::Int ? a[2].int_val : 10;
        HistogramResult h = histogram_of(doubles_of(a[1], "data::svg_hist"), bins, "data::svg_hist");
        PlotOptions o = read_options(a, a.size() >= 3 && a[2].type == Value::Dict ? 2 : 3, "data::svg_hist");
        long long top = 0;
        for (long long c : h.counts) top = std::max(top, c);
        Frame f;
        f.xlo = h.edges.front(); f.xhi = h.edges.back(); f.ylo = 0; f.yhi = static_cast<double>(std::max<long long>(1, top)) * 1.05;
        std::ostringstream out;
        begin_svg(out, o, f);
        draw_axes(out, o, f, true, nullptr, true);
        for (size_t i = 0; i < h.counts.size(); i++) {
            const double x0 = f.px(h.edges[i]);
            const double x1 = f.px(h.edges[i + 1]);
            const double y = f.py(static_cast<double>(h.counts[i]));
            out << "<rect x=\"" << fmt(x0 + 0.5) << "\" y=\"" << fmt(y) << "\" width=\"" << fmt(std::max(0.5, x1 - x0 - 1)) << "\" height=\"" << fmt(f.bottom - y)
                << "\" fill=\"" << kPalette[0] << "\"/>\n";
        }
        out << "</svg>\n";
        write_svg(path, out.str(), "data::svg_hist");
        return Value::make_none();
    };
}

}
