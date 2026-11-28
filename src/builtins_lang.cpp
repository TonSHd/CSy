#include "builtins_lang.hpp"
#include "builtins_ext.hpp"
#include "vm.hpp"
#include "value.hpp"
#include "utf8.hpp"
#include "regex_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace csy {

namespace {

using Args = std::vector<Value>;
namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

bool is_number(const Value& v) {
    return v.type == Value::Int || v.type == Value::Float;
}

double num(const Value& v, const char* who) {
    if (v.type == Value::Int) return static_cast<double>(v.int_val);
    if (v.type == Value::Float) return v.float_val;
    fail(std::string(who) + " expects a number but got " + v.type_name());
}

long long whole(const Value& v, const char* who) {
    if (v.type == Value::Int) return v.int_val;
    fail(std::string(who) + " expects an integer but got " + v.type_name());
}

const std::string& text(const Value& v, const char* who) {
    if (v.type != Value::Str) fail(std::string(who) + " expects a string but got " + v.type_name());
    return *v.str_val;
}

void arity(const Args& a, size_t lo, size_t hi, const char* who, const char* usage) {
    if (a.size() < lo || a.size() > hi) fail(std::string(who) + " expects " + usage);
}

Value call_value(VM& vm, const Value& f, std::vector<Value> call_args, const char* who) {
    if (f.type != Value::Func || !f.func_val) fail(std::string(who) + " expects a function as an argument");
    if (f.func_val->is_native) return f.func_val->native(vm, call_args);
    return vm.call_function(f.func_val->func_index, call_args, f.func_val->upvalues);
}

int compare_values(const Value& a, const Value& b, const char* who) {
    if (a.type == Value::Int && b.type == Value::Int) return a.int_val < b.int_val ? -1 : (a.int_val > b.int_val ? 1 : 0);
    if (is_number(a) && is_number(b)) {
        const int c = compare_mixed_numbers(a, b);
        if (c == 2) fail(std::string(who) + " cannot order NaN");
        return c;
    }
    if (a.type == Value::Str && b.type == Value::Str) {
        const int c = a.str_val->compare(*b.str_val);
        return c < 0 ? -1 : (c > 0 ? 1 : 0);
    }
    fail(std::string(who) + " can only compare numbers with numbers or strings with strings");
}

std::vector<Value> values_of(const Value& v, const char* who) {
    switch (v.type) {
        case Value::Vec: return *v.vec_val;
        case Value::F64Array: {
            std::vector<Value> out;
            out.reserve(v.f64_array_val->size());
            for (double x : *v.f64_array_val) out.push_back(Value::make_float(x));
            return out;
        }
        case Value::I64Array: {
            std::vector<Value> out;
            out.reserve(v.i64_array_val->size());
            for (long long x : *v.i64_array_val) out.push_back(Value::make_int(x));
            return out;
        }
        case Value::Str: {
            std::vector<Value> out;
            const std::string& s = *v.str_val;
            for (size_t i = 0; i < s.size();) {
                const size_t step = utf8_step(s, i);
                out.push_back(Value::make_str(s.substr(i, step)));
                i += step;
            }
            return out;
        }
        default: fail(std::string(who) + " expects a vector, array or string but got " + v.type_name());
    }
}

std::vector<double> doubles_of(const Value& v, const char* who) {
    std::vector<double> out;
    if (v.type == Value::F64Array) return *v.f64_array_val;
    if (v.type == Value::I64Array) {
        for (long long x : *v.i64_array_val) out.push_back(static_cast<double>(x));
        return out;
    }
    if (v.type == Value::Vec) {
        for (const auto& x : *v.vec_val) out.push_back(num(x, who));
        return out;
    }
    fail(std::string(who) + " expects a vector or array of numbers but got " + v.type_name());
}

size_t length_of(const Value& v) {
    switch (v.type) {
        case Value::Vec: return v.vec_val->size();
        case Value::F64Array: return v.f64_array_val->size();
        case Value::I64Array: return v.i64_array_val->size();
        case Value::Str: return v.str_val->char_count();
        default: return 0;
    }
}

bool mul_overflows(long long a, long long b, long long& out) {
    return __builtin_mul_overflow(a, b, &out);
}

std::string ascii_lower(std::string s) {
    for (auto& c : s) if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string ascii_upper(std::string s) {
    for (auto& c : s) if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

bool ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string strip_text(const std::string& s, const std::string* chars, bool left, bool right) {
    auto strip_char = [&](unsigned char c) {
        return chars ? chars->find(static_cast<char>(c)) != std::string::npos : ascii_space(c);
    };
    size_t a = 0;
    size_t b = s.size();
    if (left) while (a < b && strip_char(static_cast<unsigned char>(s[a]))) a++;
    if (right) while (b > a && strip_char(static_cast<unsigned char>(s[b - 1]))) b--;
    return s.substr(a, b - a);
}

bool all_chars(const std::string& s, int (*pred)(int)) {
    if (s.empty()) return false;
    for (unsigned char c : s) if (!pred(c)) return false;
    return true;
}

std::string pad_text(const std::string& s, long long width, const std::string& fill, int mode, const char* who) {
    if (utf8_count(fill) != 1) fail(std::string(who) + " fill must be a single character");
    const long long have = static_cast<long long>(utf8_count(s));
    if (width <= have) return s;
    const long long gap = width - have;
    if (static_cast<unsigned long long>(gap) > (1ULL << 30) / fill.size())
        fail(std::string(who) + " would build a string larger than 1 GiB");
    long long left = 0;
    long long right = 0;
    if (mode == 0) right = gap;
    else if (mode == 1) left = gap;
    else {
        left = gap / 2;
        right = gap - left;
    }
    std::string out;
    for (long long i = 0; i < left; i++) out += fill;
    out += s;
    for (long long i = 0; i < right; i++) out += fill;
    return out;
}

void sha256_block(uint32_t* h, const unsigned char* p) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) | (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + mj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

std::string to_hex(const unsigned char* data, size_t n) {
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        out.push_back(digits[data[i] >> 4]);
        out.push_back(digits[data[i] & 15]);
    }
    return out;
}

std::string sha256_hex(const std::string& msg) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string data = msg;
    const uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
    data.push_back(static_cast<char>(0x80));
    while (data.size() % 64 != 56) data.push_back('\0');
    for (int i = 7; i >= 0; i--) data.push_back(static_cast<char>((bits >> (i * 8)) & 0xff));
    for (size_t off = 0; off < data.size(); off += 64) sha256_block(h, reinterpret_cast<const unsigned char*>(data.data()) + off);
    unsigned char out[32];
    for (int i = 0; i < 8; i++) {
        out[i * 4] = static_cast<unsigned char>(h[i] >> 24);
        out[i * 4 + 1] = static_cast<unsigned char>(h[i] >> 16);
        out[i * 4 + 2] = static_cast<unsigned char>(h[i] >> 8);
        out[i * 4 + 3] = static_cast<unsigned char>(h[i]);
    }
    return to_hex(out, 32);
}

std::string md5_hex(const std::string& msg) {
    static const uint32_t s[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                   5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
                                   4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                   6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    uint32_t k[64];
    for (int i = 0; i < 64; i++) k[i] = static_cast<uint32_t>(std::floor(std::fabs(std::sin(i + 1.0)) * 4294967296.0));
    uint32_t a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    std::string data = msg;
    const uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
    data.push_back(static_cast<char>(0x80));
    while (data.size() % 64 != 56) data.push_back('\0');
    for (int i = 0; i < 8; i++) data.push_back(static_cast<char>((bits >> (i * 8)) & 0xff));
    for (size_t off = 0; off < data.size(); off += 64) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(data.data()) + off;
        uint32_t m[16];
        for (int i = 0; i < 16; i++)
            m[i] = uint32_t(p[i * 4]) | (uint32_t(p[i * 4 + 1]) << 8) | (uint32_t(p[i * 4 + 2]) << 16) | (uint32_t(p[i * 4 + 3]) << 24);
        uint32_t a = a0, b = b0, c = c0, d = d0;
        for (int i = 0; i < 64; i++) {
            uint32_t f;
            int g;
            if (i < 16) { f = (b & c) | (~b & d); g = i; }
            else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
            else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) % 16; }
            else { f = c ^ (b | ~d); g = (7 * i) % 16; }
            f = f + a + k[i] + m[g];
            a = d; d = c; c = b;
            b = b + ((f << s[i]) | (f >> (32 - s[i])));
        }
        a0 += a; b0 += b; c0 += c; d0 += d;
    }
    unsigned char out[16];
    const uint32_t parts[4] = {a0, b0, c0, d0};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) out[i * 4 + j] = static_cast<unsigned char>(parts[i] >> (j * 8));
    return to_hex(out, 16);
}

std::string base64_encode_text(const std::string& in) {
    static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i + 2 < in.size()) {
        const uint32_t n = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8) | uint32_t(uint8_t(in[i + 2]));
        out.push_back(table[(n >> 18) & 63]);
        out.push_back(table[(n >> 12) & 63]);
        out.push_back(table[(n >> 6) & 63]);
        out.push_back(table[n & 63]);
        i += 3;
    }
    if (i + 1 == in.size()) {
        const uint32_t n = uint32_t(uint8_t(in[i])) << 16;
        out.push_back(table[(n >> 18) & 63]);
        out.push_back(table[(n >> 12) & 63]);
        out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t n = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8);
        out.push_back(table[(n >> 18) & 63]);
        out.push_back(table[(n >> 12) & 63]);
        out.push_back(table[(n >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

std::string base64_decode_text(const std::string& in) {
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    size_t seen = 0;
    for (char ch : in) {
        if (ch == '=' || ch == '\n' || ch == '\r' || ch == ' ') continue;
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else fail("base64_decode: the text contains a character that is not base64");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        seen++;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xff));
        }
    }
    if (seen % 4 == 1) fail("base64_decode: the text has an impossible length");
    return out;
}

const Regex& regex_for(const std::string& pattern, const char* who) {
    static thread_local std::unordered_map<std::string, std::shared_ptr<const Regex>> cache;
    auto found = cache.find(pattern);
    if (found != cache.end()) return *found->second;
    if (cache.size() > 256) cache.clear();
    std::string error;
    std::shared_ptr<const Regex> compiled = Regex::compile(pattern, error);
    if (!compiled) {
        const std::string shown = pattern.size() > 60 ? pattern.substr(0, 57) + "..." : pattern;
        fail(std::string(who) + ": invalid regular expression '" + shown + "': " + error);
    }
    return *cache.emplace(pattern, std::move(compiled)).first->second;
}

std::size_t step_one_char(const std::string& s, std::size_t at) {
    if (at >= s.size()) return 1;
    return utf8_step(s, at);
}

template <typename Visit>
void for_each_match(const Regex& re, const std::string& text, bool want_groups, const std::string& who, Visit visit) {
    std::vector<int> caps;
    std::size_t pos = 0;
    std::size_t count = 0;
    while (pos <= text.size()) {
        if (!re.search(text, pos, caps, want_groups)) break;
        if (++count > 20000000) fail(who + " found more than 20000000 matches");
        const std::size_t start = static_cast<std::size_t>(caps[0]);
        const std::size_t end = static_cast<std::size_t>(caps[1]);
        if (!visit(caps)) break;
        if (end == start) {
            if (end >= text.size()) break;
            pos = end + step_one_char(text, end);
        } else {
            pos = end;
        }
    }
}

std::string expand_replacement(const std::string& repl, const std::string& text, const std::vector<int>& caps, int groups) {
    std::string out;
    for (std::size_t i = 0; i < repl.size(); i++) {
        const char c = repl[i];
        if (c != '$' || i + 1 >= repl.size()) {
            out.push_back(c);
            continue;
        }
        const char d = repl[i + 1];
        if (d == '$') {
            out.push_back('$');
            i++;
        } else if (d == '&') {
            out.append(text, static_cast<std::size_t>(caps[0]), static_cast<std::size_t>(caps[1] - caps[0]));
            i++;
        } else if (d >= '0' && d <= '9') {
            int n = d - '0';
            std::size_t used = 1;
            if (i + 2 < repl.size() && repl[i + 2] >= '0' && repl[i + 2] <= '9') {
                const int two = n * 10 + (repl[i + 2] - '0');
                if (two >= 1 && two <= groups) {
                    n = two;
                    used = 2;
                }
            }
            if (n >= 1 && n <= groups) {
                const int a = caps[static_cast<std::size_t>(2 * n)];
                const int b = caps[static_cast<std::size_t>(2 * n + 1)];
                if (a >= 0 && b >= a) out.append(text, static_cast<std::size_t>(a), static_cast<std::size_t>(b - a));
                i += used;
            } else {
                out.push_back('$');
            }
        } else {
            out.push_back('$');
        }
    }
    return out;
}

std::tm to_tm(double ts, bool local) {
    const std::time_t t = static_cast<std::time_t>(std::floor(ts));
    std::tm out{};
#ifdef _WIN32
    if (local) localtime_s(&out, &t);
    else gmtime_s(&out, &t);
#else
    if (local) localtime_r(&t, &out);
    else gmtime_r(&t, &out);
#endif
    return out;
}

Value int_value(long long v) { return Value::make_int(v); }

long long checked_factorial(long long n) {
    if (n < 0) fail("factorial expects a non-negative integer");
    long long acc = 1;
    for (long long i = 2; i <= n; i++) {
        if (mul_overflows(acc, i, acc)) fail("factorial(" + std::to_string(n) + ") does not fit in a 64-bit integer (the limit is 20)");
    }
    return acc;
}

}

void register_lang_builtins(VM& host) {
    auto& b = host.builtins_table();

    b["__ternary"] = [](VM&, Args&) -> Value { fail("internal error: conditional expression was not compiled"); };

    b["__kw"] = [](VM&, Args&) -> Value {
        fail("keyword arguments (name=value) only work when calling a function that was declared with func");
    };

    b["__pos"] = [](VM&, Args& a) -> Value {
        if (a.size() != 1 || !is_number(a[0])) fail("unary + expects a number");
        return a[0];
    };

    b["__in"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2) fail("'in' needs a value and a container");
        const Value& c = a[0];
        const Value& item = a[1];
        switch (c.type) {
            case Value::Str:
                if (item.type != Value::Str) fail("'in' on a string needs a string on the left (got " + item.type_name() + ")");
                return Value::make_bool(c.str_val->find(*item.str_val) != std::string::npos);
            case Value::Vec:
                for (const auto& e : *c.vec_val) if (values_equal(e, item)) return Value::make_bool(true);
                return Value::make_bool(false);
            case Value::Dict:
                if (item.type != Value::Str) return Value::make_bool(false);
                return Value::make_bool(c.dict_val->count(*item.str_val) > 0);
            case Value::F64Array:
                if (!is_number(item)) return Value::make_bool(false);
                for (double x : *c.f64_array_val) if (x == num(item, "in")) return Value::make_bool(true);
                return Value::make_bool(false);
            case Value::I64Array:
                if (!is_number(item)) return Value::make_bool(false);
                for (long long x : *c.i64_array_val)
                    if (item.type == Value::Int ? x == item.int_val : static_cast<double>(x) == item.float_val) return Value::make_bool(true);
                return Value::make_bool(false);
            default:
                fail("'in' needs a string, vector, dict or array on the right (got " + c.type_name() + ")");
        }
    };

    b["__slice"] = [](VM&, Args& a) -> Value {
        if (a.size() != 3) fail("slice expects (sequence, start, stop)");
        const Value& c = a[0];
        if (c.type != Value::Str && c.type != Value::Vec && c.type != Value::F64Array && c.type != Value::I64Array)
            fail("slicing works on strings, vectors and arrays (got " + c.type_name() + ")");
        for (int k = 1; k < 3; k++)
            if (a[k].type != Value::Int && a[k].type != Value::None) fail("slice bounds must be integers");
        const long long n = static_cast<long long>(length_of(c));
        long long first = a[1].type == Value::None ? 0 : a[1].int_val;
        long long last = a[2].type == Value::None ? n : a[2].int_val;
        const long long raw_first = first;
        const long long raw_last = last;
        if (first < 0) first += n;
        if (last < 0) last += n;
        if (first < 0 || last < first || last > n)
            fail("slice [" + std::to_string(raw_first) + ":" + std::to_string(raw_last) + "] is outside a sequence of length " + std::to_string(n));
        if (c.type == Value::Str) {
            const StrObj& s = *c.str_val;
            const size_t from = s.byte_offset(static_cast<size_t>(first));
            const size_t to = first == last ? from : s.byte_offset(static_cast<size_t>(last));
            return Value::make_str(s.substr(from, to - from));
        }
        if (c.type == Value::F64Array) {
            Value out = Value::make_f64_array(0);
            out.f64_array_val->assign(c.f64_array_val->begin() + first, c.f64_array_val->begin() + last);
            return out;
        }
        if (c.type == Value::I64Array) {
            Value out = Value::make_i64_array(0);
            out.i64_array_val->assign(c.i64_array_val->begin() + first, c.i64_array_val->begin() + last);
            return out;
        }
        return Value::make_vec(std::vector<Value>(c.vec_val->begin() + first, c.vec_val->begin() + last));
    };

    b["__floordiv"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2 || !is_number(a[0]) || !is_number(a[1])) fail("// expects two numbers");
        if (a[0].type == Value::Int && a[1].type == Value::Int) {
            const long long x = a[0].int_val;
            const long long y = a[1].int_val;
            if (y == 0) fail("integer division by zero in //");
            if (x == std::numeric_limits<long long>::min() && y == -1) fail("integer overflow in //");
            long long q = x / y;
            if ((x % y != 0) && ((x < 0) != (y < 0))) q--;
            return Value::make_int(q);
        }
        return Value::make_float(std::floor(num(a[0], "//") / num(a[1], "//")));
    };

    b["__pow"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2 || !is_number(a[0]) || !is_number(a[1])) fail("** expects two numbers");
        if (a[0].type == Value::Int && a[1].type == Value::Int && a[1].int_val >= 0) {
            long long result = 1;
            long long base = a[0].int_val;
            long long exp = a[1].int_val;
            while (exp > 0) {
                if (exp & 1) {
                    if (mul_overflows(result, base, result)) fail("integer overflow in **; use floats for results this large");
                }
                exp >>= 1;
                if (exp > 0 && mul_overflows(base, base, base)) fail("integer overflow in **; use floats for results this large");
            }
            return Value::make_int(result);
        }
        return Value::make_float(std::pow(num(a[0], "**"), num(a[1], "**")));
    };

    auto bit_binary = [&b](const char* name, const char* shown, long long (*op)(long long, long long)) {
        b[name] = [shown, op](VM&, Args& a) -> Value {
            if (a.size() != 2 || a[0].type != Value::Int || a[1].type != Value::Int)
                fail(std::string(shown) + " expects two integers");
            return Value::make_int(op(a[0].int_val, a[1].int_val));
        };
    };
    bit_binary("__band", "&", [](long long x, long long y) { return x & y; });
    bit_binary("__bor", "|", [](long long x, long long y) { return x | y; });
    bit_binary("__bxor", "^", [](long long x, long long y) { return x ^ y; });
    b["__shl"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2 || a[0].type != Value::Int || a[1].type != Value::Int) fail("<< expects two integers");
        const long long x = a[0].int_val;
        const long long s = a[1].int_val;
        if (s < 0 || s > 62) fail("shift amount must be between 0 and 62");
        const long long r = static_cast<long long>(static_cast<unsigned long long>(x) << s);
        if ((r >> s) != x) fail("integer overflow in <<");
        return Value::make_int(r);
    };
    b["__shr"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2 || a[0].type != Value::Int || a[1].type != Value::Int) fail(">> expects two integers");
        const long long s = a[1].int_val;
        if (s < 0 || s > 63) fail("shift amount must be between 0 and 63");
        return Value::make_int(a[0].int_val >> s);
    };
    b["__bnot"] = [](VM&, Args& a) -> Value {
        if (a.size() != 1 || a[0].type != Value::Int) fail("~ expects an integer");
        return Value::make_int(~a[0].int_val);
    };

    b["__fstr"] = [](VM&, Args& a) -> Value {
        if (a.size() != 1) fail("f-string expression expects one value");
        if (a[0].type == Value::Str) return a[0];
        return Value::make_str(a[0].to_display());
    };
    b["__fspec"] = [](VM& vm, Args& a) -> Value {
        if (a.size() != 2 || a[1].type != Value::Str) fail("f-string format expects (value, spec)");
        Args call{Value::make_str("{:" + *a[1].str_val + "}"), a[0]};
        return vm.builtins_table().at("format")(vm, call);
    };
    b["__append"] = [](VM&, Args& a) -> Value {
        if (a.size() != 2 || a[0].type != Value::Vec) fail("internal error: comprehension target is not a vector");
        a[0].vec_val->push_back(a[1]);
        return Value::make_none();
    };

    b["assert"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "bc::assert", "(condition) or (condition, message)");
        if (a[0].is_truthy()) return Value::make_none();
        if (a.size() == 2) fail("assertion failed: " + a[1].to_display());
        fail("assertion failed");
    };

    b["write"] = [](VM&, Args& a) -> Value {
        for (const auto& v : a) std::cout << v.to_display();
        std::cout.flush();
        return Value::make_none();
    };
    b["flush"] = [](VM&, Args& a) -> Value {
        arity(a, 0, 0, "bc::flush", "()");
        std::cout.flush();
        return Value::make_none();
    };
    b["err"] = [](VM&, Args& a) -> Value {
        std::string line;
        for (const auto& v : a) line += v.to_display();
        std::cerr << line << "\n";
        return Value::make_none();
    };

    b["capitalize"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::capitalize", "(string)");
        const std::string& s = text(a[0], "bc::capitalize");
        if (s.empty()) return a[0];
        const size_t first = utf8_step(s, 0);
        return Value::make_str(ascii_upper(s.substr(0, first)) + ascii_lower(s.substr(first)));
    };
    b["title"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::title", "(string)");
        std::string s = ascii_lower(text(a[0], "bc::title"));
        bool start = true;
        for (auto& c : s) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (std::isalpha(u)) {
                if (start) c = static_cast<char>(std::toupper(u));
                start = false;
            } else if (u < 0x80) {
                start = !std::isdigit(u) && c != '\'';
            }
        }
        return Value::make_str(std::move(s));
    };
    auto strip_fn = [&b](const char* name, bool left, bool right) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, left, right](VM&, Args& a) -> Value {
            arity(a, 1, 2, label.c_str(), "(string) or (string, characters)");
            const std::string& s = text(a[0], label.c_str());
            if (a.size() == 2) {
                const std::string& chars = text(a[1], label.c_str());
                return Value::make_str(strip_text(s, &chars, left, right));
            }
            return Value::make_str(strip_text(s, nullptr, left, right));
        };
    };
    strip_fn("strip", true, true);
    strip_fn("lstrip", true, false);
    strip_fn("rstrip", false, true);

    b["remove_prefix"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::remove_prefix", "(string, prefix)");
        const std::string& s = text(a[0], "bc::remove_prefix");
        const std::string& p = text(a[1], "bc::remove_prefix");
        if (!p.empty() && s.compare(0, p.size(), p) == 0) return Value::make_str(s.substr(p.size()));
        return a[0];
    };
    b["remove_suffix"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::remove_suffix", "(string, suffix)");
        const std::string& s = text(a[0], "bc::remove_suffix");
        const std::string& p = text(a[1], "bc::remove_suffix");
        if (!p.empty() && s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0)
            return Value::make_str(s.substr(0, s.size() - p.size()));
        return a[0];
    };
    b["count"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::count", "(string, part) or (vector, value)");
        if (a[0].type == Value::Str) {
            const std::string& s = *a[0].str_val;
            const std::string& part = text(a[1], "bc::count");
            if (part.empty()) fail("bc::count needs a non-empty part to look for");
            long long n = 0;
            for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) n++;
            return Value::make_int(n);
        }
        long long n = 0;
        for (const auto& e : values_of(a[0], "bc::count")) if (values_equal(e, a[1])) n++;
        return Value::make_int(n);
    };
    b["rfind"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::rfind", "(string, part)");
        const std::string& s = text(a[0], "bc::rfind");
        const size_t at = s.rfind(text(a[1], "bc::rfind"));
        if (at == std::string::npos) return Value::make_int(-1);
        return Value::make_int(static_cast<long long>(a[0].str_val->char_index_of_byte(at)));
    };
    auto class_fn = [&b](const char* name, int (*pred)(int)) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, pred](VM&, Args& a) -> Value {
            arity(a, 1, 1, label.c_str(), "(string)");
            return Value::make_bool(all_chars(text(a[0], label.c_str()), pred));
        };
    };
    class_fn("is_digit", [](int c) { return std::isdigit(c); });
    class_fn("is_alpha", [](int c) { return std::isalpha(c); });
    class_fn("is_alnum", [](int c) { return std::isalnum(c); });
    class_fn("is_space", [](int c) { return ascii_space(static_cast<unsigned char>(c)) ? 1 : 0; });
    b["is_upper"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::is_upper", "(string)");
        const std::string& s = text(a[0], "bc::is_upper");
        bool any = false;
        for (unsigned char c : s) {
            if (std::islower(c)) return Value::make_bool(false);
            if (std::isupper(c)) any = true;
        }
        return Value::make_bool(any);
    };
    b["is_lower"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::is_lower", "(string)");
        const std::string& s = text(a[0], "bc::is_lower");
        bool any = false;
        for (unsigned char c : s) {
            if (std::isupper(c)) return Value::make_bool(false);
            if (std::islower(c)) any = true;
        }
        return Value::make_bool(any);
    };
    auto pad_fn = [&b](const char* name, int mode) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, mode](VM&, Args& a) -> Value {
            arity(a, 2, 3, label.c_str(), "(string, width) or (string, width, fill)");
            const std::string fill = a.size() == 3 ? text(a[2], label.c_str()) : std::string(" ");
            return Value::make_str(pad_text(text(a[0], label.c_str()), whole(a[1], label.c_str()), fill, mode, label.c_str()));
        };
    };
    pad_fn("ljust", 0);
    pad_fn("rjust", 1);
    pad_fn("center", 2);

    b["get"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 3, "bc::get", "(container, key) or (container, key, default)");
        const Value fallback = a.size() == 3 ? a[2] : Value::make_none();
        if (a[0].type == Value::Dict) {
            if (a[1].type != Value::Str) return fallback;
            auto it = a[0].dict_val->find(*a[1].str_val);
            if (it == a[0].dict_val->end()) return fallback;
            return it->second;
        }
        if (a[0].type == Value::Vec || a[0].type == Value::F64Array || a[0].type == Value::I64Array) {
            if (a[1].type != Value::Int) return fallback;
            const long long n = static_cast<long long>(length_of(a[0]));
            long long i = a[1].int_val;
            if (i < 0) i += n;
            if (i < 0 || i >= n) return fallback;
            if (a[0].type == Value::Vec) return (*a[0].vec_val)[static_cast<size_t>(i)];
            if (a[0].type == Value::F64Array) return Value::make_float((*a[0].f64_array_val)[static_cast<size_t>(i)]);
            return Value::make_int((*a[0].i64_array_val)[static_cast<size_t>(i)]);
        }
        fail("bc::get expects a dict, vector or array but got " + a[0].type_name());
    };

    b["enumerate"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "bc::enumerate", "(sequence) or (sequence, start)");
        long long start = a.size() == 2 ? whole(a[1], "bc::enumerate") : 0;
        std::vector<Value> out;
        for (auto& v : values_of(a[0], "bc::enumerate")) {
            out.push_back(Value::make_vec({Value::make_int(start++), std::move(v)}));
        }
        return Value::make_vec(std::move(out));
    };
    b["extend"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::extend", "(vector, other)");
        if (a[0].type != Value::Vec) fail("bc::extend expects a vector as its first argument");
        std::vector<Value> more = values_of(a[1], "bc::extend");
        for (auto& v : more) a[0].vec_val->push_back(std::move(v));
        return Value::make_none();
    };
    b["concat"] = [](VM&, Args& a) -> Value {
        if (a.empty()) fail("bc::concat expects at least one vector");
        std::vector<Value> out;
        for (const auto& v : a) {
            if (v.type != Value::Vec) fail("bc::concat expects vectors but got " + v.type_name());
            out.insert(out.end(), v.vec_val->begin(), v.vec_val->end());
        }
        return Value::make_vec(std::move(out));
    };
    b["flatten"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::flatten", "(vector of vectors)");
        if (a[0].type != Value::Vec) fail("bc::flatten expects a vector but got " + a[0].type_name());
        std::vector<Value> out;
        for (const auto& item : *a[0].vec_val) {
            if (item.type == Value::Vec) out.insert(out.end(), item.vec_val->begin(), item.vec_val->end());
            else out.push_back(item);
        }
        return Value::make_vec(std::move(out));
    };
    auto end_fn = [&b](const char* name, bool want_first) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, want_first](VM&, Args& a) -> Value {
            arity(a, 1, 2, label.c_str(), "(sequence) or (sequence, default)");
            std::vector<Value> items = values_of(a[0], label.c_str());
            if (items.empty()) {
                if (a.size() == 2) return a[1];
                fail(label + " was given an empty sequence");
            }
            return want_first ? items.front() : items.back();
        };
    };
    end_fn("first", true);
    end_fn("last", false);
    b["take"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::take", "(sequence, count)");
        std::vector<Value> items = values_of(a[0], "bc::take");
        const long long n = std::max<long long>(0, whole(a[1], "bc::take"));
        if (static_cast<size_t>(n) < items.size()) items.resize(static_cast<size_t>(n));
        return Value::make_vec(std::move(items));
    };
    b["drop"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::drop", "(sequence, count)");
        std::vector<Value> items = values_of(a[0], "bc::drop");
        const long long n = std::max<long long>(0, whole(a[1], "bc::drop"));
        if (static_cast<size_t>(n) >= items.size()) return Value::make_vec({});
        items.erase(items.begin(), items.begin() + n);
        return Value::make_vec(std::move(items));
    };
    b["chunk"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::chunk", "(sequence, size)");
        std::vector<Value> items = values_of(a[0], "bc::chunk");
        const long long n = whole(a[1], "bc::chunk");
        if (n <= 0) fail("bc::chunk needs a size of at least 1");
        std::vector<Value> out;
        for (size_t i = 0; i < items.size(); i += static_cast<size_t>(n)) {
            const size_t end = std::min(items.size(), i + static_cast<size_t>(n));
            out.push_back(Value::make_vec(std::vector<Value>(items.begin() + i, items.begin() + end)));
        }
        return Value::make_vec(std::move(out));
    };
    auto by_fn = [&b](const char* name, bool want_max) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, want_max](VM& vm, Args& a) -> Value {
            arity(a, 2, 2, label.c_str(), "(sequence, key function)");
            std::vector<Value> items = values_of(a[0], label.c_str());
            if (items.empty()) fail(label + " was given an empty sequence");
            size_t best = 0;
            Value best_key = call_value(vm, a[1], {items[0]}, label.c_str());
            for (size_t i = 1; i < items.size(); i++) {
                Value k = call_value(vm, a[1], {items[i]}, label.c_str());
                const int c = compare_values(k, best_key, label.c_str());
                if (want_max ? c > 0 : c < 0) {
                    best = i;
                    best_key = std::move(k);
                }
            }
            return items[best];
        };
    };
    by_fn("min_by", false);
    by_fn("max_by", true);
    b["group_by"] = [](VM& vm, Args& a) -> Value {
        arity(a, 2, 2, "bc::group_by", "(sequence, key function)");
        DictMap groups;
        for (auto& item : values_of(a[0], "bc::group_by")) {
            Value k = call_value(vm, a[1], {item}, "bc::group_by");
            const std::string key = k.type == Value::Str ? *k.str_val : k.to_display();
            auto it = groups.find(key);
            if (it == groups.end()) it = groups.emplace(key, Value::make_vec({})).first;
            it->second.vec_val->push_back(item);
        }
        return Value::make_dict(std::move(groups));
    };
    b["binary_search"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::binary_search", "(sorted sequence, value)");
        std::vector<Value> items = values_of(a[0], "bc::binary_search");
        long long lo = 0;
        long long hi = static_cast<long long>(items.size()) - 1;
        while (lo <= hi) {
            const long long mid = lo + (hi - lo) / 2;
            const int c = compare_values(items[static_cast<size_t>(mid)], a[1], "bc::binary_search");
            if (c == 0) return Value::make_int(mid);
            if (c < 0) lo = mid + 1;
            else hi = mid - 1;
        }
        return Value::make_int(-1);
    };
    b["sort_desc"] = [](VM& vm, Args& a) -> Value {
        arity(a, 1, 1, "bc::sort_desc", "(vector)");
        Args first{a[0]};
        Value sorted = vm.builtins_table().at("sort")(vm, first);
        Args second{sorted};
        return vm.builtins_table().at("reverse")(vm, second);
    };
    b["argsort"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::argsort", "(sequence)");
        std::vector<Value> items = values_of(a[0], "bc::argsort");
        std::vector<size_t> order(items.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
            return compare_values(items[x], items[y], "bc::argsort") < 0;
        });
        std::vector<Value> out;
        for (size_t i : order) out.push_back(Value::make_int(static_cast<long long>(i)));
        return Value::make_vec(std::move(out));
    };
    b["argmin"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::argmin", "(sequence of numbers)");
        std::vector<double> d = doubles_of(a[0], "bc::argmin");
        if (d.empty()) fail("bc::argmin was given an empty sequence");
        size_t best = 0;
        for (size_t i = 1; i < d.size(); i++) if (d[i] < d[best]) best = i;
        return Value::make_int(static_cast<long long>(best));
    };
    b["cumsum"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::cumsum", "(sequence of numbers)");
        if (a[0].type == Value::F64Array) {
            Value out = Value::make_f64_array(a[0].f64_array_val->size());
            double acc = 0;
            for (size_t i = 0; i < out.f64_array_val->size(); i++) (*out.f64_array_val)[i] = acc += (*a[0].f64_array_val)[i];
            return out;
        }
        if (a[0].type == Value::I64Array) {
            Value out = Value::make_i64_array(a[0].i64_array_val->size());
            long long acc = 0;
            for (size_t i = 0; i < out.i64_array_val->size(); i++) {
                if (__builtin_add_overflow(acc, (*a[0].i64_array_val)[i], &acc)) fail("integer overflow in bc::cumsum");
                (*out.i64_array_val)[i] = acc;
            }
            return out;
        }
        std::vector<Value> out;
        Value acc = Value::make_int(0);
        for (const auto& v : values_of(a[0], "bc::cumsum")) {
            if (!is_number(v)) fail("bc::cumsum expects numbers");
            if (acc.type == Value::Int && v.type == Value::Int) {
                long long r;
                if (__builtin_add_overflow(acc.int_val, v.int_val, &r)) fail("integer overflow in bc::cumsum");
                acc = Value::make_int(r);
            } else {
                acc = Value::make_float(num(acc, "bc::cumsum") + num(v, "bc::cumsum"));
            }
            out.push_back(acc);
        }
        return Value::make_vec(std::move(out));
    };
    b["prod"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::prod", "(sequence of numbers)");
        Value acc = Value::make_int(1);
        for (const auto& v : values_of(a[0], "bc::prod")) {
            if (!is_number(v)) fail("bc::prod expects numbers");
            if (acc.type == Value::Int && v.type == Value::Int) {
                long long r;
                if (mul_overflows(acc.int_val, v.int_val, r)) fail("integer overflow in bc::prod");
                acc = Value::make_int(r);
            } else {
                acc = Value::make_float(num(acc, "bc::prod") * num(v, "bc::prod"));
            }
        }
        return acc;
    };
    auto percentile_of = [](std::vector<double> d, double p, const char* who) {
        if (d.empty()) fail(std::string(who) + " was given an empty sequence");
        if (p < 0 || p > 100) fail(std::string(who) + " needs a percentage between 0 and 100");
        std::sort(d.begin(), d.end());
        const double pos = p / 100.0 * static_cast<double>(d.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        return d[lo] + (d[hi] - d[lo]) * (pos - static_cast<double>(lo));
    };
    b["median"] = [percentile_of](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::median", "(sequence of numbers)");
        return Value::make_float(percentile_of(doubles_of(a[0], "bc::median"), 50.0, "bc::median"));
    };
    b["percentile"] = [percentile_of](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::percentile", "(sequence of numbers, percent)");
        return Value::make_float(percentile_of(doubles_of(a[0], "bc::percentile"), num(a[1], "bc::percentile"), "bc::percentile"));
    };
    b["linspace"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 3, "bc::linspace", "(start, stop, count)");
        const double lo = num(a[0], "bc::linspace");
        const double hi = num(a[1], "bc::linspace");
        const long long n = whole(a[2], "bc::linspace");
        if (n < 0 || n > 50000000LL) fail("bc::linspace needs a count between 0 and 50000000");
        Value out = Value::make_f64_array(static_cast<size_t>(n));
        for (long long i = 0; i < n; i++)
            (*out.f64_array_val)[static_cast<size_t>(i)] = n == 1 ? lo : lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
        return out;
    };
    b["arange"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 3, "bc::arange", "(start, stop) or (start, stop, step)");
        const double lo = num(a[0], "bc::arange");
        const double hi = num(a[1], "bc::arange");
        const double step = a.size() == 3 ? num(a[2], "bc::arange") : 1.0;
        if (step == 0.0 || std::isnan(step)) fail("bc::arange needs a step that is not zero");
        const double count = std::ceil((hi - lo) / step);
        const long long n = count > 0 ? static_cast<long long>(count) : 0;
        if (n > 50000000LL) fail("bc::arange would create more than 50000000 values");
        Value out = Value::make_f64_array(static_cast<size_t>(n));
        for (long long i = 0; i < n; i++) (*out.f64_array_val)[static_cast<size_t>(i)] = lo + step * static_cast<double>(i);
        return out;
    };

    b["gcd"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::gcd", "(int, int)");
        long long x = std::llabs(whole(a[0], "bc::gcd"));
        long long y = std::llabs(whole(a[1], "bc::gcd"));
        while (y != 0) {
            const long long t = x % y;
            x = y;
            y = t;
        }
        return Value::make_int(x);
    };
    b["lcm"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::lcm", "(int, int)");
        long long x = std::llabs(whole(a[0], "bc::lcm"));
        long long y = std::llabs(whole(a[1], "bc::lcm"));
        if (x == 0 || y == 0) return Value::make_int(0);
        long long g = x;
        long long t = y;
        while (t != 0) {
            const long long r = g % t;
            g = t;
            t = r;
        }
        long long out;
        if (mul_overflows(x / g, y, out)) fail("integer overflow in bc::lcm");
        return Value::make_int(out);
    };
    b["hypot"] = [](VM&, Args& a) -> Value {
        if (a.size() < 2) fail("bc::hypot expects at least two numbers");
        double sum = 0;
        for (const auto& v : a) {
            const double x = num(v, "bc::hypot");
            sum += x * x;
        }
        return Value::make_float(std::sqrt(sum));
    };
    auto math1 = [&b](const char* name, double (*fn)(double)) {
        const std::string label = std::string("bc::") + name;
        b[name] = [label, fn](VM&, Args& a) -> Value {
            arity(a, 1, 1, label.c_str(), "(number)");
            return Value::make_float(fn(num(a[0], label.c_str())));
        };
    };
    math1("cbrt", [](double x) {
        double r = std::cbrt(x);
        if (std::isfinite(r) && r != 0.0) r -= (r * r * r - x) / (3.0 * r * r);
        return r;
    });
    math1("sinh", [](double x) { return std::sinh(x); });
    math1("cosh", [](double x) { return std::cosh(x); });
    math1("degrees", [](double x) { return x * 180.0 / 3.14159265358979323846; });
    math1("radians", [](double x) { return x * 3.14159265358979323846 / 180.0; });
    b["trunc"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::trunc", "(number)");
        if (a[0].type == Value::Int) return a[0];
        const double t = std::trunc(num(a[0], "bc::trunc"));
        if (std::isnan(t) || std::fabs(t) >= 9.2e18) return Value::make_float(t);
        return Value::make_int(static_cast<long long>(t));
    };
    b["factorial"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::factorial", "(non-negative int)");
        return Value::make_int(checked_factorial(whole(a[0], "bc::factorial")));
    };
    b["comb"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::comb", "(n, k)");
        const long long n = whole(a[0], "bc::comb");
        long long k = whole(a[1], "bc::comb");
        if (n < 0 || k < 0) fail("bc::comb expects non-negative integers");
        if (k > n) return Value::make_int(0);
        k = std::min(k, n - k);
        long long result = 1;
        for (long long i = 1; i <= k; i++) {
            long long scaled;
            if (mul_overflows(result, n - k + i, scaled)) fail("integer overflow in bc::comb");
            result = scaled / i;
        }
        return Value::make_int(result);
    };
    b["mod"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::mod", "(a, b)");
        if (a[0].type == Value::Int && a[1].type == Value::Int) {
            const long long y = a[1].int_val;
            if (y == 0) fail("bc::mod by zero");
            if (y == -1) return Value::make_int(0);
            long long r = a[0].int_val % y;
            if (r != 0 && ((r < 0) != (y < 0))) r += y;
            return Value::make_int(r);
        }
        const double y = num(a[1], "bc::mod");
        if (y == 0.0) fail("bc::mod by zero");
        double r = std::fmod(num(a[0], "bc::mod"), y);
        if (r != 0.0 && ((r < 0) != (y < 0))) r += y;
        return Value::make_float(r);
    };

    b["normal"] = [](VM&, Args& a) -> Value {
        arity(a, 0, 2, "bc::normal", "() or (mean, std)");
        const double mean = a.size() > 0 ? num(a[0], "bc::normal") : 0.0;
        const double sd = a.size() > 1 ? num(a[1], "bc::normal") : 1.0;
        if (sd < 0) fail("bc::normal needs a standard deviation that is not negative");
        std::normal_distribution<double> dist(mean, sd);
        return Value::make_float(dist(shared_rng()));
    };
    b["choice"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::choice", "(sequence)");
        std::vector<Value> items = values_of(a[0], "bc::choice");
        if (items.empty()) fail("bc::choice was given an empty sequence");
        std::uniform_int_distribution<size_t> dist(0, items.size() - 1);
        return items[dist(shared_rng())];
    };
    b["sample"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::sample", "(sequence, count)");
        std::vector<Value> items = values_of(a[0], "bc::sample");
        const long long k = whole(a[1], "bc::sample");
        if (k < 0 || static_cast<size_t>(k) > items.size()) fail("bc::sample needs a count between 0 and the length of the sequence");
        for (size_t i = 0; i < static_cast<size_t>(k); i++) {
            std::uniform_int_distribution<size_t> dist(i, items.size() - 1);
            std::swap(items[i], items[dist(shared_rng())]);
        }
        items.resize(static_cast<size_t>(k));
        return Value::make_vec(std::move(items));
    };

    b["time_format"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 3, "bc::time_format", "(seconds), (seconds, format) or (seconds, format, local)");
        const std::string fmt = a.size() >= 2 ? text(a[1], "bc::time_format") : std::string("%Y-%m-%d %H:%M:%S");
        const bool local = a.size() == 3 && a[2].is_truthy();
        std::tm parts = to_tm(num(a[0], "bc::time_format"), local);
        char buf[512];
        const size_t n = std::strftime(buf, sizeof buf, fmt.c_str(), &parts);
        if (n == 0 && !fmt.empty()) fail("bc::time_format: the format produced no text");
        return Value::make_str(std::string(buf, n));
    };
    b["time_parse"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::time_parse", "(text, format)");
#ifdef _WIN32
        fail("bc::time_parse is not available on this platform");
#else
        std::tm parts{};
        const std::string& s = text(a[0], "bc::time_parse");
        const char* end = strptime(s.c_str(), text(a[1], "bc::time_parse").c_str(), &parts);
        if (!end || *end != '\0') fail("bc::time_parse: '" + s + "' does not match the format");
        return Value::make_int(static_cast<long long>(timegm(&parts)));
#endif
    };
    b["date_parts"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 2, "bc::date_parts", "(seconds) or (seconds, local)");
        std::tm t = to_tm(num(a[0], "bc::date_parts"), a.size() == 2 && a[1].is_truthy());
        DictMap d;
        d.emplace("year", int_value(t.tm_year + 1900));
        d.emplace("month", int_value(t.tm_mon + 1));
        d.emplace("day", int_value(t.tm_mday));
        d.emplace("hour", int_value(t.tm_hour));
        d.emplace("minute", int_value(t.tm_min));
        d.emplace("second", int_value(t.tm_sec));
        d.emplace("weekday", int_value((t.tm_wday + 6) % 7));
        d.emplace("yearday", int_value(t.tm_yday + 1));
        return Value::make_dict(std::move(d));
    };

    b["cwd"] = [](VM&, Args& a) -> Value {
        arity(a, 0, 0, "bc::cwd", "no arguments");
        std::error_code ec;
        const fs::path p = fs::current_path(ec);
        if (ec) fail("bc::cwd: " + ec.message());
        return Value::make_str(p.string());
    };
    b["chdir"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::chdir", "(path)");
        std::error_code ec;
        fs::current_path(text(a[0], "bc::chdir"), ec);
        if (ec) fail("bc::chdir: " + ec.message());
        return Value::make_none();
    };
    b["setenv"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::setenv", "(name, value)");
        const std::string& name = text(a[0], "bc::setenv");
        const std::string& value = text(a[1], "bc::setenv");
        if (name.empty() || name.find('=') != std::string::npos) fail("bc::setenv needs a name without '='");
#ifdef _WIN32
        if (_putenv_s(name.c_str(), value.c_str()) != 0) fail("bc::setenv failed");
#else
        if (::setenv(name.c_str(), value.c_str(), 1) != 0) fail("bc::setenv failed");
#endif
        return Value::make_none();
    };
    b["file_size"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::file_size", "(path)");
        std::error_code ec;
        const auto n = fs::file_size(text(a[0], "bc::file_size"), ec);
        if (ec) fail("bc::file_size: " + ec.message());
        return Value::make_int(static_cast<long long>(n));
    };
    b["rename_file"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::rename_file", "(from, to)");
        std::error_code ec;
        fs::rename(text(a[0], "bc::rename_file"), text(a[1], "bc::rename_file"), ec);
        if (ec) fail("bc::rename_file: " + ec.message());
        return Value::make_none();
    };
    b["copy_file"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::copy_file", "(from, to)");
        std::error_code ec;
        fs::copy_file(text(a[0], "bc::copy_file"), text(a[1], "bc::copy_file"), fs::copy_options::overwrite_existing, ec);
        if (ec) fail("bc::copy_file: " + ec.message());
        return Value::make_none();
    };

    b["sha256"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::sha256", "(string)");
        return Value::make_str(sha256_hex(text(a[0], "bc::sha256")));
    };
    b["md5"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::md5", "(string)");
        return Value::make_str(md5_hex(text(a[0], "bc::md5")));
    };
    b["base64_encode"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::base64_encode", "(string)");
        return Value::make_str(base64_encode_text(text(a[0], "bc::base64_encode")));
    };
    b["base64_decode"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::base64_decode", "(string)");
        return Value::make_str(base64_decode_text(text(a[0], "bc::base64_decode")));
    };
    b["hex_encode"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::hex_encode", "(string)");
        const std::string& s = text(a[0], "bc::hex_encode");
        return Value::make_str(to_hex(reinterpret_cast<const unsigned char*>(s.data()), s.size()));
    };
    b["hex_decode"] = [](VM&, Args& a) -> Value {
        arity(a, 1, 1, "bc::hex_decode", "(string)");
        const std::string& s = text(a[0], "bc::hex_decode");
        if (s.size() % 2 != 0) fail("bc::hex_decode needs an even number of hex digits");
        auto digit = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            fail("bc::hex_decode: the text contains a character that is not a hex digit");
        };
        std::string out;
        for (size_t i = 0; i < s.size(); i += 2) out.push_back(static_cast<char>(digit(s[i]) * 16 + digit(s[i + 1])));
        return Value::make_str(std::move(out));
    };
    b["uuid4"] = [](VM&, Args& a) -> Value {
        arity(a, 0, 0, "bc::uuid4", "no arguments");
        unsigned char bytes[16];
        std::random_device entropy;
        for (size_t i = 0; i < 16; i += 4) {
            const unsigned int word = entropy();
            for (size_t k = 0; k < 4; k++) bytes[i + k] = static_cast<unsigned char>(word >> (8 * k));
        }
        bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0f) | 0x40);
        bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3f) | 0x80);
        const std::string h = to_hex(bytes, 16);
        return Value::make_str(h.substr(0, 8) + "-" + h.substr(8, 4) + "-" + h.substr(12, 4) + "-" + h.substr(16, 4) + "-" + h.substr(20));
    };

    b["re_test"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::re_test", "(pattern, text)");
        const Regex& re = regex_for(text(a[0], "bc::re_test"), "bc::re_test");
        std::vector<int> caps;
        return Value::make_bool(re.search(text(a[1], "bc::re_test"), 0, caps, false));
    };
    b["re_find"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::re_find", "(pattern, text)");
        const Regex& re = regex_for(text(a[0], "bc::re_find"), "bc::re_find");
        const std::string& s = text(a[1], "bc::re_find");
        std::vector<int> caps;
        if (!re.search(s, 0, caps, false)) return Value::make_none();
        return Value::make_str(s.substr(static_cast<std::size_t>(caps[0]), static_cast<std::size_t>(caps[1] - caps[0])));
    };
    b["re_groups"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::re_groups", "(pattern, text)");
        const Regex& re = regex_for(text(a[0], "bc::re_groups"), "bc::re_groups");
        const std::string& s = text(a[1], "bc::re_groups");
        std::vector<int> caps;
        if (!re.search(s, 0, caps, true)) return Value::make_none();
        std::vector<Value> out;
        for (int g = 1; g <= re.group_count(); g++) {
            const int from = caps[static_cast<std::size_t>(2 * g)];
            const int to = caps[static_cast<std::size_t>(2 * g + 1)];
            if (from < 0 || to < from) out.push_back(Value::make_none());
            else out.push_back(Value::make_str(s.substr(static_cast<std::size_t>(from), static_cast<std::size_t>(to - from))));
        }
        return Value::make_vec(std::move(out));
    };
    b["re_find_all"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::re_find_all", "(pattern, text)");
        const Regex& re = regex_for(text(a[0], "bc::re_find_all"), "bc::re_find_all");
        const std::string& s = text(a[1], "bc::re_find_all");
        std::vector<Value> out;
        for_each_match(re, s, false, "bc::re_find_all", [&](const std::vector<int>& caps) {
            out.push_back(Value::make_str(s.substr(static_cast<std::size_t>(caps[0]), static_cast<std::size_t>(caps[1] - caps[0]))));
            return true;
        });
        return Value::make_vec(std::move(out));
    };
    b["re_replace"] = [](VM&, Args& a) -> Value {
        arity(a, 3, 3, "bc::re_replace", "(pattern, text, replacement)");
        const Regex& re = regex_for(text(a[0], "bc::re_replace"), "bc::re_replace");
        const std::string& s = text(a[1], "bc::re_replace");
        const std::string& repl = text(a[2], "bc::re_replace");
        const bool needs_groups = repl.find('$') != std::string::npos;
        std::string out;
        std::size_t last = 0;
        for_each_match(re, s, needs_groups, "bc::re_replace", [&](const std::vector<int>& caps) {
            out.append(s, last, static_cast<std::size_t>(caps[0]) - last);
            out += needs_groups ? expand_replacement(repl, s, caps, re.group_count()) : repl;
            last = static_cast<std::size_t>(caps[1]);
            if (out.size() > (1ULL << 30)) fail("bc::re_replace would build a string larger than 1 GiB");
            return true;
        });
        out.append(s, last, std::string::npos);
        return Value::make_str(std::move(out));
    };
    b["re_split"] = [](VM&, Args& a) -> Value {
        arity(a, 2, 2, "bc::re_split", "(pattern, text)");
        const Regex& re = regex_for(text(a[0], "bc::re_split"), "bc::re_split");
        const std::string& s = text(a[1], "bc::re_split");
        std::vector<Value> out;
        std::size_t last = 0;
        for_each_match(re, s, false, "bc::re_split", [&](const std::vector<int>& caps) {
            if (caps[1] == caps[0]) return true;
            out.push_back(Value::make_str(s.substr(last, static_cast<std::size_t>(caps[0]) - last)));
            last = static_cast<std::size_t>(caps[1]);
            return true;
        });
        out.push_back(Value::make_str(s.substr(last)));
        return Value::make_vec(std::move(out));
    };
}

}
