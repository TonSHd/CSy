#include <string_view>
#include "native_jit.hpp"
#include "native_cache.hpp"
#include "native_vector.hpp"
#include "native_dict.hpp"
#include "native_numeric.hpp"
#include "resource.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
#include <tuple>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <sys/utsname.h>
#include <sys/mman.h>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "x64_asm.hpp"

namespace csy {

namespace {

bool debug_on() { return std::getenv("CSY_JIT_DEBUG") != nullptr; }
void dbg(const std::string& msg) {
    if (debug_on()) fprintf(stderr, "[csy][jit-debug] %s\n", msg.c_str());
}

enum class MathKind { AlwaysFloat1, AlwaysFloat2, AlwaysFloat3, Promote2, Pred1, ToInt, ToBool, Numeric2, Integer1, Integer2 };
struct MathBuiltin { MathKind kind; std::string c_expr_template; };

const std::unordered_map<std::string, MathBuiltin>& math_whitelist() {
    static const std::unordered_map<std::string, MathBuiltin> m = {
        {"sin",   {MathKind::AlwaysFloat1, "sin({0})"}},
        {"cos",   {MathKind::AlwaysFloat1, "cos({0})"}},
        {"tan",   {MathKind::AlwaysFloat1, "tan({0})"}},
        {"asin",  {MathKind::AlwaysFloat1, "asin({0})"}},
        {"acos",  {MathKind::AlwaysFloat1, "acos({0})"}},
        {"atan",  {MathKind::AlwaysFloat1, "atan({0})"}},
        {"sqrt",  {MathKind::AlwaysFloat1, "sqrt({0})"}},
        {"exp",   {MathKind::AlwaysFloat1, "exp({0})"}},
        {"log",   {MathKind::AlwaysFloat1, "log({0})"}},
        {"log2",  {MathKind::AlwaysFloat1, "log2({0})"}},
        {"log10", {MathKind::AlwaysFloat1, "log10({0})"}},
        {"floor", {MathKind::AlwaysFloat1, "floor({0})"}},
        {"ceil",  {MathKind::AlwaysFloat1, "ceil({0})"}},
        {"round", {MathKind::AlwaysFloat1, "round({0})"}},
        {"abs",   {MathKind::AlwaysFloat1, "fabs({0})"}},
        {"sign",  {MathKind::AlwaysFloat1, "csy_sign({0})"}},
        {"tanh",  {MathKind::AlwaysFloat1, "tanh({0})"}},
        {"sigmoid",       {MathKind::AlwaysFloat1, "csy_sigmoid({0})"}},
        {"relu",          {MathKind::AlwaysFloat1, "csy_relu({0})"}},
        {"sigmoid_deriv", {MathKind::AlwaysFloat1, "csy_sigmoid_deriv({0})"}},
        {"relu_deriv",    {MathKind::AlwaysFloat1, "csy_relu_deriv({0})"}},
        {"tanh_deriv",    {MathKind::AlwaysFloat1, "csy_tanh_deriv({0})"}},
        {"atan2", {MathKind::AlwaysFloat2, "atan2({0}, {1})"}},
        {"pow",   {MathKind::AlwaysFloat2, "pow({0}, {1})"}},
        {"__pow", {MathKind::Numeric2, "pow({0}, {1})"}},
        {"__floordiv", {MathKind::Numeric2, "floor({0} / {1})"}},
        {"__band", {MathKind::Integer2, ""}}, {"__bor", {MathKind::Integer2, ""}},
        {"__bxor", {MathKind::Integer2, ""}}, {"__shl", {MathKind::Integer2, ""}},
        {"__shr", {MathKind::Integer2, ""}}, {"__bnot", {MathKind::Integer1, ""}},
        {"clamp", {MathKind::AlwaysFloat3, "csy_clamp({0}, {1}, {2})"}},
        {"max",   {MathKind::Promote2, ""}},
        {"min",   {MathKind::Promote2, ""}},
        {"isnan", {MathKind::Pred1, "(isnan({0}) != 0)"}},
        {"isinf", {MathKind::Pred1, "(isinf({0}) != 0)"}},
        {"int",   {MathKind::ToInt, ""}},
        {"bool",  {MathKind::ToBool, ""}},
    };
    return m;
}

const char* kPreamble = R"PRE(
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stddef.h>

typedef long long (*CsyNativeFallback)(void*, int, const void*, int*);
typedef struct { double number; long long ival; double* data; long long* idata; long long length; int is_array; const void* opaque; void* context; CsyNativeFallback fallback; } CsyNativeArg;
typedef union { long long i; double f; } CsyRet;
typedef struct { const void* dict; const void* key; long long kind; CsyRet value; } CsyDictCapture;
typedef struct { CsyDictCapture target; long long rhs_kind; CsyRet rhs; long long operation; } CsyDictUpdate;

static long long csy_bound_f(double d) {
    if (!(d > 0.0)) return 0;
    if (d >= 9.2e18) return LLONG_MAX;
    return (long long)d;
}

static double csy_array_get(double* data, long long length, long long index, int* err, int site) {
    if (*err) return 0.0;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 3 | (site << 8); return 0.0; }
    return data[index];
}
static void csy_array_set(double* data, long long length, long long index, double value, int* err, int site) {
    if (*err) return;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 3 | (site << 8); return; }
    data[index] = value;
}
static long long csy_i64_array_get(long long* data, long long length, long long index, int* err, int site) {
    if (*err) return 0;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 13 | (site << 8); return 0; }
    return data[index];
}
static void csy_i64_array_set(long long* data, long long length, long long index, long long value, int* err, int site) {
    if (*err) return;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 13 | (site << 8); return; }
    data[index] = value;
}

static double csy_clamp(double x, double lo, double hi) { if (x != x || lo != lo || hi != hi) return __builtin_nan(""); double top = hi < x ? hi : x; return lo < top ? top : lo; }
static double csy_sign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
static double csy_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double csy_relu(double x) { return x > 0.0 ? x : (x != x ? x : 0.0); }
static double csy_sigmoid_deriv(double y) { return y * (1.0 - y); }
static double csy_relu_deriv(double y) { return y > 0.0 ? 1.0 : 0.0; }
static double csy_tanh_deriv(double y) { return 1.0 - y * y; }
static double csy_fmax(double a, double b) { if (a != a) return a; if (b != b) return b; return b > a ? b : a; }
static double csy_fmin(double a, double b) { if (a != a) return a; if (b != b) return b; return b <= a ? b : a; }
static long long csy_max_i(long long a, long long b) { return a > b ? a : b; }
static long long csy_min_i(long long a, long long b) { return a < b ? a : b; }
static long long csy_overflow(int* err, int code, int site) { if (*err == 0) *err = code | (site << 8); return 0; }
static long long csy_safe_add_i(long long a, long long b, int* err, int site) {
    long long r; if (__builtin_add_overflow(a, b, &r)) return csy_overflow(err, 4, site); return r;
}
static long long csy_safe_sub_i(long long a, long long b, int* err, int site) {
    long long r; if (__builtin_sub_overflow(a, b, &r)) return csy_overflow(err, 6, site); return r;
}
static long long csy_safe_mul_i(long long a, long long b, int* err, int site) {
    long long r; if (__builtin_mul_overflow(a, b, &r)) return csy_overflow(err, 7, site); return r;
}
static long long csy_safe_neg_i(long long a, int* err, int site) {
    if (a == LLONG_MIN) return csy_overflow(err, 8, site); return -a;
}
static long long csy_safe_to_int_f(double x, int* err, int site) {
    if (!isfinite(x) || x < -0x1p63 || x >= 0x1p63) return csy_overflow(err, 10, site);
    return (long long)x;
}
static int csy_cmp_id(long long i, double d) {
    if (d != d) return 2;
    if (i >= -9007199254740992LL && i <= 9007199254740992LL) { double x = (double)i; return x < d ? -1 : (x > d ? 1 : 0); }
    if (d >= 0x1p63) return -1;
    if (d < -0x1p63) return 1;
    double fl = floor(d);
    long long fi = (long long)fl;
    if (i < fi) return -1;
    if (i > fi) return 1;
    return d > fl ? -1 : 0;
}
static int csy_cmp_mixed(long long i, double d, int int_left, int op) {
    int c = csy_cmp_id(i, d);
    if (!int_left && c != 2) c = -c;
    switch (op) {
        case 0: return c == 0;
        case 1: return c != 0;
        case 2: return c == -1;
        case 3: return c == 1;
        case 4: return c == -1 || c == 0;
        default: return c == 1 || c == 0;
    }
}
static long long csy_safe_mod_i(long long a, long long b, int* err, int site) {
    if (b == 0) { if (*err == 0) *err = 12 | (site << 8); return 0; }
    if (a == LLONG_MIN && b == -1) return 0;
    return a % b;
}

static double csy_safe_mod_f(double a, double b, int* err, int site) {
    if (b == 0.0) { if (*err == 0) *err = 12 | (site << 8); return 0.0; }
    return fmod(a, b);
}
static double csy_safe_div_f(double a, double b, int* err, int site) {
    if (b == 0.0) { if (*err == 0) *err = 1 | (site << 8); return 0.0; }
    return a / b;
}
static long long csy_safe_div_i(long long a, long long b, int* err, int site) {
    if (b == 0) { if (*err == 0) *err = 1 | (site << 8); return 0; }
    if (a == LLONG_MIN && b == -1) return csy_overflow(err, 9, site);
    return a / b;
}

#define CSY_MAX_NATIVE_DEPTH 20000
)PRE";

}



std::string vector_preamble() {
    std::string text;
    text += "typedef struct { int tag; int pad; union { long long i; double f; } u; } CsyVal;\n";
    text += "typedef struct { CsyVal* data; long long length; const void* owner; } CsyVec;\n";
    text += "const int csy_tagged_view_abi = 1;\n";
    text += "typedef char csy_val_size_check[sizeof(CsyVal) == 16 ? 1 : -1];\n";
    text += "#define CSY_TAG_INT " + std::to_string(static_cast<int>(Value::Int)) + "\n";
    text += "#define CSY_TAG_FLOAT " + std::to_string(static_cast<int>(Value::Float)) + "\n";
    text +=
        "static double csy_tv_get_f(const CsyVec* view, long long length, long long index, int* err) {\n"
        "    if (*err) return 0.0;\n"
        "    CsyVal* v = view->data; length = view->length;\n"
        "    if (index < 0) index += length;\n"
        "    if (index < 0 || index >= length || v[index].tag != CSY_TAG_FLOAT) { *err = 14; return 0.0; }\n"
        "    return v[index].u.f;\n"
        "}\n"
        "static long long csy_tv_get_i(const CsyVec* view, long long length, long long index, int* err) {\n"
        "    if (*err) return 0;\n"
        "    CsyVal* v = view->data; length = view->length;\n"
        "    if (index < 0) index += length;\n"
        "    if (index < 0 || index >= length || v[index].tag != CSY_TAG_INT) { *err = 14; return 0; }\n"
        "    return v[index].u.i;\n"
        "}\n"
        "static void csy_tv_set_f(CsyVec* view, long long length, long long index, double value,\n"
        "                         void* ctx, CsyNativeFallback journal, int* err) {\n"
        "    if (*err) return;\n"
        "    CsyVal* v = view->data; length = view->length;\n"
        "    if (index < 0) index += length;\n"
        "    if (index < 0 || index >= length || v[index].tag != CSY_TAG_FLOAT) { *err = 14; return; }\n"
        "    journal(ctx, -1, &v[index], err);\n"
        "    if (!*err) v[index].u.f = value;\n"
        "}\n"
        "static void csy_tv_set_i(CsyVec* view, long long length, long long index, long long value,\n"
        "                         void* ctx, CsyNativeFallback journal, int* err) {\n"
        "    if (*err) return;\n"
        "    CsyVal* v = view->data; length = view->length;\n"
        "    if (index < 0) index += length;\n"
        "    if (index < 0 || index >= length || v[index].tag != CSY_TAG_INT) { *err = 14; return; }\n"
        "    journal(ctx, -1, &v[index], err);\n"
        "    if (!*err) v[index].u.i = value;\n"
        "}\n";
    return text;
}

constexpr const char* kLenCall = "__csy_len";
constexpr const char* kHasCall = "__csy_dict_has";
constexpr const char* kPushCall = "__csy_push";
constexpr const char* kF64Call = "__csy_f64_array";
constexpr size_t kMaxNativeLocals = 1000;
constexpr const char* kOutputChain = "$csy_native_output";

bool is_native_output(const ExprPtr& e) {
    return e && e->kind == ExprKind::Call && e->kids().callee &&
           e->kids().callee->kind == ExprKind::Ident && e->kids().callee->name == kOutputChain;
}
bool is_native_push(const ExprPtr& e) {
    return e && e->kind == ExprKind::Call && e->kids().callee &&
           e->kids().callee->kind == ExprKind::Ident && e->kids().callee->name == kPushCall;
}

bool builtin_call_name(const std::string& n) { return math_whitelist().count(n) != 0 || n == kLenCall || n == kHasCall || n == kPushCall || n == kOutputChain || n == kF64Call; }

enum class NType {
    Unknown, None, Bool, Int, Float, Opaque, String,
    DictInt, DictFloat, DictBool, DictString, DictDict,
    // A contiguous group of {int, float, bool} hints per vector depth.
    I64Array, Array, BoolArray, VectorArray, FloatRows, BoolRows, IntCube, FloatCube, BoolCube, StringArray
};
constexpr int kFirstVectorType = static_cast<int>(NType::I64Array);
constexpr int kVectorLeafKinds = 3;
bool is_array_type(NType type) { return type >= NType::I64Array; }

// Element hints only select guarded access paths. A join preserves the deeper
// shape, or prefers a non-integer hint at the same depth.
int vector_hint_rank(NType t) {
    if (!is_array_type(t)) return 0;
    if (t == NType::StringArray) return 4;
    return static_cast<int>(t) - kFirstVectorType + 1 + (t >= NType::VectorArray);
}
NType vector_of(NType element) {
    if (element == NType::String) return NType::StringArray;
    if (element == NType::StringArray) return NType::VectorArray;
    if (is_array_type(element)) {
        const int next = static_cast<int>(element) + kVectorLeafKinds;
        return next <= static_cast<int>(NType::BoolCube) ? static_cast<NType>(next) : element;
    }
    if (element == NType::Float) return NType::Array;
    if (element == NType::Bool) return NType::BoolArray;
    return NType::I64Array;
}
NType vector_element(NType type) {
    if (!is_array_type(type)) return NType::Unknown;
    if (type == NType::StringArray) return NType::String;
    if (type >= NType::VectorArray)
        return static_cast<NType>(static_cast<int>(type) - kVectorLeafKinds);
    if (type == NType::Array) return NType::Float;
    if (type == NType::BoolArray) return NType::Bool;
    return NType::Int;
}
char vector_signature(NType type, bool tagged) {
    if (type == NType::StringArray) return 's';
    if (type >= NType::VectorArray)
        return native_nested_signatures[static_cast<int>(type) - static_cast<int>(NType::VectorArray)];
    if (type == NType::BoolArray) return 'b';
    if (type == NType::I64Array) return tagged ? 'j' : 'J';
    return tagged ? 'a' : 'A';
}

bool is_dict_type(NType type) { return type >= NType::DictInt && type <= NType::DictDict; }

int dict_signature_hint(char signature) {
    const char* found = signature ? std::strchr(native_dict_signatures, signature) : nullptr;
    return found ? static_cast<int>(found - native_dict_signatures) : -1;
}

char dict_signature(NType type) {
    return native_dict_signatures[static_cast<int>(type) - static_cast<int>(NType::DictInt)];
}

NType dict_of(NType element) {
    if (element == NType::Float) return NType::DictFloat;
    if (element == NType::Bool) return NType::DictBool;
    if (element == NType::String) return NType::DictString;
    if (is_dict_type(element)) return NType::DictDict;
    return NType::DictInt;
}

NType dict_element(NType type) {
    switch (type) {
        case NType::DictInt: return NType::Int;
        case NType::DictFloat: return NType::Float;
        case NType::DictBool: return NType::Bool;
        case NType::DictString: return NType::String;
        case NType::DictDict: return NType::DictInt;
        default: return NType::Unknown;
    }
}

NativeDictKind dict_payload_kind(NType type) {
    if (type == NType::Float) return NativeDictKind::Float;
    if (type == NType::Bool) return NativeDictKind::Bool;
    if (type == NType::String) return NativeDictKind::String;
    if (type == NType::None) return NativeDictKind::None;
    if (is_array_type(type)) return NativeDictKind::Vector;
    if (is_dict_type(type)) return NativeDictKind::Dict;
    return NativeDictKind::Int;
}

bool boxed_dict_payload(NType type) {
    return type == NType::String || is_array_type(type) || is_dict_type(type);
}

int compound_operation(TokenType op) {
    switch (op) {
        case TokenType::PLUS_EQ: return 1;
        case TokenType::MINUS_EQ: return 2;
        case TokenType::STAR_EQ: return 3;
        case TokenType::SLASH_EQ: return 4;
        case TokenType::PERCENT_EQ: return 5;
        default: return 0;
    }
}

struct FnInfo {
    const Stmt* decl = nullptr;
    std::vector<std::string> param_names;
    size_t user_param_count = 0;
    std::vector<std::string> global_params;
    std::unordered_set<std::string> direct_global_reads;
    std::unordered_set<std::string> array_params;
    std::unordered_set<std::string> packed_locals;
    std::unordered_set<std::string> forwarded_array_params;
    std::unordered_set<std::string> truth_params;
    std::unordered_set<std::string> opaque_params;
    std::unordered_set<std::string> calls_candidates;
    bool syntax_ok = false;
    bool has_foreach = false;
    bool grows_vectors = false;
    std::string why_syntax;
    bool eligible = false;
    bool writes_vectors = false;
    bool allocates_vectors = false;
    bool buffers_output = false;
    bool uses_strings = false;
    bool uses_dicts = false;

    const std::unordered_map<std::string, FnInfo>* bases = nullptr;
    std::string base_name;
    std::string sig;
    std::string key;
    int id = -1;

    std::unordered_map<std::string, NType> local_types;
    std::unordered_map<std::string, int> seen;
    NType return_type = NType::Unknown;
    int ret_seen = 0;
    bool has_return = false;
    bool valid = true;
    std::string why_invalid;
};
using InstMap = std::unordered_map<std::string, FnInfo>;

bool is_tagged_sig_char(char c) { return c && std::strchr(native_tagged_signatures, c); }

bool param_is_tagged(const FnInfo& fn, const std::string& name) {
    for (size_t i = 0; i < fn.param_names.size() && i < fn.sig.size(); i++)
        if (fn.param_names[i] == name) return is_tagged_sig_char(fn.sig[i]);
    if (fn.packed_locals.count(name)) return false;
    auto local = fn.local_types.find(name);
    return local != fn.local_types.end() && is_array_type(local->second);
}

// Indexed receivers are either a named array or a child view returned by indexing.
bool needs_opaque_truth(const FnInfo& fn) {
    for (size_t i = 0; i < fn.param_names.size() && i < fn.sig.size(); ++i)
        if (fn.sig[i] == 'O' && fn.truth_params.count(fn.param_names[i])) return true;
    return false;
}

bool is_f64_allocation_call(const ExprPtr& e) {
    return e && e->kind == ExprKind::Call && e->kids().callee &&
           e->kids().callee->kind == ExprKind::Ident && e->kids().callee->name == kF64Call;
}

const Expr* f64_allocation(const StmtPtr& s) {
    if (!s || s->kind != StmtKind::VarDecl || !s->expr || s->expr->kind != ExprKind::Assign) return nullptr;
    const auto& target = s->expr->kids().target;
    if (!target || target->kind != ExprKind::Ident || !is_f64_allocation_call(s->expr->kids().value)) return nullptr;
    return s->expr.get();
}

bool indexed_view(const FnInfo& fn, const ExprPtr& receiver) {
    return receiver->kind == ExprKind::Index || param_is_tagged(fn, receiver->name);
}

constexpr size_t kMaxInstances = 512;
constexpr size_t kMaxNativeParams = 16;

NType infer_expr_type(const InstMap& insts, const FnInfo& fn, const ExprPtr& e);
bool definitely_float(const InstMap& insts, const FnInfo& fn, const ExprPtr& e);

bool returns_maybe_int(const FnInfo& f) {
    return f.return_type == NType::Float && (f.ret_seen & 1) != 0;
}

char arg_sig_char(const InstMap& insts, const FnInfo& caller, const ExprPtr& a) {
    const NType type = infer_expr_type(insts, caller, a);
    if (type == NType::Unknown || type == NType::None) return '?';
    if (is_array_type(type)) {
        const bool tagged = a->kind != ExprKind::Ident || param_is_tagged(caller, a->name);
        return vector_signature(type, tagged);
    }
    if (type == NType::String) return 'S';
    if (is_dict_type(type)) return dict_signature(type);
    if (type == NType::Bool) return 'B';
    if (type == NType::Int) return 'I';
    return definitely_float(insts, caller, a) ? 'F' : 'M';
}

bool callee_key(const InstMap& insts, const FnInfo& caller, const ExprPtr& call,
                std::string& key_out, std::string* base_out = nullptr, std::string* sig_out = nullptr) {
    if (!call || call->kind != ExprKind::Call || !call->kids().callee || call->kids().callee->kind != ExprKind::Ident) return false;
    if (!caller.bases) return false;
    auto b = caller.bases->find(call->kids().callee->name);
    if (b == caller.bases->end()) return false;
    const FnInfo& base = b->second;
    if (call->kids().args.size() != base.user_param_count) return false;
    std::string sig;
    for (size_t i = 0; i < call->kids().args.size(); i++) {
        const auto arg_type = infer_expr_type(insts, caller, call->kids().args[i]);
        if (is_dict_type(arg_type)) {
            sig += dict_signature(arg_type);
        } else if (arg_type == NType::String) {
            sig += 'S';
        } else if (base.array_params.count(base.param_names[i])) {
            const NType type = infer_expr_type(insts, caller, call->kids().args[i]);
            const ExprPtr& array_arg = call->kids().args[i];
            const bool tagged = array_arg && (array_arg->kind != ExprKind::Ident || param_is_tagged(caller, array_arg->name));
            if (!is_array_type(type)) return false;
            sig += vector_signature(type, tagged);
        } else if (base.opaque_params.count(base.param_names[i])) {
            const auto& arg = call->kids().args[i];
            if (arg->kind != ExprKind::Ident ||
                (!caller.opaque_params.count(arg->name) && !param_is_tagged(caller, arg->name))) return false;
            sig += 'O';
        } else sig += arg_sig_char(insts, caller, call->kids().args[i]);
    }
    for (const auto& global : base.global_params) {
        auto local = caller.local_types.find(global);
        if (local == caller.local_types.end() || is_array_type(local->second)) return false;
        auto ident = std::make_shared<Expr>();
        ident->kind = ExprKind::Ident;
        ident->name = global;
        sig += arg_sig_char(insts, caller, ident);
    }
    if (sig.find('?') != std::string::npos) return false;
    key_out = call->kids().callee->name + "$" + sig;
    if (base_out) *base_out = call->kids().callee->name;
    if (sig_out) *sig_out = sig;
    return true;
}

bool int_constant_value(const ExprPtr& e, long long& out);
bool negative_constant_power(const ExprPtr& e) {
    long long exponent = 0;
    return e->kids().callee->name == "__pow" && e->kids().args.size() == 2 &&
        int_constant_value(e->kids().args[1], exponent) && exponent < 0;
}
int numeric_op(const std::string& name) {
    static const std::unordered_map<std::string, int> ops = {{"__pow",0},{"__floordiv",1},
        {"__band",2},{"__bor",3},{"__bxor",4},{"__shl",5},{"__shr",6},{"__bnot",7}};
    auto it = ops.find(name); return it == ops.end() ? -1 : it->second;
}

NType infer_expr_type(const InstMap& insts, const FnInfo& fn, const ExprPtr& e) {
    if (!e) return NType::Unknown;
    switch (e->kind) {
        case ExprKind::DictLiteral: {
            if (e->kids().dict_pairs.empty()) return NType::DictInt;
            const auto element = infer_expr_type(insts, fn, e->kids().dict_pairs.front().second);
            return element == NType::Unknown ? NType::Unknown : dict_of(element);
        }
        case ExprKind::VectorLiteral: {
            NType type = NType::I64Array;
            for (const auto& item : e->kids().elements) {
                if (item->kind == ExprKind::None) continue;
                const auto element = infer_expr_type(insts, fn, item);
                if (element == NType::Unknown) return element;
                if (vector_hint_rank(vector_of(element)) > vector_hint_rank(type)) type = vector_of(element);
            }
            return type;
        }
        case ExprKind::None: return NType::None;
        case ExprKind::String: return NType::String;
        case ExprKind::Bool: return NType::Bool;
        case ExprKind::Int: return NType::Int;
        case ExprKind::Float: return NType::Float;
        case ExprKind::Ident: {
            auto it = fn.local_types.find(e->name);
            return it != fn.local_types.end() ? it->second : NType::Unknown;
        }
        case ExprKind::Unary:
            return e->op == TokenType::MINUS ? infer_expr_type(insts, fn, e->kids().operand) : NType::Bool;
        case ExprKind::Binary: {
            if (e->op == TokenType::LT || e->op == TokenType::GT || e->op == TokenType::LE ||
                e->op == TokenType::GE || e->op == TokenType::EQ || e->op == TokenType::NEQ ||
                e->op == TokenType::AND || e->op == TokenType::OR) {
                return NType::Bool;
            }
            NType l = infer_expr_type(insts, fn, e->kids().left), r = infer_expr_type(insts, fn, e->kids().right);
            if (l == NType::Unknown || r == NType::Unknown) return NType::Unknown;
            if (l == NType::String || r == NType::String)
                return l == r && e->op == TokenType::PLUS ? NType::String : NType::Unknown;
            return (l == NType::Float || r == NType::Float) ? NType::Float : NType::Int;
        }
        case ExprKind::Index: {
            const auto type = infer_expr_type(insts, fn, e->kids().object);
            if (type == NType::String) return NType::String;
            return is_dict_type(type) ? dict_element(type) : vector_element(type);
        }
        case ExprKind::Call: {
            const std::string& name = e->kids().callee->name;
            if (name == kLenCall) return NType::Int;
            if (name == kHasCall) return NType::Bool;
            if (name == "f64_array" || name == kF64Call) return NType::Array;
            if (name == "i64_array") return NType::I64Array;
            auto mit = math_whitelist().find(name);
            if (mit != math_whitelist().end()) {
                if (mit->second.kind == MathKind::Integer1 || mit->second.kind == MathKind::Integer2) return NType::Int;
                if (mit->second.kind == MathKind::Numeric2 && negative_constant_power(e)) return NType::Float;
                if (mit->second.kind == MathKind::Promote2 || mit->second.kind == MathKind::Numeric2) {
                    NType a = e->kids().args.size() > 0 ? infer_expr_type(insts, fn, e->kids().args[0]) : NType::Int;
                    NType b = e->kids().args.size() > 1 ? infer_expr_type(insts, fn, e->kids().args[1]) : NType::Int;
                    if (a == NType::Unknown || b == NType::Unknown) return NType::Unknown;
                    return (a == NType::Float || b == NType::Float) ? NType::Float : NType::Int;
                }
                if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToBool) return NType::Bool;
                if (mit->second.kind == MathKind::ToInt) return NType::Int;
                return NType::Float;
            }
            std::string key;
            if (callee_key(insts, fn, e, key)) {
                auto fit = insts.find(key);
                if (fit != insts.end()) return fit->second.return_type;
            }
            return NType::Unknown;
        }
        default:
            return NType::Unknown;
    }
}

bool definitely_float(const InstMap& insts, const FnInfo& fn, const ExprPtr& e) {
    if (!e) return false;
    switch (e->kind) {
        case ExprKind::Float: return true;
        case ExprKind::Ident: {
            auto t = fn.local_types.find(e->name);
            if (t == fn.local_types.end() || t->second != NType::Float) return false;
            auto s = fn.seen.find(e->name);
            return s == fn.seen.end() || (s->second & 1) == 0;
        }
        case ExprKind::Unary:
            return e->op == TokenType::MINUS && definitely_float(insts, fn, e->kids().operand);
        case ExprKind::Binary:
            if (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                e->op == TokenType::SLASH || e->op == TokenType::PERCENT) {
                return definitely_float(insts, fn, e->kids().left) || definitely_float(insts, fn, e->kids().right);
            }
            return false;
        case ExprKind::Index: return infer_expr_type(insts, fn, e) == NType::Float;
        case ExprKind::Call: {
            auto mit = math_whitelist().find(e->kids().callee->name);
            if (mit != math_whitelist().end()) {
                if (mit->second.kind == MathKind::Integer1 || mit->second.kind == MathKind::Integer2) return false;
                if (mit->second.kind == MathKind::Numeric2 && negative_constant_power(e)) return true;
                if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToInt || mit->second.kind == MathKind::ToBool) return false;
                if (mit->second.kind != MathKind::Promote2 && mit->second.kind != MathKind::Numeric2) return true;
                return (e->kids().args.size() > 0 && definitely_float(insts, fn, e->kids().args[0])) ||
                       (e->kids().args.size() > 1 && definitely_float(insts, fn, e->kids().args[1]));
            }
            std::string key;
            if (callee_key(insts, fn, e, key)) {
                auto fit = insts.find(key);
                if (fit != insts.end())
                    return fit->second.return_type == NType::Float && !returns_maybe_int(fit->second);
            }
            return false;
        }
        default: return false;
    }
}

bool expr_tree_all(const ExprPtr& e, const std::function<bool(const ExprPtr&)>& pred) {
    if (!e) return true;
    if (!pred(e)) return false;
    if (!expr_tree_all(e->kids().left, pred) || !expr_tree_all(e->kids().right, pred) ||
        !expr_tree_all(e->kids().operand, pred) || !expr_tree_all(e->kids().target, pred) ||
        !expr_tree_all(e->kids().value, pred) || !expr_tree_all(e->kids().callee, pred) ||
        !expr_tree_all(e->kids().object, pred) || !expr_tree_all(e->kids().index, pred)) return false;
    for (const auto& a : e->kids().args) if (!expr_tree_all(a, pred)) return false;
    for (const auto& item : e->kids().elements) if (!expr_tree_all(item, pred)) return false;
    for (const auto& pair : e->kids().dict_pairs)
        if (!expr_tree_all(pair.first, pred) || !expr_tree_all(pair.second, pred)) return false;
    return true;
}

bool all_stmt_exprs(const std::vector<StmtPtr>& body, const std::function<bool(const ExprPtr&)>& check) {
    for (const auto& s : body) {
        if (!s) continue;
        const ExprPtr& iterable = s->kind == StmtKind::For && s->aux().iterable && !s->aux().iterable->kids().args.empty()
                                      ? s->aux().iterable->kids().args[0] : s->aux().iterable;
        if (!check(s->expr) || !check(s->cond) || !check(iterable) || !check(s->ret_value)) return false;
        if (!all_stmt_exprs(s->body, check) || !all_stmt_exprs(s->aux().then_body, check) ||
            !all_stmt_exprs(s->aux().else_body, check)) return false;
        for (const auto& branch : s->aux().elifs) {
            if (!check(branch.first) || !all_stmt_exprs(branch.second, check)) return false;
        }
    }
    return true;
}

bool loop_body_can_exit(const std::vector<StmtPtr>& body, bool in_inner_loop) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return) return true;
        if (s->kind == StmtKind::Break && !in_inner_loop) return true;
        const bool inner = in_inner_loop || s->kind == StmtKind::For || s->kind == StmtKind::While;
        if (loop_body_can_exit(s->body, inner)) return true;
        if (loop_body_can_exit(s->aux().then_body, inner)) return true;
        if (loop_body_can_exit(s->aux().else_body, inner)) return true;
        for (const auto& branch : s->aux().elifs)
            if (loop_body_can_exit(branch.second, inner)) return true;
    }
    return false;
}

bool body_declares_function(const std::vector<StmtPtr>& body) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::FuncDecl) return true;
        if (body_declares_function(s->body)) return true;
        if (body_declares_function(s->aux().then_body)) return true;
        if (body_declares_function(s->aux().else_body)) return true;
        for (const auto& branch : s->aux().elifs)
            if (body_declares_function(branch.second)) return true;
    }
    return false;
}

struct TaggedUse {
    bool writes = false;
    bool streamed = false;
};

void tagged_scan_expr(const FnInfo& fn, const std::vector<std::string>& loop_vars, int for_depth, const ExprPtr& e, TaggedUse& use) {
    expr_tree_all(e, [&](const ExprPtr& n) {
        if (is_native_push(n)) use.writes = true;
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) && n->kids().target &&
            n->kids().target->kind == ExprKind::Index) use.writes = true;
        if (loop_vars.empty()) return true;
        if (n->kind == ExprKind::Index && n->kids().object && n->kids().object->kind == ExprKind::Ident &&
            fn.array_params.count(n->kids().object->name)) {
            expr_tree_all(n->kids().index, [&](const ExprPtr& ix) {
                if (ix->kind == ExprKind::Ident &&
                    std::find(loop_vars.begin(), loop_vars.end(), ix->name) != loop_vars.end()) use.streamed = true;
                return true;
            });
        }
        if (for_depth > 0 && n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
            !builtin_call_name(n->kids().callee->name)) {
            for (const auto& a : n->kids().args)
                if (a && a->kind == ExprKind::Ident && fn.array_params.count(a->name)) use.streamed = true;
        }
        return true;
    });
}

void tagged_collect_counters(const std::vector<StmtPtr>& body, std::vector<std::string>& out) {
    all_stmt_exprs(body, [&](const ExprPtr& root) {
        expr_tree_all(root, [&](const ExprPtr& n) {
            if (!n->kids().target || n->kids().target->kind != ExprKind::Ident) return true;
            const std::string& name = n->kids().target->name;
            if (n->kind == ExprKind::CompoundAssign) out.push_back(name);
            else if (n->kind == ExprKind::Assign && n->kids().value && n->kids().value->kind == ExprKind::Binary &&
                     (n->kids().value->op == TokenType::PLUS || n->kids().value->op == TokenType::MINUS)) {
                const ExprPtr& l = n->kids().value->kids().left;
                const ExprPtr& r = n->kids().value->kids().right;
                if ((l && l->kind == ExprKind::Ident && l->name == name) ||
                    (r && r->kind == ExprKind::Ident && r->name == name)) out.push_back(name);
            }
            return true;
        });
        return true;
    });
}

void tagged_scan_stmts(const FnInfo& fn, std::vector<std::string>& loop_vars, int for_depth,
                       const std::vector<StmtPtr>& body, TaggedUse& use) {
    for (const auto& s : body) {
        if (!s) continue;
        tagged_scan_expr(fn, loop_vars, for_depth, s->expr, use);
        tagged_scan_expr(fn, loop_vars, for_depth, s->cond, use);
        tagged_scan_expr(fn, loop_vars, for_depth, s->ret_value, use);
        if (s->kind == StmtKind::For) {
            const ExprPtr& iterable = s->aux().iterable;
            if (iterable && iterable->kind == ExprKind::Ident && fn.array_params.count(iterable->name)) use.streamed = true;
            if (iterable && iterable->kind == ExprKind::Call)
                for (const auto& a : iterable->kids().args) tagged_scan_expr(fn, loop_vars, for_depth, a, use);
            if (loop_body_can_exit(s->body, false)) {
                tagged_scan_stmts(fn, loop_vars, for_depth, s->body, use);
            } else {
                loop_vars.push_back(s->aux().loop_var);
                tagged_scan_stmts(fn, loop_vars, for_depth + 1, s->body, use);
                loop_vars.pop_back();
            }
        } else if (s->kind == StmtKind::While) {
            const size_t before = loop_vars.size();
            tagged_collect_counters(s->body, loop_vars);
            tagged_scan_stmts(fn, loop_vars, for_depth, s->body, use);
            loop_vars.resize(before);
        } else {
            tagged_scan_stmts(fn, loop_vars, for_depth, s->body, use);
        }
        tagged_scan_stmts(fn, loop_vars, for_depth, s->aux().then_body, use);
        tagged_scan_stmts(fn, loop_vars, for_depth, s->aux().else_body, use);
        for (const auto& branch : s->aux().elifs) {
            tagged_scan_expr(fn, loop_vars, for_depth, branch.first, use);
            tagged_scan_stmts(fn, loop_vars, for_depth, branch.second, use);
        }
    }
}

std::string tagged_vector_blocker(const std::string& name, const FnInfo& fn) {
    if (name.compare(0, 7, "__loop_") == 0) return "outlined top-level loop";
    if (fn.array_params.empty()) return "no vector parameter";

    TaggedUse use;
    std::vector<std::string> loop_vars;
    tagged_scan_stmts(fn, loop_vars, 0, fn.decl->body, use);
    if (use.streamed && !use.writes && !fn.writes_vectors)
        return "reads vector elements in a loop over the whole vector";
    return std::string();
}

static std::string user_visible_name(const std::string& n) {
    if (n.compare(0, 10, "__csy_idx_") == 0) return user_visible_name(n.substr(10));
    if (n.compare(0, 7, "__csy_u") == 0) {
        const size_t us = n.find('_', 7);
        if (us != std::string::npos && us + 1 < n.size()) return user_visible_name(n.substr(us + 1));
    }
    const size_t mark = n.rfind("__L");
    if (mark != std::string::npos && mark > 0) {
        size_t e = mark + 3;
        while (e < n.size() && std::isdigit(static_cast<unsigned char>(n[e]))) e++;
        const size_t digits = e - (mark + 3);
        while (e < n.size() && n[e] == '_') e++;
        if (digits > 0 && e == n.size()) return n.substr(0, mark);
    }
    return n;
}

constexpr long long kExactDoubleInt = 1LL << 53;

bool int_constant_value(const ExprPtr& e, long long& out) {
    if (!e) return false;
    switch (e->kind) {
        case ExprKind::Int:
            out = e->int_val;
            return true;
        case ExprKind::Unary: {
            long long v = 0;
            if (e->op != TokenType::MINUS || !int_constant_value(e->kids().operand, v) || v == LLONG_MIN) return false;
            out = -v;
            return true;
        }
        case ExprKind::Binary: {
            long long a = 0, b = 0;
            if (!int_constant_value(e->kids().left, a) || !int_constant_value(e->kids().right, b)) return false;
            if (e->op == TokenType::PLUS) return !__builtin_add_overflow(a, b, &out);
            if (e->op == TokenType::MINUS) return !__builtin_sub_overflow(a, b, &out);
            if (e->op == TokenType::STAR) return !__builtin_mul_overflow(a, b, &out);
            return false;
        }
        default:
            return false;
    }
}

bool small_int_constant(const ExprPtr& e) {
    long long v = 0;
    return int_constant_value(e, v) && v > -kExactDoubleInt && v < kExactDoubleInt;
}

std::vector<size_t> entry_guard_params(const FnInfo& fn) {
    std::vector<size_t> out;
    for (size_t i = 0; i < fn.param_names.size() && i < fn.sig.size(); i++) {
        auto lt = fn.local_types.find(fn.param_names[i]);
        if (fn.sig[i] == 'I' && lt != fn.local_types.end() && lt->second == NType::Float) out.push_back(i);
    }
    return out;
}

bool conversions_ok(const InstMap& insts, const FnInfo& fn, const std::vector<StmtPtr>& body, std::string& why) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return && is_array_type(infer_expr_type(insts, fn, s->ret_value)) &&
            s->ret_value->kind == ExprKind::Ident && !param_is_tagged(fn, s->ret_value->name) &&
            !fn.packed_locals.count(s->ret_value->name)) {
            why = "packed-array returns require the VM"; return false;
        }
        if (s->kind == StmtKind::For) {
            if (s->aux().iterable && !s->aux().iterable->kids().args.empty()) {
                const auto bound = infer_expr_type(insts, fn, s->aux().iterable->kids().args[0]);
                if (bound != NType::Int && bound != NType::Float) {
                    why = "thru requires a numeric bound"; return false;
                }
            }
            auto lt = fn.local_types.find(s->aux().loop_var);
            if (lt != fn.local_types.end() && lt->second == NType::Float) {
                why = "uses '" + user_visible_name(s->aux().loop_var) + "' as a loop counter and also as a float; "
                      "native code would hold the counter in a double (use a different name for the float)";
                return false;
            }
        }
        if (s->kind == StmtKind::Return && s->ret_value && fn.return_type == NType::Float &&
            infer_expr_type(insts, fn, s->ret_value) == NType::Int && !small_int_constant(s->ret_value)) {
            why = "returns an int on some paths and a float on others; native code would return the int through "
                  "a double, which is inexact above 2^53 (return a float on every path to enable native code)";
            return false;
        }
        if (!conversions_ok(insts, fn, s->body, why) || !conversions_ok(insts, fn, s->aux().then_body, why) ||
            !conversions_ok(insts, fn, s->aux().else_body, why)) return false;
        for (const auto& el : s->aux().elifs)
            if (!conversions_ok(insts, fn, el.second, why)) return false;
    }
    return true;
}

int vector_push_operation(const InstMap& insts, const FnInfo& fn, const ExprPtr& value) {
    if (value->kind == ExprKind::String) return -7;
    if (value->kind == ExprKind::None) return -8;
    const auto type = infer_expr_type(insts, fn, value);
    if (type == NType::Int) return -2;
    if (type == NType::Float && definitely_float(insts, fn, value)) return -3;
    if (type == NType::Bool) return -5;
    if (type == NType::String || is_dict_type(type)) return -21;
    if (is_array_type(type) && (value->kind != ExprKind::Ident || param_is_tagged(fn, value->name))) return -6;
    return 0;
}

int output_payload_kind(const InstMap& insts, const FnInfo& fn, const ExprPtr& value) {
    if (infer_expr_type(insts, fn, value) == NType::None) return -8;
    return vector_push_operation(insts, fn, value);
}

bool may_retry_power(const InstMap& insts, const FnInfo& fn, std::unordered_set<std::string>& seen) {
    if (!seen.insert(fn.key).second) return false;
    bool retry = false;
    all_stmt_exprs(fn.decl->body, [&](const ExprPtr& root) {
        return expr_tree_all(root, [&](const ExprPtr& e) {
            if (!e || e->kind != ExprKind::Call) return true;
            if (e->kids().callee->name == "__pow" && infer_expr_type(insts, fn, e) == NType::Int) {
                long long exponent;
                if (!int_constant_value(e->kids().args[1], exponent)) retry = true;
            } else if (!builtin_call_name(e->kids().callee->name)) {
                std::string key;
                if (callee_key(insts, fn, e, key) && may_retry_power(insts, insts.at(key), seen)) retry = true;
            }
            return true;
        });
    });
    return retry;
}

std::unordered_set<const Expr*> find_truth_context(const Stmt* decl) {
    // Conditions consume truthiness; value contexts must retain the operand's type.
    // CSy's && returns false or its RHS, while || returns the selected operand.
    std::unordered_set<const Expr*> truth_context;
    std::function<void(const ExprPtr&)> mark_truth = [&](const ExprPtr& e) {
        if (!e || !truth_context.insert(e.get()).second) return;
        if (e->kind == ExprKind::Binary && (e->op == TokenType::AND || e->op == TokenType::OR)) {
            mark_truth(e->kids().left); mark_truth(e->kids().right);
        } else if (e->kind == ExprKind::Unary && e->op == TokenType::NOT) mark_truth(e->kids().operand);
    };
    std::function<void(const std::vector<StmtPtr>&)> conditions = [&](const std::vector<StmtPtr>& body) {
        for (const auto& st : body) {
            if (!st) continue;
            mark_truth(st->cond);
            conditions(st->body); conditions(st->aux().then_body); conditions(st->aux().else_body);
            for (const auto& branch : st->aux().elifs) { mark_truth(branch.first); conditions(branch.second); }
        }
    };
    conditions(decl->body);
    all_stmt_exprs(decl->body, [&](const ExprPtr& root) {
        return expr_tree_all(root, [&](const ExprPtr& e) {
            if (e->kind == ExprKind::Unary && e->op == TokenType::NOT) mark_truth(e->kids().operand);
            // OR can return its left operand; only AND consumes it solely as truthiness.
            if (e->kind == ExprKind::Binary && e->op == TokenType::AND) mark_truth(e->kids().left);
            if (e->kind == ExprKind::Call && e->kids().callee->name == "bool" && !e->kids().args.empty())
                mark_truth(e->kids().args[0]);
            return true;
        });
    });
    return truth_context;
}

bool packed_locals_ok(const InstMap& insts, const FnInfo& fn, std::string& why) {
    std::unordered_set<const Expr*> allowed;
    std::unordered_set<std::string> allocated;
    const auto packed = [&](const ExprPtr& e) {
        return e && e->kind == ExprKind::Ident && fn.packed_locals.count(e->name) != 0;
    };
    const auto allow_use = [&](const ExprPtr& e) {
        if (packed(e) && allocated.count(e->name)) allowed.insert(e.get());
    };
    const std::function<bool(const ExprPtr&)> visit = [&](const ExprPtr& e) {
        if (e->kind == ExprKind::Index) allow_use(e->kids().object);
        if (e->kind == ExprKind::Call && e->kids().callee && e->kids().callee->kind == ExprKind::Ident) {
            const std::string& name = e->kids().callee->name;
            if (name == kF64Call && !allowed.count(e.get())) {
                why = "f64_array is native only as 'name = bc::f64_array(n)' directly in a function body";
                return false;
            }
            if (name == kLenCall && e->kids().args.size() == 1) allow_use(e->kids().args[0]);
            std::string key;
            if (!builtin_call_name(name) && callee_key(insts, fn, e, key)) {
                const auto callee = insts.find(key);
                if (callee != insts.end() && !callee->second.packed_locals.empty()) {
                    why = "calls a function that creates an f64_array";
                    return false;
                }
            }
        }
        if (packed(e) && !allowed.count(e.get())) {
            why = "uses a new f64_array other than by element, len or return";
            return false;
        }
        return true;
    };
    const auto check = [&](const ExprPtr& root) { return !root || expr_tree_all(root, visit); };
    for (const auto& s : fn.decl->body) {
        const Expr* allocation = f64_allocation(s);
        if (allocation && packed(allocation->kids().target)) {
            const auto& call = allocation->kids().value;
            const auto& args = call->kids().args;
            if (infer_expr_type(insts, fn, args[0]) != NType::Int) {
                why = "f64_array length is not always an integer"; return false;
            }
            if (args.size() == 2) {
                const NType initial = infer_expr_type(insts, fn, args[1]);
                if (initial != NType::Int && initial != NType::Float && initial != NType::Bool) {
                    why = "f64_array initial value is not numeric"; return false;
                }
            }
            if (allocated.count(allocation->kids().target->name)) {
                why = "creates the same f64_array name more than once"; return false;
            }
            allowed.insert(call.get());
            for (const auto& arg : args)
                if (!check(arg)) return false;
            if (!check(call)) return false;
            allocated.insert(allocation->kids().target->name);
            continue;
        }
        const std::function<bool(const StmtPtr&)> statement = [&](const StmtPtr& st) {
            if (!st) return true;
            if (st->kind == StmtKind::Return) allow_use(st->ret_value);
            if (st->kind == StmtKind::For && fn.packed_locals.count(st->aux().loop_var)) {
                why = "reuses an f64_array name as a loop variable"; return false;
            }
            if (!check(st->expr) || !check(st->cond) || !check(st->aux().iterable) || !check(st->ret_value)) return false;
            for (const auto& child : st->body) if (!statement(child)) return false;
            for (const auto& child : st->aux().then_body) if (!statement(child)) return false;
            for (const auto& child : st->aux().else_body) if (!statement(child)) return false;
            for (const auto& branch : st->aux().elifs) {
                if (!check(branch.first)) return false;
                for (const auto& child : branch.second) if (!statement(child)) return false;
            }
            return true;
        };
        if (!statement(s)) return false;
    }
    return true;
}

bool instance_expressions_ok(const InstMap& insts, const FnInfo& fn, std::string& why) {
    if (fn.return_type == NType::Unknown || ((fn.ret_seen & 4) && (fn.ret_seen & 3)) ||
        ((fn.ret_seen & 64) && (fn.ret_seen & 63)) || ((fn.ret_seen & 32) && (fn.ret_seen & 31)) || ((fn.ret_seen & 8) && (fn.ret_seen & 7)) || ((fn.ret_seen & 16) && (fn.ret_seen & 15))) {
        why = "return type is unresolved or changes between boolean and numeric"; return false;
    }
    for (const auto& [name, type] : fn.local_types) {
        auto seen = fn.seen.find(name);
        if (type == NType::Unknown || (seen != fn.seen.end() &&
            (((seen->second & 64) && (seen->second & 63)) || ((seen->second & 32) && (seen->second & 31)) || ((seen->second & 4) && (seen->second & 3)) || ((seen->second & 8) && (seen->second & 7)) || ((seen->second & 16) && (seen->second & 15))))) {
            why = "local type is unresolved or changes between boolean and numeric"; return false;
        }
    }
    if (fn.sig.find_first_of("AJ") != std::string::npos) {
        for (size_t i = 0; i < fn.param_names.size(); ++i) {
            if ((fn.sig[i] == 'A' || fn.sig[i] == 'J') &&
                fn.forwarded_array_params.count(fn.param_names[i])) {
                // Packed writes cannot be rolled back to reconstruct an error
                // through this newly inferred wrapper's interpreted call stack.
                why = "forwarded packed arrays require interpreted call frames"; return false;
            }
        }
        if (fn.uses_strings || fn.uses_dicts) {
            why = "collection helpers may retry while packed arrays are exposed"; return false;
        }
        if (fn.buffers_output) {
            why = "buffered output needs rollback, which is unavailable for packed-array pointers"; return false;
        }
        if (fn.allocates_vectors) {
            why = "local vector allocation may retry while packed arrays are exposed"; return false;
        }
        std::unordered_set<std::string> seen;
        if (may_retry_power(insts, fn, seen)) {
            why = "variable integer power may need VM retry while packed arrays are exposed"; return false;
        }
    }
    if (fn.local_types.size() > kMaxNativeLocals) {
        why = "has more local variables than native code allows"; return false;
    }
    if (!packed_locals_ok(insts, fn, why)) return false;
    const auto truth_context = find_truth_context(fn.decl);
    std::unordered_set<const Expr*> opaque_arguments;
    all_stmt_exprs(fn.decl->body, [&](const ExprPtr& root) {
        return expr_tree_all(root, [&](const ExprPtr& e) {
            if (e->kind != ExprKind::Call) return true;
            if ((is_native_push(e) || (e->kids().callee->name == kLenCall &&
                                       !e->aux().native_fallback_func.empty())) &&
                !e->kids().args.empty()) opaque_arguments.insert(e->kids().args[0].get());
            std::string key;
            if (!builtin_call_name(e->kids().callee->name) && callee_key(insts, fn, e, key)) {
                const auto callee = insts.find(key);
                if (callee != insts.end())
                    for (size_t i = 0; i < e->kids().args.size(); ++i)
                        if (callee->second.sig[i] == 'O') opaque_arguments.insert(e->kids().args[i].get());
            }
            return true;
        });
    });
    auto pred = [&](const ExprPtr& n) -> bool {
        auto boolean = [&](const ExprPtr& e) { return infer_expr_type(insts, fn, e) == NType::Bool; };
        auto dictionary = [&](const ExprPtr& e) { return is_dict_type(infer_expr_type(insts, fn, e)); };
        auto none = [&](const ExprPtr& e) { return infer_expr_type(insts, fn, e) == NType::None; };
        if ((truth_context.count(n.get()) && none(n)) ||
            (n->kind == ExprKind::Binary && (none(n->kids().left) || none(n->kids().right))) ||
            (n->kind == ExprKind::Unary && none(n->kids().operand)) ||
            (n->kind == ExprKind::CompoundAssign && (none(n->kids().target) || none(n->kids().value))) ||
            (n->kind == ExprKind::Assign && n->kids().target->kind == ExprKind::Index && none(n->kids().value) &&
             !dictionary(n->kids().target->kids().object))) {
            why = "none used outside a native local, return or ignored result"; return false;
        }
        if (n->kind == ExprKind::Call && math_whitelist().count(n->kids().callee->name))
            for (const auto& arg : n->kids().args) if (none(arg)) {
                why = "none passed to a native numeric builtin"; return false;
            }

        if (n->kind == ExprKind::Ident && infer_expr_type(insts, fn, n) == NType::Opaque &&
            !opaque_arguments.count(n.get()) && !truth_context.count(n.get())) {
            why = "uses an interpreter value outside a fallback expression"; return false;
        }
        auto string = [&](const ExprPtr& e) { return infer_expr_type(insts, fn, e) == NType::String; };
        if (n->kind == ExprKind::Binary && (string(n->kids().left) || string(n->kids().right))) {
            const bool logic = n->op == TokenType::AND || n->op == TokenType::OR;
            const bool both_strings = string(n->kids().left) && string(n->kids().right);
            const bool same_type_op = n->op == TokenType::PLUS || n->op == TokenType::EQ ||
                n->op == TokenType::NEQ || n->op == TokenType::LT || n->op == TokenType::GT ||
                n->op == TokenType::LE || n->op == TokenType::GE;
            const bool tests_truth = logic &&
                (!string(n->kids().left) || truth_context.count(n->kids().left.get())) &&
                (!string(n->kids().right) || truth_context.count(n->kids().right.get()));
            if (!(both_strings && same_type_op) && !tests_truth) {
                why = "string operation needs two strings or a truth test"; return false;
            }
        }
        if ((n->kind == ExprKind::Unary && n->op != TokenType::NOT && string(n->kids().operand)) ||
            (n->kind == ExprKind::CompoundAssign &&
             !(n->kids().target->kind == ExprKind::Index && dictionary(n->kids().target->kids().object)) &&
             (string(n->kids().target) || string(n->kids().value)) &&
             !(n->op == TokenType::PLUS_EQ && n->kids().target->kind == ExprKind::Ident &&
               string(n->kids().target) && string(n->kids().value)))) {
            why = "unsupported native string arithmetic"; return false;
        }
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) &&
            n->kids().target->kind == ExprKind::Index &&
            (string(n->kids().target->kids().object) ||
             (string(n->kids().value) && !dictionary(n->kids().target->kids().object) &&
              !indexed_view(fn, n->kids().target->kids().object)))) {
            why = "indexed string writes require the VM"; return false;
        }
        if (n->kind == ExprKind::Call && n->kids().callee->name != "bool" &&
            math_whitelist().count(n->kids().callee->name))
            for (const auto& arg : n->kids().args) if (string(arg)) {
                why = "string passed to a native numeric builtin"; return false;
            }

        if (n->kind == ExprKind::Binary && (dictionary(n->kids().left) || dictionary(n->kids().right))) {
            const bool logic = n->op == TokenType::AND || n->op == TokenType::OR;
            if (!logic || (dictionary(n->kids().left) && !truth_context.count(n->kids().left.get())) ||
                          (dictionary(n->kids().right) && !truth_context.count(n->kids().right.get()))) {
                why = "dictionary operators require the VM except in truth contexts"; return false;
            }
        }
        if (n->kind == ExprKind::Unary && n->op != TokenType::NOT && dictionary(n->kids().operand)) {
            why = "dictionary arithmetic requires the VM"; return false;
        }
        if (n->kind == ExprKind::DictLiteral) {
            for (const auto& [key, value] : n->kids().dict_pairs)
                if (!string(key) || !output_payload_kind(insts, fn, value)) {
                    why = "dictionary literal needs string keys and supported values"; return false;
                }
        }
        if (n->kind == ExprKind::Call && n->kids().callee->name == kHasCall &&
            !(dictionary(n->kids().args[0]) && string(n->kids().args[1]))) {
            why = "native has requires a dictionary and a string key"; return false;
        }
        if (n->kind == ExprKind::Call && n->kids().callee->name != "bool" &&
            math_whitelist().count(n->kids().callee->name))
            for (const auto& arg : n->kids().args) if (dictionary(arg)) {
                why = "dictionary passed to a native numeric builtin"; return false;
            }
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) &&
            n->kids().target->kind == ExprKind::Index &&
            dictionary(n->kids().target->kids().object)) {
            const auto rhs = infer_expr_type(insts, fn, n->kids().value);
            if (!output_payload_kind(insts, fn, n->kids().value)) {
                why = "dictionary update needs a supported value"; return false;
            }
            if (n->kind == ExprKind::CompoundAssign) {
                const auto lhs = infer_expr_type(insts, fn, n->kids().target);
                if ((lhs != NType::Int && lhs != NType::Float) ||
                    (rhs != NType::Int && (rhs != NType::Float || !definitely_float(insts, fn, n->kids().value)))) {
                    why = "native dictionary compound updates need fixed numeric operands"; return false;
                }
            }
            return true;
        }
        if (n->kind == ExprKind::Assign && n->kids().target->kind == ExprKind::Index && dictionary(n->kids().value)) {
            why = "storing a dictionary in a vector requires the VM"; return false;
        }
        if (n->kind == ExprKind::CompoundAssign && (dictionary(n->kids().value) || dictionary(n->kids().target))) {
            why = "dictionary arithmetic requires the VM"; return false;
        }
        auto vector = [&](const ExprPtr& e) { return is_array_type(infer_expr_type(insts, fn, e)); };
        if ((n->kind == ExprKind::Binary && (vector(n->kids().left) || vector(n->kids().right)) &&
             !((n->op == TokenType::AND || n->op == TokenType::OR) &&
               (!vector(n->kids().left) || truth_context.count(n->kids().left.get())) &&
               (!vector(n->kids().right) || truth_context.count(n->kids().right.get())))) ||
            (n->kind == ExprKind::Unary && n->op != TokenType::NOT && vector(n->kids().operand)) ||
            (n->kind == ExprKind::CompoundAssign && (vector(n->kids().target) || vector(n->kids().value)))) {
            why = "vector used as a scalar expression"; return false;
        }
        if (n->kind == ExprKind::VectorLiteral) {
            for (const auto& item : n->kids().elements) {
                if (!vector_push_operation(insts, fn, item)) {
                    why = "vector element has no supported native value representation"; return false;
                }
            }
        }
        if (n->kind == ExprKind::Index && !vector(n->kids().object) && !string(n->kids().object) && !dictionary(n->kids().object)) {
            why = "index target is not a native vector or packed array"; return false;
        }
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) &&
            n->kids().target->kind == ExprKind::Index && vector(n->kids().value) &&
            !indexed_view(fn, n->kids().target->kids().object)) {
            why = "vector-valued indexed stores require the VM"; return false;
        }
        if (n->kind == ExprKind::Assign && n->kids().target->kind == ExprKind::Index && vector(n->kids().value) &&
            !vector_push_operation(insts, fn, n->kids().value)) {
            why = "indexed vector replacement needs an owned vector value"; return false;
        }
        if (n->kind == ExprKind::Assign && n->kids().target->kind == ExprKind::Ident && vector(n->kids().value) &&
            n->kids().value->kind == ExprKind::Ident && !param_is_tagged(fn, n->kids().value->name)) {
            why = "packed-array aliases require the VM"; return false;
        }
        if (n->kind == ExprKind::Call && n->kids().callee->name != "bool" && math_whitelist().count(n->kids().callee->name)) {
            for (const auto& arg : n->kids().args) if (vector(arg)) {
                why = "vector passed to a scalar builtin"; return false;
            }
        }
        if (n->kind == ExprKind::Call && n->kids().callee->name == kLenCall &&
            !string(n->kids().args[0]) && !dictionary(n->kids().args[0]) &&
            !(vector(n->kids().args[0]) && n->kids().args[0]->kind == ExprKind::Ident) &&
            !(infer_expr_type(insts, fn, n->kids().args[0]) == NType::Opaque &&
              !n->aux().native_fallback_func.empty())) {
            why = "len target is not a native vector or packed array"; return false;
        }
        if (is_native_output(n)) {
            for (const auto& value : n->kids().args) if (!output_payload_kind(insts, fn, value)) {
                why = "output value has no fixed native representation"; return false;
            }
        }
        if (is_native_push(n) && !vector(n->kids().args[0]) &&
            infer_expr_type(insts, fn, n->kids().args[0]) != NType::Opaque) {
            why = "push target is not a native vector"; return false;
        }
        if (n->kind == ExprKind::Binary && !truth_context.count(n.get()) &&
            ((n->op == TokenType::AND && !boolean(n->kids().right)) ||
             (n->op == TokenType::OR && (!boolean(n->kids().left) || !boolean(n->kids().right))))) {
            why = "logical expression may return a numeric operand rather than a boolean"; return false;
        }
        if (n->kind == ExprKind::Binary && (boolean(n->kids().left) || boolean(n->kids().right)) &&
            n->op != TokenType::EQ && n->op != TokenType::NEQ && n->op != TokenType::AND && n->op != TokenType::OR) {
            why = "boolean used in arithmetic or an ordered comparison"; return false;
        }
        if (n->kind == ExprKind::Unary && n->op == TokenType::MINUS && boolean(n->kids().operand)) {
            why = "boolean used in arithmetic"; return false;
        }
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) && n->kids().target &&
            ((n->kids().target->kind == ExprKind::Index && boolean(n->kids().value) &&
              !indexed_view(fn, n->kids().target->kids().object)) ||
             (n->kind == ExprKind::CompoundAssign && (boolean(n->kids().target) || boolean(n->kids().value))))) {
            why = "boolean array writes or arithmetic updates require the VM"; return false;
        }
        if (n->kind == ExprKind::Call && n->kids().callee) {
            auto math = math_whitelist().find(n->kids().callee->name);
            if (math != math_whitelist().end() && math->second.kind != MathKind::ToInt && math->second.kind != MathKind::ToBool)
                for (const auto& arg : n->kids().args) if (boolean(arg)) {
                    why = "boolean passed to a numeric builtin"; return false;
                }
        }
        if (is_native_push(n) && fn.array_params.count(n->kids().args[0]->name) &&
            !param_is_tagged(fn, n->kids().args[0]->name)) {
            why = "push needs a growable vector view"; return false;
        }
        if (is_native_push(n) && !vector_push_operation(insts, fn, n->kids().args[1])) {
            why = "push value may change numeric type"; return false;
        }
        if ((n->kind == ExprKind::Assign || n->kind == ExprKind::CompoundAssign) &&
            n->kids().target && n->kids().target->kind == ExprKind::Index &&
            indexed_view(fn, n->kids().target->kids().object) &&
            !(n->kind == ExprKind::Assign &&
              (boolean(n->kids().value) || vector(n->kids().value) || string(n->kids().value)))) {
            const bool int_array = infer_expr_type(insts, fn, n->kids().target->kids().object) == NType::I64Array;
            const bool value_is_int = infer_expr_type(insts, fn, n->kids().value) == NType::Int;
            if ((int_array && !value_is_int) ||
                (!int_array && n->kind == ExprKind::Assign && !definitely_float(insts, fn, n->kids().value))) {
                why = "changes the element type of a vector written in place";
                return false;
            }
        }
        if (n->kind == ExprKind::CompoundAssign && n->kids().target->kind == ExprKind::Index &&
            infer_expr_type(insts, fn, n->kids().target->kids().object) == NType::I64Array &&
            infer_expr_type(insts, fn, n->kids().value) != NType::Int) {
            why = "integer array compound update with a floating operand"; return false;
        }
        if (n->kind == ExprKind::Call && numeric_op(n->kids().callee->name) >= 0) {
            const auto kind = math_whitelist().at(n->kids().callee->name).kind;
            if (kind == MathKind::Integer1 || kind == MathKind::Integer2) {
                for (const auto& arg : n->kids().args) if (infer_expr_type(insts, fn, arg) != NType::Int) {
                    why = "bitwise operators require integer operands"; return false;
                }
            } else if (infer_expr_type(insts, fn, n) == NType::Float && !definitely_float(insts, fn, n)) {
                why = "numeric operator operands change between integer and float"; return false;
            }
        }
        if (n->kind == ExprKind::Binary && n->op == TokenType::PERCENT &&
            infer_expr_type(insts, fn, n) == NType::Float && !definitely_float(insts, fn, n)) {
            why = "modulo operands change between integer and float"; return false;
        }
        if (n->kind == ExprKind::Binary && n->op == TokenType::SLASH) {
            if (infer_expr_type(insts, fn, n) == NType::Float &&
                !definitely_float(insts, fn, n->kids().left) && !definitely_float(insts, fn, n->kids().right)) {
                why = "divides by/with a variable that holds an int on some paths and a float on others "
                      "(the interpreter would do int division there) - initialise it with a float like 0.0 to enable native code";
                return false;
            }
        }
        if (n->kind == ExprKind::Index &&
            infer_expr_type(insts, fn, n->kids().index) != (dictionary(n->kids().object) ? NType::String : NType::Int)) {
            why = "native dictionary keys must be strings and array indices must be integers";
            return false;
        }
        if (n->kind == ExprKind::Binary &&
            (n->op == TokenType::PLUS || n->op == TokenType::MINUS || n->op == TokenType::STAR) &&
            infer_expr_type(insts, fn, n) == NType::Float && !definitely_float(insts, fn, n)) {
            why = "adds, subtracts or multiplies a variable that holds an int on some paths and a float on others; "
                  "native code would miss an integer overflow the interpreter reports - initialise it with a float "
                  "like 0.0 to enable native code";
            return false;
        }
        if (n->kind == ExprKind::CompoundAssign && n->kids().target && n->kids().target->kind == ExprKind::Ident) {
            auto lt = fn.local_types.find(n->kids().target->name);
            const NType tx = lt != fn.local_types.end() ? lt->second : NType::Int;
            const NType tv = infer_expr_type(insts, fn, n->kids().value);
            if (tx == NType::Float || tv == NType::Float) {
                auto sn = fn.seen.find(n->kids().target->name);
                const bool x_certain = tx == NType::Float && (sn == fn.seen.end() || (sn->second & 1) == 0);
                if (!x_certain && !definitely_float(insts, fn, n->kids().value)) {
                    why = "updates a variable that holds an int on some paths and a float on others with += or -=; "
                          "native code would miss an integer overflow the interpreter reports - initialise it with "
                          "a float like 0.0 to enable native code";
                    return false;
                }
            }
        }
        if (n->kind == ExprKind::Assign && n->kids().target && n->kids().target->kind == ExprKind::Ident) {
            auto lt = fn.local_types.find(n->kids().target->name);
            if (lt != fn.local_types.end() && lt->second == NType::Float &&
                infer_expr_type(insts, fn, n->kids().value) == NType::Int && !small_int_constant(n->kids().value)) {
                why = "stores an int into '" + user_visible_name(n->kids().target->name) + "', which is also used as a float; "
                      "native code would keep the int in a double, which is inexact above 2^53";
                return false;
            }
        }
        if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
            !builtin_call_name(n->kids().callee->name)) {
            std::string key;
            if (callee_key(insts, fn, n, key)) {
                if (fn.sig.find_first_of("AJ") != std::string::npos &&
                    insts.at(key).return_type == NType::None) {
                    // Newly eligible mutation helpers need interpreted caller
                    // frames on errors; packed writes cannot be replayed safely.
                    why = "none-returning helper calls with packed arrays require interpreted frames";
                    return false;
                }
                for (size_t gi : entry_guard_params(insts.at(key)))
                    if (gi < n->kids().args.size() && !small_int_constant(n->kids().args[gi])) {
                        why = "passes an int to a function that turns that parameter into a float; native code would "
                              "convert it to a double, which is inexact above 2^53";
                        return false;
                    }
            }
        }
        if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident) {
            auto mit = math_whitelist().find(n->kids().callee->name);
            if (mit != math_whitelist().end() && mit->second.kind == MathKind::Promote2 &&
                infer_expr_type(insts, fn, n) == NType::Float && !definitely_float(insts, fn, n)) {
                for (const auto& arg : n->kids().args)
                    if (infer_expr_type(insts, fn, arg) == NType::Int && !small_int_constant(arg)) {
                        why = "mixes an int into max/min with a variable that holds an int on some paths and a float "
                              "on others; native code would hold the int in a double, which is inexact above 2^53";
                        return false;
                    }
            }
        }
        if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
            !builtin_call_name(n->kids().callee->name)) {
            std::string key;
            if (!callee_key(insts, fn, n, key)) { why = "calls a function with the wrong number of arguments"; return false; }
        }
        return true;
    };
    if (!all_stmt_exprs(fn.decl->body, [&](const ExprPtr& e) { return expr_tree_all(e, pred); })) return false;
    return conversions_ok(insts, fn, fn.decl->body, why);
}

namespace {

#include "native_eligibility.inc"
#include "native_c_backend.inc"

uint32_t sig_code(const std::string& sig) {
    uint32_t code = 0;
    for (size_t i = 0; i < sig.size(); i++) {
        const uint32_t c = (sig[i] == 'I' || sig[i] == 'B' || sig[i] == 'b') ? 1u : (sig[i] == 'F' || sig[i] == 'v' || native_nested_shape(sig[i])) ? 2u :
                           sig[i] == 'J' || sig[i] == 'j' || sig[i] == 'O' || sig[i] == 'S' || sig[i] == 's' || dict_signature_hint(sig[i]) >= 0 ? 0u : 3u;
        code |= c << (2 * i);
    }
    return code;
}

uint16_t bool_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; i++)
        if (sig[i] == 'B') mask |= static_cast<uint16_t>(1u << i);
    return mask;
}

uint16_t tagged_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; i++)
        if (is_tagged_sig_char(sig[i])) mask |= static_cast<uint16_t>(1u << i);
    return mask;
}

uint16_t opaque_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; i++)
        if (sig[i] == 'O' || sig[i] == 'S' || dict_signature_hint(sig[i]) >= 0) mask |= static_cast<uint16_t>(1u << i);
    return mask;
}


uint16_t string_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; ++i)
        if (sig[i] == 'S' || sig[i] == 's') mask |= static_cast<uint16_t>(1u << i);
    return mask;
}

uint16_t dict_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; ++i)
        if (dict_signature_hint(sig[i]) >= 0) mask |= static_cast<uint16_t>(1u << i);
    return mask;
}

uint64_t nested_shapes(const std::string& sig) {
    uint64_t shapes = 0;
    for (size_t i = 0; i < sig.size(); ++i) {
        const int dict_hint = dict_signature_hint(sig[i]);
        const unsigned shape = dict_hint >= 0 ? static_cast<unsigned>(dict_hint) : native_nested_shape(sig[i]);
        shapes |= static_cast<uint64_t>(shape) << (3 * i);
    }
    return shapes;
}

} // namespace

#include "x64_backend.inc"

namespace {

void find_array_params_expr(const ExprPtr& e, const std::unordered_set<std::string>& params,
                            std::unordered_set<std::string>& arrays) {
    if (!e) return;
    if (e->kind == ExprKind::Index && e->kids().object && e->kids().object->kind == ExprKind::Ident &&
        params.count(e->kids().object->name)) {
        arrays.insert(e->kids().object->name);
    }
    find_array_params_expr(e->kids().left, params, arrays);
    find_array_params_expr(e->kids().right, params, arrays);
    find_array_params_expr(e->kids().operand, params, arrays);
    find_array_params_expr(e->kids().target, params, arrays);
    find_array_params_expr(e->kids().value, params, arrays);
    find_array_params_expr(e->kids().callee, params, arrays);
    find_array_params_expr(e->kids().object, params, arrays);
    find_array_params_expr(e->kids().index, params, arrays);
    for (const auto& arg : e->kids().args) find_array_params_expr(arg, params, arrays);
    for (const auto& item : e->kids().elements) find_array_params_expr(item, params, arrays);
    for (const auto& pair : e->kids().dict_pairs) {
        find_array_params_expr(pair.first, params, arrays);
        find_array_params_expr(pair.second, params, arrays);
    }
}

void find_array_params_stmts(const std::vector<StmtPtr>& body,
                             const std::unordered_set<std::string>& params,
                             std::unordered_set<std::string>& arrays) {
    for (const auto& s : body) {
        if (!s) continue;
        find_array_params_expr(s->expr, params, arrays);
        find_array_params_expr(s->cond, params, arrays);
        find_array_params_expr(s->aux().iterable, params, arrays);
        find_array_params_expr(s->ret_value, params, arrays);
        find_array_params_stmts(s->body, params, arrays);
        find_array_params_stmts(s->aux().then_body, params, arrays);
        find_array_params_stmts(s->aux().else_body, params, arrays);
        for (const auto& branch : s->aux().elifs) {
            find_array_params_expr(branch.first, params, arrays);
            find_array_params_stmts(branch.second, params, arrays);
        }
    }
}

void find_opaque_params_expr(const ExprPtr& e, const std::unordered_set<std::string>& params,
                            std::unordered_set<std::string>& opaque) {
    if (!e) return;
    if ((is_native_push(e) || (!e->aux().native_fallback_func.empty() && e->kids().args.size() == 1)) && !e->kids().args.empty() && e->kids().args[0] &&
        e->kids().args[0]->kind == ExprKind::Ident && params.count(e->kids().args[0]->name)) {
        opaque.insert(e->kids().args[0]->name);
    }
    find_opaque_params_expr(e->kids().left, params, opaque);
    find_opaque_params_expr(e->kids().right, params, opaque);
    find_opaque_params_expr(e->kids().operand, params, opaque);
    find_opaque_params_expr(e->kids().target, params, opaque);
    find_opaque_params_expr(e->kids().value, params, opaque);
    find_opaque_params_expr(e->kids().callee, params, opaque);
    find_opaque_params_expr(e->kids().object, params, opaque);
    find_opaque_params_expr(e->kids().index, params, opaque);
    for (const auto& arg : e->kids().args) find_opaque_params_expr(arg, params, opaque);
    for (const auto& item : e->kids().elements) find_opaque_params_expr(item, params, opaque);
    for (const auto& pair : e->kids().dict_pairs) {
        find_opaque_params_expr(pair.first, params, opaque);
        find_opaque_params_expr(pair.second, params, opaque);
    }
}

void find_opaque_params_stmts(const std::vector<StmtPtr>& body,
                              const std::unordered_set<std::string>& params,
                              std::unordered_set<std::string>& opaque) {
    for (const auto& s : body) {
        if (!s) continue;
        find_opaque_params_expr(s->expr, params, opaque);
        find_opaque_params_expr(s->cond, params, opaque);
        find_opaque_params_expr(s->aux().iterable, params, opaque);
        find_opaque_params_expr(s->ret_value, params, opaque);
        find_opaque_params_stmts(s->body, params, opaque);
        find_opaque_params_stmts(s->aux().then_body, params, opaque);
        find_opaque_params_stmts(s->aux().else_body, params, opaque);
        for (const auto& branch : s->aux().elifs) {
            find_opaque_params_expr(branch.first, params, opaque);
            find_opaque_params_stmts(branch.second, params, opaque);
        }
    }
}

void mark_fallback_expr(const ExprPtr& e, const std::unordered_set<std::string>& params,
                        const std::unordered_set<std::string>& arrays,
                        const std::unordered_set<std::string>& basic_aliases, const std::string& helper,
                        bool& found) {
    if (!e) return;
    const bool direct_len = e->kids().callee && e->kids().callee->kind == ExprKind::Ident && e->kids().callee->name == kLenCall;
    const bool qualified_len = e->kids().callee && e->kids().callee->kind == ExprKind::Member &&
        e->kids().callee->name == "len" && e->kids().callee->kids().object &&
        e->kids().callee->kids().object->kind == ExprKind::Ident && basic_aliases.count(e->kids().callee->kids().object->name);
    if (e->kind == ExprKind::Call && (direct_len || qualified_len) && e->kids().args.size() == 1 && e->kids().args[0] &&
        e->kids().args[0]->kind == ExprKind::Ident && params.count(e->kids().args[0]->name) &&
        !arrays.count(e->kids().args[0]->name)) {
        e->aux_mut().native_fallback_func = helper;
        found = true;
    }
    mark_fallback_expr(e->kids().left, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().right, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().operand, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().target, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().value, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().callee, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().object, params, arrays, basic_aliases, helper, found);
    mark_fallback_expr(e->kids().index, params, arrays, basic_aliases, helper, found);
    for (const auto& arg : e->kids().args) mark_fallback_expr(arg, params, arrays, basic_aliases, helper, found);
    for (const auto& item : e->kids().elements) mark_fallback_expr(item, params, arrays, basic_aliases, helper, found);
    for (const auto& pair : e->kids().dict_pairs) {
        mark_fallback_expr(pair.first, params, arrays, basic_aliases, helper, found);
        mark_fallback_expr(pair.second, params, arrays, basic_aliases, helper, found);
    }
}

void mark_fallback_stmts(const std::vector<StmtPtr>& body, const std::unordered_set<std::string>& params,
                         const std::unordered_set<std::string>& arrays,
                         const std::unordered_set<std::string>& basic_aliases, bool& found) {
    for (const auto& s : body) {
        if (!s) continue;
        mark_fallback_expr(s->expr, params, arrays, basic_aliases, "$csy_fallback_len", found);
        mark_fallback_expr(s->cond, params, arrays, basic_aliases, "$csy_fallback_len", found);
        mark_fallback_expr(s->aux().iterable, params, arrays, basic_aliases, "$csy_fallback_len", found);
        mark_fallback_expr(s->ret_value, params, arrays, basic_aliases, "$csy_fallback_len", found);
        mark_fallback_stmts(s->body, params, arrays, basic_aliases, found);
        mark_fallback_stmts(s->aux().then_body, params, arrays, basic_aliases, found);
        mark_fallback_stmts(s->aux().else_body, params, arrays, basic_aliases, found);
        for (const auto& branch : s->aux().elifs) {
            mark_fallback_expr(branch.first, params, arrays, basic_aliases, "$csy_fallback_len", found);
            mark_fallback_stmts(branch.second, params, arrays, basic_aliases, found);
        }
    }
}

StmtPtr make_len_fallback(const NodeTok& tok, const std::string& name, const std::string& alias) {
    auto fn = make_stmt(StmtKind::FuncDecl, tok);
    fn->aux_mut().func_name = name;
    fn->aux_mut().params = {"value"};
    auto callee = make_expr(ExprKind::Member, tok);
    callee->name = "len";
    callee->kids_mut().object = make_expr(ExprKind::Ident, tok);
    callee->kids().object->name = alias;
    auto value = make_expr(ExprKind::Ident, tok);
    value->name = "value";
    auto call = make_expr(ExprKind::Call, tok);
    call->kids_mut().callee = callee;
    call->kids_mut().args.push_back(value);
    call->depth = 2;
    auto ret = make_stmt(StmtKind::Return, tok);
    ret->ret_value = call;
    fn->body.push_back(ret);
    return fn;
}

}

void prepare_native_fallbacks(Module& mod) {
    const size_t original_count = mod.body.size();
    bool found = false;
    NodeTok tok{};
    std::unordered_set<std::string> names;
    std::unordered_set<std::string> basic_aliases;
    for (size_t i = 0; i < original_count; i++)
        if (mod.body[i]) {
            if (mod.body[i]->kind == StmtKind::FuncDecl) names.insert(mod.body[i]->aux().func_name);
            if (mod.body[i]->kind == StmtKind::Import && mod.body[i]->aux().import_module == "basic")
                basic_aliases.insert(mod.body[i]->aux().import_alias);
        }
    std::string helper = "$csy_fallback_len";
    while (names.count(helper)) helper.insert(helper.begin() + 1, '_');
    for (size_t i = 0; i < original_count; i++) {
        const auto& s = mod.body[i];
        if (!s || s->kind != StmtKind::FuncDecl) continue;
        std::unordered_set<std::string> params(s->aux().params.begin(), s->aux().params.end());
        std::unordered_set<std::string> arrays;
        find_array_params_stmts(s->body, params, arrays);
        bool in_function = false;
        mark_fallback_stmts(s->body, params, arrays, basic_aliases, in_function);
        if (in_function) {
            if (!found) tok = s->tok;
            found = true;
            std::function<void(const ExprPtr&)> set_helper = [&](const ExprPtr& e) {
                if (!e) return;
                if (e->aux().native_fallback_func == "$csy_fallback_len") e->aux_mut().native_fallback_func = helper;
                set_helper(e->kids().left); set_helper(e->kids().right); set_helper(e->kids().operand); set_helper(e->kids().target);
                set_helper(e->kids().value); set_helper(e->kids().callee); set_helper(e->kids().object); set_helper(e->kids().index);
                for (const auto& arg : e->kids().args) set_helper(arg);
                for (const auto& item : e->kids().elements) set_helper(item);
                for (const auto& pair : e->kids().dict_pairs) { set_helper(pair.first); set_helper(pair.second); }
            };
            std::function<void(const std::vector<StmtPtr>&)> set_body = [&](const std::vector<StmtPtr>& body) {
                for (const auto& st : body) {
                    if (!st) continue;
                    set_helper(st->expr); set_helper(st->cond); set_helper(st->aux().iterable); set_helper(st->ret_value);
                    set_body(st->body); set_body(st->aux().then_body); set_body(st->aux().else_body);
                    for (const auto& branch : st->aux().elifs) { set_helper(branch.first); set_body(branch.second); }
                }
            };
            set_body(s->body);
        }
    }
    if (!found) return;
    mod.body.push_back(make_len_fallback(tok, helper, *basic_aliases.begin()));
}


namespace {

struct NativeProfile {
    double analysis_ms = 0;
    double c_emit_ms = 0;
    double x64_ms = 0;
    double build_ms = 0;
    double bind_ms = 0;
    size_t variants = 0;
    size_t c_bytes = 0;
    native_cache::BuildProfile library;
};

NativeProfile& native_profile() {
    static NativeProfile instance;
    return instance;
}

double profile_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


}

namespace {

struct EntryRow {
    const char* name;
    const char* sig;
    NativeEntry entry;
    int ret_float;
};
struct GlobalRow {
    const char* name;
    const char* sig;
    int user_nparams;
    const char* const* global_names;
    int global_count;
};

std::vector<std::string> callee_instances(const InstMap& insts, const FnInfo& fn, bool& all_found) {
    std::vector<std::string> keys;
    all_found = true;
    all_stmt_exprs(fn.decl->body, [&](const ExprPtr& root) {
        return expr_tree_all(root, [&](const ExprPtr& n) {
            if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
                !builtin_call_name(n->kids().callee->name)) {
                std::string key;
                if (!callee_key(insts, fn, n, key) || !insts.count(key)) all_found = false;
                else keys.push_back(key);
            }
            return true;
        });
    });
    return keys;
}

#ifdef CSY_HAVE_X64_BACKEND
std::unordered_set<std::string> own_backend_components(
        const InstMap& insts, const std::vector<std::string>& emit_order,
        const std::unordered_map<std::string, X64CodeGen::LoopStat>& stats, bool profitable_only = true) {
    std::unordered_map<std::string, size_t> index;
    for (size_t i = 0; i < emit_order.size(); i++) index.emplace(emit_order[i], i);
    const size_t n = emit_order.size();
    std::vector<std::vector<size_t>> out(n);
    std::vector<size_t> parent(n);
    for (size_t i = 0; i < n; i++) parent[i] = i;
    std::function<size_t(size_t)> find = [&](size_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (size_t i = 0; i < n; i++) {
        bool all_found = true;
        for (const auto& callee : callee_instances(insts, insts.at(emit_order[i]), all_found)) {
            auto it = index.find(callee);
            if (it == index.end()) continue;
            out[i].push_back(it->second);
            parent[find(i)] = find(it->second);
        }
    }
    std::vector<char> color(n, 0), cyclic_node(n, 0);
    for (size_t root = 0; root < n; root++) {
        if (color[root]) continue;
        std::vector<std::pair<size_t, size_t>> stack{{root, 0}};
        color[root] = 1;
        while (!stack.empty()) {
            auto& [node, next] = stack.back();
            if (next < out[node].size()) {
                const size_t to = out[node][next++];
                if (color[to] == 1) cyclic_node[to] = cyclic_node[node] = 1;
                else if (color[to] == 0) { color[to] = 1; stack.push_back({to, 0}); }
            } else { color[node] = 2; stack.pop_back(); }
        }
    }
    std::unordered_map<size_t, bool> has_vec, disqualified;
    for (size_t i = 0; i < n; i++) {
        const size_t c = find(i);
        auto it = stats.find(emit_order[i]);
        if (it == stats.end()) { disqualified[c] = true; continue; }
        if (it->second.vector_loops > 0) has_vec[c] = true;
        if (profitable_only && (it->second.other_loops > 0 || cyclic_node[i])) disqualified[c] = true;
    }
    std::unordered_set<std::string> chosen;
    for (size_t i = 0; i < n; i++) {
        const size_t c = find(i);
        if ((has_vec[c] || !profitable_only) && !disqualified[c]) chosen.insert(emit_order[i]);
    }
    return chosen;
}
#endif

bool bind_library(const std::string& so_path, IRModule& ir, int& loaded, std::string& why,
                  const std::vector<NativeSite>* provided_sites = nullptr) {
    void* lib = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) { why = std::string("dlopen failed: ") + dlerror(); return false; }
    const EntryRow* table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table_v6"));
    const int* count = static_cast<const int*>(dlsym(lib, "csy_entry_count_v6"));
    if (!table && !count) {
        table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table_v5"));
        count = static_cast<const int*>(dlsym(lib, "csy_entry_count_v5"));
    }
    if (!table && !count) {
        table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table_v4"));
        count = static_cast<const int*>(dlsym(lib, "csy_entry_count_v4"));
    }
    if (!table && !count) {
        table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table_v3"));
        count = static_cast<const int*>(dlsym(lib, "csy_entry_count_v3"));
    }
    if (!table && !count) {
        table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table_v2"));
        count = static_cast<const int*>(dlsym(lib, "csy_entry_count_v2"));
    }
    if (!table && !count) {
        table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table"));
        count = static_cast<const int*>(dlsym(lib, "csy_entry_count"));
    }
    const GlobalRow* global_table = static_cast<const GlobalRow*>(dlsym(lib, "csy_global_table"));
    const int* global_count = static_cast<const int*>(dlsym(lib, "csy_global_count"));
    if (!table || !count) {
        dlclose(lib);
        why = "compiled library has no entry table";
        return false;
    }
    struct SiteRow { const char* func; const char* file; int line; int col; };
    const SiteRow* site_table = static_cast<const SiteRow*>(dlsym(lib, "csy_site_table"));
    const int* site_count = static_cast<const int*>(dlsym(lib, "csy_site_count"));
    const uint32_t site_base = static_cast<uint32_t>(ir.native_sites.size());
    if (site_table && site_count && *site_count > 0) {
        for (int i = 0; i < *site_count; i++) {
            NativeSite site;
            site.func = site_table[i].func ? site_table[i].func : "";
            if (!site_table[i].file && provided_sites && static_cast<size_t>(i) < provided_sites->size() &&
                (*provided_sites)[static_cast<size_t>(i)].func == site.func) {
                site = (*provided_sites)[static_cast<size_t>(i)];
            } else {
                site.file = site_table[i].file ? site_table[i].file : "";
                site.line = site_table[i].line;
                site.col = site_table[i].col;
            }
            ir.native_sites.push_back(std::move(site));
        }
    }
    if ((global_table == nullptr) != (global_count == nullptr)) {
        why = "compiled library has incomplete module-global metadata";
        return false;
    }
    std::unordered_map<std::string, size_t> ir_index;
    for (size_t i = 0; i < ir.functions.size(); i++) ir_index.emplace(ir.functions[i].name, i);
    loaded = 0;
    for (int i = 0; i < *count; i++) {
        const EntryRow& row = table[i];
        auto it = ir_index.find(row.name);
        if (it == ir_index.end() || !row.entry || !row.sig || std::strlen(row.sig) > kMaxNativeParams) continue;
        const int sig_len = static_cast<int>(std::strlen(row.sig));
        int user_nparams = sig_len;
        const char* const* names = nullptr;
        int num_globals = 0;
        const bool has_global_metadata = global_table && global_count;
        if (has_global_metadata) {
            if (*global_count < 0 || *global_count > *count) continue;
            bool found_metadata = false;
            for (int g = 0; g < *global_count; g++) {
                if (global_table[g].name && global_table[g].sig &&
                    std::strcmp(global_table[g].name, row.name) == 0 &&
                    std::strcmp(global_table[g].sig, row.sig) == 0) {
                    user_nparams = global_table[g].user_nparams;
                    names = global_table[g].global_names;
                    num_globals = global_table[g].global_count;
                    found_metadata = true;
                    break;
                }
            }
            if (!found_metadata) continue;
        }
        if (user_nparams < 0 || num_globals < 0 || num_globals > (int)kMaxNativeParams ||
            user_nparams + num_globals != sig_len || (num_globals > 0 && !names)) continue;
        NativeVariant v;
        v.entry = row.entry;
        v.site_base = site_base;
        v.sig = sig_code(row.sig);
        v.opaque_mask = opaque_mask(row.sig);
        v.string_mask = string_mask(row.sig);
        v.dict_mask = dict_mask(row.sig);
        v.bool_mask = bool_mask(row.sig);
        v.tagged_mask = tagged_mask(row.sig);
        v.vector_shapes = nested_shapes(row.sig);
        if (v.tagged_mask && !dlsym(lib, "csy_tagged_view_abi")) continue;
        v.nparams = static_cast<uint8_t>(user_nparams);
        bool globals_found = true;
        for (int g = 0; g < num_globals; g++) {
            if (!names[g]) { globals_found = false; break; }
            auto gi = ir.global_index.find(names[g]);
            if (gi == ir.global_index.end()) { globals_found = false; break; }
            v.global_indices.push_back(gi->second);
        }
        if (!globals_found) continue;
        v.ret_float = row.ret_float == 1;
        v.ret_bool = row.ret_float == 2;
        v.ret_vector = row.ret_float == 3;
        v.ret_none = row.ret_float == 4;
        v.ret_string = row.ret_float == 5;
        v.ret_dict = row.ret_float == 6;
        ir.functions[it->second].native_variants.push_back(v);
        loaded++;
    }
    return true;
}


void collect_assigned_names(const std::vector<StmtPtr>& body, std::unordered_set<std::string>& out) {
    for (const auto& s : body) {
        if (!s) continue;
        switch (s->kind) {
            case StmtKind::VarDecl:
            case StmtKind::ExprStmt:
                if (s->expr && s->expr->kids().target && s->expr->kids().target->kind == ExprKind::Ident) out.insert(s->expr->kids().target->name);
                break;
            case StmtKind::If:
                collect_assigned_names(s->aux().then_body, out);
                for (const auto& el : s->aux().elifs) collect_assigned_names(el.second, out);
                collect_assigned_names(s->aux().else_body, out);
                break;
            case StmtKind::While:
                collect_assigned_names(s->body, out);
                break;
            case StmtKind::For:
                out.insert(s->aux().loop_var);
                collect_assigned_names(s->body, out);
                break;
            default:
                break;
        }
    }
}

class AssignmentCheck {
public:
    using Set = std::unordered_set<std::string>;
    AssignmentCheck(const std::unordered_set<std::string>& assigned_anywhere,
                    const std::unordered_set<std::string>& module_globals,
                    const std::unordered_set<std::string>& numeric_globals)
        : anywhere_(assigned_anywhere), module_globals_(module_globals), numeric_globals_(numeric_globals) {}
    std::string reason() const { return reason_; }
    std::string bad_name() const { return bad_name_; }
    bool global_read() const { return global_; }
    const Set& global_reads() const { return global_reads_; }

    bool run(const Stmt* decl, const std::vector<std::string>& params) {
        Set st(params.begin(), params.end());
        bool reachable = true;
        return stmts(decl->body, st, reachable);
    }

private:
    const std::unordered_set<std::string>& anywhere_;
    const std::unordered_set<std::string>& module_globals_;
    const std::unordered_set<std::string>& numeric_globals_;
    std::string reason_, bad_name_;
    bool global_ = false;
    Set global_reads_;

    bool violation(const std::string& name) {
        if (bad_name_.empty()) { bad_name_ = name; global_ = !anywhere_.count(name); }
        return false;
    }
    bool expr(const ExprPtr& e, const Set& st) {
        if (!e) return true;
        switch (e->kind) {
            case ExprKind::Ident:
                if (st.count(e->name)) return true;
                if (module_globals_.count(e->name) && numeric_globals_.count(e->name)) {
                    global_reads_.insert(e->name);
                    return true;
                }
                return violation(e->name);
            case ExprKind::Call:
                for (const auto& a : e->kids().args) if (!expr(a, st)) return false;
                return true;
            case ExprKind::DictLiteral:
                for (const auto& [key, value] : e->kids().dict_pairs)
                    if (!expr(key, st) || !expr(value, st)) return false;
                return true;
            case ExprKind::VectorLiteral:
                for (const auto& element : e->kids().elements)
                    if (!expr(element, st)) return false;
                return true;
            default:
                return expr(e->kids().left, st) && expr(e->kids().right, st) && expr(e->kids().operand, st) && expr(e->kids().index, st) &&
                       expr(e->kids().object, st) && expr(e->kids().value, st);
        }
    }
    static Set intersect(const Set& a, const Set& b) {
        Set out;
        for (const auto& n : a) if (b.count(n)) out.insert(n);
        return out;
    }
    bool branch(const std::vector<StmtPtr>& body, const Set& entry, bool& fall_through, Set& out) {
        out = entry;
        bool reachable = true;
        if (!stmts(body, out, reachable)) return false;
        fall_through = reachable;
        return true;
    }
    bool stmts(const std::vector<StmtPtr>& body, Set& st, bool& reachable) {
        for (const auto& s : body) {
            if (!s || !reachable) continue;
            switch (s->kind) {
                case StmtKind::VarDecl:
                case StmtKind::ExprStmt: {
                    const ExprPtr& e = s->expr;
                    if (!e) break;
                    if (!expr(e->kids().value, st)) return false;
                    if (e->kids().target) {
                        if (e->kids().target->kind == ExprKind::Index) {
                            if (!expr(e->kids().target->kids().index, st) || !expr(e->kids().target->kids().object, st)) return false;
                        } else if (e->kids().target->kind == ExprKind::Ident) {
                            const bool plain = s->kind == StmtKind::VarDecl || e->kind == ExprKind::Assign;
                            if (!plain && !st.count(e->kids().target->name)) return violation(e->kids().target->name);
                            st.insert(e->kids().target->name);
                        }
                    } else if (e->kind != ExprKind::Assign && !expr(e, st)) {
                        return false;
                    }
                    break;
                }
                case StmtKind::If: {
                    if (!expr(s->cond, st)) return false;
                    const Set entry = st;
                    std::vector<Set> ends;
                    bool ft = true;
                    Set out;
                    if (!branch(s->aux().then_body, entry, ft, out)) return false;
                    if (ft) ends.push_back(out);
                    for (const auto& el : s->aux().elifs) {
                        if (!expr(el.first, entry)) return false;
                        if (!branch(el.second, entry, ft, out)) return false;
                        if (ft) ends.push_back(out);
                    }
                    if (!branch(s->aux().else_body, entry, ft, out)) return false;
                    if (ft) ends.push_back(out);
                    if (ends.empty()) { reachable = false; break; }
                    Set merged = ends[0];
                    for (size_t i = 1; i < ends.size(); i++) merged = intersect(merged, ends[i]);
                    st = std::move(merged);
                    break;
                }
                case StmtKind::While: {
                    if (!expr(s->cond, st)) return false;
                    bool ft = true; Set out;
                    if (!branch(s->body, st, ft, out)) return false;
                    break;
                }
                case StmtKind::For: {
                    if (s->aux().iterable && !expr(s->aux().iterable, st)) return false;
                    Set inner = st;
                    inner.insert(s->aux().loop_var);
                    bool ft = true; Set out;
                    if (!branch(s->body, inner, ft, out)) return false;
                    break;
                }
                case StmtKind::Return:
                    if (!expr(s->ret_value, st)) return false;
                    reachable = false;
                    break;
                case StmtKind::Break:
                case StmtKind::Continue:
                    reachable = false;
                    break;
                default:
                    break;
            }
        }
        return true;
    }
};

std::string unsafe_read_reason(const Stmt* decl, const std::vector<std::string>& params,
                               const std::unordered_set<std::string>& module_globals,
                               const std::unordered_set<std::string>& numeric_globals,
                               std::unordered_set<std::string>& global_reads);


void collect_module_global_names(const std::vector<StmtPtr>& body,
                                 std::unordered_set<std::string>& names) {
    for (const auto& s : body) {
        if (!s || s->kind == StmtKind::FuncDecl) continue;
        if (s->kind == StmtKind::VarDecl && s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target) {
            if (s->expr->kids().target->kind == ExprKind::Ident) {
                names.insert(s->expr->kids().target->name);
            } else if (s->expr->kids().target->kind == ExprKind::VectorLiteral) {
                for (const auto& element : s->expr->kids().target->kids().elements)
                    if (element && element->kind == ExprKind::Ident) names.insert(element->name);
            }
        }
        if (s->kind == StmtKind::If) {
            collect_module_global_names(s->aux().then_body, names);
            for (const auto& branch : s->aux().elifs) collect_module_global_names(branch.second, names);
            collect_module_global_names(s->aux().else_body, names);
        } else if (s->kind == StmtKind::While || s->kind == StmtKind::For || s->kind == StmtKind::Block) {
            collect_module_global_names(s->body, names);
        } else if (s->kind == StmtKind::Try) {
            collect_module_global_names(s->body, names);
            collect_module_global_names(s->aux().then_body, names);
        }
    }
}

struct ModuleGlobalAssignments {
    bool has_plain_assignment = false;
    bool invalid_target = false;
    std::vector<ExprPtr> values;
};

void collect_module_global_assignments(const std::vector<StmtPtr>& body,
                                       const std::unordered_set<std::string>& globals,
                                       std::unordered_map<std::string, ModuleGlobalAssignments>& found) {
    for (const auto& s : body) {
        if (!s || s->kind == StmtKind::FuncDecl) continue;
        if ((s->kind == StmtKind::VarDecl || s->kind == StmtKind::ExprStmt) && s->expr && s->expr->kids().target &&
            s->expr->kids().target->kind == ExprKind::Ident && globals.count(s->expr->kids().target->name)) {
            auto& item = found[s->expr->kids().target->name];
            if (s->expr->kind == ExprKind::Assign) {
                item.has_plain_assignment = true;
                item.values.push_back(s->expr->kids().value);
            } else if (s->expr->kind == ExprKind::CompoundAssign) {
                item.values.push_back(s->expr->kids().value);
            } else {
                item.invalid_target = true;
            }
        }
        if (s->kind == StmtKind::If) {
            collect_module_global_assignments(s->aux().then_body, globals, found);
            for (const auto& branch : s->aux().elifs) collect_module_global_assignments(branch.second, globals, found);
            collect_module_global_assignments(s->aux().else_body, globals, found);
        } else if (s->kind == StmtKind::While || s->kind == StmtKind::For || s->kind == StmtKind::Block) {
            collect_module_global_assignments(s->body, globals, found);
        } else if (s->kind == StmtKind::Try) {
            collect_module_global_assignments(s->body, globals, found);
            collect_module_global_assignments(s->aux().then_body, globals, found);
        }
    }
}

bool numeric_module_expr(const ExprPtr& e, const std::unordered_set<std::string>& possible_globals) {
    if (!e) return false;
    switch (e->kind) {
        case ExprKind::Bool:
        case ExprKind::Int:
        case ExprKind::Float:
            return true;
        case ExprKind::Ident:
            return possible_globals.count(e->name) != 0;
        case ExprKind::Unary:
            return (e->op == TokenType::MINUS || e->op == TokenType::NOT) && numeric_module_expr(e->kids().operand, possible_globals);
        case ExprKind::Binary:
            if (e->op == TokenType::EQ || e->op == TokenType::NEQ || e->op == TokenType::LT ||
                e->op == TokenType::GT || e->op == TokenType::LE || e->op == TokenType::GE) return true;
            return (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                    e->op == TokenType::SLASH || e->op == TokenType::PERCENT) &&
                   numeric_module_expr(e->kids().left, possible_globals) &&
                   numeric_module_expr(e->kids().right, possible_globals);
        case ExprKind::Call:
            if (!e->kids().callee || e->kids().callee->kind != ExprKind::Ident ||
                !math_whitelist().count(e->kids().callee->name)) return false;
            return std::all_of(e->kids().args.begin(), e->kids().args.end(), [&](const ExprPtr& arg) {
                return numeric_module_expr(arg, possible_globals);
            });
        default:
            return false;
    }
}

std::unordered_set<std::string> numeric_module_globals(const std::vector<StmtPtr>& body,
                                                       const std::unordered_set<std::string>& globals) {
    std::unordered_map<std::string, ModuleGlobalAssignments> assignments;
    collect_module_global_assignments(body, globals, assignments);
    std::unordered_set<std::string> possible;
    for (const auto& name : globals) {
        auto it = assignments.find(name);
        if (it != assignments.end() && it->second.has_plain_assignment && !it->second.invalid_target)
            possible.insert(name);
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = possible.begin(); it != possible.end();) {
            const auto& item = assignments.at(*it);
            const bool valid = std::all_of(item.values.begin(), item.values.end(), [&](const ExprPtr& value) {
                return numeric_module_expr(value, possible);
            });
            if (!valid) { it = possible.erase(it); changed = true; }
            else ++it;
        }
    }
    return possible;
}

void collect_module_global_writes(const std::vector<StmtPtr>& body,
                                  const std::unordered_set<std::string>& globals,
                                  std::unordered_set<std::string>& writes) {
    for (const auto& s : body) {
        if (!s || s->kind == StmtKind::FuncDecl) continue;
        if ((s->kind == StmtKind::VarDecl || s->kind == StmtKind::ExprStmt) && s->expr &&
            s->expr->kids().target && s->expr->kids().target->kind == ExprKind::Ident &&
            globals.count(s->expr->kids().target->name))
            writes.insert(s->expr->kids().target->name);
        if (s->kind == StmtKind::If) {
            collect_module_global_writes(s->aux().then_body, globals, writes);
            for (const auto& branch : s->aux().elifs) collect_module_global_writes(branch.second, globals, writes);
            collect_module_global_writes(s->aux().else_body, globals, writes);
        } else if (s->kind == StmtKind::While || s->kind == StmtKind::For || s->kind == StmtKind::Block) {
            collect_module_global_writes(s->body, globals, writes);
        } else if (s->kind == StmtKind::Try) {
            collect_module_global_writes(s->body, globals, writes);
            collect_module_global_writes(s->aux().then_body, globals, writes);
        }
    }
}

std::string unsafe_module_write_reason(const Stmt* decl,
                                       const std::unordered_set<std::string>& globals) {
    std::unordered_set<std::string> writes;
    collect_module_global_writes(decl->body, globals, writes);
    for (const auto& p : decl->aux().params) writes.erase(p);
    if (writes.empty()) return {};
    const std::string name = user_visible_name(*std::min_element(writes.begin(), writes.end()));
    return "writes the module-level variable '" + name + "' (native code cannot update module state)";
}

std::string unsafe_read_reason(const Stmt* decl, const std::vector<std::string>& params,
                               const std::unordered_set<std::string>& module_globals,
                               const std::unordered_set<std::string>& numeric_globals,
                               std::unordered_set<std::string>& global_reads) {
    std::unordered_set<std::string> anywhere;
    collect_assigned_names(decl->body, anywhere);
    AssignmentCheck check(anywhere, module_globals, numeric_globals);
    const bool safe = check.run(decl, params);
    global_reads = check.global_reads();
    if (safe) return {};
    const std::string name = user_visible_name(check.bad_name());
    if (module_globals.count(check.bad_name()))
        return "reads the module-level variable '" + name + "' (not proven numeric or boolean at every module assignment site)";
    if (check.global_read())
        return "reads the module-level variable '" + name + "' (native functions see only their parameters and their own locals)";
    return "may read '" + name + "' before assigning it (native code starts locals at 0, the interpreter at none)";
}

constexpr const char* kLoopFnPrefix = "__loop_";
constexpr size_t kMaxLiveOutputs = 3;

void mentions_stmts(const std::vector<StmtPtr>& body, std::unordered_set<std::string>& out);

void mentions_expr(const ExprPtr& e, std::unordered_set<std::string>& out) {
    if (!e) return;
    if (e->kind == ExprKind::Ident) out.insert(e->name);
    mentions_expr(e->kids().left, out);
    mentions_expr(e->kids().right, out);
    mentions_expr(e->kids().operand, out);
    mentions_expr(e->kids().target, out);
    mentions_expr(e->kids().value, out);
    mentions_expr(e->kids().callee, out);
    mentions_expr(e->kids().object, out);
    mentions_expr(e->kids().index, out);
    for (const auto& a : e->kids().args) mentions_expr(a, out);
    for (const auto& a : e->kids().elements) mentions_expr(a, out);
    for (const auto& p : e->kids().dict_pairs) { mentions_expr(p.first, out); mentions_expr(p.second, out); }
}

void mentions_stmt(const StmtPtr& s, std::unordered_set<std::string>& out) {
    if (!s) return;
    mentions_expr(s->expr, out);
    mentions_expr(s->cond, out);
    mentions_expr(s->aux().iterable, out);
    mentions_expr(s->ret_value, out);
    mentions_expr(s->aux().using_expr, out);
    if (!s->aux().loop_var.empty()) out.insert(s->aux().loop_var);
    if (!s->aux().catch_var.empty()) out.insert(s->aux().catch_var);
    if (!s->aux().using_alias.empty()) out.insert(s->aux().using_alias);
    for (const auto& p : s->aux().params) out.insert(p);
    mentions_stmts(s->body, out);
    mentions_stmts(s->aux().then_body, out);
    mentions_stmts(s->aux().else_body, out);
    for (const auto& el : s->aux().elifs) { mentions_expr(el.first, out); mentions_stmts(el.second, out); }
}

void mentions_stmts(const std::vector<StmtPtr>& body, std::unordered_set<std::string>& out) {
    for (const auto& s : body) mentions_stmt(s, out);
}

void collect_for_loop_vars(const std::vector<StmtPtr>& body, std::unordered_set<std::string>& out) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::For) out.insert(s->aux().loop_var);
        collect_for_loop_vars(s->body, out);
        collect_for_loop_vars(s->aux().then_body, out);
        collect_for_loop_vars(s->aux().else_body, out);
        for (const auto& el : s->aux().elifs) collect_for_loop_vars(el.second, out);
    }
}

void collect_plain_assigned(const std::vector<StmtPtr>& body, std::unordered_set<std::string>& out) {
    for (const auto& s : body) {
        if (!s) continue;
        if ((s->kind == StmtKind::VarDecl || s->kind == StmtKind::ExprStmt) && s->expr && s->expr->kids().target) {
            if (s->expr->kids().target->kind == ExprKind::Ident) out.insert(s->expr->kids().target->name);
            else if (s->expr->kids().target->kind == ExprKind::VectorLiteral)
                for (const auto& el : s->expr->kids().target->kids().elements)
                    if (el && el->kind == ExprKind::Ident) out.insert(el->name);
        }
        collect_plain_assigned(s->body, out);
        collect_plain_assigned(s->aux().then_body, out);
        collect_plain_assigned(s->aux().else_body, out);
        for (const auto& el : s->aux().elifs) collect_plain_assigned(el.second, out);
    }
}

bool mentions_outside_for_var(const StmtPtr& s, const std::string& x) {
    if (!s) return false;
    if (s->kind == StmtKind::For && s->aux().loop_var == x) {
        std::unordered_set<std::string> v;
        mentions_expr(s->aux().iterable, v);
        return v.count(x) != 0;
    }
    std::unordered_set<std::string> m;
    mentions_expr(s->expr, m);
    mentions_expr(s->cond, m);
    mentions_expr(s->aux().iterable, m);
    mentions_expr(s->ret_value, m);
    mentions_expr(s->aux().using_expr, m);
    if (m.count(x) || s->aux().loop_var == x || s->aux().catch_var == x || s->aux().using_alias == x) return true;
    for (const auto& p : s->aux().params) if (p == x) return true;
    for (const auto& c : s->body) if (mentions_outside_for_var(c, x)) return true;
    for (const auto& c : s->aux().then_body) if (mentions_outside_for_var(c, x)) return true;
    for (const auto& c : s->aux().else_body) if (mentions_outside_for_var(c, x)) return true;
    for (const auto& el : s->aux().elifs) {
        std::unordered_set<std::string> v;
        mentions_expr(el.first, v);
        if (v.count(x)) return true;
        for (const auto& c : el.second) if (mentions_outside_for_var(c, x)) return true;
    }
    return false;
}

class LoopFacts {
public:
    std::vector<std::string> order;
    std::unordered_map<std::string, char> first;
    std::unordered_set<std::string> assigned, indexed, arr_written, arr_read;
    std::unordered_set<std::string> read_unsafe;
    std::string bad;
    bool exits_early = false;
    const std::unordered_map<std::string, FnInfo>* user_fns = nullptr;

    void run(const StmtPtr& loop) {
        if (loop->kind == StmtKind::While) {
            expr(loop->cond);
        } else {
            for_header(*loop);
        }
        stmts(loop->body, true);
        if (loop->kind == StmtKind::For) scope_[loop->aux().loop_var]--;
    }

private:
    std::unordered_map<std::string, int> scope_;
    int nest_ = 0;

    void fail(const std::string& why) { if (bad.empty()) bad = why; }
    void read(const std::string& n) {
        auto it = first.find(n);
        if (it == first.end()) { order.push_back(n); first[n] = 'R'; return; }
        if (it->second == 'C' || (it->second == 'S' && scope_[n] == 0)) read_unsafe.insert(n);
    }
    void assign(const std::string& n, char kind) {
        assigned.insert(n);
        if (!first.count(n)) { order.push_back(n); first[n] = kind; }
    }
    void for_header(const Stmt& f) {
        const ExprPtr& it = f.aux().iterable;
        if (!it || it->kind != ExprKind::Call || !it->kids().callee || it->kids().callee->kind != ExprKind::Ident ||
            it->kids().callee->name != "range" || it->kids().args.size() != 1) {
            fail("has a 'for' loop over something other than 'thru N' (e.g. a vector or string)");
            return;
        }
        expr(it->kids().args[0]);
        assign(f.aux().loop_var, 'S');
        scope_[f.aux().loop_var]++;
    }
    void expr(const ExprPtr& e) {
        if (!e || !bad.empty()) return;
        switch (e->kind) {
            case ExprKind::Int:
            case ExprKind::Float:
                break;
            case ExprKind::Ident:
                read(e->name);
                break;
            case ExprKind::Index:
                if (!e->kids().object || e->kids().object->kind != ExprKind::Ident) { fail("indexes something that is not a plain variable"); return; }
                indexed.insert(e->kids().object->name);
                arr_read.insert(e->kids().object->name);
                read(e->kids().object->name);
                expr(e->kids().index);
                break;
            case ExprKind::Call:
                if (!e->kids().callee || e->kids().callee->kind != ExprKind::Ident) { fail("calls something that is not a plain function name"); return; }
                if (!math_whitelist().count(e->kids().callee->name)) {
                    const std::string& cname = e->kids().callee->name;
                    const auto uit = user_fns ? user_fns->find(cname) : std::unordered_map<std::string, FnInfo>::const_iterator();
                    if (!user_fns || uit == user_fns->end()) {
                        fail("calls '" + user_visible_name(cname) +
                             "' (only math builtins and plain numeric functions are allowed in an outlined loop)");
                        return;
                    }
                    if (!uit->second.array_params.empty() || !uit->second.opaque_params.empty() ||
                        uit->second.param_names.size() != e->kids().args.size()) {
                        fail("calls '" + user_visible_name(cname) +
                             "', which takes arrays or interpreter values (after a native error the loop could not be re-run safely)");
                        return;
                    }
                }
                for (const auto& a : e->kids().args) expr(a);
                break;
            case ExprKind::Binary:
                expr(e->kids().left);
                expr(e->kids().right);
                break;
            case ExprKind::Unary:
                expr(e->kids().operand);
                break;
            case ExprKind::String: fail("uses a string"); break;
            case ExprKind::Bool: break;
            case ExprKind::None: fail("uses none"); break;
            case ExprKind::VectorLiteral: fail("uses a vector literal"); break;
            case ExprKind::DictLiteral: fail("uses a dictionary"); break;
            case ExprKind::Member: fail("uses member access (bc::name or object.field)"); break;
            default: fail("uses an expression the native subset does not support"); break;
        }
    }
    void assign_expr(const ExprPtr& a, bool top) {
        if (!a->kids().target) { fail("has an assignment without a target"); return; }
        const bool compound = a->kind == ExprKind::CompoundAssign;
        const ExprPtr& t = a->kids().target;
        if (t->kind == ExprKind::Ident) {
            if (compound) read(t->name);
            expr(a->kids().value);
            assign(t->name, top ? 'A' : 'C');
        } else if (t->kind == ExprKind::Index && t->kids().object && t->kids().object->kind == ExprKind::Ident) {
            const std::string& name = t->kids().object->name;
            indexed.insert(name);
            arr_written.insert(name);
            if (compound) arr_read.insert(name);
            read(name);
            expr(t->kids().index);
            expr(a->kids().value);
        } else {
            fail("assigns to something other than a plain number variable or an f64_array element");
        }
    }
    void stmts(const std::vector<StmtPtr>& body, bool top) {
        for (const auto& s : body) {
            if (!s || !bad.empty()) return;
            switch (s->kind) {
                case StmtKind::VarDecl:
                    if (!s->expr || s->expr->kind != ExprKind::Assign) { fail("declaration that is not a plain assignment"); return; }
                    assign_expr(s->expr, top);
                    break;
                case StmtKind::ExprStmt:
                    if (s->expr && (s->expr->kind == ExprKind::CompoundAssign || s->expr->kind == ExprKind::Assign))
                        assign_expr(s->expr, top);
                    else if (s->expr && s->expr->kind == ExprKind::Call) expr(s->expr);
                    else fail("has an output or expression statement outside the native subset");
                    break;
                case StmtKind::If:
                    expr(s->cond);
                    stmts(s->aux().then_body, false);
                    for (const auto& el : s->aux().elifs) { expr(el.first); stmts(el.second, false); }
                    stmts(s->aux().else_body, false);
                    break;
                case StmtKind::While:
                    expr(s->cond);
                    nest_++;
                    stmts(s->body, false);
                    nest_--;
                    break;
                case StmtKind::For:
                    for_header(*s);
                    nest_++;
                    stmts(s->body, false);
                    nest_--;
                    scope_[s->aux().loop_var]--;
                    break;
                case StmtKind::Break:
                case StmtKind::Continue:
                    if (nest_ == 0) exits_early = true;
                    break;
                case StmtKind::Return:
                    fail("contains 'rt', which would end the whole program");
                    return;
                default:
                    fail("contains a nested function, try/catch, or other statement the native subset lacks");
                    return;
            }
        }
    }
};

using RenameMap = std::unordered_map<std::string, std::string>;

ExprPtr clone_expr(const ExprPtr& e, const RenameMap& ren) {
    if (!e) return nullptr;
    auto c = std::make_shared<Expr>(*e);
    if (c->kind == ExprKind::Ident) {
        auto it = ren.find(c->name);
        if (it != ren.end()) c->name = it->second;
    }
    c->kids_mut().left = clone_expr(e->kids_mut().left, ren);
    c->kids_mut().right = clone_expr(e->kids_mut().right, ren);
    c->kids_mut().operand = clone_expr(e->kids_mut().operand, ren);
    c->kids_mut().target = clone_expr(e->kids_mut().target, ren);
    c->kids_mut().value = clone_expr(e->kids_mut().value, ren);
    c->kids_mut().callee = clone_expr(e->kids_mut().callee, ren);
    c->kids_mut().object = clone_expr(e->kids_mut().object, ren);
    c->kids_mut().index = clone_expr(e->kids_mut().index, ren);
    for (auto& a : c->kids_mut().args) a = clone_expr(a, ren);
    for (auto& a : c->kids_mut().elements) a = clone_expr(a, ren);
    for (auto& p : c->kids_mut().dict_pairs) { p.first = clone_expr(p.first, ren); p.second = clone_expr(p.second, ren); }
    return c;
}

StmtPtr clone_stmt(const StmtPtr& s, const RenameMap& ren);

std::vector<StmtPtr> clone_stmts(const std::vector<StmtPtr>& v, const RenameMap& ren) {
    std::vector<StmtPtr> out;
    out.reserve(v.size());
    for (const auto& s : v) out.push_back(clone_stmt(s, ren));
    return out;
}

StmtPtr clone_stmt(const StmtPtr& s, const RenameMap& ren) {
    if (!s) return nullptr;
    auto c = std::make_shared<Stmt>(*s);
    c->aux_mut().using_expr = clone_expr(s->aux_mut().using_expr, ren);
    c->expr = clone_expr(s->expr, ren);
    c->cond = clone_expr(s->cond, ren);
    c->aux_mut().iterable = clone_expr(s->aux_mut().iterable, ren);
    c->ret_value = clone_expr(s->ret_value, ren);
    c->body = clone_stmts(s->body, ren);
    c->aux_mut().then_body = clone_stmts(s->aux_mut().then_body, ren);
    c->aux_mut().else_body = clone_stmts(s->aux_mut().else_body, ren);
    for (auto& el : c->aux_mut().elifs) { el.first = clone_expr(el.first, ren); el.second = clone_stmts(el.second, ren); }
    if (!c->aux().loop_var.empty()) {
        auto it = ren.find(c->aux().loop_var);
        if (it != ren.end()) c->aux_mut().loop_var = it->second;
    }
    return c;
}

class LoopOutliner {
public:
    explicit LoopOutliner(Module& mod) : mod_(mod), body_(mod.body) {}

    void run() {
        bool any = false;
        for (const auto& s : body_)
            if (s && (s->kind == StmtKind::For || s->kind == StmtKind::While)) { any = true; break; }
        if (!any) return;
        index_module();
        std::vector<StmtPtr> rewritten;
        rewritten.reserve(body_.size() + 8);
        for (size_t j = 0; j < body_.size(); j++) {
            const StmtPtr& s = body_[j];
            if (s && (s->kind == StmtKind::For || s->kind == StmtKind::While)) {
                std::vector<StmtPtr> emitted;
                if (plan(j, emitted)) {
                    for (auto& e : emitted) rewritten.push_back(std::move(e));
                    continue;
                }
            }
            rewritten.push_back(s);
        }
        body_ = std::move(rewritten);
    }

private:
    Module& mod_;
    std::vector<StmtPtr>& body_;
    std::unordered_map<std::string, std::vector<uint32_t>> mention_index_;
    std::unordered_map<std::string, std::vector<uint32_t>> def_index_;
    std::unordered_set<std::string> fn_names_, fn_touched_;
    std::unordered_map<std::string, FnInfo> cand_;

    void index_module() {
        for (size_t j = 0; j < body_.size(); j++) {
            const StmtPtr& s = body_[j];
            if (!s) continue;
            if (s->kind == StmtKind::FuncDecl) {
                fn_names_.insert(s->aux().func_name);
                add_touched(*s);
                if (!s->aux().func_name.empty() && s->aux().func_name[0] != '$') {
                    FnInfo info;
                    info.decl = s.get();
                    info.param_names = s->aux().params;
                    info.user_param_count = s->aux().params.size();
                    std::unordered_set<std::string> pset(s->aux().params.begin(), s->aux().params.end());
                    find_array_params_stmts(s->body, pset, info.array_params);
                    find_opaque_params_stmts(s->body, pset, info.opaque_params);
                    for (const auto& name : info.array_params) info.opaque_params.erase(name);
                    cand_.emplace(s->aux().func_name, std::move(info));
                }
                continue;
            }
            std::unordered_set<std::string> m;
            mentions_stmt(s, m);
            for (const auto& name : m) mention_index_[name].push_back(static_cast<uint32_t>(j));
            if (s->kind == StmtKind::VarDecl && s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target) {
                if (s->expr->kids().target->kind == ExprKind::Ident) {
                    def_index_[s->expr->kids().target->name].push_back(static_cast<uint32_t>(j));
                } else if (s->expr->kids().target->kind == ExprKind::VectorLiteral) {
                    for (const auto& el : s->expr->kids().target->kids().elements)
                        if (el && el->kind == ExprKind::Ident) def_index_[el->name].push_back(static_cast<uint32_t>(j));
                }
            }
        }
    }

    void add_touched(const Stmt& f) {
        std::unordered_set<std::string> m, for_vars, assigned;
        mentions_stmts(f.body, m);
        collect_for_loop_vars(f.body, for_vars);
        collect_plain_assigned(f.body, assigned);
        for (const auto& p : f.aux().params) m.erase(p);
        for (const auto& v : for_vars)
            if (!assigned.count(v)) m.erase(v);
        fn_touched_.insert(m.begin(), m.end());
    }

    bool used_outside(const std::string& name, size_t k) const {
        if (fn_touched_.count(name)) return true;
        auto it = mention_index_.find(name);
        if (it == mention_index_.end()) return false;
        for (uint32_t idx : it->second) if (idx != k) return true;
        return false;
    }
    bool defined_before(const std::string& name, size_t k) const {
        auto it = def_index_.find(name);
        return it != def_index_.end() && !it->second.empty() && it->second.front() < k;
    }
    bool dead_after(const std::string& name, size_t k) const {
        if (fn_touched_.count(name)) return false;
        auto it = mention_index_.find(name);
        if (it == mention_index_.end()) return true;
        for (uint32_t idx : it->second) {
            if (idx <= k) continue;
            const Stmt& s = *body_[idx];
            if (s.kind == StmtKind::VarDecl && s.expr && s.expr->kind == ExprKind::Assign && s.expr->kids().target &&
                s.expr->kids().target->kind == ExprKind::Ident && s.expr->kids().target->name == name) {
                std::unordered_set<std::string> v;
                mentions_expr(s.expr->kids().value, v);
                return !v.count(name);
            }
            if (mentions_outside_for_var(body_[idx], name)) return false;
        }
        return true;
    }

    char guess_type(const std::string& name, size_t k, int depth) const {
        if (depth > 8 || fn_touched_.count(name)) return 0;
        auto dit = def_index_.find(name);
        if (dit == def_index_.end()) return 0;
        size_t di = SIZE_MAX;
        for (uint32_t idx : dit->second) if (idx < k) di = idx;
        if (di == SIZE_MAX) return 0;
        auto mit = mention_index_.find(name);
        if (mit != mention_index_.end())
            for (uint32_t idx : mit->second) if (idx > di && idx < k) return 0;
        const Stmt& def = *body_[di];
        if (!def.expr || !def.expr->kids().target || def.expr->kids().target->kind != ExprKind::Ident) return 0;
        return guess_expr(def.expr->kids().value, di, depth + 1);
    }
    char guess_expr(const ExprPtr& e, size_t at, int depth) const {
        if (!e) return 0;
        switch (e->kind) {
            case ExprKind::Bool: return 'B';
            case ExprKind::Int: return 'I';
            case ExprKind::Float: return 'F';
            case ExprKind::Ident: return guess_type(e->name, at, depth);
            case ExprKind::Unary: return e->op == TokenType::NOT ? 'B' : guess_expr(e->kids().operand, at, depth);
            case ExprKind::Binary: {
                if (e->op == TokenType::EQ || e->op == TokenType::NEQ || e->op == TokenType::LT ||
                    e->op == TokenType::GT || e->op == TokenType::LE || e->op == TokenType::GE) return 'B';
                const char a = guess_expr(e->kids().left, at, depth), b = guess_expr(e->kids().right, at, depth);
                if (!a || !b) return 0;
                if (e->op == TokenType::AND) return b == 'B' ? 'B' : 0;
                if (e->op == TokenType::OR) return a == 'B' && b == 'B' ? 'B' : 0;
                if (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                    e->op == TokenType::SLASH)
                    return (a == 'F' || b == 'F') ? 'F' : 'I';
                if (e->op == TokenType::PERCENT) return (a == 'F' || b == 'F') ? 'F' : 'I';
                return 0;
            }
            case ExprKind::Call: {
                if (!e->kids().callee || e->kids().callee->kind != ExprKind::Ident) return 0;
                auto mit = math_whitelist().find(e->kids().callee->name);
                if (mit == math_whitelist().end()) return 0;
                if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToBool) return 'B';
                if (mit->second.kind == MathKind::ToInt) return 'I';
                if (mit->second.kind == MathKind::Integer1 || mit->second.kind == MathKind::Integer2) {
                    for (const auto& arg : e->kids().args) if (guess_expr(arg, at, depth) != 'I') return 0;
                    return 'I';
                }
                if (mit->second.kind != MathKind::Promote2 && mit->second.kind != MathKind::Numeric2) return 'F';
                if (e->kids().args.size() != 2) return 0;
                const char a = guess_expr(e->kids().args[0], at, depth), b = guess_expr(e->kids().args[1], at, depth);
                if (!a || !b) return 0;
                if (negative_constant_power(e)) return 'F';
                long long exponent = 0;
                if (e->kids().callee->name == "__pow" && a == 'I' && b == 'I' &&
                    !int_constant_value(e->kids().args[1], exponent)) return 0;
                return (a == 'F' || b == 'F') ? 'F' : 'I';
            }
            default: return 0;
        }
    }

    std::string unique_name(int line) {
        std::string nm = std::string(kLoopFnPrefix) + std::to_string(line);
        int seq = 1;
        while (fn_names_.count(nm) || mention_index_.count(nm) || fn_touched_.count(nm))
            nm = std::string(kLoopFnPrefix) + std::to_string(line) + "_" + std::to_string(++seq);
        fn_names_.insert(nm);
        return nm;
    }

    static ExprPtr first_assigned_literal(const Stmt& loop, const std::string& name) {
        for (const auto& st : loop.body) {
            if (!st || st->kind != StmtKind::VarDecl || !st->expr || st->expr->kind != ExprKind::Assign ||
                !st->expr->kids().target || st->expr->kids().target->kind != ExprKind::Ident || st->expr->kids().target->name != name)
                continue;
            const ExprPtr& v = st->expr->kids().value;
            return (v && (v->kind == ExprKind::Int || v->kind == ExprKind::Float)) ? v : nullptr;
        }
        return nullptr;
    }

    static bool runs_at_least_once(const Stmt& loop) {
        if (loop.kind != StmtKind::For || !loop.aux().iterable || loop.aux().iterable->kids().args.size() != 1) return false;
        const ExprPtr& bound = loop.aux().iterable->kids().args[0];
        return bound && bound->kind == ExprKind::Int && bound->int_val >= 1;
    }

    bool keep(const StmtPtr& loop, const std::string& why) {
        LoopOutlineNote note;
        note.line = loop->tok.line;
        note.detail = why;
        note.original = loop;
        mod_.loop_notes.push_back(std::move(note));
        return false;
    }

    bool plan(size_t k, std::vector<StmtPtr>& emitted) {
        const StmtPtr loop = body_[k];
        LoopFacts facts;
        facts.user_fns = &cand_;
        facts.run(loop);
        if (!facts.bad.empty()) return keep(loop, facts.bad);
        for (const auto& a : facts.arr_written)
            if (facts.arr_read.count(a))
                return keep(loop, "reads and writes the array '" + user_visible_name(a) +
                                  "' in the same loop (after a native error it could not be re-run safely)");

        std::vector<std::string> params, live;
        std::vector<bool> scalar_arg;
        RenameMap rename;
        std::unordered_map<std::string, char> seeds;
        std::unordered_set<std::string> param_set;
        for (const std::string& name : facts.order) {
            const std::string shown = user_visible_name(name);
            if (fn_names_.count(name)) return keep(loop, "uses the function '" + shown + "' as a value");
            const bool is_array = facts.indexed.count(name) != 0;
            const bool assigned = facts.assigned.count(name) != 0;
            if (is_array && assigned) return keep(loop, "uses '" + shown + "' both as an array and as a number");
            const char fk = facts.first.at(name);
            const bool needs_init = fk == 'R' || facts.read_unsafe.count(name) != 0;
            const bool outside = used_outside(name, k);
            bool as_param = false;
            if (is_array) {
                as_param = true;
            } else if (!outside) {
                if (needs_init) return keep(loop, "reads '" + shown + "' before it is set");
            } else if (!assigned) {
                as_param = true;
            } else if (!dead_after(name, k)) {
                as_param = true;
                if (fk == 'A' && runs_at_least_once(*loop) && !facts.exits_early) {
                    const ExprPtr seed = first_assigned_literal(*loop, name);
                    if (seed) { as_param = false; seeds[name] = seed->kind == ExprKind::Int ? 'I' : 'F'; }
                }
                live.push_back(name);
            } else {
                as_param = needs_init;
            }
            if (as_param && !defined_before(name, k))
                return keep(loop, "uses '" + shown + "', which is not set by a plain assignment before the loop");
            if (as_param) { params.push_back(name); param_set.insert(name); scalar_arg.push_back(!is_array); }
            else if (outside) {
                std::string fresh = name + "__L" + std::to_string(loop->tok.line);
                while (mention_index_.count(fresh) || fn_names_.count(fresh) || fn_touched_.count(fresh) ||
                       facts.first.count(fresh))
                    fresh += "_";
                rename[name] = fresh;
            }
        }
        if (live.size() > kMaxLiveOutputs) {
            std::string names;
            for (const auto& n : live) names += (names.empty() ? "" : ", ") + user_visible_name(n);
            return keep(loop, "updates " + std::to_string(live.size()) + " variables that are used after the loop (" +
                              names + "); at most " + std::to_string(kMaxLiveOutputs) +
                              " are supported (each costs one more native run of the loop)");
        }
        if (params.size() > kMaxNativeParams)
            return keep(loop, "needs more than " + std::to_string(kMaxNativeParams) + " variables");

        const Token tok = loop->tok;
        const size_t outputs = live.empty() ? 1 : live.size();
        std::vector<StmtPtr> fn_stmts;
        std::vector<std::string> fn_list;
        auto release_names = [&]() { for (const auto& n : fn_list) fn_names_.erase(n); };
        for (size_t oi = 0; oi < outputs; oi++) {
            const std::string ret_name = live.empty() ? std::string() : live[oi];
            auto fn = make_stmt(StmtKind::FuncDecl, tok);
            fn->aux_mut().func_name = unique_name(tok.line);
            fn_list.push_back(fn->aux().func_name);
            fn->aux_mut().params = params;
            for (const auto& sd : seeds) {
                if (sd.first != ret_name) continue;
                auto target = make_expr(ExprKind::Ident, tok);
                auto rit = rename.find(sd.first);
                target->name = rit != rename.end() ? rit->second : sd.first;
                auto lit = make_expr(sd.second == 'I' ? ExprKind::Int : ExprKind::Float, tok);
                lit->int_val = 0;
                lit->float_val = 0.0;
                auto assign = make_expr(ExprKind::Assign, tok);
                assign->kids_mut().target = target;
                assign->kids_mut().value = lit;
                assign->depth = 3;
                auto seed_stmt = make_stmt(StmtKind::VarDecl, tok);
                seed_stmt->expr = assign;
                fn->body.push_back(seed_stmt);
            }
            fn->body.push_back((rename.empty() && outputs == 1) ? loop : clone_stmt(loop, rename));
            auto ret = make_stmt(StmtKind::Return, tok);
            if (!live.empty()) {
                auto id = make_expr(ExprKind::Ident, tok);
                auto rit = rename.find(ret_name);
                id->name = rit != rename.end() ? rit->second : ret_name;
                ret->ret_value = id;
            } else {
                auto zero = make_expr(ExprKind::Int, tok);
                zero->int_val = 0;
                ret->ret_value = zero;
            }
            fn->body.push_back(ret);

            FnInfo info;
            info.decl = fn.get();
            info.param_names = params;
            info.user_param_count = params.size();
            std::unordered_set<std::string> pset(params.begin(), params.end());
            find_array_params_stmts(fn->body, pset, info.array_params);
            EligibilityScanner scanner(cand_);
            if (!scanner.scan(info)) {
                release_names();
                return keep(loop, scanner.why());
            }
            fn_stmts.push_back(fn);
        }

        std::string hint;
        for (size_t i = 0; i < params.size(); i++) {
            const char c = scalar_arg[i] ? guess_type(params[i], k, 0) : 'A';
            if (!c) { hint.clear(); break; }
            hint += c;
        }

        auto make_call = [&](const std::string& fname) {
            auto callee = make_expr(ExprKind::Ident, tok);
            callee->name = fname;
            auto call = make_expr(ExprKind::Call, tok);
            call->kids_mut().callee = callee;
            call->depth = 2;
            for (const auto& p : params) {
                auto arg = make_expr(ExprKind::Ident, tok);
                arg->name = p;
                call->kids_mut().args.push_back(arg);
            }
            return call;
        };
        auto make_assign = [&](const std::string& target_name, const ExprPtr& value) {
            auto target = make_expr(ExprKind::Ident, tok);
            target->name = target_name;
            auto assign = make_expr(ExprKind::Assign, tok);
            assign->kids_mut().target = target;
            assign->kids_mut().value = value;
            assign->depth = 3;
            auto st = make_stmt(StmtKind::VarDecl, tok);
            st->expr = assign;
            return st;
        };
        std::vector<StmtPtr> call_stmts;
        if (live.empty()) {
            auto st = make_stmt(StmtKind::ExprStmt, tok);
            st->expr = make_call(fn_list[0]);
            call_stmts.push_back(st);
        } else if (live.size() == 1) {
            call_stmts.push_back(make_assign(live[0], make_call(fn_list[0])));
        } else {
            std::vector<std::string> temps;
            for (size_t oi = 0; oi < live.size(); oi++) {
                std::string tmp = "__lv_" + std::to_string(tok.line) + "_" + std::to_string(oi);
                while (mention_index_.count(tmp) || fn_names_.count(tmp) || fn_touched_.count(tmp)) tmp += "_";
                fn_names_.insert(tmp);
                temps.push_back(tmp);
                call_stmts.push_back(make_assign(tmp, make_call(fn_list[oi])));
            }
            for (size_t oi = 0; oi < live.size(); oi++) {
                auto id = make_expr(ExprKind::Ident, tok);
                id->name = temps[oi];
                call_stmts.push_back(make_assign(live[oi], id));
            }
        }
        for (auto& f : fn_stmts) emitted.push_back(f);
        for (auto& c : call_stmts) emitted.push_back(c);

        LoopOutlineNote note;
        note.line = tok.line;
        note.outlined = true;
        note.fns = fn_list;
        if (live.empty()) {
            note.detail = "outlined; updates no variable used afterwards";
        } else {
            std::string names;
            for (const auto& n : live) names += (names.empty() ? "" : ", ") + user_visible_name(n);
            note.detail = "outlined; returns " + names + (live.size() > 1 ? " (one native run per variable)" : "");
        }
        note.scalar_arg = scalar_arg;
        note.sig_hint = hint;
        note.original = loop;
        note.call_stmts = call_stmts;
        mod_.loop_notes.push_back(std::move(note));
        return true;
    }
};

namespace {
NativeProgressFn& native_progress_slot() {
    static NativeProgressFn slot;
    return slot;
}
void native_progress_note(size_t done, size_t total, const std::string& name) {
    const NativeProgressFn& fn = native_progress_slot();
    if (fn) fn(done, total, name);
}
}

namespace {

ExprPtr lowered_ident(const NodeTok& tok, const std::string& name) {
    auto e = make_expr(ExprKind::Ident, tok);
    e->name = name;
    return e;
}

ExprPtr lowered_call(const NodeTok& tok, const char* callee, ExprPtr arg) {
    auto call = make_expr(ExprKind::Call, tok);
    call->kids_mut().callee = lowered_ident(tok, callee);
    call->depth = arg->depth + 1;
    call->kids_mut().args.push_back(std::move(arg));
    return call;
}

std::vector<StmtPtr> lower_foreach_list(const std::vector<StmtPtr>& body, bool& changed, bool& early,
                                       size_t& next_index);

StmtPtr lower_foreach_stmt(const StmtPtr& s, bool& changed, bool& early, size_t& next_index) {
    if (!s) return s;
    bool local = false;
    std::vector<StmtPtr> body = lower_foreach_list(s->body, local, early, next_index);
    StmtAux aux = s->aux();
    aux.then_body = lower_foreach_list(aux.then_body, local, early, next_index);
    aux.else_body = lower_foreach_list(aux.else_body, local, early, next_index);
    for (auto& branch : aux.elifs) branch.second = lower_foreach_list(branch.second, local, early, next_index);
    StmtPtr node = s;
    if (local) {
        node = std::make_shared<Stmt>(*s);
        node->body = std::move(body);
        node->aux_mut() = std::move(aux);
        changed = true;
    }
    if (s->kind != StmtKind::For) return node;
    const ExprPtr& iterable = s->aux().iterable;
    if (!iterable || iterable->kind != ExprKind::Ident || body_declares_function(node->body)) return node;
    if (s->aux().loop_var == iterable->name) return node;
    std::unordered_set<std::string> rebound;
    collect_plain_assigned(node->body, rebound);
    collect_for_loop_vars(node->body, rebound);
    if (rebound.count(iterable->name)) return node;
    if (loop_body_can_exit(node->body, false)) early = true;
    const NodeTok& tok = s->tok;
    const std::string index_name = "$csy_idx_" + std::to_string(next_index++);
    auto element = make_expr(ExprKind::Index, tok);
    element->kids_mut().object = lowered_ident(tok, iterable->name);
    element->kids_mut().index = lowered_ident(tok, index_name);
    element->depth = 2;
    auto assign = make_expr(ExprKind::Assign, tok);
    assign->kids_mut().target = lowered_ident(tok, s->aux().loop_var);
    assign->kids_mut().value = std::move(element);
    assign->depth = 3;
    auto load = make_stmt(StmtKind::VarDecl, tok);
    load->expr = std::move(assign);
    auto lowered = make_stmt(StmtKind::For, tok);
    lowered->aux_mut() = node->aux();
    lowered->aux_mut().loop_var = index_name;
    lowered->aux_mut().iterable = lowered_call(
        tok, "range", lowered_call(tok, kLenCall, lowered_ident(tok, iterable->name)));
    lowered->body.push_back(std::move(load));
    for (const auto& inner : node->body) lowered->body.push_back(inner);
    changed = true;
    return lowered;
}

std::vector<StmtPtr> lower_foreach_list(const std::vector<StmtPtr>& body, bool& changed, bool& early,
                                       size_t& next_index) {
    std::vector<StmtPtr> out;
    out.reserve(body.size());
    for (const auto& s : body) out.push_back(lower_foreach_stmt(s, changed, early, next_index));
    return out;
}

StmtPtr lower_vector_foreach(const StmtPtr& decl, bool& early) {
    bool changed = false;
    size_t next_index = 0;
    std::vector<StmtPtr> body = lower_foreach_list(decl->body, changed, early, next_index);
    if (!changed) return decl;
    auto lowered = std::make_shared<Stmt>(*decl);
    lowered->body = std::move(body);
    return lowered;
}

}

NativeReport try_native_compile_impl(const Module& mod, IRModule& ir, NativeMode mode, bool embed_library) {
    NativeReport report;
    if (std::getenv("CSY_NO_NATIVE_JIT") && mode != NativeMode::Aot) {
        dbg("CSY_NO_NATIVE_JIT set, skipping entirely");
        report.status = "native fast path disabled (CSY_NO_NATIVE_JIT is set)";
        return report;
    }

    const double analysis_started = profile_now_ms();
    InstMap fns;
    std::vector<std::string> decl_order;
    std::vector<StmtPtr> lowered_decls;
    std::unordered_set<std::string> early_exit_fns;
    for (const auto& s : mod.body) {
        if (s->kind != StmtKind::FuncDecl) continue;
        if (s->aux().func_name.empty()) continue;
        if (s->aux().func_name[0] == '$') { report.interpreted_only++; continue; }
        bool early_exit_loop = false;
        lowered_decls.push_back(lower_vector_foreach(s, early_exit_loop));
        if (early_exit_loop) early_exit_fns.insert(s->aux().func_name);
        const StmtPtr& lowered = lowered_decls.back();
        FnInfo info;
        info.decl = lowered.get();
        info.has_foreach = lowered != s;
        info.param_names = s->aux().params;
        info.user_param_count = s->aux().params.size();
        std::unordered_set<std::string> params(s->aux().params.begin(), s->aux().params.end());
        find_array_params_stmts(lowered->body, params, info.array_params);
        find_opaque_params_stmts(lowered->body, params, info.opaque_params);
        for (const Expr* e : find_truth_context(info.decl))
            if (e->kind == ExprKind::Ident && params.count(e->name)) info.truth_params.insert(e->name);
        all_stmt_exprs(lowered->body, [&](const ExprPtr& root) {
            const auto value = root && root->kind == ExprKind::Assign ? root->kids().value : root;
            if (value && value->kind == ExprKind::Ident && info.opaque_params.count(value->name))
                info.array_params.insert(value->name);
            return true;
        });
        for (const auto& name : info.array_params) info.opaque_params.erase(name);
        fns.emplace(s->aux().func_name, std::move(info));
        decl_order.push_back(s->aux().func_name);
    }
    // Forwarding a parameter to a vector helper establishes its storage role,
    // even if this wrapper never indexes the parameter itself.
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [name, fn] : fns) {
            all_stmt_exprs(fn.decl->body, [&](const ExprPtr& root) {
                return expr_tree_all(root, [&](const ExprPtr& e) {
                    if (e->kind != ExprKind::Call || !e->kids().callee || e->kids().callee->kind != ExprKind::Ident)
                        return true;
                    auto callee = fns.find(e->kids().callee->name);
                    if (callee == fns.end() || e->kids().args.size() != callee->second.param_names.size()) return true;
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        const auto& arg = e->kids().args[i];
                        if (arg->kind != ExprKind::Ident ||
                            std::find(fn.param_names.begin(), fn.param_names.end(), arg->name) == fn.param_names.end()) continue;
                        const auto& formal = callee->second.param_names[i];
                        if (callee->second.array_params.count(formal)) {
                            if (fn.array_params.insert(arg->name).second) {
                                fn.forwarded_array_params.insert(arg->name);
                                changed = true;
                            }
                            fn.opaque_params.erase(arg->name);
                        } else if (callee->second.opaque_params.count(formal) && !fn.array_params.count(arg->name)) {
                            changed |= fn.opaque_params.insert(arg->name).second;
                        }
                    }
                    return true;
                });
            });
        }
    }
    for (const auto& s : mod.body)
        if (s && (s->kind == StmtKind::For || s->kind == StmtKind::While)) report.top_level_loops++;
    for (const auto& note : mod.loop_notes) {
        if (note.outlined) continue;
        NativeFunctionReport kept;
        kept.line = note.line;
        kept.detail = note.detail;
        report.kept_loops.push_back(std::move(kept));
    }
    std::vector<StmtPtr> analysis_storage;
    const std::vector<StmtPtr>* analysis_body = &mod.body;
    {
        bool any_outlined = false;
        for (const auto& note : mod.loop_notes) if (note.outlined) { any_outlined = true; break; }
        if (any_outlined) {
            std::unordered_map<const Stmt*, StmtPtr> original_of;
            std::unordered_set<const Stmt*> dropped;
            for (const auto& note : mod.loop_notes) {
                if (!note.outlined || !note.original || note.call_stmts.empty()) continue;
                original_of[note.call_stmts[0].get()] = note.original;
                for (size_t ci = 1; ci < note.call_stmts.size(); ci++) dropped.insert(note.call_stmts[ci].get());
            }
            for (const auto& st : mod.body) {
                if (dropped.count(st.get())) continue;
                auto it = original_of.find(st.get());
                analysis_storage.push_back(it != original_of.end() ? it->second : st);
            }
            analysis_body = &analysis_storage;
        }
    }
    std::unordered_set<std::string> module_globals, proof_globals;
    collect_module_global_names(mod.body, module_globals);
    collect_module_global_names(*analysis_body, proof_globals);
    const std::unordered_set<std::string> numeric_globals = numeric_module_globals(*analysis_body, proof_globals);
    std::unordered_map<std::string, int> fn_line;
    for (const auto& s : mod.body)
        if (s && s->kind == StmtKind::FuncDecl && !s->aux().func_name.empty())
            fn_line.emplace(s->aux().func_name, s->tok.line);
    if (fns.empty()) {
        report.status = "no top-level functions";
        return report;
    }

    EligibilityScanner scanner(fns);
    size_t scanned = 0;
    for (auto& [name, fn] : fns) {
        native_progress_note(++scanned, fns.size(), name);
        if (fn.param_names.size() > kMaxNativeParams) {
            fn.why_syntax = "has more than " + std::to_string(kMaxNativeParams) + " parameters";
        } else if (!scanner.scan(fn)) {
            fn.why_syntax = scanner.why();
        } else if (const std::string global_write = unsafe_module_write_reason(fn.decl, module_globals); !global_write.empty()) {
            fn.why_syntax = global_write;
        } else if (const std::string unsafe = unsafe_read_reason(fn.decl, fn.param_names,
                                                                  module_globals, numeric_globals,
                                                                  fn.direct_global_reads); !unsafe.empty()) {
            fn.why_syntax = unsafe;
        } else {
            fn.global_params.assign(fn.direct_global_reads.begin(), fn.direct_global_reads.end());
            std::sort(fn.global_params.begin(), fn.global_params.end());
            fn.syntax_ok = true;
        }
    }
    native_progress_note(fns.size(), fns.size(), std::string());
    std::unordered_set<std::string> eligible;
    for (auto& [name, fn] : fns) if (fn.syntax_ok) eligible.insert(name);
    bool eligibility_changed = true;
    while (eligibility_changed) {
        eligibility_changed = false;
        for (const auto& name : eligible) {
            FnInfo& fn = fns.at(name);
            std::unordered_set<std::string> reads = fn.direct_global_reads;
            for (const auto& dep : fn.calls_candidates) {
                if (!eligible.count(dep)) continue;
                const auto& callee = fns.at(dep);
                if (callee.grows_vectors && !fn.grows_vectors) {
                    fn.grows_vectors = true;
                    eligibility_changed = true;
                }
                const auto& dep_reads = callee.global_params;
                reads.insert(dep_reads.begin(), dep_reads.end());
            }
            std::vector<std::string> sorted(reads.begin(), reads.end());
            std::sort(sorted.begin(), sorted.end());
            if (sorted != fn.global_params) { fn.global_params = std::move(sorted); eligibility_changed = true; }
        }
        for (auto it = eligible.begin(); it != eligible.end();) {
            FnInfo& fn = fns.at(*it);
            if (fn.has_foreach && fn.grows_vectors) {
                fn.why_syntax = "iterates over a collection and may grow a vector through an alias";
                it = eligible.erase(it);
                eligibility_changed = true;
                continue;
            }
            if (fn.user_param_count + fn.global_params.size() > kMaxNativeParams) {
                fn.why_syntax = "needs more than " + std::to_string(kMaxNativeParams) +
                                " native parameters after passing module globals";
                it = eligible.erase(it);
                eligibility_changed = true;
                continue;
            }
            std::string bad_dep;
            for (const auto& dep : fn.calls_candidates) if (!eligible.count(dep)) { bad_dep = dep; break; }
            if (!bad_dep.empty()) {
                fn.why_syntax = "calls '" + bad_dep + "', which cannot be compiled natively" +
                                (fns.at(bad_dep).why_syntax.empty() ? "" : " (" + fns.at(bad_dep).why_syntax + ")");
                dbg("'" + *it + "' disqualified: calls a function that isn't itself eligible");
                it = eligible.erase(it);
                eligibility_changed = true;
            } else {
                ++it;
            }
        }
    }
    for (const auto& name : eligible)
        for (const auto& global : fns.at(name).global_params)
            fns.at(name).param_names.push_back(global);
    for (const auto& name : decl_order) {
        if (!fns.at(name).syntax_ok) {
            dbg("'" + name + "' not eligible for native compilation: " + fns.at(name).why_syntax);
        }
    }
    auto fill_report = [&](const std::unordered_map<std::string, std::string>& compiled_detail,
                           const std::function<std::string(const std::string&)>& variant_reason) {
        for (const auto& name : decl_order) {
            NativeFunctionReport fr;
            fr.name = name;
            fr.line = fn_line.count(name) ? fn_line.at(name) : 0;
            auto cd = compiled_detail.find(name);
            if (cd != compiled_detail.end()) { fr.native = true; fr.detail = cd->second; }
            else if (!fns.at(name).syntax_ok || !eligible.count(name)) fr.detail = fns.at(name).why_syntax;
            else fr.detail = variant_reason(name);
            if (fr.detail.empty() && !fr.native) fr.detail = "not compiled";
            report.functions.push_back(std::move(fr));
        }
    };
    if (eligible.empty()) {
        dbg("no functions eligible for native compilation");
        fill_report({}, [](const std::string&) { return std::string(); });
        report.status = "no function is eligible for native compilation";
        return report;
    }
    // Calls used as statements can carry all of a loop's mutations. Such loops
    // need tagged views too; the copying read-only variants cannot apply writes.
    for (const auto& name : eligible) {
        TaggedUse use;
        std::vector<std::string> loop_vars;
        tagged_scan_stmts(fns.at(name), loop_vars, 0, fns.at(name).decl->body, use);
        fns.at(name).writes_vectors = use.writes;
        all_stmt_exprs(fns.at(name).decl->body, [&](const ExprPtr& root) {
            return expr_tree_all(root, [&](const ExprPtr& e) {
                if (e->kind == ExprKind::VectorLiteral || is_f64_allocation_call(e))
                    fns.at(name).allocates_vectors = true;
                if (is_native_output(e)) fns.at(name).buffers_output = true;
                return true;
            });
        });
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto& name : eligible) {
            auto& fn = fns.at(name);
            for (const auto& callee : fn.calls_candidates) {
                if (!fn.writes_vectors && fns.at(callee).writes_vectors) {
                    fn.writes_vectors = true; changed = true;
                }
                if (!fn.allocates_vectors && fns.at(callee).allocates_vectors) {
                    fn.allocates_vectors = true; changed = true;
                }
                if (!fn.buffers_output && fns.at(callee).buffers_output) {
                    fn.buffers_output = true; changed = true;
                }
            }
        }
    }
    InstMap bases;
    for (const auto& name : eligible) { bases.emplace(name, fns.at(name)); bases.at(name).eligible = true; }
    for (auto& f : ir.functions) {
        auto bit = bases.find(f.name);
        f.vector_sparse = bit != bases.end() &&
                          (early_exit_fns.count(f.name) || tagged_vector_blocker(f.name, bit->second).empty());
    }

    InstMap insts;
    std::vector<std::string> creation_order;
    TypeInferer inferer(insts, bases, creation_order);
    std::unordered_set<std::string> root_keys;
    auto root_signature = [&](const FnInfo& base, unsigned scalar_mask, unsigned array_mask, bool tagged) {
        std::string sig;
        size_t scalar_bit = 0, array_bit = 0;
        for (const auto& p : base.param_names) {
            if (base.array_params.count(p)) sig += ((array_mask >> array_bit++) & 1u) ? (tagged ? 'j' : 'J') : (tagged ? 'a' : 'A');
            else if (base.opaque_params.count(p)) sig += 'O';
            else sig += ((scalar_mask >> scalar_bit++) & 1u) ? 'F' : 'I';
        }
        return sig;
    };
    auto root_signatures = [&](const std::string& root_name, const FnInfo& base, unsigned scalar_mask) {
        size_t arrays = 0;
        for (const auto& p : base.param_names) if (base.array_params.count(p)) arrays++;
        std::vector<unsigned> masks;
        if (arrays <= 3) {
            for (unsigned m = 0; m < (1u << arrays); m++) masks.push_back(m);
        } else {
            masks.push_back(0);
            masks.push_back((1u << arrays) - 1);
        }
        std::vector<std::string> signatures;
        for (unsigned mask : masks) signatures.push_back(root_signature(base, scalar_mask, mask, false));
        if (tagged_vector_blocker(root_name, base).empty())
            for (unsigned mask : masks) signatures.push_back(root_signature(base, scalar_mask, mask, true));
        // Nonnumeric-element variants always use tagged views, including full scans.
        if (arrays && root_name.compare(0, 7, "__loop_") != 0) {
            const auto numeric = root_signature(base, scalar_mask, (1u << arrays) - 1, true);
            if (arrays <= 2) {
                for (unsigned mask = 0; mask < (1u << (2 * arrays)); ++mask) {
                    auto sig = numeric; size_t bit = 0; bool typed = false;
                    for (auto& c : sig) if (c == 'j') {
                        c = "jabv"[(mask >> (2 * bit++)) & 3]; typed |= c == 'b' || c == 'v';
                    }
                    if (typed) signatures.push_back(sig);
                }
            } else {
                for (char kind : {'b', 'v'}) {
                    auto sig = numeric; for (auto& c : sig) if (c == 'j') c = kind;
                    signatures.push_back(sig);
                }
            }
        }
        return signatures;
    };
    for (const auto& name : decl_order) {
        if (!bases.count(name)) continue;
        for (const auto& sig : root_signatures(name, bases.at(name), 0)) {
            const std::string key = inferer.ensure(name, sig);
            if (!key.empty()) root_keys.insert(key);
        }
    }
    for (const auto& name : decl_order) {
        if (!bases.count(name)) continue;
        const FnInfo& base = bases.at(name);
        size_t scalar_params = 0;
        for (const auto& p : base.param_names)
            if (!base.array_params.count(p) && !base.opaque_params.count(p)) scalar_params++;
        if (scalar_params == 0) continue;
        std::vector<unsigned> masks;
        if (scalar_params <= 3) { for (unsigned m = 1; m < (1u << scalar_params); m++) masks.push_back(m); }
        else masks.push_back((1u << scalar_params) - 1);
        for (unsigned m : masks) {
            if (insts.size() >= kMaxInstances / 2) break;
            for (const auto& sig : root_signatures(name, base, m)) {
                if (insts.size() >= kMaxInstances / 2) break;
                const std::string key = inferer.ensure(name, sig);
                if (!key.empty()) root_keys.insert(key);
            }
        }
    }
    for (const auto& name : decl_order) {
        if (!bases.count(name)) continue;
        const FnInfo& base = bases.at(name);
        for (const auto& sig : root_signatures(name, base, 0)) {
            std::vector<size_t> scalars;
            for (size_t i = 0; i < sig.size(); i++) if (sig[i] == 'I') scalars.push_back(i);
            size_t count = 1;
            for (size_t i = 0; i < scalars.size() && scalars.size() <= 3; i++) count *= 3;
            if (scalars.size() > 3) count = 2;
            for (size_t code = 1; code < count && insts.size() < kMaxInstances / 2; code++) {
                std::string variant = sig;
                size_t digits = code;
                for (size_t i : scalars) {
                    variant[i] = scalars.size() > 3 ? 'B' : "IBF"[digits % 3];
                    digits /= 3;
                }
                if (variant.find('B') == std::string::npos) continue;
                const std::string key = inferer.ensure(name, variant);
                if (!key.empty()) root_keys.insert(key);
            }
        }
    }
    for (const auto& note : mod.loop_notes) {
        if (!note.outlined || note.sig_hint.empty()) continue;
        for (const std::string& fname : note.fns) {
            auto bit = bases.find(fname);
            if (bit == bases.end() || note.sig_hint.size() != bit->second.param_names.size()) continue;
            bool shape_ok = true;
            for (size_t i = 0; i < note.sig_hint.size(); i++)
                if (bit->second.array_params.count(bit->second.param_names[i]) !=
                    ((note.sig_hint[i] == 'A' || note.sig_hint[i] == 'J') ? 1u : 0u)) shape_ok = false;
            if (!shape_ok || insts.size() >= kMaxInstances / 2) continue;
            const std::string key = inferer.ensure(fname, note.sig_hint);
            if (!key.empty()) root_keys.insert(key);
        }
    }
    // Refine one nested argument at a time. Also cover two same-shaped
    // matrices without multiplying all existing scalar/vector signatures.
    for (const auto& name : decl_order) {
        if (!bases.count(name) || insts.size() >= 3 * kMaxInstances / 4) continue;
        for (const auto& sig : root_signatures(name, bases.at(name), 0)) {
            const size_t first = sig.find('v');
            if (first == std::string::npos) continue;
            auto add_shape = [&](const std::string& shaped) {
                if (insts.size() >= 3 * kMaxInstances / 4) return;
                const std::string key = inferer.ensure(name, shaped);
                if (!key.empty()) root_keys.insert(key);
            };
            for (const char* hint = native_nested_signatures + 1; *hint; ++hint) {
                for (size_t i = first; i < sig.size(); ++i) if (sig[i] == 'v') {
                    auto shaped = sig;
                    shaped[i] = *hint;
                    add_shape(shaped);
                }
                if (sig.find('v', first + 1) != std::string::npos) {
                    auto shaped = sig;
                    std::replace(shaped.begin(), shaped.end(), 'v', *hint);
                    add_shape(shaped);
                }
            }
        }
    }
    // A parameter that only feeds a truth test can use the runtime's Value
    // representation. Preserve the existing scalar and indexed variants.
    if (mode != NativeMode::Aot) {
        for (const auto& name : decl_order) {
            if (!bases.count(name) || insts.size() >= 3 * kMaxInstances / 4) continue;
            const auto& base = bases.at(name);
            if (base.truth_params.empty()) continue;
            for (auto sig : root_signatures(name, base, 0)) {
                bool changed = false;
                for (size_t i = 0; i < sig.size(); ++i) {
                    if (sig[i] == 'I' && base.truth_params.count(base.param_names[i])) {
                        sig[i] = 'O';
                        changed = true;
                    }
                }
                if (changed && insts.size() < 3 * kMaxInstances / 4) {
                    const std::string key = inferer.ensure(name, sig);
                    if (!key.empty()) root_keys.insert(key);
                }
            }
        }
    }
    if (mode != NativeMode::Aot) {
        // Keep native compilation bounded when adding polymorphic root variants.
        for (const auto& name : decl_order) {
            if (!bases.count(name) || insts.size() >= 3 * kMaxInstances / 4) continue;
            const auto& base = bases.at(name);
            if (base.user_param_count == 0 || base.user_param_count > 3 ||
                name.compare(0, 7, "__loop_") == 0) continue;
            const auto seed = root_signature(base, 0, (1u << base.user_param_count) - 1, true);
            const auto add_string_root = [&](const std::string& signature) {
                if (insts.size() >= 3 * kMaxInstances / 4) return;
                const auto key = inferer.ensure(name, signature);
                if (!key.empty()) root_keys.insert(key);
            };
            for (unsigned mask = 0; mask < (1u << base.user_param_count) && insts.size() < 3 * kMaxInstances / 4; ++mask) {
                auto signature = seed;
                for (size_t i = 0; i < base.user_param_count; ++i)
                    if (mask & (1u << i)) signature[i] = 'S';
                if (mask) add_string_root(signature);
                for (size_t i = 0; i < base.user_param_count; ++i) if (signature[i] == 'j') {
                    auto vector_signature = signature;
                    vector_signature[i] = 's';
                    add_string_root(vector_signature);
                }
            }
        }
    }
    if (mode != NativeMode::Aot) {
        for (const auto& name : decl_order) {
            if (!bases.count(name) || insts.size() >= 7 * kMaxInstances / 8) continue;
            const auto& base = bases.at(name);
            if (!base.user_param_count || base.user_param_count > 3 || name.compare(0, 7, "__loop_") == 0) continue;
            auto candidates = base.array_params;
            candidates.insert(base.opaque_params.begin(), base.opaque_params.end());
            candidates.insert(base.truth_params.begin(), base.truth_params.end());
            all_stmt_exprs(base.decl->body, [&](const ExprPtr& root) {
                return expr_tree_all(root, [&](const ExprPtr& e) {
                    if (e->kind == ExprKind::Call && e->kids().callee->name == kHasCall &&
                        !e->kids().args.empty() && e->kids().args[0]->kind == ExprKind::Ident)
                        candidates.insert(e->kids().args[0]->name);
                    return true;
                });
            });
            const auto seed = root_signature(base, 0, (1u << base.user_param_count) - 1, true);
            for (size_t pos = 0; pos < base.user_param_count; ++pos) {
                if (!candidates.count(base.param_names[pos])) continue;
                for (const char kind : std::string_view(native_dict_signatures)) {
                    auto sig = seed;
                    sig[pos] = kind;
                    for (unsigned mask = 0; mask < (1u << base.user_param_count) && insts.size() < 7 * kMaxInstances / 8; ++mask) {
                        auto root_sig = sig;
                        for (size_t i = 0; i < base.user_param_count; ++i)
                            if (i != pos && (mask & (1u << i)) && root_sig[i] == 'I') root_sig[i] = 'S';
                        const auto key = inferer.ensure(name, root_sig);
                        if (!key.empty()) root_keys.insert(key);
                    }
                }
            }
        }
    }
    inferer.run();
    if (inferer.overflowed()) dbg("native variant limit reached; some call chains stay interpreted");

    for (auto& [key, fn] : insts) {
        fn.uses_dicts = dict_mask(fn.sig) || is_dict_type(fn.return_type);
        fn.uses_strings = string_mask(fn.sig) || fn.return_type == NType::String || fn.return_type == NType::StringArray;
        all_stmt_exprs(fn.decl->body, [&](const ExprPtr& root) {
            return expr_tree_all(root, [&](const ExprPtr& e) {
                if (e->kind == ExprKind::DictLiteral || is_dict_type(infer_expr_type(insts, fn, e)))
                    fn.uses_dicts = true;
                if (e->kind == ExprKind::String || infer_expr_type(insts, fn, e) == NType::String ||
                    infer_expr_type(insts, fn, e) == NType::StringArray)
                    fn.uses_strings = true;
                return true;
            });
        });
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [key, fn] : insts) {
            if (fn.uses_strings && fn.uses_dicts) continue;
            bool found = true;
            for (const auto& callee : callee_instances(insts, fn, found)) {
                if (!fn.uses_strings && insts.at(callee).uses_strings) fn.uses_strings = changed = true;
                if (!fn.uses_dicts && insts.at(callee).uses_dicts) fn.uses_dicts = changed = true;
            }
        }
    }

    for (auto& [key, fn] : insts) {
        std::string why;
        if (mode == NativeMode::Aot && (fn.uses_strings || fn.uses_dicts)) why = "collection helpers require the VM runtime";
        else if (mode == NativeMode::Aot && !fn.packed_locals.empty()) why = "new f64_array values require the VM runtime";
        else if (fn.return_type != NType::None && !always_returns(fn.decl->body)) why = "does not return on every control path";
        else if (!instance_expressions_ok(insts, fn, why)) {}
        if (why.empty() && fn.sig.find_first_of(native_tagged_signatures) != std::string::npos && fn.sig.find_first_of(native_tagged_signatures + 2) == std::string::npos) why = tagged_vector_blocker(fn.base_name, fn);
        if (!why.empty()) { fn.valid = false; fn.why_invalid = why; }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [key, fn] : insts) {
            if (!fn.valid) continue;
            bool all_found = true;
            const auto callees = callee_instances(insts, fn, all_found);
            bool ok = all_found;
            for (const auto& c : callees) if (!insts.at(c).valid) ok = false;
            if (!ok) { fn.valid = false; fn.why_invalid = "calls a variant that cannot be compiled natively"; changed = true; }
        }
    }
    if (debug_on()) {
        for (const auto& key : creation_order) {
            const FnInfo& fn = insts.at(key);
            if (!fn.valid) dbg("'" + fn.base_name + "' variant (" + fn.sig + ") stays interpreted: " + fn.why_invalid);
        }
    }

    std::unordered_set<std::string> reachable;
    std::vector<std::string> stack;
    for (const auto& key : creation_order)
        if (root_keys.count(key) && insts.at(key).valid) { reachable.insert(key); stack.push_back(key); }
    while (!stack.empty()) {
        const std::string key = stack.back();
        stack.pop_back();
        bool all_found = true;
        for (const auto& callee : callee_instances(insts, insts.at(key), all_found))
            if (reachable.insert(callee).second) stack.push_back(callee);
    }
    std::vector<std::string> emit_order, exported;
    int next_id = 0;
    for (const auto& key : creation_order) {
        if (!reachable.count(key)) continue;
        FnInfo& fn = insts.at(key);
        fn.id = next_id++;
        emit_order.push_back(key);
        if (fn.sig.find('M') == std::string::npos) exported.push_back(key);
    }
    std::unordered_map<std::string, std::string> compiled_detail;
    std::unordered_map<std::string, std::unordered_set<std::string>> compiled_global_reads;
    for (const auto& key : emit_order) {
        const FnInfo& fn = insts.at(key);
        if (fn.sig.find('M') != std::string::npos || fn.sig.find_first_of(native_tagged_signatures) != std::string::npos) continue;
        std::string& d = compiled_detail[fn.base_name];
        d += (d.empty() ? "variants: (" : ", (") + fn.sig + ")";
        compiled_global_reads[fn.base_name].insert(fn.global_params.begin(), fn.global_params.end());
    }
    for (const auto& [name, reads] : compiled_global_reads) {
        for (const auto& global : reads)
            compiled_detail[name] += "; reads module variable '" + user_visible_name(global) + "' (passed in)";
    }
    auto variant_reason = [&](const std::string& name) {
        for (const auto& key : creation_order) {
            const FnInfo& fn = insts.at(key);
            if (fn.base_name == name && !fn.valid && fn.sig.find_first_of(native_tagged_signatures) == std::string::npos)
                return fn.why_invalid + " [variant " + fn.sig + "]";
        }
        return std::string("no usable native variant was produced");
    };
    if (exported.empty()) {
        dbg("no function remained eligible after type inference and validation");
        fill_report({}, variant_reason);
        report.status = "no function remained eligible after type inference";
        return report;
    }

    std::unordered_map<std::string, int> fallback_indices;
    for (size_t i = 0; i < ir.functions.size(); i++)
        if (ir.functions[i].name.compare(0, 14, "$csy_fallback_") == 0)
            fallback_indices[ir.functions[i].name] = static_cast<int>(i);
    const double c_emit_started = profile_now_ms();
    native_profile().analysis_ms = c_emit_started - analysis_started;
    CCodeGen c_full_gen(insts, fallback_indices, true);
    const std::string c_source = c_full_gen.generate(emit_order, exported);
    std::vector<NativeSite> site_rows_use = c_full_gen.site_rows();
    std::string c_library_use = CCodeGen(insts, fallback_indices, false).generate(emit_order, exported);
    native_profile().c_emit_ms = profile_now_ms() - c_emit_started;
    native_profile().c_bytes = c_source.size();
    native_profile().variants = emit_order.size();
    report.variants = emit_order.size();
    dbg("compiled " + std::to_string(emit_order.size()) + " native variant(s) of " +
        std::to_string(eligible.size()) + " function(s) to C");


    ir.native_x64.clear();
    bool x64_ok = false;
    bool x64_forced = false;
    bool x64_partial = false;
    std::unordered_set<std::string> own_keys;
    std::unordered_set<std::string> x64_keys;
    std::unordered_map<std::string, std::string> x64_dropped;
#ifdef CSY_HAVE_X64_BACKEND
    x64::Image x64_image;
    std::string x64_why;
    {
        const char* be = std::getenv("CSY_NATIVE_BACKEND");
        x64_forced = be && std::string(be) == "x64";
        if (mode != NativeMode::Aot && !(be && std::string(be) == "c")) {
            const double x64_started = profile_now_ms();
            X64CodeGen x64gen(insts, fallback_indices);
            x64_ok = x64gen.generate(emit_order, exported, x64_image, x64_why);
            native_profile().x64_ms += profile_now_ms() - x64_started;
            if (x64_ok) {
                x64_keys = x64gen.kept();
                x64_dropped = x64gen.dropped();
                x64_partial = x64_image.partial;
                if (debug_on()) {
                    for (const auto& key : emit_order) {
                        auto dr = x64_dropped.find(key);
                        if (dr != x64_dropped.end())
                            dbg("own x86-64 backend skipped '" + insts.at(key).base_name + "' variant (" + insts.at(key).sig + "): " + dr->second);
                    }
                }
                if (!x64_forced) own_keys = own_backend_components(insts, emit_order, x64gen.loop_stats(), true);
                else if (x64_partial) own_keys = own_backend_components(insts, emit_order, x64gen.loop_stats(), false);
            }
            if (x64_ok) {
                ir.native_x64 = x64_serialize(x64_image);
                if (const char* dump = std::getenv("CSY_X64_DUMP")) {
                    std::ofstream(dump, std::ios::binary) << x64_image.blob;
                }
            }
            else dbg("own x86-64 backend declined: " + x64_why);
        }
    }
#endif
    const bool all_own = !own_keys.empty() && own_keys.size() == emit_order.size();
    std::string c_source_use = c_source;
    size_t c_variant_count = emit_order.size();
    if (!own_keys.empty()) {
        std::vector<std::string> names;
        for (const auto& key : emit_order) {
            if (!own_keys.count(key)) continue;
            const std::string& base = insts.at(key).base_name;
            if (std::find(names.begin(), names.end(), base) == names.end()) names.push_back(base);
            std::string& d = compiled_detail[base];
            if (d.find("own x86-64 backend") == std::string::npos)
                d += x64_forced ? "; runs on the own x86-64 backend" : "; runs on the own x86-64 backend (vectorised element-wise loop)";
        }
        std::string list;
        for (const auto& nme : names) list += (list.empty() ? "" : ", ") + nme;
        dbg("backend choice: own x86-64 backend for " + std::to_string(own_keys.size()) + (x64_forced ? " variant(s) (" : " variant(s) with proven vectorisable loops (") +
            list + "); " + (all_own ? "none left for C" : std::to_string(emit_order.size() - own_keys.size()) + " stay on C"));
        if (!all_own) {
            std::vector<std::string> order_c, exported_c;
            for (const auto& key : emit_order) if (!own_keys.count(key)) order_c.push_back(key);
            for (const auto& key : exported) if (!own_keys.count(key)) exported_c.push_back(key);
            CCodeGen c_part_gen(insts, fallback_indices, true);
            c_source_use = c_part_gen.generate(order_c, exported_c);
            site_rows_use = c_part_gen.site_rows();
            c_library_use = CCodeGen(insts, fallback_indices, false).generate(order_c, exported_c);
            c_variant_count = order_c.size();
        }
    }
    ir.native_c_source = c_source_use;
    ir.native_target = native_host_target();
    ir.native_library.clear();
    ir.native_site_rows.clear();

    if (mode == NativeMode::Aot) {
        fill_report(compiled_detail, variant_reason);
        report.status = "native AOT source generated";
        return report;
    }

    std::string why;
    auto use_x64 = [&](const std::string& reason) -> bool {
#ifdef CSY_HAVE_X64_BACKEND
        if (!x64_ok) return false;
        if (x64_partial) {
            std::unordered_map<std::string, std::string> x64_detail;
            std::unordered_map<std::string, std::unordered_set<std::string>> x64_global_reads;
            for (const auto& key : emit_order) {
                if (!x64_keys.count(key)) continue;
                const FnInfo& fn = insts.at(key);
                if (fn.sig.find('M') != std::string::npos || fn.sig.find_first_of(native_tagged_signatures) != std::string::npos) continue;
                std::string& d = x64_detail[fn.base_name];
                d += (d.empty() ? "variants: (" : ", (") + fn.sig + ")";
                x64_global_reads[fn.base_name].insert(fn.global_params.begin(), fn.global_params.end());
            }
            for (const auto& [name, reads] : x64_global_reads)
                for (const auto& global : reads)
                    x64_detail[name] += "; reads module variable '" + user_visible_name(global) + "' (passed in)";
            fill_report(x64_detail, [&](const std::string& name) {
                for (const auto& key : creation_order) {
                    const FnInfo& fn = insts.at(key);
                    if (fn.base_name != name || fn.sig.find_first_of(native_tagged_signatures) != std::string::npos) continue;
                    auto why_dropped = x64_dropped.find(key);
                    if (why_dropped != x64_dropped.end()) return why_dropped->second + " [variant " + fn.sig + "]";
                }
                return variant_reason(name);
            });
        } else {
            fill_report(compiled_detail, variant_reason);
        }
        if (mode == NativeMode::Run) {
            int loaded = 0;
            std::string load_why;
            if (!x64_load(x64_image, ir, loaded, load_why)) { dbg(load_why); return false; }
            dbg("native fast path active (own x86-64 backend): " + std::to_string(loaded) + " variant(s)");
        }
        report.library_ready = true;
        std::string coverage;
        if (x64_partial) {
            size_t kept_exported = 0, all_exported = 0;
            for (const auto& key : exported) { all_exported++; if (x64_keys.count(key)) kept_exported++; }
            coverage = ", " + std::to_string(kept_exported) + " of " + std::to_string(all_exported) + " variant(s)";
        }
        report.status = std::string(mode == NativeMode::Run ? "native fast path active" : "native code built and embedded") +
                        " (own x86-64 backend" + coverage + (reason.empty() ? "" : ": " + reason) + ")";
        return true;
#else
        (void)reason;
        return false;
#endif
    };
    if (x64_forced && !x64_partial && use_x64("forced by CSY_NATIVE_BACKEND=x64")) return report;
    if (all_own && use_x64("every native function has a proven vectorisable loop")) return report;
    const double build_started = profile_now_ms();
    const std::string so_path = native_cache::build_library(c_library_use, c_variant_count, native_profile().library, why);
    native_profile().build_ms = profile_now_ms() - build_started;
    if (so_path.empty()) {
        if (use_x64(why)) return report;
        dbg(why + " - falling back to fully interpreted for all functions in this program");
        std::cerr << "[csy] note: native code is unavailable (" << why << "); running in the interpreter, which is slower\n";
        std::unordered_map<std::string, std::string> none;
        fill_report(none, [&](const std::string&) { return "compiled to C, but not built: " + why; });
        report.status = why;
        return report;
    }
    report.library_ready = true;
    if (embed_library) {
        if (native_cache::read_library_for_embedding(so_path, ir.native_library))
            ir.native_site_rows = site_rows_use;
        else dbg("could not embed the native library; object will carry the C source only");
    }
    fill_report(compiled_detail, variant_reason);
    if (mode == NativeMode::Run) {
        int loaded = 0;
        const double bind_started = profile_now_ms();
        const bool bound = bind_library(so_path, ir, loaded, why, &site_rows_use);
        native_profile().bind_ms = profile_now_ms() - bind_started;
        if (!bound) {
            dbg(why);
            report.library_ready = false;
            report.status = why;
            for (auto& f : report.functions) if (f.native) { f.native = false; f.detail = "compiled, but the library could not be loaded: " + why; }
            return report;
        }
        dbg("native fast path active: " + std::to_string(loaded) + " variant(s)");
#ifdef CSY_HAVE_X64_BACKEND
        if (!own_keys.empty()) {
            int extra = 0;
            std::string extra_why;
            if (x64_load(x64_image, ir, extra, extra_why,  true))
                dbg("native fast path: " + std::to_string(extra) + " more variant(s) from the own x86-64 backend");
            else dbg("own x86-64 backend could not supply its functions (" + extra_why + "); they run interpreted");
        }
#endif
    }
    report.status = mode == NativeMode::Run ? "native fast path active" : "native code built and embedded";
    if (!own_keys.empty()) report.status += x64_forced ? " (own x86-64 backend where it can compile)" : " (own x86-64 backend for functions with vectorisable loops)";
    return report;
}

}


namespace {

class BcCallRewriter {
public:
    explicit BcCallRewriter(const std::vector<StmtPtr>& body, bool lower_output = false)
        : lower_output_(lower_output) {
        for (const auto& s : body) collect_stmt(s);
        if (aliases_.empty()) return;
        for (const auto& s : body) rewrite_stmt(s);
    }
    BcCallRewriter(const BcCallRewriter&) = delete;
    BcCallRewriter& operator=(const BcCallRewriter&) = delete;
    ~BcCallRewriter() {
        for (auto& [stmt, expr] : saved_output_) stmt->expr = std::move(expr);
        for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) it->first->kids_mut().callee = it->second;
    }

private:
    std::unordered_set<std::string> aliases_;
    std::unordered_set<std::string> declared_;
    std::vector<std::pair<Expr*, ExprPtr>> saved_;
    std::vector<std::pair<Stmt*, ExprPtr>> saved_output_;
    bool lower_output_;

    template <class F>
    static void each_child_stmt(const StmtPtr& s, F&& f) {
        for (const auto& b : s->body) f(b);
        for (const auto& b : s->aux().then_body) f(b);
        for (const auto& el : s->aux().elifs) for (const auto& b : el.second) f(b);
        for (const auto& b : s->aux().else_body) f(b);
    }

    template <class F>
    static void each_child_expr(const ExprPtr& e, F&& f) {
        f(e->kids().left); f(e->kids().right); f(e->kids().operand); f(e->kids().target); f(e->kids().value);
        f(e->kids().callee); f(e->kids().object); f(e->kids().index);
        for (const auto& a : e->kids().args) f(a);
        for (const auto& a : e->kids().elements) f(a);
        for (const auto& kv : e->kids().dict_pairs) { f(kv.first); f(kv.second); }
    }

    void collect_stmt(const StmtPtr& s) {
        if (!s) return;
        switch (s->kind) {
            case StmtKind::Import:
                if (s->aux().import_module == "basic") aliases_.insert(s->aux().import_alias);
                else declared_.insert(s->aux().import_alias);
                break;
            case StmtKind::Connect:
                declared_.insert(s->aux().connect_alias);
                for (const auto& n : s->aux().connect_exports) declared_.insert(n);
                break;
            case StmtKind::Using: declared_.insert(s->aux().using_alias); break;
            case StmtKind::FuncDecl:
                declared_.insert(s->aux().func_name);
                for (const auto& p : s->aux().params) declared_.insert(p);
                break;
            case StmtKind::For: declared_.insert(s->aux().loop_var); break;
            case StmtKind::Try: declared_.insert(s->aux().catch_var); break;
            default: break;
        }
        collect_expr(s->expr);
        collect_expr(s->aux().using_expr);
        collect_expr(s->cond);
        collect_expr(s->aux().iterable);
        collect_expr(s->ret_value);
        for (const auto& el : s->aux().elifs) collect_expr(el.first);
        each_child_stmt(s, [this](const StmtPtr& c) { collect_stmt(c); });
    }

    void collect_expr(const ExprPtr& e) {
        if (!e) return;
        if ((e->kind == ExprKind::Assign || e->kind == ExprKind::CompoundAssign) && e->kids().target &&
            e->kids().target->kind == ExprKind::Ident) {
            declared_.insert(e->kids().target->name);
        }
        each_child_expr(e, [this](const ExprPtr& c) { collect_expr(c); });
    }

    // Native-only rewrite. Each argument preserves the order of one VM OUTPUT.
    ExprPtr lower_output_chain(const ExprPtr& expression) const {
        std::vector<ExprPtr> args;
        auto root = expression;
        while (root && root->kind == ExprKind::Binary && root->op == TokenType::GT) {
            args.push_back(root->kids().right);
            root = root->kids().left;
        }
        if (args.empty() || !root || root->kind != ExprKind::Member || root->name != "out" ||
            !root->kids().object || root->kids().object->kind != ExprKind::Ident ||
            !aliases_.count(root->kids().object->name)) return {};
        auto call = make_expr(ExprKind::Call, expression->tok);
        call->kids_mut().callee = make_expr(ExprKind::Ident, root->tok);
        call->kids_mut().callee->name = kOutputChain;
        call->kids_mut().args.assign(args.rbegin(), args.rend());
        return call;
    }

    void rewrite_stmt(const StmtPtr& s) {
        if (!s) return;
        if (lower_output_ && s->kind == StmtKind::ExprStmt) {
            if (auto output = lower_output_chain(s->expr)) {
                saved_output_.emplace_back(s.get(), s->expr);
                s->expr = std::move(output);
            }
        }
        rewrite_expr(s->expr);
        rewrite_expr(s->aux().using_expr);
        rewrite_expr(s->cond);
        rewrite_expr(s->aux().iterable);
        rewrite_expr(s->ret_value);
        for (const auto& el : s->aux().elifs) rewrite_expr(el.first);
        each_child_stmt(s, [this](const StmtPtr& c) { rewrite_stmt(c); });
    }

    void rewrite_expr(const ExprPtr& e) {
        if (!e) return;
        if (e->kind == ExprKind::Call && e->kids().callee && e->kids().callee->kind == ExprKind::Member && e->kids().callee->kids().object &&
            e->kids().callee->kids().object->kind == ExprKind::Ident && aliases_.count(e->kids().callee->kids().object->name) &&
            (math_whitelist().count(e->kids().callee->name) || e->kids().callee->name == "len" || e->kids().callee->name == "push" || e->kids().callee->name == "has" || e->kids().callee->name == "f64_array") && !declared_.count(e->kids().callee->name)) {
            ExprPtr bare = make_expr(ExprKind::Ident, e->kids().callee->tok);
            bare->name = e->kids().callee->name == "len" ? std::string(kLenCall) : e->kids().callee->name == "push" ? std::string(kPushCall) :
                         e->kids().callee->name == "has" ? std::string(kHasCall) :
                         e->kids().callee->name == "f64_array" ? std::string(kF64Call) : e->kids().callee->name;
            saved_.emplace_back(e.get(), e->kids().callee);
            e->kids_mut().callee = bare;
        }
        each_child_expr(e, [this](const ExprPtr& c) { rewrite_expr(c); });
    }
};

}

void outline_top_level_loops(Module& mod) {
    if (std::getenv("CSY_NO_NATIVE_JIT") || std::getenv("CSY_NO_LOOP_OUTLINE")) return;
    BcCallRewriter rewrite(mod.body);
    LoopOutliner(mod).run();
}

NativeReport try_native_compile(const Module& mod, IRModule& ir, NativeMode mode, bool embed_library) {
    native_profile() = NativeProfile{};
    const double started = profile_now_ms();
    BcCallRewriter rewrite(mod.body, mode != NativeMode::Aot);
    NativeReport report = try_native_compile_impl(mod, ir, mode, embed_library);
    if (std::getenv("CSY_PROFILE")) {
        const NativeProfile& p = native_profile();
        std::fprintf(stderr,
                     "[csy-profile] native total_ms=%.3f analysis_ms=%.3f c_emit_ms=%.3f x64_ms=%.3f build_ms=%.3f cc_ms=%.3f "
                     "bind_ms=%.3f cache=%s variants=%zu c_bytes=%zu\n",
                     profile_now_ms() - started, p.analysis_ms, p.c_emit_ms, p.x64_ms, p.build_ms, p.library.cc_ms, p.bind_ms,
                     p.library.cache, p.variants, p.c_bytes);
    }
    return report;
}

std::string native_host_target() {
    struct utsname u{};
    if (::uname(&u) != 0) return "unknown";
    return std::string(u.sysname) + "-" + u.machine + "-" + std::to_string(sizeof(void*) * 8);
}

static int supplement_from_embedded_x64(IRModule& ir) {
#ifdef CSY_HAVE_X64_BACKEND
    if (ir.native_x64.empty()) return 0;
    x64::Image image;
    if (!x64_parse(ir.native_x64, image)) return 0;
    int extra = 0;
    std::string why;
    if (!x64_load(image, ir, extra, why,  true)) { dbg("embedded machine code unusable (" + why + ")"); return 0; }
    if (extra > 0) dbg("native fast path: " + std::to_string(extra) + " more variant(s) from the embedded machine code");
    return extra;
#else
    (void)ir;
    return 0;
#endif
}

size_t attach_embedded_native(IRModule& ir, std::string* note) {
    auto say = [&](const std::string& m) { if (note) *note = m; dbg(m); };
    if (std::getenv("CSY_NO_NATIVE_JIT")) { say("native fast path disabled (CSY_NO_NATIVE_JIT is set)"); return 0; }
    if (ir.native_library.empty() && ir.native_c_source.empty() && ir.native_x64.empty()) { say("object carries no native code"); return 0; }
    std::string why;
    int loaded = 0;
    if (!ir.native_library.empty() && ir.native_target == native_host_target() &&
        ir.native_library.size() >= 4 && std::memcmp(ir.native_library.data(), "\x7f" "ELF", 4) == 0) {
        const std::string path = native_cache::stage_embedded_library(ir.native_library);
        if (!path.empty()) {
            if (bind_library(path, ir, loaded, why, ir.native_site_rows.empty() ? nullptr : &ir.native_site_rows) && loaded > 0) {
                loaded += supplement_from_embedded_x64(ir);
                say("native fast path active from the embedded library: " + std::to_string(loaded) + " variant(s)");
                return static_cast<size_t>(loaded);
            }
            dbg("embedded library unusable (" + why + "); trying the embedded C source");
            for (auto& f : ir.functions) f.native_variants.clear();
            loaded = 0;
        }
    }
#ifdef CSY_HAVE_X64_BACKEND
    bool partial_image = false;
    if (!ir.native_x64.empty()) {
        x64::Image image;
        std::string x64_why;
        if (!x64_parse(ir.native_x64, image)) {
            dbg("embedded machine-code image is malformed; ignoring it");
        } else if (image.partial && !ir.native_c_source.empty()) {
            partial_image = true;
        } else if (x64_load(image, ir, loaded, x64_why) && loaded > 0) {
            say("native fast path active from the embedded machine code: " + std::to_string(loaded) + " variant(s)");
            return static_cast<size_t>(loaded);
        } else {
            dbg("embedded machine code unusable (" + x64_why + ")");
            for (auto& f : ir.functions) f.native_variants.clear();
            loaded = 0;
        }
    }
#endif
    if (!ir.native_c_source.empty()) {
        native_cache::BuildProfile profile;
        const std::string so = native_cache::build_library(ir.native_c_source, 0, profile, why);
        if (!so.empty() && bind_library(so, ir, loaded, why) && loaded > 0) {
            loaded += supplement_from_embedded_x64(ir);
            say("native fast path active from the embedded C source: " + std::to_string(loaded) + " variant(s)");
            return static_cast<size_t>(loaded);
        }
        for (auto& f : ir.functions) f.native_variants.clear();
    }
#ifdef CSY_HAVE_X64_BACKEND
    if (partial_image) {
        x64::Image image;
        std::string x64_why;
        loaded = 0;
        if (x64_parse(ir.native_x64, image) && x64_load(image, ir, loaded, x64_why) && loaded > 0) {
            say("native fast path active from the embedded machine code: " + std::to_string(loaded) + " variant(s)");
            return static_cast<size_t>(loaded);
        }
        for (auto& f : ir.functions) f.native_variants.clear();
    }
#endif
    say("embedded native code could not be used" + (why.empty() ? std::string() : " (" + why + ")") + "; running interpreted");
    return 0;
}

std::string summarize_native_report(const NativeReport& r) {
    size_t native = 0;
    for (const auto& f : r.functions) if (f.native) native++;
    std::string out = "native fast path: " + std::to_string(native) + " of " + std::to_string(r.functions.size()) +
                      " function(s) compiled";
    if (!r.status.empty() && native != r.functions.size()) out += " (" + r.status + ")";
    if (native != r.functions.size() || r.top_level_loops > 0)
        out += "; run with --explain-native to see why the rest stay interpreted";
    return out;
}

void set_native_progress(NativeProgressFn fn) { native_progress_slot() = std::move(fn); }

std::string native_display_name(const std::string& n);

static std::string display_name(const std::string& n) {
    if (n.compare(0, 7, "__loop_") == 0) return "top-level loop";
    if (n.compare(0, 7, "__csy_u") == 0) {
        const size_t us = n.find('_', 7);
        if (us != std::string::npos && us + 1 < n.size()) return n.substr(us + 1);
    }
    return n;
}

std::string native_display_name(const std::string& n) { return display_name(n); }

std::string format_native_report(const NativeReport& r) {
    std::ostringstream o;
    o << "native fast-path report\n";
    size_t native = 0;
    for (const auto& f : r.functions) if (f.native) native++;
    for (const auto& f : r.functions) {
        o << "  " << (f.native ? "native      " : "interpreted ") << display_name(f.name);
        if (f.line > 0) o << " (line " << f.line << ")";
        o << ": " << f.detail << "\n";
    }
    if (r.interpreted_only > 0)
        o << "  interpreted " << r.interpreted_only << " class method(s)/closure(s): never compiled natively\n";
    for (const auto& k : r.kept_loops)
        o << "  interpreted top-level loop (line " << k.line << "): " << k.detail << "\n";
    if (r.top_level_loops > r.kept_loops.size())
        o << "  interpreted " << (r.top_level_loops - r.kept_loops.size())
          << " top-level loop(s): module-level code runs in the interpreter; "
          << "move hot loops into a function to make them eligible\n";
    o << "  " << native << " of " << r.functions.size() << " function(s) native";
    if (!r.status.empty()) o << " - " << r.status;
    o << "\n";
    return o.str();
}

}
