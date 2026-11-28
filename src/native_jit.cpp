#include "native_jit.hpp"
#include "resource.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
#include <tuple>
#include <dirent.h>
#include <ctime>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/types.h>
#include <fcntl.h>
#include <cerrno>
#include <unistd.h>
#include <sys/prctl.h>
#include <unordered_map>
#include <unordered_set>
#include <sys/utsname.h>
#include <sys/mman.h>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "hash128.hpp"
#include "x64_asm.hpp"

namespace csy {

namespace {

bool debug_on() { return std::getenv("CSY_JIT_DEBUG") != nullptr; }
void dbg(const std::string& msg) {
    if (debug_on()) fprintf(stderr, "[csy][jit-debug] %s\n", msg.c_str());
}

enum class MathKind { AlwaysFloat1, AlwaysFloat2, AlwaysFloat3, Promote2, Pred1, ToInt };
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
        {"clamp", {MathKind::AlwaysFloat3, "csy_clamp({0}, {1}, {2})"}},
        {"max",   {MathKind::Promote2, ""}},
        {"min",   {MathKind::Promote2, ""}},
        {"isnan", {MathKind::Pred1, "(isnan({0}) != 0)"}},
        {"isinf", {MathKind::Pred1, "(isinf({0}) != 0)"}},
        {"int",   {MathKind::ToInt, ""}},
    };
    return m;
}

const char* kPreamble = R"PRE(
#include <math.h>
#include <limits.h>

typedef long long (*CsyNativeFallback)(void*, int, const void*, int*);
typedef struct { double number; long long ival; double* data; long long* idata; long long length; int is_array; const void* opaque; void* context; CsyNativeFallback fallback; } CsyNativeArg;
typedef union { long long i; double f; } CsyRet;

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
static void csy_array_compound(double* data, long long length, long long index,
                               double value, int subtract, int* err, int site) {
    if (*err) return;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 3 | (site << 8); return; }
    data[index] += subtract ? -value : value;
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
static void csy_i64_array_compound(long long* data, long long length, long long index,
                                   long long value, int subtract, int* err, int site) {
    if (*err) return;
    if (index < 0) index += length;
    if (index < 0 || index >= length) { if (*err == 0) *err = 13 | (site << 8); return; }
    long long result;
    const int overflow = subtract ? __builtin_sub_overflow(data[index], value, &result)
                                 : __builtin_add_overflow(data[index], value, &result);
    if (overflow) { if (*err == 0) *err = (subtract ? 6 : 4) | (site << 8); return; }
    data[index] = result;
}

static double csy_clamp(double x, double lo, double hi) { if (x != x || lo != lo || hi != hi) return __builtin_nan(""); return fmax(lo, fmin(x, hi)); }
static double csy_sign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
static double csy_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double csy_relu(double x) { return x > 0.0 ? x : (x != x ? x : 0.0); }
static double csy_sigmoid_deriv(double y) { return y * (1.0 - y); }
static double csy_relu_deriv(double y) { return y > 0.0 ? 1.0 : 0.0; }
static double csy_tanh_deriv(double y) { return 1.0 - y * y; }
static double csy_fmax(double a, double b) { return (a != a || b != b) ? __builtin_nan("") : fmax(a, b); }
static double csy_fmin(double a, double b) { return (a != a || b != b) ? __builtin_nan("") : fmin(a, b); }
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



constexpr const char* kLenCall = "__csy_len";

bool builtin_call_name(const std::string& n) { return math_whitelist().count(n) != 0 || n == kLenCall; }

enum class NType { Int, Float, Array, I64Array, Opaque };
bool is_array_type(NType type) { return type == NType::Array || type == NType::I64Array; }

struct FnInfo {
    const Stmt* decl = nullptr;
    std::vector<std::string> param_names;
    size_t user_param_count = 0;
    std::vector<std::string> global_params;
    std::unordered_set<std::string> direct_global_reads;
    std::unordered_set<std::string> array_params;
    std::unordered_set<std::string> opaque_params;
    std::unordered_set<std::string> calls_candidates;
    bool syntax_ok = false;
    std::string why_syntax;
    bool eligible = false;

    const std::unordered_map<std::string, FnInfo>* bases = nullptr;
    std::string base_name;
    std::string sig;
    std::string key;
    int id = -1;

    std::unordered_map<std::string, NType> local_types;
    std::unordered_map<std::string, int> seen;
    NType return_type = NType::Int;
    int ret_seen = 0;
    bool has_return = false;
    bool valid = true;
    std::string why_invalid;
};
using InstMap = std::unordered_map<std::string, FnInfo>;

constexpr size_t kMaxInstances = 512;
constexpr size_t kMaxNativeParams = 16;

NType infer_expr_type(const InstMap& insts, const FnInfo& fn, const ExprPtr& e);
bool definitely_float(const InstMap& insts, const FnInfo& fn, const ExprPtr& e);

bool returns_maybe_int(const FnInfo& f) {
    return f.return_type == NType::Float && (f.ret_seen & 1) != 0;
}

thread_local const std::unordered_set<std::string>* g_bool_functions = nullptr;

bool boolish_expr(const ExprPtr& e) {
    if (!e) return false;
    if (e->kind == ExprKind::Bool) return true;
    if (e->kind == ExprKind::Call) {
        return g_bool_functions && e->kids().callee && e->kids().callee->kind == ExprKind::Ident &&
               g_bool_functions->count(e->kids().callee->name) != 0;
    }
    if (e->kind == ExprKind::Unary) return e->op == TokenType::NOT;
    if (e->kind == ExprKind::Binary) {
        return e->op == TokenType::LT || e->op == TokenType::GT || e->op == TokenType::LE ||
               e->op == TokenType::GE || e->op == TokenType::EQ || e->op == TokenType::NEQ ||
               e->op == TokenType::AND || e->op == TokenType::OR;
    }
    return false;
}

void count_return_kinds(const std::vector<StmtPtr>& body, int& boolish, int& other) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return && s->ret_value) {
            if (boolish_expr(s->ret_value)) boolish++;
            else other++;
        }
        count_return_kinds(s->body, boolish, other);
        count_return_kinds(s->aux().then_body, boolish, other);
        count_return_kinds(s->aux().else_body, boolish, other);
        for (const auto& el : s->aux().elifs) count_return_kinds(el.second, boolish, other);
    }
}

bool decl_returns_bool(const Stmt* decl) {
    if (!decl) return false;
    int boolish = 0, other = 0;
    count_return_kinds(decl->body, boolish, other);
    return boolish > 0 && other == 0;
}

struct ReturnShape {
    bool any = false;
    bool plain_other = false;
    std::vector<std::string> call_targets;
};

void collect_return_shape(const std::vector<StmtPtr>& body, const std::unordered_set<std::string>& names, ReturnShape& shape) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return && s->ret_value) {
            shape.any = true;
            const ExprPtr& r = s->ret_value;
            if (boolish_expr(r)) {
            } else if (r->kind == ExprKind::Call && r->kids().callee && r->kids().callee->kind == ExprKind::Ident &&
                       names.count(r->kids().callee->name)) {
                shape.call_targets.push_back(r->kids().callee->name);
            } else {
                shape.plain_other = true;
            }
        }
        collect_return_shape(s->body, names, shape);
        collect_return_shape(s->aux().then_body, names, shape);
        collect_return_shape(s->aux().else_body, names, shape);
        for (const auto& el : s->aux().elifs) collect_return_shape(el.second, names, shape);
    }
}

template <typename Map>
std::unordered_set<std::string> compute_bool_functions(const Map& fns) {
    std::unordered_set<std::string> names;
    for (const auto& kv : fns) names.insert(kv.first);
    std::unordered_map<std::string, ReturnShape> shapes;
    std::unordered_set<std::string> result;
    for (const auto& kv : fns) {
        if (!kv.second.decl) continue;
        ReturnShape shape;
        collect_return_shape(kv.second.decl->body, names, shape);
        if (shape.any && !shape.plain_other) {
            result.insert(kv.first);
            shapes.emplace(kv.first, std::move(shape));
        }
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = result.begin(); it != result.end();) {
            bool keep = true;
            for (const auto& target : shapes.at(*it).call_targets)
                if (!result.count(target)) { keep = false; break; }
            if (keep) ++it;
            else { it = result.erase(it); changed = true; }
        }
    }
    return result;
}

class BoolFunctionScope {
public:
    explicit BoolFunctionScope(const std::unordered_set<std::string>* set) : prev_(g_bool_functions) { g_bool_functions = set; }
    ~BoolFunctionScope() { g_bool_functions = prev_; }
private:
    const std::unordered_set<std::string>* prev_;
};

char arg_sig_char(const InstMap& insts, const FnInfo& caller, const ExprPtr& a) {
    if (infer_expr_type(insts, caller, a) == NType::Int) return 'I';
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
        if (base.array_params.count(base.param_names[i])) {
            const NType type = infer_expr_type(insts, caller, call->kids().args[i]);
            if (type == NType::I64Array) sig += 'J';
            else if (type == NType::Array) sig += 'A';
            else return false;
        } else if (base.opaque_params.count(base.param_names[i])) {
            if (call->kids().args[i]->kind != ExprKind::Ident ||
                !caller.opaque_params.count(call->kids().args[i]->name)) return false;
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
    key_out = call->kids().callee->name + "$" + sig;
    if (base_out) *base_out = call->kids().callee->name;
    if (sig_out) *sig_out = sig;
    return true;
}

NType infer_expr_type(const InstMap& insts, const FnInfo& fn, const ExprPtr& e) {
    if (!e) return NType::Int;
    switch (e->kind) {
        case ExprKind::Int: return NType::Int;
        case ExprKind::Float: return NType::Float;
        case ExprKind::Ident: {
            auto it = fn.local_types.find(e->name);
            return it != fn.local_types.end() ? it->second : NType::Int;
        }
        case ExprKind::Unary:
            return e->op == TokenType::MINUS ? infer_expr_type(insts, fn, e->kids().operand) : NType::Int;
        case ExprKind::Binary: {
            if (e->op == TokenType::LT || e->op == TokenType::GT || e->op == TokenType::LE ||
                e->op == TokenType::GE || e->op == TokenType::EQ || e->op == TokenType::NEQ ||
                e->op == TokenType::AND || e->op == TokenType::OR) {
                return NType::Int;
            }
            NType l = infer_expr_type(insts, fn, e->kids().left), r = infer_expr_type(insts, fn, e->kids().right);
            return (l == NType::Float || r == NType::Float) ? NType::Float : NType::Int;
        }
        case ExprKind::Index:
            return e->kids().object && e->kids().object->kind == ExprKind::Ident &&
                fn.local_types.count(e->kids().object->name) &&
                fn.local_types.at(e->kids().object->name) == NType::I64Array ? NType::Int : NType::Float;
        case ExprKind::Call: {
            const std::string& name = e->kids().callee->name;
            if (name == "f64_array") return NType::Array;
            if (name == "i64_array") return NType::I64Array;
            auto mit = math_whitelist().find(name);
            if (mit != math_whitelist().end()) {
                if (mit->second.kind == MathKind::Promote2) {
                    NType a = e->kids().args.size() > 0 ? infer_expr_type(insts, fn, e->kids().args[0]) : NType::Int;
                    NType b = e->kids().args.size() > 1 ? infer_expr_type(insts, fn, e->kids().args[1]) : NType::Int;
                    return (a == NType::Float || b == NType::Float) ? NType::Float : NType::Int;
                }
                if (mit->second.kind == MathKind::Pred1) return NType::Int;
                if (mit->second.kind == MathKind::ToInt) return NType::Int;
                return NType::Float;
            }
            std::string key;
            if (callee_key(insts, fn, e, key)) {
                auto fit = insts.find(key);
                if (fit != insts.end()) return fit->second.return_type;
            }
            return NType::Int;
        }
        default:
            return NType::Int;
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
                if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToInt) return false;
                if (mit->second.kind != MathKind::Promote2) return true;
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

static std::string user_visible_name(const std::string& n) {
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
        if (s->kind == StmtKind::For) {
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

bool instance_expressions_ok(const InstMap& insts, const FnInfo& fn, std::string& why) {
    auto pred = [&](const ExprPtr& n) -> bool {
        if (n->kind == ExprKind::Binary && n->op == TokenType::PERCENT) {
            if (infer_expr_type(insts, fn, n->kids().left) != NType::Int ||
                infer_expr_type(insts, fn, n->kids().right) != NType::Int) {
                why = "uses '%' on a value that is not provably an int";
                return false;
            }
        }
        if (n->kind == ExprKind::Binary && n->op == TokenType::SLASH) {
            if (infer_expr_type(insts, fn, n) == NType::Float &&
                !definitely_float(insts, fn, n->kids().left) && !definitely_float(insts, fn, n->kids().right)) {
                why = "divides by/with a variable that holds an int on some paths and a float on others "
                      "(the interpreter would do int division there) - initialise it with a float like 0.0 to enable native code";
                return false;
            }
        }
        if (n->kind == ExprKind::Index && infer_expr_type(insts, fn, n->kids().index) != NType::Int) {
            why = "indexes an f64_array with a non-int value";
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




class EligibilityScanner {
public:
    explicit EligibilityScanner(const std::unordered_map<std::string, FnInfo>& all_candidates)
        : candidates_(all_candidates) {}

    bool scan(FnInfo& fn) {
        current_fn_ = &fn;
        calls_.clear();
        ok_ = true;
        why_.clear();
        active_for_.clear();
        for (const auto& s : fn.decl->body) scan_stmt(s,  false);
        if (ok_) {
            int boolish = 0, other = 0;
            count_return_kinds(fn.decl->body, boolish, other);
            if (boolish > 0 && other > 0) fail("returns a boolean on some paths and a number on others");
        }
        fn.calls_candidates = calls_;
        return ok_;
    }

private:
    const std::unordered_map<std::string, FnInfo>& candidates_;
    const FnInfo* current_fn_ = nullptr;
    std::unordered_set<std::string> calls_;
    std::vector<std::string> active_for_;
    bool ok_ = true;

    std::string why_;
public:
    const std::string& why() const { return why_; }
private:
    void fail(const char* why = "uses a construct the native subset does not support") {
        if (ok_) why_ = why;
        ok_ = false;
    }
    bool fn_array_param(const std::string& name) const {
        return current_fn_ && current_fn_->array_params.count(name) != 0;
    }
    bool fn_opaque_param(const std::string& name) const {
        return current_fn_ && current_fn_->opaque_params.count(name) != 0;
    }

    void scan_stmt(const StmtPtr& s, bool cond_ctx) {
        if (!ok_ || !s) return;
        switch (s->kind) {
            case StmtKind::VarDecl:
                if (s->expr && s->expr->kind == ExprKind::Assign) {
                    if (!s->expr->kids().target) { fail(); return; }
                    if (s->expr->kids().target->kind == ExprKind::Index) scan_expr(s->expr->kids().target, false);
                    else if (s->expr->kids().target->kind != ExprKind::Ident ||
                             fn_array_param(s->expr->kids().target->name)) {
                        fail("assigns to something other than a plain number variable or an f64_array element");
                        return;
                    }
                    scan_expr(s->expr->kids().value, false);
                } else {
                    fail("declaration that is not a plain assignment");
                }
                break;
            case StmtKind::ExprStmt:
                if (s->expr && s->expr->kind == ExprKind::CompoundAssign) {
                    if (!s->expr->kids().target ||
                        (s->expr->kids().target->kind != ExprKind::Ident &&
                         s->expr->kids().target->kind != ExprKind::Index)) { fail(); return; }
                    if (s->expr->op != TokenType::PLUS_EQ && s->expr->op != TokenType::MINUS_EQ) {
                        fail("uses a compound assignment other than += or -=");
                        return;
                    }
                    if (s->expr->kids().target->kind == ExprKind::Index) {
                        scan_expr(s->expr->kids().target, false);
                    } else if (fn_array_param(s->expr->kids().target->name)) { fail(); return; }
                    scan_expr(s->expr->kids().value, false);
                } else if (s->expr && s->expr->kind == ExprKind::Assign &&
                           s->expr->kids().target && s->expr->kids().target->kind == ExprKind::Index) {
                    scan_expr(s->expr->kids().target, false);
                    scan_expr(s->expr->kids().value, false);
                } else {
                    fail("has a bare call or output statement (e.g. bc::out, push): side effects are interpreted only");
                }
                break;
            case StmtKind::If:
                scan_expr(s->cond, true);
                for (const auto& bs : s->aux().then_body) scan_stmt(bs, cond_ctx);
                for (const auto& el : s->aux().elifs) {
                    scan_expr(el.first, true);
                    for (const auto& bs : el.second) scan_stmt(bs, cond_ctx);
                }
                for (const auto& bs : s->aux().else_body) scan_stmt(bs, cond_ctx);
                break;
            case StmtKind::While:
                scan_expr(s->cond, true);
                for (const auto& bs : s->body) scan_stmt(bs, cond_ctx);
                break;
            case StmtKind::For: {
                auto& it = s->aux().iterable;
                if (!it || it->kind != ExprKind::Call || !it->kids().callee ||
                    it->kids().callee->kind != ExprKind::Ident || it->kids().callee->name != "range" ||
                    it->kids().args.size() != 1) {
                    fail("has a 'for' loop over something other than 'thru N' (e.g. a vector or string)");
                    return;
                }
                scan_expr(it->kids().args[0], false);
                for (const auto& v : active_for_)
                    if (v == s->aux().loop_var) {
                        const std::string msg =
                            "reuses the loop variable '" + user_visible_name(s->aux().loop_var) +
                            "' in a loop nested inside another loop that already uses it; the interpreter shares "
                            "their hidden counters (the outer loop ends early), so native code would differ - "
                            "use a different name";
                        fail(msg.c_str());
                        return;
                    }
                active_for_.push_back(s->aux().loop_var);
                for (const auto& bs : s->body) scan_stmt(bs, cond_ctx);
                active_for_.pop_back();
                break;
            }
            case StmtKind::Return:
                if (s->ret_value) scan_expr(s->ret_value, boolish_expr(s->ret_value));
                break;
            case StmtKind::Break:
            case StmtKind::Continue:
                break;
            default:
                fail("contains a nested function, try/catch, or other statement the native subset lacks");
                break;
        }
    }

    void scan_expr(const ExprPtr& e, bool cond_ctx) {
        if (!ok_ || !e) return;
        switch (e->kind) {
            case ExprKind::Int:
            case ExprKind::Float:
                break;
            case ExprKind::String:
                fail("uses a string");
                break;
            case ExprKind::Bool:
                if (!cond_ctx) fail("uses a bool or none value");
                break;
            case ExprKind::None:
                fail("uses a bool or none value");
                break;
            case ExprKind::VectorLiteral:
                fail("uses a vector literal");
                break;
            case ExprKind::DictLiteral:
                fail("uses a dictionary");
                break;
            case ExprKind::Member:
                fail("uses member access (bc::name or object.field)");
                break;
            case ExprKind::Index:
                if (!e->kids().object || e->kids().object->kind != ExprKind::Ident ||
                    !fn_array_param(e->kids().object->name)) {
                    fail("indexes something that is not a native array parameter");
                    return;
                }
                scan_expr(e->kids().index, false);
                break;
            case ExprKind::Ident:
                if (fn_array_param(e->name)) fail("uses an f64_array as a plain value");
                else if (fn_opaque_param(e->name)) fail("uses an interpreter value outside a fallback expression");
                break;
            case ExprKind::Unary:
                if (e->op == TokenType::NOT) {
                    if (!cond_ctx) { fail("uses a boolean (!) result as a number"); return; }
                    scan_expr(e->kids().operand, true);
                } else if (e->op == TokenType::MINUS) {
                    scan_expr(e->kids().operand, false);
                } else {
                    fail();
                }
                break;
            case ExprKind::Binary: {
                bool is_bool_op = (e->op == TokenType::LT || e->op == TokenType::GT ||
                                    e->op == TokenType::LE || e->op == TokenType::GE ||
                                    e->op == TokenType::EQ || e->op == TokenType::NEQ ||
                                    e->op == TokenType::AND || e->op == TokenType::OR);
                bool is_arith_op = (e->op == TokenType::PLUS || e->op == TokenType::MINUS ||
                                     e->op == TokenType::STAR || e->op == TokenType::SLASH ||
                                     e->op == TokenType::PERCENT);
                if (is_bool_op) {
                    if (!cond_ctx) { fail("stores or returns a comparison/boolean result (only allowed as an if/while condition)"); return; }
                    bool operand_cond = (e->op == TokenType::AND || e->op == TokenType::OR);
                    scan_expr(e->kids().left, operand_cond);
                    scan_expr(e->kids().right, operand_cond);
                } else if (is_arith_op) {
                    scan_expr(e->kids().left, false);
                    scan_expr(e->kids().right, false);
                } else {
                    fail();
                }
                break;
            }
            case ExprKind::Call: {
                const bool qualified_int = e->kids().callee && e->kids().callee->kind == ExprKind::Member &&
                    e->kids().callee->name == "int" && e->kids().callee->kids().object &&
                    e->kids().callee->kids().object->kind == ExprKind::Ident && e->kids().callee->kids().object->name == "bc";
                if (!e->kids().callee || (e->kids().callee->kind != ExprKind::Ident && !qualified_int)) {
                    if (e->kids().callee && e->kids().callee->kind == ExprKind::Member && math_whitelist().count(e->kids().callee->name)) {
                        fail(("calls " + e->kids().callee->name + " through a module alias while the program also declares its own '" +
                              e->kids().callee->name + "'; native code cannot tell the two apart").c_str());
                    } else if (e->kids().callee && e->kids().callee->kind == ExprKind::Member) {
                        std::string hint = e->kids().callee->name == "len"
                            ? "; pass the length in as a number argument instead"
                            : "";
                        fail(("calls '" + e->kids().callee->name + "' through a module name, and it is not a whitelisted math builtin" + hint).c_str());
                    } else {
                        fail();
                    }
                    return;
                }
                const std::string& name = e->kids().callee->name;
                if (name == kLenCall) {
                    if (!e->aux().native_fallback_func.empty() && e->kids().args.size() == 1 &&
                        e->kids().args[0] && e->kids().args[0]->kind == ExprKind::Ident &&
                        fn_opaque_param(e->kids().args[0]->name)) return;
                    if (e->kids().args.size() != 1 || !e->kids().args[0] || e->kids().args[0]->kind != ExprKind::Ident ||
                        !fn_array_param(e->kids().args[0]->name)) {
                        fail("calls len on a value that this function does not index as an f64_array parameter");
                    }
                    return;
                }
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (mit->second.kind == MathKind::ToInt) {
                        if (e->kids().args.size() > 1) { fail(); return; }
                    } else {
                    size_t want = (mit->second.kind == MathKind::AlwaysFloat1 || mit->second.kind == MathKind::Pred1) ? 1
                                : mit->second.kind == MathKind::AlwaysFloat2 ? 2
                                : mit->second.kind == MathKind::AlwaysFloat3 ? 3
                                : 2;
                    if (e->kids().args.size() != want) { fail(); return; }
                    if (mit->second.kind == MathKind::Pred1 && !cond_ctx) {
                        fail("stores or returns a boolean result (only allowed as an if/while condition)");
                        return;
                    }
                    }
                } else if (candidates_.count(name)) {
                    calls_.insert(name);
                    const FnInfo& callee = candidates_.at(name);
                    if (e->kids().args.size() != callee.param_names.size()) { fail(); return; }
                    if (!cond_ctx && decl_returns_bool(callee.decl)) {
                        fail("stores or returns a boolean result (only allowed as an if/while condition)");
                        return;
                    }
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        if (callee.array_params.count(callee.param_names[i])) {
                            if (e->kids().args[i]->kind != ExprKind::Ident ||
                                !fn_array_param(e->kids().args[i]->name)) { fail(); return; }
                        } else if (callee.opaque_params.count(callee.param_names[i])) {
                            if (e->kids().args[i]->kind != ExprKind::Ident ||
                                !fn_opaque_param(e->kids().args[i]->name)) { fail(); return; }
                        } else {
                            scan_expr(e->kids().args[i], false);
                        }
                    }
                    return;
                } else {
                    fail(("calls '" + name + "', which is neither a native-eligible function nor a whitelisted math builtin").c_str());
                    return;
                }
                for (const auto& a : e->kids().args) scan_expr(a, false);
                break;
            }
            case ExprKind::Assign:
            case ExprKind::CompoundAssign:
                fail();
                break;
        }
    }
};

bool always_returns(const std::vector<StmtPtr>& body) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return) return true;
        if (s->kind == StmtKind::If) {
            if (s->aux().else_body.empty()) continue;
            if (!always_returns(s->aux().then_body)) continue;
            bool all_elifs_return = std::all_of(s->aux().elifs.begin(), s->aux().elifs.end(),
                [](const std::pair<ExprPtr, std::vector<StmtPtr>>& el) { return always_returns(el.second); });
            if (all_elifs_return && always_returns(s->aux().else_body)) return true;
        }
    }
    return false;
}



class TypeInferer {
public:
    TypeInferer(InstMap& insts, const InstMap& bases, std::vector<std::string>& order)
        : insts_(insts), bases_(bases), order_(order) {}

    bool overflowed() const { return overflow_; }

    std::string ensure(const std::string& base, const std::string& sig) {
        const std::string key = base + "$" + sig;
        if (insts_.count(key)) return key;
        if (insts_.size() >= kMaxInstances) { overflow_ = true; return ""; }
        FnInfo fn = bases_.at(base);
        fn.bases = &bases_;
        fn.base_name = base;
        fn.sig = sig;
        fn.key = key;
        for (size_t i = 0; i < fn.param_names.size() && i < sig.size(); i++) {
            const std::string& p = fn.param_names[i];
            switch (sig[i]) {
                case 'A': fn.local_types[p] = NType::Array; break;
                case 'J': fn.local_types[p] = NType::I64Array; break;
                case 'O': fn.local_types[p] = NType::Opaque; break;
                case 'I': fn.local_types[p] = NType::Int;   fn.seen[p] = 1; break;
                case 'F': fn.local_types[p] = NType::Float; fn.seen[p] = 2; break;
                default:  fn.local_types[p] = NType::Float; fn.seen[p] = 3; break;
            }
        }
        collect_locals(fn.decl->body, fn.local_types);
        insts_.emplace(key, std::move(fn));
        order_.push_back(key);
        changed_ = true;
        return key;
    }

    void run() {
        for (int iter = 0; iter < 10000; iter++) {
            changed_ = false;
            for (size_t i = 0; i < order_.size(); i++) {
                FnInfo& fn = insts_.at(order_[i]);
                for (const auto& s : fn.decl->body) propagate_stmt(fn, s);
            }
            if (!changed_) break;
        }
    }

private:
    InstMap& insts_;
    const InstMap& bases_;
    std::vector<std::string>& order_;
    bool changed_ = false;
    bool overflow_ = false;

    void collect_locals(const std::vector<StmtPtr>& body, std::unordered_map<std::string, NType>& out) {
        for (const auto& s : body) {
            if (!s) continue;
            switch (s->kind) {
                case StmtKind::VarDecl:
                    if (s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target &&
                        s->expr->kids().target->kind == ExprKind::Ident) {
                        out.emplace(s->expr->kids().target->name, NType::Int);
                    }
                    break;
                case StmtKind::If:
                    collect_locals(s->aux().then_body, out);
                    for (const auto& el : s->aux().elifs) collect_locals(el.second, out);
                    collect_locals(s->aux().else_body, out);
                    break;
                case StmtKind::While:
                    collect_locals(s->body, out);
                    break;
                case StmtKind::For:
                    out.emplace(s->aux().loop_var, NType::Int);
                    collect_locals(s->body, out);
                    break;
                default:
                    break;
            }
        }
    }

    NType type_of(FnInfo& fn, const ExprPtr& e) { return infer_expr_type(insts_, fn, e); }

    void assign(FnInfo& fn, const std::string& name, NType t, bool certain_float) {
        auto it = fn.local_types.find(name);
        if (it == fn.local_types.end()) { fn.local_types[name] = t; changed_ = true; it = fn.local_types.find(name); }
        else if (t == NType::Float && it->second == NType::Int) { it->second = NType::Float; changed_ = true; }
        const int bits = t == NType::Int ? 1 : (certain_float ? 2 : 3);
        int& seen = fn.seen[name];
        if ((seen | bits) != seen) { seen |= bits; changed_ = true; }
    }

    void discover(FnInfo& fn, const ExprPtr& e) {
        expr_tree_all(e, [&](const ExprPtr& n) {
            if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
                !builtin_call_name(n->kids().callee->name)) {
                std::string key, base, sig;
                if (callee_key(insts_, fn, n, key, &base, &sig)) ensure(base, sig);
            }
            return true;
        });
    }

    void propagate_stmt(FnInfo& fn, const StmtPtr& s) {
        if (!s) return;
        discover(fn, s->expr); discover(fn, s->cond); discover(fn, s->ret_value);
        discover(fn, s->kind == StmtKind::For && s->aux().iterable && !s->aux().iterable->kids().args.empty()
                         ? s->aux().iterable->kids().args[0] : s->aux().iterable);
        for (const auto& el : s->aux().elifs) discover(fn, el.first);
        switch (s->kind) {
            case StmtKind::VarDecl:
                if (s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target &&
                    s->expr->kids().target->kind == ExprKind::Ident) {
                    const NType t = type_of(fn, s->expr->kids().value);
                    assign(fn, s->expr->kids().target->name, t, definitely_float(insts_, fn, s->expr->kids().value));
                }
                break;
            case StmtKind::ExprStmt:
                if (s->expr && s->expr->kind == ExprKind::CompoundAssign && s->expr->kids().target &&
                    s->expr->kids().target->kind == ExprKind::Ident) {
                    const std::string& name = s->expr->kids().target->name;
                    const NType tx = fn.local_types.count(name) ? fn.local_types[name] : NType::Int;
                    const NType tv = type_of(fn, s->expr->kids().value);
                    const NType t = (tx == NType::Float || tv == NType::Float) ? NType::Float : NType::Int;
                    const bool x_certain = tx == NType::Float && (fn.seen[name] & 1) == 0;
                    assign(fn, name, t, x_certain || definitely_float(insts_, fn, s->expr->kids().value));
                }
                break;
            case StmtKind::If:
                for (const auto& bs : s->aux().then_body) propagate_stmt(fn, bs);
                for (const auto& el : s->aux().elifs)
                    for (const auto& bs : el.second) propagate_stmt(fn, bs);
                for (const auto& bs : s->aux().else_body) propagate_stmt(fn, bs);
                break;
            case StmtKind::While:
                for (const auto& bs : s->body) propagate_stmt(fn, bs);
                break;
            case StmtKind::For:
                assign(fn, s->aux().loop_var, NType::Int, false);
                for (const auto& bs : s->body) propagate_stmt(fn, bs);
                break;
            case StmtKind::Return:
                if (s->ret_value) {
                    fn.has_return = true;
                    const NType t = type_of(fn, s->ret_value);
                    if (t == NType::Float && fn.return_type == NType::Int) { fn.return_type = NType::Float; changed_ = true; }
                    const int bits = t == NType::Int ? 1 : (definitely_float(insts_, fn, s->ret_value) ? 2 : 3);
                    if ((fn.ret_seen | bits) != fn.ret_seen) { fn.ret_seen |= bits; changed_ = true; }
                }
                break;
            default:
                break;
        }
    }
};

bool has_bare_return(const std::vector<StmtPtr>& body) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return && !s->ret_value) return true;
        if (has_bare_return(s->body) || has_bare_return(s->aux().then_body) || has_bare_return(s->aux().else_body)) return true;
        for (const auto& el : s->aux().elifs) if (has_bare_return(el.second)) return true;
    }
    return false;
}


class CCodeGen {
public:
    CCodeGen(InstMap& insts, const std::unordered_map<std::string, int>& fallback_indices, bool locations = true)
        : fns_(insts), fallback_indices_(fallback_indices), locations_(locations) {}

    std::vector<NativeSite> site_rows() const {
        std::vector<NativeSite> rows;
        rows.reserve(sites_.size());
        for (const auto& rec : sites_) {
            NativeSite site;
            site.func = rec.func;
            site.file = rec.file;
            site.line = rec.line;
            site.col = rec.col;
            rows.push_back(std::move(site));
        }
        return rows;
    }

    std::string generate(const std::vector<std::string>& emit_order,
                         const std::vector<std::string>& exported) {
        std::ostringstream out;
        out << kPreamble << "\n";
        for (const auto& key : emit_order) out << signature(fns_.at(key)) << ";\n";
        out << "\n";
        for (const auto& key : emit_order) emit_function(out, fns_.at(key));
        for (const auto& key : exported) emit_entry(out, fns_.at(key));
        out << "typedef struct { const char* name; const char* sig; "
               "void (*entry)(const CsyNativeArg*, int*, int*, CsyRet*); int ret_float; } CsyEntryRow;\n";
        out << "typedef struct { const char* name; const char* sig; int user_nparams; "
               "const char* const* global_names; int global_count; } CsyGlobalRow;\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            if (f.global_params.empty()) continue;
            out << "static const char* csy_gnames" << f.id << "[] = {";
            for (size_t i = 0; i < f.global_params.size(); i++) {
                if (i) out << ", ";
                out << "\"" << c_escape(f.global_params[i]) << "\"";
            }
            out << "};\n";
        }
        out << "const CsyEntryRow csy_entry_table[] = {\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            out << "  {\"" << c_escape(f.base_name) << "\", \"" << f.sig << "\", csy_entry" << f.id << ", "
                << (f.return_type == NType::Float ? 1 : (decl_returns_bool(f.decl) ? 2 : 0)) << "},\n";
        }
        out << "  {0, 0, 0, 0}\n};\n";
        out << "const int csy_entry_count = " << exported.size() << ";\n";
        out << "const CsyGlobalRow csy_global_table[] = {\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            out << "  {\"" << c_escape(f.base_name) << "\", \"" << f.sig << "\", " << f.user_param_count << ", "
                << (f.global_params.empty() ? "0" : "csy_gnames" + std::to_string(f.id)) << ", "
                << f.global_params.size() << "},\n";
        }
        out << "  {0, 0, 0, 0, 0}\n};\n";
        out << "const int csy_global_count = " << exported.size() << ";\n";
        out << "typedef struct { const char* func; const char* file; int line; int col; } CsySiteRow;\n";
        out << "const CsySiteRow csy_site_table[] = {\n";
        for (const auto& rec : sites_) {
            if (locations_) {
                out << "  {\"" << c_escape(rec.func) << "\", \"" << c_escape(rec.file) << "\", "
                    << rec.line << ", " << rec.col << "},\n";
            } else {
                out << "  {\"" << c_escape(rec.func) << "\", 0, 0, 0},\n";
            }
        }
        out << "  {0, 0, 0, 0}\n};\n";
        out << "const int csy_site_count = " << sites_.size() << ";\n";
        return out.str();
    }

private:
    bool locations_ = true;
    InstMap& fns_;
    const std::unordered_map<std::string, int>& fallback_indices_;
    size_t temp_id_ = 0;
    std::unordered_map<const Expr*, size_t> call_tag_ids_;
    struct SiteRec { std::string func, file; int line = 0, col = 0; };
    std::vector<SiteRec> sites_;

    std::string site_id(const FnInfo& fn, const NodeTok& tok) {
        if (sites_.size() >= (1u << 22)) return "0";
        SiteRec rec;
        rec.func = fn.base_name;
        if (tok.file_ptr) rec.file = *tok.file_ptr;
        rec.line = tok.line;
        rec.col = tok.col;
        sites_.push_back(std::move(rec));
        return std::to_string(sites_.size());
    }

    bool has_dynamic_tag(const FnInfo& fn, const std::string& name) const {
        auto it = fn.seen.find(name);
        return it != fn.seen.end() && (it->second & 3) == 3;
    }
    std::string tag_name(const std::string& name) const { return "tag_" + vname(name); }
    std::string call_tag_name(const ExprPtr& e) {
        auto it = call_tag_ids_.find(e.get());
        if (it == call_tag_ids_.end()) it = call_tag_ids_.emplace(e.get(), temp_id_++).first;
        return "__csy_call_tag_" + std::to_string(it->second);
    }

    bool has_dynamic_call_tag(FnInfo& fn, const ExprPtr& e) {
        bool found = false;
        expr_tree_all(e, [&](const ExprPtr& node) {
            if (node && node->kind == ExprKind::Call && node->kids().callee && node->kids().callee->kind == ExprKind::Ident &&
                !builtin_call_name(node->kids().callee->name)) {
                std::string key;
                if (callee_key(fns_, fn, node, key) && returns_maybe_int(fns_.at(key))) found = true;
            }
            return !found;
        });
        return found;
    }

    static std::string c_escape(const std::string& s) {
        std::string r;
        for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; }
        return r;
    }
    static std::string c_type(NType t) {
        return t == NType::Float ? "double" : t == NType::Opaque ? "void*" : "long long";
    }
    static std::string vname(const std::string& n) { return "v_" + n; }
    static std::string fname(const FnInfo& f) { return "csy_fn" + std::to_string(f.id); }

    std::string signature(const FnInfo& fn) {
        std::ostringstream s;
        s << "static " << c_type(fn.return_type) << " " << fname(fn) << "(";
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            const std::string& p = fn.param_names[i];
            switch (fn.sig[i]) {
                case 'A': s << "double* p_" << p << ", long long plen_" << p << ", "; break;
                case 'J': s << "long long* p_" << p << ", long long plen_" << p << ", "; break;
                case 'O': s << "void* p_" << p << ", "; break;
                case 'I': s << "long long p_" << p << ", "; break;
                case 'M': s << "double p_" << p << ", int p_tag_" << p << ", "; break;
                default:  s << "double p_" << p << ", "; break;
            }
        }
        s << "void* __ctx, CsyNativeFallback __fallback, int __depth, int* __err";
        if (returns_maybe_int(fn)) s << ", int* __rtag";
        s << ")";
        return s.str();
    }

    void emit_entry(std::ostringstream& out, const FnInfo& fn) {
        out << "static void csy_entry" << fn.id << "(const CsyNativeArg* a, int* err, int* rtag, CsyRet* out) {\n";
        out << "  void* ctx = " << (fn.param_names.empty() ? "0" : "a[0].context") << ";\n";
        out << "  CsyNativeFallback fallback = " << (fn.param_names.empty() ? "0" : "a[0].fallback") << ";\n";
        for (size_t gi : entry_guard_params(fn))
            out << "  if (a[" << gi << "].ival >= 9007199254740992LL || a[" << gi << "].ival <= -9007199254740992LL) { *err = 5; return; }\n";
        out << "  " << c_type(fn.return_type) << " r = " << fname(fn) << "(";
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            switch (fn.sig[i]) {
                case 'A': out << "a[" << i << "].data, a[" << i << "].length, "; break;
                case 'J': out << "a[" << i << "].idata, a[" << i << "].length, "; break;
                case 'O': out << "(void*)a[" << i << "].opaque, "; break;
                case 'I': out << "a[" << i << "].ival, "; break;
                default:  out << "a[" << i << "].number, "; break;
            }
        }
        out << "ctx, fallback, 0, err" << (returns_maybe_int(fn) ? ", rtag" : "") << ");\n";
        if (fn.return_type == NType::Float && !returns_maybe_int(fn)) out << "  if (!*err) *rtag = 1;\n";
        out << (fn.return_type == NType::Float ? "  out->f = r;\n" : "  out->i = r;\n");
        out << "}\n\n";
    }

    void emit_function(std::ostringstream& out, FnInfo& fn) {
        call_tag_ids_.clear();
        out << signature(fn) << " {\n";
        out << "  if (__depth >= CSY_MAX_NATIVE_DEPTH) { *__err = 2; return 0; }\n";
        all_stmt_exprs(fn.decl->body, [&](const ExprPtr& e) {
            expr_tree_all(e, [&](const ExprPtr& node) {
                if (node && node->kind == ExprKind::Call && node->kids().callee && node->kids().callee->kind == ExprKind::Ident &&
                    !builtin_call_name(node->kids().callee->name)) {
                    std::string key;
                    if (callee_key(fns_, fn, node, key) && returns_maybe_int(fns_.at(key))) call_tag_name(node);
                }
                return true;
            });
            return true;
        });
        for (const auto& [node, id] : call_tag_ids_) {
            (void)node;
            out << "  int __csy_call_tag_" << id << " = 0;\n";
        }
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            const std::string& p = fn.param_names[i];
            const NType t = fn.local_types.at(p);
            if (is_array_type(t)) {
                out << "  " << (t == NType::Array ? "double*" : "long long*") << " "
                    << vname(p) << " = p_" << p << ";\n";
                out << "  long long len_" << p << " = plen_" << p << ";\n";
            } else if (t == NType::Opaque) {
                out << "  void* " << vname(p) << " = p_" << p << ";\n";
            } else {
                out << "  " << c_type(t) << " " << vname(p) << " = (" << c_type(t) << ")p_" << p << ";\n";
                if (has_dynamic_tag(fn, p)) {
                    out << "  int " << tag_name(p) << " = "
                        << (fn.sig[i] == 'M' ? "p_tag_" + p : (fn.sig[i] == 'F' ? "1" : "0")) << ";\n";
                }
            }
        }
        for (const auto& [local, t] : fn.local_types) {
            if (std::find(fn.param_names.begin(), fn.param_names.end(), local) != fn.param_names.end()) continue;
            out << "  " << c_type(t) << " " << vname(local) << " = 0;\n";
            if (has_dynamic_tag(fn, local)) out << "  int " << tag_name(local) << " = 0;\n";
        }
        for (const auto& s : fn.decl->body) emit_stmt(out, fn, s, 1);
        out << "  return 0;\n";
        out << "}\n\n";
    }

    void indent(std::ostringstream& out, int n) { for (int i = 0; i < n; i++) out << "  "; }

    std::string truthy(FnInfo& fn, const ExprPtr& e) { return "((" + expr(fn, e) + ") != 0)"; }

    static bool can_fail(const std::string& code) { return code.find("__err") != std::string::npos; }

    std::unordered_set<const Expr*> fast_index_;

    struct LoopScan {
        std::set<std::string> assigned;
        std::vector<const Expr*> indexed;
        bool ok = true;
    };

    struct Affine { bool ok = false; bool dep = false; };

    void scan_loop_body(const std::vector<StmtPtr>& body, LoopScan& scan) {
        auto collect = [&](const ExprPtr& e) {
            expr_tree_all(e, [&](const ExprPtr& n) {
                if (n && n->kind == ExprKind::Index) scan.indexed.push_back(n.get());
                return true;
            });
        };
        for (const auto& st : body) {
            if (!st) continue;
            switch (st->kind) {
                case StmtKind::VarDecl:
                case StmtKind::ExprStmt: {
                    if (!st->expr) { scan.ok = false; break; }
                    const auto& t = st->expr->kids().target;
                    if (t && t->kind == ExprKind::Ident) scan.assigned.insert(t->name);
                    collect(st->expr);
                    break;
                }
                case StmtKind::If:
                    collect(st->cond);
                    scan_loop_body(st->aux().then_body, scan);
                    for (const auto& el : st->aux().elifs) { collect(el.first); scan_loop_body(el.second, scan); }
                    scan_loop_body(st->aux().else_body, scan);
                    break;
                case StmtKind::Return:
                    collect(st->ret_value);
                    break;
                case StmtKind::Break:
                case StmtKind::Continue:
                    break;
                default:
                    scan.ok = false;
                    break;
            }
        }
    }

    Affine affine_of(FnInfo& fn, const ExprPtr& e, const std::string& lv, const std::set<std::string>& assigned) {
        Affine r;
        if (!e || infer_expr_type(fns_, fn, e) != NType::Int) return r;
        switch (e->kind) {
            case ExprKind::Int:
                r.ok = true;
                return r;
            case ExprKind::Ident:
                if (e->name == lv) { r.ok = true; r.dep = true; return r; }
                if (assigned.count(e->name)) return r;
                r.ok = true;
                return r;
            case ExprKind::Unary: {
                if (e->op != TokenType::MINUS) return r;
                return affine_of(fn, e->kids().operand, lv, assigned);
            }
            case ExprKind::Binary: {
                if (e->op != TokenType::PLUS && e->op != TokenType::MINUS && e->op != TokenType::STAR) return r;
                const Affine l = affine_of(fn, e->kids().left, lv, assigned);
                const Affine rr = affine_of(fn, e->kids().right, lv, assigned);
                if (!l.ok || !rr.ok) return r;
                if (e->op == TokenType::STAR && l.dep && rr.dep) return r;
                r.ok = true;
                r.dep = l.dep || rr.dep;
                return r;
            }
            default:
                return r;
        }
    }

    std::string plain_index(const ExprPtr& e) {
        switch (e->kind) {
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Ident: return vname(e->name);
            case ExprKind::Unary: return "(-(" + plain_index(e->kids().operand) + "))";
            default: {
                const char* op = e->op == TokenType::PLUS ? "+" : e->op == TokenType::MINUS ? "-" : "*";
                return "(" + plain_index(e->kids().left) + " " + op + " " + plain_index(e->kids().right) + ")";
            }
        }
    }

    std::string checked_eval(const ExprPtr& e, const std::string& lv, const std::string& ctr_value,
                             const std::string& ok, std::ostringstream& pre, size_t& tmp_id) {
        switch (e->kind) {
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Ident: return e->name == lv ? ctr_value : vname(e->name);
            case ExprKind::Unary: {
                const std::string x = checked_eval(e->kids().operand, lv, ctr_value, ok, pre, tmp_id);
                const std::string t = "__vt" + std::to_string(tmp_id++);
                pre << "long long " << t << "; " << ok << " &= !__builtin_sub_overflow(0LL, " << x << ", &" << t << ");\n";
                return t;
            }
            default: {
                const std::string l = checked_eval(e->kids().left, lv, ctr_value, ok, pre, tmp_id);
                const std::string r = checked_eval(e->kids().right, lv, ctr_value, ok, pre, tmp_id);
                const char* fn_name = e->op == TokenType::PLUS ? "__builtin_add_overflow" :
                                      e->op == TokenType::MINUS ? "__builtin_sub_overflow" : "__builtin_mul_overflow";
                const std::string t = "__vt" + std::to_string(tmp_id++);
                pre << "long long " << t << "; " << ok << " &= !" << fn_name << "(" << l << ", " << r << ", &" << t << ");\n";
                return t;
            }
        }
    }

    bool plan_versioned_loop(FnInfo& fn, const StmtPtr& s, const std::string& bound, size_t id,
                             std::string& preheader, std::string& ok_name) {
        const std::string lv_name = s->aux().loop_var;
        LoopScan scan;
        scan_loop_body(s->body, scan);
        if (!scan.ok || scan.assigned.count(lv_name)) return false;
        struct Access { const Expr* node; std::string array; std::string plain; };
        std::vector<Access> accesses;
        std::set<const Expr*> seen_nodes;
        for (const Expr* idx : scan.indexed) {
            if (!seen_nodes.insert(idx).second) continue;
            const auto& obj = idx->kids().object;
            if (!obj || obj->kind != ExprKind::Ident || scan.assigned.count(obj->name)) continue;
            if (!is_array_type(infer_expr_type(fns_, fn, obj))) continue;
            if (!affine_of(fn, idx->kids().index, lv_name, scan.assigned).ok) continue;
            accesses.push_back({idx, obj->name, plain_index(idx->kids().index)});
        }
        if (accesses.empty()) return false;
        ok_name = "__vok" + std::to_string(id);
        std::ostringstream pre;
        pre << "int " << ok_name << " = (*__err == 0);\n";
        pre << "if (" << bound << " > 0) {\n";
        size_t tmp_id = 0;
        std::set<std::string> done;
        const std::string last = "(" + bound + " - 1)";
        for (const auto& a : accesses) {
            const std::string key = a.array + "|" + a.plain;
            if (!done.insert(key).second) continue;
            const ExprPtr index_expr = a.node->kids().index;
            const std::string first_v = checked_eval(index_expr, lv_name, "0LL", ok_name, pre, tmp_id);
            const std::string last_v = checked_eval(index_expr, lv_name, last, ok_name, pre, tmp_id);
            pre << ok_name << " &= (" << first_v << " >= 0) & (" << first_v << " < len_" << a.array << ") & ("
                << last_v << " >= 0) & (" << last_v << " < len_" << a.array << ");\n";
        }
        pre << "}\n";
        preheader = pre.str();
        for (const auto& a : accesses) fast_index_.insert(a.node);
        return true;
    }

    std::string fast_set_text(FnInfo& fn, const ExprPtr& target, const std::string& value_text, int op_kind) {
        const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
        const std::string elem = vname(target->kids().object->name) + "[" + plain_index(target->kids().index) + "]";
        const char* assign = op_kind == 0 ? " = " : op_kind == 1 ? " += " : " -= ";
        const std::string type = int_array ? "long long" : "double";
        if (can_fail(value_text))
            return "{ " + type + " __fv = (" + value_text + "); if (!*__err) " + elem + assign + "__fv; }\n";
        return elem + assign + "(" + value_text + ");\n";
    }


    void emit_checked(std::ostringstream& out, const std::string& text, int depth) {
        out << text;
        if (can_fail(text)) { indent(out, depth); out << "if (*__err) return 0;\n"; }
    }

    void emit_stmt(std::ostringstream& out, FnInfo& fn, const StmtPtr& s, int depth) {
        if (!s) return;
        switch (s->kind) {
            case StmtKind::VarDecl: {
                std::ostringstream body;
                indent(body, depth);
                if (s->expr->kids().target->kind == ExprKind::Index && fast_index_.count(s->expr->kids().target.get())) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value), 0);
                } else if (s->expr->kids().target->kind == ExprKind::Index) {
                    const auto& target = s->expr->kids().target;
                    const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
                    body << (int_array ? "csy_i64_array_set(" : "csy_array_set(")
                        << vname(target->kids().object->name) << ", len_" << target->kids().object->name
                        << ", (long long)(" << expr(fn, target->kids().index) << "), "
                        << expr(fn, s->expr->kids().value) << ", __err, " << site_id(fn, target->tok) << ");\n";
                } else {
                    const std::string& target = s->expr->kids().target->name;
                    body << vname(target) << " = " << expr(fn, s->expr->kids().value) << ";\n";
                    if (has_dynamic_tag(fn, target))
                        body << "  " << tag_name(target) << " = " << tag_expr(fn, s->expr->kids().value) << ";\n";
                }
                emit_checked(out, body.str(), depth);
                break;
            }
            case StmtKind::ExprStmt: {
                std::ostringstream body;
                indent(body, depth);
                if (s->expr->kind == ExprKind::Assign && fast_index_.count(s->expr->kids().target.get())) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value), 0);
                } else if (s->expr->kind != ExprKind::Assign && s->expr->kids().target->kind == ExprKind::Index &&
                           fast_index_.count(s->expr->kids().target.get()) &&
                           infer_expr_type(fns_, fn, s->expr->kids().target->kids().object) == NType::Array) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value),
                                          s->expr->op == TokenType::MINUS_EQ ? 2 : 1);
                } else if (s->expr->kind == ExprKind::Assign) {
                    const auto& target = s->expr->kids().target;
                    const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
                    body << (int_array ? "csy_i64_array_set(" : "csy_array_set(")
                        << vname(target->kids().object->name) << ", len_" << target->kids().object->name
                        << ", (long long)(" << expr(fn, target->kids().index) << "), "
                        << expr(fn, s->expr->kids().value) << ", __err, " << site_id(fn, target->tok) << ");\n";
                } else if (s->expr->kids().target->kind == ExprKind::Index) {
                    const auto& target = s->expr->kids().target;
                    const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
                    body << (int_array ? "csy_i64_array_compound(" : "csy_array_compound(")
                        << vname(target->kids().object->name) << ", len_"
                        << target->kids().object->name << ", (long long)(" << expr(fn, target->kids().index)
                        << "), " << expr(fn, s->expr->kids().value) << ", "
                        << (s->expr->op == TokenType::MINUS_EQ ? "1" : "0") << ", __err, "
                        << site_id(fn, s->expr->tok) << ");\n";
                } else {
                    const std::string target = vname(s->expr->kids().target->name);
                    const TokenType op = s->expr->op == TokenType::PLUS_EQ ? TokenType::PLUS : TokenType::MINUS;
                    if (infer_expr_type(fns_, fn, s->expr->kids().target) == NType::Int) {
                        body << target << " = " << safe_integer_arithmetic(op, target, expr(fn, s->expr->kids().value), site_id(fn, s->expr->tok)) << ";\n";
                    } else {
                        body << target << (op == TokenType::PLUS ? " += " : " -= ")
                            << expr(fn, s->expr->kids().value) << ";\n";
                    }
                    if (has_dynamic_tag(fn, s->expr->kids().target->name)) {
                        auto result = std::make_shared<Expr>();
                        result->kind = ExprKind::Binary;
                        result->op = op;
                        result->kids_mut().left = s->expr->kids_mut().target;
                        result->kids_mut().right = s->expr->kids_mut().value;
                        body << "  " << tag_name(s->expr->kids().target->name) << " = " << tag_expr(fn, result) << ";\n";
                    }
                }
                emit_checked(out, body.str(), depth);
                break;
            }
            case StmtKind::If: {
                const std::string cond = "__csy_cond_" + std::to_string(temp_id_++);
                const std::string cond_expr = truthy(fn, s->cond);
                indent(out, depth);
                out << "{ int " << cond << " = " << cond_expr << ";\n";
                if (can_fail(cond_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                indent(out, depth + 1); out << "if (" << cond << ") {\n";
                for (const auto& bs : s->aux().then_body) emit_stmt(out, fn, bs, depth + 1);
                indent(out, depth + 1); out << "}";
                for (const auto& el : s->aux().elifs) {
                    const std::string elif_cond = "__csy_cond_" + std::to_string(temp_id_++);
                    const std::string elif_expr = truthy(fn, el.first);
                    out << " else { int " << elif_cond << " = " << elif_expr << ";\n";
                    if (can_fail(elif_expr)) { indent(out, depth + 2); out << "if (*__err) return 0;\n"; }
                    indent(out, depth + 2); out << "if (" << elif_cond << ") {\n";
                    for (const auto& bs : el.second) emit_stmt(out, fn, bs, depth + 1);
                    indent(out, depth + 2); out << "}";
                }
                if (!s->aux().else_body.empty()) {
                    out << " else {\n";
                    for (const auto& bs : s->aux().else_body) emit_stmt(out, fn, bs, depth + 1);
                    indent(out, depth + 2); out << "}";
                }
                for (size_t i = 0; i < s->aux().elifs.size(); i++) out << " }";
                out << " }\n";
                break;
            }
            case StmtKind::While: {
                const size_t id = temp_id_++;
                indent(out, depth); out << "while (1) {\n";
                const std::string while_expr = truthy(fn, s->cond);
                indent(out, depth + 1);
                out << "int __csy_cond_" << id << " = " << while_expr << ";\n";
                if (can_fail(while_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                indent(out, depth + 1); out << "if (!__csy_cond_" << id << ") break;\n";
                for (const auto& bs : s->body) emit_stmt(out, fn, bs, depth + 1);
                indent(out, depth); out << "}\n";
                break;
            }
            case StmtKind::For: {
                const std::string lv = vname(s->aux().loop_var);
                const size_t id = temp_id_++;
                const std::string bound = "__csy_bound_" + std::to_string(id);
                const std::string ctr = "__csy_ctr_" + std::to_string(id);
                const NType bt = infer_expr_type(fns_, fn, s->aux().iterable->kids().args[0]);
                const std::string bound_expr = bt == NType::Float ? "csy_bound_f(" + expr(fn, s->aux().iterable->kids().args[0]) + ")"
                                                                  : "(" + expr(fn, s->aux().iterable->kids().args[0]) + ")";
                indent(out, depth);
                out << "{ long long " << bound << " = " << bound_expr << ";\n";
                if (can_fail(bound_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                std::string preheader, ok_name;
                const bool versioned = fast_index_.empty() && plan_versioned_loop(fn, s, bound, id, preheader, ok_name);
                auto emit_loop = [&](int level) {
                    indent(out, level);
                    out << "for (long long " << ctr << " = 0; " << ctr << " < " << bound << "; " << ctr << "++) {\n";
                    indent(out, level + 1); out << lv << " = " << ctr << ";\n";
                    for (const auto& bs : s->body) emit_stmt(out, fn, bs, level + 1);
                    indent(out, level); out << "}\n";
                };
                if (versioned) {
                    out << preheader;
                    indent(out, depth + 1); out << "if (" << ok_name << ") {\n";
                    emit_loop(depth + 2);
                    fast_index_.clear();
                    indent(out, depth + 1); out << "} else {\n";
                    emit_loop(depth + 2);
                    indent(out, depth + 1); out << "}\n";
                } else {
                    emit_loop(depth + 1);
                }
                indent(out, depth); out << "}\n";
                break;
            }
            case StmtKind::Return: {
                const std::string ret_expr = expr(fn, s->ret_value);
                indent(out, depth);
                out << "{ " << c_type(fn.return_type) << " __r = (" << c_type(fn.return_type) << ")("
                    << ret_expr << "); " << (can_fail(ret_expr) ? "if (*__err) return 0; " : "");
                if (returns_maybe_int(fn)) out << "*__rtag = " << tag_expr(fn, s->ret_value) << "; ";
                out << "return __r; }\n";
                break;
            }
            case StmtKind::Break:
                indent(out, depth); out << "break;\n";
                break;
            case StmtKind::Continue:
                indent(out, depth); out << "continue;\n";
                break;
            default:
                break;
        }
    }

    std::string safe_div(FnInfo& fn, const ExprPtr& e) {
        const bool is_float = infer_expr_type(fns_, fn, e) == NType::Float;
        std::ostringstream s;
        s << (is_float ? "csy_safe_div_f(" : "csy_safe_div_i(")
          << expr(fn, e->kids().left) << ", " << expr(fn, e->kids().right) << ", __err, " << site_id(fn, e->tok) << ")";
        return s.str();
    }

    std::string safe_integer_arithmetic(TokenType op, const std::string& left, const std::string& right,
                                        const std::string& site) {
        const char* helper = op == TokenType::PLUS ? "csy_safe_add_i" :
                             op == TokenType::MINUS ? "csy_safe_sub_i" :
                             op == TokenType::STAR ? "csy_safe_mul_i" : "csy_safe_mod_i";
        return std::string(helper) + "(" + left + ", " + right + ", __err, " + site + ")";
    }

    static std::string float_literal(double v) {
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        std::string s = buf;
        if (s.find_first_of(".eEnN") == std::string::npos) s += ".0";
        return s;
    }

    std::string expr(FnInfo& fn, const ExprPtr& e) {
        switch (e->kind) {
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Bool: return e->bool_val ? "1LL" : "0LL";
            case ExprKind::Float: return float_literal(e->float_val);
            case ExprKind::Ident: return vname(e->name);
            case ExprKind::Unary:
                if (e->op == TokenType::MINUS) {
                    const std::string operand = expr(fn, e->kids().operand);
                    if (infer_expr_type(fns_, fn, e->kids().operand) == NType::Int)
                        return "csy_safe_neg_i(" + operand + ", __err, " + site_id(fn, e->tok) + ")";
                    return "(-(" + operand + "))";
                }
                return "(!(" + expr(fn, e->kids().operand) + "))";
            case ExprKind::Binary: {
                if (e->op == TokenType::SLASH) return "(" + safe_div(fn, e) + ")";
                if ((e->op == TokenType::PLUS || e->op == TokenType::MINUS ||
                     e->op == TokenType::STAR || e->op == TokenType::PERCENT) &&
                    infer_expr_type(fns_, fn, e) == NType::Int) {
                    return safe_integer_arithmetic(e->op, expr(fn, e->kids().left), expr(fn, e->kids().right), site_id(fn, e->tok));
                }
                if (e->op == TokenType::LT || e->op == TokenType::GT || e->op == TokenType::LE ||
                    e->op == TokenType::GE || e->op == TokenType::EQ || e->op == TokenType::NEQ) {
                    const NType lt = infer_expr_type(fns_, fn, e->kids().left);
                    const NType rt = infer_expr_type(fns_, fn, e->kids().right);
                    const bool int_left = lt == NType::Int && rt == NType::Float;
                    const bool int_right = lt == NType::Float && rt == NType::Int;
                    if (int_left || int_right) {
                        const int code = e->op == TokenType::EQ ? 0 : e->op == TokenType::NEQ ? 1 :
                                         e->op == TokenType::LT ? 2 : e->op == TokenType::GT ? 3 :
                                         e->op == TokenType::LE ? 4 : 5;
                        const std::string l = expr(fn, e->kids().left);
                        const std::string r = expr(fn, e->kids().right);
                        if (int_left) return "csy_cmp_mixed(" + l + ", " + r + ", 1, " + std::to_string(code) + ")";
                        return "csy_cmp_mixed(" + r + ", " + l + ", 0, " + std::to_string(code) + ")";
                    }
                }
                const char* op =
                    e->op == TokenType::PLUS ? "+" : e->op == TokenType::MINUS ? "-" :
                    e->op == TokenType::STAR ? "*" : e->op == TokenType::PERCENT ? "%" :
                    e->op == TokenType::LT ? "<" : e->op == TokenType::GT ? ">" :
                    e->op == TokenType::LE ? "<=" : e->op == TokenType::GE ? ">=" :
                    e->op == TokenType::EQ ? "==" : e->op == TokenType::NEQ ? "!=" :
                    e->op == TokenType::AND ? "&&" : "||";
                return "(" + expr(fn, e->kids().left) + " " + op + " " + expr(fn, e->kids().right) + ")";
            }
            case ExprKind::Call: {
                const std::string& name = e->kids().callee->name;
                if (name == kLenCall) {
                    if (!e->aux().native_fallback_func.empty()) {
                        const int fallback = fallback_indices_.at(e->aux().native_fallback_func);
                        return "__fallback(__ctx, " + std::to_string(fallback) + ", " +
                               vname(e->kids().args[0]->name) + ", __err)";
                    }
                    return "len_" + e->kids().args[0]->name;
                }
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (mit->second.kind == MathKind::ToInt) {
                        if (e->kids().args.empty()) return "0LL";
                        const ExprPtr& value = e->kids().args[0];
                        if (infer_expr_type(fns_, fn, value) == NType::Float) {
                            return "csy_safe_to_int_f((double)(" + expr(fn, value) + "), __err, " + site_id(fn, e->tok) + ")";
                        }
                        return expr(fn, value);
                    }
                    if (mit->second.kind == MathKind::Promote2) {
                        NType a = infer_expr_type(fns_, fn, e->kids().args[0]), b = infer_expr_type(fns_, fn, e->kids().args[1]);
                        bool is_float = (a == NType::Float || b == NType::Float);
                        std::string f = (name == "max") ? (is_float ? "csy_fmax" : "csy_max_i")
                                                        : (is_float ? "csy_fmin" : "csy_min_i");
                        return f + "(" + expr(fn, e->kids().args[0]) + ", " + expr(fn, e->kids().args[1]) + ")";
                    }
                    std::string t = mit->second.c_expr_template;
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        std::string ph = "{" + std::to_string(i) + "}";
                        size_t pos = t.find(ph);
                        if (pos != std::string::npos) t.replace(pos, ph.size(), "(double)(" + expr(fn, e->kids().args[i]) + ")");
                    }
                    return "(" + t + ")";
                }
                std::string key;
                callee_key(fns_, fn, e, key);
                const FnInfo& callee = fns_.at(key);
                bool sequence_args = false;
                for (size_t i = 0; i < e->kids().args.size(); i++)
                    if (callee.sig[i] == 'M' && has_dynamic_call_tag(fn, e->kids().args[i])) sequence_args = true;
                if (sequence_args) {
                    const size_t id = temp_id_++;
                    std::ostringstream staged, call;
                    call << fname(callee) << "(";
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        const ExprPtr& arg = e->kids().args[i];
                        const std::string v = "__csy_arg_v_" + std::to_string(id) + "_" + std::to_string(i);
                        const std::string t = "__csy_arg_t_" + std::to_string(id) + "_" + std::to_string(i);
                        switch (callee.sig[i]) {
                            case 'A':
                                staged << " double* " << v << " = " << vname(arg->name) << ";"
                                       << " long long __csy_arg_n_" << id << "_" << i << " = len_" << arg->name << ";";
                                call << v << ", __csy_arg_n_" << id << "_" << i << ", ";
                                break;
                            case 'J':
                                staged << " long long* " << v << " = " << vname(arg->name) << ";"
                                       << " long long __csy_arg_n_" << id << "_" << i << " = len_" << arg->name << ";";
                                call << v << ", __csy_arg_n_" << id << "_" << i << ", ";
                                break;
                            case 'O':
                                staged << " void* " << v << " = " << vname(arg->name) << ";";
                                call << v << ", ";
                                break;
                            case 'I':
                                staged << " long long " << v << " = (long long)(" << expr(fn, arg) << ");";
                                call << v << ", ";
                                break;
                            case 'M':
                                staged << " double " << v << " = (double)(" << expr(fn, arg) << ");"
                                       << " int " << t << " = " << tag_expr(fn, arg) << ";";
                                call << v << ", " << t << ", ";
                                break;
                            default:
                                staged << " double " << v << " = (double)(" << expr(fn, arg) << ");";
                                call << v << ", ";
                                break;
                        }
                    }
                    for (size_t i = 0; i < callee.global_params.size(); i++) {
                        const size_t p = callee.user_param_count + i;
                        const std::string value = vname(callee.global_params[i]);
                        if (callee.sig[p] == 'I') call << "(long long)(" << value << "), ";
                        else call << "(double)(" << value << "), ";
                    }
                    call << "__ctx, __fallback, __depth + 1, __err";
                    if (returns_maybe_int(callee)) call << ", &" << call_tag_name(e);
                    call << ")";
                    return "({" + staged.str() + " " + call.str() + "; })";
                }
                std::ostringstream args;
                for (size_t i = 0; i < e->kids().args.size(); i++) {
                    switch (callee.sig[i]) {
                        case 'A': args << vname(e->kids().args[i]->name) << ", len_" << e->kids().args[i]->name << ", "; break;
                        case 'J': args << vname(e->kids().args[i]->name) << ", len_" << e->kids().args[i]->name << ", "; break;
                        case 'O': args << vname(e->kids().args[i]->name) << ", "; break;
                        case 'I': args << "(long long)(" << expr(fn, e->kids().args[i]) << "), "; break;
                        case 'M': args << "(double)(" << expr(fn, e->kids().args[i]) << "), " << tag_expr(fn, e->kids().args[i]) << ", "; break;
                        default:  args << "(double)(" << expr(fn, e->kids().args[i]) << "), "; break;
                    }
                }
                for (size_t i = 0; i < callee.global_params.size(); i++) {
                    const size_t p = callee.user_param_count + i;
                    const std::string value = vname(callee.global_params[i]);
                    if (callee.sig[p] == 'I') args << "(long long)(" << value << "), ";
                    else args << "(double)(" << value << "), ";
                }
                const std::string tag_arg = returns_maybe_int(callee) ? ", &" + call_tag_name(e) : std::string();
                return fname(callee) + "(" + args.str() + "__ctx, __fallback, __depth + 1, __err" + tag_arg + ")";
            }
            case ExprKind::Index: {
                const std::string& name = e->kids().object->name;
                if (fast_index_.count(e.get())) return vname(name) + "[" + plain_index(e->kids().index) + "]";
                const bool int_array = infer_expr_type(fns_, fn, e->kids().object) == NType::I64Array;
                return std::string(int_array ? "csy_i64_array_get(" : "csy_array_get(") +
                       vname(name) + ", len_" + name + ", (long long)(" +
                       expr(fn, e->kids().index) + "), __err, " + site_id(fn, e->tok) + ")";
            }
            default:
                return "0";
        }
    }

    std::string tag_expr(FnInfo& fn, const ExprPtr& e) {
        if (!e) return "0";
        switch (e->kind) {
            case ExprKind::Int: return "0";
            case ExprKind::Float: return "1";
            case ExprKind::Ident: {
                auto t = fn.local_types.find(e->name);
                if (t == fn.local_types.end() || t->second != NType::Float) return "0";
                return has_dynamic_tag(fn, e->name) ? tag_name(e->name) : "1";
            }
            case ExprKind::Unary:
                return e->op == TokenType::MINUS ? tag_expr(fn, e->kids().operand) : "0";
            case ExprKind::Binary:
                if (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                    e->op == TokenType::SLASH)
                    return "(" + tag_expr(fn, e->kids().left) + " | " + tag_expr(fn, e->kids().right) + ")";
                return "0";
            case ExprKind::Index: return infer_expr_type(fns_, fn, e) == NType::Float ? "1" : "0";
            case ExprKind::Call: {
                const std::string& name = e->kids().callee->name;
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToInt) return "0";
                    if (mit->second.kind != MathKind::Promote2) return "1";
                    return "(" + tag_expr(fn, e->kids().args[0]) + " | " + tag_expr(fn, e->kids().args[1]) + ")";
                }
                std::string key;
                if (!callee_key(fns_, fn, e, key)) return "0";
                const FnInfo& callee = fns_.at(key);
                return returns_maybe_int(callee) ? call_tag_name(e) : (callee.return_type == NType::Float ? "1" : "0");
            }
            default: return "0";
        }
    }
};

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
    if (!e->aux().native_fallback_func.empty() && e->kids().args.size() == 1 && e->kids().args[0] &&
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

std::string hash_hex(const std::string& s) { return hash128_hex(s); }

bool path_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

struct NativeProfile {
    double analysis_ms = 0;
    double c_emit_ms = 0;
    double x64_ms = 0;
    double build_ms = 0;
    double cc_ms = 0;
    double bind_ms = 0;
    size_t variants = 0;
    size_t c_bytes = 0;
    const char* cache = "none";
};

NativeProfile& native_profile() {
    static NativeProfile instance;
    return instance;
}

double profile_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string cache_dir() {
    const char* override_dir = std::getenv("CSY_JIT_CACHE_DIR");
    const std::string dir = (override_dir && *override_dir) ? std::string(override_dir)
                                                            : "/tmp/csy_native_jit-" + std::to_string(::geteuid());
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return {};
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid()) return {};
    if ((st.st_mode & 0077) != 0 && ::chmod(dir.c_str(), 0700) != 0) return {};
    return dir;
}

void prune_cache(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    struct Entry { std::string path; time_t mtime; };
    std::vector<Entry> entries;
    while (struct dirent* de = ::readdir(d)) {
        const std::string name = de->d_name;
        if (name == "." || name == "..") continue;
        const std::string path = dir + "/" + name;
        struct stat st{};
        if (::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) entries.push_back({path, st.st_mtime});
    }
    ::closedir(d);
    const time_t now = ::time(nullptr);
    std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) { return x.mtime > y.mtime; });
    for (size_t i = 0; i < entries.size(); i++) {
        if (now - entries[i].mtime > 14 * 24 * 3600 || i >= 300) ::unlink(entries[i].path.c_str());
    }
}

bool write_file_atomic(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    res::register_temp_path(tmp);
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    bool ok = fd >= 0;
    if (ok) {
        size_t written = 0;
        while (written < content.size()) {
            const ssize_t count = ::write(fd, content.data() + written, content.size() - written);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) { ok = false; break; }
            written += static_cast<size_t>(count);
        }
        ok = ok && ::fsync(fd) == 0;
        ok = ::close(fd) == 0 && ok;
    }
    ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) ::unlink(tmp.c_str());
    res::unregister_temp_path(tmp);
    return ok;
}

bool split_command_words(const std::string& command, std::vector<std::string>& words) {
    std::string word;
    char quote = 0;
    bool escaping = false;
    bool active = false;
    for (char c : command) {
        if (escaping) { word += c; escaping = false; active = true; continue; }
        if (c == '\\' && quote != '\'') { escaping = true; active = true; continue; }
        if (quote) {
            if (c == quote) quote = 0;
            else word += c;
            active = true;
            continue;
        }
        if (c == '\'' || c == '"') { quote = c; active = true; continue; }
        if (c == ' ' || c == '\t' || c == '\n') {
            if (active) { words.push_back(std::move(word)); word.clear(); active = false; }
            continue;
        }
        word += c;
        active = true;
    }
    if (escaping || quote) return false;
    if (active) words.push_back(std::move(word));
    return !words.empty();
}

int run_compiler(const std::vector<std::string>& command, const std::string& error_path) {
    const pid_t child = ::fork();
    if (child < 0) return -1;
    if (child == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGTERM);
        const int err_fd = ::open(error_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (err_fd < 0 || ::dup2(err_fd, STDERR_FILENO) < 0) _exit(126);
        if (err_fd != STDERR_FILENO) ::close(err_fd);
        std::vector<char*> args;
        args.reserve(command.size() + 1);
        for (const auto& part : command) args.push_back(const_cast<char*>(part.c_str()));
        args.push_back(nullptr);
        ::execvp(args[0], args.data());
        _exit(127);
    }
    res::set_active_child(child);
    int status = 0;
    while (::waitpid(child, &status, 0) < 0) {
        if (errno == EINTR) continue;
        res::set_active_child(0);
        return -1;
    }
    res::set_active_child(0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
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
        const std::unordered_map<std::string, X64CodeGen::LoopStat>& stats) {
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
        if (it->second.other_loops > 0 || cyclic_node[i]) disqualified[c] = true;
    }
    std::unordered_set<std::string> chosen;
    for (size_t i = 0; i < n; i++) {
        const size_t c = find(i);
        if (has_vec[c] && !disqualified[c]) chosen.insert(emit_order[i]);
    }
    return chosen;
}
#endif

uint32_t sig_code(const std::string& sig) {
    uint32_t code = 0;
    for (size_t i = 0; i < sig.size(); i++) {
        const uint32_t c = sig[i] == 'I' ? 1u : sig[i] == 'F' ? 2u :
                           sig[i] == 'J' || sig[i] == 'O' ? 0u : 3u;
        code |= c << (2 * i);
    }
    return code;
}

uint16_t opaque_mask(const std::string& sig) {
    uint16_t mask = 0;
    for (size_t i = 0; i < sig.size() && i < 16; i++)
        if (sig[i] == 'O') mask |= static_cast<uint16_t>(1u << i);
    return mask;
}


constexpr size_t kMaxEmbeddedLibrary = 64u * 1024u * 1024u;

std::string build_library(const std::string& c_source, size_t variant_count, std::string& why) {
    const std::string dir = cache_dir();
    if (dir.empty()) { why = "cannot create a private native JIT cache directory"; return {}; }
    const char* cc_env = std::getenv("CC");
    std::vector<std::string> cmd;
    if (!cc_env || !*cc_env) cmd.emplace_back("cc");
    else if (!split_command_words(cc_env, cmd)) { why = "CC has unmatched quoting"; return {}; }
    const std::vector<std::string> flags = {"-O3", "-shared", "-fPIC", "-fno-math-errno", "-ffp-contract=off"};
    std::string key_material = c_source + "\n";
    if (const char* salt = std::getenv("CSY_JIT_CACHE_SALT")) key_material += std::string("salt=") + salt + "\n";
    for (const auto& w : cmd) key_material += w + " ";
    for (const auto& f : flags) key_material += f + " ";
    {
        const std::string& prog = cmd.front();
        bool found = false;
        if (prog.find('/') != std::string::npos) found = ::access(prog.c_str(), X_OK) == 0;
        else if (const char* path = std::getenv("PATH")) {
            std::string p = path;
            size_t start = 0;
            while (start <= p.size() && !found) {
                size_t end = p.find(':', start);
                if (end == std::string::npos) end = p.size();
                const std::string candidate = (end > start ? p.substr(start, end - start) : std::string(".")) + "/" + prog;
                found = ::access(candidate.c_str(), X_OK) == 0;
                start = end + 1;
            }
        }
        if (!found) { why = "no C compiler ('" + prog + "') was found"; return {}; }
    }
    const std::string hash = hash_hex(key_material);
    const std::string so_path = dir + "/" + hash + ".so";
    const std::string c_path = dir + "/" + hash + ".c";

    bool cache_valid = false;
    if (path_exists(so_path)) {
        std::ifstream cached(c_path, std::ios::binary);
        if (cached) {
            std::ostringstream contents;
            contents << cached.rdbuf();
            cache_valid = contents.str() == c_source;
        }
        if (!cache_valid) ::unlink(so_path.c_str());
    }
    if (cache_valid) { native_profile().cache = "hit"; dbg("using cached native build: " + so_path); return so_path; }
    native_profile().cache = "miss";

    if (!write_file_atomic(c_path, c_source)) { why = "failed to write generated C source to " + c_path; return {}; }
    fprintf(stderr, "[csy] compiling %zu native variant(s) (first run, cached after)...\n", variant_count);
    const std::string tmp_so = so_path + ".tmp" + std::to_string(::getpid());
    res::register_temp_path(tmp_so);
    std::vector<std::string> full = cmd;
    full.insert(full.end(), flags.begin(), flags.end());
    full.insert(full.end(), {"-o", tmp_so, c_path, "-lm"});
    const double cc_started = profile_now_ms();
    const int rc = run_compiler(full, dir + "/" + hash + ".err");
    native_profile().cc_ms = profile_now_ms() - cc_started;
    if (rc != 0 || ::rename(tmp_so.c_str(), so_path.c_str()) != 0) {
        ::unlink(tmp_so.c_str());
        res::unregister_temp_path(tmp_so);
        why = rc == 127 ? "no C compiler ('" + cmd.front() + "') was found"
                        : "native compile failed (rc=" + std::to_string(rc) + "), see " + dir + "/" + hash + ".err";
        return {};
    }
    res::unregister_temp_path(tmp_so);
    prune_cache(dir);
    return so_path;
}

bool bind_library(const std::string& so_path, IRModule& ir, int& loaded, std::string& why,
                  const std::vector<NativeSite>* provided_sites = nullptr) {
    void* lib = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) { why = std::string("dlopen failed: ") + dlerror(); return false; }
    const EntryRow* table = static_cast<const EntryRow*>(dlsym(lib, "csy_entry_table"));
    const int* count = static_cast<const int*>(dlsym(lib, "csy_entry_count"));
    const GlobalRow* global_table = static_cast<const GlobalRow*>(dlsym(lib, "csy_global_table"));
    const int* global_count = static_cast<const int*>(dlsym(lib, "csy_global_count"));
    if (!table || !count) { why = "compiled library has no entry table"; return false; }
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
        case ExprKind::Int:
        case ExprKind::Float:
            return true;
        case ExprKind::Ident:
            return possible_globals.count(e->name) != 0;
        case ExprKind::Unary:
            return e->op == TokenType::MINUS && numeric_module_expr(e->kids().operand, possible_globals);
        case ExprKind::Binary:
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
        return "reads the module-level variable '" + name + "' (not proven numeric at every module assignment site)";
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
            case ExprKind::Bool:
            case ExprKind::None: fail("uses a bool or none value"); break;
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
                    else fail("has a bare call or output statement (e.g. bc::out, push): side effects stay interpreted");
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
            case ExprKind::Int: return 'I';
            case ExprKind::Float: return 'F';
            case ExprKind::Ident: return guess_type(e->name, at, depth);
            case ExprKind::Unary: return e->op == TokenType::MINUS ? guess_expr(e->kids().operand, at, depth) : 0;
            case ExprKind::Binary: {
                const char a = guess_expr(e->kids().left, at, depth), b = guess_expr(e->kids().right, at, depth);
                if (!a || !b) return 0;
                if (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                    e->op == TokenType::SLASH)
                    return (a == 'F' || b == 'F') ? 'F' : 'I';
                if (e->op == TokenType::PERCENT) return (a == 'I' && b == 'I') ? 'I' : 0;
                return 0;
            }
            case ExprKind::Call: {
                if (!e->kids().callee || e->kids().callee->kind != ExprKind::Ident) return 0;
                auto mit = math_whitelist().find(e->kids().callee->name);
                if (mit == math_whitelist().end()) return 0;
                if (mit->second.kind == MathKind::Pred1) return 'I';
                if (mit->second.kind == MathKind::ToInt) return 'I';
                if (mit->second.kind != MathKind::Promote2) return 'F';
                if (e->kids().args.size() != 2) return 0;
                const char a = guess_expr(e->kids().args[0], at, depth), b = guess_expr(e->kids().args[1], at, depth);
                if (!a || !b) return 0;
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
    for (const auto& s : mod.body) {
        if (s->kind != StmtKind::FuncDecl) continue;
        if (s->aux().func_name.empty()) continue;
        if (s->aux().func_name[0] == '$') { report.interpreted_only++; continue; }
        FnInfo info;
        info.decl = s.get();
        info.param_names = s->aux().params;
        info.user_param_count = s->aux().params.size();
        std::unordered_set<std::string> params(s->aux().params.begin(), s->aux().params.end());
        find_array_params_stmts(s->body, params, info.array_params);
        find_opaque_params_stmts(s->body, params, info.opaque_params);
        for (const auto& name : info.array_params) info.opaque_params.erase(name);
        fns.emplace(s->aux().func_name, std::move(info));
        decl_order.push_back(s->aux().func_name);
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

    const std::unordered_set<std::string> bool_functions = compute_bool_functions(fns);
    BoolFunctionScope bool_scope(&bool_functions);
    EligibilityScanner scanner(fns);
    for (auto& [name, fn] : fns) {
        if (fn.param_names.size() > kMaxNativeParams) {
            fn.why_syntax = "has more than " + std::to_string(kMaxNativeParams) + " parameters";
        } else if (!scanner.scan(fn)) {
            fn.why_syntax = scanner.why();
        } else if (has_bare_return(fn.decl->body)) {
            fn.why_syntax = "has a bare 'rt;' (returns none)";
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
                const auto& dep_reads = fns.at(dep).global_params;
                reads.insert(dep_reads.begin(), dep_reads.end());
            }
            std::vector<std::string> sorted(reads.begin(), reads.end());
            std::sort(sorted.begin(), sorted.end());
            if (sorted != fn.global_params) { fn.global_params = std::move(sorted); eligibility_changed = true; }
        }
        for (auto it = eligible.begin(); it != eligible.end();) {
            FnInfo& fn = fns.at(*it);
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
    InstMap bases;
    for (const auto& name : eligible) { bases.emplace(name, fns.at(name)); bases.at(name).eligible = true; }

    InstMap insts;
    std::vector<std::string> creation_order;
    TypeInferer inferer(insts, bases, creation_order);
    std::unordered_set<std::string> root_keys;
    auto root_signature = [&](const FnInfo& base, unsigned scalar_mask, unsigned array_mask) {
        std::string sig;
        size_t scalar_bit = 0, array_bit = 0;
        for (const auto& p : base.param_names) {
            if (base.array_params.count(p)) sig += ((array_mask >> array_bit++) & 1u) ? 'J' : 'A';
            else if (base.opaque_params.count(p)) sig += 'O';
            else sig += ((scalar_mask >> scalar_bit++) & 1u) ? 'F' : 'I';
        }
        return sig;
    };
    auto root_signatures = [&](const FnInfo& base, unsigned scalar_mask) {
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
        for (unsigned mask : masks) signatures.push_back(root_signature(base, scalar_mask, mask));
        return signatures;
    };
    for (const auto& name : decl_order) {
        if (!bases.count(name)) continue;
        for (const auto& sig : root_signatures(bases.at(name), 0)) {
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
            for (const auto& sig : root_signatures(base, m)) {
                if (insts.size() >= kMaxInstances / 2) break;
                const std::string key = inferer.ensure(name, sig);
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
    inferer.run();
    if (inferer.overflowed()) dbg("native variant limit reached; some call chains stay interpreted");

    for (auto& [key, fn] : insts) {
        std::string why;
        if (!always_returns(fn.decl->body)) why = "does not return on every control path";
        else if (!instance_expressions_ok(insts, fn, why)) {}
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
        if (fn.sig.find('M') != std::string::npos) continue;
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
            if (fn.base_name == name && !fn.valid) return fn.why_invalid + " [variant " + fn.sig + "]";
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
    std::unordered_set<std::string> own_keys;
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
            if (x64_ok && !x64_forced) own_keys = own_backend_components(insts, emit_order, x64gen.loop_stats());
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
            if (d.find("own x86-64 backend") == std::string::npos) d += "; runs on the own x86-64 backend (vectorised element-wise loop)";
        }
        std::string list;
        for (const auto& nme : names) list += (list.empty() ? "" : ", ") + nme;
        dbg("backend choice: own x86-64 backend for " + std::to_string(own_keys.size()) + " variant(s) with proven vectorisable loops (" +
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
        fill_report(compiled_detail, variant_reason);
        if (mode == NativeMode::Run) {
            int loaded = 0;
            std::string load_why;
            if (!x64_load(x64_image, ir, loaded, load_why)) { dbg(load_why); return false; }
            dbg("native fast path active (own x86-64 backend): " + std::to_string(loaded) + " variant(s)");
        }
        report.library_ready = true;
        report.status = std::string(mode == NativeMode::Run ? "native fast path active" : "native code built and embedded") +
                        " (own x86-64 backend" + (reason.empty() ? "" : ": " + reason) + ")";
        return true;
#else
        (void)reason;
        return false;
#endif
    };
    if (x64_forced && use_x64("forced by CSY_NATIVE_BACKEND=x64")) return report;
    if (all_own && use_x64("every native function has a proven vectorisable loop")) return report;
    const double build_started = profile_now_ms();
    const std::string so_path = build_library(c_library_use, c_variant_count, why);
    native_profile().build_ms = profile_now_ms() - build_started;
    if (so_path.empty()) {
        if (use_x64(why)) return report;
        dbg(why + " - falling back to fully interpreted for all functions in this program");
        std::unordered_map<std::string, std::string> none;
        fill_report(none, [&](const std::string&) { return "compiled to C, but not built: " + why; });
        report.status = why;
        return report;
    }
    report.library_ready = true;
    if (embed_library) {
        std::ifstream in(so_path, std::ios::binary);
        std::ostringstream bytes;
        bytes << in.rdbuf();
        if (in && bytes.str().size() <= kMaxEmbeddedLibrary) {
            ir.native_library = bytes.str();
            ir.native_site_rows = site_rows_use;
        }
        else dbg("library too large to embed; object will carry the C source only");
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
    if (!own_keys.empty()) report.status += " (own x86-64 backend for functions with vectorisable loops)";
    return report;
}

}


namespace {

class BcCallRewriter {
public:
    explicit BcCallRewriter(const std::vector<StmtPtr>& body) {
        for (const auto& s : body) collect_stmt(s);
        if (aliases_.empty()) return;
        for (const auto& s : body) rewrite_stmt(s);
    }
    BcCallRewriter(const BcCallRewriter&) = delete;
    BcCallRewriter& operator=(const BcCallRewriter&) = delete;
    ~BcCallRewriter() {
        for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) it->first->kids_mut().callee = it->second;
    }

private:
    std::unordered_set<std::string> aliases_;
    std::unordered_set<std::string> declared_;
    std::vector<std::pair<Expr*, ExprPtr>> saved_;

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

    void rewrite_stmt(const StmtPtr& s) {
        if (!s) return;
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
            (math_whitelist().count(e->kids().callee->name) || e->kids().callee->name == "len") && !declared_.count(e->kids().callee->name)) {
            ExprPtr bare = make_expr(ExprKind::Ident, e->kids().callee->tok);
            bare->name = e->kids().callee->name == "len" ? std::string(kLenCall) : e->kids().callee->name;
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
    BcCallRewriter rewrite(mod.body);
    NativeReport report = try_native_compile_impl(mod, ir, mode, embed_library);
    if (std::getenv("CSY_PROFILE")) {
        const NativeProfile& p = native_profile();
        std::fprintf(stderr,
                     "[csy-profile] native total_ms=%.3f analysis_ms=%.3f c_emit_ms=%.3f x64_ms=%.3f build_ms=%.3f cc_ms=%.3f "
                     "bind_ms=%.3f cache=%s variants=%zu c_bytes=%zu\n",
                     profile_now_ms() - started, p.analysis_ms, p.c_emit_ms, p.x64_ms, p.build_ms, p.cc_ms, p.bind_ms,
                     p.cache, p.variants, p.c_bytes);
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
        const std::string dir = cache_dir();
        if (!dir.empty()) {
            const std::string path = dir + "/obj-" + hash_hex(ir.native_library) + ".so";
            struct stat st{};
            const bool present = ::stat(path.c_str(), &st) == 0 && static_cast<size_t>(st.st_size) == ir.native_library.size();
            if (present || write_file_atomic(path, ir.native_library)) {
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
    }
#ifdef CSY_HAVE_X64_BACKEND
    if (!ir.native_x64.empty()) {
        x64::Image image;
        std::string x64_why;
        if (!x64_parse(ir.native_x64, image)) {
            dbg("embedded machine-code image is malformed; ignoring it");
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
        const std::string so = build_library(ir.native_c_source, 0, why);
        if (!so.empty() && bind_library(so, ir, loaded, why) && loaded > 0) {
            loaded += supplement_from_embedded_x64(ir);
            say("native fast path active from the embedded C source: " + std::to_string(loaded) + " variant(s)");
            return static_cast<size_t>(loaded);
        }
        for (auto& f : ir.functions) f.native_variants.clear();
    }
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

static std::string display_name(const std::string& n) {
    if (n.compare(0, 7, "__loop_") == 0) return "top-level loop";
    if (n.compare(0, 7, "__csy_u") == 0) {
        const size_t us = n.find('_', 7);
        if (us != std::string::npos && us + 1 < n.size()) return n.substr(us + 1);
    }
    return n;
}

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
