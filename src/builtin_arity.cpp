#include "builtin_arity.hpp"
#include "vm.hpp"
#include "value.hpp"
#include <stdexcept>
#include <unordered_map>

namespace csy {

namespace {

const std::unordered_map<std::string, BuiltinArity>& arity_table() {
    static const std::unordered_map<std::string, BuiltinArity> table = [] {
        std::unordered_map<std::string, BuiltinArity> t;
        auto fixed = [&](std::initializer_list<const char*> names, size_t count) {
            for (const char* name : names) t[name] = {count, count};
        };
        auto range = [&](std::initializer_list<const char*> names, size_t lo, size_t hi) {
            for (const char* name : names) t[name] = {lo, hi};
        };
        fixed({"PI", "E", "time", "time_ns", "args"}, 0);
        fixed({"sin", "cos", "tan", "asin", "acos", "atan", "sqrt", "exp", "log", "log2", "log10", "floor", "ceil",
               "abs", "sign", "sigmoid", "relu", "tanh", "sigmoid_deriv", "relu_deriv", "tanh_deriv",
               "isnan", "isinf", "len", "typeof", "str", "int", "float", "bool", "upper", "lower", "trim",
               "chars", "ord", "chr", "shape", "keys", "values", "reverse", "copy", "eye", "sleep",
               "getenv", "file_exists", "read_file", "transpose", "sum_cols"}, 1);
        fixed({"atan2", "pow", "repeat", "find", "contains", "has", "starts_with", "ends_with", "index_of", "at",
               "dict_merge", "write_file", "append_file"}, 2);
        fixed({"replace", "clamp"}, 3);
        range({"substr"}, 1, 3);
        range({"split", "join"}, 1, 2);
        range({"zeros", "ones"}, 1, 2);
        range({"exit"}, 0, 1);
        fixed({"seed"}, 1);
        return t;
    }();
    return table;
}

}

bool builtin_arity_of(const std::string& name, BuiltinArity& out) {
    const auto& table = arity_table();
    const auto it = table.find(name);
    if (it == table.end()) return false;
    out = it->second;
    return true;
}

std::string builtin_arity_text(const BuiltinArity& arity) {
    auto plural = [](size_t n) { return std::to_string(n) + (n == 1 ? " argument" : " arguments"); };
    if (arity.min_args == arity.max_args) return plural(arity.min_args);
    return std::to_string(arity.min_args) + " or " + plural(arity.max_args);
}

void install_builtin_arity_checks(VM& vm) {
    auto& table = vm.builtins_table();
    for (const auto& entry : arity_table()) {
        auto it = table.find(entry.first);
        if (it == table.end()) continue;
        BuiltinFn inner = it->second;
        const BuiltinArity arity = entry.second;
        const std::string name = entry.first;
        it->second = [inner, arity, name](VM& host, std::vector<Value>& args) -> Value {
            if (args.size() < arity.min_args || args.size() > arity.max_args)
                throw std::runtime_error("bc::" + name + " takes " + builtin_arity_text(arity) + " but got " +
                                         std::to_string(args.size()));
            return inner(host, args);
        };
    }
}

}
