#pragma once
#include <cstddef>
#include <string>

namespace csy {

class VM;

struct BuiltinArity {
    size_t min_args;
    size_t max_args;
};

bool builtin_arity_of(const std::string& name, BuiltinArity& out);
std::string builtin_arity_text(const BuiltinArity& arity);
void install_builtin_arity_checks(VM& vm);

}
