#pragma once

#include <random>

namespace csy {

class VM;
void register_extended_builtins(VM& vm);
std::mt19937_64& shared_rng();

}

