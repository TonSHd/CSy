#pragma once

#include "value.hpp"

#include <cstddef>
#include <vector>

namespace csy {
class VM;
void register_ai_tensor_builtins(VM& vm);
Value ai_make_tensor(Value data, const std::vector<std::size_t>& shape, bool requires_grad = false);
}
