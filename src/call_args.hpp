#pragma once
#include "project.hpp"
#include <string>
#include <vector>

namespace csy {
bool expand_call_arguments(std::vector<SourceUnit>& units, std::string& error);
}
