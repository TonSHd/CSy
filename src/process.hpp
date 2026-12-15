#pragma once

#include "project.hpp"
#include <string>
#include <vector>

namespace csy {

class VM;

bool approve_process_calls(std::vector<SourceUnit>& units,
                          const std::string& project_root,
                          std::string& error);
bool process_call_is_approved(const std::string& project_root,
                              const std::string& site_key,
                              const std::string& location,
                              bool prompt,
                              std::string& error);
void process_bind_object(const std::string& image_hash);
bool process_record_object_approvals(const std::string& object_path, std::string& error);
void register_process_builtins(VM& vm);

}
