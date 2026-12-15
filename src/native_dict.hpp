#pragma once

namespace csy {

// Value hints used by guarded dictionary reads. Arguments still pass an
// ordinary runtime Value pointer. Unknown first values use the integer hint.
enum class NativeDictKind : long long { Int, Float, Bool, String, Dict, None, Vector };
inline constexpr char native_dict_signatures[] = "DGTHK";

} // namespace csy
