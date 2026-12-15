#pragma once
#include "value.hpp"
namespace csy {
// Nested vector signatures encode the leaf hint for two or three dimensions.
// 'v' is the legacy integer-row hint. Three bits per argument distinguish the
// other shapes without changing the two-bit scalar/array dispatch encoding.
inline constexpr char native_nested_signatures[] = "vwquxy";
inline constexpr char native_tagged_signatures[] = "ajbvwquxys";
inline unsigned native_nested_shape(char signature) {
    for (unsigned i = 1; i < sizeof(native_nested_signatures) - 1; ++i)
        if (signature == native_nested_signatures[i]) return i;
    return 0;
}

// Stable for one native invocation; refresh after any vector growth. Borrowed
// owners refer to invocation arguments; newly allocated owners live in the
// invocation's arena. A vector result is this view pointer, and the VM copies
// *owner into its result before destroying the arena. Native code never frees
// owners or element storage. Aliases share a view and therefore see growth.
// Runtime callback operations: -1 journals a Value slot; -4 creates a view
// (returned as intptr_t). Append captures begin with const Value* owner, followed
// by: -2 long long, -3 double, -5 long long bool, -6 const NativeVectorView*,
// -7 const char* and size_t byte length, or -8 an unused long long for none.
// Captures are invocation-local; the callback copies payload ownership before
// returning. Code 14 requests rollback and VM retry at an allocation/type limit.
// Indexed callbacks use {const NativeVectorView* view; long long index;}:
// -9 retains and returns a nested vector view, -10 reads a bool. Setters add a
// long long payload: -11 boxes a bool, -12 decodes an intptr_t vector view.
// Setters normalize negative indices after RHS evaluation and journal the old
// Value before replacing it. Retained children survive parent-slot replacement.
struct NativeVectorView {
    Value* data;
    long long length;
    const Value* owner;
};
}
