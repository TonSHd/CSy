#pragma once
#include <climits>

// Keep checked integer semantics identical in generated C and the x64 helper.
#define CSY_NATIVE_NUMERIC_CODE \
static long long csy_numeric_error(int* err, int code, int site) { \
    if (!*err) { *err = code | (site << 8); } return 0; \
} \
static long long csy_numeric_i(long long a, long long b, int op, int* err, int site) { \
    if (*err) return 0; \
    switch (op) { \
    case 0: { \
        if (b < 0) return csy_numeric_error(err, 15, site); \
        long long r = 1; \
        while (b) { \
            if ((b & 1) && __builtin_mul_overflow(r, a, &r)) return csy_numeric_error(err, 16, site); \
            b >>= 1; \
            if (b && __builtin_mul_overflow(a, a, &a)) return csy_numeric_error(err, 16, site); \
        } \
        return r; \
    } \
    case 1: { \
        if (!b) return csy_numeric_error(err, 17, site); \
        if (a == LLONG_MIN && b == -1) return csy_numeric_error(err, 18, site); \
        long long q = a / b; \
        if (a % b && ((a < 0) != (b < 0))) --q; \
        return q; \
    } \
    case 2: return a & b; \
    case 3: return a | b; \
    case 4: return a ^ b; \
    case 5: { \
        if (b < 0 || b > 62) return csy_numeric_error(err, 19, site); \
        long long r = (long long)((unsigned long long)a << b); \
        if ((r >> b) != a) return csy_numeric_error(err, 21, site); \
        return r; \
    } \
    case 6: \
        if (b < 0 || b > 63) return csy_numeric_error(err, 20, site); \
        return a >> b; \
    case 7: return ~a; \
    case 8: \
        if (!b) return csy_numeric_error(err, 1, site); \
        if (a == LLONG_MIN && b == -1) return csy_numeric_error(err, 9, site); \
        return a / b; \
    default: \
        if (!b) return csy_numeric_error(err, 12, site); \
        if (a == LLONG_MIN && b == -1) return 0; \
        return a % b; \
    } \
}
CSY_NATIVE_NUMERIC_CODE
#define CSY_NUMERIC_STRINGIFY_INNER(...) #__VA_ARGS__
#define CSY_NUMERIC_STRINGIFY(...) CSY_NUMERIC_STRINGIFY_INNER(__VA_ARGS__)
static const char* const kNativeNumericSource = CSY_NUMERIC_STRINGIFY(CSY_NATIVE_NUMERIC_CODE);
#undef CSY_NUMERIC_STRINGIFY
#undef CSY_NUMERIC_STRINGIFY_INNER
#undef CSY_NATIVE_NUMERIC_CODE
