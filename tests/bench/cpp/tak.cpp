#include <cstdio>
static long long tak(long long x, long long y, long long z) {
    if (y < x) return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y));
    return z;
}
static long long is_odd(long long n);
static long long is_even(long long n) { if (n == 0) return 1; return is_odd(n - 1); }
static long long is_odd(long long n) { if (n == 0) return 0; return is_even(n - 1); }
int main() {
    std::printf("%lld\n", tak(24, 16, 8));
    long long c = 0;
    for (long long i = 0; i < 400000; i++) if (is_even(i % 200) == 1) c++;
    std::printf("%lld\n", c);
}
