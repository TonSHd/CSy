#include <cstdio>
static long long f(long long x) { return x * x % 7 + 1; }
int main() {
    long long total = 0;
    for (long long i = 0; i < 3000000; i++) total += f(i);
    std::printf("%lld\n", total);
}
