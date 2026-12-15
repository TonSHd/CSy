#include <cstdio>
static long long gcd(long long a, long long b) {
    while (b != 0) { long long t = a % b; a = b; b = t; }
    return a;
}
int main() {
    long long c = 0;
    for (long long i = 0; i < 6000; i++)
        for (long long j = 0; j < 6000; j++)
            if ((i * j) % 7 == 3) c++;
    long long s = 0;
    for (long long i = 0; i < 2500; i++)
        for (long long j = 0; j < 2500; j++) s += gcd(i + 1, j + 1);
    std::printf("%lld\n%lld\n", c, s);
}
