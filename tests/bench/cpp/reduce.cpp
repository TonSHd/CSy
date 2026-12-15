#include <cstdio>
#include <vector>
int main() {
    const long long n = 2000000;
    std::vector<double> a(n), b(n);
    std::vector<long long> v(n);
    for (long long i = 0; i < n; i++) a[i] = (i % 13) * 0.25 + 0.5;
    for (long long i = 0; i < n; i++) b[i] = (i % 13) * 0.25 + 0.5;
    for (long long i = 0; i < n; i++) v[i] = i % 1000;
    double total = 0.0;
    for (int r = 0; r < 20; r++) {
        double s = 0.0;
        for (long long i = 0; i < n; i++) s += a[i] * b[i];
        total += s;
    }
    long long t = 0;
    for (int r = 0; r < 20; r++)
        for (long long i = 0; i < n; i++) t += v[i];
    std::printf("%.17g\n%lld\n", total, t);
}
