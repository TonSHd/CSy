#include <cstdio>
#include <vector>
int main() {
    const long long n = 300, m = n * n;
    std::vector<double> a(m), b(m), c(m);
    for (long long i = 0; i < m; i++) a[i] = (i % 17) * 0.5 + 1.0;
    for (long long i = 0; i < m; i++) b[i] = (i % 17) * 0.5 + 1.0;
    for (long long i = 0; i < n; i++)
        for (long long j = 0; j < n; j++) {
            double s = 0.0;
            for (long long k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];
            c[i * n + j] = s;
        }
    double t = 0.0;
    for (long long i = 0; i < m; i++) t += c[i];
    std::printf("%.17g\n", t);
}
