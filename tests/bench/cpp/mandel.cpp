#include <cstdio>
int main() {
    const long long w = 700, h = 400, maxit = 200;
    long long inside = 0;
    for (long long py = 0; py < h; py++)
        for (long long px = 0; px < w; px++) {
            double x0 = px * 3.5 / w - 2.5, y0 = py * 2.0 / h - 1.0, x = 0.0, y = 0.0;
            long long it = 0;
            while (x * x + y * y <= 4.0 && it < maxit) {
                double t = x * x - y * y + x0;
                y = 2.0 * x * y + y0;
                x = t;
                it++;
            }
            if (it == maxit) inside++;
        }
    std::printf("%lld\n", inside);
}
