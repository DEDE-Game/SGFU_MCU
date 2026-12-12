#pragma once
#include <vector>
#include <array>
#include <cmath>
#include <numeric>
#include <algorithm>

namespace MCU3Math {

using Mat2 = std::array<std::array<double, 2>, 2>;
using Vec2 = std::array<double, 2>;

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
}

inline double frob_norm(const Mat2& A) {
    double s = A[0][0] * A[0][0] + A[0][1] * A[0][1]
             + A[1][0] * A[1][0] + A[1][1] * A[1][1];
    return std::sqrt(s);
}

inline double frob_dist(const Mat2& A, const Mat2& B) {
    double s = (A[0][0] - B[0][0]) * (A[0][0] - B[0][0])
             + (A[0][1] - B[0][1]) * (A[0][1] - B[0][1])
             + (A[1][0] - B[1][0]) * (A[1][0] - B[1][0])
             + (A[1][1] - B[1][1]) * (A[1][1] - B[1][1]);
    return std::sqrt(s);
}

inline double mat2_cosine(const Mat2& A, const Mat2& B) {
    double dot = A[0][0] * B[0][0] + A[0][1] * B[0][1]
               + A[1][0] * B[1][0] + A[1][1] * B[1][1];
    double na = frob_norm(A);
    double nb = frob_norm(B);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot / (na * nb);
}

inline double pearson_corr(const std::vector<double>& x, const std::vector<double>& y) {
    size_t n = x.size();
    if (n < 2) return 0.0;
    double mx = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(n);
    double my = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(n);
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    double den = std::sqrt(dx2 * dy2);
    return (den < 1e-14) ? 0.0 : (num / den);
}

struct AdamScalar {
    double m = 0.0, v = 0.0;
    void step(double& param, double grad, double lr, int t) {
        constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        m = b1 * m + (1.0 - b1) * grad;
        v = b2 * v + (1.0 - b2) * grad * grad;
        double mh = m / (1.0 - std::pow(b1, t));
        double vh = v / (1.0 - std::pow(b2, t));
        param -= lr * mh / (std::sqrt(vh) + eps);
    }
};

} // namespace MCU3Math