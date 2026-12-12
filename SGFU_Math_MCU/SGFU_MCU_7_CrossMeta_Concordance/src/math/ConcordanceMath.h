#pragma once
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>

namespace MCU7Math {

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
}

inline double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    double denom = std::sqrt(na * nb);
    return (denom < 1e-12) ? 0.0 : (dot / denom);
}

inline double mean_sq(const std::vector<double>& a) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (double v : a) s += v * v;
    return s / static_cast<double>(a.size());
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

} // namespace MCU7Math