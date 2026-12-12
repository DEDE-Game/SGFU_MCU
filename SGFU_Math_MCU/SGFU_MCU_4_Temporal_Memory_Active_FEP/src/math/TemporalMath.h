#pragma once
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>

namespace MCU4Math {

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
}

// 标准正态累积分布函数 Phi(x)
inline double normal_cdf(double x) {
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    return 0.5 * std::erfc(-x * inv_sqrt2);
}

// 给定先验 p0 >= 0.5 与探测观测噪声 sigma_o，计算阶段2贝叶斯最优判决阈值 tau*
// 使得 P(theta=+1 | o) > 0.5 <=> o > tau*
inline double bayes_probe_threshold(double p0, double sigma_o) {
    double p = std::min(0.999999, std::max(0.5, p0));
    return 0.5 * sigma_o * sigma_o * std::log((1.0 - p) / p);
}

// 探测动作的精确毛期望回报（不含代价 c）
inline double bayes_probe_gross_value(double p0, double sigma_o) {
    double tau = bayes_probe_threshold(p0, sigma_o);
    double acc_pos = 1.0 - 2.0 * normal_cdf((tau - 1.0) / sigma_o);
    double acc_neg = 1.0 - 2.0 * normal_cdf((-1.0 - tau) / sigma_o);
    return p0 * acc_pos + (1.0 - p0) * acc_neg;
}

// 解析相变边界 c*(p0)：当且仅当 c < c*(p0) 时，贝叶斯最优策略应选择 PROBE
inline double bayes_critical_cost(double p0, double sigma_o) {
    double v_passive = 2.0 * p0 - 1.0;
    double v_probe_gross = bayes_probe_gross_value(p0, sigma_o);
    return v_probe_gross - v_passive;
}

inline double bayes_optimal_return(double p0, double c, double sigma_o) {
    double v_passive = 2.0 * p0 - 1.0;
    double v_probe = bayes_probe_gross_value(p0, sigma_o) - c;
    return std::max(v_passive, v_probe);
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

inline double compute_mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    double s = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        double e = y_true[i] - y_pred[i];
        s += e * e;
    }
    return s / static_cast<double>(y_true.size());
}

} // namespace MCU4Math