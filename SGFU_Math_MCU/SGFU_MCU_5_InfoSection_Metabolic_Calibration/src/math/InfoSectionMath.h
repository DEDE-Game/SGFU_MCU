#pragma once
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <array>
#include <random>

namespace MCU5Math {

inline double compute_mse(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double e = a[i] - b[i];
        s += e * e;
    }
    return s / static_cast<double>(a.size());
}

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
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

// 通用正交探针池候选结构（无任何特定函数泄题）
struct OrthogonalProbePool {
    struct Probe {
        double w;
        double b;
        double eval(double x) const { return std::tanh(w * x + b); }
    };
    std::vector<Probe> pool;

    static OrthogonalProbePool create_standard_pool() {
        OrthogonalProbePool opp;
        // 覆盖多尺度对称与非对称基底
        const double ws[4] = { 1.0, 2.0, 3.5, 5.0 };
        const double bs[3] = { -0.5, 0.0, 0.5 };
        for (double w : ws) {
            for (double b : bs) {
                opp.pool.push_back({ w, b });
            }
        }
        return opp;
    }

    // 样本拆分无偏 Z 统计量检验：W1 搜索最优候选，W2 评估独立 Z 分数
    double evaluate_sample_split_z(const std::vector<double>& r, const std::vector<double>& x) const {
        size_t N = r.size();
        if (N < 20) return 0.0;
        size_t half = N / 2;

        // 1. 在 W1 上搜索相关性最大的候选探针 k*
        int best_k = 0;
        double best_corr = -1.0;
        for (size_t k = 0; k < pool.size(); ++k) {
            double sum_rg = 0.0, sum_r2 = 0.0, sum_g2 = 0.0;
            for (size_t i = 0; i < half; ++i) {
                double g_val = pool[k].eval(x[i]);
                sum_rg += r[i] * g_val;
                sum_r2 += r[i] * r[i];
                sum_g2 += g_val * g_val;
            }
            double rho = std::abs(sum_rg) / std::sqrt((sum_r2 + 1e-12) * (sum_g2 + 1e-12));
            if (rho > best_corr) {
                best_corr = rho;
                best_k = static_cast<int>(k);
            }
        }

        // 2. 在完全独立的留出集 W2 上计算无量纲相关比与高斯标准分
        double sum_rg = 0.0, sum_r2 = 0.0, sum_g2 = 0.0;
        for (size_t i = half; i < N; ++i) {
            double g_val = pool[best_k].eval(x[i]);
            sum_rg += r[i] * g_val;
            sum_r2 += r[i] * r[i];
            sum_g2 += g_val * g_val;
        }
        double rho_w2 = std::abs(sum_rg) / std::sqrt((sum_r2 + 1e-12) * (sum_g2 + 1e-12));
        return std::sqrt(static_cast<double>(N - half)) * rho_w2;
    }
};

// 探针网格零均值规范化：保证中心函数在探针域零均值，防止特异偏置渗透进语义核心
inline void zero_mean_normalize(std::vector<double>& f_vals) {
    if (f_vals.empty()) return;
    double sum = std::accumulate(f_vals.begin(), f_vals.end(), 0.0);
    double mean = sum / static_cast<double>(f_vals.size());
    for (double& v : f_vals) v -= mean;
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

inline std::vector<double> make_probe_grid(size_t points = 64) {
    std::vector<double> grid(points);
    for (size_t i = 0; i < points; ++i) {
        grid[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(points - 1);
    }
    return grid;
}

} // namespace MCU5Math