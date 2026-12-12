#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <array>

namespace MCU2Math {

inline double dot2(const std::array<double, 2>& a, const std::array<double, 2>& b) {
    return a[0] * b[0] + a[1] * b[1];
}

inline double dot4(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline double norm2_sq(const std::array<double, 2>& a) {
    return a[0] * a[0] + a[1] * a[1];
}

inline double norm4_sq(const std::array<double, 4>& a) {
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
}

// 4D 统一空间 H = V1 (+) V2 的正交嵌入/投影基底矩阵：Q = [T1 | T2] in O(4)
struct OrthogonalSpaceBasis {
    // T1[:, col] 为 V1 的第 col 个标准正交基，T2[:, col] 为 V2 的第 col 个标准正交基
    std::array<std::array<double, 4>, 2> T1{};
    std::array<std::array<double, 4>, 2> T2{};

    static OrthogonalSpaceBasis create_random_orthonormal(unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::array<std::array<double, 4>, 4> cols{};

        for (int c = 0; c < 4; ++c) {
            while (true) {
                for (int r = 0; r < 4; ++r) cols[c][r] = nd(rng);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int prev = 0; prev < c; ++prev) {
                        double proj = dot4(cols[c], cols[prev]);
                        for (int r = 0; r < 4; ++r) cols[c][r] -= proj * cols[prev][r];
                    }
                }
                double n = std::sqrt(norm4_sq(cols[c]));
                if (n > 1e-6) {
                    for (int r = 0; r < 4; ++r) cols[c][r] /= n;
                    break;
                }
            }
        }
        OrthogonalSpaceBasis basis;
        basis.T1[0] = cols[0];
        basis.T1[1] = cols[1];
        basis.T2[0] = cols[2];
        basis.T2[1] = cols[3];
        return basis;
    }

    // 统一编码 Phi(x1, x2) = T1 * x1 + T2 * x2 in R^4
    std::array<double, 4> embed(const std::array<double, 2>& x1, const std::array<double, 2>& x2) const {
        std::array<double, 4> X{};
        for (int r = 0; r < 4; ++r) {
            X[r] = T1[0][r] * x1[0] + T1[1][r] * x1[1]
                 + T2[0][r] * x2[0] + T2[1][r] * x2[1];
        }
        return X;
    }

    std::array<double, 4> embed_v1(const std::array<double, 2>& x1) const {
        std::array<double, 4> X{};
        for (int r = 0; r < 4; ++r) X[r] = T1[0][r] * x1[0] + T1[1][r] * x1[1];
        return X;
    }

    std::array<double, 4> embed_v2(const std::array<double, 2>& x2) const {
        std::array<double, 4> X{};
        for (int r = 0; r < 4; ++r) X[r] = T2[0][r] * x2[0] + T2[1][r] * x2[1];
        return X;
    }

    // 正交投影 P1(X) = T1^T X, P2(X) = T2^T X
    std::array<double, 2> project_v1(const std::array<double, 4>& X) const {
        return { dot4(T1[0], X), dot4(T1[1], X) };
    }

    std::array<double, 2> project_v2(const std::array<double, 4>& X) const {
        return { dot4(T2[0], X), dot4(T2[1], X) };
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

} // namespace MCU2Math