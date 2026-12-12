#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace MCU6Math {

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
}

inline double d_sigmoid_from_y(double y) { return y * (1.0 - y); }
inline double d_tanh_from_y(double y) { return 1.0 - y * y; }

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline std::vector<double> solve_linear_system(std::vector<std::vector<double>> A, std::vector<double> b, double ridge = 1e-8) {
    size_t n = b.size();
    for (size_t i = 0; i < n; ++i) A[i][i] += ridge;

    for (size_t i = 0; i < n; ++i) {
        size_t pivot = i;
        double max_val = std::abs(A[i][i]);
        for (size_t r = i + 1; r < n; ++r) {
            if (std::abs(A[r][i]) > max_val) {
                max_val = std::abs(A[r][i]);
                pivot = r;
            }
        }
        if (pivot != i) {
            std::swap(A[i], A[pivot]);
            std::swap(b[i], b[pivot]);
        }
        double diag = A[i][i];
        if (std::abs(diag) < 1e-14) diag = (diag >= 0 ? 1e-14 : -1e-14);
        for (size_t r = i + 1; r < n; ++r) {
            double factor = A[r][i] / diag;
            for (size_t c = i; c < n; ++c) A[r][c] -= factor * A[i][c];
            b[r] -= factor * b[i];
        }
    }

    std::vector<double> x(n, 0.0);
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        double sum = b[i];
        for (size_t c = static_cast<size_t>(i) + 1; c < n; ++c) sum -= A[i][c] * x[c];
        double diag = A[i][i];
        if (std::abs(diag) < 1e-14) diag = (diag >= 0 ? 1e-14 : -1e-14);
        x[i] = sum / diag;
    }
    return x;
}

inline std::vector<double> project_onto_basis(const std::vector<std::vector<double>>& Phi, const std::vector<double>& target, double ridge = 1e-8) {
    if (Phi.empty() || Phi[0].empty()) return {};
    size_t N = Phi.size();
    size_t M = Phi[0].size();
    std::vector<std::vector<double>> G(M, std::vector<double>(M, 0.0));
    std::vector<double> rhs(M, 0.0);
    for (size_t i = 0; i < N; ++i) {
        const auto& row = Phi[i];
        double t = target[i];
        for (size_t a = 0; a < M; ++a) {
            rhs[a] += row[a] * t;
            for (size_t b = a; b < M; ++b) G[a][b] += row[a] * row[b];
        }
    }
    for (size_t a = 0; a < M; ++a) {
        for (size_t b = 0; b < a; ++b) G[a][b] = G[b][a];
    }
    return solve_linear_system(std::move(G), std::move(rhs), ridge);
}

inline double compute_mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    double s = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        double e = y_true[i] - y_pred[i];
        s += e * e;
    }
    return s / static_cast<double>(y_true.size());
}

} // namespace MCU6Math