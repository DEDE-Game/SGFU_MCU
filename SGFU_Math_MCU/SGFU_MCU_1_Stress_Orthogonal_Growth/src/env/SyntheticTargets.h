#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <string>
#include <algorithm>

enum class TargetId {
    PIECEWISE_1A = 0,       // 真实结构瓶颈：分段非线性
    HIGH_NOISE_LINEAR_1B,   // 反例靶场：纯高噪声线性（禁止误分裂）
    XOR_2D_1C               // 对称鞍点靶场：二维XOR符号交互
};

struct Dataset {
    int in_dim = 1;
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

struct TargetSpec {
    TargetId id;
    std::string name;
    int in_dim;
    double noise_std;
    double bayes_noise_var;
    double analytical_lin_mse;
    double pass_mse_threshold;
    int max_allowed_nodes;
};

class SyntheticTargetGenerator {
public:
    static TargetSpec get_spec(TargetId id) {
        switch (id) {
            case TargetId::PIECEWISE_1A:
                return {
                    id,
                    "Target_1A_Piecewise_Nonlinear",
                    1,
                    0.01,
                    1e-4,
                    0.0354237, // 精确闭式积分投影残差方差 + 1e-4
                    3e-4,
                    4
                };
            case TargetId::HIGH_NOISE_LINEAR_1B:
                return {
                    id,
                    "Target_1B_HighNoise_Linear_Control",
                    1,
                    0.50,
                    0.25,
                    0.25,
                    0.28,
                    1
                };
            case TargetId::XOR_2D_1C:
                return {
                    id,
                    "Target_1C_2D_XOR_Saddle",
                    2,
                    0.01,
                    1e-4,
                    1.0001,
                    0.05,
                    6
                };
        }
        return {};
    }

    static Dataset sample(TargetId id, size_t n_samples, unsigned int seed) {
        TargetSpec spec = get_spec(id);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u_dist(-1.0, 1.0);
        std::normal_distribution<double> n_dist(0.0, spec.noise_std);

        Dataset ds;
        ds.in_dim = spec.in_dim;
        ds.X.resize(n_samples, std::vector<double>(spec.in_dim, 0.0));
        ds.y.resize(n_samples, 0.0);

        for (size_t i = 0; i < n_samples; ++i) {
            for (int j = 0; j < spec.in_dim; ++j) {
                ds.X[i][j] = u_dist(rng);
            }
            double eps = n_dist(rng);

            if (id == TargetId::PIECEWISE_1A) {
                double x = ds.X[i][0];
                ds.y[i] = 2.0 * x + 1.5 * std::max(0.0, x - 0.3) + eps;
            } else if (id == TargetId::HIGH_NOISE_LINEAR_1B) {
                double x = ds.X[i][0];
                ds.y[i] = 2.0 * x + eps;
            } else {
                double x1 = ds.X[i][0];
                double x2 = ds.X[i][1];
                double s = (x1 * x2 >= 0.0) ? 1.0 : -1.0;
                ds.y[i] = s + eps;
            }
        }
        return ds;
    }
};