#pragma once
#include "../math/DCBMath.h"
#include "../env/KinematicsEnvs.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

// 局部规范空间内的共享算子 K + 环境特异偏置 b_e
class CanonicalLinearModel {
public:
    MCU3Math::Mat2 K{};
    MCU3Math::Vec2 b{};

    void init_random(unsigned int seed, double std_dev = 0.5) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> nd(0.0, std_dev);
        for (int r = 0; r < 2; ++r) {
            b[r] = nd(rng) * 0.2;
            for (int c = 0; c < 2; ++c) K[r][c] = nd(rng);
        }
    }

    MCU3Math::Vec2 predict(const MCU3Math::Vec2& s) const {
        return {
            K[0][0] * s[0] + K[0][1] * s[1] + b[0],
            K[1][0] * s[0] + K[1][1] * s[1] + b[1]
        };
    }

    double eval_mse(const KinDataset& ds) const {
        double sum = 0.0;
        for (const auto& smp : ds.samples) {
            auto pred = predict(smp.s_local);
            double e0 = pred[0] - smp.ds_target[0];
            double e1 = pred[1] - smp.ds_target[1];
            sum += 0.5 * (e0 * e0 + e1 * e1);
        }
        return sum / static_cast<double>(ds.samples.size());
    }

    // 标准梯度下降步（带可选的二次中心偏置回归锚定惩罚 lambda_anchor * ||K - C||^2）
    void gd_step(const KinDataset& ds, double lr, double lambda_anchor = 0.0, const MCU3Math::Mat2* anchor_C = nullptr) {
        double inv_N = 1.0 / static_cast<double>(ds.samples.size());
        double gK[2][2] = {}, gb[2] = {};

        for (const auto& smp : ds.samples) {
            auto pred = predict(smp.s_local);
            double e0 = pred[0] - smp.ds_target[0];
            double e1 = pred[1] - smp.ds_target[1];
            gb[0] += e0; gb[1] += e1;
            gK[0][0] += e0 * smp.s_local[0]; gK[0][1] += e0 * smp.s_local[1];
            gK[1][0] += e1 * smp.s_local[0]; gK[1][1] += e1 * smp.s_local[1];
        }
        for (int r = 0; r < 2; ++r) {
            b[r] -= lr * (gb[r] * inv_N);
            for (int c = 0; c < 2; ++c) {
                double grad = gK[r][c] * inv_N;
                if (anchor_C != nullptr && lambda_anchor > 0.0) {
                    grad += lambda_anchor * (K[r][c] - (*anchor_C)[r][c]);
                }
                K[r][c] -= lr * grad;
            }
        }
    }
};

// 反例对照：复现旧版跨全局8维下标直接拷贝（无局部规范映射 psi_e）
class NaiveGlobal8DModel {
public:
    std::array<std::array<double, 8>, 2> W{};
    MCU3Math::Vec2 b{};

    void init_random(unsigned int seed, double std_dev = 0.3) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> nd(0.0, std_dev);
        for (int r = 0; r < 2; ++r) {
            b[r] = nd(rng) * 0.2;
            for (int c = 0; c < 8; ++c) W[r][c] = nd(rng);
        }
    }

    MCU3Math::Vec2 predict(const std::array<double, 8>& xg) const {
        MCU3Math::Vec2 out = b;
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 8; ++c) out[r] += W[r][c] * xg[c];
        }
        return out;
    }

    double eval_mse(const KinDataset& ds) const {
        double sum = 0.0;
        for (const auto& smp : ds.samples) {
            auto pred = predict(smp.x_global);
            double e0 = pred[0] - smp.ds_target[0];
            double e1 = pred[1] - smp.ds_target[1];
            sum += 0.5 * (e0 * e0 + e1 * e1);
        }
        return sum / static_cast<double>(ds.samples.size());
    }

    void gd_step(const KinDataset& ds, double lr, double lambda_anchor = 0.0,
                 const std::array<std::array<double, 8>, 2>* anchor_W = nullptr) {
        double inv_N = 1.0 / static_cast<double>(ds.samples.size());
        double gW[2][8] = {}, gb[2] = {};
        for (const auto& smp : ds.samples) {
            auto pred = predict(smp.x_global);
            double e0 = pred[0] - smp.ds_target[0];
            double e1 = pred[1] - smp.ds_target[1];
            gb[0] += e0; gb[1] += e1;
            for (int c = 0; c < 8; ++c) {
                gW[0][c] += e0 * smp.x_global[c];
                gW[1][c] += e1 * smp.x_global[c];
            }
        }
        for (int r = 0; r < 2; ++r) {
            b[r] -= lr * (gb[r] * inv_N);
            for (int c = 0; c < 8; ++c) {
                double grad = gW[r][c] * inv_N;
                if (anchor_W != nullptr && lambda_anchor > 0.0) {
                    grad += lambda_anchor * (W[r][c] - (*anchor_W)[r][c]);
                }
                W[r][c] -= lr * grad;
            }
        }
    }
};

// 带余弦冲突检验与安全分叉的多重心 DCB 锚点池
class MultiCentroidDCB {
public:
    double conflict_cos_threshold = 0.2;
    std::vector<MCU3Math::Mat2> centroids;

    // 尝试将新任务辨识算子归并至最相容的重心，若夹角冲突则分叉创建新重心，返回选择的重心索引
    int route_or_bifurcate(const MCU3Math::Mat2& candidate_K, double eta_c, bool allow_bifurcate = true) {
        if (centroids.empty()) {
            centroids.push_back(candidate_K);
            return 0;
        }
        int best_idx = 0;
        double best_cos = -2.0;
        for (size_t i = 0; i < centroids.size(); ++i) {
            double c = MCU3Math::mat2_cosine(candidate_K, centroids[i]);
            if (c > best_cos) {
                best_cos = c;
                best_idx = static_cast<int>(i);
            }
        }
        if (allow_bifurcate && best_cos < conflict_cos_threshold) {
            centroids.push_back(candidate_K);
            return static_cast<int>(centroids.size()) - 1;
        }
        // 相容或禁止分叉：平滑更新所选重心
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 2; ++c) {
                centroids[best_idx][r][c] = (1.0 - eta_c) * centroids[best_idx][r][c] + eta_c * candidate_K[r][c];
            }
        }
        return best_idx;
    }
};