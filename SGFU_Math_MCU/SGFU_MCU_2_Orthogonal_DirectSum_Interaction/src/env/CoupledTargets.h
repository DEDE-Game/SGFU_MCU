#pragma once
#include "../math/DirectSumMath.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <string>

enum class Target2Id {
    BILINEAR_2A = 0,        // 靶场2A：线性内算子 + 秩1双线性交互 (含全分布与象限外推)
    L_SHAPE_NONLIN_2B,      // 靶场2B：L型支撑集非线性内算子 + 秩1交互 (剥离线性外推偏置的组合OOD)
    NON_BILINEAR_BOUND_2C   // 靶场2C：sin(3 * bilinear) 强非线性跨空间耦合边界反例
};

struct CoupledSample {
    std::array<double, 2> x1;
    std::array<double, 2> x2;
    double y;
};

struct CoupledDataset {
    std::vector<CoupledSample> samples;
    std::vector<double> y_vec() const {
        std::vector<double> out(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) out[i] = samples[i].y;
        return out;
    }
};

// 每颗随机种子生成一组真值耦合参数，确保结果不依赖单一特定常数系数
struct GroundTruthParams {
    std::array<double, 2> a1{};
    std::array<double, 2> a2{};
    double b0 = 0.0;
    std::array<double, 2> u_true{}; // 单位向量 ||u_true||_2 = 1
    std::array<double, 2> v_true{}; // 单位向量 ||v_true||_2 = 1

    static GroundTruthParams generate(unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> coef_dist(-1.8, 1.8);
        std::normal_distribution<double> dir_dist(0.0, 1.0);

        GroundTruthParams p;
        for (int i = 0; i < 2; ++i) {
            p.a1[i] = coef_dist(rng);
            p.a2[i] = coef_dist(rng);
            if (std::abs(p.a1[i]) < 0.4) p.a1[i] = (p.a1[i] >= 0 ? 0.8 : -0.8);
            if (std::abs(p.a2[i]) < 0.4) p.a2[i] = (p.a2[i] >= 0 ? 0.8 : -0.8);
        }
        p.b0 = 0.25 * coef_dist(rng);

        // 归一化 u_true 与 v_true，使得 2A 中交叉项在 [-1,1]^4 均匀分布上的理论方差精确等于 (1/3)*(1/3) = 1/9
        p.u_true = { dir_dist(rng), dir_dist(rng) };
        double nu = std::sqrt(MCU2Math::norm2_sq(p.u_true));
        if (nu < 1e-4) { p.u_true = { 0.8, 0.6 }; nu = 1.0; }
        p.u_true[0] /= nu; p.u_true[1] /= nu;

        p.v_true = { dir_dist(rng), dir_dist(rng) };
        double nv = std::sqrt(MCU2Math::norm2_sq(p.v_true));
        if (nv < 1e-4) { p.v_true = { 0.6, -0.8 }; nv = 1.0; }
        p.v_true[0] /= nv; p.v_true[1] /= nv;

        return p;
    }

    double eval(Target2Id tid, const std::array<double, 2>& x1, const std::array<double, 2>& x2) const {
        double cross = MCU2Math::dot2(u_true, x1) * MCU2Math::dot2(v_true, x2);
        if (tid == Target2Id::BILINEAR_2A) {
            return b0 + MCU2Math::dot2(a1, x1) + MCU2Math::dot2(a2, x2) + cross;
        } else if (tid == Target2Id::L_SHAPE_NONLIN_2B) {
            return b0 + std::tanh(MCU2Math::dot2(a1, x1)) + std::sin(MCU2Math::dot2(a2, x2)) + cross;
        } else {
            return b0 + MCU2Math::dot2(a1, x1) + MCU2Math::dot2(a2, x2) + std::sin(3.0 * cross);
        }
    }
};

class CoupledTargetGenerator {
public:
    enum class SamplingRegion {
        FULL_CUBE,          // x1, x2 in [-1, 1]^2
        POS_QUADRANT,       // x1, x2 in [0.2, 1.0]^2
        CROSS_QUADRANT_OOD, // x1 in [-1.0, -0.2]^2, x2 in [0.2, 1.0]^2
        L_SHAPE_TRAIN,      // 50% (X1_all x X2_pos) + 50% (X1_pos x X2_all)
        NEG_JOINT_OOD       // x1 in [-1.0, -0.2]^2, x2 in [-1.0, -0.2]^2
    };

    static CoupledDataset sample(Target2Id tid, const GroundTruthParams& p, SamplingRegion reg, size_t n_samples, unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u_full(-1.0, 1.0);
        std::uniform_real_distribution<double> u_pos(0.2, 1.0);
        std::uniform_real_distribution<double> u_neg(-1.0, -0.2);

        auto sample_all_union = [&]() -> std::array<double, 2> {
            // X_all = X_pos U X_neg = [0.2, 1]^2 U [-1, -0.2]^2
            if (rng() % 2 == 0) return { u_pos(rng), u_pos(rng) };
            return { u_neg(rng), u_neg(rng) };
        };

        CoupledDataset ds;
        ds.samples.resize(n_samples);

        for (size_t i = 0; i < n_samples; ++i) {
            std::array<double, 2> x1{}, x2{};
            switch (reg) {
                case SamplingRegion::FULL_CUBE:
                    x1 = { u_full(rng), u_full(rng) };
                    x2 = { u_full(rng), u_full(rng) };
                    break;
                case SamplingRegion::POS_QUADRANT:
                    x1 = { u_pos(rng), u_pos(rng) };
                    x2 = { u_pos(rng), u_pos(rng) };
                    break;
                case SamplingRegion::CROSS_QUADRANT_OOD:
                    x1 = { u_neg(rng), u_neg(rng) };
                    x2 = { u_pos(rng), u_pos(rng) };
                    break;
                case SamplingRegion::L_SHAPE_TRAIN:
                    if (i % 2 == 0) {
                        x1 = sample_all_union();
                        x2 = { u_pos(rng), u_pos(rng) };
                    } else {
                        x1 = { u_pos(rng), u_pos(rng) };
                        x2 = sample_all_union();
                    }
                    break;
                case SamplingRegion::NEG_JOINT_OOD:
                    x1 = { u_neg(rng), u_neg(rng) };
                    x2 = { u_neg(rng), u_neg(rng) };
                    break;
            }
            ds.samples[i] = { x1, x2, p.eval(tid, x1, x2) };
        }
        return ds;
    }
};