#pragma once
#include "../math/DCBMath.h"
#include "../env/KinematicsEnvs.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>

struct NonlinearSGFUBranch {
    MCU3Math::Vec2 wg{};
    MCU3Math::Vec2 wt{};
    double bg = 0.0;
    double bt = 0.0;
    MCU3Math::Vec2 alpha{};
};

struct BranchAdam {
    std::array<MCU3Math::AdamScalar, 2> wg{}, wt{}, alpha{};
    MCU3Math::AdamScalar bg{}, bt{};
};

class NonlinearSGFUModel {
public:
    static constexpr int K_BRANCHES = 4;

    MCU3Math::Mat2 K_lin{};
    MCU3Math::Vec2 b{};
    std::array<NonlinearSGFUBranch, K_BRANCHES> branches{};

    void init_random(unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> k_dist(0.0, 0.2);
        std::normal_distribution<double> w_dist(0.0, 1.5);
        std::uniform_real_distribution<double> b_dist(-1.0, 1.0);
        std::normal_distribution<double> a_dist(0.0, 0.3);

        for (int r = 0; r < 2; ++r) {
            b[r] = 0.0;
            for (int c = 0; c < 2; ++c) K_lin[r][c] = k_dist(rng);
        }
        for (int j = 0; j < K_BRANCHES; ++j) {
            branches_[j].wg = { w_dist(rng), w_dist(rng) };
            branches_[j].wt = { w_dist(rng), w_dist(rng) };
            branches_[j].bg = b_dist(rng);
            branches_[j].bt = b_dist(rng) * 0.5;
            branches_[j].alpha = { a_dist(rng), a_dist(rng) };
        }
        branches = branches_;
    }

    // 不含偏置 b 的共享动力学输出（用于在函数空间对任意状态做同构对齐与蒸馏）
    MCU3Math::Vec2 predict_shared_no_bias(const MCU3Math::Vec2& s) const {
        MCU3Math::Vec2 out = {
            K_lin[0][0] * s[0] + K_lin[0][1] * s[1],
            K_lin[1][0] * s[0] + K_lin[1][1] * s[1]
        };
        for (int j = 0; j < K_BRANCHES; ++j) {
            double zg = branches[j].wg[0] * s[0] + branches[j].wg[1] * s[1] + branches[j].bg;
            double zt = branches[j].wt[0] * s[0] + branches[j].wt[1] * s[1] + branches[j].bt;
            double res = MCU3Math::sigmoid(zg) * std::tanh(zt);
            out[0] += branches[j].alpha[0] * res;
            out[1] += branches[j].alpha[1] * res;
        }
        return out;
    }

    MCU3Math::Vec2 predict(const MCU3Math::Vec2& s) const {
        auto sh = predict_shared_no_bias(s);
        return { sh[0] + b[0], sh[1] + b[1] };
    }

    double eval_mse(const KinDataset& ds) const {
        double sum = 0.0;
        for (const auto& smp : ds.samples) {
            auto p = predict(smp.s_local);
            double e0 = p[0] - smp.ds_target[0];
            double e1 = p[1] - smp.ds_target[1];
            sum += 0.5 * (e0 * e0 + e1 * e1);
        }
        return sum / static_cast<double>(ds.samples.size());
    }

    // 构造参数欧氏均值中心模型（复现原版 SGFU-DCB 的权重平均值假说）
    static NonlinearSGFUModel average_weights(const NonlinearSGFUModel& m1, const NonlinearSGFUModel& m2) {
        NonlinearSGFUModel avg;
        for (int r = 0; r < 2; ++r) {
            avg.b[r] = 0.5 * (m1.b[r] + m2.b[r]);
            for (int c = 0; c < 2; ++c) avg.K_lin[r][c] = 0.5 * (m1.K_lin[r][c] + m2.K_lin[r][c]);
        }
        for (int j = 0; j < K_BRANCHES; ++j) {
            for (int c = 0; c < 2; ++c) {
                avg.branches[j].wg[c] = 0.5 * (m1.branches[j].wg[c] + m2.branches[j].wg[c]);
                avg.branches[j].wt[c] = 0.5 * (m1.branches[j].wt[c] + m2.branches[j].wt[c]);
                avg.branches[j].alpha[c] = 0.5 * (m1.branches[j].alpha[c] + m2.branches[j].alpha[c]);
            }
            avg.branches[j].bg = 0.5 * (m1.branches[j].bg + m2.branches[j].bg);
            avg.branches[j].bt = 0.5 * (m1.branches[j].bt + m2.branches[j].bt);
        }
        return avg;
    }

    enum class AnchorMode {
        NONE = 0,
        PARAM_EUCLIDEAN,    // 惩罚 ||W - W_anchor||^2
        FUNCTION_DISTILL    // 惩罚 ||f_shared(s_probe) - f_anchor_shared(s_probe)||^2
    };

    // 返回达到 mse_thresh 所需的步数（未达到则返回 max_epochs）
    int train_and_measure_steps(
        const KinDataset& ds_train,
        const KinDataset& ds_test,
        int max_epochs,
        double lr_init,
        double mse_thresh,
        AnchorMode mode = AnchorMode::NONE,
        const NonlinearSGFUModel* param_anchor = nullptr,
        double lambda_reg = 0.0,
        const std::vector<MCU3Math::Vec2>* probe_s = nullptr,
        const std::vector<MCU3Math::Vec2>* probe_target_shared = nullptr)
    {
        size_t N = ds_train.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);

        std::array<std::array<MCU3Math::AdamScalar, 2>, 2> adam_K{};
        std::array<MCU3Math::AdamScalar, 2> adam_b{};
        std::array<BranchAdam, K_BRANCHES> adam_br{};

        int steps_to_reach = max_epochs;
        bool reached = false;
        constexpr double pi = 3.14159265358979323846;

        for (int ep = 1; ep <= max_epochs; ++ep) {
            double lr = 1e-3 + 0.5 * (lr_init - 1e-3) * (1.0 + std::cos(pi * ep / max_epochs));

            double gK[2][2] = {}, gb[2] = {};
            std::array<NonlinearSGFUBranch, K_BRANCHES> gbr{};

            // 1. 数据监督梯度
            for (size_t i = 0; i < N; ++i) {
                const auto& s = ds_train.samples[i].s_local;
                const auto& tgt = ds_train.samples[i].ds_target;

                double sg[K_BRANCHES], tv[K_BRANCHES], res[K_BRANCHES];
                MCU3Math::Vec2 pred = {
                    K_lin[0][0] * s[0] + K_lin[0][1] * s[1] + b[0],
                    K_lin[1][0] * s[0] + K_lin[1][1] * s[1] + b[1]
                };
                for (int j = 0; j < K_BRANCHES; ++j) {
                    double zg = branches[j].wg[0] * s[0] + branches[j].wg[1] * s[1] + branches[j].bg;
                    double zt = branches[j].wt[0] * s[0] + branches[j].wt[1] * s[1] + branches[j].bt;
                    sg[j] = MCU3Math::sigmoid(zg);
                    tv[j] = std::tanh(zt);
                    res[j] = sg[j] * tv[j];
                    pred[0] += branches[j].alpha[0] * res[j];
                    pred[1] += branches[j].alpha[1] * res[j];
                }

                double e0 = pred[0] - tgt[0];
                double e1 = pred[1] - tgt[1];
                gb[0] += e0; gb[1] += e1;
                gK[0][0] += e0 * s[0]; gK[0][1] += e0 * s[1];
                gK[1][0] += e1 * s[0]; gK[1][1] += e1 * s[1];

                for (int j = 0; j < K_BRANCHES; ++j) {
                    gbr[j].alpha[0] += e0 * res[j];
                    gbr[j].alpha[1] += e1 * res[j];
                    double d_res = e0 * branches[j].alpha[0] + e1 * branches[j].alpha[1];
                    double dg = d_res * tv[j] * sg[j] * (1.0 - sg[j]);
                    double dt = d_res * sg[j] * (1.0 - tv[j] * tv[j]);
                    gbr[j].bg += dg;
                    gbr[j].bt += dt;
                    gbr[j].wg[0] += dg * s[0]; gbr[j].wg[1] += dg * s[1];
                    gbr[j].wt[0] += dt * s[0]; gbr[j].wt[1] += dt * s[1];
                }
            }

            for (int r = 0; r < 2; ++r) {
                gb[r] *= inv_N;
                for (int c = 0; c < 2; ++c) gK[r][c] *= inv_N;
            }
            for (int j = 0; j < K_BRANCHES; ++j) {
                gbr[j].bg *= inv_N; gbr[j].bt *= inv_N;
                for (int c = 0; c < 2; ++c) {
                    gbr[j].alpha[c] *= inv_N;
                    gbr[j].wg[c] *= inv_N;
                    gbr[j].wt[c] *= inv_N;
                }
            }

            // 2. 锚点约束梯度（参数欧氏惩罚 vs 函数输出空间蒸馏惩罚）
            if (mode == AnchorMode::PARAM_EUCLIDEAN && param_anchor != nullptr && lambda_reg > 0.0) {
                for (int r = 0; r < 2; ++r) {
                    for (int c = 0; c < 2; ++c) {
                        gK[r][c] += lambda_reg * (K_lin[r][c] - param_anchor->K_lin[r][c]);
                    }
                }
                for (int j = 0; j < K_BRANCHES; ++j) {
                    gbr[j].bg += lambda_reg * (branches[j].bg - param_anchor->branches[j].bg);
                    gbr[j].bt += lambda_reg * (branches[j].bt - param_anchor->branches[j].bt);
                    for (int c = 0; c < 2; ++c) {
                        gbr[j].alpha[c] += lambda_reg * (branches[j].alpha[c] - param_anchor->branches[j].alpha[c]);
                        gbr[j].wg[c] += lambda_reg * (branches[j].wg[c] - param_anchor->branches[j].wg[c]);
                        gbr[j].wt[c] += lambda_reg * (branches[j].wt[c] - param_anchor->branches[j].wt[c]);
                    }
                }
            } else if (mode == AnchorMode::FUNCTION_DISTILL && probe_s != nullptr && probe_target_shared != nullptr && lambda_reg > 0.0) {
                size_t NP = probe_s->size();
                double w_distill = lambda_reg / static_cast<double>(NP);
                for (size_t p = 0; p < NP; ++p) {
                    const auto& s = (*probe_s)[p];
                    const auto& tgt = (*probe_target_shared)[p];
                    double sg[K_BRANCHES], tv[K_BRANCHES], res[K_BRANCHES];
                    MCU3Math::Vec2 sh = {
                        K_lin[0][0] * s[0] + K_lin[0][1] * s[1],
                        K_lin[1][0] * s[0] + K_lin[1][1] * s[1]
                    };
                    for (int j = 0; j < K_BRANCHES; ++j) {
                        double zg = branches[j].wg[0] * s[0] + branches[j].wg[1] * s[1] + branches[j].bg;
                        double zt = branches[j].wt[0] * s[0] + branches[j].wt[1] * s[1] + branches[j].bt;
                        sg[j] = MCU3Math::sigmoid(zg);
                        tv[j] = std::tanh(zt);
                        res[j] = sg[j] * tv[j];
                        sh[0] += branches[j].alpha[0] * res[j];
                        sh[1] += branches[j].alpha[1] * res[j];
                    }
                    double e0 = w_distill * (sh[0] - tgt[0]);
                    double e1 = w_distill * (sh[1] - tgt[1]);
                    gK[0][0] += e0 * s[0]; gK[0][1] += e0 * s[1];
                    gK[1][0] += e1 * s[0]; gK[1][1] += e1 * s[1];
                    for (int j = 0; j < K_BRANCHES; ++j) {
                        gbr[j].alpha[0] += e0 * res[j];
                        gbr[j].alpha[1] += e1 * res[j];
                        double d_res = e0 * branches[j].alpha[0] + e1 * branches[j].alpha[1];
                        double dg = d_res * tv[j] * sg[j] * (1.0 - sg[j]);
                        double dt = d_res * sg[j] * (1.0 - tv[j] * tv[j]);
                        gbr[j].bg += dg; gbr[j].bt += dt;
                        gbr[j].wg[0] += dg * s[0]; gbr[j].wg[1] += dg * s[1];
                        gbr[j].wt[0] += dt * s[0]; gbr[j].wt[1] += dt * s[1];
                    }
                }
            }

            // 3. Adam 更新
            for (int r = 0; r < 2; ++r) {
                adam_b[r].step(b[r], gb[r], lr, ep);
                for (int c = 0; c < 2; ++c) adam_K[r][c].step(K_lin[r][c], gK[r][c], lr, ep);
            }
            for (int j = 0; j < K_BRANCHES; ++j) {
                adam_br[j].bg.step(branches[j].bg, gbr[j].bg, lr, ep);
                adam_br[j].bt.step(branches[j].bt, gbr[j].bt, lr, ep);
                for (int c = 0; c < 2; ++c) {
                    adam_br[j].alpha[c].step(branches[j].alpha[c], gbr[j].alpha[c], lr, ep);
                    adam_br[j].wg[c].step(branches[j].wg[c], gbr[j].wg[c], lr, ep);
                    adam_br[j].wt[c].step(branches[j].wt[c], gbr[j].wt[c], lr, ep);
                }
            }

            if (!reached && (ep % 5 == 0 || ep == 1)) {
                if (eval_mse(ds_test) < mse_thresh) {
                    steps_to_reach = ep;
                    reached = true;
                }
            }
        }
        return steps_to_reach;
    }

private:
    std::array<NonlinearSGFUBranch, K_BRANCHES> branches_{};
};