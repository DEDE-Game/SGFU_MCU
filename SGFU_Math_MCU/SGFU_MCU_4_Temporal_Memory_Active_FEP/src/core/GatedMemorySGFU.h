#pragma once
#include "../math/TemporalMath.h"
#include "../env/DelayedCueEnv.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

class GatedMemorySGFU {
public:
    enum class LambdaMode {
        FIXED_ONE = 0,      // 复现原版 lambda=1.0（零记忆基线）
        FIXED_SLOW,         // 固定慢变量 lambda=0.05（检验衰减矛盾）
        LEARNED_INPUT_GATE  // 可学习输入门控 lambda_t = sigmoid(wg^T u_t + bg)
    };

    enum class LesionType {
        NONE = 0,
        LOCK_LAMBDA_ONE,    // 强行锁死写门控为1.0（破坏保持状态）
        MASK_CUE_CHANNEL    // 遮蔽写入提示位 m_t=0（检验是否真正使用提示门控）
    };

    static constexpr int K_UNITS = 2;
    static constexpr int MAX_SEQ_LEN = 128;

    GatedMemorySGFU(LambdaMode mode, unsigned int seed) : mode_(mode) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> w_dist(0.0, 0.15);
        std::normal_distribution<double> v_dist(0.0, 0.3);

        b_out_ = 0.0;
        for (int j = 0; j < K_UNITS; ++j) {
            wg_[j] = { w_dist(rng), w_dist(rng) };
            wc_[j] = { w_dist(rng) * 3.0, w_dist(rng) };
            // 慢变量保持偏置（均匀作用于所有时间步，无任何输入提示先验）
            bg_[j] = -3.0;
            bc_[j] = 0.0;
            v_out_[j] = v_dist(rng);
            if (std::abs(v_out_[j]) < 0.1) v_out_[j] = (j % 2 == 0) ? 0.3 : -0.3;
        }
    }

    double predict_episode(const TemporalEpisode& ep, LesionType lesion = LesionType::NONE) const {
        double h[K_UNITS] = {};
        for (int t = 0; t < ep.length; ++t) {
            std::array<double, 2> u = ep.inputs[t];
            if (lesion == LesionType::MASK_CUE_CHANNEL) {
                u[1] = 0.0;
            }
            for (int j = 0; j < K_UNITS; ++j) {
                double lam = 1.0;
                if (lesion == LesionType::LOCK_LAMBDA_ONE || mode_ == LambdaMode::FIXED_ONE) {
                    lam = 1.0;
                } else if (mode_ == LambdaMode::FIXED_SLOW) {
                    lam = 0.05;
                } else {
                    lam = MCU4Math::sigmoid(wg_[j][0] * u[0] + wg_[j][1] * u[1] + bg_[j]);
                }
                double c_val = std::tanh(wc_[j][0] * u[0] + wc_[j][1] * u[1] + bc_[j]);
                h[j] = (1.0 - lam) * h[j] + lam * c_val;
            }
        }
        double y = b_out_;
        for (int j = 0; j < K_UNITS; ++j) y += v_out_[j] * h[j];
        return y;
    }

    double eval_mse(const std::vector<TemporalEpisode>& batch, LesionType lesion = LesionType::NONE) const {
        double s = 0.0;
        for (const auto& ep : batch) {
            double e = predict_episode(ep, lesion) - ep.target;
            s += e * e;
        }
        return s / static_cast<double>(batch.size());
    }

    // 精确随时间反向传播 (BPTT)，零堆分配
    void train_bptt(const std::vector<TemporalEpisode>& batch, int epochs = 400, double lr_init = 0.04) {
        size_t N = batch.size();
        double inv_N = 1.0 / static_cast<double>(N);

        std::array<std::array<MCU4Math::AdamScalar, 2>, K_UNITS> awg{}, awc{};
        std::array<MCU4Math::AdamScalar, K_UNITS> abg{}, abc{}, avout{};
        MCU4Math::AdamScalar about{};

        // 预分配随时间前向状态轨迹缓冲
        std::array<std::array<double, MAX_SEQ_LEN>, K_UNITS> h_hist{}, lam_hist{}, c_hist{};

        constexpr double pi = 3.14159265358979323846;
        for (int ep_idx = 1; ep_idx <= epochs; ++ep_idx) {
            double lr = 0.002 + 0.5 * (lr_init - 0.002) * (1.0 + std::cos(pi * ep_idx / epochs));

            double gwg[K_UNITS][2] = {}, gwc[K_UNITS][2] = {};
            double gbg[K_UNITS] = {}, gbc[K_UNITS] = {}, gvout[K_UNITS] = {};
            double gbout = 0.0;

            for (size_t i = 0; i < N; ++i) {
                const auto& seq = batch[i];
                int T = std::min(seq.length, MAX_SEQ_LEN);

                // 1. 沿时间展开前向计算
                for (int t = 0; t < T; ++t) {
                    const auto& u = seq.inputs[t];
                    for (int j = 0; j < K_UNITS; ++j) {
                        double lam = 1.0;
                        if (mode_ == LambdaMode::FIXED_ONE) {
                            lam = 1.0;
                        } else if (mode_ == LambdaMode::FIXED_SLOW) {
                            lam = 0.05;
                        } else {
                            lam = MCU4Math::sigmoid(wg_[j][0] * u[0] + wg_[j][1] * u[1] + bg_[j]);
                        }
                        double c_val = std::tanh(wc_[j][0] * u[0] + wc_[j][1] * u[1] + bc_[j]);
                        double h_prev = (t == 0) ? 0.0 : h_hist[j][t - 1];
                        lam_hist[j][t] = lam;
                        c_hist[j][t] = c_val;
                        h_hist[j][t] = (1.0 - lam) * h_prev + lam * c_val;
                    }
                }

                double y_hat = b_out_;
                for (int j = 0; j < K_UNITS; ++j) y_hat += v_out_[j] * h_hist[j][T - 1];
                double err = y_hat - seq.target;

                // 2. 严格沿时间逆向传播梯度 (BPTT)
                gbout += err;
                double dh_next[K_UNITS] = {};
                for (int j = 0; j < K_UNITS; ++j) {
                    gvout[j] += err * h_hist[j][T - 1];
                    dh_next[j] = err * v_out_[j];
                }

                for (int t = T - 1; t >= 0; --t) {
                    const auto& u = seq.inputs[t];
                    for (int j = 0; j < K_UNITS; ++j) {
                        double h_prev = (t == 0) ? 0.0 : h_hist[j][t - 1];
                        double lam = lam_hist[j][t];
                        double c_val = c_hist[j][t];
                        double dh = dh_next[j];

                        if (mode_ == LambdaMode::LEARNED_INPUT_GATE) {
                            double dlam = dh * (c_val - h_prev);
                            double dzg = dlam * lam * (1.0 - lam);
                            gbg[j] += dzg;
                            gwg[j][0] += dzg * u[0];
                            gwg[j][1] += dzg * u[1];
                        }

                        double dc = dh * lam;
                        double dzc = dc * (1.0 - c_val * c_val);
                        gbc[j] += dzc;
                        gwc[j][0] += dzc * u[0];
                        gwc[j][1] += dzc * u[1];

                        dh_next[j] = dh * (1.0 - lam);
                    }
                }
            }

            // 3. Adam 更新（附带温和梯度裁剪防止早期陡峭尖峰）
            auto clip_g = [](double g) { return std::max(-5.0, std::min(5.0, g)); };
            about.step(b_out_, clip_g(gbout * inv_N), lr, ep_idx);
            for (int j = 0; j < K_UNITS; ++j) {
                avout[j].step(v_out_[j], clip_g(gvout[j] * inv_N), lr, ep_idx);
                abc[j].step(bc_[j], clip_g(gbc[j] * inv_N), lr, ep_idx);
                awc[j][0].step(wc_[j][0], clip_g(gwc[j][0] * inv_N), lr, ep_idx);
                awc[j][1].step(wc_[j][1], clip_g(gwc[j][1] * inv_N), lr, ep_idx);
                if (mode_ == LambdaMode::LEARNED_INPUT_GATE) {
                    abg[j].step(bg_[j], clip_g(gbg[j] * inv_N), lr, ep_idx);
                    awg[j][0].step(wg_[j][0], clip_g(gwg[j][0] * inv_N), lr, ep_idx);
                    awg[j][1].step(wg_[j][1], clip_g(gwg[j][1] * inv_N), lr, ep_idx);
                }
            }
        }
    }

private:
    LambdaMode mode_;
    std::array<std::array<double, 2>, K_UNITS> wg_{}, wc_{};
    std::array<double, K_UNITS> bg_{}, bc_{}, v_out_{};
    double b_out_ = 0.0;
};