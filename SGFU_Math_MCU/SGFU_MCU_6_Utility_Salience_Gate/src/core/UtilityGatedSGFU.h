#pragma once
#include "../math/UtilityGateMath.h"
#include "../env/UtilityGateTargets.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

struct UBranch {
    std::vector<double> w_g;
    std::vector<double> w_t;
    double b_g = 0.0;
    double b_t = 0.0;
    double alpha = 0.0;
    std::vector<double> ortho_proj_beta;

    double raw_eval(const std::array<double, 2>& x) const {
        double zg = w_g[0] * x[0] + w_g[1] * x[1] + b_g;
        double zt = w_t[0] * x[0] + w_t[1] * x[1] + b_t;
        return MCU6Math::sigmoid(zg) * std::tanh(zt);
    }
};

struct UAdamScalar {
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

struct UBranchAdam {
    std::array<UAdamScalar, 2> w_g{}, w_t{};
    UAdamScalar b_g{}, b_t{}, alpha{};
};

class UtilityGatedSGFU {
public:
    enum class GateMode {
        UTILITY_GATED = 0, // 估计效用敏感度并门控生长
        NO_UTILITY_GATE,   // 对照/损毁：纯预测误差驱动，无视效用权重 (w_util = 1)
        FROZEN_MASK        // 对照：Phase 1 之后锁死效用掩码，检验 6B 反转适应能力
    };

    GateMode mode;
    std::array<double, 2> est_alpha{ 1.0, 1.0 };
    bool mask_locked = false;

    UtilityGatedSGFU(GateMode m, unsigned int seed) : mode(m), rng_(seed) {
        std::normal_distribution<double> d(0.0, 0.05);
        for (int c = 0; c < 2; ++c) {
            b0_[c] = 0.0;
            w0_[c] = { d(rng_), d(rng_) };
        }
    }

    int channel_branches(int c) const { return static_cast<int>(branches_[c].size()); }
    int total_nodes() const { return 2 + channel_branches(0) + channel_branches(1); }
    int total_params() const {
        return 6 + (channel_branches(0) + channel_branches(1)) * 7;
    }

    double predict_channel(int c, const std::array<double, 2>& x, std::vector<double>* out_basis = nullptr) const {
        std::vector<double> phi;
        phi.reserve(3 + branches_[c].size());
        phi.push_back(1.0);
        phi.push_back(x[0]);
        phi.push_back(x[1]);

        double y = b0_[c] + w0_[c][0] * x[0] + w0_[c][1] * x[1];
        for (size_t j = 0; j < branches_[c].size(); ++j) {
            double raw = branches_[c][j].raw_eval(x);
            double proj = 0.0;
            for (size_t p = 0; p < branches_[c][j].ortho_proj_beta.size(); ++p) {
                proj += branches_[c][j].ortho_proj_beta[p] * phi[p];
            }
            double g_perp = raw - proj;
            phi.push_back(g_perp);
            y += branches_[c][j].alpha * g_perp;
        }
        if (out_basis) *out_basis = std::move(phi);
        return y;
    }

    std::array<double, 2> predict(const std::array<double, 2>& x) const {
        return { predict_channel(0, x), predict_channel(1, x) };
    }

    double eval_utility_loss(const UtilityDataset& ds) const {
        double s = 0.0;
        for (const auto& smp : ds.samples) {
            s += ds.env_spec.eval_utility_loss(predict(smp.x), smp.y);
        }
        return s / static_cast<double>(ds.samples.size());
    }

    double eval_channel_mse(int c, const UtilityDataset& ds) const {
        double s = 0.0;
        for (const auto& smp : ds.samples) {
            double e = predict_channel(c, smp.x) - smp.y[c];
            s += e * e;
        }
        return s / static_cast<double>(ds.samples.size());
    }

    // 仅通过标量效用反馈的微扰差分无偏估计各通道真实效用敏感度 alpha_c
    void estimate_utility_sensitivity(const UtilityDataset& D1) {
        if (mode == GateMode::NO_UTILITY_GATE) {
            est_alpha = { 1.0, 1.0 };
            return;
        }
        if (mode == GateMode::FROZEN_MASK && mask_locked) {
            return;
        }

        size_t N = D1.samples.size();
        constexpr double delta = 0.05;
        std::normal_distribution<double> n01(0.0, 1.0);

        std::vector<double> dL(N), d0(N), d1(N);
        for (size_t i = 0; i < N; ++i) {
            auto yhat = predict(D1.samples[i].x);
            double xi0 = n01(rng_);
            double xi1 = n01(rng_);
            std::array<double, 2> ypert = { yhat[0] + delta * xi0, yhat[1] + delta * xi1 };

            double u0 = D1.env_spec.eval_utility_loss(yhat, D1.samples[i].y);
            double u1 = D1.env_spec.eval_utility_loss(ypert, D1.samples[i].y);
            dL[i] = u1 - u0;

            double e0 = yhat[0] - D1.samples[i].y[0];
            double e1 = yhat[1] - D1.samples[i].y[1];
            d0[i] = (e0 + delta * xi0) * (e0 + delta * xi0) - e0 * e0;
            d1[i] = (e1 + delta * xi1) * (e1 + delta * xi1) - e1 * e1;
        }

        // 联合二维 OLS：消除另一活跃通道方差对零效用通道的估计泄漏
        double s00 = 0.0, s01 = 0.0, s11 = 0.0, r0 = 0.0, r1 = 0.0;
        for (size_t i = 0; i < N; ++i) {
            s00 += d0[i] * d0[i];
            s01 += d0[i] * d1[i];
            s11 += d1[i] * d1[i];
            r0 += d0[i] * dL[i];
            r1 += d1[i] * dL[i];
        }
        s00 += 1e-12;
        s11 += 1e-12;
        double det = s00 * s11 - s01 * s01;
        if (std::abs(det) < 1e-18) det = (det >= 0.0 ? 1e-18 : -1e-18);
        double a0 = (s11 * r0 - s01 * r1) / det;
        double a1 = (-s01 * r0 + s00 * r1) / det;

        est_alpha[0] = (a0 > 0.05) ? a0 : 0.0;
        est_alpha[1] = (a1 > 0.05) ? a1 : 0.0;
    }

    void fit_developmental(const UtilityDataset& D_train, const UtilityDataset& D1, const UtilityDataset& D2, int max_branches_per_ch = 6) {
        estimate_utility_sensitivity(D1);

        for (int c = 0; c < 2; ++c) {
            int step_counter = 0;
            for (int stage = 0; stage <= max_branches_per_ch; ++stage) {
                train_channel(c, D_train, step_counter);
                if (static_cast<int>(branches_[c].size()) >= max_branches_per_ch) break;

                UBranch cand;
                if (!test_utility_bottleneck(c, D1, D2, cand)) break;
                branches_[c].push_back(std::move(cand));
                adam_branches_[c].push_back(UBranchAdam{});
            }
            if (!branches_[c].empty()) {
                train_channel(c, D_train, step_counter);
            }
        }
    }

private:
    std::mt19937 rng_;
    std::array<std::array<double, 2>, 2> w0_{};
    std::array<double, 2> b0_{};
    std::array<std::vector<UBranch>, 2> branches_;

    std::array<std::array<UAdamScalar, 2>, 2> adam_w0_{};
    std::array<UAdamScalar, 2> adam_b0_{};
    std::array<std::vector<UBranchAdam>, 2> adam_branches_;

    void train_channel(int c, const UtilityDataset& ds, int& step_counter, int max_epochs = 450) {
        size_t N = ds.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);
        size_t K = branches_[c].size();
        std::vector<double> loss_hist;
        loss_hist.reserve(max_epochs);

        std::vector<double> phi(3 + K, 0.0), d_phi(3 + K, 0.0);
        std::vector<double> g_sig(K), t_val(K), g_perp(K);
        std::vector<std::array<double, 2>> gwg(K), gwt(K);
        std::vector<double> gbg(K), gbt(K), galpha(K);

        for (int ep = 0; ep < max_epochs; ++ep) {
            step_counter++;
            double loss_sum = 0.0;
            double gb0 = 0.0, gw0[2]{};
            for (size_t j = 0; j < K; ++j) {
                gwg[j] = { 0.0, 0.0 }; gwt[j] = { 0.0, 0.0 };
                gbg[j] = gbt[j] = galpha[j] = 0.0;
            }

            for (size_t i = 0; i < N; ++i) {
                const auto& x = ds.samples[i].x;
                phi[0] = 1.0; phi[1] = x[0]; phi[2] = x[1];
                double y_hat = b0_[c] + w0_[c][0] * x[0] + w0_[c][1] * x[1];

                for (size_t j = 0; j < K; ++j) {
                    double zg = branches_[c][j].w_g[0] * x[0] + branches_[c][j].w_g[1] * x[1] + branches_[c][j].b_g;
                    double zt = branches_[c][j].w_t[0] * x[0] + branches_[c][j].w_t[1] * x[1] + branches_[c][j].b_t;
                    g_sig[j] = MCU6Math::sigmoid(zg);
                    t_val[j] = std::tanh(zt);
                    double raw = g_sig[j] * t_val[j];
                    double proj = 0.0;
                    for (size_t p = 0; p < branches_[c][j].ortho_proj_beta.size(); ++p) {
                        proj += branches_[c][j].ortho_proj_beta[p] * phi[p];
                    }
                    g_perp[j] = raw - proj;
                    phi[3 + j] = g_perp[j];
                    y_hat += branches_[c][j].alpha * g_perp[j];
                }

                double err = y_hat - ds.samples[i].y[c];
                loss_sum += 0.5 * err * err;

                std::fill(d_phi.begin(), d_phi.end(), 0.0);
                gb0 += err;
                gw0[0] += err * x[0]; gw0[1] += err * x[1];
                for (size_t j = 0; j < K; ++j) {
                    d_phi[3 + j] = err * branches_[c][j].alpha;
                    galpha[j] += err * g_perp[j];
                }
                for (int j = static_cast<int>(K) - 1; j >= 0; --j) {
                    size_t uj = static_cast<size_t>(j);
                    double dgperp = d_phi[3 + uj];
                    for (size_t p = 0; p < branches_[c][uj].ortho_proj_beta.size(); ++p) {
                        d_phi[p] -= dgperp * branches_[c][uj].ortho_proj_beta[p];
                    }
                    double dg_pre = dgperp * t_val[uj] * MCU6Math::d_sigmoid_from_y(g_sig[uj]);
                    double dt_pre = dgperp * g_sig[uj] * MCU6Math::d_tanh_from_y(t_val[uj]);
                    gbg[uj] += dg_pre; gbt[uj] += dt_pre;
                    gwg[uj][0] += dg_pre * x[0]; gwg[uj][1] += dg_pre * x[1];
                    gwt[uj][0] += dt_pre * x[0]; gwt[uj][1] += dt_pre * x[1];
                }
            }

            adam_b0_[c].step(b0_[c], gb0 * inv_N, 0.03, step_counter);
            adam_w0_[c][0].step(w0_[c][0], gw0[0] * inv_N, 0.03, step_counter);
            adam_w0_[c][1].step(w0_[c][1], gw0[1] * inv_N, 0.03, step_counter);
            for (size_t j = 0; j < K; ++j) {
                adam_branches_[c][j].alpha.step(branches_[c][j].alpha, galpha[j] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].b_g.step(branches_[c][j].b_g, gbg[j] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].b_t.step(branches_[c][j].b_t, gbt[j] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].w_g[0].step(branches_[c][j].w_g[0], gwg[j][0] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].w_g[1].step(branches_[c][j].w_g[1], gwg[j][1] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].w_t[0].step(branches_[c][j].w_t[0], gwt[j][0] * inv_N, 0.03, step_counter);
                adam_branches_[c][j].w_t[1].step(branches_[c][j].w_t[1], gwt[j][1] * inv_N, 0.03, step_counter);
            }

            double mse = 2.0 * loss_sum * inv_N;
            loss_hist.push_back(mse);
            if (ep >= 25 && std::abs(loss_hist[ep - 25] - mse) / 25.0 < 1e-6) break;
        }
    }

    bool test_utility_bottleneck(int c, const UtilityDataset& D1, const UtilityDataset& D2, UBranch& out_best) {
        double alpha_c = est_alpha[c];
        if (alpha_c <= 1e-6) return false; // 效用敏感度为零，直接门控截断

        double sqrt_alpha = std::sqrt(alpha_c);
        size_t N1 = D1.samples.size();
        size_t N2 = D2.samples.size();

        std::vector<std::vector<double>> Phi1(N1);
        std::vector<double> r1(N1);
        for (size_t i = 0; i < N1; ++i) {
            double y_hat = predict_channel(c, D1.samples[i].x, &Phi1[i]);
            r1[i] = sqrt_alpha * (D1.samples[i].y[c] - y_hat);
        }
        auto r_beta = MCU6Math::project_onto_basis(Phi1, r1, 1e-8);
        std::vector<double> r_perp1(N1);
        for (size_t i = 0; i < N1; ++i) r_perp1[i] = r1[i] - MCU6Math::dot(r_beta, Phi1[i]);

        // 通用多尺度候选池（覆盖两个输入维度与多尺度局部偏置）
        std::vector<UBranch> pool;
        for (int dim = 0; dim < 2; ++dim) {
            const double scales[3] = { 2.5, 5.0, 8.0 };
            const double shifts[3] = { -0.5, 0.0, 0.5 };
            for (double sc : scales) {
                for (double sh : shifts) {
                    UBranch cand;
                    cand.w_g = { 0.0, 0.0 }; cand.w_t = { 0.0, 0.0 };
                    cand.w_g[dim] = sc; cand.w_t[dim] = sc;
                    cand.b_g = -sc * sh; cand.b_t = -sc * sh * 0.5;
                    pool.push_back(std::move(cand));
                }
            }
        }

        size_t M_basis = Phi1[0].size();
        std::vector<std::vector<double>> G_Phi1(M_basis, std::vector<double>(M_basis, 0.0));
        for (size_t i = 0; i < N1; ++i) {
            for (size_t a = 0; a < M_basis; ++a) {
                for (size_t b = a; b < M_basis; ++b) G_Phi1[a][b] += Phi1[i][a] * Phi1[i][b];
            }
        }
        for (size_t a = 0; a < M_basis; ++a) {
            for (size_t b = 0; b < a; ++b) G_Phi1[a][b] = G_Phi1[b][a];
        }

        double best_J = -1.0;
        UBranch best_cand;
        std::vector<double> g_raw(N1), g_sig(N1), t_val(N1), g_perp(N1), rhs(M_basis);

        for (auto& cand : pool) {
            UBranchAdam st;
            for (int step = 1; step <= 45; ++step) {
                std::fill(rhs.begin(), rhs.end(), 0.0);
                for (size_t i = 0; i < N1; ++i) {
                    const auto& x = D1.samples[i].x;
                    g_sig[i] = MCU6Math::sigmoid(cand.w_g[0] * x[0] + cand.w_g[1] * x[1] + cand.b_g);
                    t_val[i] = std::tanh(cand.w_t[0] * x[0] + cand.w_t[1] * x[1] + cand.b_t);
                    g_raw[i] = g_sig[i] * t_val[i];
                    for (size_t a = 0; a < M_basis; ++a) rhs[a] += Phi1[i][a] * g_raw[i];
                }
                auto beta = MCU6Math::solve_linear_system(G_Phi1, rhs, 1e-8);
                double c_dot = 0.0, v_norm2 = 1e-8;
                for (size_t i = 0; i < N1; ++i) {
                    g_perp[i] = g_raw[i] - MCU6Math::dot(beta, Phi1[i]);
                    c_dot += r_perp1[i] * g_perp[i];
                    v_norm2 += g_perp[i] * g_perp[i];
                }
                double coef_r = -2.0 * c_dot / v_norm2;
                double coef_g = 2.0 * c_dot * c_dot / (v_norm2 * v_norm2);
                double gbg = 0.0, gbt = 0.0, gwg[2]{}, gwt[2]{};
                for (size_t i = 0; i < N1; ++i) {
                    double dJ = coef_r * r_perp1[i] + coef_g * g_perp[i];
                    double dzg = dJ * t_val[i] * MCU6Math::d_sigmoid_from_y(g_sig[i]);
                    double dzt = dJ * g_sig[i] * MCU6Math::d_tanh_from_y(t_val[i]);
                    gbg += dzg; gbt += dzt;
                    gwg[0] += dzg * D1.samples[i].x[0]; gwg[1] += dzg * D1.samples[i].x[1];
                    gwt[0] += dzt * D1.samples[i].x[0]; gwt[1] += dzt * D1.samples[i].x[1];
                }
                st.b_g.step(cand.b_g, gbg, 0.08, step);
                st.b_t.step(cand.b_t, gbt, 0.08, step);
                st.w_g[0].step(cand.w_g[0], gwg[0], 0.08, step);
                st.w_g[1].step(cand.w_g[1], gwg[1], 0.08, step);
                st.w_t[0].step(cand.w_t[0], gwt[0], 0.08, step);
                st.w_t[1].step(cand.w_t[1], gwt[1], 0.08, step);
            }

            for (size_t i = 0; i < N1; ++i) g_raw[i] = cand.raw_eval(D1.samples[i].x);
            cand.ortho_proj_beta = MCU6Math::project_onto_basis(Phi1, g_raw, 1e-8);
            double c_dot = 0.0, v_norm2 = 1e-12;
            for (size_t i = 0; i < N1; ++i) {
                double gp = g_raw[i] - MCU6Math::dot(cand.ortho_proj_beta, Phi1[i]);
                c_dot += r_perp1[i] * gp;
                v_norm2 += gp * gp;
            }
            double J = (c_dot * c_dot) / v_norm2;
            if (J > best_J) {
                best_J = J;
                cand.alpha = (c_dot / sqrt_alpha) / v_norm2;
                best_cand = cand;
            }
        }

        // 在独立集 D2 上评估效用加权统计量 Z_util 与效用增益
        double sum_rg = 0.0, sum_g2 = 0.0, sum_r2 = 0.0;
        for (size_t i = 0; i < N2; ++i) {
            std::vector<double> phi2;
            double yh2 = predict_channel(c, D2.samples[i].x, &phi2);
            double r2 = sqrt_alpha * (D2.samples[i].y[c] - yh2);
            double gp2 = best_cand.raw_eval(D2.samples[i].x) - MCU6Math::dot(best_cand.ortho_proj_beta, phi2);
            sum_rg += r2 * gp2;
            sum_g2 += gp2 * gp2;
            sum_r2 += r2 * r2;
        }
        double rho = std::abs(sum_rg / static_cast<double>(N2)) / std::sqrt(sum_g2 / static_cast<double>(N2) + 1e-12);
        double res_std = std::sqrt(sum_r2 / static_cast<double>(N2) + 1e-12);
        double gamma_D2 = rho / res_std;
        double util_gain_D2 = rho * rho;

        if (gamma_D2 > (3.5 / std::sqrt(static_cast<double>(N2))) && util_gain_D2 > 5e-5) {
            out_best = std::move(best_cand);
            return true;
        }
        return false;
    }
};