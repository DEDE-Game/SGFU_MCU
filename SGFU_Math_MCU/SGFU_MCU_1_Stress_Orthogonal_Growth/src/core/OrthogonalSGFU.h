#pragma once
#include "../math/LinearAlgebra.h"
#include "../env/SyntheticTargets.h"
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

struct SGFUBranch {
    std::vector<double> w_g;
    std::vector<double> w_t;
    double b_g = 0.0;
    double b_t = 0.0;
    double alpha = 0.0;
    // 在基础特征与前序正交分支上的固定投影系数 beta（实现函数空间正交化 g_perp = g - beta^T phi）
    std::vector<double> ortho_proj_beta;

    double raw_eval(const std::vector<double>& x) const {
        double zg = MCU1Math::dot(w_g, x) + b_g;
        double zt = MCU1Math::dot(w_t, x) + b_t;
        return MCU1Math::sigmoid(zg) * std::tanh(zt);
    }
};

struct AdamScalarState {
    double m = 0.0;
    double v = 0.0;
};

struct BranchAdamState {
    std::vector<AdamScalarState> w_g, w_t;
    AdamScalarState b_g, b_t, alpha;
    void init(int in_dim) {
        w_g.assign(in_dim, {});
        w_t.assign(in_dim, {});
    }
};

class OrthogonalSGFU {
public:
    struct Config {
        double lr = 0.03;
        int max_stage_epochs = 800;
        int patience_window = 25;
        double plateau_tol = 1e-6;
        double grad_stat_ratio_tol = 0.05; // ||mean_grad|| / (res_std + 1e-6)
        double z_threshold = 3.5;          // 样本拆分正态统计显著性分位数
        double mdl_min_gain = 5e-5;        // 最小有效MSE缩减门槛（防浮噪与过拟合微裂）
        int max_branches = 5;
        int candidate_pool_size = 32;
        int candidate_opt_steps = 60;
        double candidate_lr = 0.08;
    };

    OrthogonalSGFU(int in_dim, unsigned int seed, Config cfg = Config{})
        : in_dim_(in_dim), cfg_(cfg), rng_(seed) {
        w0_.assign(in_dim_, 0.0);
        b0_ = 0.0;
        std::normal_distribution<double> init_dist(0.0, 0.05);
        for (int i = 0; i < in_dim_; ++i) w0_[i] = init_dist(rng_);
        adam_w0_.assign(in_dim_, {});
    }

    int total_nodes() const {
        return 1 + static_cast<int>(branches_.size());
    }

    int total_params() const {
        // 基础线性单元 (in_dim + 1) + 每个分支 (2 * in_dim + 3)
        return (in_dim_ + 1) + static_cast<int>(branches_.size()) * (2 * in_dim_ + 3);
    }

    double pre_split_mse() const { return pre_split_mse_; }
    int total_fissions() const { return total_fissions_; }
    int total_pruned() const { return total_pruned_; }

    // 前向计算：无任何跨语义 x_i 直连，严格在函数基上累加正交残差分支
    double predict_one(const std::vector<double>& x, std::vector<double>* out_basis = nullptr) const {
        std::vector<double> phi;
        phi.reserve(1 + in_dim_ + branches_.size());
        phi.push_back(1.0);
        for (int i = 0; i < in_dim_; ++i) phi.push_back(x[i]);

        double y = b0_ + MCU1Math::dot(w0_, x);

        for (size_t j = 0; j < branches_.size(); ++j) {
            double raw = branches_[j].raw_eval(x);
            double proj = 0.0;
            for (size_t p = 0; p < branches_[j].ortho_proj_beta.size(); ++p) {
                proj += branches_[j].ortho_proj_beta[p] * phi[p];
            }
            double g_perp = raw - proj;
            phi.push_back(g_perp);
            y += branches_[j].alpha * g_perp;
        }
        if (out_basis) *out_basis = std::move(phi);
        return y;
    }

    std::vector<double> predict_batch(const std::vector<std::vector<double>>& X) const {
        std::vector<double> preds(X.size());
        for (size_t i = 0; i < X.size(); ++i) preds[i] = predict_one(X[i]);
        return preds;
    }

    // 执行完整的阶段式发育训练：本地收敛 -> D1搜索 -> D2无偏验证 -> 生长/停机 -> 联合微调与MDL修剪
    void fit_developmental(const Dataset& D_train, const Dataset& D1, const Dataset& D2) {
        int step_counter = 0;
        for (int stage = 0; stage <= cfg_.max_branches; ++stage) {
            // 阶段 1：当前拓扑内部全量参数平稳收敛
            train_current_topology(D_train, step_counter);

            if (stage == 0) {
                pre_split_mse_ = MCU1Math::compute_mse(D2.y, predict_batch(D2.X));
            }

            if (static_cast<int>(branches_.size()) >= cfg_.max_branches) {
                break;
            }

            // 阶段 2：样本拆分残差正交显著性检验 (D1搜索 -> D2检验)
            SGFUBranch candidate;
            double gamma_D2 = 0.0;
            double mse_gain_D2 = 0.0;
            bool should_split = test_orthogonal_bottleneck(D1, D2, candidate, gamma_D2, mse_gain_D2);

            if (!should_split) {
                break; // 统计学判定无结构赤字，停止生长
            }

            // 裂变注入正交新分支
            branches_.push_back(std::move(candidate));
            BranchAdamState b_adam;
            b_adam.init(in_dim_);
            adam_branches_.push_back(std::move(b_adam));
            total_fissions_++;
        }

        // 若发生过分支生长，最后做一轮联合精调与基于D2真实风险下降的MDL剪枝
        if (!branches_.empty()) {
            train_current_topology(D_train, step_counter);
            prune_by_marginal_risk(D2);
            if (!branches_.empty()) {
                train_current_topology(D_train, step_counter);
            }
        }
    }

private:
    int in_dim_;
    Config cfg_;
    std::mt19937 rng_;

    std::vector<double> w0_;
    double b0_ = 0.0;
    std::vector<SGFUBranch> branches_;

    std::vector<AdamScalarState> adam_w0_;
    AdamScalarState adam_b0_;
    std::vector<BranchAdamState> adam_branches_;

    double pre_split_mse_ = 0.0;
    int total_fissions_ = 0;
    int total_pruned_ = 0;

    static void adam_step(double& param, double grad, AdamScalarState& st, double lr, int t) {
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        st.m = beta1 * st.m + (1.0 - beta1) * grad;
        st.v = beta2 * st.v + (1.0 - beta2) * grad * grad;
        double m_hat = st.m / (1.0 - std::pow(beta1, t));
        double v_hat = st.v / (1.0 - std::pow(beta2, t));
        param -= lr * m_hat / (std::sqrt(v_hat) + eps);
    }

    // 在当前固定拓扑下进行批量Adam优化，直到满足局部平稳与平台期条件
    void train_current_topology(const Dataset& ds, int& global_step) {
        size_t N = ds.X.size();
        double inv_N = 1.0 / static_cast<double>(N);
        std::vector<double> loss_history;
        loss_history.reserve(cfg_.max_stage_epochs);

        for (int epoch = 0; epoch < cfg_.max_stage_epochs; ++epoch) {
            global_step++;
            double loss_sum = 0.0;

            std::vector<double> gw0(in_dim_, 0.0);
            double gb0 = 0.0;
            size_t K = branches_.size();
            std::vector<std::vector<double>> gwg(K, std::vector<double>(in_dim_, 0.0));
            std::vector<std::vector<double>> gwt(K, std::vector<double>(in_dim_, 0.0));
            std::vector<double> gbg(K, 0.0), gbt(K, 0.0), galpha(K, 0.0);
            std::vector<double> phi(1 + in_dim_ + K, 0.0);
            std::vector<double> g_sig(K), t_val(K), g_perp(K);
            std::vector<double> d_phi(1 + in_dim_ + K, 0.0);

            for (size_t i = 0; i < N; ++i) {
                const auto& x = ds.X[i];

                // 完整前向并缓存中间门控值（复用内存缓冲区）
                phi[0] = 1.0;
                for (int d = 0; d < in_dim_; ++d) phi[1 + d] = x[d];

                double y_hat = b0_ + MCU1Math::dot(w0_, x);

                for (size_t j = 0; j < K; ++j) {
                    double zg = MCU1Math::dot(branches_[j].w_g, x) + branches_[j].b_g;
                    double zt = MCU1Math::dot(branches_[j].w_t, x) + branches_[j].b_t;
                    g_sig[j] = MCU1Math::sigmoid(zg);
                    t_val[j] = std::tanh(zt);
                    double raw = g_sig[j] * t_val[j];

                    double proj = 0.0;
                    for (size_t p = 0; p < branches_[j].ortho_proj_beta.size(); ++p) {
                        proj += branches_[j].ortho_proj_beta[p] * phi[p];
                    }
                    g_perp[j] = raw - proj;
                    phi[1 + in_dim_ + j] = g_perp[j];
                    y_hat += branches_[j].alpha * g_perp[j];
                }

                double err = y_hat - ds.y[i];
                loss_sum += 0.5 * err * err;

                // 反向传播（按正交基投影链精确传导至基础与分支参数）
                std::fill(d_phi.begin(), d_phi.end(), 0.0);
                gb0 += err;
                for (int d = 0; d < in_dim_; ++d) gw0[d] += err * x[d];
                for (size_t j = 0; j < K; ++j) {
                    d_phi[1 + in_dim_ + j] = err * branches_[j].alpha;
                    galpha[j] += err * g_perp[j];
                }

                for (int j = static_cast<int>(K) - 1; j >= 0; --j) {
                    size_t uj = static_cast<size_t>(j);
                    double d_gperp = d_phi[1 + in_dim_ + uj];
                    // 将投影惩罚传回前序正交基
                    for (size_t p = 0; p < branches_[uj].ortho_proj_beta.size(); ++p) {
                        d_phi[p] -= d_gperp * branches_[uj].ortho_proj_beta[p];
                    }
                    double d_raw = d_gperp;
                    double dg_pre = d_raw * t_val[uj] * MCU1Math::d_sigmoid_from_y(g_sig[uj]);
                    double dt_pre = d_raw * g_sig[uj] * MCU1Math::d_tanh_from_y(t_val[uj]);

                    gbg[uj] += dg_pre;
                    gbt[uj] += dt_pre;
                    for (int d = 0; d < in_dim_; ++d) {
                        gwg[uj][d] += dg_pre * x[d];
                        gwt[uj][d] += dt_pre * x[d];
                    }
                }
                // 注：phi[0]=1 与 phi[1..in_dim]=x 属于输入常量而非参数 b0/w0，故无需将 d_phi[0..in_dim] 回传至 gb0/gw0
            }

            // 计算平均期望梯度模长（条件一：局部稳态检验）
            double grad_sq = gb0 * gb0 * inv_N * inv_N;
            for (int d = 0; d < in_dim_; ++d) {
                double g = gw0[d] * inv_N;
                grad_sq += g * g;
            }
            for (size_t j = 0; j < K; ++j) {
                double ga = galpha[j] * inv_N;
                double gg = gbg[j] * inv_N;
                double gt = gbt[j] * inv_N;
                grad_sq += ga * ga + gg * gg + gt * gt;
                for (int d = 0; d < in_dim_; ++d) {
                    double uwg = gwg[j][d] * inv_N;
                    double uwt = gwt[j][d] * inv_N;
                    grad_sq += uwg * uwg + uwt * uwt;
                }
            }
            double mean_grad_norm = std::sqrt(grad_sq);
            double curr_mse = 2.0 * loss_sum * inv_N;
            loss_history.push_back(curr_mse);

            // 更新参数
            adam_step(b0_, gb0 * inv_N, adam_b0_, cfg_.lr, global_step);
            for (int d = 0; d < in_dim_; ++d) {
                adam_step(w0_[d], gw0[d] * inv_N, adam_w0_[d], cfg_.lr, global_step);
            }
            for (size_t j = 0; j < K; ++j) {
                adam_step(branches_[j].alpha, galpha[j] * inv_N, adam_branches_[j].alpha, cfg_.lr, global_step);
                adam_step(branches_[j].b_g, gbg[j] * inv_N, adam_branches_[j].b_g, cfg_.lr, global_step);
                adam_step(branches_[j].b_t, gbt[j] * inv_N, adam_branches_[j].b_t, cfg_.lr, global_step);
                for (int d = 0; d < in_dim_; ++d) {
                    adam_step(branches_[j].w_g[d], gwg[j][d] * inv_N, adam_branches_[j].w_g[d], cfg_.lr, global_step);
                    adam_step(branches_[j].w_t[d], gwt[j][d] * inv_N, adam_branches_[j].w_t[d], cfg_.lr, global_step);
                }
            }

            // 检查稳态退出条件
            if (epoch >= cfg_.patience_window) {
                double prev_mse = loss_history[epoch - cfg_.patience_window];
                double slope = std::abs(prev_mse - curr_mse) / static_cast<double>(cfg_.patience_window);
                double res_std = std::sqrt(curr_mse + 1e-12);
                if (slope < cfg_.plateau_tol && (mean_grad_norm / (res_std + 1e-6)) < cfg_.grad_stat_ratio_tol) {
                    break;
                }
            }
        }
    }

    // 阶段2：在D1上寻找最优正交残差方向，并在完全独立的D2上执行统计学假设检验
    bool test_orthogonal_bottleneck(const Dataset& D1, const Dataset& D2, SGFUBranch& out_best, double& out_gamma_D2, double& out_gain_D2) {
        size_t N1 = D1.X.size();
        size_t N2 = D2.X.size();

        // 1. 构建 D1 的已有正交基矩阵 Phi1 与残差向量 r1
        std::vector<std::vector<double>> Phi1(N1);
        std::vector<double> r1(N1);
        for (size_t i = 0; i < N1; ++i) {
            double y_hat = predict_one(D1.X[i], &Phi1[i]);
            r1[i] = D1.y[i] - y_hat;
        }
        // 计算残差中真正正交于 Phi1 的分量 r_perp1 = (I - Pi_Phi1) r1
        std::vector<double> r_beta = MCU1Math::project_onto_basis(Phi1, r1, 1e-8);
        std::vector<double> r_perp1(N1);
        for (size_t i = 0; i < N1; ++i) {
            r_perp1[i] = r1[i] - MCU1Math::dot(r_beta, Phi1[i]);
        }

        // 2. 在 D1 上通过多起点 + 二维轴正交探针优化最大化 J = <r_perp1, g>^2 / ||g_perp||^2
        std::vector<SGFUBranch> pool;
        pool.reserve(cfg_.candidate_pool_size);

        // 注入破除对称鞍点的通用探针：不指定特定下标，先遍历通用坐标pair(a!=b)再补充随机正交对(w_t _|_ w_g)
        if (in_dim_ >= 2) {
            double scales[2] = { 4.0, 10.0 };
            for (int a = 0; a < in_dim_ && static_cast<int>(pool.size()) < cfg_.candidate_pool_size / 2; ++a) {
                for (int b = 0; b < in_dim_ && static_cast<int>(pool.size()) < cfg_.candidate_pool_size / 2; ++b) {
                    if (a == b) continue;
                    for (double s : scales) {
                        SGFUBranch c;
                        c.w_g.assign(in_dim_, 0.0); c.w_t.assign(in_dim_, 0.0);
                        c.w_g[a] = s; c.w_t[b] = s;
                        pool.push_back(std::move(c));
                    }
                }
            }
        }
        // 多尺度随机方向 + Gram-Schmidt 正交向量对候选池
        while (static_cast<int>(pool.size()) < cfg_.candidate_pool_size) {
            SGFUBranch c;
            c.w_g.resize(in_dim_); c.w_t.resize(in_dim_);
            double scale = (pool.size() % 3 == 0) ? 1.5 : ((pool.size() % 3 == 1) ? 4.0 : 9.0);
            std::normal_distribution<double> w_dist(0.0, scale);
            std::uniform_real_distribution<double> b_dist(-1.0, 1.0);
            for (int d = 0; d < in_dim_; ++d) {
                c.w_g[d] = w_dist(rng_);
                c.w_t[d] = w_dist(rng_);
            }
            if (in_dim_ >= 2 && (pool.size() % 2 == 0)) {
                double wg_n2 = MCU1Math::dot(c.w_g, c.w_g) + 1e-12;
                double proj = MCU1Math::dot(c.w_g, c.w_t) / wg_n2;
                for (int d = 0; d < in_dim_; ++d) c.w_t[d] -= proj * c.w_g[d];
            }
            c.b_g = b_dist(rng_) * scale * 0.5;
            c.b_t = b_dist(rng_) * 0.5;
            pool.push_back(std::move(c));
        }

        // 预计算不变基矩阵 G_Phi1 = Phi1^T * Phi1，避免在 32*60 次搜索步中重复构造
        size_t M_basis = Phi1[0].size();
        std::vector<std::vector<double>> G_Phi1(M_basis, std::vector<double>(M_basis, 0.0));
        for (size_t i = 0; i < N1; ++i) {
            for (size_t a = 0; a < M_basis; ++a) {
                for (size_t b = a; b < M_basis; ++b) {
                    G_Phi1[a][b] += Phi1[i][a] * Phi1[i][b];
                }
            }
        }
        for (size_t a = 0; a < M_basis; ++a) {
            for (size_t b = 0; b < a; ++b) G_Phi1[a][b] = G_Phi1[b][a];
        }

        double best_J_D1 = -1.0;
        SGFUBranch best_cand;
        std::vector<double> g_raw(N1), g_sig(N1), t_val(N1), g_perp(N1);
        std::vector<double> rhs_buf(M_basis, 0.0);
        std::vector<double> gwg(in_dim_, 0.0), gwt(in_dim_, 0.0);

        for (auto& cand : pool) {
            BranchAdamState st;
            st.init(in_dim_);

            for (int step = 1; step <= cfg_.candidate_opt_steps; ++step) {
                std::fill(rhs_buf.begin(), rhs_buf.end(), 0.0);
                for (size_t i = 0; i < N1; ++i) {
                    double zg = MCU1Math::dot(cand.w_g, D1.X[i]) + cand.b_g;
                    double zt = MCU1Math::dot(cand.w_t, D1.X[i]) + cand.b_t;
                    g_sig[i] = MCU1Math::sigmoid(zg);
                    t_val[i] = std::tanh(zt);
                    double gr = g_sig[i] * t_val[i];
                    g_raw[i] = gr;
                    for (size_t a = 0; a < M_basis; ++a) rhs_buf[a] += Phi1[i][a] * gr;
                }
                auto beta = MCU1Math::solve_linear_system(G_Phi1, rhs_buf, 1e-8);
                double c_dot = 0.0, v_norm2 = 1e-8;
                for (size_t i = 0; i < N1; ++i) {
                    g_perp[i] = g_raw[i] - MCU1Math::dot(beta, Phi1[i]);
                    c_dot += r_perp1[i] * g_perp[i];
                    v_norm2 += g_perp[i] * g_perp[i];
                }

                // 精确解析梯度：d(-J)/dg_i = -(2c/v)*r_perp1[i] + (2c^2/v^2)*g_perp[i]
                double coef_r = -2.0 * c_dot / v_norm2;
                double coef_g = 2.0 * c_dot * c_dot / (v_norm2 * v_norm2);

                std::fill(gwg.begin(), gwg.end(), 0.0);
                std::fill(gwt.begin(), gwt.end(), 0.0);
                double gbg = 0.0, gbt = 0.0;
                for (size_t i = 0; i < N1; ++i) {
                    double dJ = coef_r * r_perp1[i] + coef_g * g_perp[i];
                    double d_zg = dJ * t_val[i] * MCU1Math::d_sigmoid_from_y(g_sig[i]);
                    double d_zt = dJ * g_sig[i] * MCU1Math::d_tanh_from_y(t_val[i]);
                    gbg += d_zg;
                    gbt += d_zt;
                    for (int d = 0; d < in_dim_; ++d) {
                        gwg[d] += d_zg * D1.X[i][d];
                        gwt[d] += d_zt * D1.X[i][d];
                    }
                }
                adam_step(cand.b_g, gbg, st.b_g, cfg_.candidate_lr, step);
                adam_step(cand.b_t, gbt, st.b_t, cfg_.candidate_lr, step);
                for (int d = 0; d < in_dim_; ++d) {
                    adam_step(cand.w_g[d], gwg[d], st.w_g[d], cfg_.candidate_lr, step);
                    adam_step(cand.w_t[d], gwt[d], st.w_t[d], cfg_.candidate_lr, step);
                }
            }

            // 评估最终 D1 投影目标并冻结 ortho_proj_beta
            for (size_t i = 0; i < N1; ++i) g_raw[i] = cand.raw_eval(D1.X[i]);
            cand.ortho_proj_beta = MCU1Math::project_onto_basis(Phi1, g_raw, 1e-8);
            double c_dot = 0.0, v_norm2 = 1e-12;
            for (size_t i = 0; i < N1; ++i) {
                double gp = g_raw[i] - MCU1Math::dot(cand.ortho_proj_beta, Phi1[i]);
                c_dot += r_perp1[i] * gp;
                v_norm2 += gp * gp;
            }
            double J = (c_dot * c_dot) / v_norm2;
            if (J > best_J_D1) {
                best_J_D1 = J;
                cand.alpha = c_dot / v_norm2;
                best_cand = cand;
            }
        }

        // 3. 在完全独立的验证集 D2 上评估无偏相关比 gamma_D2
        double sum_rg = 0.0, sum_g2 = 0.0, sum_r2 = 0.0;
        for (size_t i = 0; i < N2; ++i) {
            std::vector<double> phi2;
            double y_hat2 = predict_one(D2.X[i], &phi2);
            double r2 = D2.y[i] - y_hat2;
            double gp2 = best_cand.raw_eval(D2.X[i]) - MCU1Math::dot(best_cand.ortho_proj_beta, phi2);
            sum_rg += r2 * gp2;
            sum_g2 += gp2 * gp2;
            sum_r2 += r2 * r2;
        }

        double rho_D2 = std::abs(sum_rg / static_cast<double>(N2)) / std::sqrt(sum_g2 / static_cast<double>(N2) + 1e-12);
        double res_std_D2 = std::sqrt(sum_r2 / static_cast<double>(N2) + 1e-12);
        out_gamma_D2 = rho_D2 / res_std_D2;
        out_gain_D2 = rho_D2 * rho_D2;

        double stat_threshold = cfg_.z_threshold / std::sqrt(static_cast<double>(N2));
        if (out_gamma_D2 > stat_threshold && out_gain_D2 > cfg_.mdl_min_gain) {
            out_best = std::move(best_cand);
            return true;
        }
        return false;
    }

    // 基于 D2 真实风险增量的 MDL 凋亡剪枝（废弃原能量比contribution_score）
    void prune_by_marginal_risk(const Dataset& D2) {
        for (int j = static_cast<int>(branches_.size()) - 1; j >= 0; --j) {
            double mse_full = MCU1Math::compute_mse(D2.y, predict_batch(D2.X));
            auto saved_branch = branches_[j];
            auto saved_adam = adam_branches_[j];

            // 暂隐并测量风险增量 C_j = MSE(without j) - MSE(full)
            // 注意：由于后序分支依赖前序phi维度，这里仅在不破坏后序索引前提下从末支起评估
            // 若移除中间分支会导致后序beta维度错位，仅把最后未产生正交收益或置零alpha后测试
            branches_[j].alpha = 0.0;
            double mse_without = MCU1Math::compute_mse(D2.y, predict_batch(D2.X));
            double marginal_contrib = mse_without - mse_full;

            if (marginal_contrib < cfg_.mdl_min_gain && j == static_cast<int>(branches_.size()) - 1) {
                branches_.pop_back();
                adam_branches_.pop_back();
                total_pruned_++;
            } else {
                branches_[j] = saved_branch;
                adam_branches_[j] = saved_adam;
                break;
            }
        }
    }
};