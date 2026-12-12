#pragma once
#include "../math/TemporalMath.h"
#include "../env/ActivePOMDPEnv.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

struct RealTransition {
    double p0;
    double cost;
    int a1;          // 0=PASSIVE, 1=PROBE
    double obs;
    double theta;    // 真隐状态 in {-1, +1}
    double reward;
};

// 显式内部生成式世界模型：从真实经验流在线学习 P(o | a1, theta) 的均值与噪声标准差
struct LearnedWorldModel {
    // 索引 [a1][theta_idx (0->-1, 1->+1)]
    double sum_o[2][2] = {};
    int cnt[2][2] = {};
    double sum_sq_err[2] = {};
    int cnt_a[2] = {};

    double mu_hat[2][2] = {};
    double sigma_hat[2] = { 1.0, 1.0 };

    void observe_and_update(int a1, double theta, double obs) {
        int tidx = (theta > 0.0) ? 1 : 0;
        sum_o[a1][tidx] += obs;
        cnt[a1][tidx]++;
        mu_hat[a1][tidx] = sum_o[a1][tidx] / static_cast<double>(cnt[a1][tidx]);

        double err = obs - mu_hat[a1][tidx];
        sum_sq_err[a1] += err * err;
        cnt_a[a1]++;
        if (cnt_a[a1] >= 2) {
            double var = sum_sq_err[a1] / static_cast<double>(cnt_a[a1]);
            sigma_hat[a1] = std::max(0.10, std::sqrt(var));
        }
    }

    double sample_dream_obs(int a1, double theta, bool corrupted_invert, std::mt19937& rng) const {
        std::normal_distribution<double> n01(0.0, 1.0);
        if (corrupted_invert) {
            // 反例毒化控制：强行向世界模型注入反向观测规律 o_hat = -theta + eta
            double mu = (a1 == 1) ? (-theta) : 0.0;
            double sig = (a1 == 1) ? ActivePOMDPEnv::SIGMA_O : 1.0;
            return mu + sig * n01(rng);
        }
        int tidx = (theta > 0.0) ? 1 : 0;
        // 尚无某侧样本时保持高不确定度中性先验，随着真实交互逐渐精确收敛
        double mu = (cnt[a1][tidx] > 0) ? mu_hat[a1][tidx] : 0.0;
        double sig = (cnt_a[a1] >= 2) ? sigma_hat[a1] : 1.0;
        return mu + sig * n01(rng);
    }
};

// 阶段2推断网络：预测 P(theta=+1 | p0, a1, o)
class Stage2InferenceNet {
public:
    static constexpr int H = 12;
    static constexpr int IN_DIM = 4;

    void init(std::mt19937& rng) {
        std::normal_distribution<double> w_dist(0.0, 0.5);
        for (int i = 0; i < H; ++i) {
            b1_[i] = 0.0;
            v_[i] = w_dist(rng) * 0.4;
            for (int j = 0; j < IN_DIM; ++j) W1_[i][j] = w_dist(rng);
        }
        b2_ = 0.0;
    }

    double predict_prob_pos(double p0, int a1, double obs, std::array<double, H>* out_h = nullptr) const {
        double f[IN_DIM] = { p0 - 0.75, static_cast<double>(a1) - 0.5, obs, static_cast<double>(a1) * obs };
        double z2 = b2_;
        for (int i = 0; i < H; ++i) {
            double z1 = b1_[i];
            for (int j = 0; j < IN_DIM; ++j) z1 += W1_[i][j] * f[j];
            double h = std::tanh(z1);
            if (out_h) (*out_h)[i] = h;
            z2 += v_[i] * h;
        }
        return MCU4Math::sigmoid(z2);
    }

    void update_batch(const std::vector<std::array<double, 4>>& samples_pao_theta, double lr, int step_t) {
        size_t B = samples_pao_theta.size();
        if (B == 0) return;
        double inv_B = 1.0 / static_cast<double>(B);

        double gW1[H][IN_DIM] = {}, gb1[H] = {}, gv[H] = {}, gb2 = 0.0;
        std::array<double, H> h{};

        for (size_t k = 0; k < B; ++k) {
            double p0 = samples_pao_theta[k][0];
            int a1 = static_cast<int>(samples_pao_theta[k][1]);
            double obs = samples_pao_theta[k][2];
            double y01 = (samples_pao_theta[k][3] > 0.0) ? 1.0 : 0.0;

            double f[IN_DIM] = { p0 - 0.75, static_cast<double>(a1) - 0.5, obs, static_cast<double>(a1) * obs };
            double q = predict_prob_pos(p0, a1, obs, &h);
            double dz2 = q - y01; // BCE 对 logit 的精确梯度

            gb2 += dz2;
            for (int i = 0; i < H; ++i) {
                gv[i] += dz2 * h[i];
                double dz1 = dz2 * v_[i] * (1.0 - h[i] * h[i]);
                gb1[i] += dz1;
                for (int j = 0; j < IN_DIM; ++j) gW1[i][j] += dz1 * f[j];
            }
        }

        ab2_.step(b2_, gb2 * inv_B, lr, step_t);
        for (int i = 0; i < H; ++i) {
            av_[i].step(v_[i], gv[i] * inv_B, lr, step_t);
            ab1_[i].step(b1_[i], gb1[i] * inv_B, lr, step_t);
            for (int j = 0; j < IN_DIM; ++j) aW1_[i][j].step(W1_[i][j], gW1[i][j] * inv_B, lr, step_t);
        }
    }

private:
    double W1_[H][IN_DIM]{}, b1_[H]{}, v_[H]{}, b2_ = 0.0;
    MCU4Math::AdamScalar aW1_[H][IN_DIM]{}, ab1_[H]{}, av_[H]{}, ab2_{};
};

// 阶段1期望价值/主动探测网络：输入上下文 (p0, c)，输出 Q(s0, PASSIVE) 与 Q(s0, PROBE)
class Stage1PolicyNet {
public:
    static constexpr int H = 12;

    void init(std::mt19937& rng) {
        std::normal_distribution<double> w_dist(0.0, 0.4);
        for (int i = 0; i < H; ++i) {
            b1_[i] = 0.0;
            W1_[i][0] = w_dist(rng);
            W1_[i][1] = w_dist(rng);
            V_[0][i] = w_dist(rng) * 0.2;
            V_[1][i] = w_dist(rng) * 0.2;
        }
        b2_[0] = b2_[1] = 0.0;
    }

    std::array<double, 2> predict_q(double p0, double cost, std::array<double, H>* out_h = nullptr) const {
        double f0 = p0 - 0.75;
        double f1 = cost - 0.55;
        std::array<double, 2> q = { b2_[0], b2_[1] };
        for (int i = 0; i < H; ++i) {
            double h = std::tanh(W1_[i][0] * f0 + W1_[i][1] * f1 + b1_[i]);
            if (out_h) (*out_h)[i] = h;
            q[0] += V_[0][i] * h;
            q[1] += V_[1][i] * h;
        }
        return q;
    }

    int select_greedy_action(double p0, double cost) const {
        auto q = predict_q(p0, cost);
        return (q[1] > q[0]) ? 1 : 0;
    }

    // batch 元素: [p0, cost, action(0 or 1), target_return]
    void update_batch(const std::vector<std::array<double, 4>>& q_samples, double lr, int step_t) {
        size_t B = q_samples.size();
        if (B == 0) return;
        double inv_B = 1.0 / static_cast<double>(B);

        double gW1[H][2] = {}, gb1[H] = {}, gV[2][H] = {}, gb2[2] = {};
        std::array<double, H> h{};

        for (size_t k = 0; k < B; ++k) {
            double p0 = q_samples[k][0];
            double cost = q_samples[k][1];
            int a = static_cast<int>(q_samples[k][2]);
            double tgt = q_samples[k][3];

            double f0 = p0 - 0.75;
            double f1 = cost - 0.55;
            auto q = predict_q(p0, cost, &h);
            double err = q[a] - tgt;

            gb2[a] += err;
            for (int i = 0; i < H; ++i) {
                gV[a][i] += err * h[i];
                double dz1 = err * V_[a][i] * (1.0 - h[i] * h[i]);
                gb1[i] += dz1;
                gW1[i][0] += dz1 * f0;
                gW1[i][1] += dz1 * f1;
            }
        }

        ab2_[0].step(b2_[0], gb2[0] * inv_B, lr, step_t);
        ab2_[1].step(b2_[1], gb2[1] * inv_B, lr, step_t);
        for (int i = 0; i < H; ++i) {
            aV_[0][i].step(V_[0][i], gV[0][i] * inv_B, lr, step_t);
            aV_[1][i].step(V_[1][i], gV[1][i] * inv_B, lr, step_t);
            ab1_[i].step(b1_[i], gb1[i] * inv_B, lr, step_t);
            aW1_[i][0].step(W1_[i][0], gW1[i][0] * inv_B, lr, step_t);
            aW1_[i][1].step(W1_[i][1], gW1[i][1] * inv_B, lr, step_t);
        }
    }

private:
    double W1_[H][2]{}, b1_[H]{}, V_[2][H]{}, b2_[2]{};
    MCU4Math::AdamScalar aW1_[H][2]{}, ab1_[H]{}, aV_[2][H]{}, ab2_[2]{};
};

class ActiveFEPDynaAgent {
public:
    enum class DynaMode {
        NO_DREAM = 0,          // 纯无模型真实回放基线
        TRUE_MODEL_DYNA,       // 真习得世界模型梦境闭环
        CORRUPTED_MODEL_DYNA   // 注入反向错误规律的毒化世界模型梦境反例
    };

    struct EvalMetrics {
        double boundary_match_rate = 0.0;
        double mean_return = 0.0;
        double bayes_opt_return = 0.0;
        double return_gap = 0.0;
    };

    ActiveFEPDynaAgent(DynaMode mode, unsigned int seed) : mode_(mode), rng_(seed) {
        infer_net_.init(rng_);
        policy_net_.init(rng_);
    }

    // 在固定 400 点 (p0, c) 测试网格上评估智能体在真实环境下的实际策略边界一致率与预期回报
    EvalMetrics evaluate_on_real_grid(const std::vector<POMDPContext>& grid, unsigned int eval_seed) const {
        std::mt19937 erng(eval_seed);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> n01(0.0, 1.0);

        int match_cnt = 0;
        double sum_ret = 0.0;
        double sum_opt = 0.0;
        constexpr int MC_PER_POINT = 32;

        for (const auto& ctx : grid) {
            int agent_a1 = policy_net_.select_greedy_action(ctx.p0, ctx.cost);
            int opt_a1 = (ctx.cost < MCU4Math::bayes_critical_cost(ctx.p0, ActivePOMDPEnv::SIGMA_O)) ? 1 : 0;
            if (agent_a1 == opt_a1) match_cnt++;

            sum_opt += MCU4Math::bayes_optimal_return(ctx.p0, ctx.cost, ActivePOMDPEnv::SIGMA_O);

            double pt_ret = 0.0;
            for (int k = 0; k < MC_PER_POINT; ++k) {
                double theta = (u01(erng) < ctx.p0) ? 1.0 : -1.0;
                double o = (agent_a1 == 1) ? (theta + ActivePOMDPEnv::SIGMA_O * n01(erng)) : n01(erng);
                double q_pos = infer_net_.predict_prob_pos(ctx.p0, agent_a1, o);
                double theta_hat = (q_pos >= 0.5) ? 1.0 : -1.0;
                double r1 = (agent_a1 == 1) ? (-ctx.cost) : 0.0;
                double r2 = (theta_hat == theta) ? 1.0 : -1.0;
                pt_ret += (r1 + r2);
            }
            sum_ret += pt_ret / static_cast<double>(MC_PER_POINT);
        }

        double n = static_cast<double>(grid.size());
        EvalMetrics em;
        em.boundary_match_rate = static_cast<double>(match_cnt) / n;
        em.mean_return = sum_ret / n;
        em.bayes_opt_return = sum_opt / n;
        em.return_gap = em.bayes_opt_return - em.mean_return;
        return em;
    }

    // 交互 max_real_eps 局真实环境，返回首次达到 (boundary_match >= 0.95 && return_gap <= 0.04) 所需的真实交互局数
    int run_learning(const std::vector<POMDPContext>& eval_grid, int max_real_eps, EvalMetrics& out_final_metrics) {
        int real_eps_to_converge = max_real_eps;
        bool converged = false;
        int grad_step = 0;

        std::vector<std::array<double, 4>> infer_batch;
        std::vector<std::array<double, 4>> q_batch;
        infer_batch.reserve(64);
        q_batch.reserve(64);

        for (int ep = 1; ep <= max_real_eps; ++ep) {
            // 1. 与真实环境交互 1 回合
            auto real_ep = ActivePOMDPEnv::sample_episode(rng_);
            double eps_explore = std::max(0.05, 0.45 * std::exp(-static_cast<double>(ep) / 70.0));
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            int a1 = (u01(rng_) < eps_explore)
                ? static_cast<int>(rng_() % 2)
                : policy_net_.select_greedy_action(real_ep.p0, real_ep.cost);

            double obs = (a1 == 1) ? real_ep.obs_probe : real_ep.obs_passive;
            double q_pos = infer_net_.predict_prob_pos(real_ep.p0, a1, obs);
            double theta_hat = (q_pos >= 0.5) ? 1.0 : -1.0;
            double r1 = (a1 == 1) ? (-real_ep.cost) : 0.0;
            double r2 = (theta_hat == real_ep.theta) ? 1.0 : -1.0;
            double R = r1 + r2;

            real_buffer_.push_back({ real_ep.p0, real_ep.cost, a1, obs, real_ep.theta, R });
            world_model_.observe_and_update(a1, real_ep.theta, obs);

            // 2. 构建更新批：No-Dream 仅用真实回放；Dyna 叠加从世界模型展开的想象轨迹
            grad_step++;
            infer_batch.clear();
            q_batch.clear();

            // 从真实经验池采样最多 16 条
            size_t real_sample_cnt = std::min<size_t>(16, real_buffer_.size());
            for (size_t k = 0; k < real_sample_cnt; ++k) {
                const auto& tr = real_buffer_[rng_() % real_buffer_.size()];
                infer_batch.push_back({ tr.p0, static_cast<double>(tr.a1), tr.obs, tr.theta });
                // 对真实回放重算当前阶段2决策下的回报（减少过时策略噪声）
                double q_curr = infer_net_.predict_prob_pos(tr.p0, tr.a1, tr.obs);
                double th_curr = (q_curr >= 0.5) ? 1.0 : -1.0;
                double ret_curr = (tr.a1 == 1 ? -tr.cost : 0.0) + (th_curr == tr.theta ? 1.0 : -1.0);
                q_batch.push_back({ tr.p0, tr.cost, static_cast<double>(tr.a1), ret_curr });
            }

            if (mode_ != DynaMode::NO_DREAM && real_buffer_.size() >= 10) {
                bool invert_corrupt = (mode_ == DynaMode::CORRUPTED_MODEL_DYNA);
                std::uniform_real_distribution<double> p_dist(0.5, 0.99);
                std::uniform_real_distribution<double> c_dist(0.02, 1.10);

                // 32 次离线世界模型梦境推演（同时反事实推演 a=0 与 a=1 的期望回报与自由能消歧）
                for (int d = 0; d < 32; ++d) {
                    double dp0 = p_dist(rng_);
                    double dc = c_dist(rng_);
                    double dtheta = (u01(rng_) < dp0) ? 1.0 : -1.0;

                    for (int da = 0; da <= 1; ++da) {
                        double dobs = world_model_.sample_dream_obs(da, dtheta, invert_corrupt, rng_);
                        infer_batch.push_back({ dp0, static_cast<double>(da), dobs, dtheta });

                        double dq_pos = infer_net_.predict_prob_pos(dp0, da, dobs);
                        double dth_hat = (dq_pos >= 0.5) ? 1.0 : -1.0;
                        double dr1 = (da == 1) ? (-dc) : 0.0;
                        double dr2 = (dth_hat == dtheta) ? 1.0 : -1.0;
                        q_batch.push_back({ dp0, dc, static_cast<double>(da), dr1 + dr2 });
                    }
                }
            }

            double lr = 0.003 + 0.027 * (1.0 - static_cast<double>(ep) / static_cast<double>(max_real_eps));
            infer_net_.update_batch(infer_batch, lr, grad_step);
            policy_net_.update_batch(q_batch, lr, grad_step);

            if (ep % 20 == 0 || ep == max_real_eps) {
                auto em = evaluate_on_real_grid(eval_grid, 90000u + static_cast<unsigned int>(ep));
                out_final_metrics = em;
                if (!converged && em.boundary_match_rate >= 0.95 && em.return_gap <= 0.04) {
                    real_eps_to_converge = ep;
                    converged = true;
                }
            }
        }
        return real_eps_to_converge;
    }

private:
    DynaMode mode_;
    std::mt19937 rng_;
    LearnedWorldModel world_model_;
    Stage2InferenceNet infer_net_;
    Stage1PolicyNet policy_net_;
    std::vector<RealTransition> real_buffer_;
};