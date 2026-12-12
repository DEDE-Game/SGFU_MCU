#pragma once
#include "../math/LinearAlgebra.h"
#include "../env/SyntheticTargets.h"
#include "OrthogonalSGFU.h"
#include <vector>
#include <random>
#include <cmath>

// 1. 静态残差 MLP 基线（沿用原 StaticBaseLine 架构并接入 Adam 公平对比）
class StaticResidualMLP {
public:
    StaticResidualMLP(int in_dim, int hidden_dim, int num_hidden_layers, unsigned int seed)
        : in_dim_(in_dim), h_dim_(hidden_dim), L_(num_hidden_layers) {
        std::mt19937 rng(seed);
        W_.resize(L_ + 1);
        b_.resize(L_ + 1);
        mW_.resize(L_ + 1);
        vW_.resize(L_ + 1);
        mb_.resize(L_ + 1);
        vb_.resize(L_ + 1);

        for (int l = 0; l <= L_; ++l) {
            int r = (l == L_) ? 1 : h_dim_;
            int c = (l == 0) ? in_dim_ : h_dim_;
            double std_dev = std::sqrt(2.0 / static_cast<double>(c));
            std::normal_distribution<double> dist(0.0, std_dev);
            W_[l].resize(r * c);
            b_[l].assign(r, 0.0);
            mW_[l].assign(r * c, 0.0);
            vW_[l].assign(r * c, 0.0);
            mb_[l].assign(r, 0.0);
            vb_[l].assign(r, 0.0);
            for (auto& w : W_[l]) w = dist(rng);
        }
    }

    int total_params() const {
        int p = 0;
        for (size_t l = 0; l < W_.size(); ++l) {
            p += static_cast<int>(W_[l].size() + b_[l].size());
        }
        return p;
    }

    double forward_one(const std::vector<double>& x,
                       std::vector<std::vector<double>>* acts = nullptr,
                       std::vector<std::vector<double>>* nonlin_acts = nullptr) const {
        if (acts) {
            acts->clear();
            acts->push_back(x);
        }
        if (nonlin_acts) {
            nonlin_acts->clear();
        }
        std::vector<double> curr = x;
        for (int l = 0; l <= L_; ++l) {
            int r = static_cast<int>(b_[l].size());
            int c = static_cast<int>(curr.size());
            std::vector<double> h(r, 0.0);
            for (int i = 0; i < r; ++i) {
                double s = b_[l][i];
                for (int j = 0; j < c; ++j) s += W_[l][i * c + j] * curr[j];
                h[i] = (l == L_) ? s : std::tanh(s);
            }
            if (nonlin_acts) nonlin_acts->push_back(h);

            std::vector<double> next = h;
            if (l > 0 && l < L_ && next.size() == curr.size()) {
                for (size_t i = 0; i < next.size(); ++i) next[i] += curr[i];
            }
            curr = std::move(next);
            if (acts) acts->push_back(curr);
        }
        return curr[0];
    }

    std::vector<double> predict_batch(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out(X.size());
        for (size_t i = 0; i < X.size(); ++i) out[i] = forward_one(X[i]);
        return out;
    }

    void train(const Dataset& ds, int epochs = 800, double lr = 0.03) {
        size_t N = ds.X.size();
        double inv_N = 1.0 / static_cast<double>(N);
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

        for (int ep = 1; ep <= epochs; ++ep) {
            std::vector<std::vector<double>> gW(L_ + 1), gb(L_ + 1);
            for (int l = 0; l <= L_; ++l) {
                gW[l].assign(W_[l].size(), 0.0);
                gb[l].assign(b_[l].size(), 0.0);
            }

            std::vector<std::vector<double>> acts(L_ + 2);
            std::vector<std::vector<double>> nonlin_acts(L_ + 1);
            acts[0].resize(in_dim_);
            for (int l = 0; l <= L_; ++l) {
                int r = static_cast<int>(b_[l].size());
                acts[l + 1].resize(r);
                nonlin_acts[l].resize(r);
            }
            std::vector<double> grad_act(h_dim_, 0.0), grad_z(h_dim_, 0.0), prev_grad_act(std::max(in_dim_, h_dim_), 0.0);

            for (size_t idx = 0; idx < N; ++idx) {
                // 原地前向计算（零堆分配）
                for (int d = 0; d < in_dim_; ++d) acts[0][d] = ds.X[idx][d];
                for (int l = 0; l <= L_; ++l) {
                    int r = static_cast<int>(b_[l].size());
                    int c = static_cast<int>(acts[l].size());
                    for (int i = 0; i < r; ++i) {
                        double s = b_[l][i];
                        for (int j = 0; j < c; ++j) s += W_[l][i * c + j] * acts[l][j];
                        double val = (l == L_) ? s : std::tanh(s);
                        nonlin_acts[l][i] = val;
                        acts[l + 1][i] = val;
                    }
                    if (l > 0 && l < L_ && r == c) {
                        for (int i = 0; i < r; ++i) acts[l + 1][i] += acts[l][i];
                    }
                }
                double y_hat = acts[L_ + 1][0];
                grad_act[0] = y_hat - ds.y[idx];

                for (int l = L_; l >= 0; --l) {
                    int r = static_cast<int>(b_[l].size());
                    int c = static_cast<int>(acts[l].size());
                    for (int i = 0; i < r; ++i) {
                        if (l == L_) {
                            grad_z[i] = grad_act[i];
                        } else {
                            double h = nonlin_acts[l][i];
                            grad_z[i] = grad_act[i] * (1.0 - h * h);
                        }
                    }

                    for (int j = 0; j < c; ++j) prev_grad_act[j] = 0.0;
                    for (int i = 0; i < r; ++i) {
                        double dz = grad_z[i];
                        gb[l][i] += dz;
                        for (int j = 0; j < c; ++j) {
                            gW[l][i * c + j] += dz * acts[l][j];
                            prev_grad_act[j] += dz * W_[l][i * c + j];
                        }
                    }
                    if (l > 0 && l < L_ && r == c) {
                        for (int j = 0; j < c; ++j) {
                            prev_grad_act[j] += grad_act[j];
                        }
                    }
                    for (int j = 0; j < c; ++j) grad_act[j] = prev_grad_act[j];
                }
            }

            for (int l = 0; l <= L_; ++l) {
                for (size_t i = 0; i < b_[l].size(); ++i) {
                    double g = gb[l][i] * inv_N;
                    mb_[l][i] = beta1 * mb_[l][i] + (1.0 - beta1) * g;
                    vb_[l][i] = beta2 * vb_[l][i] + (1.0 - beta2) * g * g;
                    double mh = mb_[l][i] / (1.0 - std::pow(beta1, ep));
                    double vh = vb_[l][i] / (1.0 - std::pow(beta2, ep));
                    b_[l][i] -= lr * mh / (std::sqrt(vh) + eps);
                }
                for (size_t i = 0; i < W_[l].size(); ++i) {
                    double g = gW[l][i] * inv_N;
                    mW_[l][i] = beta1 * mW_[l][i] + (1.0 - beta1) * g;
                    vW_[l][i] = beta2 * vW_[l][i] + (1.0 - beta2) * g * g;
                    double mh = mW_[l][i] / (1.0 - std::pow(beta1, ep));
                    double vh = vW_[l][i] / (1.0 - std::pow(beta2, ep));
                    W_[l][i] -= lr * mh / (std::sqrt(vh) + eps);
                }
            }
        }
    }

private:
    int in_dim_, h_dim_, L_;
    std::vector<std::vector<double>> W_, b_, mW_, vW_, mb_, vb_;
};

// 2. 复现原版缺陷基线：基于单样本瞬时梯度模长 EMA 的朴素应力分裂器（不经样本拆分检验）
class NaiveGradNormSGFU {
public:
    NaiveGradNormSGFU(int in_dim, unsigned int seed, double stress_thresh = 0.25, int max_branches = 4)
        : in_dim_(in_dim), thresh_(stress_thresh), max_branches_(max_branches), rng_(seed) {
        w0_.assign(in_dim_, 0.0);
        adam_w0_.assign(in_dim_, {});
    }

    int total_nodes() const { return 1 + static_cast<int>(branches_.size()); }

    double predict_one(const std::vector<double>& x) const {
        double y = b0_ + MCU1Math::dot(w0_, x);
        for (const auto& br : branches_) y += br.alpha * br.raw_eval(x);
        return y;
    }

    std::vector<double> predict_batch(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out(X.size());
        for (size_t i = 0; i < X.size(); ++i) out[i] = predict_one(X[i]);
        return out;
    }

    // 模拟原版在线单帧扫描触发的瞬时梯度应力积聚
    void fit_naive(const Dataset& D_train, int epochs = 40) {
        double stress_accum = 0.0;
        int cooldown = 0;
        int step = 0;

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = 0; i < D_train.X.size(); ++i) {
                step++;
                const auto& x = D_train.X[i];
                double y_hat = predict_one(x);
                double err = y_hat - D_train.y[i];

                // 单样本梯度模长 ||grad||
                double g_sq = err * err; // db0^2
                for (int d = 0; d < in_dim_; ++d) {
                    double gw = err * x[d];
                    g_sq += gw * gw;
                }
                double p = std::sqrt(g_sq);
                stress_accum = 0.95 * stress_accum + 0.05 * p;

                // 在线 Adam 更新
                adam_step(b0_, err, adam_b0_, 0.01, step);
                for (int d = 0; d < in_dim_; ++d) {
                    adam_step(w0_[d], err * x[d], adam_w0_[d], 0.01, step);
                }
                for (size_t j = 0; j < branches_.size(); ++j) {
                    double zg = MCU1Math::dot(branches_[j].w_g, x) + branches_[j].b_g;
                    double zt = MCU1Math::dot(branches_[j].w_t, x) + branches_[j].b_t;
                    double sg = MCU1Math::sigmoid(zg);
                    double tv = std::tanh(zt);
                    double raw = sg * tv;
                    double dg = err * branches_[j].alpha * tv * MCU1Math::d_sigmoid_from_y(sg);
                    double dt = err * branches_[j].alpha * sg * MCU1Math::d_tanh_from_y(tv);

                    adam_step(branches_[j].alpha, err * raw, adam_branches_[j].alpha, 0.01, step);
                    adam_step(branches_[j].b_g, dg, adam_branches_[j].b_g, 0.01, step);
                    adam_step(branches_[j].b_t, dt, adam_branches_[j].b_t, 0.01, step);
                    for (int d = 0; d < in_dim_; ++d) {
                        adam_step(branches_[j].w_g[d], dg * x[d], adam_branches_[j].w_g[d], 0.01, step);
                        adam_step(branches_[j].w_t[d], dt * x[d], adam_branches_[j].w_t[d], 0.01, step);
                    }
                }

                if (cooldown > 0) {
                    cooldown--;
                } else if (stress_accum > thresh_ && static_cast<int>(branches_.size()) < max_branches_) {
                    SGFUBranch nb;
                    std::normal_distribution<double> wdist(0.0, 1.5);
                    nb.w_g.resize(in_dim_); nb.w_t.resize(in_dim_);
                    for (int d = 0; d < in_dim_; ++d) {
                        nb.w_g[d] = wdist(rng_);
                        nb.w_t[d] = wdist(rng_);
                    }
                    nb.alpha = 0.2;
                    branches_.push_back(std::move(nb));
                    BranchAdamState bs;
                    bs.init(in_dim_);
                    adam_branches_.push_back(std::move(bs));
                    stress_accum = 0.0;
                    cooldown = 400;
                }
            }
        }
    }

private:
    int in_dim_, max_branches_;
    double thresh_;
    std::mt19937 rng_;
    std::vector<double> w0_;
    double b0_ = 0.0;
    std::vector<SGFUBranch> branches_;
    std::vector<AdamScalarState> adam_w0_;
    AdamScalarState adam_b0_;
    std::vector<BranchAdamState> adam_branches_;

    static void adam_step(double& param, double grad, AdamScalarState& st, double lr, int t) {
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        st.m = beta1 * st.m + (1.0 - beta1) * grad;
        st.v = beta2 * st.v + (1.0 - beta2) * grad * grad;
        double mh = st.m / (1.0 - std::pow(beta1, t));
        double vh = st.v / (1.0 - std::pow(beta2, t));
        param -= lr * mh / (std::sqrt(vh) + eps);
    }
};

// 3. 随机分裂基线：不进行残差正交检验，无条件随阶段随机初始化扩展分支至上限
class RandomSplitSGFU {
public:
    RandomSplitSGFU(int in_dim, unsigned int seed, int forced_branches = 3)
        : in_dim_(in_dim), forced_branches_(forced_branches), rng_(seed) {
        w0_.assign(in_dim_, 0.0);
        adam_w0_.assign(in_dim_, {});
    }

    int total_nodes() const { return 1 + static_cast<int>(branches_.size()); }

    double predict_one(const std::vector<double>& x) const {
        double y = b0_ + MCU1Math::dot(w0_, x);
        for (const auto& br : branches_) y += br.alpha * br.raw_eval(x);
        return y;
    }

    std::vector<double> predict_batch(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out(X.size());
        for (size_t i = 0; i < X.size(); ++i) out[i] = predict_one(X[i]);
        return out;
    }

    void fit_random_splits(const Dataset& ds) {
        int step = 0;
        for (int stage = 0; stage <= forced_branches_; ++stage) {
            train_epochs(ds, 300, step);
            if (stage < forced_branches_) {
                SGFUBranch nb;
                std::normal_distribution<double> wdist(0.0, 2.0);
                nb.w_g.resize(in_dim_); nb.w_t.resize(in_dim_);
                for (int d = 0; d < in_dim_; ++d) {
                    nb.w_g[d] = wdist(rng_);
                    nb.w_t[d] = wdist(rng_);
                }
                nb.alpha = 0.1;
                branches_.push_back(std::move(nb));
                BranchAdamState bs;
                bs.init(in_dim_);
                adam_branches_.push_back(std::move(bs));
            }
        }
    }

private:
    int in_dim_, forced_branches_;
    std::mt19937 rng_;
    std::vector<double> w0_;
    double b0_ = 0.0;
    std::vector<SGFUBranch> branches_;
    std::vector<AdamScalarState> adam_w0_;
    AdamScalarState adam_b0_;
    std::vector<BranchAdamState> adam_branches_;

    static void adam_step(double& param, double grad, AdamScalarState& st, double lr, int t) {
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        st.m = beta1 * st.m + (1.0 - beta1) * grad;
        st.v = beta2 * st.v + (1.0 - beta2) * grad * grad;
        double mh = st.m / (1.0 - std::pow(beta1, t));
        double vh = st.v / (1.0 - std::pow(beta2, t));
        param -= lr * mh / (std::sqrt(vh) + eps);
    }

    void train_epochs(const Dataset& ds, int epochs, int& step) {
        size_t N = ds.X.size();
        double inv_N = 1.0 / static_cast<double>(N);
        size_t K = branches_.size();
        for (int ep = 0; ep < epochs; ++ep) {
            step++;
            std::vector<double> gw0(in_dim_, 0.0);
            double gb0 = 0.0;
            std::vector<std::vector<double>> gwg(K, std::vector<double>(in_dim_, 0.0)), gwt(K, std::vector<double>(in_dim_, 0.0));
            std::vector<double> gbg(K, 0.0), gbt(K, 0.0), galpha(K, 0.0);

            std::vector<double> sg(K), tv(K), raw(K);
            for (size_t i = 0; i < N; ++i) {
                const auto& x = ds.X[i];
                double y = b0_ + MCU1Math::dot(w0_, x);
                for (size_t j = 0; j < K; ++j) {
                    sg[j] = MCU1Math::sigmoid(MCU1Math::dot(branches_[j].w_g, x) + branches_[j].b_g);
                    tv[j] = std::tanh(MCU1Math::dot(branches_[j].w_t, x) + branches_[j].b_t);
                    raw[j] = sg[j] * tv[j];
                    y += branches_[j].alpha * raw[j];
                }
                double err = y - ds.y[i];
                gb0 += err;
                for (int d = 0; d < in_dim_; ++d) gw0[d] += err * x[d];
                for (size_t j = 0; j < K; ++j) {
                    galpha[j] += err * raw[j];
                    double dg = err * branches_[j].alpha * tv[j] * MCU1Math::d_sigmoid_from_y(sg[j]);
                    double dt = err * branches_[j].alpha * sg[j] * MCU1Math::d_tanh_from_y(tv[j]);
                    gbg[j] += dg; gbt[j] += dt;
                    for (int d = 0; d < in_dim_; ++d) {
                        gwg[j][d] += dg * x[d];
                        gwt[j][d] += dt * x[d];
                    }
                }
            }
            adam_step(b0_, gb0 * inv_N, adam_b0_, 0.03, step);
            for (int d = 0; d < in_dim_; ++d) adam_step(w0_[d], gw0[d] * inv_N, adam_w0_[d], 0.03, step);
            for (size_t j = 0; j < K; ++j) {
                adam_step(branches_[j].alpha, galpha[j] * inv_N, adam_branches_[j].alpha, 0.03, step);
                adam_step(branches_[j].b_g, gbg[j] * inv_N, adam_branches_[j].b_g, 0.03, step);
                adam_step(branches_[j].b_t, gbt[j] * inv_N, adam_branches_[j].b_t, 0.03, step);
                for (int d = 0; d < in_dim_; ++d) {
                    adam_step(branches_[j].w_g[d], gwg[j][d] * inv_N, adam_branches_[j].w_g[d], 0.03, step);
                    adam_step(branches_[j].w_t[d], gwt[j][d] * inv_N, adam_branches_[j].w_t[d], 0.03, step);
                }
            }
        }
    }
};