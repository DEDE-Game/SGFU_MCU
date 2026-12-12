#pragma once
#include "../math/DirectSumMath.h"
#include "../env/CoupledTargets.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

// 子空间内部算子 A_i: V_i -> V_i (R^2 -> R^2)
struct SubspaceOperator {
    static constexpr int H_SUB = 16;
    bool nonlinear = false;

    // 线性内核: M * p + b in R^2
    std::array<std::array<double, 2>, 2> M{};
    std::array<double, 2> b{};

    // 可选子空间内部非线性残差: sum_k V[:, k] * tanh(W[k, :] * p + d[k])
    std::array<std::array<double, 2>, H_SUB> W_in{};
    std::array<double, H_SUB> d_in{};
    std::array<std::array<double, H_SUB>, 2> V_out{};

    void init(bool use_nonlinear, std::mt19937& rng) {
        nonlinear = use_nonlinear;
        std::normal_distribution<double> lin_dist(0.0, 0.2);
        for (int a = 0; a < 2; ++a) {
            b[a] = 0.0;
            for (int c = 0; c < 2; ++c) M[a][c] = lin_dist(rng);
        }
        if (nonlinear) {
            std::normal_distribution<double> w_dist(0.0, 1.2);
            std::uniform_real_distribution<double> d_dist(-1.5, 1.5);
            std::normal_distribution<double> v_dist(0.0, 0.15);
            for (int k = 0; k < H_SUB; ++k) {
                W_in[k][0] = w_dist(rng);
                W_in[k][1] = w_dist(rng);
                d_in[k] = d_dist(rng);
                V_out[0][k] = v_dist(rng);
                V_out[1][k] = v_dist(rng);
            }
        }
    }

    int param_count() const {
        int base = 6; // M(4) + b(2)
        if (!nonlinear) return base;
        return base + H_SUB * (2 + 1 + 2);
    }

    std::array<double, 2> eval(const std::array<double, 2>& p, std::array<double, H_SUB>* out_h = nullptr) const {
        std::array<double, 2> y = {
            M[0][0] * p[0] + M[0][1] * p[1] + b[0],
            M[1][0] * p[0] + M[1][1] * p[1] + b[1]
        };
        if (nonlinear) {
            for (int k = 0; k < H_SUB; ++k) {
                double z = W_in[k][0] * p[0] + W_in[k][1] * p[1] + d_in[k];
                double h = std::tanh(z);
                if (out_h) (*out_h)[k] = h;
                y[0] += V_out[0][k] * h;
                y[1] += V_out[1][k] * h;
            }
        }
        return y;
    }
};

struct BilinearTerm {
    std::array<double, 2> u{};
    std::array<double, 2> v{};
    double w = 1.0;
};

struct AdamUnit {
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

struct SubspaceAdam {
    std::array<std::array<AdamUnit, 2>, 2> M{};
    std::array<AdamUnit, 2> b{};
    std::array<std::array<AdamUnit, 2>, SubspaceOperator::H_SUB> W_in{};
    std::array<AdamUnit, SubspaceOperator::H_SUB> d_in{};
    std::array<std::array<AdamUnit, SubspaceOperator::H_SUB>, 2> V_out{};
};

struct BilinearAdam {
    std::array<AdamUnit, 2> u{};
    std::array<AdamUnit, 2> v{};
    AdamUnit w{};
};

// 将 MCU-1 的 sigmoid*tanh 门控基元挂载至 MCU-2 跨空间投影上，用于突破 2C 非双线性边界
struct SGFUCrossUnit {
    std::array<double, 2> u{};
    std::array<double, 2> v{};
    double a = 1.0, b = 0.0;
    double c = 1.0, d = 0.0;
    double alpha = 0.2;
};

struct SGFUCrossAdam {
    std::array<AdamUnit, 2> u{}, v{};
    AdamUnit a{}, b{}, c{}, d{}, alpha{};
};

class OrthogonalDirectSumNet {
public:
    OrthogonalDirectSumNet(const MCU2Math::OrthogonalSpaceBasis& basis,
                           bool nonlinear_intra,
                           int bridge_rank,
                           unsigned int seed,
                           int cross_sgfu_units = 0)
        : basis_(basis), nonlinear_intra_(nonlinear_intra), rank_(bridge_rank),
          cross_sgfu_cnt_(cross_sgfu_units), rng_(seed) {
        A1_.init(nonlinear_intra_, rng_);
        A2_.init(nonlinear_intra_, rng_);

        bridges_.resize(rank_);
        adam_bridges_.resize(rank_);
        // 非零随机初始化，避免双线性乘积在(0, 0)处梯度归零鞍点
        std::normal_distribution<double> uv_dist(0.0, 0.35);
        for (int r = 0; r < rank_; ++r) {
            bridges_[r].u = { uv_dist(rng_), uv_dist(rng_) };
            bridges_[r].v = { uv_dist(rng_), uv_dist(rng_) };
            bridges_[r].w = 1.0;
        }

        cross_sgfu_.resize(cross_sgfu_cnt_);
        adam_cross_sgfu_.resize(cross_sgfu_cnt_);
        std::normal_distribution<double> cuv_dist(0.0, 0.6);
        std::normal_distribution<double> scale_dist(0.0, 1.8);
        std::uniform_real_distribution<double> bias_dist(-1.0, 1.0);
        std::normal_distribution<double> alpha_dist(0.0, 0.3);
        for (int m = 0; m < cross_sgfu_cnt_; ++m) {
            cross_sgfu_[m].u = { cuv_dist(rng_), cuv_dist(rng_) };
            cross_sgfu_[m].v = { cuv_dist(rng_), cuv_dist(rng_) };
            cross_sgfu_[m].a = scale_dist(rng_);
            cross_sgfu_[m].b = bias_dist(rng_);
            cross_sgfu_[m].c = scale_dist(rng_);
            cross_sgfu_[m].d = bias_dist(rng_) * 0.4;
            cross_sgfu_[m].alpha = alpha_dist(rng_);
        }
    }

    int total_params() const {
        return A1_.param_count() + A2_.param_count() + 1 + rank_ * 5 + cross_sgfu_cnt_ * 9;
    }

    // 统一空间 H 内的纯直和内部演化算子：A_tilde_intra(X) = T1 * A1(P1 X) + T2 * A2(P2 X)
    std::array<double, 4> forward_intra_in_H(const std::array<double, 4>& X) const {
        auto p1 = basis_.project_v1(X);
        auto p2 = basis_.project_v2(X);
        auto out1 = A1_.eval(p1);
        auto out2 = A2_.eval(p2);
        return basis_.embed(out1, out2);
    }

    double predict_one(const std::array<double, 2>& x1, const std::array<double, 2>& x2) const {
        auto X = basis_.embed(x1, x2);
        auto p1 = basis_.project_v1(X);
        auto p2 = basis_.project_v2(X);

        // 先经内部直和算子映射至 H，再经各自子空间投影读出
        auto H_intra = forward_intra_in_H(X);
        auto z1 = basis_.project_v1(H_intra);
        auto z2 = basis_.project_v2(H_intra);

        double y = b_out_ + (z1[0] + z1[1]) + (z2[0] + z2[1]);
        for (int r = 0; r < rank_; ++r) {
            double s1 = MCU2Math::dot2(bridges_[r].u, p1);
            double s2 = MCU2Math::dot2(bridges_[r].v, p2);
            y += bridges_[r].w * s1 * s2;
        }
        for (int m = 0; m < cross_sgfu_cnt_; ++m) {
            double z = MCU2Math::dot2(cross_sgfu_[m].u, p1) * MCU2Math::dot2(cross_sgfu_[m].v, p2);
            double g = 1.0 / (1.0 + std::exp(-(cross_sgfu_[m].a * z + cross_sgfu_[m].b)));
            double t = std::tanh(cross_sgfu_[m].c * z + cross_sgfu_[m].d);
            y += cross_sgfu_[m].alpha * g * t;
        }
        return y;
    }

    std::vector<double> predict_batch(const CoupledDataset& ds) const {
        std::vector<double> out(ds.samples.size());
        for (size_t i = 0; i < ds.samples.size(); ++i) {
            out[i] = predict_one(ds.samples[i].x1, ds.samples[i].x2);
        }
        return out;
    }

    void train(const CoupledDataset& ds, int epochs = 1500, double lr_init = 0.02) {
        size_t N = ds.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);
        constexpr int H_SUB = SubspaceOperator::H_SUB;

        // 预编码训练点至统一空间 H（零堆分配）
        std::vector<std::array<double, 2>> P1_buf(N), P2_buf(N);
        for (size_t i = 0; i < N; ++i) {
            auto X = basis_.embed(ds.samples[i].x1, ds.samples[i].x2);
            P1_buf[i] = basis_.project_v1(X);
            P2_buf[i] = basis_.project_v2(X);
        }

        std::array<double, H_SUB> h1{}, h2{};
        std::vector<std::array<double, 2>> gu(rank_), gv(rank_);
        std::vector<double> gw(rank_);
        std::vector<std::array<double, 2>> gcu(cross_sgfu_cnt_), gcv(cross_sgfu_cnt_);
        std::vector<double> gca(cross_sgfu_cnt_), gcb(cross_sgfu_cnt_), gcc(cross_sgfu_cnt_), gcd(cross_sgfu_cnt_), gcalpha(cross_sgfu_cnt_);
        std::vector<double> cs1(cross_sgfu_cnt_), cs2(cross_sgfu_cnt_), cg(cross_sgfu_cnt_), ct(cross_sgfu_cnt_);

        constexpr double pi = 3.14159265358979323846;
        constexpr double lr_min = 1e-4;
        for (int ep = 1; ep <= epochs; ++ep) {
            double progress = static_cast<double>(ep) / static_cast<double>(epochs);
            double lr = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + std::cos(pi * progress));

            double gb_out = 0.0;
            std::array<std::array<double, 2>, 2> gM1{}, gM2{};
            std::array<double, 2> gb1{}, gb2{};
            std::array<std::array<double, 2>, H_SUB> gW1{}, gW2{};
            std::array<double, H_SUB> gd1{}, gd2{};
            std::array<std::array<double, H_SUB>, 2> gV1{}, gV2{};
            for (int r = 0; r < rank_; ++r) {
                gu[r] = { 0.0, 0.0 };
                gv[r] = { 0.0, 0.0 };
                gw[r] = 0.0;
            }
            for (int m = 0; m < cross_sgfu_cnt_; ++m) {
                gcu[m] = { 0.0, 0.0 };
                gcv[m] = { 0.0, 0.0 };
                gca[m] = gcb[m] = gcc[m] = gcd[m] = gcalpha[m] = 0.0;
            }

            for (size_t i = 0; i < N; ++i) {
                const auto& p1 = P1_buf[i];
                const auto& p2 = P2_buf[i];
                auto z1 = A1_.eval(p1, nonlinear_intra_ ? &h1 : nullptr);
                auto z2 = A2_.eval(p2, nonlinear_intra_ ? &h2 : nullptr);

                double y_hat = b_out_ + (z1[0] + z1[1]) + (z2[0] + z2[1]);
                for (int r = 0; r < rank_; ++r) {
                    double s1 = MCU2Math::dot2(bridges_[r].u, p1);
                    double s2 = MCU2Math::dot2(bridges_[r].v, p2);
                    y_hat += bridges_[r].w * s1 * s2;
                }
                for (int m = 0; m < cross_sgfu_cnt_; ++m) {
                    cs1[m] = MCU2Math::dot2(cross_sgfu_[m].u, p1);
                    cs2[m] = MCU2Math::dot2(cross_sgfu_[m].v, p2);
                    double z = cs1[m] * cs2[m];
                    double zg = cross_sgfu_[m].a * z + cross_sgfu_[m].b;
                    cg[m] = (zg >= 0.0) ? (1.0 / (1.0 + std::exp(-zg))) : (std::exp(zg) / (1.0 + std::exp(zg)));
                    ct[m] = std::tanh(cross_sgfu_[m].c * z + cross_sgfu_[m].d);
                    y_hat += cross_sgfu_[m].alpha * cg[m] * ct[m];
                }

                double err = y_hat - ds.samples[i].y;
                gb_out += err;

                // 1. 反向传导至子空间 A1, A2
                for (int a = 0; a < 2; ++a) {
                    gb1[a] += err;
                    gb2[a] += err;
                    for (int c = 0; c < 2; ++c) {
                        gM1[a][c] += err * p1[c];
                        gM2[a][c] += err * p2[c];
                    }
                }
                if (nonlinear_intra_) {
                    for (int k = 0; k < H_SUB; ++k) {
                        gV1[0][k] += err * h1[k];
                        gV1[1][k] += err * h1[k];
                        double dh1 = err * (A1_.V_out[0][k] + A1_.V_out[1][k]) * (1.0 - h1[k] * h1[k]);
                        gd1[k] += dh1;
                        gW1[k][0] += dh1 * p1[0];
                        gW1[k][1] += dh1 * p1[1];

                        gV2[0][k] += err * h2[k];
                        gV2[1][k] += err * h2[k];
                        double dh2 = err * (A2_.V_out[0][k] + A2_.V_out[1][k]) * (1.0 - h2[k] * h2[k]);
                        gd2[k] += dh2;
                        gW2[k][0] += dh2 * p2[0];
                        gW2[k][1] += dh2 * p2[1];
                    }
                }

                // 2. 反向传导至低秩双线性跨空间交互桥
                for (int r = 0; r < rank_; ++r) {
                    double s1 = MCU2Math::dot2(bridges_[r].u, p1);
                    double s2 = MCU2Math::dot2(bridges_[r].v, p2);
                    gw[r] += err * s1 * s2;
                    double du_scale = err * bridges_[r].w * s2;
                    double dv_scale = err * bridges_[r].w * s1;
                    gu[r][0] += du_scale * p1[0];
                    gu[r][1] += du_scale * p1[1];
                    gv[r][0] += dv_scale * p2[0];
                    gv[r][1] += dv_scale * p2[1];
                }

                // 3. 反向传导至 SGFU 非线性跨空间桥接单元
                for (int m = 0; m < cross_sgfu_cnt_; ++m) {
                    double z = cs1[m] * cs2[m];
                    gcalpha[m] += err * cg[m] * ct[m];
                    double dg = err * cross_sgfu_[m].alpha * ct[m] * cg[m] * (1.0 - cg[m]);
                    double dt = err * cross_sgfu_[m].alpha * cg[m] * (1.0 - ct[m] * ct[m]);
                    gcb[m] += dg;
                    gcd[m] += dt;
                    gca[m] += dg * z;
                    gcc[m] += dt * z;
                    double dz = dg * cross_sgfu_[m].a + dt * cross_sgfu_[m].c;
                    gcu[m][0] += dz * cs2[m] * p1[0];
                    gcu[m][1] += dz * cs2[m] * p1[1];
                    gcv[m][0] += dz * cs1[m] * p2[0];
                    gcv[m][1] += dz * cs1[m] * p2[1];
                }
            }

            adam_b_out_.step(b_out_, gb_out * inv_N, lr, ep);
            for (int a = 0; a < 2; ++a) {
                adam_A1_.b[a].step(A1_.b[a], gb1[a] * inv_N, lr, ep);
                adam_A2_.b[a].step(A2_.b[a], gb2[a] * inv_N, lr, ep);
                for (int c = 0; c < 2; ++c) {
                    adam_A1_.M[a][c].step(A1_.M[a][c], gM1[a][c] * inv_N, lr, ep);
                    adam_A2_.M[a][c].step(A2_.M[a][c], gM2[a][c] * inv_N, lr, ep);
                }
            }
            if (nonlinear_intra_) {
                for (int k = 0; k < H_SUB; ++k) {
                    adam_A1_.d_in[k].step(A1_.d_in[k], gd1[k] * inv_N, lr, ep);
                    adam_A2_.d_in[k].step(A2_.d_in[k], gd2[k] * inv_N, lr, ep);
                    for (int c = 0; c < 2; ++c) {
                        adam_A1_.W_in[k][c].step(A1_.W_in[k][c], gW1[k][c] * inv_N, lr, ep);
                        adam_A2_.W_in[k][c].step(A2_.W_in[k][c], gW2[k][c] * inv_N, lr, ep);
                        adam_A1_.V_out[c][k].step(A1_.V_out[c][k], gV1[c][k] * inv_N, lr, ep);
                        adam_A2_.V_out[c][k].step(A2_.V_out[c][k], gV2[c][k] * inv_N, lr, ep);
                    }
                }
            }
            for (int r = 0; r < rank_; ++r) {
                adam_bridges_[r].w.step(bridges_[r].w, gw[r] * inv_N, lr, ep);
                adam_bridges_[r].u[0].step(bridges_[r].u[0], gu[r][0] * inv_N, lr, ep);
                adam_bridges_[r].u[1].step(bridges_[r].u[1], gu[r][1] * inv_N, lr, ep);
                adam_bridges_[r].v[0].step(bridges_[r].v[0], gv[r][0] * inv_N, lr, ep);
                adam_bridges_[r].v[1].step(bridges_[r].v[1], gv[r][1] * inv_N, lr, ep);
            }
            for (int m = 0; m < cross_sgfu_cnt_; ++m) {
                adam_cross_sgfu_[m].alpha.step(cross_sgfu_[m].alpha, gcalpha[m] * inv_N, lr, ep);
                adam_cross_sgfu_[m].a.step(cross_sgfu_[m].a, gca[m] * inv_N, lr, ep);
                adam_cross_sgfu_[m].b.step(cross_sgfu_[m].b, gcb[m] * inv_N, lr, ep);
                adam_cross_sgfu_[m].c.step(cross_sgfu_[m].c, gcc[m] * inv_N, lr, ep);
                adam_cross_sgfu_[m].d.step(cross_sgfu_[m].d, gcd[m] * inv_N, lr, ep);
                adam_cross_sgfu_[m].u[0].step(cross_sgfu_[m].u[0], gcu[m][0] * inv_N, lr, ep);
                adam_cross_sgfu_[m].u[1].step(cross_sgfu_[m].u[1], gcu[m][1] * inv_N, lr, ep);
                adam_cross_sgfu_[m].v[0].step(cross_sgfu_[m].v[0], gcv[m][0] * inv_N, lr, ep);
                adam_cross_sgfu_[m].v[1].step(cross_sgfu_[m].v[1], gcv[m][1] * inv_N, lr, ep);
            }
        }
    }

    // 二阶段发育求解：先用纯直和(R=0)定型边缘主干，再由残差交叉协方差矩阵白化SVD初始化(u,v,w)，最后联合精调
    void train_two_stage_residual_init(const CoupledDataset& ds, int stage1_epochs = 800, int stage2_epochs = 1200) {
        int saved_rank = rank_;
        rank_ = 0;
        train(ds, stage1_epochs, 0.03);
        rank_ = saved_rank;
        if (rank_ <= 0) return;

        size_t N = ds.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);
        std::vector<std::array<double, 2>> P1_buf(N), P2_buf(N);
        std::vector<double> r_vec(N);
        std::array<double, 2> mean_p1{}, mean_p2{};

        for (size_t i = 0; i < N; ++i) {
            auto X = basis_.embed(ds.samples[i].x1, ds.samples[i].x2);
            P1_buf[i] = basis_.project_v1(X);
            P2_buf[i] = basis_.project_v2(X);
            mean_p1[0] += P1_buf[i][0]; mean_p1[1] += P1_buf[i][1];
            mean_p2[0] += P2_buf[i][0]; mean_p2[1] += P2_buf[i][1];

            auto z1 = A1_.eval(P1_buf[i]);
            auto z2 = A2_.eval(P2_buf[i]);
            double y_lin = b_out_ + (z1[0] + z1[1]) + (z2[0] + z2[1]);
            r_vec[i] = ds.samples[i].y - y_lin;
        }
        mean_p1[0] *= inv_N; mean_p1[1] *= inv_N;
        mean_p2[0] *= inv_N; mean_p2[1] *= inv_N;

        // 计算中心化样本协方差 Sigma1, Sigma2 与残差交叉矩 M_res
        double S1[2][2] = {}, S2[2][2] = {}, M_res[2][2] = {};
        for (size_t i = 0; i < N; ++i) {
            double d1[2] = { P1_buf[i][0] - mean_p1[0], P1_buf[i][1] - mean_p1[1] };
            double d2[2] = { P2_buf[i][0] - mean_p2[0], P2_buf[i][1] - mean_p2[1] };
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    S1[a][b] += d1[a] * d1[b];
                    S2[a][b] += d2[a] * d2[b];
                    M_res[a][b] += r_vec[i] * d1[a] * d2[b];
                }
            }
        }
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                S1[a][b] *= inv_N;
                S2[a][b] *= inv_N;
                M_res[a][b] *= inv_N;
            }
            S1[a][a] += 1e-8;
            S2[a][a] += 1e-8;
        }

        auto inv2x2 = [](const double A[2][2], double invA[2][2]) {
            double det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
            if (std::abs(det) < 1e-12) det = (det >= 0 ? 1e-12 : -1e-12);
            invA[0][0] =  A[1][1] / det; invA[0][1] = -A[0][1] / det;
            invA[1][0] = -A[1][0] / det; invA[1][1] =  A[0][0] / det;
        };
        double invS1[2][2] = {}, invS2[2][2] = {};
        inv2x2(S1, invS1);
        inv2x2(S2, invS2);

        // C12 = invS1 * M_res * invS2 (在期望下精确等于 u_true * v_true^T)
        double tmp[2][2] = {}, C12[2][2] = {};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                tmp[a][b] = invS1[a][0] * M_res[0][b] + invS1[a][1] * M_res[1][b];
            }
        }
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                C12[a][b] = tmp[a][0] * invS2[0][b] + tmp[a][1] * invS2[1][b];
            }
        }

        // 幂迭代提取 C12 的主奇异向量对 (u0, v0, w0)
        std::array<double, 2> v0 = { 1.0, 0.0 };
        double n_col0 = C12[0][0] * C12[0][0] + C12[1][0] * C12[1][0];
        double n_col1 = C12[0][1] * C12[0][1] + C12[1][1] * C12[1][1];
        if (n_col1 > n_col0) v0 = { 0.0, 1.0 };

        std::array<double, 2> u0 = { 1.0, 0.0 };
        for (int it = 0; it < 30; ++it) {
            u0[0] = C12[0][0] * v0[0] + C12[0][1] * v0[1];
            u0[1] = C12[1][0] * v0[0] + C12[1][1] * v0[1];
            double nu = std::sqrt(MCU2Math::norm2_sq(u0) + 1e-16);
            u0[0] /= nu; u0[1] /= nu;

            v0[0] = C12[0][0] * u0[0] + C12[1][0] * u0[1];
            v0[1] = C12[0][1] * u0[0] + C12[1][1] * u0[1];
            double nv = std::sqrt(MCU2Math::norm2_sq(v0) + 1e-16);
            v0[0] /= nv; v0[1] /= nv;
        }
        double w0 = u0[0] * (C12[0][0] * v0[0] + C12[0][1] * v0[1])
                  + u0[1] * (C12[1][0] * v0[0] + C12[1][1] * v0[1]);

        bridges_[0].u = u0;
        bridges_[0].v = v0;
        bridges_[0].w = w0;

        // 代数恒等迁移中心偏移，使二阶段起点无缝衔接 Stage-1 的中心化残差拟合
        double m1_dot = MCU2Math::dot2(u0, mean_p1);
        double m2_dot = MCU2Math::dot2(v0, mean_p2);
        b_out_ += w0 * m1_dot * m2_dot;
        A1_.M[0][0] -= w0 * m2_dot * u0[0];
        A1_.M[0][1] -= w0 * m2_dot * u0[1];
        A2_.M[0][0] -= w0 * m1_dot * v0[0];
        A2_.M[0][1] -= w0 * m1_dot * v0[1];

        // 重置 Adam 动量并进行阶段 2 联合精调
        adam_A1_ = SubspaceAdam{};
        adam_A2_ = SubspaceAdam{};
        adam_b_out_ = AdamUnit{};
        for (auto& ba : adam_bridges_) ba = BilinearAdam{};
        train(ds, stage2_epochs, 0.01);
    }

private:
    MCU2Math::OrthogonalSpaceBasis basis_;
    bool nonlinear_intra_;
    int rank_;
    int cross_sgfu_cnt_ = 0;
    std::mt19937 rng_;

    SubspaceOperator A1_, A2_;
    double b_out_ = 0.0;
    std::vector<BilinearTerm> bridges_;
    std::vector<SGFUCrossUnit> cross_sgfu_;

    SubspaceAdam adam_A1_, adam_A2_;
    AdamUnit adam_b_out_;
    std::vector<BilinearAdam> adam_bridges_;
    std::vector<SGFUCrossAdam> adam_cross_sgfu_;
};