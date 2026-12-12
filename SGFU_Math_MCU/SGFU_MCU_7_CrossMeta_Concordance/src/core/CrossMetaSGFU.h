#pragma once
#include "../math/ConcordanceMath.h"
#include "../env/HierarchyTargets.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

struct HCoreNet {
    static constexpr int K_CORE = 6;
    std::array<double, K_CORE> w{};
    std::array<double, K_CORE> b{};
    std::array<double, K_CORE> alpha{};
    double bias = 0.0;
    bool frozen = false;

    static int param_count() { return K_CORE * 3 + 1; } // 19

    void init_random(std::mt19937& rng) {
        std::normal_distribution<double> wd(0.0, 2.2);
        std::uniform_real_distribution<double> bd(-1.2, 1.2);
        std::normal_distribution<double> ad(0.0, 0.3);
        bias = 0.0;
        frozen = false;
        for (int i = 0; i < K_CORE; ++i) {
            w[i] = wd(rng);
            b[i] = bd(rng);
            alpha[i] = ad(rng);
        }
    }

    double eval(double x) const {
        double y = bias;
        for (int i = 0; i < K_CORE; ++i) {
            y += alpha[i] * std::tanh(w[i] * x + b[i]);
        }
        return y;
    }

    double eval_mse(const HDataset& ds) const {
        double s = 0.0;
        for (const auto& smp : ds.samples) {
            double e = eval(smp.x) - smp.y;
            s += e * e;
        }
        return s / static_cast<double>(ds.samples.size());
    }

    void fit(const HDataset& ds, int epochs = 450, double lr_init = 0.04) {
        size_t N = ds.samples.size();
        if (N == 0) return;
        double inv_N = 1.0 / static_cast<double>(N);

        double x_min = ds.samples[0].x, x_max = ds.samples[0].x, y_mean = 0.0;
        for (const auto& s : ds.samples) {
            x_min = std::min(x_min, s.x);
            x_max = std::max(x_max, s.x);
            y_mean += s.y;
        }
        double x_center = 0.5 * (x_min + x_max);
        double half_span = std::max(0.1, 0.5 * (x_max - x_min));
        bias = y_mean * inv_N;

        // 将初始基元拐点均匀铺开到归一化域 [-0.85, 0.85] 内，避免偏置域上单元集体饱和
        for (int i = 0; i < K_CORE; ++i) {
            if (std::abs(w[i]) < 1.8) w[i] = (w[i] >= 0.0) ? 2.2 : -2.2;
            double ci = -0.85 + 1.70 * static_cast<double>(i) / static_cast<double>(std::max(1, K_CORE - 1));
            b[i] = -w[i] * ci + 0.1 * b[i];
        }

        MCU7Math::AdamScalar ab;
        std::array<MCU7Math::AdamScalar, K_CORE> aw{}, abd{}, aa{};
        constexpr double pi = 3.14159265358979323846;

        for (int ep = 1; ep <= epochs; ++ep) {
            double lr = 0.002 + 0.5 * (lr_init - 0.002) * (1.0 + std::cos(pi * ep / epochs));
            double gb = 0.0;
            std::array<double, K_CORE> gw{}, gbd{}, ga{};

            for (const auto& s : ds.samples) {
                double u = (s.x - x_center) / half_span;
                double th[K_CORE]{};
                double p = bias;
                for (int i = 0; i < K_CORE; ++i) {
                    th[i] = std::tanh(w[i] * u + b[i]);
                    p += alpha[i] * th[i];
                }
                double err = p - s.y;
                gb += err;
                for (int i = 0; i < K_CORE; ++i) {
                    double dt = 1.0 - th[i] * th[i];
                    ga[i] += err * th[i];
                    gw[i] += err * alpha[i] * dt * u;
                    gbd[i] += err * alpha[i] * dt;
                }
            }
            ab.step(bias, gb * inv_N, lr, ep);
            for (int i = 0; i < K_CORE; ++i) {
                aa[i].step(alpha[i], ga[i] * inv_N, lr, ep);
                aw[i].step(w[i], gw[i] * inv_N, lr, ep);
                abd[i].step(b[i], gbd[i] * inv_N, lr, ep);
            }
        }

        // 将归一化坐标权重代数折叠回原始坐标 x
        for (int i = 0; i < K_CORE; ++i) {
            double w_orig = w[i] / half_span;
            double b_orig = b[i] - w[i] * x_center / half_span;
            w[i] = w_orig;
            b[i] = b_orig;
        }
    }
};

// 通用可微域门控紧凑子分支：采用连续 Logistic 门控 sigmoid(sg * (x - cg)) + 偏置差值体（总参数 18 < 核心 19）
struct ChildSubBranch {
    static constexpr int M_SUB = 5;
    double sg = 12.0;
    double cg = 0.0;
    double body_bias = 0.0;
    std::array<double, M_SUB> w{};
    std::array<double, M_SUB> b{};
    std::array<double, M_SUB> alpha{};

    static int param_count() { return 3 + M_SUB * 3; } // 18

    void init_with_gate_dir(double init_sg, std::mt19937& rng) {
        sg = init_sg;
        cg = 0.0;
        body_bias = 0.0;
        std::normal_distribution<double> wd(0.0, 2.5);
        std::uniform_real_distribution<double> bd(-1.5, 1.5);
        std::normal_distribution<double> ad(0.0, 0.35);
        for (int m = 0; m < M_SUB; ++m) {
            w[m] = wd(rng);
            b[m] = bd(rng);
            alpha[m] = ad(rng);
        }
    }

    double eval_gate(double x) const {
        return MCU7Math::sigmoid(sg * (x - cg));
    }

    double eval(double x) const {
        double gate = eval_gate(x);
        double body = body_bias;
        for (int m = 0; m < M_SUB; ++m) {
            body += alpha[m] * std::tanh(w[m] * x + b[m]);
        }
        return gate * body;
    }

    // 三阶段通用可微学习：1) 归一化坐标下拟合差值体；2) BCE 定位并锐化可微域门控；3) 门控与差值体联合端到端微调
    double fit_gated_residual(
        const std::vector<double>& active_x,
        const std::vector<double>& active_tgt,
        const std::vector<double>& zero_x,
        int epochs = 550)
    {
        size_t Na = active_x.size();
        size_t Nz = zero_x.size();
        if (Na == 0) return 0.0;

        double inv_Na = 1.0 / static_cast<double>(Na);
        double inv_tot = 1.0 / static_cast<double>(Na + Nz);
        constexpr double pi = 3.14159265358979323846;

        // 构造活动域局部归一化坐标 u = (x - x_center) / half_span in [-1, 1]（收尾时等价折叠回 w, b，零额外参数）
        double x_min = *std::min_element(active_x.begin(), active_x.end());
        double x_max = *std::max_element(active_x.begin(), active_x.end());
        double x_center = 0.5 * (x_min + x_max);
        double half_span = std::max(0.1, 0.5 * (x_max - x_min));

        double tgt_mean = 0.0;
        for (double v : active_tgt) tgt_mean += v;
        body_bias = tgt_mean * inv_Na;

        for (int m = 0; m < M_SUB; ++m) {
            if (std::abs(w[m]) < 2.0) w[m] = (w[m] >= 0.0) ? 2.5 : -2.5;
            double cm = -0.85 + 1.70 * static_cast<double>(m) / static_cast<double>(std::max(1, M_SUB - 1));
            b[m] = -w[m] * cm + 0.1 * b[m];
        }

        // 阶段 1：在归一化活动域 u 上拟合内部差值体
        MCU7Math::AdamScalar a_bb{};
        std::array<MCU7Math::AdamScalar, M_SUB> aw{}, ab{}, aa{};
        int body_ep = std::max(700, epochs);
        for (int ep = 1; ep <= body_ep; ++ep) {
            double lr_b = 0.002 + 0.5 * (0.05 - 0.002) * (1.0 + std::cos(pi * ep / body_ep));
            double gb_body = 0.0;
            std::array<double, M_SUB> gw{}, gb{}, ga{};

            for (size_t i = 0; i < Na; ++i) {
                double u = (active_x[i] - x_center) / half_span;
                double th[M_SUB]{};
                double body = body_bias;
                for (int m = 0; m < M_SUB; ++m) {
                    th[m] = std::tanh(w[m] * u + b[m]);
                    body += alpha[m] * th[m];
                }
                double err = body - active_tgt[i];
                gb_body += err;
                for (int m = 0; m < M_SUB; ++m) {
                    ga[m] += err * th[m];
                    double dt = err * alpha[m] * (1.0 - th[m] * th[m]);
                    gw[m] += dt * u;
                    gb[m] += dt;
                }
            }
            a_bb.step(body_bias, gb_body * inv_Na, lr_b, ep);
            for (int m = 0; m < M_SUB; ++m) {
                aa[m].step(alpha[m], ga[m] * inv_Na, lr_b, ep);
                aw[m].step(w[m], gw[m] * inv_Na, lr_b, ep);
                ab[m].step(b[m], gb[m] * inv_Na, lr_b, ep);
            }
        }

        // 阶段 2：在 active_x (y=1) 与 zero_x (y=0) 上用类别平衡 BCE 训练连续 Logistic 域门控（无需任何 1D 排序）
        bool pos_dir = (sg >= 0.0);
        if (Nz > 0) {
            double zero_mean = 0.0;
            for (double z : zero_x) zero_mean += z;
            zero_mean /= static_cast<double>(Nz);
            cg = 0.5 * (x_center + zero_mean);

            double w_act = 0.5 * inv_Na;
            double w_zer = 0.5 / static_cast<double>(Nz);

            // 2a：适度斜率定位域边界 cg
            {
                MCU7Math::AdamScalar asg{}, acg{};
                int loc_ep = 250;
                for (int ep = 1; ep <= loc_ep; ++ep) {
                    double lr_c = 0.002 + 0.5 * (0.02 - 0.002) * (1.0 + std::cos(pi * ep / loc_ep));
                    double gsg = 0.0, gcg = 0.0;
                    for (size_t i = 0; i < Na; ++i) {
                        double p = MCU7Math::sigmoid(sg * (active_x[i] - cg));
                        double dL_dz = w_act * (p - 1.0);
                        gsg += dL_dz * (active_x[i] - cg);
                        gcg += -dL_dz * sg;
                    }
                    for (size_t i = 0; i < Nz; ++i) {
                        double p = MCU7Math::sigmoid(sg * (zero_x[i] - cg));
                        double dL_dz = w_zer * p;
                        gsg += dL_dz * (zero_x[i] - cg);
                        gcg += -dL_dz * sg;
                    }
                    asg.step(sg, gsg, 0.08, ep);
                    acg.step(cg, gcg, lr_c, ep);
                    if (pos_dir) sg = std::max(1.0, std::min(60.0, sg));
                    else sg = std::min(-1.0, std::max(-60.0, sg));
                }
            }

            // 2b：在边界周围锐化斜率 sg 并微调边界
            {
                MCU7Math::AdamScalar asg{}, acg{};
                int sharp_ep = 400;
                for (int ep = 1; ep <= sharp_ep; ++ep) {
                    double t_prog = static_cast<double>(ep) / static_cast<double>(sharp_ep);
                    double lr_s = 0.8 + 0.5 * (3.0 - 0.8) * (1.0 + std::cos(pi * t_prog));
                    double lr_c = 0.0001 + 0.5 * (0.002 - 0.0001) * (1.0 + std::cos(pi * t_prog));
                    double gsg = 0.0, gcg = 0.0;
                    for (size_t i = 0; i < Na; ++i) {
                        double p = MCU7Math::sigmoid(sg * (active_x[i] - cg));
                        double dL_dz = w_act * (p - 1.0);
                        gsg += dL_dz * (active_x[i] - cg);
                        gcg += -dL_dz * sg;
                    }
                    for (size_t i = 0; i < Nz; ++i) {
                        double p = MCU7Math::sigmoid(sg * (zero_x[i] - cg));
                        double dL_dz = w_zer * p;
                        gsg += dL_dz * (zero_x[i] - cg);
                        gcg += -dL_dz * sg;
                    }
                    asg.step(sg, gsg, lr_s, ep);
                    acg.step(cg, gcg, lr_c, ep);
                    if (pos_dir) sg = std::max(1.0, std::min(800.0, sg));
                    else sg = std::min(-1.0, std::max(-800.0, sg));
                }
            }

            // 阶段 3：门控与差值体联合端到端 MSE 精调（消除边界与体内误差残余）
            {
                MCU7Math::AdamScalar asg{}, acg{}, j_bb{};
                std::array<MCU7Math::AdamScalar, M_SUB> jaw{}, jab{}, jaa{};
                int joint_ep = 200;
                for (int ep = 1; ep <= joint_ep; ++ep) {
                    double lr_j = 0.001 + 0.5 * (0.008 - 0.001) * (1.0 + std::cos(pi * ep / joint_ep));
                    double gsg = 0.0, gcg = 0.0, gb_body = 0.0;
                    std::array<double, M_SUB> gw{}, gb{}, ga{};

                    for (size_t i = 0; i < Na; ++i) {
                        double x = active_x[i];
                        double u = (x - x_center) / half_span;
                        double gate = MCU7Math::sigmoid(sg * (x - cg));
                        double th[M_SUB]{};
                        double body = body_bias;
                        for (int m = 0; m < M_SUB; ++m) {
                            th[m] = std::tanh(w[m] * u + b[m]);
                            body += alpha[m] * th[m];
                        }
                        double err = w_act * (gate * body - active_tgt[i]);
                        double d_gate = err * body;
                        double dz_gate = d_gate * gate * (1.0 - gate);
                        gsg += dz_gate * (x - cg);
                        gcg += -dz_gate * sg;

                        double d_body = err * gate;
                        gb_body += d_body;
                        for (int m = 0; m < M_SUB; ++m) {
                            ga[m] += d_body * th[m];
                            double dt = d_body * alpha[m] * (1.0 - th[m] * th[m]);
                            gw[m] += dt * u;
                            gb[m] += dt;
                        }
                    }

                    for (size_t i = 0; i < Nz; ++i) {
                        double x = zero_x[i];
                        double u = (x - x_center) / half_span;
                        double gate = MCU7Math::sigmoid(sg * (x - cg));
                        double th[M_SUB]{};
                        double body = body_bias;
                        for (int m = 0; m < M_SUB; ++m) {
                            th[m] = std::tanh(w[m] * u + b[m]);
                            body += alpha[m] * th[m];
                        }
                        double err = w_zer * (gate * body);
                        double d_gate = err * body;
                        double dz_gate = d_gate * gate * (1.0 - gate);
                        gsg += dz_gate * (x - cg);
                        gcg += -dz_gate * sg;

                        double d_body = err * gate;
                        gb_body += d_body;
                        for (int m = 0; m < M_SUB; ++m) {
                            ga[m] += d_body * th[m];
                            double dt = d_body * alpha[m] * (1.0 - th[m] * th[m]);
                            gw[m] += dt * u;
                            gb[m] += dt;
                        }
                    }

                    asg.step(sg, gsg, 0.5, ep);
                    acg.step(cg, gcg, 0.0005, ep);
                    if (pos_dir) sg = std::max(1.0, std::min(800.0, sg));
                    else sg = std::min(-1.0, std::max(-800.0, sg));

                    j_bb.step(body_bias, gb_body, lr_j, ep);
                    for (int m = 0; m < M_SUB; ++m) {
                        jaa[m].step(alpha[m], ga[m], lr_j, ep);
                        jaw[m].step(w[m], gw[m], lr_j, ep);
                        jab[m].step(b[m], gb[m], lr_j, ep);
                    }
                }
            }
        }

        // 将归一化坐标参数代数折叠回原始坐标 x
        for (int m = 0; m < M_SUB; ++m) {
            double w_orig = w[m] / half_span;
            double b_orig = b[m] - w[m] * x_center / half_span;
            w[m] = w_orig;
            b[m] = b_orig;
        }

        double mse = 0.0;
        for (size_t i = 0; i < Na; ++i) {
            double e = eval(active_x[i]) - active_tgt[i];
            mse += e * e;
        }
        for (size_t i = 0; i < Nz; ++i) {
            double e = eval(zero_x[i]);
            mse += e * e;
        }
        return mse * inv_tot;
    }
};

class CrossMetaConcordanceSGFU {
public:
    enum class ArchitectureMode {
        CROSS_META_CONCORDANCE = 0, // 支持母升子降 + 伪包含拒绝退回分叉
        FLAT_BIFURCATION,           // 对照：平级分叉基线（不重整母子，只增设平级核心）
        FORCED_MERGE                // 对照：无冲突检验强行单核覆盖（7B 反例对照）
    };

    ArchitectureMode mode;
    std::vector<HCoreNet> core_slots;
    std::vector<ChildSubBranch> child_branches;
    std::vector<HSample> episodic_sub_mem;
    size_t mem_capacity = 128;

    CrossMetaConcordanceSGFU(ArchitectureMode m, unsigned int seed) : mode(m), rng_(seed) {
        HCoreNet init_c;
        init_c.init_random(rng_);
        core_slots.push_back(init_c);
    }

    int total_params() const {
        return static_cast<int>(core_slots.size()) * HCoreNet::param_count()
             + static_cast<int>(child_branches.size()) * ChildSubBranch::param_count();
    }

    double predict(double x, int core_idx = 0) const {
        double y = core_slots[core_idx].eval(x);
        for (const auto& br : child_branches) y += br.eval(x);
        return y;
    }

    double eval_mse(const HDataset& ds, int core_idx = 0) const {
        double s = 0.0;
        for (const auto& smp : ds.samples) {
            double e = predict(smp.x, core_idx) - smp.y;
            s += e * e;
        }
        return s / static_cast<double>(ds.samples.size());
    }

    // Phase 1: 在子域学习并冻结初始核心，同时留存覆盖支持边界的有界情景摘要 M_sub
    void learn_and_freeze_sub1(const HDataset& ds_sub1) {
        core_slots[0].fit(ds_sub1, 600, 0.04);
        core_slots[0].frozen = true;

        std::vector<HSample> sorted_sub = ds_sub1.samples;
        std::sort(sorted_sub.begin(), sorted_sub.end(), [](const HSample& a, const HSample& b) {
            return a.x < b.x;
        });
        episodic_sub_mem.clear();
        size_t n_sub = sorted_sub.size();
        size_t take = std::min(mem_capacity, n_sub);
        if (take == 1) {
            episodic_sub_mem.push_back(sorted_sub[0]);
        } else if (take > 1) {
            for (size_t i = 0; i < take; ++i) {
                size_t idx = (i * (n_sub - 1)) / (take - 1);
                episodic_sub_mem.push_back(sorted_sub[idx]);
            }
        }
    }

    // Phase 2: 接触母域，执行非对称包含度检验与跨元协和重整
    bool encounter_mother_and_concord(const HDataset& ds_mother) {
        HCoreNet cand;
        cand.init_random(rng_);
        cand.fit(ds_mother, 600, 0.04);
        cand.frozen = true;

        if (mode == ArchitectureMode::FORCED_MERGE) {
            core_slots[0] = cand;
            return false;
        }
        if (mode == ArchitectureMode::FLAT_BIFURCATION) {
            core_slots.push_back(cand);
            return false;
        }

        // 1. 计算子域情景记忆 M_sub 上的非对称包含度指标
        size_t Nm = episodic_sub_mem.size();
        std::vector<double> f_old_sub(Nm), f_cand_sub(Nm), delta_sub(Nm), sub_x(Nm);
        for (size_t i = 0; i < Nm; ++i) {
            double x = episodic_sub_mem[i].x;
            sub_x[i] = x;
            f_old_sub[i] = core_slots[0].eval(x);
            f_cand_sub[i] = cand.eval(x);
            delta_sub[i] = f_old_sub[i] - f_cand_sub[i];
        }

        double cos_sub = MCU7Math::cosine_similarity(f_old_sub, f_cand_sub);
        double e_old = MCU7Math::mean_sq(f_old_sub);
        double e_delta = MCU7Math::mean_sq(delta_sub);
        double mse_old_mother = core_slots[0].eval_mse(ds_mother);
        double mse_cand_mother = cand.eval_mse(ds_mother);

        bool is_subsumption = (cos_sub > 0.30)
                           && (e_delta < 0.60 * e_old)
                           && (mse_cand_mother < 0.10 * mse_old_mother);

        if (!is_subsumption) {
            // 伪包含/互斥冲突（如 7B）：拒绝合并，安全退回平级冲突分叉
            core_slots.push_back(cand);
            return false;
        }

        // 2. 确认真母子关系：执行信息节第五算子（母升子降 + 零先验门控重参数化）
        core_slots[0] = cand;

        // 由 M_sub 自身经验极值包络 [sub_min, sub_max] 提取母域外延样本作为关闭锚点，保留有限采样边界缓冲
        double sub_min = *std::min_element(sub_x.begin(), sub_x.end());
        double sub_max = *std::max_element(sub_x.begin(), sub_x.end());
        std::vector<double> zero_x;
        for (const auto& s : ds_mother.samples) {
            if (s.x < sub_min - 0.010 || s.x > sub_max + 0.010) {
                zero_x.push_back(s.x);
            }
        }

        // 双向对称候选门控初始化（左开 vs 右开，无偏挑选更优者）
        ChildSubBranch br_pos, br_neg;
        br_pos.init_with_gate_dir(+12.0, rng_);
        br_neg.init_with_gate_dir(-12.0, rng_);
        double err_pos = br_pos.fit_gated_residual(sub_x, delta_sub, zero_x, 550);
        double err_neg = br_neg.fit_gated_residual(sub_x, delta_sub, zero_x, 550);

        child_branches.push_back((err_pos <= err_neg) ? br_pos : br_neg);
        return true;
    }

    // Phase 3: 在新子域 sub2 上扩展（跨元协和复用上位母核心仅长轻量差值子分支；平级分叉基线需新建完整核心）
    void adapt_sub2(const HDataset& ds_sub2) {
        if (mode == ArchitectureMode::FLAT_BIFURCATION) {
            HCoreNet c3;
            c3.init_random(rng_);
            c3.fit(ds_sub2, 320, 0.04);
            core_slots.push_back(c3);
            return;
        }

        std::vector<double> sub2_x(ds_sub2.samples.size()), sub2_res(ds_sub2.samples.size());
        for (size_t i = 0; i < ds_sub2.samples.size(); ++i) {
            sub2_x[i] = ds_sub2.samples[i].x;
            sub2_res[i] = ds_sub2.samples[i].y - predict(sub2_x[i]);
        }
        std::vector<double> zero_x;
        zero_x.reserve(episodic_sub_mem.size());
        for (const auto& m : episodic_sub_mem) zero_x.push_back(m.x);

        ChildSubBranch br_pos, br_neg;
        br_pos.init_with_gate_dir(+12.0, rng_);
        br_neg.init_with_gate_dir(-12.0, rng_);
        double err_pos = br_pos.fit_gated_residual(sub2_x, sub2_res, zero_x, 550);
        double err_neg = br_neg.fit_gated_residual(sub2_x, sub2_res, zero_x, 550);

        child_branches.push_back((err_pos <= err_neg) ? br_pos : br_neg);
    }

private:
    std::mt19937 rng_;
};