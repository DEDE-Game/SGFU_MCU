#include "math/DCBMath.h"
#include "env/KinematicsEnvs.h"
#include "core/LinearDCBModel.h"
#include "core/NonlinearDCBModel.h"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>
#include <chrono>
#include <cmath>

static double mean_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

static double std_of(const std::vector<double>& v, double m) {
    double s = 0.0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / static_cast<double>(v.size()));
}

int main() {
    constexpr int NUM_SEEDS = 64;
    constexpr size_t N_TRAIN = 512;
    constexpr size_t N_TEST = 1024;

    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_3: Dynamic Central Bias & Structural Transfer (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // =========================================================================
    // Part 1: 线性动力学闭环验证 (3A/3B 跨槽位迁移+防遗忘, 定理2.3对数律, 3C冲突分叉)
    // =========================================================================
    std::cout << "\n>>> Running Phase 1: Linear Canonical Transfer & Conflict Bifurcation (" << NUM_SEEDS << " seeds)..." << std::endl;

    std::vector<double> anchor_err_A, smooth_ratio_A, speedup_AB, naive_steps_list, forgetting_A;
    std::vector<double> single_collapse_mse, multi_centroid_mse, log_dist_corrs;
    int pass_linear = 0;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 50000u + static_cast<unsigned int>(seed);

        auto dsA_tr = KinematicsEnvGenerator::sample(EnvId::ENV_A_FORWARD, N_TRAIN, bs * 10 + 1);
        auto dsA_te = KinematicsEnvGenerator::sample(EnvId::ENV_A_FORWARD, N_TEST,  bs * 10 + 2);
        auto dsB_tr = KinematicsEnvGenerator::sample(EnvId::ENV_B_PERMUTE_SHIFT, N_TRAIN, bs * 10 + 3);
        auto dsB_te = KinematicsEnvGenerator::sample(EnvId::ENV_B_PERMUTE_SHIFT, N_TEST,  bs * 10 + 4);
        auto dsC_tr = KinematicsEnvGenerator::sample(EnvId::ENV_C_REVERSED_CONFLICT, N_TRAIN, bs * 10 + 5);
        auto dsC_te = KinematicsEnvGenerator::sample(EnvId::ENV_C_REVERSED_CONFLICT, N_TEST,  bs * 10 + 6);

        // --- 1. 环境 A 收敛与重心平滑守恒检验 ---
        CanonicalLinearModel modelA;
        modelA.init_random(bs * 10 + 7, 0.5);
        NaiveGlobal8DModel naiveA;
        naiveA.init_random(bs * 10 + 8, 0.3);

        constexpr double eta_c = 0.05;
        MCU3Math::Mat2 C_curr = modelA.K;
        double max_step_jump = 0.0;
        double max_K_norm = 0.0;

        for (int ep = 0; ep < 250; ++ep) {
            modelA.gd_step(dsA_tr, 0.25);
            naiveA.gd_step(dsA_tr, 0.25);

            max_K_norm = std::max(max_K_norm, MCU3Math::frob_norm(modelA.K));
            MCU3Math::Mat2 C_next{};
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    C_next[r][c] = (1.0 - eta_c) * C_curr[r][c] + eta_c * modelA.K[r][c];
                }
            }
            max_step_jump = std::max(max_step_jump, MCU3Math::frob_dist(C_next, C_curr));
            C_curr = C_next;
        }

        double err_C_A = MCU3Math::frob_dist(C_curr, KinematicsEnvGenerator::K_FORWARD);
        double smooth_bound = 2.0 * max_K_norm * eta_c + 1e-12;
        anchor_err_A.push_back(err_C_A);
        smooth_ratio_A.push_back(max_step_jump / smooth_bound);

        // --- 2. A -> B 通道置换迁移对比 (规范DCB vs 从零训练 vs 无对齐8D裸抄反例) ---
        auto run_to_thresh = [&](CanonicalLinearModel m, const KinDataset& tr, const KinDataset& te,
                                 double lambda_anc, const MCU3Math::Mat2* C_ptr, double& final_mse_out) -> int {
            int steps = 500;
            for (int ep = 1; ep <= 500; ++ep) {
                m.gd_step(tr, 0.25, lambda_anc, C_ptr);
                if (m.eval_mse(te) < 1e-5) {
                    steps = ep;
                    break;
                }
            }
            final_mse_out = m.eval_mse(te);
            return steps;
        };

        // 2a. 从零训练 (Scratch)
        CanonicalLinearModel mB_scratch;
        mB_scratch.init_random(bs * 10 + 9, 0.6);
        double scratch_mse = 0.0;
        int T_scratch = run_to_thresh(mB_scratch, dsB_tr, dsB_te, 0.0, nullptr, scratch_mse);

        // 2b. 经规范投影对齐后的 DCB 迁移（共享 K 初始化为 C_curr 并加锚点保护，仅特异偏置 b 适配）
        CanonicalLinearModel mB_dcb;
        mB_dcb.K = C_curr;
        mB_dcb.b = modelA.b; // 继承上一环境的偏置初始值
        int T_transfer = 500;
        for (int ep = 1; ep <= 500; ++ep) {
            mB_dcb.gd_step(dsB_tr, 0.25, 1.5, &C_curr);
            if (mB_dcb.eval_mse(dsB_te) < 1e-5) {
                T_transfer = ep;
                break;
            }
        }
        double dcb_mse_B = mB_dcb.eval_mse(dsB_te);
        (void)scratch_mse;

        double sp = static_cast<double>(T_scratch) / static_cast<double>(std::max(1, T_transfer));
        speedup_AB.push_back(sp);

        // 2c. 反例：无对齐直接全局 8D 下标拷贝（复现原版 anchor_pool[1]=anchor_pool[0] 缺陷）
        NaiveGlobal8DModel naiveB = naiveA;
        int T_naive = 500;
        for (int ep = 1; ep <= 500; ++ep) {
            naiveB.gd_step(dsB_tr, 0.25, 1.0, &naiveA.W);
            if (naiveB.eval_mse(dsB_te) < 1e-5) {
                T_naive = ep;
                break;
            }
        }
        naive_steps_list.push_back(static_cast<double>(T_naive));

        // 2d. 灾难性遗忘校验：保持共享 K 与 Env A 自身偏置 b_A，回看 Env A 误差变化
        double mseA_before = modelA.eval_mse(dsA_te);
        CanonicalLinearModel mA_after_B = mB_dcb;
        mA_after_B.b = modelA.b; // 切换到 Env A 特异偏置槽
        double mseA_after = mA_after_B.eval_mse(dsA_te);
        double fgt = std::abs(mseA_after - mseA_before);
        forgetting_A.push_back(fgt);

        // --- 3. 定理 2.3 验证：不同中心偏置距离 d 与恢复步数 T(1e-8) 的对数相关性 ---
        std::mt19937 dir_rng(bs * 10 + 11);
        std::normal_distribution<double> nd(0.0, 1.0);
        MCU3Math::Mat2 E_unit = {{ {{ nd(dir_rng), nd(dir_rng) }}, {{ nd(dir_rng), nd(dir_rng) }} }};
        double en = MCU3Math::frob_norm(E_unit);
        if (en < 1e-6) { E_unit[0][1] = 1.0; en = 1.0; }
        for (int r = 0; r < 2; ++r) for (int c = 0; c < 2; ++c) E_unit[r][c] /= en;

        const double dists[5] = { 0.05, 0.15, 0.40, 0.80, 1.20 };
        std::vector<double> log_d_vec, steps_d_vec;
        for (double d : dists) {
            CanonicalLinearModel md;
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    md.K[r][c] = KinematicsEnvGenerator::K_FORWARD[r][c] + d * E_unit[r][c];
                }
            }
            md.b = { 0.0, -0.15 }; // 隔离测 K 距离效应
            int st_d = 400;
            for (int ep = 1; ep <= 400; ++ep) {
                md.gd_step(dsB_tr, 0.20);
                if (md.eval_mse(dsB_te) < 1e-8) {
                    st_d = ep;
                    break;
                }
            }
            log_d_vec.push_back(std::log(d));
            steps_d_vec.push_back(static_cast<double>(st_d));
        }
        log_dist_corrs.push_back(MCU3Math::pearson_corr(log_d_vec, steps_d_vec));

        // --- 4. Env C 反向冲突反例：无分叉单重心塌缩 vs 余弦门控多重心分叉 ---
        CanonicalLinearModel mC_probe;
        mC_probe.init_random(bs * 10 + 12, 0.3);
        for (int ep = 0; ep < 200; ++ep) mC_probe.gd_step(dsC_tr, 0.25);

        // 4a. 单重心对照（强制混合 A 与 C）
        MultiCentroidDCB single_pool;
        single_pool.route_or_bifurcate(C_curr, 1.0, false);
        single_pool.route_or_bifurcate(mC_probe.K, 0.5, false); // 0.5*K_A + 0.5*K_C -> 0 塌缩
        CanonicalLinearModel m_collapsed;
        m_collapsed.K = single_pool.centroids[0];
        m_collapsed.b = modelA.b;
        double mse_col_A = m_collapsed.eval_mse(dsA_te);
        m_collapsed.b = mC_probe.b;
        double mse_col_C = m_collapsed.eval_mse(dsC_te);
        single_collapse_mse.push_back(0.5 * (mse_col_A + mse_col_C));

        // 4b. 余弦冲突检验分叉多重心
        MultiCentroidDCB multi_pool;
        int idxA = multi_pool.route_or_bifurcate(C_curr, 1.0, true);
        int idxC = multi_pool.route_or_bifurcate(mC_probe.K, 0.5, true);
        CanonicalLinearModel m_multi_A, m_multi_C;
        m_multi_A.K = multi_pool.centroids[idxA]; m_multi_A.b = modelA.b;
        m_multi_C.K = multi_pool.centroids[idxC]; m_multi_C.b = mC_probe.b;
        double mse_mul = 0.5 * (m_multi_A.eval_mse(dsA_te) + m_multi_C.eval_mse(dsC_te));
        multi_centroid_mse.push_back(mse_mul);

        bool ok = (err_C_A < 1e-3) && (dcb_mse_B < 1e-5) && (sp >= 2.8) && (fgt < 1e-5) && (idxA != idxC) && (mse_mul < 1e-7) && (T_naive > T_transfer * 3);
        if (ok) pass_linear++;

        if (seed == 0 || (seed + 1) % 8 == 0) {
            auto t1 = std::chrono::steady_clock::now();
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "  [3ABC | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                      << "Speedup=" << std::fixed << std::setprecision(1) << sp << "x"
                      << " NaiveT=" << T_naive
                      << " Forget=" << std::scientific << std::setprecision(1) << fgt
                      << " CollapseMSE=" << single_collapse_mse.back()
                      << " BifurcMSE=" << mse_mul
                      << " | Yield=" << std::fixed << std::setprecision(1) << (100.0 * pass_linear / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
        }
    }

    // =========================================================================
    // Part 2: 靶场 3D - 非线性非凸 SGFU 迁移边界测绘 (Scratch vs ParamAvg vs FuncDistill)
    // =========================================================================
    std::cout << "\n>>> Running Phase 2: Target 3D Non-Convex Nonlinear Transfer Boundary (" << NUM_SEEDS << " seeds)..." << std::endl;

    std::vector<double> nl_scratch_steps, nl_param_steps, nl_func_steps;
    std::vector<double> nl_scratch_mse, nl_param_mse, nl_func_mse;
    std::vector<double> nl_param_forget, nl_func_forget;
    int func_beats_param = 0;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 60000u + static_cast<unsigned int>(seed);

        auto dsD1_tr = KinematicsEnvGenerator::sample(EnvId::ENV_D1_NONLINEAR, N_TRAIN, bs * 10 + 1);
        auto dsD1_te = KinematicsEnvGenerator::sample(EnvId::ENV_D1_NONLINEAR, N_TEST,  bs * 10 + 2);
        auto dsD2_tr = KinematicsEnvGenerator::sample(EnvId::ENV_D2_NONLINEAR_SHIFT, N_TRAIN, bs * 10 + 3);
        auto dsD2_te = KinematicsEnvGenerator::sample(EnvId::ENV_D2_NONLINEAR_SHIFT, N_TEST,  bs * 10 + 4);

        // 训练两个独立随机初始化的 Env D1 非线性专家 (E1, E2)
        NonlinearSGFUModel E1, E2;
        E1.init_random(bs * 10 + 5);
        E2.init_random(bs * 10 + 6);
        E1.train_and_measure_steps(dsD1_tr, dsD1_te, 600, 0.04, 5e-4);
        E2.train_and_measure_steps(dsD1_tr, dsD1_te, 600, 0.04, 5e-4);

        // 1. Scratch 基线（在 D2 上从零初始化训练）
        NonlinearSGFUModel m_scratch;
        m_scratch.init_random(bs * 10 + 7);
        int st_scr = m_scratch.train_and_measure_steps(dsD2_tr, dsD2_te, 600, 0.04, 5e-4);
        double mse_scr = m_scratch.eval_mse(dsD2_te);

        // 2. 参数空间欧氏重心法（SGFU-DCB 原版权重平均假说）
        NonlinearSGFUModel W_param_avg = NonlinearSGFUModel::average_weights(E1, E2);
        NonlinearSGFUModel m_param = W_param_avg;
        int st_prm = m_param.train_and_measure_steps(
            dsD2_tr, dsD2_te, 600, 0.04, 5e-4,
            NonlinearSGFUModel::AnchorMode::PARAM_EUCLIDEAN, &W_param_avg, 0.05);
        double mse_prm = m_param.eval_mse(dsD2_te);

        NonlinearSGFUModel m_param_D1 = m_param;
        m_param_D1.b = E1.b;
        double fgt_prm = std::abs(m_param_D1.eval_mse(dsD1_te) - E1.eval_mse(dsD1_te));

        // 3. 函数输出空间蒸馏锚点法（绕过权重对称反转与置换冲突）
        std::vector<MCU3Math::Vec2> probe_s(256), probe_tgt(256);
        std::mt19937 prng(bs * 10 + 8);
        std::uniform_real_distribution<double> u_dist(-1.0, 1.0);
        for (size_t p = 0; p < 256; ++p) {
            probe_s[p] = { u_dist(prng), u_dist(prng) };
            auto o1 = E1.predict_shared_no_bias(probe_s[p]);
            auto o2 = E2.predict_shared_no_bias(probe_s[p]);
            probe_tgt[p] = { 0.5 * (o1[0] + o2[0]), 0.5 * (o1[1] + o2[1]) };
        }
        NonlinearSGFUModel m_func = E1; // 从最佳单专家继承局部坐标系下拓扑，用函数锚点防遗忘
        int st_fnc = m_func.train_and_measure_steps(
            dsD2_tr, dsD2_te, 600, 0.04, 5e-4,
            NonlinearSGFUModel::AnchorMode::FUNCTION_DISTILL, nullptr, 0.5, &probe_s, &probe_tgt);
        double mse_fnc = m_func.eval_mse(dsD2_te);

        NonlinearSGFUModel m_func_D1 = m_func;
        m_func_D1.b = E1.b;
        double fgt_fnc = std::abs(m_func_D1.eval_mse(dsD1_te) - E1.eval_mse(dsD1_te));

        if (st_fnc <= st_prm && mse_fnc < mse_prm) func_beats_param++;

        nl_scratch_steps.push_back(static_cast<double>(st_scr));
        nl_param_steps.push_back(static_cast<double>(st_prm));
        nl_func_steps.push_back(static_cast<double>(st_fnc));
        nl_scratch_mse.push_back(mse_scr);
        nl_param_mse.push_back(mse_prm);
        nl_func_mse.push_back(mse_fnc);
        nl_param_forget.push_back(fgt_prm);
        nl_func_forget.push_back(fgt_fnc);

        if (seed == 0 || (seed + 1) % 8 == 0) {
            auto t1 = std::chrono::steady_clock::now();
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "  [3D_NL | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                      << "Steps(Scr/Prm/Fnc)=" << st_scr << "/" << st_prm << "/" << st_fnc
                      << " MSE(Scr/Prm/Fnc)=" << std::scientific << std::setprecision(1)
                      << mse_scr << "/" << mse_prm << "/" << mse_fnc
                      << " (" << ms << " ms)" << std::endl;
        }
    }

    // =========================================================================
    // 汇总打印与 JSON 归档
    // =========================================================================
    double yield_lin = static_cast<double>(pass_linear) / NUM_SEEDS;
    double func_win_rate = static_cast<double>(func_beats_param) / NUM_SEEDS;

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_3 FINAL SUMMARY\n";
    std::cout << "=================================================================\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[Phase 1: Linear DCB Transfer & Conflict Bifurcation]\n";
    std::cout << "  Env A Anchor Convergence Err (||C-K*||) : " << mean_of(anchor_err_A) << "\n";
    std::cout << "  Max Jump / Smooth Bound (<= 1.0)        : " << mean_of(smooth_ratio_A) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Canonical A->B Speedup (Scratch/DCB)    : " << mean_of(speedup_AB) << "x\n";
    std::cout << "  Naive 8D Global-Copy Steps to <1e-5     : " << mean_of(naive_steps_list) << " (500 = failed)\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Catastrophic Forgetting Delta_MSE_A     : " << mean_of(forgetting_A) << "\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Theorem 2.3 Corr(ln(d), Steps)          : " << mean_of(log_dist_corrs) << "\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Single-Centroid Collapse MSE (A+C)      : " << mean_of(single_collapse_mse) << "\n";
    std::cout << "  Multi-Centroid Bifurcated MSE (A+C)     : " << mean_of(multi_centroid_mse) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Phase 1 Linear Yield                : " << (yield_lin * 100.0) << "% "
              << (yield_lin >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::cout << "\n[Phase 2: Target 3D Non-Convex Nonlinear Boundary]\n";
    std::cout << "  Scratch   : Steps=" << std::fixed << std::setprecision(1) << mean_of(nl_scratch_steps)
              << " | MSE_D2=" << std::scientific << std::setprecision(3) << mean_of(nl_scratch_mse) << "\n";
    std::cout << "  ParamAvg  : Steps=" << std::fixed << std::setprecision(1) << mean_of(nl_param_steps)
              << " | MSE_D2=" << std::scientific << std::setprecision(3) << mean_of(nl_param_mse)
              << " | Forget_D1=" << mean_of(nl_param_forget) << "\n";
    std::cout << "  FuncDistil: Steps=" << std::fixed << std::setprecision(1) << mean_of(nl_func_steps)
              << " | MSE_D2=" << std::scientific << std::setprecision(3) << mean_of(nl_func_mse)
              << " | Forget_D1=" << mean_of(nl_func_forget) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> FuncDistill Beats ParamAvg Rate     : " << (func_win_rate * 100.0) << "%\n";

    std::ofstream jout("mcu3_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"phase1_linear\": {\n"
         << "    \"yield\": " << yield_lin << ",\n"
         << "    \"anchor_err_A\": " << mean_of(anchor_err_A) << ",\n"
         << "    \"smooth_ratio_A\": " << mean_of(smooth_ratio_A) << ",\n"
         << "    \"speedup_AB\": " << mean_of(speedup_AB) << ",\n"
         << "    \"naive_8d_steps\": " << mean_of(naive_steps_list) << ",\n"
         << "    \"forgetting_A\": " << mean_of(forgetting_A) << ",\n"
         << "    \"log_dist_corr\": " << mean_of(log_dist_corrs) << ",\n"
         << "    \"single_collapse_mse\": " << mean_of(single_collapse_mse) << ",\n"
         << "    \"multi_bifurcated_mse\": " << mean_of(multi_centroid_mse) << "\n"
         << "  },\n"
         << "  \"phase2_nonlinear_3d\": {\n"
         << "    \"scratch_steps\": " << mean_of(nl_scratch_steps) << ",\n"
         << "    \"scratch_mse\": " << mean_of(nl_scratch_mse) << ",\n"
         << "    \"param_avg_steps\": " << mean_of(nl_param_steps) << ",\n"
         << "    \"param_avg_mse\": " << mean_of(nl_param_mse) << ",\n"
         << "    \"param_avg_forget\": " << mean_of(nl_param_forget) << ",\n"
         << "    \"func_distill_steps\": " << mean_of(nl_func_steps) << ",\n"
         << "    \"func_distill_mse\": " << mean_of(nl_func_mse) << ",\n"
         << "    \"func_distill_forget\": " << mean_of(nl_func_forget) << ",\n"
         << "    \"func_beats_param_rate\": " << func_win_rate << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    std::cout << "\nReport exported to mcu3_verification_report.json\n";
    return 0;
}