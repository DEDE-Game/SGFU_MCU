#include "math/TemporalMath.h"
#include "env/DelayedCueEnv.h"
#include "env/ActivePOMDPEnv.h"
#include "core/GatedMemorySGFU.h"
#include "core/ActiveFEPDyna.h"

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

int main() {
    constexpr int NUM_SEEDS = 64;

    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_4: Gated Temporal Memory & Active FEP-Dyna (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // =========================================================================
    // Target 4A: 防计数作弊的随机延迟门控记忆皿 (T in [40,70], t_cue in [0,20])
    // =========================================================================
    std::cout << "\n>>> Running Target 4A: Randomized Delayed Cue Memory (" << NUM_SEEDS << " seeds)..." << std::endl;

    std::vector<double> m4a_nomem, m4a_slow, m4a_gated, m4a_extrap, m4a_lesion_lam, m4a_lesion_mask;
    int pass_4a = 0;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 70000u + static_cast<unsigned int>(seed);

        auto train_ep  = DelayedCueEnv::sample_batch(256, 40, 70,  20, 1.0, bs * 10 + 1);
        auto test_ep   = DelayedCueEnv::sample_batch(512, 40, 70,  20, 1.0, bs * 10 + 2);
        auto extrap_ep = DelayedCueEnv::sample_batch(512, 80, 120, 20, 1.0, bs * 10 + 3);

        // 1. 无记忆基线 (lambda = 1.0)
        GatedMemorySGFU m_nomem(GatedMemorySGFU::LambdaMode::FIXED_ONE, bs * 10 + 4);
        m_nomem.train_bptt(train_ep, 120, 0.04);
        double mse_nomem = m_nomem.eval_mse(test_ep);

        // 2. 固定慢变量基线 (lambda = 0.05)
        GatedMemorySGFU m_slow(GatedMemorySGFU::LambdaMode::FIXED_SLOW, bs * 10 + 5);
        m_slow.train_bptt(train_ep, 200, 0.04);
        double mse_slow = m_slow.eval_mse(test_ep);

        // 3. 输入门控可学习记忆 SGFU
        GatedMemorySGFU m_gated(GatedMemorySGFU::LambdaMode::LEARNED_INPUT_GATE, bs * 10 + 6);
        m_gated.train_bptt(train_ep, 600, 0.06);
        double mse_gated = m_gated.eval_mse(test_ep);
        double mse_extrap = m_gated.eval_mse(extrap_ep);

        // 4. 推理期因果损毁验证 (Causal Lesion)
        double mse_lesion_lam  = m_gated.eval_mse(test_ep, GatedMemorySGFU::LesionType::LOCK_LAMBDA_ONE);
        double mse_lesion_mask = m_gated.eval_mse(test_ep, GatedMemorySGFU::LesionType::MASK_CUE_CHANNEL);

        bool ok = (mse_gated < 0.05) && (mse_extrap < 0.05) && (mse_lesion_lam > 0.85) && (mse_lesion_mask > 0.85);
        if (ok) pass_4a++;

        m4a_nomem.push_back(mse_nomem);
        m4a_slow.push_back(mse_slow);
        m4a_gated.push_back(mse_gated);
        m4a_extrap.push_back(mse_extrap);
        m4a_lesion_lam.push_back(mse_lesion_lam);
        m4a_lesion_mask.push_back(mse_lesion_mask);

        if (seed == 0 || (seed + 1) % 8 == 0) {
            auto t1 = std::chrono::steady_clock::now();
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "  [4A | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                      << "NoMem=" << std::fixed << std::setprecision(3) << mse_nomem
                      << " Slow=" << mse_slow
                      << " Gated=" << std::scientific << std::setprecision(2) << mse_gated
                      << " Extrap(120)=" << mse_extrap
                      << " Lesion=" << std::fixed << std::setprecision(2) << mse_lesion_lam
                      << " | Yield=" << std::setprecision(1) << (100.0 * pass_4a / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
        }
    }

    // =========================================================================
    // Target 4B: 变上下文主动探测与真/错世界模型 FEP-Dyna 双向消融
    // =========================================================================
    std::cout << "\n>>> Running Target 4B: Contextual Active Inference & Bidirectional Dyna (" << NUM_SEEDS << " seeds)..." << std::endl;

    const auto eval_grid = ActivePOMDPEnv::build_eval_grid();
    constexpr int MAX_REAL_EPS = 600;

    std::vector<double> eps_nodream, eps_truedyna, acc_nodream, acc_truedyna, acc_corrupt;
    std::vector<double> gap_nodream, gap_truedyna, gap_corrupt;
    int pass_4b = 0;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 80000u + static_cast<unsigned int>(seed);

        ActiveFEPDynaAgent::EvalMetrics met_nodream, met_truedyna, met_corrupt;

        ActiveFEPDynaAgent agent_nodream(ActiveFEPDynaAgent::DynaMode::NO_DREAM, bs * 10 + 1);
        int ep_nd = agent_nodream.run_learning(eval_grid, MAX_REAL_EPS, met_nodream);

        ActiveFEPDynaAgent agent_truedyna(ActiveFEPDynaAgent::DynaMode::TRUE_MODEL_DYNA, bs * 10 + 2);
        int ep_td = agent_truedyna.run_learning(eval_grid, MAX_REAL_EPS, met_truedyna);

        ActiveFEPDynaAgent agent_corrupt(ActiveFEPDynaAgent::DynaMode::CORRUPTED_MODEL_DYNA, bs * 10 + 3);
        agent_corrupt.run_learning(eval_grid, MAX_REAL_EPS, met_corrupt);

        bool sample_reduced = (ep_td <= ep_nd * 0.5) || (ep_td <= 200 && met_truedyna.boundary_match_rate >= 0.95);
        bool ok = (met_truedyna.boundary_match_rate >= 0.95)
               && (met_truedyna.return_gap <= 0.03)
               && sample_reduced
               && (met_corrupt.return_gap > 0.25)
               && (met_corrupt.return_gap > met_truedyna.return_gap * 20.0); // 绝对退化>0.25且相对真模型恶化>20倍
        if (ok) pass_4b++;

        eps_nodream.push_back(static_cast<double>(ep_nd));
        eps_truedyna.push_back(static_cast<double>(ep_td));
        acc_nodream.push_back(met_nodream.boundary_match_rate);
        acc_truedyna.push_back(met_truedyna.boundary_match_rate);
        acc_corrupt.push_back(met_corrupt.boundary_match_rate);
        gap_nodream.push_back(met_nodream.return_gap);
        gap_truedyna.push_back(met_truedyna.return_gap);
        gap_corrupt.push_back(met_corrupt.return_gap);

        if (seed == 0 || (seed + 1) % 8 == 0) {
            auto t1 = std::chrono::steady_clock::now();
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "  [4B | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                      << "RealEps(ND/True)=" << ep_nd << "/" << ep_td
                      << " BoundAcc=" << std::fixed << std::setprecision(1) << (100.0 * met_truedyna.boundary_match_rate) << "%"
                      << " Gap(True/Crpt)=" << std::setprecision(3) << met_truedyna.return_gap << "/" << met_corrupt.return_gap
                      << " | Yield=" << std::setprecision(1) << (100.0 * pass_4b / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
        }
    }

    // =========================================================================
    // 汇总打印与 JSON 归档
    // =========================================================================
    double yield_4a = static_cast<double>(pass_4a) / NUM_SEEDS;
    double yield_4b = static_cast<double>(pass_4b) / NUM_SEEDS;
    double avg_nd = mean_of(eps_nodream);
    double avg_td = mean_of(eps_truedyna);
    double sample_saving = 1.0 - (avg_td / avg_nd);

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_4 FINAL SUMMARY\n";
    std::cout << "=================================================================\n";
    std::cout << "[Target 4A: Randomized Delayed Cue Gated Memory]\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  No-Memory Baseline (lambda=1.0) MSE  : " << mean_of(m4a_nomem) << " (Bayes Floor = 1.0000)\n";
    std::cout << "  Fixed-Slow Baseline (lambda=0.05) MSE: " << mean_of(m4a_slow) << "\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Gated Memory SGFU Test MSE (T=40..70): " << mean_of(m4a_gated) << "\n";
    std::cout << "  Gated Extrapolation MSE (T=80..120)  : " << mean_of(m4a_extrap) << "\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Causal Lesion (Lock lambda=1.0) MSE  : " << mean_of(m4a_lesion_lam) << "\n";
    std::cout << "  Causal Lesion (Mask cue m_t=0) MSE   : " << mean_of(m4a_lesion_mask) << "\n";
    std::cout << std::setprecision(2);
    std::cout << "  >>> Target 4A Yield                  : " << (yield_4a * 100.0) << "% "
              << (yield_4a >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::cout << "\n[Target 4B: Contextual Active Inference & Bidirectional Dyna]\n";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  Real Episodes to Converge (No-Dream) : " << avg_nd << " (Final BoundAcc: " << (100.0 * mean_of(acc_nodream)) << "%)\n";
    std::cout << "  Real Episodes to Converge (True-Dyna): " << avg_td << " (Saving: " << (100.0 * sample_saving) << "%)\n";
    std::cout << std::setprecision(2);
    std::cout << "  True-Dyna Boundary Match Rate        : " << (100.0 * mean_of(acc_truedyna)) << "% (Threshold >= 95%)\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Return Gap vs Bayes Optimal (NoDream): " << mean_of(gap_nodream) << "\n";
    std::cout << "  Return Gap vs Bayes Optimal (TrueDyn): " << mean_of(gap_truedyna) << " (Threshold <= 0.0300)\n";
    std::cout << "  Return Gap Under CORRUPTED Model Dyna: " << mean_of(gap_corrupt) << " (Must degrade severely!)\n";
    std::cout << std::setprecision(2);
    std::cout << "  >>> Target 4B Yield                  : " << (yield_4b * 100.0) << "% "
              << (yield_4b >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::ofstream jout("mcu4_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"target_4a\": {\n"
         << "    \"yield\": " << yield_4a << ",\n"
         << "    \"nomem_mse\": " << mean_of(m4a_nomem) << ",\n"
         << "    \"fixed_slow_mse\": " << mean_of(m4a_slow) << ",\n"
         << "    \"gated_mse\": " << mean_of(m4a_gated) << ",\n"
         << "    \"extrap_mse\": " << mean_of(m4a_extrap) << ",\n"
         << "    \"lesion_lock_lambda_mse\": " << mean_of(m4a_lesion_lam) << ",\n"
         << "    \"lesion_mask_cue_mse\": " << mean_of(m4a_lesion_mask) << "\n"
         << "  },\n"
         << "  \"target_4b\": {\n"
         << "    \"yield\": " << yield_4b << ",\n"
         << "    \"real_eps_nodream\": " << avg_nd << ",\n"
         << "    \"real_eps_truedyna\": " << avg_td << ",\n"
         << "    \"sample_saving_ratio\": " << sample_saving << ",\n"
         << "    \"nodream_bound_acc\": " << mean_of(acc_nodream) << ",\n"
         << "    \"truedyna_bound_acc\": " << mean_of(acc_truedyna) << ",\n"
         << "    \"truedyna_return_gap\": " << mean_of(gap_truedyna) << ",\n"
         << "    \"nodream_return_gap\": " << mean_of(gap_nodream) << ",\n"
         << "    \"corruptdyna_return_gap\": " << mean_of(gap_corrupt) << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    std::cout << "\nReport exported to mcu4_verification_report.json\n";
    return 0;
}