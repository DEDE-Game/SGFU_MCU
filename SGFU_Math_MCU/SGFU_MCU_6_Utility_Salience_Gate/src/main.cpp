#include "math/UtilityGateMath.h"
#include "env/UtilityGateTargets.h"
#include "core/UtilityGatedSGFU.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>

int main() {
    constexpr int NUM_SEEDS = 64;
    constexpr size_t N_TR = 512, N_D1 = 512, N_D2 = 512, N_TE = 1024;

    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_6: Utility / Salience Gate Verification (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // -------------------------------------------------------------
    // Target 6A: Noisy TV 抗干扰皿 (随机置换有效通道 vs 结构化垃圾通道)
    // -------------------------------------------------------------
    std::cout << "\n>>> Running Target 6A: Noisy TV Anti-Waste Gate..." << std::endl;
    int pass_6a = 0, zero_tv_growth = 0, naive_zero_tv = 0;
    std::vector<double> gated_u_loss, gated_tv_br, naive_tv_br, gated_params, naive_params;

    // -------------------------------------------------------------
    // Target 6B: 效用反转动态开放皿 (Phase 1 通道A有用 -> Phase 2 通道B有用)
    // -------------------------------------------------------------
    int pass_6b = 0;
    std::vector<double> p2_loss_adap, p2_loss_frozen;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        unsigned int bs = 90000u + static_cast<unsigned int>(seed);
        int rel_ch = seed % 2;
        int tv_ch = 1 - rel_ch;

        auto ds_tr = UtilityTargetGenerator::sample(rel_ch, false, N_TR, bs * 10 + 1);
        auto ds_d1 = UtilityTargetGenerator::sample(rel_ch, false, N_D1, bs * 10 + 2);
        auto ds_d2 = UtilityTargetGenerator::sample(rel_ch, false, N_D2, bs * 10 + 3);
        auto ds_te = UtilityTargetGenerator::sample(rel_ch, false, N_TE, bs * 10 + 4);

        UtilityGatedSGFU m_gated(UtilityGatedSGFU::GateMode::UTILITY_GATED, bs * 10 + 5);
        m_gated.fit_developmental(ds_tr, ds_d1, ds_d2, 6);

        UtilityGatedSGFU m_naive(UtilityGatedSGFU::GateMode::NO_UTILITY_GATE, bs * 10 + 6);
        m_naive.fit_developmental(ds_tr, ds_d1, ds_d2, 6);

        double u_loss = m_gated.eval_utility_loss(ds_te);
        int br_tv_g = m_gated.channel_branches(tv_ch);
        int br_tv_n = m_naive.channel_branches(tv_ch);

        if (br_tv_g == 0) zero_tv_growth++;
        if (br_tv_n == 0) naive_zero_tv++;

        bool ok_6a = (u_loss <= 3.0e-4) && (br_tv_g == 0) && (m_gated.total_params() < m_naive.total_params());
        if (ok_6a) pass_6a++;

        gated_u_loss.push_back(u_loss);
        gated_tv_br.push_back(static_cast<double>(br_tv_g));
        naive_tv_br.push_back(static_cast<double>(br_tv_n));
        gated_params.push_back(static_cast<double>(m_gated.total_params()));
        naive_params.push_back(static_cast<double>(m_naive.total_params()));

        // --- Target 6B: 效用反转 ---
        UtilityGatedSGFU m_frozen(UtilityGatedSGFU::GateMode::FROZEN_MASK, bs * 10 + 7);
        m_frozen.fit_developmental(ds_tr, ds_d1, ds_d2, 6);
        m_frozen.mask_locked = true; // 锁死 Phase 1 学到的掩码

        auto ds2_tr = UtilityTargetGenerator::sample(rel_ch, true, N_TR, bs * 10 + 8);
        auto ds2_d1 = UtilityTargetGenerator::sample(rel_ch, true, N_D1, bs * 10 + 9);
        auto ds2_d2 = UtilityTargetGenerator::sample(rel_ch, true, N_D2, bs * 10 + 10);
        auto ds2_te = UtilityTargetGenerator::sample(rel_ch, true, N_TE, bs * 10 + 11);

        m_gated.fit_developmental(ds2_tr, ds2_d1, ds2_d2, 6);
        m_frozen.fit_developmental(ds2_tr, ds2_d1, ds2_d2, 6);

        double loss_p2_adap = m_gated.eval_utility_loss(ds2_te);
        double loss_p2_frzn = m_frozen.eval_utility_loss(ds2_te);
        p2_loss_adap.push_back(loss_p2_adap);
        p2_loss_frozen.push_back(loss_p2_frzn);

        if (loss_p2_adap <= 0.03 && loss_p2_adap < loss_p2_frzn * 0.15) pass_6b++;
    }

    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    double yield_6a = static_cast<double>(pass_6a) / NUM_SEEDS;
    double yield_6b = static_cast<double>(pass_6b) / NUM_SEEDS;

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_6 VERIFICATION FINAL REPORT\n";
    std::cout << "=================================================================\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "[Target 6A: Noisy TV Immunity]\n";
    std::cout << "  Utility-Gated Relevant Loss    : " << mean_of(gated_u_loss) << " (Threshold <= 3e-4)\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Noisy-TV Zero-Growth Rate      : " << (100.0 * zero_tv_growth / NUM_SEEDS) << "% vs Naive "
              << (100.0 * naive_zero_tv / NUM_SEEDS) << "%\n";
    std::cout << "  Avg Branches on Noisy-TV       : " << mean_of(gated_tv_br) << " vs Naive " << mean_of(naive_tv_br) << "\n";
    std::cout << "  Avg Total Params (Gated/Naive) : " << mean_of(gated_params) << " / " << mean_of(naive_params) << "\n";
    std::cout << "  >>> Target 6A Yield            : " << (yield_6a * 100.0) << "% (" << pass_6a << "/" << NUM_SEEDS << ") "
              << (yield_6a >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";

    std::cout << "\n[Target 6B: Utility Reversal Adaptation]\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  Phase 2 Utility Loss (Adap/Frzn): " << mean_of(p2_loss_adap) << " / " << mean_of(p2_loss_frozen) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Target 6B Yield             : " << (yield_6b * 100.0) << "% (" << pass_6b << "/" << NUM_SEEDS << ") "
              << (yield_6b >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";

    std::ofstream jout("mcu6_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"target_6a\": {\n"
         << "    \"yield\": " << yield_6a << ",\n"
         << "    \"utility_loss\": " << mean_of(gated_u_loss) << ",\n"
         << "    \"zero_tv_growth_rate\": " << (static_cast<double>(zero_tv_growth) / NUM_SEEDS) << ",\n"
         << "    \"naive_zero_tv_rate\": " << (static_cast<double>(naive_zero_tv) / NUM_SEEDS) << ",\n"
         << "    \"gated_params\": " << mean_of(gated_params) << ",\n"
         << "    \"naive_params\": " << mean_of(naive_params) << "\n"
         << "  },\n"
         << "  \"target_6b\": {\n"
         << "    \"yield\": " << yield_6b << ",\n"
         << "    \"p2_loss_adaptive\": " << mean_of(p2_loss_adap) << ",\n"
         << "    \"p2_loss_frozen_mask\": " << mean_of(p2_loss_frozen) << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    return 0;
}