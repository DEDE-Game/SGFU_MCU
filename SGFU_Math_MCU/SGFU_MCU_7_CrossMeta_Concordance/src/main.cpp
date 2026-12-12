#include "math/ConcordanceMath.h"
#include "env/HierarchyTargets.h"
#include "core/CrossMetaSGFU.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>

int main() {
    constexpr int NUM_SEEDS = 64;
    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_7: Cross-Meta Concordance Verification (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // -------------------------------------------------------------
    // Target 7A: 先子域后母域逆序重构 + 新子域联想复用
    // -------------------------------------------------------------
    std::cout << "\n>>> Running Target 7A: Inverse Sub->Mother->Sub2 Refactoring..." << std::endl;
    int pass_7a = 0, refactored_cnt = 0;
    std::vector<double> m7a_sub1, m7a_mother, m7a_sub2, p7a_conc, p7a_flat;

    // -------------------------------------------------------------
    // Target 7B: 伪包含互斥冲突反例（拒绝误合并，安全分叉）
    // -------------------------------------------------------------
    int pass_7b = 0;
    std::vector<double> m7b_conc_pos, m7b_conc_neg, m7b_forced_pos;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        unsigned int bs = 100000u + static_cast<unsigned int>(seed);

        // --- 7A ---
        auto ds_sub1_tr = HierarchyTargetGenerator::sample(HierarchyPhase::SUB1_7A, 300, bs * 10 + 1);
        auto ds_sub1_te = HierarchyTargetGenerator::sample(HierarchyPhase::SUB1_7A, 400, bs * 10 + 2);
        auto ds_moth_tr = HierarchyTargetGenerator::sample(HierarchyPhase::MOTHER_7A, 400, bs * 10 + 3);
        auto ds_moth_te = HierarchyTargetGenerator::sample(HierarchyPhase::MOTHER_7A, 400, bs * 10 + 4);
        auto ds_sub2_tr = HierarchyTargetGenerator::sample(HierarchyPhase::SUB2_7A, 300, bs * 10 + 5);
        auto ds_sub2_te = HierarchyTargetGenerator::sample(HierarchyPhase::SUB2_7A, 400, bs * 10 + 6);

        CrossMetaConcordanceSGFU m_conc(CrossMetaConcordanceSGFU::ArchitectureMode::CROSS_META_CONCORDANCE, bs * 10 + 7);
        CrossMetaConcordanceSGFU m_flat(CrossMetaConcordanceSGFU::ArchitectureMode::FLAT_BIFURCATION, bs * 10 + 8);

        m_conc.learn_and_freeze_sub1(ds_sub1_tr);
        m_flat.learn_and_freeze_sub1(ds_sub1_tr);

        bool promoted = m_conc.encounter_mother_and_concord(ds_moth_tr);
        m_flat.encounter_mother_and_concord(ds_moth_tr);
        if (promoted) refactored_cnt++;

        m_conc.adapt_sub2(ds_sub2_tr);
        m_flat.adapt_sub2(ds_sub2_tr);

        double err_sub1 = m_conc.eval_mse(ds_sub1_te, 0);
        double err_moth = m_conc.core_slots[0].eval_mse(ds_moth_te);
        double err_sub2 = m_conc.eval_mse(ds_sub2_te, 0);

        m7a_sub1.push_back(err_sub1);
        m7a_mother.push_back(err_moth);
        m7a_sub2.push_back(err_sub2);
        p7a_conc.push_back(static_cast<double>(m_conc.total_params()));
        p7a_flat.push_back(static_cast<double>(m_flat.total_params()));

        bool ok_7a = promoted
                  && (m_conc.core_slots.size() == 1)
                  && (m_conc.child_branches.size() == 2)
                  && (err_sub1 <= 2.0e-3) && (err_moth <= 2.0e-3) && (err_sub2 <= 2.0e-3)
                  && (m_conc.total_params() < m_flat.total_params());
        if (ok_7a) pass_7a++;

        // --- 7B ---
        auto ds_7b_pos_tr = HierarchyTargetGenerator::sample(HierarchyPhase::CONFLICT_POS_7B, 300, bs * 10 + 9);
        auto ds_7b_pos_te = HierarchyTargetGenerator::sample(HierarchyPhase::CONFLICT_POS_7B, 400, bs * 10 + 10);
        auto ds_7b_neg_tr = HierarchyTargetGenerator::sample(HierarchyPhase::CONFLICT_NEG_7B, 400, bs * 10 + 11);
        auto ds_7b_neg_te = HierarchyTargetGenerator::sample(HierarchyPhase::CONFLICT_NEG_7B, 400, bs * 10 + 12);

        CrossMetaConcordanceSGFU m7b(CrossMetaConcordanceSGFU::ArchitectureMode::CROSS_META_CONCORDANCE, bs * 10 + 13);
        CrossMetaConcordanceSGFU m_forced(CrossMetaConcordanceSGFU::ArchitectureMode::FORCED_MERGE, bs * 10 + 14);

        m7b.learn_and_freeze_sub1(ds_7b_pos_tr);
        m_forced.learn_and_freeze_sub1(ds_7b_pos_tr);

        bool merged_7b = m7b.encounter_mother_and_concord(ds_7b_neg_tr);
        m_forced.encounter_mother_and_concord(ds_7b_neg_tr);

        double err_7b_pos = m7b.eval_mse(ds_7b_pos_te, 0);
        double err_7b_neg = m7b.eval_mse(ds_7b_neg_te, (m7b.core_slots.size() > 1) ? 1 : 0);
        double err_frcd_pos = m_forced.eval_mse(ds_7b_pos_te, 0);

        m7b_conc_pos.push_back(err_7b_pos);
        m7b_conc_neg.push_back(err_7b_neg);
        m7b_forced_pos.push_back(err_frcd_pos);

        bool ok_7b = (!merged_7b) && (m7b.core_slots.size() == 2)
                  && (err_7b_pos <= 2.0e-3) && (err_7b_neg <= 2.0e-3)
                  && (err_7b_pos < err_frcd_pos * 0.01);
        if (ok_7b) pass_7b++;
    }

    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    double yield_7a = static_cast<double>(pass_7a) / NUM_SEEDS;
    double yield_7b = static_cast<double>(pass_7b) / NUM_SEEDS;

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_7 VERIFICATION FINAL REPORT\n";
    std::cout << "=================================================================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[Target 7A: Inverse Curriculum Sub->Mother->Sub2 Refactoring]\n";
    std::cout << "  Subsumption Trigger Rate       : " << (100.0 * refactored_cnt / NUM_SEEDS) << "%\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  Sub1 Zero-Forget / Mother / Sub2 MSE: "
              << mean_of(m7a_sub1) << " / " << mean_of(m7a_mother) << " / " << mean_of(m7a_sub2) << "\n";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  Total Params (Conc / FlatBifurc): " << mean_of(p7a_conc) << " / " << mean_of(p7a_flat) << "\n";
    std::cout << std::setprecision(2);
    std::cout << "  >>> Target 7A Yield             : " << (yield_7a * 100.0) << "% (" << pass_7a << "/" << NUM_SEEDS << ") "
              << (yield_7a >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";

    std::cout << "\n[Target 7B: Anti-Merge Conflict Control]\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  Bifurcated MSE (Pos / Neg)      : " << mean_of(m7b_conc_pos) << " / " << mean_of(m7b_conc_neg) << "\n";
    std::cout << "  Forced-Merge Collapse MSE (Pos) : " << mean_of(m7b_forced_pos) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Target 7B Yield             : " << (yield_7b * 100.0) << "% (" << pass_7b << "/" << NUM_SEEDS << ") "
              << (yield_7b >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";

    std::ofstream jout("mcu7_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"target_7a\": {\n"
         << "    \"yield\": " << yield_7a << ",\n"
         << "    \"subsumption_rate\": " << (static_cast<double>(refactored_cnt) / NUM_SEEDS) << ",\n"
         << "    \"mse_sub1\": " << mean_of(m7a_sub1) << ",\n"
         << "    \"mse_mother\": " << mean_of(m7a_mother) << ",\n"
         << "    \"mse_sub2\": " << mean_of(m7a_sub2) << ",\n"
         << "    \"params_concordance\": " << mean_of(p7a_conc) << ",\n"
         << "    \"params_flat_bifurc\": " << mean_of(p7a_flat) << "\n"
         << "  },\n"
         << "  \"target_7b\": {\n"
         << "    \"yield\": " << yield_7b << ",\n"
         << "    \"mse_pos\": " << mean_of(m7b_conc_pos) << ",\n"
         << "    \"mse_neg\": " << mean_of(m7b_conc_neg) << ",\n"
         << "    \"mse_forced_merge_collapse\": " << mean_of(m7b_forced_pos) << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    return 0;
}