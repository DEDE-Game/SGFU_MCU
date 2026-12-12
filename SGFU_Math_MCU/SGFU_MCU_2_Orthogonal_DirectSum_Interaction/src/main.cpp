#include "math/DirectSumMath.h"
#include "env/CoupledTargets.h"
#include "core/OrthogonalDirectSumNet.h"
#include "core/ResidualMLPBaseline.h"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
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
    constexpr size_t N_TRAIN = 1024;
    constexpr size_t N_TEST = 1024;

    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_2: Orthogonal Direct Sum & Bilinear Interaction (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // --- Check 1 & Check 2: 代数等距无损性与跨空间零干扰校验 ---
    double max_iso_err = 0.0;
    double max_rec_err = 0.0;
    double max_leak_err = 0.0;
    {
        std::mt19937 rng(202601);
        std::uniform_real_distribution<double> u(-5.0, 5.0);
        for (int s = 0; s < NUM_SEEDS; ++s) {
            auto basis = MCU2Math::OrthogonalSpaceBasis::create_random_orthonormal(5000u + static_cast<unsigned int>(s));
            OrthogonalDirectSumNet net(basis, true, 1, 6000u + static_cast<unsigned int>(s));

            for (int k = 0; k < 20; ++k) {
                std::array<double, 2> x1 = { u(rng), u(rng) };
                std::array<double, 2> y1 = { u(rng), u(rng) };
                std::array<double, 2> x2 = { u(rng), u(rng) };

                // 等距检验：<T1 x1, T1 y1>_H == <x1, y1>_1
                auto Tx = basis.embed_v1(x1);
                auto Ty = basis.embed_v1(y1);
                max_iso_err = std::max(max_iso_err, std::abs(MCU2Math::dot4(Tx, Ty) - MCU2Math::dot2(x1, y1)));

                // 解码无损性检验：P_i Phi(x1, x2) == x_i
                auto X = basis.embed(x1, x2);
                auto rx1 = basis.project_v1(X);
                auto rx2 = basis.project_v2(X);
                double rec1 = std::sqrt((rx1[0] - x1[0]) * (rx1[0] - x1[0]) + (rx1[1] - x1[1]) * (rx1[1] - x1[1]));
                double rec2 = std::sqrt((rx2[0] - x2[0]) * (rx2[0] - x2[0]) + (rx2[1] - x2[1]) * (rx2[1] - x2[1]));
                max_rec_err = std::max({ max_rec_err, rec1, rec2 });

                // 跨空间零泄漏检验：对 x1 施加 1000 倍阶跃扰动，观察 P2(A_tilde_intra(X)) 是否完全不变
                std::array<double, 2> x1_pert = { x1[0] + 1000.0, x1[1] - 1000.0 };
                auto X_pert = basis.embed(x1_pert, x2);
                auto out2_orig = basis.project_v2(net.forward_intra_in_H(X));
                auto out2_pert = basis.project_v2(net.forward_intra_in_H(X_pert));
                double leak = std::sqrt((out2_orig[0] - out2_pert[0]) * (out2_orig[0] - out2_pert[0])
                                      + (out2_orig[1] - out2_pert[1]) * (out2_orig[1] - out2_pert[1]));
                max_leak_err = std::max(max_leak_err, leak);
            }
        }
    }
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "\n[Algebraic Fidelity Verification across 64 random O(4) bases]\n";
    std::cout << "  Max Isometry Error      : " << max_iso_err << (max_iso_err < 1e-12 ? " [PASS < 1e-12]" : " [FAIL]") << "\n";
    std::cout << "  Max Reconstruction Error: " << max_rec_err << (max_rec_err < 1e-12 ? " [PASS < 1e-12]" : " [FAIL]") << "\n";
    std::cout << "  Max Cross-Space Leakage : " << max_leak_err << (max_leak_err < 1e-11 ? " [PASS ZERO-LEAK]" : " [FAIL]") << "\n";

    // --- Target 2A: 双线性交互必要性 + 正象限到交叉象限 OOD 外推 ---
    std::cout << "\n>>> Running Target_2A_Bilinear_And_QuadrantOOD (" << NUM_SEEDS << " seeds)..." << std::endl;
    std::vector<double> r0_full_mses, r1_full_mses, ds_2a_ood_mses, ds_2a_2stage_ood_mses, mlp_2a_ood_mses, mlp_2a_train_mses;
    int pass_2a = 0;
    int pass_2a_2stage = 0;
    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 20000u + static_cast<unsigned int>(seed);
        auto basis = MCU2Math::OrthogonalSpaceBasis::create_random_orthonormal(bs * 10 + 1);
        auto gt = GroundTruthParams::generate(bs * 10 + 2);

        // Full-cube 必要性对比 (R=0 vs R=1)
        auto ds_full_tr = CoupledTargetGenerator::sample(Target2Id::BILINEAR_2A, gt, CoupledTargetGenerator::SamplingRegion::FULL_CUBE, N_TRAIN, bs * 10 + 3);
        auto ds_full_te = CoupledTargetGenerator::sample(Target2Id::BILINEAR_2A, gt, CoupledTargetGenerator::SamplingRegion::FULL_CUBE, N_TEST,  bs * 10 + 4);

        OrthogonalDirectSumNet net_r0(basis, false, 0, bs * 10 + 5);
        net_r0.train(ds_full_tr, 1000, 0.02);
        double mse_r0 = MCU2Math::compute_mse(ds_full_te.y_vec(), net_r0.predict_batch(ds_full_te));

        OrthogonalDirectSumNet net_r1(basis, false, 1, bs * 10 + 6);
        net_r1.train(ds_full_tr, 1200, 0.02);
        double mse_r1 = MCU2Math::compute_mse(ds_full_te.y_vec(), net_r1.predict_batch(ds_full_te));

        // 象限 OOD 对比：训练仅 [0.2, 1]^4，测试 [-1, -0.2]^2 x [0.2, 1]^2
        auto ds_pos_tr = CoupledTargetGenerator::sample(Target2Id::BILINEAR_2A, gt, CoupledTargetGenerator::SamplingRegion::POS_QUADRANT, N_TRAIN, bs * 10 + 7);
        auto ds_ood_te = CoupledTargetGenerator::sample(Target2Id::BILINEAR_2A, gt, CoupledTargetGenerator::SamplingRegion::CROSS_QUADRANT_OOD, N_TEST, bs * 10 + 8);

        OrthogonalDirectSumNet net_2a_ood(basis, false, 1, bs * 10 + 9);
        net_2a_ood.train(ds_pos_tr, 2500, 0.03);
        double mse_ds_ood = MCU2Math::compute_mse(ds_ood_te.y_vec(), net_2a_ood.predict_batch(ds_ood_te));

        OrthogonalDirectSumNet net_2a_2stage(basis, false, 1, bs * 10 + 11);
        net_2a_2stage.train_two_stage_residual_init(ds_pos_tr, 800, 1200);
        double mse_ds_2stage_ood = MCU2Math::compute_mse(ds_ood_te.y_vec(), net_2a_2stage.predict_batch(ds_ood_te));

        CoupledResidualMLP mlp_2a(12, 2, bs * 10 + 10);
        mlp_2a.train(ds_pos_tr, 2500, 0.03);
        double mse_mlp_tr = MCU2Math::compute_mse(ds_pos_tr.y_vec(), mlp_2a.predict_batch(ds_pos_tr));
        double mse_mlp_ood = MCU2Math::compute_mse(ds_ood_te.y_vec(), mlp_2a.predict_batch(ds_ood_te));

        bool ok = (mse_r1 < 1e-8) && (mse_ds_ood < 1e-6) && (mse_ds_ood < mse_mlp_ood * 0.01);
        if (ok) pass_2a++;
        bool ok_2stage = (mse_r1 < 1e-8) && (mse_ds_2stage_ood < 1e-6) && (mse_ds_2stage_ood < mse_mlp_ood * 0.01);
        if (ok_2stage) pass_2a_2stage++;

        r0_full_mses.push_back(mse_r0);
        r1_full_mses.push_back(mse_r1);
        ds_2a_ood_mses.push_back(mse_ds_ood);
        ds_2a_2stage_ood_mses.push_back(mse_ds_2stage_ood);
        mlp_2a_train_mses.push_back(mse_mlp_tr);
        mlp_2a_ood_mses.push_back(mse_mlp_ood);

        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::cout << "  [2A | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                  << "DS_Joint=" << std::scientific << std::setprecision(2) << mse_ds_ood
                  << " DS_2Stage=" << mse_ds_2stage_ood
                  << " MLP_OOD=" << mse_mlp_ood
                  << " | Y_Joint=" << std::fixed << std::setprecision(1) << (100.0 * pass_2a / (seed + 1)) << "%"
                  << " Y_2Stage=" << (100.0 * pass_2a_2stage / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
    }

    // --- Target 2B: L型支撑集非线性内算子 + 组合 OOD 外推 ---
    std::cout << "\n>>> Running Target_2B_LShape_Nonlinear_CompositionalOOD (" << NUM_SEEDS << " seeds)..." << std::endl;
    std::vector<double> ds_2b_tr_mses, ds_2b_ood_mses, mlp_2b_tr_mses, mlp_2b_ood_mses;
    int pass_2b = 0;
    int ds_2b_params = 0, mlp_2b_params = 0;
    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 30000u + static_cast<unsigned int>(seed);
        auto basis = MCU2Math::OrthogonalSpaceBasis::create_random_orthonormal(bs * 10 + 1);
        auto gt = GroundTruthParams::generate(bs * 10 + 2);

        auto ds_l_tr = CoupledTargetGenerator::sample(Target2Id::L_SHAPE_NONLIN_2B, gt, CoupledTargetGenerator::SamplingRegion::L_SHAPE_TRAIN, 1536, bs * 10 + 3);
        auto ds_neg_te = CoupledTargetGenerator::sample(Target2Id::L_SHAPE_NONLIN_2B, gt, CoupledTargetGenerator::SamplingRegion::NEG_JOINT_OOD, N_TEST, bs * 10 + 4);

        OrthogonalDirectSumNet net_2b(basis, true, 1, bs * 10 + 5);
        net_2b.train(ds_l_tr, 1800, 0.02);
        double mse_ds_tr  = MCU2Math::compute_mse(ds_l_tr.y_vec(), net_2b.predict_batch(ds_l_tr));
        double mse_ds_ood = MCU2Math::compute_mse(ds_neg_te.y_vec(), net_2b.predict_batch(ds_neg_te));

        CoupledResidualMLP mlp_2b(12, 2, bs * 10 + 6);
        mlp_2b.train(ds_l_tr, 1800, 0.02);
        double mse_mlp_tr  = MCU2Math::compute_mse(ds_l_tr.y_vec(), mlp_2b.predict_batch(ds_l_tr));
        double mse_mlp_ood = MCU2Math::compute_mse(ds_neg_te.y_vec(), mlp_2b.predict_batch(ds_neg_te));

        ds_2b_params = net_2b.total_params();
        mlp_2b_params = mlp_2b.total_params();

        bool ok = (mse_ds_ood < 5e-4) && (mse_ds_ood < mse_mlp_ood * 0.1);
        if (ok) pass_2b++;

        ds_2b_tr_mses.push_back(mse_ds_tr);
        ds_2b_ood_mses.push_back(mse_ds_ood);
        mlp_2b_tr_mses.push_back(mse_mlp_tr);
        mlp_2b_ood_mses.push_back(mse_mlp_ood);

        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::cout << "  [2B | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                  << "DS_Train=" << std::scientific << std::setprecision(2) << mse_ds_tr
                  << " DS_OOD=" << mse_ds_ood
                  << " | MLP_Train=" << mse_mlp_tr
                  << " MLP_OOD=" << mse_mlp_ood
                  << " | " << (ok ? "PASS" : "FAIL")
                  << " | Yield=" << std::fixed << std::setprecision(1) << (100.0 * pass_2b / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
    }

    // --- Target 2C: 非双线性跨空间耦合边界反例 + MCU-1非线性桥接突破 ---
    std::cout << "\n>>> Running Target_2C_NonBilinear_Boundary_And_CrossBridge (" << NUM_SEEDS << " seeds)..." << std::endl;
    std::vector<double> ds_2c_mses, ds_2c_r2_mses, ds_2c_nlcross_mses, mlp_2c_mses;
    int boundary_detected = 0;
    int pass_2c_nlcross = 0;
    int nlcross_params = 0;
    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned int bs = 40000u + static_cast<unsigned int>(seed);
        auto basis = MCU2Math::OrthogonalSpaceBasis::create_random_orthonormal(bs * 10 + 1);
        auto gt = GroundTruthParams::generate(bs * 10 + 2);

        auto ds_tr = CoupledTargetGenerator::sample(Target2Id::NON_BILINEAR_BOUND_2C, gt, CoupledTargetGenerator::SamplingRegion::FULL_CUBE, N_TRAIN, bs * 10 + 3);
        auto ds_te = CoupledTargetGenerator::sample(Target2Id::NON_BILINEAR_BOUND_2C, gt, CoupledTargetGenerator::SamplingRegion::FULL_CUBE, N_TEST,  bs * 10 + 4);

        OrthogonalDirectSumNet net_2c(basis, false, 1, bs * 10 + 5);
        net_2c.train(ds_tr, 1000, 0.02);
        double mse_ds = MCU2Math::compute_mse(ds_te.y_vec(), net_2c.predict_batch(ds_te));

        OrthogonalDirectSumNet net_2c_r2(basis, false, 2, bs * 10 + 7);
        net_2c_r2.train(ds_tr, 1000, 0.02);
        double mse_ds_r2 = MCU2Math::compute_mse(ds_te.y_vec(), net_2c_r2.predict_batch(ds_te));

        // 接入 6 个 MCU-1 风格的 sigmoid*tanh 跨空间基元突破非双线性边界
        OrthogonalDirectSumNet net_2c_nl(basis, false, 0, bs * 10 + 8, 6);
        net_2c_nl.train(ds_tr, 1500, 0.025);
        double mse_ds_nl = MCU2Math::compute_mse(ds_te.y_vec(), net_2c_nl.predict_batch(ds_te));
        nlcross_params = net_2c_nl.total_params();

        CoupledResidualMLP mlp_2c(12, 2, bs * 10 + 6);
        mlp_2c.train(ds_tr, 1500, 0.025);
        double mse_mlp = MCU2Math::compute_mse(ds_te.y_vec(), mlp_2c.predict_batch(ds_te));

        bool hit = (mse_ds > 0.02);
        if (hit) boundary_detected++;
        bool ok_nl = (mse_ds_nl < 0.01);
        if (ok_nl) pass_2c_nlcross++;

        ds_2c_mses.push_back(mse_ds);
        ds_2c_r2_mses.push_back(mse_ds_r2);
        ds_2c_nlcross_mses.push_back(mse_ds_nl);
        mlp_2c_mses.push_back(mse_mlp);

        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::cout << "  [2C | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                  << "R1=" << std::scientific << std::setprecision(2) << mse_ds
                  << " R2=" << mse_ds_r2
                  << " SGFU_Cross=" << mse_ds_nl
                  << " MLP=" << mse_mlp
                  << " | NL_Yield=" << std::fixed << std::setprecision(1) << (100.0 * pass_2c_nlcross / (seed + 1)) << "% (" << ms << " ms)" << std::endl;
    }

    // --- 最终汇总输出与 JSON 归档 ---
    double yield_2a = static_cast<double>(pass_2a) / NUM_SEEDS;
    double yield_2a_2stage = static_cast<double>(pass_2a_2stage) / NUM_SEEDS;
    double yield_2b = static_cast<double>(pass_2b) / NUM_SEEDS;
    double yield_2c_nl = static_cast<double>(pass_2c_nlcross) / NUM_SEEDS;

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_2 FINAL SUMMARY\n";
    std::cout << "=================================================================\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[Target 2A - Bilinear & Quadrant OOD]\n";
    std::cout << "  Analytical Pure-DirectSum Floor (1/9): " << (1.0 / 9.0) << "\n";
    std::cout << "  Empirical R=0 Full-Cube MSE          : " << mean_of(r0_full_mses) << "\n";
    std::cout << "  Empirical R=1 Full-Cube MSE          : " << mean_of(r1_full_mses) << "\n";
    std::cout << "  Joint 1st-Order DS Cross-Quad OOD    : " << mean_of(ds_2a_ood_mses) << " +- " << std_of(ds_2a_ood_mses, mean_of(ds_2a_ood_mses)) << "\n";
    std::cout << "  2-Stage ResSVD  DS Cross-Quad OOD    : " << mean_of(ds_2a_2stage_ood_mses) << " +- " << std_of(ds_2a_2stage_ood_mses, mean_of(ds_2a_2stage_ood_mses)) << "\n";
    std::cout << "  Static MLP (Train -> Cross-Quad OOD) : " << mean_of(mlp_2a_train_mses) << " -> " << mean_of(mlp_2a_ood_mses) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Target 2A Joint Yield  : " << (yield_2a * 100.0) << "% " << (yield_2a >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";
    std::cout << "  >>> Target 2A 2-Stage Yield: " << (yield_2a_2stage * 100.0) << "% " << (yield_2a_2stage >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::cout << std::scientific << std::setprecision(4);
    std::cout << "\n[Target 2B - L-Shape Nonlinear Compositional OOD] (Params: DS=" << ds_2b_params << " vs MLP=" << mlp_2b_params << ")\n";
    std::cout << "  DirectSum+R1 (In-Dist Train -> OOD)  : " << mean_of(ds_2b_tr_mses) << " -> " << mean_of(ds_2b_ood_mses) << " +- " << std_of(ds_2b_ood_mses, mean_of(ds_2b_ood_mses)) << "\n";
    std::cout << "  Static MLP   (In-Dist Train -> OOD)  : " << mean_of(mlp_2b_tr_mses) << " -> " << mean_of(mlp_2b_ood_mses) << " +- " << std_of(mlp_2b_ood_mses, mean_of(mlp_2b_ood_mses)) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Target 2B Yield: " << (yield_2b * 100.0) << "% " << (yield_2b >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::cout << std::scientific << std::setprecision(4);
    std::cout << "\n[Target 2C - Non-Bilinear Boundary & MCU-1 CrossBridge] (Params: CrossDS=" << nlcross_params << " vs MLP=229)\n";
    std::cout << "  Linear+R1 Irreducible Floor          : " << mean_of(ds_2c_mses) << " (Boundary Hit: "
              << std::fixed << std::setprecision(1) << (100.0 * boundary_detected / NUM_SEEDS) << "%)\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Linear+R2 (Higher Bilinear Rank)     : " << mean_of(ds_2c_r2_mses) << "\n";
    std::cout << "  DS + SGFU Nonlinear CrossBridge      : " << mean_of(ds_2c_nlcross_mses) << " +- " << std_of(ds_2c_nlcross_mses, mean_of(ds_2c_nlcross_mses)) << "\n";
    std::cout << "  Static MLP (Full-Cube Nonlinear)     : " << mean_of(mlp_2c_mses) << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  >>> Target 2C CrossBridge Yield (<1e-2): " << (yield_2c_nl * 100.0) << "% " << (yield_2c_nl >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

    std::ofstream jout("mcu2_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"algebraic_checks\": {\n"
         << "    \"max_isometry_err\": " << max_iso_err << ",\n"
         << "    \"max_reconstruction_err\": " << max_rec_err << ",\n"
         << "    \"max_cross_leakage\": " << max_leak_err << "\n"
         << "  },\n"
         << "  \"target_2a\": {\n"
         << "    \"yield_joint\": " << yield_2a << ",\n"
         << "    \"yield_2stage\": " << yield_2a_2stage << ",\n"
         << "    \"analytical_r0_floor\": " << (1.0 / 9.0) << ",\n"
         << "    \"r0_full_mse\": " << mean_of(r0_full_mses) << ",\n"
         << "    \"r1_full_mse\": " << mean_of(r1_full_mses) << ",\n"
         << "    \"ds_joint_ood_mse\": " << mean_of(ds_2a_ood_mses) << ",\n"
         << "    \"ds_2stage_ood_mse\": " << mean_of(ds_2a_2stage_ood_mses) << ",\n"
         << "    \"mlp_ood_mse\": " << mean_of(mlp_2a_ood_mses) << "\n"
         << "  },\n"
         << "  \"target_2b\": {\n"
         << "    \"yield\": " << yield_2b << ",\n"
         << "    \"ds_params\": " << ds_2b_params << ",\n"
         << "    \"mlp_params\": " << mlp_2b_params << ",\n"
         << "    \"ds_train_mse\": " << mean_of(ds_2b_tr_mses) << ",\n"
         << "    \"ds_ood_mse\": " << mean_of(ds_2b_ood_mses) << ",\n"
         << "    \"mlp_train_mse\": " << mean_of(mlp_2b_tr_mses) << ",\n"
         << "    \"mlp_ood_mse\": " << mean_of(mlp_2b_ood_mses) << "\n"
         << "  },\n"
         << "  \"target_2c_boundary\": {\n"
         << "    \"ds_linear_r1_mse\": " << mean_of(ds_2c_mses) << ",\n"
         << "    \"ds_linear_r2_mse\": " << mean_of(ds_2c_r2_mses) << ",\n"
         << "    \"ds_sgfu_crossbridge_mse\": " << mean_of(ds_2c_nlcross_mses) << ",\n"
         << "    \"yield_nlcross\": " << yield_2c_nl << ",\n"
         << "    \"mlp_mse\": " << mean_of(mlp_2c_mses) << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    std::cout << "\nReport exported to mcu2_verification_report.json\n";
    return 0;
}