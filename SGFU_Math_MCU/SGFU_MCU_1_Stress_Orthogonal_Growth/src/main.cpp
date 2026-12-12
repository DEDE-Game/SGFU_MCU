#include "math/LinearAlgebra.h"
#include "env/SyntheticTargets.h"
#include "core/OrthogonalSGFU.h"
#include "core/Baselines.h"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <chrono>

struct SeedStats {
    double sgfu_test_mse = 0.0;
    double sgfu_pre_split_mse = 0.0;
    int sgfu_nodes = 1;
    int sgfu_params = 0;
    bool sgfu_passed = false;

    double ols_test_mse = 0.0;
    double mlp_test_mse = 0.0;
    int mlp_params = 0;

    double naive_test_mse = 0.0;
    int naive_nodes = 1;

    double rand_test_mse = 0.0;
    int rand_nodes = 1;
};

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
    constexpr size_t N_D1 = 1024;
    constexpr size_t N_D2 = 1024;
    constexpr size_t N_TEST = 2048;

    std::vector<TargetId> targets = {
        TargetId::PIECEWISE_1A,
        TargetId::HIGH_NOISE_LINEAR_1B,
        TargetId::XOR_2D_1C
    };

    std::ofstream json_out("mcu1_verification_report.json");
    json_out << "{\n  \"num_seeds\": " << NUM_SEEDS << ",\n  \"targets\": [\n";

    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_1: Stress & Orthogonal Growth Verification (64 Seeds)\n";
    std::cout << "=================================================================\n";

    for (size_t t_idx = 0; t_idx < targets.size(); ++t_idx) {
        TargetId tid = targets[t_idx];
        TargetSpec spec = SyntheticTargetGenerator::get_spec(tid);

        std::vector<SeedStats> all_stats;
        all_stats.reserve(NUM_SEEDS);

        int pass_count = 0;
        int zero_split_count = 0;
        int naive_zero_split_count = 0;

        std::cout << "\n>>> Starting " << spec.name << " (" << NUM_SEEDS << " seeds)..." << std::endl;

        for (int seed = 0; seed < NUM_SEEDS; ++seed) {
            auto t_seed_start = std::chrono::steady_clock::now();
            unsigned int base_seed = 10000u + static_cast<unsigned int>(t_idx) * 1000u + static_cast<unsigned int>(seed);
            Dataset D_train = SyntheticTargetGenerator::sample(tid, N_TRAIN, base_seed * 4 + 1);
            Dataset D1      = SyntheticTargetGenerator::sample(tid, N_D1,    base_seed * 4 + 2);
            Dataset D2      = SyntheticTargetGenerator::sample(tid, N_D2,    base_seed * 4 + 3);
            Dataset D_test  = SyntheticTargetGenerator::sample(tid, N_TEST,  base_seed * 4 + 4);

            SeedStats st;

            // 1. 精确解析 OLS 基线
            auto ols_w = MCU1Math::fit_ols_with_bias(D_train.X, D_train.y);
            std::vector<double> ols_pred(N_TEST);
            for (size_t i = 0; i < N_TEST; ++i) {
                double y = ols_w[0];
                for (int d = 0; d < spec.in_dim; ++d) y += ols_w[d + 1] * D_test.X[i][d];
                ols_pred[i] = y;
            }
            st.ols_test_mse = MCU1Math::compute_mse(D_test.y, ols_pred);

            // 2. 修正后的 OrthogonalSGFU（稳态检测 + D1/D2样本拆分正交统计检验）
            OrthogonalSGFU sgfu(spec.in_dim, base_seed + 77);
            sgfu.fit_developmental(D_train, D1, D2);
            st.sgfu_test_mse = MCU1Math::compute_mse(D_test.y, sgfu.predict_batch(D_test.X));
            st.sgfu_pre_split_mse = sgfu.pre_split_mse();
            st.sgfu_nodes = sgfu.total_nodes();
            st.sgfu_params = sgfu.total_params();

            if (st.sgfu_nodes == 1) zero_split_count++;

            if (tid == TargetId::HIGH_NOISE_LINEAR_1B) {
                st.sgfu_passed = (st.sgfu_nodes == 1) && (st.sgfu_test_mse <= spec.pass_mse_threshold);
            } else {
                st.sgfu_passed = (st.sgfu_test_mse <= spec.pass_mse_threshold) && (st.sgfu_nodes <= spec.max_allowed_nodes);
            }
            if (st.sgfu_passed) pass_count++;

            // 3. 等参数规模静态 ResidualMLP 基线
            // 1D/2D下 hidden=4, 1 hidden layer (~25-33 params) 与生长后SGFU (~17-35 params) 匹配
            StaticResidualMLP mlp(spec.in_dim, 5, 2, base_seed + 88);
            mlp.train(D_train, 800, 0.03);
            st.mlp_test_mse = MCU1Math::compute_mse(D_test.y, mlp.predict_batch(D_test.X));
            st.mlp_params = mlp.total_params();

            // 4. 原版缺陷复现：瞬时梯度模长 EMA 朴素应力基线
            NaiveGradNormSGFU naive_sgfu(spec.in_dim, base_seed + 99);
            naive_sgfu.fit_naive(D_train, 25);
            st.naive_test_mse = MCU1Math::compute_mse(D_test.y, naive_sgfu.predict_batch(D_test.X));
            st.naive_nodes = naive_sgfu.total_nodes();
            if (st.naive_nodes == 1) naive_zero_split_count++;

            // 5. 随机分裂对照基线
            RandomSplitSGFU rand_sgfu(spec.in_dim, base_seed + 111, 3);
            rand_sgfu.fit_random_splits(D_train);
            st.rand_test_mse = MCU1Math::compute_mse(D_test.y, rand_sgfu.predict_batch(D_test.X));
            st.rand_nodes = rand_sgfu.total_nodes();

            all_stats.push_back(st);

            auto t_seed_end = std::chrono::steady_clock::now();
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_seed_end - t_seed_start).count();
            double running_yield = 100.0 * static_cast<double>(pass_count) / static_cast<double>(seed + 1);
            std::cout << "  [" << spec.name << " | Seed " << std::setw(2) << (seed + 1) << "/" << NUM_SEEDS << "] "
                      << "SGFU_MSE=" << std::scientific << std::setprecision(3) << st.sgfu_test_mse
                      << " Nodes=" << st.sgfu_nodes
                      << " MLP_MSE=" << st.mlp_test_mse
                      << " | " << (st.sgfu_passed ? "PASS" : "FAIL")
                      << " | Yield=" << std::fixed << std::setprecision(1) << running_yield << "%"
                      << " (" << ms << " ms)" << std::endl;
        }

        // 汇总统计
        std::vector<double> sgfu_mses, pre_mses, ols_mses, mlp_mses, naive_mses, rand_mses, sgfu_nodes_d, naive_nodes_d;
        for (const auto& s : all_stats) {
            sgfu_mses.push_back(s.sgfu_test_mse);
            pre_mses.push_back(s.sgfu_pre_split_mse);
            ols_mses.push_back(s.ols_test_mse);
            mlp_mses.push_back(s.mlp_test_mse);
            naive_mses.push_back(s.naive_test_mse);
            rand_mses.push_back(s.rand_test_mse);
            sgfu_nodes_d.push_back(static_cast<double>(s.sgfu_nodes));
            naive_nodes_d.push_back(static_cast<double>(s.naive_nodes));
        }

        double m_sgfu = mean_of(sgfu_mses), sd_sgfu = std_of(sgfu_mses, m_sgfu);
        double m_pre  = mean_of(pre_mses);
        double m_ols  = mean_of(ols_mses);
        double m_mlp  = mean_of(mlp_mses),  sd_mlp  = std_of(mlp_mses, m_mlp);
        double m_naive= mean_of(naive_mses);
        double m_rand = mean_of(rand_mses);
        double m_nodes = mean_of(sgfu_nodes_d);
        double m_naive_nodes = mean_of(naive_nodes_d);
        double yield = static_cast<double>(pass_count) / static_cast<double>(NUM_SEEDS);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "\n[" << spec.name << "]\n";
        std::cout << "  Theoretical Analytical Lin MSE*: " << spec.analytical_lin_mse
                  << " | Bayes Noise Floor (sigma^2): " << spec.bayes_noise_var << "\n";
        std::cout << "  Analytical OLS Empirical MSE   : " << m_ols << "\n";
        std::cout << "  OrthogonalSGFU Pre-Split MSE   : " << m_pre << "\n";
        std::cout << "  OrthogonalSGFU Final Test MSE  : " << m_sgfu << " +- " << sd_sgfu
                  << " | Avg Nodes: " << std::setprecision(2) << m_nodes
                  << " | Zero-Split Rate: " << (100.0 * zero_split_count / NUM_SEEDS) << "%\n";
        std::cout << std::setprecision(6);
        std::cout << "  Static ResidualMLP Test MSE    : " << m_mlp << " +- " << sd_mlp
                  << " (Params: " << all_stats[0].mlp_params << " vs SGFU Avg Params ~ "
                  << (spec.in_dim + 1 + (m_nodes - 1.0) * (2 * spec.in_dim + 3)) << ")\n";
        std::cout << "  Naive ||grad|| SGFU Test MSE   : " << m_naive
                  << " | Avg Nodes: " << std::setprecision(2) << m_naive_nodes
                  << " | Zero-Split Rate: " << (100.0 * naive_zero_split_count / NUM_SEEDS) << "%\n";
        std::cout << std::setprecision(6);
        std::cout << "  Random-Split SGFU Test MSE     : " << m_rand << " (Nodes: 4)\n";
        std::cout << "  >>> TARGET PHENOTYPE YIELD Y(phi): " << std::setprecision(2) << (yield * 100.0)
                  << "% (" << pass_count << "/" << NUM_SEEDS << ") "
                  << (yield >= 0.85 ? "[PASS >= 85%]" : "[FAIL < 85%]") << "\n";

        if (t_idx > 0) json_out << ",\n";
        json_out << "    {\n"
                 << "      \"name\": \"" << spec.name << "\",\n"
                 << "      \"yield\": " << yield << ",\n"
                 << "      \"analytical_lin_mse\": " << spec.analytical_lin_mse << ",\n"
                 << "      \"bayes_noise_var\": " << spec.bayes_noise_var << ",\n"
                 << "      \"ols_mse\": " << m_ols << ",\n"
                 << "      \"sgfu_pre_split_mse\": " << m_pre << ",\n"
                 << "      \"sgfu_test_mse_mean\": " << m_sgfu << ",\n"
                 << "      \"sgfu_test_mse_std\": " << sd_sgfu << ",\n"
                 << "      \"sgfu_avg_nodes\": " << m_nodes << ",\n"
                 << "      \"sgfu_zero_split_rate\": " << (static_cast<double>(zero_split_count) / NUM_SEEDS) << ",\n"
                 << "      \"mlp_test_mse_mean\": " << m_mlp << ",\n"
                 << "      \"naive_avg_nodes\": " << m_naive_nodes << ",\n"
                 << "      \"naive_zero_split_rate\": " << (static_cast<double>(naive_zero_split_count) / NUM_SEEDS) << ",\n"
                 << "      \"rand_split_mse_mean\": " << m_rand << "\n"
                 << "    }";
    }

    json_out << "\n  ]\n}\n";
    json_out.close();

    std::cout << "\n=================================================================\n";
    std::cout << "Report exported to mcu1_verification_report.json\n";
    std::cout << "=================================================================\n";
    return 0;
}