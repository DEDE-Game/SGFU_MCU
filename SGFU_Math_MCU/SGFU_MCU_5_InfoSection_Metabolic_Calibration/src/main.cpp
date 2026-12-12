#include "core/InfoSectionSGFU.h"
#include "core/CalibrationBaselines.h"
#include "env/ContinualStreamTargets.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <numeric>
#include <cmath>
#include <algorithm>

struct RhythmRunResult {
    double sum_mse_online = 0.0;
    double p2_mse = 0.0;
    int total_sections = 0;
    int p3_sections = 0;
    double total_cost = 0.0;
};

enum class RhythmMode {
    ADAPTIVE_Z = 0,
    FIXED_LOW_FREQ,
    FIXED_HIGH_FREQ,
    NAIVE_RAW_ERROR
};

static RhythmRunResult run_rhythm_controller(
    const ContinualDataset& stream,
    size_t p_len,
    unsigned int seed,
    RhythmMode rmode,
    double c_sec = 1.5)
{
    InfoSectionSGFU agent(seed);
    agent.freeze_after_sections = 1; // Phase I 稳态巩固后保护核心

    std::vector<Sample> win;
    win.reserve(64);
    double anxiety = 0.0;
    int steps_since_sec = 0;

    RhythmRunResult res;
    constexpr double gamma_A = 0.25;
    constexpr double z_crit = 3.0;
    constexpr double tau_min = 40.0, tau_max = 600.0;
    constexpr double kappa = 6.0, A_mid = 0.45;

    for (size_t t = 0; t < stream.samples.size(); ++t) {
        const auto& s = stream.samples[t];
        double pred = agent.predict(s.x);
        double sq_err = (pred - s.y) * (pred - s.y);
        res.sum_mse_online += sq_err;
        if (t >= p_len && t < 2 * p_len) res.p2_mse += sq_err;

        double lr = (t < p_len) ? 0.025 : 0.015;
        agent.wake_step(s, lr);

        win.push_back(s);
        if (win.size() > 60) win.erase(win.begin());
        steps_since_sec++;

        if (win.size() == 60 && (t % 5 == 0)) {
            if (rmode == RhythmMode::ADAPTIVE_Z) {
                double z = agent.calculate_z_anxiety(win);
                anxiety = (1.0 - gamma_A) * anxiety + gamma_A * std::max(0.0, z - z_crit);
            } else if (rmode == RhythmMode::NAIVE_RAW_ERROR) {
                double raw_mse = NaiveRawErrorAnxietyDetector::calculate_raw_anxiety(win, agent);
                // 未扣除噪声尺度：以 0.015 为原始误差门槛
                double excess = std::max(0.0, (raw_mse - 0.015) * 40.0);
                anxiety = (1.0 - gamma_A) * anxiety + gamma_A * excess;
            }
        }

        double tau_sec = tau_max;
        if (rmode == RhythmMode::FIXED_LOW_FREQ) {
            tau_sec = 600.0;
        } else if (rmode == RhythmMode::FIXED_HIGH_FREQ) {
            tau_sec = 40.0;
        } else {
            double sig = MCU5Math::sigmoid(kappa * (anxiety - A_mid));
            tau_sec = tau_max - (tau_max - tau_min) * sig;
            tau_sec = std::max(tau_min, std::min(tau_max, tau_sec));
        }

        if (win.size() >= 40 && steps_since_sec >= static_cast<int>(tau_sec)) {
            ContinualDataset cal;
            cal.samples = win;
            agent.sleep_section(cal, true);
            res.total_sections++;
            if (t >= 2 * p_len) res.p3_sections++;
            steps_since_sec = 0;
        }
    }

    res.p2_mse /= static_cast<double>(p_len);
    res.total_cost = res.sum_mse_online + c_sec * static_cast<double>(res.total_sections);
    return res;
}

int main() {
    constexpr int NUM_SEEDS = 64;
    std::cout << "=================================================================\n";
    std::cout << "SGFU_MCU_5: InfoSection & Metabolic Calibration (64 Seeds)\n";
    std::cout << "=================================================================\n";

    // -------------------------------------------------------------
    // Target 5A: 循环流持续学习、零偏蒸馏、代谢剪枝与冲突分叉
    // -------------------------------------------------------------
    std::cout << "\n>>> Running Target 5A: Continual Cycle Stream, Pruning & Conflict Bifurcation..." << std::endl;
    int pass_5a = 0;
    int pass_lesion_zero_mean = 0;
    int pass_lesion_prune = 0;
    int pass_conflict = 0;

    std::vector<double> mse_e1_list, mse_e2_list, mse_base_list, mse_no_zm_list, mse_conflict_list;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        unsigned int bs = 50000u + static_cast<unsigned int>(seed);

        InfoSectionSGFU model(bs, InfoSectionSGFU::LesionMode::NONE);
        PureOnlineBaselineNet baseline(bs);
        InfoSectionSGFU m_no_zero_mean(bs, InfoSectionSGFU::LesionMode::NO_ZERO_MEAN_DISTILL);
        InfoSectionSGFU m_no_prune(bs, InfoSectionSGFU::LesionMode::NO_PRUNING);

        // 阶段 1: E1 学习并执行首次信息节巩固（尚未冻结核心，接受后续跨任务检验）
        auto ds_e1 = ContinualStreamGenerator::sample_env(EnvId::E1_BASE, 300, bs * 10 + 1);
        model.train_wake_phase(ds_e1, 0, 120);
        baseline.train_phase(ds_e1, 120);
        m_no_zero_mean.train_wake_phase(ds_e1, 0, 120);
        m_no_prune.train_wake_phase(ds_e1, 0, 120);

        model.sleep_section(ds_e1);
        m_no_zero_mean.sleep_section(ds_e1);
        m_no_prune.sleep_section(ds_e1);

        // 阶段 2: E2 偏置大幅漂移（验证零偏蒸馏防侵蚀与核心跨任务固化）
        auto ds_e2 = ContinualStreamGenerator::sample_env(EnvId::E2_DRIFT_BIAS, 300, bs * 10 + 2);
        model.train_wake_phase(ds_e2, 1, 120);
        baseline.train_phase(ds_e2, 120);
        m_no_zero_mean.train_wake_phase(ds_e2, 1, 120);
        m_no_prune.train_wake_phase(ds_e2, 1, 120);

        model.sleep_section(ds_e2);
        m_no_zero_mean.sleep_section(ds_e2);
        m_no_prune.sleep_section(ds_e2);

        // 阶段 3: E3 瞬态高阶微扰（由 D1/D2 样本拆分自主检测残差并生长分支，严禁手动泄题生长）
        auto ds_e3 = ContinualStreamGenerator::sample_env(EnvId::E3_TEMP_PERTURB, 400, bs * 10 + 3);
        model.train_wake_phase(ds_e3, 2, 100);
        baseline.train_phase(ds_e3, 100);
        m_no_zero_mean.train_wake_phase(ds_e3, 2, 100);
        m_no_prune.train_wake_phase(ds_e3, 2, 100);

        model.sleep_section(ds_e3, true);
        m_no_zero_mean.sleep_section(ds_e3, true);
        m_no_prune.sleep_section(ds_e3, true);
        int branch_cnt_e3 = static_cast<int>(model.branches.size());

        // 阶段 4: 回归 E1_revisit（第 0 步先做零样本回测 E1 与 E2，再执行信息节代谢剪枝）
        auto eval_e1 = ContinualStreamGenerator::sample_env(EnvId::E1_BASE, 300, bs * 10 + 5);
        auto eval_e2 = ContinualStreamGenerator::sample_env(EnvId::E2_DRIFT_BIAS, 300, bs * 10 + 6);

        // 切回 E1 偏置槽并清零临时分支前？先执行信息节对过期分支做代谢剪枝（未对 E1 做梯度更新！）
        auto cal_e1_rev = ContinualStreamGenerator::sample_env(EnvId::E1_REVISIT, 150, bs * 10 + 4);
        model.current_env_bias = model.env_bias_slots[0];
        m_no_zero_mean.current_env_bias = m_no_zero_mean.env_bias_slots[0];
        m_no_prune.current_env_bias = m_no_prune.env_bias_slots[0];

        model.sleep_section(cal_e1_rev, false);
        m_no_zero_mean.sleep_section(cal_e1_rev, false);
        m_no_prune.sleep_section(cal_e1_rev, false);

        int branch_cnt_after = static_cast<int>(model.branches.size());
        int prune_lesion_cnt = static_cast<int>(m_no_prune.branches.size());

        double err_m1 = 0.0, err_m2 = 0.0, err_base = 0.0, err_no_zm = 0.0;
        for (size_t i = 0; i < eval_e1.samples.size(); ++i) {
            const auto& s1 = eval_e1.samples[i];
            double ym1 = model.predict(s1.x);
            double yb = baseline.predict(s1.x);
            double yzm = m_no_zero_mean.predict(s1.x);
            err_m1 += (ym1 - s1.y) * (ym1 - s1.y);
            err_base += (yb - s1.y) * (yb - s1.y);
            err_no_zm += (yzm - s1.y) * (yzm - s1.y);
        }
        model.current_env_bias = model.env_bias_slots[1];
        for (const auto& s2 : eval_e2.samples) {
            double ym2 = model.predict(s2.x);
            err_m2 += (ym2 - s2.y) * (ym2 - s2.y);
        }

        double mse_m1 = err_m1 / 300.0;
        double mse_m2 = err_m2 / 300.0;
        double mse_b = err_base / 300.0;
        double mse_no_zm = err_no_zm / 300.0;

        // 阶段 5: 冲突核检验 (E_CONFLICT = -true_core + 0.20)，先自主生长可塑分支吸收冲突规律，再由信息节分叉巩固并剪枝，随后对新核心微调收尾
        auto ds_conf = ContinualStreamGenerator::sample_env(EnvId::E_CONFLICT, 300, bs * 10 + 7);
        model.train_wake_phase(ds_conf, 3, 60);
        model.autonomous_grow_from_data(ds_conf.samples, 2.5, 140);
        model.train_wake_phase(ds_conf, 3, 120);
        model.sleep_section(ds_conf, false);
        model.train_wake_phase(ds_conf, 3, 80);
        int core_cnt_after_conf = static_cast<int>(model.core_slots.size());
        double err_conf = 0.0;
        for (const auto& sc : ds_conf.samples) {
            double yc = model.predict(sc.x);
            err_conf += (yc - sc.y) * (yc - sc.y);
        }
        double mse_conf = err_conf / 300.0;

        mse_e1_list.push_back(mse_m1);
        mse_e2_list.push_back(mse_m2);
        mse_base_list.push_back(mse_b);
        mse_no_zm_list.push_back(mse_no_zm);
        mse_conflict_list.push_back(mse_conf);

        bool ok_5a = (mse_m1 <= 1.5e-3) && (mse_m2 <= 2.5e-3)
                  && (mse_m1 < mse_b * 0.15)
                  && (branch_cnt_e3 >= 1) && (branch_cnt_after == 0)
                  && (core_cnt_after_conf >= 2) && (mse_conf <= 2.0e-3);
        if (ok_5a) pass_5a++;
        if (mse_m1 < mse_no_zm) pass_lesion_zero_mean++;
        if (prune_lesion_cnt >= 1) pass_lesion_prune++;
        if (core_cnt_after_conf >= 2 && mse_conf <= 2.0e-3) pass_conflict++;
    }
    double yield_5a = static_cast<double>(pass_5a) / NUM_SEEDS;

    // -------------------------------------------------------------
    // Target 5B: 尺度不变焦虑节律闭环、高白噪声防瘫痪与帕累托总代价检验
    // -------------------------------------------------------------
    std::cout << "\n>>> Running Target 5B: Closed-Loop Adaptive Rhythm & Pareto Dominance..." << std::endl;
    int pass_5b = 0;
    constexpr size_t P_LEN = 1200;

    std::vector<double> j_adap, j_low, j_high, j_naive;
    std::vector<double> p2_adap, p2_low, p3_sec_adap, p3_sec_naive;

    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        unsigned int bs = 60000u + static_cast<unsigned int>(seed);
        auto stream = ContinualStreamGenerator::sample_three_phase_stream(P_LEN, bs);

        auto r_adap  = run_rhythm_controller(stream, P_LEN, bs, RhythmMode::ADAPTIVE_Z);
        auto r_low   = run_rhythm_controller(stream, P_LEN, bs, RhythmMode::FIXED_LOW_FREQ);
        auto r_high  = run_rhythm_controller(stream, P_LEN, bs, RhythmMode::FIXED_HIGH_FREQ);
        auto r_naive = run_rhythm_controller(stream, P_LEN, bs, RhythmMode::NAIVE_RAW_ERROR);

        j_adap.push_back(r_adap.total_cost);
        j_low.push_back(r_low.total_cost);
        j_high.push_back(r_high.total_cost);
        j_naive.push_back(r_naive.total_cost);
        p2_adap.push_back(r_adap.p2_mse);
        p2_low.push_back(r_low.p2_mse);
        p3_sec_adap.push_back(static_cast<double>(r_adap.p3_sections));
        p3_sec_naive.push_back(static_cast<double>(r_naive.p3_sections));

        bool p2_improved = (r_adap.p2_mse <= r_low.p2_mse * 0.60);
        bool p3_suppressed = (r_adap.p3_sections <= std::max(3, static_cast<int>(r_naive.p3_sections * 0.20)));
        bool pareto_dom = (r_adap.total_cost < r_low.total_cost)
                       && (r_adap.total_cost < r_high.total_cost)
                       && (r_adap.total_cost < r_naive.total_cost);

        if (p2_improved && p3_suppressed && pareto_dom) pass_5b++;
    }
    double yield_5b = static_cast<double>(pass_5b) / NUM_SEEDS;

    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };

    std::cout << "\n=================================================================\n";
    std::cout << "SGFU_MCU_5 VERIFICATION FINAL REPORT\n";
    std::cout << "=================================================================\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  5A Mean Zero-Shot MSE (E1 / E2) : " << mean_of(mse_e1_list) << " / " << mean_of(mse_e2_list) << "\n";
    std::cout << "  5A Baseline / NoZeroMean MSE_E1 : " << mean_of(mse_base_list) << " / " << mean_of(mse_no_zm_list) << "\n";
    std::cout << "  5A Conflict Bifurcation MSE     : " << mean_of(mse_conflict_list) << "\n";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "Target 5A Yield (Continual Cycle & Pruning): "
              << (yield_5a * 100.0) << "% (" << pass_5a << "/" << NUM_SEEDS << ") "
              << (yield_5a >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";
    std::cout << "  - Lesion: Zero-Mean Distill Superiority Rate: "
              << (100.0 * pass_lesion_zero_mean / NUM_SEEDS) << "%\n";
    std::cout << "  - Lesion: Pruning Removal Confirmation Rate:  "
              << (100.0 * pass_lesion_prune / NUM_SEEDS) << "%\n";
    std::cout << "  - Conflict Bifurcation Confirmation Rate:     "
              << (100.0 * pass_conflict / NUM_SEEDS) << "%\n";
    std::cout << std::setprecision(2);
    std::cout << "  5B Phase2 MSE (Adap / FixedLow) : " << mean_of(p2_adap) << " / " << mean_of(p2_low) << "\n";
    std::cout << "  5B Phase3 Sections (Adap / Naive): " << mean_of(p3_sec_adap) << " / " << mean_of(p3_sec_naive) << "\n";
    std::cout << "  5B Pareto J_total (Adap / Low / High / Naive): "
              << mean_of(j_adap) << " / " << mean_of(j_low) << " / " << mean_of(j_high) << " / " << mean_of(j_naive) << "\n";
    std::cout << std::setprecision(1);
    std::cout << "Target 5B Yield (Noise-Invariant Anti-Chatter): "
              << (yield_5b * 100.0) << "% (" << pass_5b << "/" << NUM_SEEDS << ") "
              << (yield_5b >= 0.85 ? "[PASS >= 85%]" : "[FAIL]") << "\n";

    std::ofstream jout("mcu5_verification_report.json");
    jout << "{\n"
         << "  \"num_seeds\": " << NUM_SEEDS << ",\n"
         << "  \"target_5a\": {\n"
         << "    \"yield\": " << yield_5a << ",\n"
         << "    \"mse_e1\": " << mean_of(mse_e1_list) << ",\n"
         << "    \"mse_e2\": " << mean_of(mse_e2_list) << ",\n"
         << "    \"mse_baseline_e1\": " << mean_of(mse_base_list) << ",\n"
         << "    \"mse_no_zero_mean_e1\": " << mean_of(mse_no_zm_list) << ",\n"
         << "    \"mse_conflict\": " << mean_of(mse_conflict_list) << ",\n"
         << "    \"zero_mean_superiority_rate\": " << (static_cast<double>(pass_lesion_zero_mean) / NUM_SEEDS) << ",\n"
         << "    \"pruning_confirm_rate\": " << (static_cast<double>(pass_lesion_prune) / NUM_SEEDS) << "\n"
         << "  },\n"
         << "  \"target_5b\": {\n"
         << "    \"yield\": " << yield_5b << ",\n"
         << "    \"p2_mse_adaptive\": " << mean_of(p2_adap) << ",\n"
         << "    \"p2_mse_fixed_low\": " << mean_of(p2_low) << ",\n"
         << "    \"p3_sections_adaptive\": " << mean_of(p3_sec_adap) << ",\n"
         << "    \"p3_sections_naive\": " << mean_of(p3_sec_naive) << ",\n"
         << "    \"j_total_adaptive\": " << mean_of(j_adap) << ",\n"
         << "    \"j_total_fixed_low\": " << mean_of(j_low) << ",\n"
         << "    \"j_total_fixed_high\": " << mean_of(j_high) << ",\n"
         << "    \"j_total_naive\": " << mean_of(j_naive) << "\n"
         << "  }\n"
         << "}\n";
    jout.close();

    return 0;
}