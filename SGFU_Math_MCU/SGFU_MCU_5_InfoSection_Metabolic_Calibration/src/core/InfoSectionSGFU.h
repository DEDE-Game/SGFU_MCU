#pragma once
#include "../math/InfoSectionMath.h"
#include "../env/ContinualStreamTargets.h"
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

struct SGFUBranchUnit {
    double w = 2.5;
    double b = 0.5;
    double alpha = 0.0;
    bool frozen = false;

    double eval(double x) const {
        return alpha * std::tanh(w * x + b);
    }
};

struct CoreSlot {
    static constexpr int K_CORE = 4;
    double w[K_CORE]{};
    double b[K_CORE]{};
    double alpha[K_CORE]{};
    double core_bias = 0.0;
    bool frozen = false;
    int stable_sections = 0;

    void init_random(std::mt19937& rng) {
        std::normal_distribution<double> wd(0.0, 1.5);
        std::uniform_real_distribution<double> bd(-0.5, 0.5);
        std::normal_distribution<double> ad(0.0, 0.3);
        core_bias = 0.0;
        frozen = false;
        stable_sections = 0;
        for (int i = 0; i < K_CORE; ++i) {
            w[i] = wd(rng);
            b[i] = bd(rng);
            alpha[i] = ad(rng);
        }
    }

    double eval(double x) const {
        double y = core_bias;
        for (int i = 0; i < K_CORE; ++i) {
            y += alpha[i] * std::tanh(w[i] * x + b[i]);
        }
        return y;
    }
};

class InfoSectionSGFU {
public:
    enum class LesionMode {
        NONE = 0,
        NO_ZERO_MEAN_DISTILL, // 损毁：未去均值，导致环境偏置侵蚀语义核心
        NO_PRUNING            // 损毁：关闭代谢剪枝
    };

    std::vector<CoreSlot> core_slots;
    int active_core_slot = 0;
    double current_env_bias = 0.0;

    // 显式环境特异偏置槽（公理 3：共享不变子空间 + 环境偏置槽隔离）
    double env_bias_slots[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };

    std::vector<SGFUBranchUnit> branches;
    std::vector<Sample> episodic_memory;
    size_t mem_capacity = 128;
    double metabolic_cost = 1.0e-3;
    int freeze_after_sections = 2;

    InfoSectionSGFU(unsigned int seed, LesionMode lesion = LesionMode::NONE)
        : lesion_(lesion), rng_(seed) {
        probe_pool_ = MCU5Math::OrthogonalProbePool::create_standard_pool();
        CoreSlot init_core;
        init_core.init_random(rng_);
        core_slots.push_back(init_core);
    }

    double predict_core(double x, int slot_idx = -1) const {
        int idx = (slot_idx >= 0 && slot_idx < static_cast<int>(core_slots.size())) ? slot_idx : active_core_slot;
        return core_slots[idx].eval(x);
    }

    double predict(double x) const {
        double y = predict_core(x) + current_env_bias;
        for (const auto& br : branches) y += br.eval(x);
        return y;
    }

    void record_memory(const Sample& s) {
        stream_seen_++;
        if (episodic_memory.size() < mem_capacity) {
            episodic_memory.push_back(s);
        } else {
            std::uniform_int_distribution<size_t> u(0, stream_seen_ - 1);
            size_t idx = u(rng_);
            if (idx < mem_capacity) episodic_memory[idx] = s;
        }
    }

    // 单步清醒期在线更新接口（用于 5B 连续时间流中的在线自适应）
    void wake_step(const Sample& s, double lr = 0.02) {
        record_memory(s);
        double p = predict(s.x);
        double err = p - s.y;

        current_env_bias -= lr * err;
        CoreSlot& c = core_slots[active_core_slot];
        if (!c.frozen) {
            for (int i = 0; i < CoreSlot::K_CORE; ++i) {
                double th = std::tanh(c.w[i] * s.x + c.b[i]);
                double dt = 1.0 - th * th;
                c.alpha[i] -= lr * err * th;
                c.w[i] -= lr * err * c.alpha[i] * dt * s.x;
                c.b[i] -= lr * err * c.alpha[i] * dt;
            }
        }

        for (auto& br : branches) {
            if (br.frozen) continue;
            double b_th = std::tanh(br.w * s.x + br.b);
            double b_dt = 1.0 - b_th * b_th;
            br.alpha -= lr * err * b_th;
            br.w -= lr * err * br.alpha * b_dt * s.x;
            br.b -= lr * err * br.alpha * b_dt;
        }
    }

    // 清醒期批量 Adam 平稳优化（含核心与可塑分支）
    void train_wake_phase(const ContinualDataset& ds, int task_idx, int epochs = 90, double lr = 0.03) {
        size_t N = ds.samples.size();
        if (N == 0) return;
        double inv_N = 1.0 / static_cast<double>(N);

        CoreSlot& c = core_slots[active_core_slot];
        MCU5Math::AdamScalar a_eb, a_cw[CoreSlot::K_CORE], a_cb[CoreSlot::K_CORE], a_ca[CoreSlot::K_CORE];
        std::vector<MCU5Math::AdamScalar> a_bw(branches.size()), a_bb(branches.size()), a_ba(branches.size());

        for (int ep = 1; ep <= epochs; ++ep) {
            double geb = 0.0;
            double gcw[CoreSlot::K_CORE]{}, gcb[CoreSlot::K_CORE]{}, gca[CoreSlot::K_CORE]{};
            std::vector<double> gbw(branches.size(), 0.0), gbb(branches.size(), 0.0), gba(branches.size(), 0.0);

            for (const auto& s : ds.samples) {
                if (ep == 1) record_memory(s);
                double p = predict(s.x);
                double err = p - s.y;
                geb += err;

                if (!c.frozen) {
                    for (int i = 0; i < CoreSlot::K_CORE; ++i) {
                        double th = std::tanh(c.w[i] * s.x + c.b[i]);
                        double dt = 1.0 - th * th;
                        gca[i] += err * th;
                        gcw[i] += err * c.alpha[i] * dt * s.x;
                        gcb[i] += err * c.alpha[i] * dt;
                    }
                }

                for (size_t j = 0; j < branches.size(); ++j) {
                    if (branches[j].frozen) continue;
                    double b_th = std::tanh(branches[j].w * s.x + branches[j].b);
                    double b_dt = 1.0 - b_th * b_th;
                    gba[j] += err * b_th;
                    gbw[j] += err * branches[j].alpha * b_dt * s.x;
                    gbb[j] += err * branches[j].alpha * b_dt;
                }
            }

            a_eb.step(current_env_bias, geb * inv_N, lr * 1.2, ep);
            if (!c.frozen) {
                for (int i = 0; i < CoreSlot::K_CORE; ++i) {
                    a_ca[i].step(c.alpha[i], gca[i] * inv_N, lr, ep);
                    a_cw[i].step(c.w[i], gcw[i] * inv_N, lr, ep);
                    a_cb[i].step(c.b[i], gcb[i] * inv_N, lr, ep);
                }
            }
            for (size_t j = 0; j < branches.size(); ++j) {
                if (branches[j].frozen) continue;
                a_ba[j].step(branches[j].alpha, gba[j] * inv_N, lr, ep);
                a_bw[j].step(branches[j].w, gbw[j] * inv_N, lr, ep);
                a_bb[j].step(branches[j].b, gbb[j] * inv_N, lr, ep);
            }
        }
        last_task_idx_ = task_idx;
        if (task_idx >= 0 && task_idx < 5) {
            env_bias_slots[task_idx] = current_env_bias;
        }
    }

    // 无任何特定函数泄题的样本拆分自主生长（D1搜索通用多尺度正交残差 -> D2无偏Z检验与代谢门槛）
    bool autonomous_grow_from_data(const std::vector<Sample>& samples, double z_thresh = 2.5, int refine_epochs = 60) {
        size_t N = samples.size();
        if (N < 30 || branches.size() >= 3) return false;
        size_t half = N / 2;

        std::vector<double> r1(half), x1(half);
        for (size_t i = 0; i < half; ++i) {
            r1[i] = samples[i].y - predict(samples[i].x);
            x1[i] = samples[i].x;
        }

        // 通用多尺度候选池（不针对特定目标硬编码）
        int best_k = 0;
        double best_corr = -1.0;
        for (size_t k = 0; k < probe_pool_.pool.size(); ++k) {
            double sum_rg = 0.0, sum_r2 = 0.0, sum_g2 = 0.0;
            for (size_t i = 0; i < half; ++i) {
                double g_val = probe_pool_.pool[k].eval(x1[i]);
                sum_rg += r1[i] * g_val;
                sum_r2 += r1[i] * r1[i];
                sum_g2 += g_val * g_val;
            }
            double rho = std::abs(sum_rg) / std::sqrt((sum_r2 + 1e-12) * (sum_g2 + 1e-12));
            if (rho > best_corr) {
                best_corr = rho;
                best_k = static_cast<int>(k);
            }
        }

        SGFUBranchUnit cand;
        cand.w = probe_pool_.pool[best_k].w;
        cand.b = probe_pool_.pool[best_k].b;
        cand.alpha = 0.0;

        // 在 D1 上微调候选分支以最大化残差拟合
        MCU5Math::AdamScalar aw, ab, aa;
        double inv_h = 1.0 / static_cast<double>(half);
        for (int ep = 1; ep <= 40; ++ep) {
            double gw = 0.0, gb = 0.0, ga = 0.0;
            for (size_t i = 0; i < half; ++i) {
                double th = std::tanh(cand.w * x1[i] + cand.b);
                double err = cand.alpha * th - r1[i];
                ga += err * th;
                double dt = 1.0 - th * th;
                gw += err * cand.alpha * dt * x1[i];
                gb += err * cand.alpha * dt;
            }
            aa.step(cand.alpha, ga * inv_h, 0.05, ep);
            aw.step(cand.w, gw * inv_h, 0.05, ep);
            ab.step(cand.b, gb * inv_h, 0.05, ep);
        }

        // 在独立留出集 D2 上检验 Z 分数与边际风险增益
        double sum_rg = 0.0, sum_r2 = 0.0, sum_g2 = 0.0;
        double mse_before = 0.0, mse_after = 0.0;
        size_t n2 = N - half;
        for (size_t i = half; i < N; ++i) {
            double r2 = samples[i].y - predict(samples[i].x);
            double th = std::tanh(cand.w * samples[i].x + cand.b);
            double g2 = cand.alpha * th;
            sum_rg += r2 * th;
            sum_r2 += r2 * r2;
            sum_g2 += th * th;
            mse_before += r2 * r2;
            mse_after += (r2 - g2) * (r2 - g2);
        }
        mse_before /= static_cast<double>(n2);
        mse_after /= static_cast<double>(n2);
        double rho_w2 = std::abs(sum_rg) / std::sqrt((sum_r2 + 1e-12) * (sum_g2 + 1e-12));
        double z_d2 = std::sqrt(static_cast<double>(n2)) * rho_w2;

        if (z_d2 > z_thresh && (mse_before - mse_after) >= metabolic_cost) {
            branches.push_back(cand);
            if (refine_epochs > 0) {
                ContinualDataset ds_tmp;
                ds_tmp.samples = samples;
                size_t new_idx = branches.size() - 1;
                MCU5Math::AdamScalar ra, rw, rb;
                double inv_n = 1.0 / static_cast<double>(N);
                for (int ep = 1; ep <= refine_epochs; ++ep) {
                    double ga = 0.0, gw = 0.0, gb = 0.0;
                    for (const auto& s : ds_tmp.samples) {
                        double p = predict(s.x);
                        double err = p - s.y;
                        double th = std::tanh(branches[new_idx].w * s.x + branches[new_idx].b);
                        double dt = 1.0 - th * th;
                        ga += err * th;
                        gw += err * branches[new_idx].alpha * dt * s.x;
                        gb += err * branches[new_idx].alpha * dt;
                    }
                    ra.step(branches[new_idx].alpha, ga * inv_n, 0.03, ep);
                    rw.step(branches[new_idx].w, gw * inv_n, 0.03, ep);
                    rb.step(branches[new_idx].b, gb * inv_n, 0.03, ep);
                }
            }
            return true;
        }
        return false;
    }

    // 信息节校准（Sleep Section）：算子 I（零偏 + 情景回放蒸馏 + 冲突分叉）、算子 II（代谢剪枝）、算子 III（定式冻结）
    void sleep_section(const ContinualDataset& cal_ds, bool allow_autonomous_grow = false) {
        if (allow_autonomous_grow && calculate_z_anxiety(cal_ds.samples) > 2.5) {
            autonomous_grow_from_data(cal_ds.samples, 2.5, 60);
        }

        auto grid = MCU5Math::make_probe_grid(64);
        std::vector<double> f_target(grid.size());
        for (size_t i = 0; i < grid.size(); ++i) {
            // 对含环境偏置的完整输出做蒸馏目标，验证零均值剥离偏置的必要性
            f_target[i] = predict(grid[i]);
        }

        std::vector<double> f_zero_mean = f_target;
        MCU5Math::zero_mean_normalize(f_zero_mean);

        if (lesion_ != LesionMode::NO_ZERO_MEAN_DISTILL) {
            f_target = f_zero_mean;
        }

        // 检查与现有核心槽位的余弦冲突（公理 3 & MCU-3 冲突分叉）
        std::vector<double> f_curr_core(grid.size());
        for (size_t i = 0; i < grid.size(); ++i) f_curr_core[i] = predict_core(grid[i]);
        std::vector<double> f_curr_zm = f_curr_core;
        MCU5Math::zero_mean_normalize(f_curr_zm);

        double cos_sim = MCU5Math::cosine_similarity(f_zero_mean, f_curr_zm);
        if (core_slots[active_core_slot].stable_sections >= 1 && cos_sim < 0.2) {
            // 若和所有已有核心槽位都冲突，则分叉新建核心槽位
            int match_slot = -1;
            for (size_t s = 0; s < core_slots.size(); ++s) {
                std::vector<double> fs(grid.size());
                for (size_t i = 0; i < grid.size(); ++i) fs[i] = predict_core(grid[i], static_cast<int>(s));
                MCU5Math::zero_mean_normalize(fs);
                if (MCU5Math::cosine_similarity(f_zero_mean, fs) >= 0.2) {
                    match_slot = static_cast<int>(s);
                    break;
                }
            }
            if (match_slot >= 0) {
                active_core_slot = match_slot;
            } else {
                CoreSlot new_slot;
                new_slot.init_random(rng_);
                core_slots.push_back(new_slot);
                active_core_slot = static_cast<int>(core_slots.size()) - 1;
            }
        }

        CoreSlot& c = core_slots[active_core_slot];
        if (!c.frozen) {
            double c_mean = 0.0;
            for (size_t i = 0; i < grid.size(); ++i) c_mean += c.eval(grid[i]);
            c_mean /= static_cast<double>(grid.size());

            // 算子 I：结合情景记忆锚点与零均值探针目标执行函数空间蒸馏
            std::vector<double> f_mem_prev(episodic_memory.size(), 0.0);
            for (size_t i = 0; i < episodic_memory.size(); ++i) {
                f_mem_prev[i] = c.eval(episodic_memory[i].x);
                if (lesion_ != LesionMode::NO_ZERO_MEAN_DISTILL) {
                    f_mem_prev[i] -= c_mean;
                }
            }

            if (lesion_ != LesionMode::NO_ZERO_MEAN_DISTILL) {
                // 将从核心剥离出的常数重心守恒回写当前环境偏置槽，保证总预测不发生漂移
                current_env_bias += c_mean;
                if (last_task_idx_ >= 0 && last_task_idx_ < 5) {
                    env_bias_slots[last_task_idx_] = current_env_bias;
                }
                c.core_bias = 0.0;
            }

            bool use_mem_anchor = (c.stable_sections >= 1 && !episodic_memory.empty());
            double eta_c = use_mem_anchor ? 0.45 : 1.0;
            int distill_iters = use_mem_anchor ? 120 : 260;

            MCU5Math::AdamScalar d_cb, d_cw[CoreSlot::K_CORE], d_cb_u[CoreSlot::K_CORE], d_ca[CoreSlot::K_CORE];
            for (int it = 1; it <= distill_iters; ++it) {
                double gcb = 0.0, gcw[CoreSlot::K_CORE]{}, gcb_u[CoreSlot::K_CORE]{}, gca[CoreSlot::K_CORE]{};
                double w_grid = eta_c / 64.0;

                for (size_t i = 0; i < grid.size(); ++i) {
                    double x = grid[i];
                    double pc = c.eval(x);
                    double err = w_grid * (pc - f_target[i]);
                    gcb += err;
                    for (int m = 0; m < CoreSlot::K_CORE; ++m) {
                        double th = std::tanh(c.w[m] * x + c.b[m]);
                        double dt = 1.0 - th * th;
                        gca[m] += err * th;
                        gcw[m] += err * c.alpha[m] * dt * x;
                        gcb_u[m] += err * c.alpha[m] * dt;
                    }
                }

                if (use_mem_anchor) {
                    double w_mem = (1.0 - eta_c) / static_cast<double>(episodic_memory.size());
                    for (size_t i = 0; i < episodic_memory.size(); ++i) {
                        double x = episodic_memory[i].x;
                        double pc = c.eval(x);
                        double err = w_mem * (pc - f_mem_prev[i]);
                        gcb += err;
                        for (int m = 0; m < CoreSlot::K_CORE; ++m) {
                            double th = std::tanh(c.w[m] * x + c.b[m]);
                            double dt = 1.0 - th * th;
                            gca[m] += err * th;
                            gcw[m] += err * c.alpha[m] * dt * x;
                            gcb_u[m] += err * c.alpha[m] * dt;
                        }
                    }
                }

                if (lesion_ == LesionMode::NO_ZERO_MEAN_DISTILL) {
                    d_cb.step(c.core_bias, gcb, 0.04, it);
                }
                for (int m = 0; m < CoreSlot::K_CORE; ++m) {
                    d_ca[m].step(c.alpha[m], gca[m], 0.04, it);
                    d_cw[m].step(c.w[m], gcw[m], 0.04, it);
                    d_cb_u[m].step(c.b[m], gcb_u[m], 0.04, it);
                }
            }

            if (lesion_ != LesionMode::NO_ZERO_MEAN_DISTILL) {
                double rem_mean = 0.0;
                for (size_t i = 0; i < grid.size(); ++i) rem_mean += c.eval(grid[i]);
                rem_mean /= static_cast<double>(grid.size());
                c.core_bias -= rem_mean;
            }

            c.stable_sections++;
            if (c.stable_sections >= freeze_after_sections) {
                c.frozen = true; // 算子 III：经历多轮跨任务检验后执行定式冻结
            }
        }

        // 算子 II：边际风险剪枝（代谢奥卡姆剃刀）
        if (lesion_ != LesionMode::NO_PRUNING && !branches.empty() && !cal_ds.samples.empty()) {
            std::vector<SGFUBranchUnit> survivors;
            double n = static_cast<double>(cal_ds.samples.size());

            for (size_t k = 0; k < branches.size(); ++k) {
                double mse_with = 0.0, mse_without = 0.0;
                for (const auto& s : cal_ds.samples) {
                    double p_with = predict(s.x);
                    double p_without = predict_core(s.x) + current_env_bias;
                    for (size_t j = 0; j < branches.size(); ++j) {
                        if (j != k) p_without += branches[j].eval(s.x);
                    }
                    mse_with += (p_with - s.y) * (p_with - s.y);
                    mse_without += (p_without - s.y) * (p_without - s.y);
                }
                mse_with /= n;
                mse_without /= n;

                double marginal_risk = mse_without - mse_with;
                if (marginal_risk >= metabolic_cost) {
                    survivors.push_back(branches[k]);
                }
            }
            branches = std::move(survivors);
        }
    }

    double calculate_z_anxiety(const std::vector<Sample>& window) const {
        if (window.size() < 20) return 0.0;
        std::vector<double> r(window.size()), x(window.size());
        for (size_t i = 0; i < window.size(); ++i) {
            r[i] = window[i].y - predict(window[i].x);
            x[i] = window[i].x;
        }
        return probe_pool_.evaluate_sample_split_z(r, x);
    }

private:
    LesionMode lesion_;
    std::mt19937 rng_;
    size_t stream_seen_ = 0;
    int last_task_idx_ = -1;
    MCU5Math::OrthogonalProbePool probe_pool_;
};