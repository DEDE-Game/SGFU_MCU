#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <string>

struct Sample {
    double x;
    double y;
};

struct ContinualDataset {
    std::vector<Sample> samples;
};

enum class EnvId { 
    E1_BASE,            // 核心物理规律 2.0 * tanh(1.5*x) + 偏置 0.50
    E2_DRIFT_BIAS,      // 相同物理规律 + 偏置漂移 -0.40
    E3_TEMP_PERTURB,    // 核心物理规律 + 偏置 0.50 + 瞬态高阶双曲微扰 1.0 * tanh(2.5*x + 0.5)
    E1_REVISIT,         // 恢复 E1（微扰消失）
    E_CONFLICT          // 冲突核：-2.0 * tanh(1.5*x) + 偏置 0.20
};

class ContinualStreamGenerator {
public:
    static double true_core_function(double x) {
        return 2.0 * std::tanh(1.5 * x);
    }

    // 靶场 5A：循环流样本构造（底噪 sigma = 0.02，方差 4e-4）
    static ContinualDataset sample_env(EnvId id, size_t n, unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::normal_distribution<double> noise(0.0, 0.02);

        ContinualDataset ds;
        ds.samples.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            double x = dist(rng);
            double y = 0.0;
            switch (id) {
                case EnvId::E1_BASE:
                    y = true_core_function(x) + 0.50;
                    break;
                case EnvId::E2_DRIFT_BIAS:
                    y = true_core_function(x) - 0.40;
                    break;
                case EnvId::E3_TEMP_PERTURB:
                    // 单分支可解析精确拟合的瞬态高阶微扰项
                    y = true_core_function(x) + 0.50 + 1.0 * std::tanh(2.5 * x + 0.5);
                    break;
                case EnvId::E1_REVISIT:
                    y = true_core_function(x) + 0.50;
                    break;
                case EnvId::E_CONFLICT:
                    y = -true_core_function(x) + 0.20;
                    break;
            }
            ds.samples.push_back({ x, y + noise(rng) });
        }
        return ds;
    }

    // 靶场 5B：连续三相流
    // Phase 1: 稳态低噪 (sigma=0.02)
    // Phase 2: 真实结构突变（增加物理项 1.2*tanh(3.0*x - 0.5)，sigma=0.02）
    // Phase 3: 规律恢复稳态 Phase 1，纯白噪声激增 10 倍 (sigma=0.20，方差大 100 倍)
    static ContinualDataset sample_three_phase_stream(size_t phase_len, unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::normal_distribution<double> n_low(0.0, 0.02);
        std::normal_distribution<double> n_high(0.0, 0.20);

        ContinualDataset ds;
        ds.samples.reserve(phase_len * 3);

        // Phase 1
        for (size_t i = 0; i < phase_len; ++i) {
            double x = dist(rng);
            double y = true_core_function(x) + n_low(rng);
            ds.samples.push_back({ x, y });
        }
        // Phase 2: 真实物理非线性漂移
        for (size_t i = 0; i < phase_len; ++i) {
            double x = dist(rng);
            double y = true_core_function(x) + 1.2 * std::tanh(3.0 * x - 0.5) + n_low(rng);
            ds.samples.push_back({ x, y });
        }
        // Phase 3: 物理规律回归，仅白噪声方差放大 100 倍
        for (size_t i = 0; i < phase_len; ++i) {
            double x = dist(rng);
            double y = true_core_function(x) + n_high(rng);
            ds.samples.push_back({ x, y });
        }
        return ds;
    }
};