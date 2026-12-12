#pragma once
#include "../math/DCBMath.h"
#include <vector>
#include <array>
#include <random>
#include <cmath>

enum class EnvId {
    ENV_A_FORWARD = 0,      // 槽位[0,1], K=[[0,+0.1],[0,0]], b=[0, -0.05]
    ENV_B_PERMUTE_SHIFT,    // 槽位[4,5], K=[[0,+0.1],[0,0]], b=[0, -0.15]
    ENV_C_REVERSED_CONFLICT,// 槽位[0,1], K=[[0,-0.1],[0,0]], b=[0, +0.05]
    ENV_D1_NONLINEAR,       // 槽位[0,1], K + 非线性阻力, b=[0, -0.05]
    ENV_D2_NONLINEAR_SHIFT  // 槽位[4,5], K + 相同非线性阻力, b=[0, -0.15]
};

struct KinSample {
    std::array<double, 8> x_global{}; // 8维全局输入（含6维无关干扰噪声槽位）
    MCU3Math::Vec2 s_local{};         // 经规范投影 psi_e 后的2维物理状态
    MCU3Math::Vec2 ds_target{};       // 真实残差位移 s_{t+1} - s_t
};

struct KinDataset {
    EnvId env;
    std::vector<KinSample> samples;
};

class KinematicsEnvGenerator {
public:
    static constexpr MCU3Math::Mat2 K_FORWARD = {{ {{ 0.0,  0.1 }}, {{ 0.0, 0.0 }} }};
    static constexpr MCU3Math::Mat2 K_REVERSE = {{ {{ 0.0, -0.1 }}, {{ 0.0, 0.0 }} }};

    static int active_slot_offset(EnvId env) {
        if (env == EnvId::ENV_B_PERMUTE_SHIFT || env == EnvId::ENV_D2_NONLINEAR_SHIFT) {
            return 4;
        }
        return 0;
    }

    static MCU3Math::Vec2 canonical_project(EnvId env, const std::array<double, 8>& xg) {
        int off = active_slot_offset(env);
        return { xg[off], xg[off + 1] };
    }

    static KinDataset sample(EnvId env, size_t n_samples, unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u_dist(-1.0, 1.0);
        std::normal_distribution<double> distractor_dist(0.0, 0.3);

        KinDataset ds;
        ds.env = env;
        ds.samples.resize(n_samples);

        int off = active_slot_offset(env);
        for (size_t i = 0; i < n_samples; ++i) {
            std::array<double, 8> xg{};
            for (int d = 0; d < 8; ++d) xg[d] = distractor_dist(rng);

            double p = u_dist(rng);
            double v = u_dist(rng);
            xg[off] = p;
            xg[off + 1] = v;

            MCU3Math::Vec2 s_loc = { p, v };
            MCU3Math::Vec2 ds_tgt{};

            switch (env) {
                case EnvId::ENV_A_FORWARD:
                    ds_tgt = { 0.1 * v, -0.05 };
                    break;
                case EnvId::ENV_B_PERMUTE_SHIFT:
                    ds_tgt = { 0.1 * v, -0.15 };
                    break;
                case EnvId::ENV_C_REVERSED_CONFLICT:
                    ds_tgt = { -0.1 * v, 0.05 };
                    break;
                case EnvId::ENV_D1_NONLINEAR:
                    ds_tgt = { 0.1 * v, -0.05 + 0.4 * std::tanh(1.8 * p - 1.2 * v) };
                    break;
                case EnvId::ENV_D2_NONLINEAR_SHIFT:
                    ds_tgt = { 0.1 * v, -0.15 + 0.4 * std::tanh(1.8 * p - 1.2 * v) };
                    break;
            }
            ds.samples[i] = { xg, s_loc, ds_tgt };
        }
        return ds;
    }
};