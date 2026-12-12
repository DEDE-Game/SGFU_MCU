#pragma once
#include "../math/TemporalMath.h"
#include <vector>
#include <random>

struct POMDPContext {
    double p0 = 0.5;
    double cost = 0.1;
};

struct POMDPEpisodeSeed {
    double p0;
    double cost;
    double theta;        // 隐藏真状态 in {-1, +1}
    double obs_passive;  // a=0 时的高斯纯噪声 N(0, 1)
    double obs_probe;    // a=1 时的有信息观测 theta + N(0, sigma_o^2)
};

class ActivePOMDPEnv {
public:
    static constexpr double SIGMA_O = 0.25;

    static POMDPEpisodeSeed sample_episode(std::mt19937& rng) {
        std::uniform_real_distribution<double> p_dist(0.5, 0.99);
        std::uniform_real_distribution<double> c_dist(0.02, 1.10);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> n01(0.0, 1.0);

        POMDPEpisodeSeed ep;
        ep.p0 = p_dist(rng);
        ep.cost = c_dist(rng);
        ep.theta = (u01(rng) < ep.p0) ? 1.0 : -1.0;
        ep.obs_passive = n01(rng);
        ep.obs_probe = ep.theta + SIGMA_O * n01(rng);
        return ep;
    }

    // 构造 20 x 20 = 400 点的规则测试网格，用于无偏评估策略边界匹配度与平均回报
    static std::vector<POMDPContext> build_eval_grid() {
        std::vector<POMDPContext> grid;
        grid.reserve(400);
        for (int ip = 0; ip < 20; ++ip) {
            double p0 = 0.505 + (0.985 - 0.505) * (static_cast<double>(ip) / 19.0);
            for (int ic = 0; ic < 20; ++ic) {
                double c = 0.03 + (1.08 - 0.03) * (static_cast<double>(ic) / 19.0);
                grid.push_back({ p0, c });
            }
        }
        return grid;
    }
};