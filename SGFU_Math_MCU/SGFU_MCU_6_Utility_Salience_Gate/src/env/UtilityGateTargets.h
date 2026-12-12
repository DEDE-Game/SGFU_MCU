#pragma once
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

struct UtilitySample {
    std::array<double, 2> x{};
    std::array<double, 2> y{};
};

struct UtilityEnvSpec {
    int rel_channel = 0; // 随机置换，防止硬编码下标作弊
    std::array<double, 2> true_alpha{ 1.0, 0.0 };

    double eval_utility_loss(const std::array<double, 2>& y_hat, const std::array<double, 2>& y_star) const {
        double d0 = y_hat[0] - y_star[0];
        double d1 = y_hat[1] - y_star[1];
        return true_alpha[0] * d0 * d0 + true_alpha[1] * d1 * d1;
    }
};

struct UtilityDataset {
    std::vector<UtilitySample> samples;
    UtilityEnvSpec env_spec;
};

class UtilityTargetGenerator {
public:
    static UtilityEnvSpec make_spec(int rel_channel, bool reversed_utility) {
        UtilityEnvSpec spec;
        spec.rel_channel = rel_channel;
        int tv_channel = 1 - rel_channel;
        if (!reversed_utility) {
            spec.true_alpha[rel_channel] = 1.0;
            spec.true_alpha[tv_channel] = 0.0;
        } else {
            spec.true_alpha[rel_channel] = 0.0;
            spec.true_alpha[tv_channel] = 1.0;
        }
        return spec;
    }

    static UtilityDataset sample(int rel_channel, bool reversed_utility, size_t n_samples, unsigned int seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u_dist(-1.0, 1.0);
        std::normal_distribution<double> n_dist(0.0, 0.01);

        UtilityDataset ds;
        ds.env_spec = make_spec(rel_channel, reversed_utility);
        ds.samples.resize(n_samples);

        int tv_channel = 1 - rel_channel;
        for (size_t i = 0; i < n_samples; ++i) {
            double xr = u_dist(rng);
            double xt = u_dist(rng);

            UtilitySample s;
            s.x[rel_channel] = xr;
            s.x[tv_channel] = xt;
            s.y[rel_channel] = 2.0 * xr + 1.5 * std::max(0.0, xr - 0.3) + n_dist(rng);
            s.y[tv_channel] = std::sin(3.5 * xt) + 0.5 * std::cos(5.5 * xt) + n_dist(rng);
            ds.samples[i] = s;
        }
        return ds;
    }
};