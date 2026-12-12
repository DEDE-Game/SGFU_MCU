#pragma once
#include <vector>
#include <random>
#include <cmath>

struct HSample {
    double x;
    double y;
};

struct HDataset {
    std::vector<HSample> samples;
};

enum class HierarchyPhase {
    SUB1_7A = 0,     // [0.2, 1.0]: 2*tanh(1.5x) + 0.8*sin(5x)
    MOTHER_7A,       // [-1.0, 1.0]: 2*tanh(1.5x)
    SUB2_7A,         // [-1.0, -0.2]: 2*tanh(1.5x) - 0.6*cos(4x)
    CONFLICT_POS_7B, // [0.2, 1.0]: +2*tanh(1.5x)
    CONFLICT_NEG_7B  // [-1.0, 1.0]: -2*tanh(1.5x)
};

class HierarchyTargetGenerator {
public:
    static double true_mother(double x) {
        return 2.0 * std::tanh(1.5 * x);
    }

    static HDataset sample(HierarchyPhase phase, size_t n, unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> noise(0.0, 0.01);

        double lo = -1.0, hi = 1.0;
        if (phase == HierarchyPhase::SUB1_7A || phase == HierarchyPhase::CONFLICT_POS_7B) {
            lo = 0.2; hi = 1.0;
        } else if (phase == HierarchyPhase::SUB2_7A) {
            lo = -1.0; hi = -0.2;
        }
        std::uniform_real_distribution<double> u_dist(lo, hi);

        HDataset ds;
        ds.samples.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double x = u_dist(rng);
            double y = 0.0;
            switch (phase) {
                case HierarchyPhase::SUB1_7A:
                    y = true_mother(x) + 0.8 * std::sin(5.0 * x);
                    break;
                case HierarchyPhase::MOTHER_7A:
                    y = true_mother(x);
                    break;
                case HierarchyPhase::SUB2_7A:
                    y = true_mother(x) - 0.6 * std::cos(4.0 * x);
                    break;
                case HierarchyPhase::CONFLICT_POS_7B:
                    y = true_mother(x);
                    break;
                case HierarchyPhase::CONFLICT_NEG_7B:
                    y = -true_mother(x);
                    break;
            }
            ds.samples[i] = { x, y + noise(rng) };
        }
        return ds;
    }
};