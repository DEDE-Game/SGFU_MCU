#pragma once
#include <vector>
#include <array>
#include <random>

struct TemporalEpisode {
    int length = 50;
    int t_cue = 0;
    std::vector<std::array<double, 2>> inputs; // [x_t, m_t]
    double target = 1.0;                       // x_{t_cue} in {-1, +1}
};

class DelayedCueEnv {
public:
    static std::vector<TemporalEpisode> sample_batch(
        size_t n_episodes,
        int min_T,
        int max_T,
        int max_cue_step,
        double noise_std,
        unsigned int seed)
    {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> len_dist(min_T, max_T);
        std::uniform_int_distribution<int> cue_dist(0, max_cue_step);
        std::normal_distribution<double> noise_dist(0.0, noise_std);

        std::vector<TemporalEpisode> batch(n_episodes);
        for (size_t i = 0; i < n_episodes; ++i) {
            TemporalEpisode ep;
            ep.length = len_dist(rng);
            ep.t_cue = std::min(cue_dist(rng), ep.length - 2);
            ep.target = (rng() % 2 == 0) ? 1.0 : -1.0;
            ep.inputs.resize(ep.length);

            for (int t = 0; t < ep.length; ++t) {
                if (t == ep.t_cue) {
                    ep.inputs[t] = { ep.target, 1.0 };
                } else {
                    ep.inputs[t] = { noise_dist(rng), 0.0 };
                }
            }
            batch[i] = std::move(ep);
        }
        return batch;
    }
};