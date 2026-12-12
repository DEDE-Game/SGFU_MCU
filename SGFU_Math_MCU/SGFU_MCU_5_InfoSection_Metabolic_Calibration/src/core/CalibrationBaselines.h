#pragma once
#include "InfoSectionSGFU.h"

// 对照组 1：纯在线更新基线（无信息节重整、无零偏蒸馏、无核心冻结，导致灾难性遗忘与核心漂移）
class PureOnlineBaselineNet {
public:
    static constexpr int K_UNITS = 4;
    double w[K_UNITS]{};
    double b[K_UNITS]{};
    double alpha[K_UNITS]{};
    double current_bias = 0.0;

    PureOnlineBaselineNet(unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> wd(0.0, 1.5);
        std::uniform_real_distribution<double> bd(-0.5, 0.5);
        std::normal_distribution<double> ad(0.0, 0.3);
        for (int i = 0; i < K_UNITS; ++i) {
            w[i] = wd(rng);
            b[i] = bd(rng);
            alpha[i] = ad(rng);
        }
    }

    double predict(double x) const {
        double y = current_bias;
        for (int i = 0; i < K_UNITS; ++i) {
            y += alpha[i] * std::tanh(w[i] * x + b[i]);
        }
        return y;
    }

    void wake_step(const Sample& s, double lr = 0.02) {
        double p = predict(s.x);
        double err = p - s.y;
        current_bias -= lr * err;
        for (int i = 0; i < K_UNITS; ++i) {
            double th = std::tanh(w[i] * s.x + b[i]);
            double dt = 1.0 - th * th;
            alpha[i] -= lr * err * th;
            w[i] -= lr * err * alpha[i] * dt * s.x;
            b[i] -= lr * err * alpha[i] * dt;
        }
    }

    void train_phase(const ContinualDataset& ds, int epochs = 90, double lr = 0.03) {
        size_t N = ds.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);
        MCU5Math::AdamScalar a_cb, a_w[K_UNITS], a_b[K_UNITS], a_a[K_UNITS];
        for (int ep = 1; ep <= epochs; ++ep) {
            double gcb = 0.0, gw[K_UNITS]{}, gb[K_UNITS]{}, ga[K_UNITS]{};
            for (const auto& s : ds.samples) {
                double p = predict(s.x);
                double err = p - s.y;
                gcb += err;
                for (int i = 0; i < K_UNITS; ++i) {
                    double th = std::tanh(w[i] * s.x + b[i]);
                    double dt = 1.0 - th * th;
                    ga[i] += err * th;
                    gw[i] += err * alpha[i] * dt * s.x;
                    gb[i] += err * alpha[i] * dt;
                }
            }
            a_cb.step(current_bias, gcb * inv_N, lr, ep);
            for (int i = 0; i < K_UNITS; ++i) {
                a_a[i].step(alpha[i], ga[i] * inv_N, lr, ep);
                a_w[i].step(w[i], gw[i] * inv_N, lr, ep);
                a_b[i].step(b[i], gb[i] * inv_N, lr, ep);
            }
        }
    }
};

// 对照组 2：基于原始残差均方误差（Raw MSE）的朴素焦虑检测器（容易在高噪声下引发睡眠瘫痪）
class NaiveRawErrorAnxietyDetector {
public:
    static double calculate_raw_anxiety(const std::vector<Sample>& window, const InfoSectionSGFU& model) {
        if (window.empty()) return 0.0;
        double sum_sq = 0.0;
        for (const auto& s : window) {
            double e = model.predict(s.x) - s.y;
            sum_sq += e * e;
        }
        return sum_sq / static_cast<double>(window.size());
    }
};