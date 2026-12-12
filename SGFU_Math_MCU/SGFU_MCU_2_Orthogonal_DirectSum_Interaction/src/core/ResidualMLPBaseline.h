#pragma once
#include "../env/CoupledTargets.h"
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

class CoupledResidualMLP {
public:
    CoupledResidualMLP(int hidden_dim = 12, int num_hidden_layers = 2, unsigned int seed = 42)
        : h_dim_(hidden_dim), L_(num_hidden_layers) {
        std::mt19937 rng(seed);
        W_.resize(L_ + 1);
        b_.resize(L_ + 1);
        mW_.resize(L_ + 1);
        vW_.resize(L_ + 1);
        mb_.resize(L_ + 1);
        vb_.resize(L_ + 1);

        for (int l = 0; l <= L_; ++l) {
            int r = (l == L_) ? 1 : h_dim_;
            int c = (l == 0) ? 4 : h_dim_;
            double std_dev = std::sqrt(2.0 / static_cast<double>(c));
            std::normal_distribution<double> dist(0.0, std_dev);
            W_[l].resize(r * c);
            b_[l].assign(r, 0.0);
            mW_[l].assign(r * c, 0.0);
            vW_[l].assign(r * c, 0.0);
            mb_[l].assign(r, 0.0);
            vb_[l].assign(r, 0.0);
            for (auto& w : W_[l]) w = dist(rng);
        }
    }

    int total_params() const {
        int p = 0;
        for (size_t l = 0; l < W_.size(); ++l) {
            p += static_cast<int>(W_[l].size() + b_[l].size());
        }
        return p;
    }

    double predict_one(const std::array<double, 2>& x1, const std::array<double, 2>& x2) const {
        std::vector<double> curr = { x1[0], x1[1], x2[0], x2[1] };
        for (int l = 0; l <= L_; ++l) {
            int r = static_cast<int>(b_[l].size());
            int c = static_cast<int>(curr.size());
            std::vector<double> next(r, 0.0);
            for (int i = 0; i < r; ++i) {
                double s = b_[l][i];
                for (int j = 0; j < c; ++j) s += W_[l][i * c + j] * curr[j];
                next[i] = (l == L_) ? s : std::tanh(s);
            }
            if (l > 0 && l < L_ && r == c) {
                for (int i = 0; i < r; ++i) next[i] += curr[i];
            }
            curr = std::move(next);
        }
        return curr[0];
    }

    std::vector<double> predict_batch(const CoupledDataset& ds) const {
        std::vector<double> out(ds.samples.size());
        for (size_t i = 0; i < ds.samples.size(); ++i) {
            out[i] = predict_one(ds.samples[i].x1, ds.samples[i].x2);
        }
        return out;
    }

    void train(const CoupledDataset& ds, int epochs = 1500, double lr_init = 0.02) {
        size_t N = ds.samples.size();
        double inv_N = 1.0 / static_cast<double>(N);
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

        std::vector<std::vector<double>> gW(L_ + 1), gb(L_ + 1);
        std::vector<std::vector<double>> acts(L_ + 2), nonlin_acts(L_ + 1);
        acts[0].resize(4);
        for (int l = 0; l <= L_; ++l) {
            int r = static_cast<int>(b_[l].size());
            gW[l].resize(W_[l].size());
            gb[l].resize(b_[l].size());
            acts[l + 1].resize(r);
            nonlin_acts[l].resize(r);
        }
        std::vector<double> grad_act(h_dim_, 0.0), grad_z(h_dim_, 0.0), prev_grad_act(std::max(4, h_dim_), 0.0);

        constexpr double pi = 3.14159265358979323846;
        constexpr double lr_min = 1e-4;
        for (int ep = 1; ep <= epochs; ++ep) {
            double progress = static_cast<double>(ep) / static_cast<double>(epochs);
            double lr = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + std::cos(pi * progress));

            for (int l = 0; l <= L_; ++l) {
                std::fill(gW[l].begin(), gW[l].end(), 0.0);
                std::fill(gb[l].begin(), gb[l].end(), 0.0);
            }

            for (size_t idx = 0; idx < N; ++idx) {
                acts[0][0] = ds.samples[idx].x1[0];
                acts[0][1] = ds.samples[idx].x1[1];
                acts[0][2] = ds.samples[idx].x2[0];
                acts[0][3] = ds.samples[idx].x2[1];

                for (int l = 0; l <= L_; ++l) {
                    int r = static_cast<int>(b_[l].size());
                    int c = static_cast<int>(acts[l].size());
                    for (int i = 0; i < r; ++i) {
                        double s = b_[l][i];
                        for (int j = 0; j < c; ++j) s += W_[l][i * c + j] * acts[l][j];
                        double val = (l == L_) ? s : std::tanh(s);
                        nonlin_acts[l][i] = val;
                        acts[l + 1][i] = val;
                    }
                    if (l > 0 && l < L_ && r == c) {
                        for (int i = 0; i < r; ++i) acts[l + 1][i] += acts[l][i];
                    }
                }

                grad_act[0] = acts[L_ + 1][0] - ds.samples[idx].y;

                for (int l = L_; l >= 0; --l) {
                    int r = static_cast<int>(b_[l].size());
                    int c = static_cast<int>(acts[l].size());
                    for (int i = 0; i < r; ++i) {
                        if (l == L_) {
                            grad_z[i] = grad_act[i];
                        } else {
                            double h = nonlin_acts[l][i];
                            grad_z[i] = grad_act[i] * (1.0 - h * h);
                        }
                    }

                    for (int j = 0; j < c; ++j) prev_grad_act[j] = 0.0;
                    for (int i = 0; i < r; ++i) {
                        double dz = grad_z[i];
                        gb[l][i] += dz;
                        for (int j = 0; j < c; ++j) {
                            gW[l][i * c + j] += dz * acts[l][j];
                            prev_grad_act[j] += dz * W_[l][i * c + j];
                        }
                    }
                    if (l > 0 && l < L_ && r == c) {
                        for (int j = 0; j < c; ++j) prev_grad_act[j] += grad_act[j];
                    }
                    for (int j = 0; j < c; ++j) grad_act[j] = prev_grad_act[j];
                }
            }

            for (int l = 0; l <= L_; ++l) {
                for (size_t i = 0; i < b_[l].size(); ++i) {
                    double g = gb[l][i] * inv_N;
                    mb_[l][i] = beta1 * mb_[l][i] + (1.0 - beta1) * g;
                    vb_[l][i] = beta2 * vb_[l][i] + (1.0 - beta2) * g * g;
                    double mh = mb_[l][i] / (1.0 - std::pow(beta1, ep));
                    double vh = vb_[l][i] / (1.0 - std::pow(beta2, ep));
                    b_[l][i] -= lr * mh / (std::sqrt(vh) + eps);
                }
                for (size_t i = 0; i < W_[l].size(); ++i) {
                    double g = gW[l][i] * inv_N;
                    mW_[l][i] = beta1 * mW_[l][i] + (1.0 - beta1) * g;
                    vW_[l][i] = beta2 * vW_[l][i] + (1.0 - beta2) * g * g;
                    double mh = mW_[l][i] / (1.0 - std::pow(beta1, ep));
                    double vh = vW_[l][i] / (1.0 - std::pow(beta2, ep));
                    W_[l][i] -= lr * mh / (std::sqrt(vh) + eps);
                }
            }
        }
    }

private:
    int h_dim_, L_;
    std::vector<std::vector<double>> W_, b_, mW_, vW_, mb_, vb_;
};