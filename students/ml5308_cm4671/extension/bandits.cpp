#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr int arms = 7, features = 94, active = 12, models = 15;
constexpr double action_gamma = .005, model_gamma = .1;
using Context = std::array<std::uint8_t, active>;
using Random = std::mt19937_64;

struct Row {
    Context x;
    std::uint8_t label, padding;
};
static_assert(sizeof(Row) == 14);

double uniform(Random& rng) {
    return std::generate_canonical<double, 53>(rng);
}

double sigmoid(double x) {
    if (x >= 0) return 1 / (1 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1 + e);
}

struct Network {
    int width;
    bool residual = false;
    double rate;
    std::vector<double> input, output;
    std::array<double, 100> hidden{};

    Network(int width, double rate, Random& rng)
        : width(width), rate(rate), input(features * width), output(width) {
        for (double& w : input) w = uniform(rng) - .5;
        for (double& w : output) w = uniform(rng) - .5;
    }

    double predict(const Context& x) {
        std::fill_n(hidden.begin(), width, 0.);
        for (int j : x) {
            const double* weights = &input[j * width];
            for (int h = 0; h < width; ++h) hidden[h] += weights[h];
        }
        double preactivation = 0;
        for (int h = 0; h < width; ++h) {
            hidden[h] = sigmoid(hidden[h]);
            preactivation += hidden[h] * output[h];
        }
        return residual ? std::tanh(preactivation) : sigmoid(preactivation);
    }

    void update(const Context& x, double reward, double propensity) {
        const double p = predict(x);
        const double gradient = residual ? 1 - p * p : p * (1 - p);
        const double delta = (reward - p) * gradient * rate / propensity;
        std::array<double, 100> hidden_step;
        for (int h = 0; h < width; ++h) {
            const double activation = hidden[h];
            hidden_step[h] = delta * output[h] * activation * (1 - activation);
            output[h] += delta * activation;
        }
        for (int j : x) {
            double* weights = &input[j * width];
            for (int h = 0; h < width; ++h) weights[h] += hidden_step[h];
        }
    }
};

struct Exp3 {
    std::array<double, models> log_weights{}, probabilities{};
    std::pair<int, double> choose(Random& rng) {
        const double largest = *std::max_element(log_weights.begin(), log_weights.end());
        double sum = 0;
        for (int i = 0; i < models; ++i) {
            probabilities[i] = std::exp(log_weights[i] - largest);
            sum += probabilities[i];
        }
        double draw = uniform(rng);
        for (int i = 0; i < models; ++i) {
            const double p = (1 - model_gamma) * probabilities[i] / sum + model_gamma / models;
            draw -= p;
            if (draw < 0 || i == models - 1) return {i, p};
        }
        throw std::logic_error("EXP3 sampling");
    }

    void reward(int model, double p, int success) {
        log_weights[model] += model_gamma * success / (models * p);
    }
};

struct Selection {
    int action;
    double probability;
};

Selection epsilon_greedy(int best, double epsilon, Random& rng) {
    const double draw = uniform(rng);
    const int action = draw < epsilon ? static_cast<int>(draw / epsilon * arms) : best;
    return {action, epsilon / arms + (action == best ? 1 - epsilon : 0)};
}

struct NeuralBandit {
    int variant;
    bool shared_feedback;
    std::array<std::vector<Network>, arms> networks;
    std::array<Exp3, arms> selectors{};
    std::array<std::pair<int, double>, arms> proposals{};

    NeuralBandit(int variant, Random& rng, bool shared_feedback = false)
        : variant(variant), shared_feedback(shared_feedback) {
        for (auto& group : networks) {
            if (variant == 1) {
                group.emplace_back(25, .01, rng);
            } else {
                for (int width : {1, 5, 25, 50, 100})
                    for (double rate : {.01, .1, 1.})
                        group.emplace_back(width, rate, rng);
            }
        }
    }

    Selection choose(const Context& x, Random& rng) {
        if (variant == 2) proposals[0] = selectors[0].choose(rng);
        std::array<double, arms> scores;
        for (int a = 0; a < arms; ++a) {
            if (variant == 3) proposals[a] = selectors[a].choose(rng);
            const int candidate = proposals[variant == 3 ? a : 0].first;
            scores[a] = networks[a][candidate].predict(x);
        }
        return epsilon_greedy(std::max_element(scores.begin(), scores.end()) - scores.begin(), action_gamma, rng);
    }

    void learn(const Context& x, Selection selected, int success) {
        for (auto& network : networks[selected.action])
            network.update(x, success, selected.probability);
        if (shared_feedback) {
            // Treat the played action's reward as the committee's common payoff.
            for (int a = 0; a < arms; ++a) {
                const auto [candidate, probability] = proposals[a];
                selectors[a].reward(candidate, probability, success);
            }
        } else if (variant > 1) {
            // Unplayed actions contribute zero to the EXP3 exponent.
            const int slot = variant == 3 ? selected.action : 0;
            const auto [candidate, probability] = proposals[slot];
            selectors[slot].reward(candidate, probability, success);
        }
    }
};

// The four comparisons use the same NB2 committee and EXP3 selector.
using Scores = std::array<float, arms>;

struct ExtendedNB2 {
    NeuralBandit nb2;
    bool use_prior, use_ucb;
    double bonus_scale;
    std::array<int, arms> counts{};

    ExtendedNB2(Random& rng, bool prior, bool ucb, double scale)
        : nb2(2, rng), use_prior(prior), use_ucb(ucb), bonus_scale(scale) {
        if (use_prior) {
            for (auto& group : nb2.networks)
                for (auto& network : group) {
                    network.residual = true;
                    std::fill(network.output.begin(), network.output.end(), 0.);
                }
        }
    }

    Selection choose(const Context& x, const Scores& prior, int t, Random& rng) {
        nb2.proposals[0] = nb2.selectors[0].choose(rng);
        const int member = nb2.proposals[0].first;
        std::array<double, arms> scores{};
        for (int a = 0; a < arms; ++a) {
            scores[a] = nb2.networks[a][member].predict(x);
            if (use_prior) scores[a] += prior[a];
            if (use_ucb) scores[a] += bonus_scale * std::sqrt(std::log(2. + t) / (1. + counts[a]));
        }
        const int best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        if (use_ucb) return {best, 1.};
        return epsilon_greedy(best, action_gamma, rng);
    }

    void learn(const Context& x, const Scores& prior, Selection choice, int reward) {
        const double target = reward - (use_prior ? prior[choice.action] : 0.);
        for (auto& network : nb2.networks[choice.action])
            network.update(x, target, choice.probability);
        const auto [member, probability] = nb2.proposals[0];
        nb2.selectors[0].reward(member, probability, reward);
        ++counts[choice.action];
    }
};

int main(int argc, char** argv) try {
    if (argc != 9 && argc != 10) throw std::runtime_error("usage: bandits DATA PRIORS POLICY SEED ROUNDS START UCB_C OUTPUT [DRIFT_INTERVAL]");
    const std::string method = argv[3];
    const auto seed = std::stoull(argv[4]);
    const int rounds = std::stoi(argv[5]);
    const auto start = std::stoull(argv[6]);
    const double scale = std::stod(argv[7]);
    const int interval = argc == 10 ? std::stoi(argv[9]) : 0;
    if (interval < 0) throw std::runtime_error("negative drift interval");
    if (rounds < 1 || !std::isfinite(scale) || scale < 0)
        throw std::runtime_error("invalid rounds or UCB coefficient");
    const bool frozen = method == "LLM-only";
    const bool prior = frozen || method == "LLM-NB2" || method == "LLM-NB2-UCB";
    const bool ucb = method == "NB2-UCB" || method == "LLM-NB2-UCB";
    if (!prior && !ucb && method != "NB2") throw std::runtime_error("unknown method");
    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    if (bytes <= 0 || bytes % sizeof(Row)) throw std::runtime_error("invalid dataset");
    std::vector<Row> data(bytes / sizeof(Row));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(data.data()), bytes) || start >= data.size())
        throw std::runtime_error("dataset read failed or start out of range");
    std::ifstream scores;
    if (prior) {
        scores.open(argv[2], std::ios::binary);
        if (!scores) throw std::runtime_error("cannot open Qwen cache");
        static_assert(sizeof(float) == 4);
    }
    Random initial(seed ^ 0x51d7348dULL), rng(seed ^ 0x9ef0d12bULL);
    ExtendedNB2 policy(initial, prior && !frozen, ucb, scale);
    const std::string path = argv[8];
    std::ofstream output(path + ".tmp");
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output << "round,row_id,action,reward,cumulative_reward,drift_phase,rewarded_action\n";
    std::size_t position = start;
    int total = 0;
    for (int t = 0; t < rounds; ++t) {
        const Row& row = data[position];
        if (row.label >= arms || std::any_of(row.x.begin(), row.x.end(),
                                              [](int x) { return x >= features; }))
            throw std::runtime_error("invalid encoded row");
        Scores p{};
        if (prior && (!scores.read(reinterpret_cast<char*>(p.data()), sizeof(p))
            || std::any_of(p.begin(), p.end(), [](float v) { return !std::isfinite(v) || v < 0 || v > 1; })))
            throw std::runtime_error("missing or invalid Qwen scores");
        auto choice = frozen ? Selection{int(std::max_element(p.begin(), p.end()) - p.begin()), 1.}
                             : policy.choose(row.x, p, t, rng);
        const int phase = interval ? t / interval : 0;
        const int rewarded_action = (row.label + phase % arms) % arms;
        const int reward = choice.action == rewarded_action;
        if (!frozen) policy.learn(row.x, p, choice, reward);
        total += reward;
        output << t + 1 << ',' << position << ',' << choice.action + 1 << ',' << reward << ',' << total << ',' << phase << ',' << rewarded_action + 1 << '\n';
        if (++position == data.size()) position = 0;
    }
    output.close();
    std::filesystem::rename(path + ".tmp", path);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
