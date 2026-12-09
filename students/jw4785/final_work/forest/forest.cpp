// Bounded Forest Covertype stream reproduction. Compile with C++17.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int K = 7, D = 94;
using Random = std::mt19937_64;
using Scores = std::array<double, K>;

double uniform(Random& rng) { return std::generate_canonical<double, 53>(rng); }

struct Context {
    std::array<uint8_t, D> active{};
    int size = 0;
};
struct Record { Context x; int label; };
struct Choice { int greedy; int arm; double p; };

Choice choose(const Scores& scores, double epsilon, Random& rng) {
    int greedy = std::max_element(scores.begin(), scores.end()) - scores.begin();
    int arm = uniform(rng) < epsilon ? std::uniform_int_distribution<int>(0, K - 1)(rng) : greedy;
    return {greedy, arm, epsilon / K + (greedy == arm ? 1.0 - epsilon : 0.0)};
}

double sigmoid(double value) {
    if (value >= 0) return 1.0 / (1.0 + std::exp(-value));
    double exponent = std::exp(value);
    return exponent / (1.0 + exponent);
}

struct Net {
    int width;
    double rate;
    std::vector<double> inputs, outputs, hidden, delta;
    double prediction = 0;

    Net(int h, double lr, Random& rng)
        : width(h), rate(lr), inputs(D * h), outputs(h), hidden(h), delta(h) {
        for (double& w : inputs) w = uniform(rng) - 0.5;
        for (double& w : outputs) w = uniform(rng) - 0.5;
    }
    double score(const Context& x) {
        std::fill(hidden.begin(), hidden.end(), 0.0);
        for (int j = 0; j < x.size; ++j) {
            const double* weights = &inputs[x.active[j] * width];
            for (int h = 0; h < width; ++h) hidden[h] += weights[h];
        }
        double sum = 0;
        for (int h = 0; h < width; ++h) {
            hidden[h] = sigmoid(hidden[h]);
            sum += hidden[h] * outputs[h];
        }
        prediction = sigmoid(sum);
        return prediction;
    }
    // score(x) must have been called for this same context and set of weights.
    void update(const Context& x, double reward, double propensity) {
        double step = (rate / propensity) * (reward - prediction) * prediction * (1.0 - prediction);
        for (int h = 0; h < width; ++h) {
            delta[h] = step * outputs[h] * hidden[h] * (1.0 - hidden[h]);
            outputs[h] += step * hidden[h];
        }
        for (int j = 0; j < x.size; ++j) {
            double* weights = &inputs[x.active[j] * width];
            for (int h = 0; h < width; ++h) weights[h] += delta[h];
        }
    }
};

struct Exp3 {
    double gamma;
    std::vector<double> log_weights, probabilities;
    explicit Exp3(int m, double g) : gamma(g), log_weights(m, 0), probabilities(m, 1.0 / m) {}
    void refresh() {
        double maximum = *std::max_element(log_weights.begin(), log_weights.end());
        double total = 0;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            probabilities[i] = std::exp(log_weights[i] - maximum);
            total += probabilities[i];
        }
        for (double& p : probabilities) p = (1.0 - gamma) * p / total + gamma / probabilities.size();
    }
    int sample(Random& rng) const {
        double u = uniform(rng);
        for (size_t i = 0; i < probabilities.size() - 1; ++i) {
            u -= probabilities[i];
            if (u < 0) return i;
        }
        return probabilities.size() - 1;
    }
    void observe(int model, double reward) {
        if (reward == 0) return;
        log_weights[model] += gamma * reward / (probabilities.size() * probabilities[model]);
        refresh();
    }
};

struct NeuralAgent {
    std::string method;
    double epsilon;
    std::vector<std::vector<Net>> models;
    std::vector<Exp3> selectors;
    std::array<int, K> selected{};
    NeuralAgent(std::string name, const std::vector<std::pair<int,double>>& configs,
                double eps, double gamma, Random& rng) : method(name), epsilon(eps) {
        for (const auto& config : configs) {
            models.emplace_back();
            for (int a = 0; a < K; ++a) models.back().emplace_back(config.first, config.second, rng);
        }
        int n_selectors = method == "NB3" ? K : (method == "NB2" ? 1 : 0);
        for (int s = 0; s < n_selectors; ++s) selectors.emplace_back(configs.size(), gamma);
    }
    Choice act(const Context& x, Random& rng) {
        if (method == "NB2") selected.fill(selectors[0].sample(rng));
        if (method == "NB3") {
            for (int a = 0; a < K; ++a) selected[a] = selectors[a].sample(rng);
        }
        Scores scores{};
        for (int a = 0; a < K; ++a) scores[a] = models[selected[a]][a].score(x);
        return choose(scores, epsilon, rng);
    }
    void observe(const Context& x, const Choice& choice, int reward) {
        int a = choice.arm;
        for (size_t m = 0; m < models.size(); ++m) {
            if (static_cast<int>(m) != selected[a]) models[m][a].score(x);
            models[m][a].update(x, reward, choice.p);
        }
        for (size_t s = 0; s < selectors.size(); ++s) selectors[s].observe(selected[s], reward);
    }
};

struct Banditron {
    double epsilon;
    std::array<std::array<double, D>, K> weights{};
    Choice act(const Context& x, Random& rng) {
        Scores scores{};
        for (int a = 0; a < K; ++a) {
            for (int j = 0; j < x.size; ++j) scores[a] += weights[a][x.active[j]];
        }
        return choose(scores, epsilon, rng);
    }
    void observe(const Context& x, const Choice& choice, int reward) {
        for (int j = 0; j < x.size; ++j) {
            auto feature = x.active[j];
            weights[choice.greedy][feature] -= 1;
            weights[choice.arm][feature] += reward / choice.p;
        }
    }
};

std::vector<Record> load_stream(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open stream");
    std::vector<Record> data;
    while (file.peek() != std::char_traits<char>::eof()) {
        int label = file.get(), n = file.get();
        if (label < 0 || label >= K || n < 0 || n > D) throw std::runtime_error("Invalid cached row");
        Record row{};
        row.label = label;
        row.x.size = n;
        file.read(reinterpret_cast<char*>(row.x.active.data()), n);
        if (!file || std::any_of(row.x.active.begin(), row.x.active.begin() + n,
                                 [](uint8_t i) { return i >= D; })) throw std::runtime_error("Invalid features");
        data.push_back(row);
    }
    if (data.empty()) throw std::runtime_error("Empty stream");
    return data;
}

template<typename Agent>
void run(Agent& agent, const std::vector<Record>& data, int start, int rounds, int interval,
         int window, bool cyclic, Random& rng) {
    int hits = 0;
    std::cout << "end_round,hits,rows\n";
    for (int t = 0; t < rounds; ++t) {
        const Record& row = data[(start + t) % data.size()];
        Choice action = agent.act(row.x, rng);
        int rotation = cyclic ? t / interval : 0;
        int reward = action.arm == (row.label + rotation) % K;
        agent.observe(row.x, action, reward);
        hits += reward;
        if ((t + 1) % window == 0 || t + 1 == rounds) {
            std::cout << t + 1 << ',' << hits << ',' << t % window + 1 << '\n';
            hits = 0;
        }
    }
}
void require(bool condition, const std::string& detail) {
    if (!condition) throw std::runtime_error(detail);
}
void self_test() {
    Random rng(42);
    Context x{}; x.active[0] = 3; x.size = 1;
    Net net(3, 0.03, rng);
    double w = net.inputs[9], h = 1e-5;
    auto loss = [&]() { double err = net.score(x) - 1.0; return 0.5 * err * err; };
    net.inputs[9] = w + h; double hi = loss();
    net.inputs[9] = w - h; double lo = loss();
    net.inputs[9] = w; net.score(x); net.update(x, 1, 0.2);
    require(std::abs((net.inputs[9] - w) + 0.03 / 0.2 * (hi - lo) / (2*h)) < 1e-9, "Gradient check");
    Exp3 selector(4, 0.1); selector.observe(2, 1);
    require(std::abs(selector.log_weights[2] - 0.1) < 1e-12, "EXP3 importance update");
    require(std::abs(std::accumulate(selector.probabilities.begin(), selector.probabilities.end(), 0.0) - 1) < 1e-12, "EXP3 normalization");
    for (const std::string method : {"NB2", "NB3"}) {
        NeuralAgent agent(method, {{1,0.01}, {5,0.1}}, 0.1, 0.1, rng);
        auto decision = agent.act(x, rng);
        auto original = agent.models;
        agent.observe(x, decision, 1);
        for (size_t m = 0; m < agent.models.size(); ++m)
            for (int a = 0; a < K; ++a)
                require((agent.models[m][a].inputs != original[m][a].inputs) == (a == decision.arm),
                        "Shared update must change only the chosen arm in every model");
        for (size_t s = 0; s < agent.selectors.size(); ++s)
            require(agent.selectors[s].log_weights[agent.selected[s]] > 0, "Sampled EXP3 reward");
    }
    Banditron linear{0.005}; linear.observe(x, {1, 2, 0.25}, 1);
    require(linear.weights[1][3] == -1 && linear.weights[2][3] == 4, "Banditron signed update");
    std::cout << "Passed gradient, propensity, EXP3, action-isolation, committee-credit and linear-update checks.\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        if (argc < 12 || (argc - 10) % 2 != 0) throw std::runtime_error("Expected input method seed rounds interval window stream epsilon gamma width lr [width lr...]");
        auto data = load_stream(argv[1]);
        std::string method = argv[2];
        int seed = std::stoi(argv[3]), rounds = std::stoi(argv[4]), interval = std::stoi(argv[5]), window = std::stoi(argv[6]);
        bool cyclic = std::string(argv[7]) == "cyclic";
        double epsilon = std::stod(argv[8]), gamma = std::stod(argv[9]);
        std::vector<std::pair<int,double>> configs;
        for (int i = 10; i < argc; i += 2) configs.emplace_back(std::stoi(argv[i]), std::stod(argv[i+1]));
        Random order(81173 + seed), init(137 + seed), policy(8209 + seed);
        int start = std::uniform_int_distribution<int>(0, data.size() - 1)(order);
        if (method == "Banditron") {
            Banditron learner{epsilon};
            run(learner, data, start, rounds, interval, window, cyclic, policy);
        } else if (method == "NB1" || method == "NB2" || method == "NB3") {
            NeuralAgent learner(method, configs, epsilon, gamma, init);
            run(learner, data, start, rounds, interval, window, cyclic, policy);
        } else throw std::runtime_error("Unknown method");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
