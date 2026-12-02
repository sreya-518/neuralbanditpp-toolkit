// Contextual-bandit stream engine for the Forest reproduction and the routing study.
// One binary runs every learner so that all methods share data handling,
// random streams and the selected-feedback interface. Compile with C++17.
//
// Stream file (little endian): int32 K, D, T, A, N; then N rows of
//   uint16 n; n x (uint16 index, float32 value); float32 reward[T][K]; float32 aux[T][A][K].
// T reward tables allow scheduled reward changes; A auxiliary per-arm
// quantities (e.g. match, cost) are summed for the chosen arm only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Random = std::mt19937_64;
double uniform(Random& rng) { return std::generate_canonical<double, 53>(rng); }

struct Context { const uint16_t* index; const float* value; int size; };
struct Choice { int greedy; int arm; double p; };

struct Data {
    int K = 0, D = 0, T = 0, A = 0, N = 0;
    std::vector<uint32_t> offset;
    std::vector<uint16_t> index;
    std::vector<float> value, reward, aux;
    Context context(int row) const {
        return {&index[offset[row]], &value[offset[row]], int(offset[row + 1] - offset[row])};
    }
};

Data load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open stream " + path);
    Data d;
    int32_t header[5];
    file.read(reinterpret_cast<char*>(header), sizeof header);
    d.K = header[0]; d.D = header[1]; d.T = header[2]; d.A = header[3]; d.N = header[4];
    if (!file || d.K < 2 || d.D < 1 || d.T < 1 || d.A < 0 || d.N < 1) throw std::runtime_error("Invalid header");
    d.offset.push_back(0);
    d.reward.resize(size_t(d.N) * d.T * d.K);
    d.aux.resize(size_t(d.N) * d.T * d.A * d.K);
    for (int row = 0; row < d.N; ++row) {
        uint16_t n;
        file.read(reinterpret_cast<char*>(&n), 2);
        for (int j = 0; j < n; ++j) {
            uint16_t i; float v;
            file.read(reinterpret_cast<char*>(&i), 2);
            file.read(reinterpret_cast<char*>(&v), 4);
            if (i >= d.D) throw std::runtime_error("Feature index out of range");
            d.index.push_back(i); d.value.push_back(v);
        }
        d.offset.push_back(d.index.size());
        file.read(reinterpret_cast<char*>(&d.reward[size_t(row) * d.T * d.K]), 4 * d.T * d.K);
        if (d.A) file.read(reinterpret_cast<char*>(&d.aux[size_t(row) * d.T * d.A * d.K]), 4 * d.T * d.A * d.K);
        if (!file) throw std::runtime_error("Truncated stream");
    }
    for (float r : d.reward) if (!(r >= 0 && r <= 1)) throw std::runtime_error("Rewards must lie in [0,1]");
    return d;
}

Choice choose(const std::vector<double>& scores, double epsilon, Random& rng) {
    int K = scores.size();
    int greedy = std::max_element(scores.begin(), scores.end()) - scores.begin();
    int arm = uniform(rng) < epsilon ? std::uniform_int_distribution<int>(0, K - 1)(rng) : greedy;
    return {greedy, arm, epsilon / K + (greedy == arm ? 1.0 - epsilon : 0.0)};
}

double sigmoid(double value) {
    if (value >= 0) return 1.0 / (1.0 + std::exp(-value));
    double exponent = std::exp(value);
    return exponent / (1.0 + exponent);
}

// One-hidden-layer sigmoid network without biases (the source paper's connection count).
struct Net {
    int width;
    double rate;
    std::vector<double> inputs, outputs, hidden, delta;
    double prediction = 0;
    Net(int d, int h, double lr, Random& rng)
        : width(h), rate(lr), inputs(size_t(d) * h), outputs(h), hidden(h), delta(h) {
        for (double& w : inputs) w = uniform(rng) - 0.5;
        for (double& w : outputs) w = uniform(rng) - 0.5;
    }
    double score(const Context& x) {
        std::fill(hidden.begin(), hidden.end(), 0.0);
        for (int j = 0; j < x.size; ++j) {
            const double* weights = &inputs[size_t(x.index[j]) * width];
            double v = x.value[j];
            for (int h = 0; h < width; ++h) hidden[h] += weights[h] * v;
        }
        double sum = 0;
        for (int h = 0; h < width; ++h) {
            hidden[h] = sigmoid(hidden[h]);
            sum += hidden[h] * outputs[h];
        }
        prediction = sigmoid(sum);
        return prediction;
    }
    // score(x) must have been called on this context with the current weights.
    // `weight` is the importance weight applied to the squared-error gradient.
    void update(const Context& x, double reward, double weight) {
        double step = rate * weight * (reward - prediction) * prediction * (1.0 - prediction);
        for (int h = 0; h < width; ++h) {
            delta[h] = step * outputs[h] * hidden[h] * (1.0 - hidden[h]);
            outputs[h] += step * hidden[h];
        }
        for (int j = 0; j < x.size; ++j) {
            double* weights = &inputs[size_t(x.index[j]) * width];
            double v = x.value[j];
            for (int h = 0; h < width; ++h) weights[h] += delta[h] * v;
        }
    }
};

// EXP3 over committee members (source Algorithm 2). `share` > 0 adds the
// fixed-share mixing of EXP3.S; share = 0 is the source algorithm.
struct Exp3 {
    double gamma, share;
    std::vector<double> log_weights, probabilities;
    Exp3(int m, double g, double s) : gamma(g), share(s), log_weights(m, 0), probabilities(m, 1.0 / m) {}
    void refresh() {
        double maximum = *std::max_element(log_weights.begin(), log_weights.end());
        double total = 0;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            probabilities[i] = std::exp(log_weights[i] - maximum);
            total += probabilities[i];
        }
        if (share > 0) {
            for (size_t i = 0; i < probabilities.size(); ++i) {
                double w = (1.0 - share) * probabilities[i] / total + share / probabilities.size();
                log_weights[i] = std::log(w);
                probabilities[i] = w;
            }
            total = 1.0;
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
        if (reward == 0 && share == 0) return;
        log_weights[model] += gamma * reward / (probabilities.size() * probabilities[model]);
        refresh();
    }
};

// Exponentially weighted forecaster with fixed share over members' squared
// prediction losses on the played arm (the proposed committee weighting).
struct Hedge {
    double eta, share;
    std::vector<double> weights;
    Hedge(int m, double e, double s) : eta(e), share(s), weights(m, 1.0 / m) {}
    void observe(const std::vector<double>& losses) {
        double total = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] *= std::exp(-eta * losses[i]);
            total += weights[i];
        }
        for (double& w : weights) w = (1.0 - share) * w / total + share / weights.size();
    }
    int leader() const { return std::max_element(weights.begin(), weights.end()) - weights.begin(); }
    int sample(Random& rng) const {
        double u = uniform(rng);
        for (size_t i = 0; i < weights.size() - 1; ++i) {
            u -= weights[i];
            if (u < 0) return i;
        }
        return weights.size() - 1;
    }
};

struct Agent {
    virtual ~Agent() = default;
    virtual Choice act(const Context& x, Random& rng) = 0;
    virtual void observe(const Context& x, const Choice& choice, double reward) = 0;
    virtual int member() const { return 0; }   // committee member responsible for the played arm
    virtual int members() const { return 1; }
};

struct Settings {
    std::string algo = "nb1", act = "mean", scope = "arm";
    double epsilon = 0.005, gamma = 0.1, clip = 0, share = 0, eta = 2, alpha = 1, discount = 0.999, xi = 0.5;
    int arm = 0;
    std::vector<std::pair<int, double>> configs;
};

struct NeuralAgent : Agent {
    enum Kind { NB1, NB2, NB3, LTC } kind;
    int K, M;
    Settings s;
    bool mean, global;
    std::vector<std::vector<Net>> models;   // [member][arm]
    std::vector<Exp3> selectors;
    std::vector<Hedge> trackers;
    std::vector<int> selected;
    std::vector<double> scores, losses;
    int responsible = 0;
    NeuralAgent(const Settings& settings, int k, int d, Random& rng)
        : K(k), M(settings.configs.size()), s(settings), selected(k, 0), scores(k), losses(M) {
        kind = s.algo == "nb1" ? NB1 : s.algo == "nb2" ? NB2 : s.algo == "nb3" ? NB3 : LTC;
        if (kind == NB1 && M != 1) throw std::runtime_error("nb1 takes one configuration");
        for (const auto& config : s.configs) {
            models.emplace_back();
            for (int a = 0; a < K; ++a) models.back().emplace_back(d, config.first, config.second, rng);
        }
        mean = kind == LTC && s.act == "mean";
        global = s.scope == "global";
        int n_exp3 = kind == NB3 ? K : (kind == NB2 ? 1 : 0);
        for (int i = 0; i < n_exp3; ++i) selectors.emplace_back(M, s.gamma, s.share);
        if (kind == LTC) for (int i = 0; i < (global ? 1 : K); ++i) trackers.emplace_back(M, s.eta, s.share);
    }
    Hedge& tracker(int arm) { return trackers[global ? 0 : arm]; }
    Choice act(const Context& x, Random& rng) override {
        if (mean) {
            std::fill(scores.begin(), scores.end(), 0.0);
            for (int a = 0; a < K; ++a) {
                const auto& w = tracker(a).weights;
                for (int m = 0; m < M; ++m) scores[a] += w[m] * models[m][a].score(x);
            }
            return choose(scores, s.epsilon, rng);
        }
        if (kind == NB2) std::fill(selected.begin(), selected.end(), selectors[0].sample(rng));
        if (kind == NB3) for (int a = 0; a < K; ++a) selected[a] = selectors[a].sample(rng);
        if (kind == LTC) {
            if (s.act == "sample") {
                if (global) std::fill(selected.begin(), selected.end(), trackers[0].sample(rng));
                else for (int a = 0; a < K; ++a) selected[a] = trackers[a].sample(rng);
            } else {
                for (int a = 0; a < K; ++a) selected[a] = tracker(a).leader();
            }
        }
        for (int a = 0; a < K; ++a) scores[a] = models[selected[a]][a].score(x);
        return choose(scores, s.epsilon, rng);
    }
    void observe(const Context& x, const Choice& choice, double reward) override {
        int a = choice.arm;
        // clip = 0 is the source update (weight 1/p); clip = 1 removes importance weighting.
        double weight = 1.0 / std::max(choice.p, s.clip);
        for (int m = 0; m < M; ++m) {
            if (!mean && m != selected[a]) models[m][a].score(x);
            double error = models[m][a].prediction - reward;
            losses[m] = error * error;
            models[m][a].update(x, reward, weight);
        }
        if (kind == LTC) {
            responsible = tracker(a).leader();
            tracker(a).observe(losses);
        } else {
            responsible = selected[a];
            // NB3 credits every sampled per-arm selector with the shared reward (Algorithm 3, final line).
            for (size_t i = 0; i < selectors.size(); ++i) selectors[i].observe(selected[i], reward);
        }
    }
    int member() const override { return responsible; }
    int members() const override { return M; }
};

struct Banditron : Agent {
    int K, D; double epsilon;
    std::vector<double> weights, scores;
    Banditron(int k, int d, double e) : K(k), D(d), epsilon(e), weights(size_t(k) * d), scores(k) {}
    Choice act(const Context& x, Random& rng) override {
        for (int a = 0; a < K; ++a) {
            scores[a] = 0;
            for (int j = 0; j < x.size; ++j) scores[a] += weights[size_t(a) * D + x.index[j]] * x.value[j];
        }
        return choose(scores, epsilon, rng);
    }
    void observe(const Context& x, const Choice& choice, double reward) override {
        for (int j = 0; j < x.size; ++j) {
            weights[size_t(choice.greedy) * D + x.index[j]] -= x.value[j];
            weights[size_t(choice.arm) * D + x.index[j]] += x.value[j] * reward / choice.p;
        }
    }
};

// Disjoint LinUCB with ridge parameter 1 and Sherman-Morrison updates.
struct LinUCB : Agent {
    int K, D; double alpha;
    std::vector<std::vector<double>> inverse, b, theta;
    std::vector<double> scores, dense, ax;
    LinUCB(int k, int d, double a) : K(k), D(d), alpha(a), inverse(k, std::vector<double>(size_t(d) * d)),
        b(k, std::vector<double>(d)), theta(k, std::vector<double>(d)), scores(k), dense(d), ax(d) {
        for (auto& m : inverse) for (int i = 0; i < d; ++i) m[size_t(i) * d + i] = 1;
    }
    Choice act(const Context& x, Random&) override {
        for (int a = 0; a < K; ++a) {
            double mean = 0, variance = 0;
            for (int i = 0; i < x.size; ++i) {
                mean += theta[a][x.index[i]] * x.value[i];
                const double* row = &inverse[a][size_t(x.index[i]) * D];
                double partial = 0;
                for (int j = 0; j < x.size; ++j) partial += row[x.index[j]] * x.value[j];
                variance += partial * x.value[i];
            }
            scores[a] = mean + alpha * std::sqrt(std::max(variance, 0.0));
        }
        int best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        return {best, best, 1.0};
    }
    void observe(const Context& x, const Choice& choice, double reward) override {
        auto& inv = inverse[choice.arm];
        std::fill(ax.begin(), ax.end(), 0.0);
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < x.size; ++j) ax[i] += inv[size_t(i) * D + x.index[j]] * x.value[j];
        double denominator = 1;
        for (int j = 0; j < x.size; ++j) denominator += ax[x.index[j]] * x.value[j];
        for (int i = 0; i < D; ++i) {
            double scale = ax[i] / denominator;
            double* row = &inv[size_t(i) * D];
            for (int j = 0; j < D; ++j) row[j] -= scale * ax[j];
        }
        for (int j = 0; j < x.size; ++j) b[choice.arm][x.index[j]] += reward * x.value[j];
        for (int i = 0; i < D; ++i) {
            const double* row = &inv[size_t(i) * D];
            double sum = 0;
            for (int j = 0; j < D; ++j) sum += row[j] * b[choice.arm][j];
            theta[choice.arm][i] = sum;
        }
    }
};

// Context-free controls: a fixed arm, uniform play, discounted UCB
// (Garivier and Moulines, 2011) and epsilon-greedy on discounted means.
struct ContextFree : Agent {
    int K; std::string mode; int arm; double discount, xi;
    std::vector<double> count, sum;
    double epsilon;
    std::vector<double> means;
    ContextFree(int k, const Settings& s) : K(k), mode(s.algo), arm(s.arm), discount(s.discount), xi(s.xi),
        count(k), sum(k), epsilon(s.epsilon), means(k) {}
    Choice act(const Context&, Random& rng) override {
        if (mode == "fixed") return {arm, arm, 1.0};
        if (mode == "uniform") { int a = std::uniform_int_distribution<int>(0, K - 1)(rng); return {a, a, 1.0 / K}; }
        if (mode == "dgreedy") {
            // Unplayed arms start optimistic so that each is tried once.
            for (int a = 0; a < K; ++a) means[a] = count[a] < 1e-9 ? 2.0 : sum[a] / count[a];
            return choose(means, epsilon, rng);
        }
        double total = std::accumulate(count.begin(), count.end(), 0.0);
        int best = 0; double best_value = -1;
        for (int a = 0; a < K; ++a) {
            if (count[a] < 1e-9) return {a, a, 1.0};
            double value = sum[a] / count[a] + 2 * std::sqrt(xi * std::log(std::max(total, 1.0 + 1e-9)) / count[a]);
            if (value > best_value) { best_value = value; best = a; }
        }
        return {best, best, 1.0};
    }
    void observe(const Context&, const Choice& choice, double reward) override {
        if (mode != "ducb" && mode != "dgreedy") return;
        for (int a = 0; a < K; ++a) { count[a] *= discount; sum[a] *= discount; }
        count[choice.arm] += 1; sum[choice.arm] += reward;
    }
};

std::unique_ptr<Agent> make_agent(const Settings& s, const Data& d, Random& init) {
    if (s.algo == "nb1" || s.algo == "nb2" || s.algo == "nb3" || s.algo == "ltc")
        return std::make_unique<NeuralAgent>(s, d.K, d.D, init);
    if (s.algo == "banditron") return std::make_unique<Banditron>(d.K, d.D, s.epsilon);
    if (s.algo == "linucb") return std::make_unique<LinUCB>(d.K, d.D, s.alpha);
    if (s.algo == "fixed" || s.algo == "uniform" || s.algo == "ducb" || s.algo == "dgreedy") return std::make_unique<ContextFree>(d.K, s);
    throw std::runtime_error("Unknown algorithm " + s.algo);
}

void run(Agent& agent, const Data& d, int start, long rounds, long interval, long window,
         const std::string& shift, Random& rng) {
    int K = d.K, A = d.A, M = agent.members();
    double reward_sum = 0;
    std::vector<double> aux_sum(A);
    std::vector<long> arms(K), member(M);
    std::cout << "end_round,reward,rows";
    for (int i = 0; i < A; ++i) std::cout << ",aux" << i;
    for (int a = 0; a < K; ++a) std::cout << ",arm" << a;
    for (int m = 0; m < M; ++m) std::cout << ",member" << m;
    std::cout << '\n';
    std::cout.precision(10);
    long rows = 0;
    for (long t = 0; t < rounds; ++t) {
        int row = (start + t) % d.N;
        Context x = d.context(row);
        Choice action = agent.act(x, rng);
        long phase = interval > 0 ? t / interval : 0;
        int table = 0, source = action.arm;
        if (shift == "rotate") source = int(((action.arm - phase) % K + K) % K);
        else if (shift == "tables") table = phase % d.T;
        double reward = d.reward[(size_t(row) * d.T + table) * K + source];
        agent.observe(x, action, reward);
        reward_sum += reward;
        for (int i = 0; i < A; ++i) aux_sum[i] += d.aux[((size_t(row) * d.T + table) * A + i) * K + source];
        ++arms[action.arm]; ++member[agent.member()]; ++rows;
        if ((t + 1) % window == 0 || t + 1 == rounds) {
            std::cout << t + 1 << ',' << reward_sum << ',' << rows;
            for (double v : aux_sum) std::cout << ',' << v;
            for (long v : arms) std::cout << ',' << v;
            for (long v : member) std::cout << ',' << v;
            std::cout << '\n';
            reward_sum = 0; rows = 0;
            std::fill(aux_sum.begin(), aux_sum.end(), 0.0);
            std::fill(arms.begin(), arms.end(), 0); std::fill(member.begin(), member.end(), 0);
        }
    }
}

void require(bool condition, const std::string& detail) {
    if (!condition) throw std::runtime_error("Self-test failed: " + detail);
}

void self_test() {
    Random rng(42);
    uint16_t index[2] = {3, 1}; float value[2] = {1.0f, -0.5f};
    Context x{index, value, 2};
    Net net(6, 3, 0.03, rng);
    double w = net.inputs[1 * 3 + 0], h = 1e-5;
    auto loss = [&]() { double e = net.score(x) - 1.0; return 0.5 * e * e; };
    net.inputs[3] = w + h; double hi = loss();
    net.inputs[3] = w - h; double lo = loss();
    net.inputs[3] = w; net.score(x); net.update(x, 1, 5.0);
    require(std::abs((net.inputs[3] - w) + 0.03 * 5.0 * (hi - lo) / (2 * h)) < 1e-9, "weighted gradient");
    Exp3 selector(4, 0.1, 0); selector.observe(2, 1);
    require(std::abs(selector.log_weights[2] - 0.1) < 1e-12, "EXP3 importance update");
    require(std::abs(std::accumulate(selector.probabilities.begin(), selector.probabilities.end(), 0.0) - 1) < 1e-12, "EXP3 normalization");
    Hedge hedge(3, 2.0, 0.01); hedge.observe({0.0, 0.25, 1.0});
    require(std::abs(std::accumulate(hedge.weights.begin(), hedge.weights.end(), 0.0) - 1) < 1e-12, "Hedge normalization");
    require(hedge.weights[0] > hedge.weights[1] && hedge.weights[1] > hedge.weights[2], "Hedge ordering");
    require(*std::min_element(hedge.weights.begin(), hedge.weights.end()) >= 0.01 / 3 - 1e-15, "Fixed-share floor");
    for (std::string algo : {"nb2", "nb3", "ltc"}) {
        Settings s; s.algo = algo; s.epsilon = 0.1; s.configs = {{1, 0.01}, {5, 0.1}};
        NeuralAgent agent(s, 7, 6, rng);
        Choice decision = agent.act(x, rng);
        auto before = agent.models;
        agent.observe(x, decision, 1);
        for (int m = 0; m < 2; ++m)
            for (int a = 0; a < 7; ++a)
                require((agent.models[m][a].inputs != before[m][a].inputs) == (a == decision.arm),
                        "every member updates only the played arm");
    }
    Settings clipped; clipped.algo = "nb1"; clipped.clip = 1; clipped.configs = {{3, 0.1}};
    Random a_rng(7), b_rng(7);
    NeuralAgent unweighted(clipped, 7, 6, a_rng);
    Net reference = unweighted.models[0][2];
    unweighted.act(x, b_rng); unweighted.selected[2] = 0; unweighted.models[0][2].score(x);
    unweighted.observe(x, {0, 2, 0.001}, 1);
    reference.score(x); reference.update(x, 1, 1.0);
    require(unweighted.models[0][2].inputs == reference.inputs, "clip = 1 gives unweighted updates");
    LinUCB lin(2, 6, 1.0); lin.observe(x, {0, 0, 1.0}, 1.0);
    // Ridge solution for one observation: theta = x / (1 + |x|^2).
    require(std::abs(lin.theta[0][3] - 1.0 / 2.25) < 1e-12 && std::abs(lin.theta[0][1] + 0.5 / 2.25) < 1e-12, "LinUCB ridge solution");
    Banditron linear(7, 6, 0.005); linear.observe(x, {1, 2, 0.25}, 1);
    require(linear.weights[1 * 6 + 3] == -1 && linear.weights[2 * 6 + 3] == 4, "Banditron signed update");
    std::cout << "Passed gradient, EXP3, Hedge, fixed-share, arm-isolation, unweighted-update, LinUCB and Banditron checks.\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        std::map<std::string, std::string> arg;
        for (int i = 1; i < argc; ++i) {
            std::string token = argv[i];
            auto cut = token.find('=');
            if (cut == std::string::npos) throw std::runtime_error("Arguments are key=value: " + token);
            arg[token.substr(0, cut)] = token.substr(cut + 1);
        }
        auto text = [&](const std::string& key, const std::string& fallback) { return arg.count(key) ? arg[key] : fallback; };
        auto number = [&](const std::string& key, double fallback) { return arg.count(key) ? std::stod(arg[key]) : fallback; };
        for (const auto& item : arg) {
            static const char* known[] = {"data", "algo", "seed", "rounds", "interval", "window", "shift", "eps", "gamma", "clip",
                                          "share", "eta", "act", "scope", "alpha", "discount", "xi", "arm", "configs"};
            if (std::find(std::begin(known), std::end(known), item.first) == std::end(known))
                throw std::runtime_error("Unknown argument " + item.first);
        }
        Data data = load(text("data", ""));
        Settings s;
        s.algo = text("algo", "nb1"); s.act = text("act", "mean"); s.scope = text("scope", "arm");
        s.epsilon = number("eps", 0.005); s.gamma = number("gamma", 0.1); s.clip = number("clip", 0);
        s.share = number("share", 0); s.eta = number("eta", 2); s.alpha = number("alpha", 1);
        s.discount = number("discount", 0.999); s.xi = number("xi", 0.5); s.arm = int(number("arm", 0));
        std::stringstream list(text("configs", "25:0.01"));
        for (std::string item; std::getline(list, item, ',');) {
            auto cut = item.find(':');
            s.configs.emplace_back(std::stoi(item.substr(0, cut)), std::stod(item.substr(cut + 1)));
        }
        int seed = int(number("seed", 0));
        std::string shift = text("shift", "none");
        if (shift != "none" && shift != "rotate" && shift != "tables") throw std::runtime_error("shift is none, rotate or tables");
        Random order(81173 + seed), init(137 + seed), policy(8209 + seed);
        int start = std::uniform_int_distribution<int>(0, data.N - 1)(order);
        auto agent = make_agent(s, data, init);
        run(*agent, data, start, long(number("rounds", 1500000)), long(number("interval", 500000)),
            long(number("window", 5000)), shift, policy);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
