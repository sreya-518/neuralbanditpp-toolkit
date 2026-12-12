/* Reference C kernels for the neural committee and LinUCB.
 *
 * The learner only ever sees x_t and the reward of the action it played.
 * Counterfactual rewards/means are read only by the evaluator (regret) after
 * the decision and update. Compiled on first use by src/backend.py.
 *
 * Modes:
 *   0  NeuralBandit2 (EXP3 samples a member; NB1 = one member)
 *   1  uniform committee mean + beta * std               (UA)
 *   2  bootstrap Thompson (uniform member, masked updates)
 *   3  diagonal-gradient NeuralUCB approximation (member 0 only)
 *   4  loss-weighted committee mean + beta * std          (RW-UA / Hedge)
 *   5  loss-weighted leader: greedy action of the member with lowest
 *      discounted prediction loss (full-information model selection)
 *
 * prop_mode (which propensity divides the update):
 *   0  conditional on the sampled member (the behaviour actually used)
 *   1  each member's OWN epsilon-greedy probability (literal reading of Eq.1)
 *   2  marginal behaviour probability under the EXP3 mixture
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t s[4]; } rng_t;
static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&seed);
}
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s, res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static inline double unif(rng_t *r) { return (rng_next(r) >> 11) * 0x1.0p-53; }
static inline int randint(rng_t *r, int n) { int v = (int)(unif(r) * n); return v < n ? v : n - 1; }

static inline double sigm(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    double e = exp(z); return e / (1.0 + e);
}

static void exp3_probs(const double *logw, int m, double gamma, double *out) {
    double mx = logw[0], s = 0;
    for (int i = 1; i < m; i++) if (logw[i] > mx) mx = logw[i];
    for (int i = 0; i < m; i++) { out[i] = exp(logw[i] - mx); s += out[i]; }
    for (int i = 0; i < m; i++) out[i] = (1.0 - gamma) * out[i] / s + gamma / m;
}

static int argmax(const double *v, int n) {
    int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b;
}

int run_neural(int T, int d, int K, int M, int H,
               const double *X, const double *R, const double *MU,
               double *W, double *V, const int64_t *widths, const double *rates,
               int mode, double epsilon, double beta, double gamma_model, uint64_t seed,
               double bootstrap_q, int ips, double loss_rate, double temperature,
               double weight_floor, double ips_cap, int prop_mode,
               int64_t *actions, double *observed, double *regret, double *diag)
{
    rng_t rng; rng_seed(&rng, seed);
    double *hidden = malloc(sizeof(double) * M * K * H);
    double *pred = malloc(sizeof(double) * M * K);
    double *logw = calloc(M, sizeof(double)), *losses = calloc(M, sizeof(double));
    double *weights = malloc(sizeof(double) * M), *pm = malloc(sizeof(double) * M);
    double *masks = malloc(sizeof(double) * M), *mean = malloc(sizeof(double) * K);
    double *sd = malloc(sizeof(double) * K), *scores = malloc(sizeof(double) * K);
    int *greedy_m = malloc(sizeof(int) * M), *nz = malloc(sizeof(int) * d);
    double *zw = NULL, *zv = NULL;
    if (mode == 3) {
        zw = malloc(sizeof(double) * K * H * d); zv = malloc(sizeof(double) * K * H);
        for (long i = 0; i < (long)K * H * d; i++) zw[i] = 1.0;
        for (long i = 0; i < (long)K * H; i++) zv[i] = 1.0;
    }
#define Wi(i,a,j,l) W[((((long)(i)*K+(a))*H+(j))*d)+(l)]
#define Vi(i,a,j)   V[(((long)(i)*K+(a))*H)+(j)]
#define HID(i,a,j)  hidden[(((long)(i)*K+(a))*H)+(j)]
    for (int t = 0; t < T; t++) {
        const double *x = X + (long)t * d;
        int nnz = 0; for (int l = 0; l < d; l++) if (x[l] != 0.0) nz[nnz++] = l;
        for (int i = 0; i < M; i++) for (int a = 0; a < K; a++) {
            double z = 0;
            for (int j = 0; j < widths[i]; j++) {
                const double *wr = &Wi(i, a, j, 0); double z1 = 0;
                for (int q = 0; q < nnz; q++) z1 += wr[nz[q]] * x[nz[q]];
                double h = sigm(z1); HID(i, a, j) = h; z += Vi(i, a, j) * h;
            }
            pred[i * K + a] = sigm(z);
        }
        for (int i = 0; i < M; i++) greedy_m[i] = argmax(pred + i * K, K);
        for (int i = 0; i < M; i++) weights[i] = 1.0 / M;
        if (mode == 4 || mode == 5) {
            double *tmp = malloc(sizeof(double) * M);
            for (int i = 0; i < M; i++) tmp[i] = -losses[i] / temperature;
            exp3_probs(tmp, M, weight_floor, weights); free(tmp);
        }
        for (int a = 0; a < K; a++) {
            mean[a] = 0; for (int i = 0; i < M; i++) mean[a] += weights[i] * pred[i * K + a];
            double s = 0; for (int i = 0; i < M; i++) { double e = pred[i * K + a] - mean[a]; s += weights[i] * e * e; }
            sd[a] = sqrt(s);
        }
        exp3_probs(logw, M, gamma_model, pm);
        int expert = 0;
        if (mode == 0) {
            double u = unif(&rng), acc = 0; expert = M - 1;
            for (int i = 0; i < M; i++) { acc += pm[i]; if (u < acc) { expert = i; break; } }
            memcpy(scores, pred + expert * K, sizeof(double) * K);
        } else if (mode == 2) {
            expert = randint(&rng, M); memcpy(scores, pred + expert * K, sizeof(double) * K);
        } else if (mode == 5) {
            expert = 0; for (int i = 1; i < M; i++) if (losses[i] < losses[expert]) expert = i;
            memcpy(scores, pred + expert * K, sizeof(double) * K);
        } else if (mode == 3) {
            for (int a = 0; a < K; a++) {
                double g = pred[a] * (1 - pred[a]), val = 0;
                for (int j = 0; j < widths[0]; j++) {
                    double h = HID(0, a, j), gh = g * Vi(0, a, j) * h * (1 - h);
                    val += (g * h) * (g * h) / zv[a * H + j];
                    for (int l = 0; l < d; l++) val += (gh * x[l]) * (gh * x[l]) / zw[((long)a * H + j) * d + l];
                }
                scores[a] = mean[a] + beta * sqrt(val);
            }
        } else {
            for (int a = 0; a < K; a++) scores[a] = mean[a] + beta * sd[a];
        }
        int greedy = argmax(scores, K), a = greedy;
        if (unif(&rng) < epsilon) a = randint(&rng, K);
        double propensity = epsilon / K + (1.0 - epsilon) * (a == greedy);
        double r = R[(long)t * K + a];
        for (int i = 0; i < M; i++) masks[i] = 1.0;
        if (bootstrap_q < 1.0) for (int i = 0; i < M; i++) masks[i] = (unif(&rng) < bootstrap_q) / bootstrap_q;
        if (mode == 3) {
            double g = pred[a] * (1 - pred[a]);
            for (int j = 0; j < widths[0]; j++) {
                double h = HID(0, a, j), gh = g * Vi(0, a, j) * h * (1 - h);
                zv[a * H + j] += (g * h) * (g * h);
                for (int l = 0; l < d; l++) zw[((long)a * H + j) * d + l] += (gh * x[l]) * (gh * x[l]);
            }
        }
        if (mode == 4 || mode == 5)
            for (int i = 0; i < M; i++) { double e = pred[i * K + a] - r; losses[i] = (1 - loss_rate) * losses[i] + loss_rate * e * e; }
        double marg = 0;
        if (prop_mode == 2 && mode == 0)
            for (int i = 0; i < M; i++) marg += pm[i] * (epsilon / K + (1 - epsilon) * (a == greedy_m[i]));
        /* SGD on 0.5*(f-r)^2, scaled by 1/propensity; old output weights for hidden grads. */
        for (int i = 0; i < M; i++) {
            double p = 1.0;
            if (ips) {
                if (prop_mode == 1) p = epsilon / K + (1 - epsilon) * (a == greedy_m[i]);
                else if (prop_mode == 2 && mode == 0) p = marg;
                else p = propensity;
                if (p < 1.0 / ips_cap) p = 1.0 / ips_cap;
            }
            double f = pred[i * K + a], delta = (f - r) * f * (1 - f), step = rates[i] * masks[i] / p;
            for (int j = 0; j < widths[i]; j++) {
                double h = HID(i, a, j), dh = delta * Vi(i, a, j) * h * (1 - h);
                double *wr = &Wi(i, a, j, 0);
                for (int q = 0; q < nnz; q++) wr[nz[q]] -= step * dh * x[nz[q]];
                Vi(i, a, j) -= step * delta * h;
            }
        }
        if (mode == 0) {
            logw[expert] += gamma_model * r / (M * pm[expert]);
            double mx = logw[0]; for (int i = 1; i < M; i++) if (logw[i] > mx) mx = logw[i];
            for (int i = 0; i < M; i++) logw[i] -= mx;
        }
        actions[t] = a; observed[t] = r;
        double best = MU[(long)t * K]; for (int b = 1; b < K; b++) if (MU[(long)t * K + b] > best) best = MU[(long)t * K + b];
        regret[t] = best - MU[(long)t * K + a];
        diag[t * 4 + 0] = sd[a]; diag[t * 4 + 1] = fabs(mean[a] - MU[(long)t * K + a]);
        diag[t * 4 + 2] = propensity; { double s = 0; for (int b = 0; b < K; b++) s += sd[b]; diag[t * 4 + 3] = s / K; }
    }
    free(hidden); free(pred); free(logw); free(losses); free(weights); free(pm); free(masks);
    free(mean); free(sd); free(scores); free(greedy_m); free(nz); free(zw); free(zv);
    return 0;
}

/* Disjoint LinUCB with Sherman-Morrison updates; optional blind periodic reset. */
int run_linear(int T, int d0, int K, const double *X, const double *R, const double *MU,
               double alpha, double ridge, int reset_period,
               int64_t *actions, double *observed, double *regret)
{
    int d = d0 + 1;
    double *inv = malloc(sizeof(double) * K * d * d), *b = malloc(sizeof(double) * K * d);
    double *x = malloc(sizeof(double) * d), *proj = malloc(sizeof(double) * K * d), *score = malloc(sizeof(double) * K);
    for (int t = 0; t < T; t++) {
        if (t == 0 || (reset_period > 0 && t % reset_period == 0)) {
            memset(inv, 0, sizeof(double) * K * d * d); memset(b, 0, sizeof(double) * K * d);
            for (int a = 0; a < K; a++) for (int i = 0; i < d; i++) inv[((long)a * d + i) * d + i] = 1.0 / ridge;
        }
        for (int i = 0; i < d0; i++) x[i] = X[(long)t * d0 + i];
        x[d0] = 1.0;
        for (int a = 0; a < K; a++) {
            double *P = proj + a * d, *A = inv + (long)a * d * d, q = 0, m = 0;
            for (int i = 0; i < d; i++) { double s = 0; for (int j = 0; j < d; j++) s += A[i * d + j] * x[j]; P[i] = s; }
            for (int i = 0; i < d; i++) { q += x[i] * P[i]; m += P[i] * b[a * d + i]; }
            score[a] = m + alpha * sqrt(q > 0 ? q : 0);
        }
        int a = argmax(score, K);
        double r = R[(long)t * K + a], *P = proj + a * d, *A = inv + (long)a * d * d, q = 0;
        for (int i = 0; i < d; i++) q += x[i] * P[i];
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) A[i * d + j] -= P[i] * P[j] / (1.0 + q);
        for (int i = 0; i < d; i++) b[a * d + i] += r * x[i];
        actions[t] = a; observed[t] = r;
        double best = MU[(long)t * K]; for (int c = 1; c < K; c++) if (MU[(long)t * K + c] > best) best = MU[(long)t * K + c];
        regret[t] = best - MU[(long)t * K + a];
    }
    free(inv); free(b); free(x); free(proj); free(score);
    return 0;
}

/* Full-information online supervised baseline: one network per class, every
 * class network updated every round (an upper-bound diagnostic, not a bandit). */
int run_supervised(int T, int d, int K, int H, int width, double rate,
                   const double *X, const double *R, double *W, double *V, int64_t *pred_out)
{
    double *hid = malloc(sizeof(double) * K * H), *f = malloc(sizeof(double) * K);
    for (int t = 0; t < T; t++) {
        const double *x = X + (long)t * d;
        for (int a = 0; a < K; a++) {
            double z = 0;
            for (int j = 0; j < width; j++) {
                double z1 = 0; const double *wr = W + ((long)a * H + j) * d;
                for (int l = 0; l < d; l++) if (x[l] != 0) z1 += wr[l] * x[l];
                hid[a * H + j] = sigm(z1); z += V[a * H + j] * hid[a * H + j];
            }
            f[a] = sigm(z);
        }
        pred_out[t] = argmax(f, K);
        for (int a = 0; a < K; a++) {
            double r = R[(long)t * K + a], delta = (f[a] - r) * f[a] * (1 - f[a]);
            for (int j = 0; j < width; j++) {
                double h = hid[a * H + j], dh = delta * V[a * H + j] * h * (1 - h);
                double *wr = W + ((long)a * H + j) * d;
                for (int l = 0; l < d; l++) if (x[l] != 0) wr[l] -= rate * dh * x[l];
                V[a * H + j] -= rate * delta * h;
            }
        }
    }
    free(hid); free(f); return 0;
}
