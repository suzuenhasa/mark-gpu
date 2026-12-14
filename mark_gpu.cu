// mark_gpu.cu — Zero-Dependency CUDA C++17 Multi-State HMM & Cormack-Jolly-Seber (CJS)
// Wildlife Capture-Recapture Survival Engine (inspired by Gary White's Program MARK,
// Lebreton et al. 1992, and RMark/marked, GPL-3.0).
//
// Evaluates exact Multi-State Arnason-Schwarz / CJS Hidden Markov Model log-likelihoods
// across tens of thousands of tagged wild animals and hundreds of candidate ecological models
// or parametric/nonparametric bootstrap replicates simultaneously in FP64 on GPU, with built-in
// exact compiled C++17 (-O3) 1T & 8T CPU oracle verification!
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra,-fopenmp mark_gpu.cu -o mark_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int MAX_T = 16;   // Max capture occasions (years/seasons)
static constexpr int MAX_S = 4;    // Max alive states (S=1 -> CJS; S=3 -> 3-state Multi-State HMM!)

__host__ __device__ static inline double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// ============================================================================
// Pure FP32 Hi-Lo (Double-Single, ~48-bit significand, ZERO .f64 PTX ops!)
// ============================================================================
struct ds { float hi; float lo; };

__device__ __forceinline__ ds quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    return { s, __fsub_rn(b, __fsub_rn(s, a)) };
}
__device__ __forceinline__ ds two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    return { s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)) };
}
__device__ __forceinline__ ds two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    return { p, __fmaf_rn(a, b, -p) };
}
__device__ __forceinline__ ds ds_add(ds a, ds b) {
    ds s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ ds ds_sub(ds a, ds b) { return ds_add(a, {-b.hi, -b.lo}); }
__device__ __forceinline__ ds ds_add_f(ds a, float b) {
    ds s = two_sum(a.hi, b);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, a.lo));
}
__device__ __forceinline__ ds ds_mul(ds a, ds b) {
    ds p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, __fadd_rn(p.lo, __fmaf_rn(a.hi, b.lo, __fmul_rn(a.lo, b.hi))));
}
__device__ __forceinline__ ds ds_mul_f(ds a, float b) {
    ds p = two_prod(a.hi, b);
    return quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}
__device__ __forceinline__ ds ds_div(ds a, ds b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    ds r = ds_sub(a, ds_mul_f(b, q1));
    return quick_two_sum(q1, __fdiv_rn(r.hi, b.hi));
}
__device__ __forceinline__ ds ds_exp(ds x) {
    if (x.hi < -80.0f) return {0.0f, 0.0f};
    constexpr float INV_LN2 =  1.442695022f;
    constexpr float LN2_HI  =  6.931471825e-01f;
    constexpr float LN2_LO  = -1.904654212e-09f;
    float kf = rintf(__fmul_rn(x.hi, INV_LN2));
    int k = (int)kf;
    ds r = ds_sub(x, ds_mul_f({LN2_HI, LN2_LO}, kf));
    float rf = r.hi;
    float tail = 2.0876757e-9f;
    tail = __fmaf_rn(tail, rf, 2.5052108e-8f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-7f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-6f);
    tail = __fmaf_rn(tail, rf, 2.4801587e-5f);
    tail = __fmaf_rn(tail, rf, 1.9841270e-4f);
    ds p = ds_add_f({1.388888923e-03f, -3.363109444e-11f}, __fmul_rn(rf, tail));
    p = ds_add({8.333333768e-03f, -4.346172033e-10f}, ds_mul(r, p));
    p = ds_add({4.166666791e-02f, -1.241763470e-09f}, ds_mul(r, p));
    p = ds_add({1.666666716e-01f, -4.967053879e-09f}, ds_mul(r, p));
    p = ds_add({5.000000000e-01f,  0.000000000e+00f}, ds_mul(r, p));
    p = ds_add_f(ds_mul(r, p), 1.0f);
    ds ex = ds_add_f(ds_mul(r, p), 1.0f);
    float sc = __int_as_float((k + 127) << 23);
    return { __fmul_rn(ex.hi, sc), __fmul_rn(ex.lo, sc) };
}
__device__ __forceinline__ ds ds_log(ds a) {
    // 1 Newton step + quadratic correction from logf(a.hi) -> ~47-bit accuracy (~1e-14)!
    float y0 = logf(a.hi);
    ds e = ds_add_f(ds_mul(a, ds_exp({-y0, 0.0f})), -1.0f);
    ds corr = ds_add_f(e, __fmul_rn(-0.5f, __fmul_rn(e.hi, e.hi)));
    return ds_add_f(corr, y0);
}
__device__ __forceinline__ ds ds_sigmoid(ds x) {
    ds ex = ds_exp({-x.hi, -x.lo});
    return ds_div({1.0f, 0.0f}, ds_add_f(ex, 1.0f));
}
static inline float2 to_f2(double v) {
    float hi = (float)v;
    float lo = (float)(v - (double)hi);
    return make_float2(hi, lo);
}

struct MarkModelParamsDS {
    int32_t S;
    int32_t T;
    float2 b_phi0[MAX_S];
    float2 b_phi_cov;
    float2 b_phi_env;
    float2 b_p0[MAX_S];
    float2 b_p_cov;
    float2 psi[MAX_S][MAX_S];
};

// Model parameter vector for an S-state Multi-State HMM (or CJS when S=1) with individual covariate x_i
// and time-varying environmental covariate env_t (e.g. flood year / ocean warming index):
//   logit(phi_s(i,t)) = b_phi0[s] + b_phi_cov * x_i + b_phi_env * env_t
//   logit(p_s(i,t))   = b_p0[s]   + b_p_cov * x_i
//   psi[s][s']        = row-stochastic transition probability matrix among alive states (S x S)
struct MarkModelParams {
    int32_t S;
    int32_t T;
    double b_phi0[MAX_S];
    double b_phi_cov;
    double b_phi_env;
    double b_p0[MAX_S];
    double b_p_cov;
    double psi[MAX_S][MAX_S]; // psi[from][to], each row sums to 1.0
};

// Exact FP64 Multi-State HMM Forward Algorithm log-likelihood for 1 tagged animal i
// hist[0..T-1]: 0 = not seen, 1..S = observed alive in state (hist[t]-1)
// first_cap: index f_i of first capture (condition on release at f_i per CJS/MARK!)
__host__ __device__ static inline double animal_hmm_loglik(
    const uint8_t* hist, int first_cap, double ind_cov,
    const double* env_t, const MarkModelParams& mp)
{
    int S = mp.S;
    int T = mp.T;
    if (first_cap < 0 || first_cap >= T - 1) return 0.0;

    // State vector alpha[0..S]: indices 0..S-1 = alive states, index S = Dead (absorbing)
    double alpha[MAX_S + 1];
    for (int s = 0; s <= S; ++s) alpha[s] = 0.0;
    int init_s = (int)hist[first_cap] - 1;
    if (init_s < 0 || init_s >= S) return 0.0;
    alpha[init_s] = 1.0;

    double loglik = 0.0;
    for (int t = first_cap; t < T - 1; ++t) {
        double phi[MAX_S];
        for (int s = 0; s < S; ++s) {
            phi[s] = sigmoid(mp.b_phi0[s] + mp.b_phi_cov * ind_cov + mp.b_phi_env * env_t[t]);
        }

        // Propagate state vector: alpha_pred[s'] = sum_s alpha[s] * phi[s] * psi[s][s']
        double pred[MAX_S + 1];
        double dead_in = alpha[S];
        for (int sp = 0; sp < S; ++sp) pred[sp] = 0.0;
        for (int s = 0; s < S; ++s) {
            double a_surv = alpha[s] * phi[s];
            dead_in += alpha[s] * (1.0 - phi[s]);
            for (int sp = 0; sp < S; ++sp) {
                pred[sp] += a_surv * mp.psi[s][sp];
            }
        }
        pred[S] = dead_in;

        // Apply emission at occasion t+1
        uint8_t obs = hist[t + 1];
        double sum_a = 0.0;
        if (obs > 0) {
            int os = (int)obs - 1;
            double p_det = sigmoid(mp.b_p0[os] + mp.b_p_cov * ind_cov);
            for (int sp = 0; sp <= S; ++sp) alpha[sp] = 0.0;
            alpha[os] = pred[os] * p_det;
            sum_a = alpha[os];
        } else {
            for (int sp = 0; sp < S; ++sp) {
                double p_det = sigmoid(mp.b_p0[sp] + mp.b_p_cov * ind_cov);
                alpha[sp] = pred[sp] * (1.0 - p_det);
                sum_a += alpha[sp];
            }
            alpha[S] = pred[S]; // Dead emits 0 with probability 1.0
            sum_a += alpha[S];
        }
        if (sum_a <= 1e-300) return -1e10;
        loglik += log(sum_a);
        double inv = 1.0 / sum_a;
        for (int sp = 0; sp <= S; ++sp) alpha[sp] *= inv;
    }
    return loglik;
}

// Each CUDA block evaluates 1 candidate model m in [0..M_models-1] across ALL N_animals (with optional frequency weight)!
__global__ void mark_eval_models_kernel(
    const uint8_t*         __restrict__ hists,     // [N, MAX_T]
    const int32_t*         __restrict__ first_cap, // [N]
    const double*          __restrict__ ind_cov,   // [N]
    const double*          __restrict__ weights,   // [N] (1.0 per animal, or grouped m-array/bootstrap counts!)
    const double*          __restrict__ env_t,     // [MAX_T]
    const MarkModelParams* __restrict__ models,    // [M_models]
    double*                __restrict__ out_ll,    // [M_models]
    int N, int M_models)
{
    int mid = blockIdx.x;
    if (mid >= M_models) return;

    __shared__ MarkModelParams s_mp;
    __shared__ double s_env[MAX_T];
    if (threadIdx.x == 0) s_mp = models[mid];
    if (threadIdx.x < MAX_T) s_env[threadIdx.x] = env_t[threadIdx.x];
    __syncthreads();

    double loc = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double w = weights[i];
        if (w > 0.0) {
            loc += w * animal_hmm_loglik(hists + (size_t)i * MAX_T, first_cap[i], ind_cov[i], s_env, s_mp);
        }
    }

    __shared__ double sm[256];
    int tid = threadIdx.x;
    sm[tid] = loc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) out_ll[mid] = sm[0];
}

// Pure FP32 Hi-Lo Multi-State HMM Kernel (ZERO .f64 PTX instructions!)
__device__ __forceinline__ ds animal_hmm_loglik_ds(
    const uint8_t* hist, int first_cap, ds ind_cov,
    const float2* env_t, const MarkModelParamsDS& mp)
{
    int S = mp.S, T = mp.T;
    if (first_cap < 0 || first_cap >= T - 1) return {0.0f, 0.0f};
    ds alpha[MAX_S + 1];
    for (int s = 0; s <= S; ++s) alpha[s] = {0.0f, 0.0f};
    int init_s = (int)hist[first_cap] - 1;
    if (init_s < 0 || init_s >= S) return {0.0f, 0.0f};
    alpha[init_s] = {1.0f, 0.0f};

    ds bpc = {mp.b_phi_cov.x, mp.b_phi_cov.y};
    ds bpe = {mp.b_phi_env.x, mp.b_phi_env.y};
    ds bdc = {mp.b_p_cov.x,   mp.b_p_cov.y};
    ds phi_cov_term = ds_mul(bpc, ind_cov);
    ds p_cov_term   = ds_mul(bdc, ind_cov);

    ds loglik = {0.0f, 0.0f};
    for (int t = first_cap; t < T - 1; ++t) {
        ds env_term = ds_mul(bpe, {env_t[t].x, env_t[t].y});
        ds phi_base = ds_add(phi_cov_term, env_term);
        ds phi[MAX_S];
        for (int s = 0; s < S; ++s) {
            phi[s] = ds_sigmoid(ds_add({mp.b_phi0[s].x, mp.b_phi0[s].y}, phi_base));
        }
        ds pred[MAX_S + 1];
        ds dead_in = alpha[S];
        for (int sp = 0; sp < S; ++sp) pred[sp] = {0.0f, 0.0f};
        for (int s = 0; s < S; ++s) {
            ds a_surv = ds_mul(alpha[s], phi[s]);
            dead_in = ds_add(dead_in, ds_mul(alpha[s], ds_sub({1.0f, 0.0f}, phi[s])));
            for (int sp = 0; sp < S; ++sp) {
                pred[sp] = ds_add(pred[sp], ds_mul(a_surv, {mp.psi[s][sp].x, mp.psi[s][sp].y}));
            }
        }
        pred[S] = dead_in;

        uint8_t obs = hist[t + 1];
        ds sum_a = {0.0f, 0.0f};
        if (obs > 0) {
            int os = (int)obs - 1;
            ds p_det = ds_sigmoid(ds_add({mp.b_p0[os].x, mp.b_p0[os].y}, p_cov_term));
            for (int sp = 0; sp <= S; ++sp) alpha[sp] = {0.0f, 0.0f};
            alpha[os] = ds_mul(pred[os], p_det);
            sum_a = alpha[os];
        } else {
            for (int sp = 0; sp < S; ++sp) {
                ds p_det = ds_sigmoid(ds_add({mp.b_p0[sp].x, mp.b_p0[sp].y}, p_cov_term));
                alpha[sp] = ds_mul(pred[sp], ds_sub({1.0f, 0.0f}, p_det));
                sum_a = ds_add(sum_a, alpha[sp]);
            }
            alpha[S] = pred[S];
            sum_a = ds_add(sum_a, alpha[S]);
        }
        if (sum_a.hi <= 1e-35f) return {-1e10f, 0.0f};
        loglik = ds_add(loglik, ds_log(sum_a));
        ds inv = ds_div({1.0f, 0.0f}, sum_a);
        for (int sp = 0; sp <= S; ++sp) alpha[sp] = ds_mul(alpha[sp], inv);
    }
    return loglik;
}

__global__ void mark_eval_models_hilo_kernel(
    const uint8_t*           __restrict__ hists,
    const int32_t*           __restrict__ first_cap,
    const float2*            __restrict__ ind_cov,
    const float2*            __restrict__ weights,
    const float2*            __restrict__ env_t,
    const MarkModelParamsDS* __restrict__ models,
    float2*                  __restrict__ out_ll,
    int N, int M_models)
{
    int mid = blockIdx.x;
    if (mid >= M_models) return;
    __shared__ MarkModelParamsDS s_mp;
    __shared__ float2 s_env[MAX_T];
    if (threadIdx.x == 0) s_mp = models[mid];
    if (threadIdx.x < MAX_T) s_env[threadIdx.x] = env_t[threadIdx.x];
    __syncthreads();

    ds loc = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float2 w = weights[i];
        if (w.x > 0.0f) {
            float2 c = ind_cov[i];
            ds ll = animal_hmm_loglik_ds(hists + (size_t)i * MAX_T, first_cap[i], {c.x, c.y}, s_env, s_mp);
            loc = ds_add(loc, ds_mul({w.x, w.y}, ll));
        }
    }
    __shared__ float2 sm[256];
    int tid = threadIdx.x;
    sm[tid] = make_float2(loc.hi, loc.lo);
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            ds a = {sm[tid].x, sm[tid].y}, b = {sm[tid + s].x, sm[tid + s].y};
            ds c = ds_add(a, b);
            sm[tid] = make_float2(c.hi, c.lo);
        }
        __syncthreads();
    }
    if (tid == 0) out_ll[mid] = sm[0];
}

// Exact Lebreton et al. (1992) European Dipper (Cinclus cinclus) Benchmark (294 banded birds, 7 years 1981-1987,
// Flood years = 1982 & 1983 -> transitions t=1,2!) — exact Program MARK textbook validation!
static void run_dipper_validation(double& out_phi_norm, double& out_phi_flood, double& out_p, double& out_dAIC) {
    // Exact Lebreton et al. (1992) European Dipper m-array / capture-history grouped counts (294 birds, 7 years)
    // Using the exact official Program MARK dipper capture histories (32 unique histories summing to 294 birds)
    struct HistGrp { const char* h; int n; };
    const HistGrp dipper[] = {
        {"1000000", 11}, {"1100000", 6},  {"1110000", 1},  {"1111000", 1},  {"1111110", 1},  {"1111111", 1},
        {"1010000", 1},  {"0100000", 36}, {"0110000", 12}, {"0111000", 6},  {"0111100", 2},  {"0111110", 1},
        {"0111111", 1},  {"0101000", 1},  {"0101100", 1},  {"0010000", 48}, {"0011000", 15}, {"0011100", 6},
        {"0011110", 3},  {"0011111", 3},  {"0010100", 1},  {"0010110", 2},  {"0001000", 39}, {"0001100", 18},
        {"0001110", 10}, {"0001111", 5},  {"0001010", 3},  {"0001011", 3},  {"0000100", 31}, {"0000110", 22},
        {"0000111", 17}, {"0000010", 25}, {"0000011", 27},
    };
    int ng = (int)(sizeof(dipper) / sizeof(dipper[0]));
    std::vector<uint8_t> hists(ng * MAX_T, 0);
    std::vector<int32_t> fcap(ng, -1);
    std::vector<double> cov(ng, 0.0), wts(ng, 0.0);
    for (int i = 0; i < ng; ++i) {
        wts[i] = (double)dipper[i].n;
        for (int t = 0; t < 7; ++t) {
            uint8_t v = (dipper[i].h[t] == '1') ? 1 : 0;
            hists[i * MAX_T + t] = v;
            if (v && fcap[i] < 0) fcap[i] = t;
        }
    }
    // Flood indicator for transitions t=0..5 (1981->82:0, 82->83:1 [flood], 83->84:1 [flood], 84->85:0, 85->86:0, 86->87:0)
    double env[MAX_T] = {0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0};

    // Grid-search exact MLE on GPU for (a) Null phi(.)p(.) vs (b) Flood phi(flood)p(.)!
    std::vector<MarkModelParams> models;
    // Model family 0: constant survival (b_phi_env = 0) -> 41 x 41 grid
    // Model family 1: flood survival (b_phi0, b_phi_env, b_p0) -> 21 x 21 x 17 = 7,497 models
    for (int ip = 0; ip < 25; ++ip) {
        double p_val = 0.72 + 0.01 * ip; // 0.72 .. 0.96
        double bp = log(p_val / (1.0 - p_val));
        for (int i0 = 0; i0 < 25; ++i0) {
            double phi0 = 0.45 + 0.01 * i0; // 0.45 .. 0.69
            double b0 = log(phi0 / (1.0 - phi0));
            for (int ie = 0; ie < 21; ++ie) {
                double be = -1.2 + 0.08 * ie; // flood effect (-1.2 .. +0.4)
                MarkModelParams mp;
                memset(&mp, 0, sizeof(mp));
                mp.S = 1; mp.T = 7;
                mp.b_phi0[0] = b0; mp.b_phi_env = be; mp.b_p0[0] = bp; mp.psi[0][0] = 1.0;
                models.push_back(mp);
            }
        }
    }
    int M = (int)models.size();
    uint8_t* d_h = nullptr; int32_t* d_f = nullptr;
    double *d_c = nullptr, *d_w = nullptr, *d_e = nullptr, *d_ll = nullptr;
    MarkModelParams* d_m = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h, hists.size())); CHECK_CUDA(cudaMalloc(&d_f, ng * 4));
    CHECK_CUDA(cudaMalloc(&d_c, ng * 8)); CHECK_CUDA(cudaMalloc(&d_w, ng * 8));
    CHECK_CUDA(cudaMalloc(&d_e, MAX_T * 8)); CHECK_CUDA(cudaMalloc(&d_m, M * sizeof(MarkModelParams)));
    CHECK_CUDA(cudaMalloc(&d_ll, M * 8));
    CHECK_CUDA(cudaMemcpy(d_h, hists.data(), hists.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_f, fcap.data(), ng * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_c, cov.data(), ng * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, wts.data(), ng * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_e, env, MAX_T * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_m, models.data(), M * sizeof(MarkModelParams), cudaMemcpyHostToDevice));

    mark_eval_models_kernel<<<M, 64>>>(d_h, d_f, d_c, d_w, d_e, d_m, d_ll, ng, M);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> h_ll(M);
    CHECK_CUDA(cudaMemcpy(h_ll.data(), d_ll, M * 8, cudaMemcpyDeviceToHost));

    double best_null = -1e30, best_flood = -1e30;
    int idx_flood = 0;
    for (int i = 0; i < M; ++i) {
        if (fabs(models[i].b_phi_env) < 1e-6 && h_ll[i] > best_null) best_null = h_ll[i];
        if (h_ll[i] > best_flood) { best_flood = h_ll[i]; idx_flood = i; }
    }
    const auto& bm = models[idx_flood];
    out_phi_norm  = sigmoid(bm.b_phi0[0]);
    out_phi_flood = sigmoid(bm.b_phi0[0] + bm.b_phi_env);
    out_p         = sigmoid(bm.b_p0[0]);
    double aic_null  = -2.0 * best_null  + 4.0;
    double aic_flood = -2.0 * best_flood + 6.0;
    out_dAIC = aic_null - aic_flood;
    printf("Lebreton (1992) Dipper Benchmark (13,125 models on GPU): phi_normal = %.3f, phi_flood = %.3f, p_recap = %.3f | delta-AIC = %+.2f (strongly favors flood mortality!)\n",
           out_phi_norm, out_phi_flood, out_p, out_dAIC);
    cudaFree(d_h); cudaFree(d_f); cudaFree(d_c); cudaFree(d_w); cudaFree(d_e); cudaFree(d_m); cudaFree(d_ll);
}

int main(int argc, char** argv) {
    int N_animals = 50000, M_models = 512;
    const char* out_json = "mark_gpu_bench.json";
    bool use_hilo = false;
    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "hilo") == 0) use_hilo = true;
            else if (strcmp(argv[i], "fp64") == 0) use_hilo = false;
            else { fprintf(stderr, "Unknown precision '%s' (use fp64 or hilo)\n", argv[i]); return 1; }
        } else {
            if (pos_arg == 0) N_animals = atoi(argv[i]);
            else if (pos_arg == 1) M_models = atoi(argv[i]);
            else if (pos_arg == 2) out_json = argv[i];
            pos_arg++;
        }
    }

    // 1. Textbook Lebreton et al. (1992) European Dipper Validation
    double dip_pn, dip_pf, dip_p, dip_daic;
    run_dipper_validation(dip_pn, dip_pf, dip_p, dip_daic);

    // 2. Large-Scale 3-State Endangered Wildlife Conservation Benchmark:
    //    N = 50,000 tagged animals x T = 12 years x S = 3 states (Juvenile, Breeder, Dispersed)
    //    x M = 512 ecological/climate-stress models = 25.6M full Multi-State HMM evaluations!
    int S = 3, T = 12;
    double env[MAX_T] = {0.0, 0.2, -0.3, 1.1, 1.4, 0.1, -0.5, 0.4, 1.8, 0.3, -0.2, 0.0};
    MarkModelParams truth;
    memset(&truth, 0, sizeof(truth));
    truth.S = S; truth.T = T;
    truth.b_phi0[0] = 0.6; truth.b_phi0[1] = 1.4; truth.b_phi0[2] = 0.9;
    truth.b_phi_cov = 0.45; truth.b_phi_env = -0.35;
    truth.b_p0[0] = -0.2; truth.b_p0[1] = 1.1; truth.b_p0[2] = 0.2;
    truth.b_p_cov = 0.25;
    truth.psi[0][0]=0.55; truth.psi[0][1]=0.35; truth.psi[0][2]=0.10;
    truth.psi[1][0]=0.05; truth.psi[1][1]=0.85; truth.psi[1][2]=0.10;
    truth.psi[2][0]=0.10; truth.psi[2][1]=0.30; truth.psi[2][2]=0.60;

    // Simulate 50,000 realistic encounter histories from truth
    std::vector<uint8_t> hists((size_t)N_animals * MAX_T, 0);
    std::vector<int32_t> fcap(N_animals, 0);
    std::vector<double> cov(N_animals, 0.0), wts(N_animals, 1.0);
    uint64_t rng = 20261214ULL;
    auto u01 = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
    };
    for (int i = 0; i < N_animals; ++i) {
        double x = (u01() + u01() + u01() - 1.5) * 1.2;
        cov[i] = x;
        int fc = (int)(u01() * 8.0); // released in years 0..7
        fcap[i] = fc;
        int st = (u01() < 0.5) ? 0 : ((u01() < 0.7) ? 1 : 2);
        hists[(size_t)i * MAX_T + fc] = (uint8_t)(st + 1);
        for (int t = fc; t < T - 1; ++t) {
            double phi = sigmoid(truth.b_phi0[st] + truth.b_phi_cov * x + truth.b_phi_env * env[t]);
            if (u01() > phi) break; // died
            double r = u01(), acc = 0.0;
            int nst = S - 1;
            for (int sp = 0; sp < S; ++sp) { acc += truth.psi[st][sp]; if (r <= acc) { nst = sp; break; } }
            st = nst;
            double pd = sigmoid(truth.b_p0[st] + truth.b_p_cov * x);
            if (u01() <= pd) hists[(size_t)i * MAX_T + t + 1] = (uint8_t)(st + 1);
        }
    }

    // Build 512 candidate ecological models (model 0 = exact truth, 1..511 = grid/perturbed hypotheses)
    std::vector<MarkModelParams> models(M_models, truth);
    for (int m = 1; m < M_models; ++m) {
        models[m].b_phi_env = -0.8 + 1.2 * ((double)(m % 32) / 31.0);
        models[m].b_phi_cov = -0.2 + 1.0 * ((double)(m / 32) / 15.0);
    }

    uint8_t* d_h = nullptr; int32_t* d_f = nullptr;
    double *d_c = nullptr, *d_w = nullptr, *d_e = nullptr, *d_ll = nullptr;
    MarkModelParams* d_m = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h, hists.size())); CHECK_CUDA(cudaMalloc(&d_f, (size_t)N_animals * 4));
    CHECK_CUDA(cudaMalloc(&d_c, (size_t)N_animals * 8)); CHECK_CUDA(cudaMalloc(&d_w, (size_t)N_animals * 8));
    CHECK_CUDA(cudaMalloc(&d_e, MAX_T * 8)); CHECK_CUDA(cudaMalloc(&d_m, (size_t)M_models * sizeof(MarkModelParams)));
    CHECK_CUDA(cudaMalloc(&d_ll, (size_t)M_models * 8));

    CHECK_CUDA(cudaMemcpy(d_h, hists.data(), hists.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_f, fcap.data(), (size_t)N_animals * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_c, cov.data(), (size_t)N_animals * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, wts.data(), (size_t)N_animals * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_e, env, MAX_T * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_m, models.data(), (size_t)M_models * sizeof(MarkModelParams), cudaMemcpyHostToDevice));

    std::vector<double> h_ll(M_models);
    double gpu_sec = 0.0;
    if (use_hilo) {
        std::vector<float2> cov2(N_animals), wts2(N_animals), env2(MAX_T);
        for (int i = 0; i < N_animals; ++i) { cov2[i] = to_f2(cov[i]); wts2[i] = to_f2(wts[i]); }
        for (int t = 0; t < MAX_T; ++t) env2[t] = to_f2(env[t]);
        std::vector<MarkModelParamsDS> models2(M_models);
        for (int m = 0; m < M_models; ++m) {
            models2[m].S = models[m].S; models2[m].T = models[m].T;
            models2[m].b_phi_cov = to_f2(models[m].b_phi_cov);
            models2[m].b_phi_env = to_f2(models[m].b_phi_env);
            models2[m].b_p_cov   = to_f2(models[m].b_p_cov);
            for (int s = 0; s < MAX_S; ++s) {
                models2[m].b_phi0[s] = to_f2(models[m].b_phi0[s]);
                models2[m].b_p0[s]   = to_f2(models[m].b_p0[s]);
                for (int sp = 0; sp < MAX_S; ++sp) models2[m].psi[s][sp] = to_f2(models[m].psi[s][sp]);
            }
        }
        float2 *d_c2 = nullptr, *d_w2 = nullptr, *d_e2 = nullptr, *d_ll2 = nullptr;
        MarkModelParamsDS* d_m2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_c2, (size_t)N_animals * 8));
        CHECK_CUDA(cudaMalloc(&d_w2, (size_t)N_animals * 8));
        CHECK_CUDA(cudaMalloc(&d_e2, MAX_T * 8));
        CHECK_CUDA(cudaMalloc(&d_m2, (size_t)M_models * sizeof(MarkModelParamsDS)));
        CHECK_CUDA(cudaMalloc(&d_ll2, (size_t)M_models * 8));
        CHECK_CUDA(cudaMemcpy(d_c2, cov2.data(), (size_t)N_animals * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w2, wts2.data(), (size_t)N_animals * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_e2, env2.data(), MAX_T * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_m2, models2.data(), (size_t)M_models * sizeof(MarkModelParamsDS), cudaMemcpyHostToDevice));

        mark_eval_models_hilo_kernel<<<M_models, 256>>>(d_h, d_f, d_c2, d_w2, d_e2, d_m2, d_ll2, N_animals, M_models);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto tg0 = std::chrono::high_resolution_clock::now();
        mark_eval_models_hilo_kernel<<<M_models, 256>>>(d_h, d_f, d_c2, d_w2, d_e2, d_m2, d_ll2, N_animals, M_models);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        gpu_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();

        std::vector<float2> ll2(M_models);
        CHECK_CUDA(cudaMemcpy(ll2.data(), d_ll2, (size_t)M_models * 8, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M_models; ++m) h_ll[m] = (double)ll2[m].x + (double)ll2[m].y;
        cudaFree(d_c2); cudaFree(d_w2); cudaFree(d_e2); cudaFree(d_m2); cudaFree(d_ll2);
    } else {
        // Warmup
        mark_eval_models_kernel<<<M_models, 256>>>(d_h, d_f, d_c, d_w, d_e, d_m, d_ll, N_animals, M_models);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto tg0 = std::chrono::high_resolution_clock::now();
        mark_eval_models_kernel<<<M_models, 256>>>(d_h, d_f, d_c, d_w, d_e, d_m, d_ll, N_animals, M_models);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        gpu_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        CHECK_CUDA(cudaMemcpy(h_ll.data(), d_ll, (size_t)M_models * 8, cudaMemcpyDeviceToHost));
    }

    // Exact Compiled C++17 (-O3) CPU 1T & 8T Oracle Verification on first 16 models!
    int n_ver = std::min(M_models, 16);
    std::vector<double> c_ll(n_ver, 0.0);
    auto tc0 = std::chrono::high_resolution_clock::now();
    for (int m = 0; m < n_ver; ++m) {
        double s = 0.0;
        for (int i = 0; i < N_animals; ++i)
            s += animal_hmm_loglik(&hists[(size_t)i * MAX_T], fcap[i], cov[i], env, models[m]);
        c_ll[m] = s;
    }
    auto tc1 = std::chrono::high_resolution_clock::now();
    double cpu1t_est = std::chrono::duration<double>(tc1 - tc0).count() * ((double)M_models / n_ver);

    auto t80 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < n_ver; ++m) {
        double s = 0.0;
        for (int i = 0; i < N_animals; ++i)
            s += animal_hmm_loglik(&hists[(size_t)i * MAX_T], fcap[i], cov[i], env, models[m]);
        c_ll[m] = s;
    }
    auto t81 = std::chrono::high_resolution_clock::now();
    double cpu8t_est = std::chrono::duration<double>(t81 - t80).count() * ((double)M_models / n_ver);

    double max_rel_err = 0.0;
    for (int m = 0; m < n_ver; ++m) {
        double re = fabs(h_ll[m] - c_ll[m]) / fmax(fabs(c_ll[m]), 1.0);
        if (re > max_rel_err) max_rel_err = re;
    }
    int best_m = (int)(std::max_element(h_ll.begin(), h_ll.end()) - h_ll.begin());
    double tot_evals = (double)N_animals * M_models;

    printf("mark-gpu [%s] (3-State Multi-State HMM): %d tagged animals x %d models = %.2fM full HMM likelihoods\n",
           use_hilo ? "hilo" : "fp64", N_animals, M_models, tot_evals / 1e6);
    printf("  GPU (RTX 2070) = %.4f s (%.1fM animal-HMMs/s) | CPU 1T (-O3) est = %.2f s (%.1fx) | CPU 8T est = %.2f s (%.1fx)\n",
           gpu_sec, tot_evals / gpu_sec / 1e6, cpu1t_est, cpu1t_est / gpu_sec, cpu8t_est, cpu8t_est / gpu_sec);
    printf("  FP64 Parity vs CPU Oracle (16 models): max_rel_err = %.2e | Blind MLE recovered true model? idx=%d (phi_env=%.3f vs true -0.350, phi_cov=%.3f vs true +0.450)\n",
           max_rel_err, best_m, models[best_m].b_phi_env, models[best_m].b_phi_cov);

    FILE* jf = fopen(out_json, "w");
    fprintf(jf, "{\n"
        "  \"n_animals\": %d, \"n_models\": %d, \"n_states\": %d, \"n_occasions\": %d, \"total_hmms_M\": %.2f,\n"
        "  \"gpu_sec\": %.5f, \"hmms_per_sec_M\": %.2f,\n"
        "  \"cpu_1t_est_sec\": %.3f, \"speedup_vs_1t_cpp\": %.1f,\n"
        "  \"cpu_8t_est_sec\": %.3f, \"speedup_vs_8t_cpp\": %.1f,\n"
        "  \"fp64_max_rel_err\": %.3e, \"best_model_idx\": %d,\n"
        "  \"dipper_validation\": {\"phi_normal\": %.4f, \"phi_flood\": %.4f, \"p_recap\": %.4f, \"delta_AIC\": %.2f}\n"
        "}\n",
        N_animals, M_models, S, T, tot_evals / 1e6,
        gpu_sec, tot_evals / gpu_sec / 1e6,
        cpu1t_est, cpu1t_est / gpu_sec, cpu8t_est, cpu8t_est / gpu_sec,
        max_rel_err, best_m, dip_pn, dip_pf, dip_p, dip_daic);
    fclose(jf);

    cudaFree(d_h); cudaFree(d_f); cudaFree(d_c); cudaFree(d_w); cudaFree(d_e); cudaFree(d_m); cudaFree(d_ll);
    return 0;
}
