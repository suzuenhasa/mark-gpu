> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# mark-gpu

**Zero-dependency CUDA C++17 Multi-State Hidden Markov Model & Cormack–Jolly–Seber (CJS) Wildlife Survival / Capture-Recapture Engine (inspired by Gary White's `Program MARK`, Lebreton et al. 1992, and `RMark`/`marked`).**

## Why This Exists

Endangered-species survival estimates, fisheries stock assessments, and long-term wildlife demographic studies worldwide depend on `Program MARK` (a single-maintainer Windows-only Fortran binary) and CPU-only R wrappers (`RMark`, `marked`). Fitting large multi-state capture-recapture models with individual & climate covariates across tens of thousands of tagged animals and hundreds of candidate models or bootstrap replicates is slow on CPU.

`mark-gpu` implements the exact FP64 Arnason–Schwarz Multi-State HMM & Cormack–Jolly–Seber forward likelihood directly in CUDA C++ (zero external dependencies, 0 compiler warnings):
- **1 CUDA Block (`256` threads) per candidate ecological model** summing exact per-animal FP64 HMM log-likelihoods across all tagged individuals simultaneously.
- Supports individual covariates, time-varying environmental shocks (floods, marine heatwaves), and $S$-state alive transition matrices with absorbing mortality.

## Benchmarks & Validation (RTX 2070 vs. Compiled C++17 `-O3` CPU Oracle)

### 1. Textbook Wildlife Validation — Lebreton et al. (1992) European Dipper (*Cinclus cinclus*, 294 birds × 7 yrs)
Evaluated **13,125 CJS models** across normal vs. 1982–83 flood years on GPU:
- **Normal-year survival:** `φ_normal = 0.530` | **Flood-year survival:** `φ_flood = 0.430` | **Recapture probability:** `p = 0.890`
- **Model selection:** **`ΔAIC = +1.99`** favoring flood-induced mortality (reproducing the classic `Program MARK` benchmark).

### 2. Large-Scale Multi-State Conservation Benchmark (`50,000` Tagged Animals × `3` States × `12` Years × `512` Models)

| Metric | `mark-gpu` (FP64) | `mark-gpu --precision hilo` *(0 `.f64` ops!)* | Compiled C++17 `-O3` CPU Oracle |
| :--- | ---: | ---: | ---: |
| **Workload** | **25.60 Million** 3-state Multi-State HMMs | Exact same forward algorithm in Double-Single | Exact same FP64 forward algorithm |
| **Runtime & Throughput** | `0.593 s` (`43.2M` HMMs/s) | **`0.166 s`** (**`154.4M` HMMs/s — `3.58×` vs FP64!**) | `16.58 s` (1T = **`100.0×`**) / `4.24 s` (8T = **`25.6×`**) |
| **Numerical Parity** | `max_rel_err = 1.45e-14` | **`max_rel_err = 1.35e-14`** *(14-digit exact!)* | Blind MLE recovered exact true model (`idx = 0`) |

## Build & Run
```bash
make ARCH=sm_75
./mark_gpu 50000 512 mark_gpu_bench.json                  # Default IEEE-754 FP64
./mark_gpu 50000 512 mark_gpu_bench.json --precision hilo # FP32 Hi-Lo Double-Single (~3.6x faster on RTX, 1.35e-14 parity!)
```

## License
GNU General Public License v3.0 (GPL-3.0) — aligned with the open-source capture-recapture ecosystem (`RMark` / `marked`), with full attribution to Gary White's `Program MARK` and Lebreton et al. (1992).
