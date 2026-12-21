# HyperFractal-Atlas

**Hyperbolic-Spectral Multi-Scale Fractal Embeddings, Discrete Curvature Diagnostics, Conformal Abstention & Byte-Verified Stateful Reasoning.**

Built for **IRYS Presents Prove & Build** (extending [`dl1683/moonshot-fractal-embeddings`](https://github.com/dl1683/moonshot-fractal-embeddings), [`dl1683/Latent-Space-Reasoning`](https://github.com/dl1683/Latent-Space-Reasoning), and [`dl1683/irys-stateful-swarms`](https://github.com/dl1683/irys-stateful-swarms)).

> **Live Interactive Poincaré Disk Dashboard:** https://hrlpavan.github.io/hyperfractal-atlas/  
> **Full Mathematical Paper & Market Teardown:** [`PAPER.md`](./PAPER.md)  
> **License:** MIT

---

## Core Thesis: *Intelligence = Geometry, Not Scale*

Irys's `moonshot-fractal-embeddings` proved empirically that **correct hierarchy structure causally helps embeddings, while wrong hierarchy hurts**. However, Euclidean prefix blocks still suffer polynomial volume growth $O(r^d)$ against exponential tree growth $O(b^D)$ (Matoušek/Bourgain distortion lower bounds), require hand-labeled taxonomies, and do not guarantee calibrated `"NOT IN MEMORY"` abstention.

**HyperFractal-Atlas** closes all four gaps in a **pure-NumPy, zero-GPU-dependency library** with an interactive web visualizer, CLI, and MCP server:

1. **Exact Constant-Negative-Curvature Geometry (`geometry.py`)** — Poincaré ball $\mathbb{B}^d_c$ & Lorentz hyperboloid $\mathbb{H}^d_c$ global isometry, Möbius gyrovector addition $\oplus_c$, exact exponential/logarithmic maps, closed-form parallel transport via Ungar gyration, and conformal-tensor Riemannian SGD ($g_R = \lambda_x^{-2} g_E$).
2. **Automatic Discrete Curvature Diagnostics (`curvature.py`)** — Gromov 4-point $\delta$-hyperbolicity, entropic Sinkhorn 1-Wasserstein **Ollivier–Ricci curvature** $\kappa(x,y) = 1 - W_1(m_x, m_y)/d(x,y)$, Normalized Graph Laplacian $L_{\text{sym}}$, Cheeger bound $h(G) \le \sqrt{2\lambda_2}$, and **zero-label spectral Fiedler hierarchy recovery**.
3. **Distribution-Free Conformal Abstention (`conformal.py`)** — Split Conformal Prediction on geodesic nonconformity scores yielding finite-sample calibrated `"NOT_IN_MEMORY"` judgments: $P(d_c(Q, \text{anchor}) \le \hat q) \ge 1 - \alpha$, plus percentile bootstrap 95% CIs and exact paired sign-flip permutation tests.
4. **Byte-Verified Stateful Provenance (`blackboard.py`)** — Plain-JSON blackboard compatible with Irys Stateful Swarms, enforcing raw byte-offset `[start_byte, end_byte)` SHA-256 verification on both write and read (raising `BlackboardError(ValueError)` immediately on any single-byte corruption — addressing `Latent-Space-Reasoning` Issue #9).

---

## Verified Benchmark Results

All numbers below are generated deterministically by `python3 benchmarks/run_benchmarks.py` (saved to [`benchmarks/results/latest.json`](./benchmarks/results/latest.json) and consumed live by [`docs/data.json`](./docs/data.json)):

### 1. Discrete Curvature Auto-Classifier

| Topology | Gromov $\delta_{\text{rel}}$ | Mean Ollivier–Ricci $\bar\kappa$ | Fiedler $\lambda_2$ | Auto-Recommended Manifold |
|---|---:|---:|---:|---|
| 3-ary Depth-3 Tree ($N=40$) | **0.000** | **−0.295** | 0.032 | **`hyperbolic`** |
| 5×5 Planar Grid ($N=25$) | 0.750 | −0.001 | 0.131 | **`euclidean`** |
| Complete Clique $K_{12}$ ($N=12$) | 0.000 *(trivial, diam=1)* | **+0.909** | 1.091 | **`spherical`** |

### 2. 5-Way Causal Ablation ($d=2$, $N=40$, 5 seeds, exact sign-flip permutation)

| Method | Avg Distortion ↓ | Mult Distortion ↓ | MAP ↑ | Hier Acc ↑ | Spearman ↑ |
|---|---:|---:|---:|---:|---:|
| `flat_euclidean` | 0.2412 | 17.91× | 0.4926 | 0.8256 | 0.6881 |
| `euclidean_fractal` *(Irys V5 mirror)* | 0.3364 | 39.80× | 0.5126 | 0.8231 | 0.5257 |
| **`hyperbolic_fractal_true`** | **0.1529** | **7.18×** | **0.7460** | **0.9256** | **0.8220** |
| `hyperbolic_fractal_random` *(negative control)* | 0.1745 | 8.94× | 0.7475 | 0.8641 | 0.7567 |
| **`hyperbolic_fractal_spectral` *(zero labels!)*** | **0.1525** | **5.27×** | **0.7443** | **0.9282** | **0.8227** |

- **−36.6% avg distortion** and **+51.4% relative MAP** (`0.7460` vs `0.4926`) over flat Euclidean at $d=2$ (**5/5 seeds monotonic**, minimum possible exact two-sided $p = 2/2^5 = 0.0625$).
- **−54.5% avg distortion** vs Euclidean Fractal (`0.1529` vs `0.3364`, $p = 0.0625$).
- **+6.15% hierarchical accuracy** over Random Hierarchy negative control (`0.9256` vs `0.8641`).
- **Zero-label spectral Fiedler hierarchy** matches ground-truth labels and achieves the **lowest multiplicative distortion (5.27×)**.

### 3. Dimension Efficiency Sweep (Mean Average Precision ↑)

| Dimension $d$ | Flat Euclidean MAP | Hyperbolic Fractal MAP |
|---:|---:|---:|
| `d = 2` | 0.433 | **0.751** |
| **`d = 3`** | 0.768 | **1.000** *(exact!)* |
| `d = 4` | 0.927 | **1.000** |
| `d = 6` | 1.000 | **1.000** |

Hyperbolic Fractal reaches **exact neighborhood recovery (`MAP = 1.000`) in half the dimensions** (`d = 3` vs `d = 6`).

---

## Quickstart (Zero Heavy Dependencies)

```bash
git clone https://github.com/hrlpavan/hyperfractal-atlas.git
cd hyperfractal-atlas
python3 -m pip install -e .

# Run full math & systems verification suite (14 tests, ~1.5s)
python3 -m unittest discover -s tests -v

# Reproduce all benchmarks & regenerate live dashboard data
python3 benchmarks/run_benchmarks.py

# CLI commands
hyperfractal-atlas curvature --branch-factor 3 --depth 3
hyperfractal-atlas benchmark --branch-factor 3 --depth 3 --dim 2 --seeds 5
hyperfractal-atlas volume-ratio --dim 4 --curvature 1.0
hyperfractal-atlas verify benchmarks/results/sample_blackboard.json
```

### MCP Server Mode (Irys Blackboard Companion)

```bash
python3 -m pip install -e ".[mcp]"
python3 -m hyperfractal_atlas.mcp_server
```

Exposes 4 tools: `poincare_distance`, `diagnose_graph_geometry`, `conformal_abstention_check`, and `verify_blackboard_claim`.

---

## Repository Structure

```
hyperfractal_atlas/
  geometry.py      # Poincaré B^d_c, Lorentz H^d_c isometry, Möbius algebra, Riemannian SGD
  curvature.py     # Gromov δ, Sinkhorn W₁ Ollivier–Ricci, L_sym, Cheeger, Fiedler hierarchy
  embeddings.py    # 5-way causal ablation engine & distortion/MAP/Spearman metrics
  conformal.py     # Split Conformal Prediction, bootstrap CIs, exact permutation tests
  blackboard.py    # Byte-offset SHA-256 verified JSON blackboard (Irys compatible)
  cli.py           # CLI entry point
  mcp_server.py    # Optional FastMCP companion server
benchmarks/
  run_benchmarks.py
  results/latest.json
docs/              # Interactive live Poincaré Disk web app (GitHub Pages)
tests/
  test_hyperfractal.py
PAPER.md           # Full mathematical whitepaper & market analysis
```

## Limitations & Scope

- Synthetic balanced $k$-ary trees isolate the geometric hypothesis cleanly; real enterprise corpora require upstream graph construction (e.g., k-NN or citation affinity) before invoking `diagnose_geometry`.
- Exact two-sided permutation tests on $n=5$ seeds have a floor of $p = 2/32 = 0.0625$; larger seed sweeps ($n \ge 10$) are recommended for $p < 0.01$ claims.
- Entropic Sinkhorn OT approximates exact 1-Wasserstein distance up to regularization $\varepsilon = 0.04 \cdot \max C$.

---

**Author:** Pavan Kumar S ([Valrend](https://valrend.com)) · **GitHub:** [@hrlpavan](https://github.com/hrlpavan)
