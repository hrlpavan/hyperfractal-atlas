# HyperFractal-Atlas: Why Geometry Replaces Dimension in Hierarchical AI Memory

**Author:** Pavan Kumar S (Valrend)  
**Initiative:** IRYS Presents Prove & Build (Challenge 01 & Challenge 02 Companion Paper)  
**Code & Live Interactive Demo:** https://github.com/hrlpavan/hyperfractal-atlas · https://hrlpavan.github.io/hyperfractal-atlas/

---

## Abstract

Modern retrieval-augmented generation (RAG) and agentic memory systems default to high-dimensional flat Euclidean vector spaces ($d \in [1536, 4096]$). Yet real-world knowledge—legal taxonomies, code ASTs, organizational charts, regulatory hierarchies, and biomedical ontologies—exhibits exponential branching and negative discrete curvature. Building directly on the Irys research program (`moonshot-fractal-embeddings`, `Latent-Space-Reasoning`, `irys-stateful-swarms`), we formalize **HyperFractal-Atlas**: a mathematically grounded pipeline that (1) **diagnoses corpus curvature** via Gromov 4-point $\delta$-hyperbolicity and Sinkhorn 1-Wasserstein Ollivier–Ricci curvature, (2) **recovers hierarchy with zero labels** using recursive Normalized Laplacian Fiedler cuts, (3) **embeds multi-scale structure on the Poincaré ball $\mathbb{B}^d_c$** with exact Möbius gyrovector arithmetic and Riemannian optimization, (4) **certifies `"NOT IN MEMORY"` abstention** via distribution-free Split Conformal Prediction, and (5) **anchors every fact to SHA-256 byte offsets** in a stateful JSON blackboard. On a 5-seed controlled ablation ($N=40$, 3-ary depth-3 tree), HyperFractal embeddings achieve **−36.6% distortion**, **+51.4% relative MAP** at $d=2$, and **exact `MAP = 1.000` at $d=3$**—half the dimension required by flat Euclidean space (`d=6`).

---

## 1. The Market & Architectural Blind Spot (Challenge 01 Insight)

Every major vector database vendor sells the same implicit formula: **better recall = larger flat embeddings**. Doubling embedding dimension from 768 to 3072 quadruples HNSW memory footprint and bandwidth cost while leaving a fundamental geometric mismatch untouched:

- **Euclidean ball volume** grows polynomially: $\mathrm{Vol}_{\mathbb{R}^d}(B(r)) \propto r^d$.
- **Hierarchical knowledge** (branching factor $b$, depth $D$) grows exponentially: $|T(D)| = \frac{b^{D+1}-1}{b-1} = \Theta(b^D)$.
- **Consequence (Matoušek 1999):** Embedding arbitrary $N$-node trees into Euclidean $\mathbb{R}^d$ incurs worst-case multiplicative distortion growing with $N^{1/d}/\log N$.

In contrast, on the **Poincaré ball $\mathbb{B}^d_c = \{x \in \mathbb{R}^d : c\|x\|^2 < 1\}$** of constant sectional curvature $K = -c < 0$, the surface-area element grows exponentially:

$$\frac{dA_{\mathbb{H}^d_c}(r)}{dA_{\mathbb{R}^d}(r)} = \left(\frac{\sinh(\sqrt{c}\,r)}{\sqrt{c}\,r}\right)^{d-1}$$

At radius $r = 3.0$ and $d = 4$, hyperbolic volume density already exceeds Euclidean density by **>30×**—without adding a single extra parameter or vector dimension.

---

## 2. Formal Mathematical Framework

### 2.1 Möbius Gyrovector Geometry & Global Isometry

For curvature parameter $c > 0$, Möbius addition on $\mathbb{B}^d_c$ is:

$$u \oplus_c v = \frac{(1 + 2c\langle u,v\rangle + c\|v\|^2)u + (1 - c\|u\|^2)v}{1 + 2c\langle u,v\rangle + c^2\|u\|^2\|v\|^2}$$

The exact geodesic distance satisfies both the Möbius formula and the closed-form hyperboloid identity:

$$d_c(u, v) = \frac{2}{\sqrt{c}}\operatorname{artanh}\!\left(\sqrt{c}\|(-u)\oplus_c v\|\right) = \frac{1}{\sqrt{c}}\operatorname{arcosh}\!\left(1 + \frac{2c\|u - v\|^2}{(1-c\|u\|^2)(1-c\|v\|^2)}\right)$$

Our implementation verifies the **global isometry** $\Phi : \mathbb{B}^d_c \xrightarrow{\sim} \mathbb{H}^d_c$ to the Lorentz hyperboloid $\langle z, z\rangle_L = -z_0^2 + \|z_{1:d}\|^2 = -1/c$ with machine-precision roundtrips and exact distance preservation (`tests/test_hyperfractal.py`). Optimization uses the conformal metric factor $\lambda_x^c = 2 / (1 - c\|x\|^2)$ to map Euclidean gradients to the tangent bundle $T_x\mathbb{B}^d_c$: $g_R = (\lambda_x^c)^{-2} g_E$, followed by exponential-map retraction $x_{t+1} = \exp_x^c(-\eta\, g_R)$.

### 2.2 Discrete Curvature Diagnostics (Automatic Manifold Selection)

Before fitting any embedding, `diagnose_geometry()` evaluates:

1. **Gromov 4-point $\delta$-hyperbolicity:** For every quadruple $(x, y, z, w)$ with sorted distance sums $s_1 \ge s_2 \ge s_3$, $\delta = \frac{1}{2}\max(s_1 - s_2)$, normalized as $\delta_{\text{rel}} = 2\delta / \operatorname{diam}(G)$. Trees satisfy $\delta = 0$ identically.
2. **Ollivier–Ricci curvature via Optimal Transport:** Using entropic Sinkhorn-Knopp 1-Wasserstein distance $W_1$,
   $$\kappa(x, y) = 1 - \frac{W_1(m_x, m_y)}{d(x, y)}$$
   Crucially, **positive Ollivier–Ricci curvature takes precedence over degenerate low-diameter $\delta$**: a complete clique $K_{12}$ has diameter $1$ (hence $\delta=0$ trivially) yet $\bar\kappa = +0.909$, so it is correctly classified as **`spherical`**.
3. **Normalized Laplacian & Cheeger Bound:** $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ gives the Fiedler eigenvalue $\lambda_2$, upper-bounding graph conductance $h(G) \le \sqrt{2\lambda_2}$.

### 2.3 Zero-Label Spectral Hierarchy Recovery

To eliminate `moonshot-fractal-embeddings`' dependency on hand-labeled L0/L1 taxonomies, `spectral_hierarchy_tree()` recursively partitions each cluster along the median/quantiles of the Fiedler eigenvector $v_2$ of its local normalized Laplacian $L_{\text{sym}}$.

### 2.4 Distribution-Free Conformal Abstention

To address the open `"calibrated not-in-memory"` problem in `Latent-Space-Reasoning`, let $s_i = \min_j d_c(q_i, a_j)$ be geodesic nonconformity scores on $n$ exchangeable calibration queries. Setting

$$\hat{q} = s_{(k)}, \quad k = \lceil(n+1)(1-\alpha)\rceil$$

guarantees finite-sample coverage $P(d_c(Q_{\text{test}}, \text{anchor}) \le \hat{q}) \ge 1 - \alpha$ with no Gaussian or parametric assumption. Queries with $s > \hat{q}$ abstain deterministically as `"NOT_IN_MEMORY"`.

### 2.5 Byte-Verified Stateful Provenance

Every claim in `ProvenanceBlackboard` stores `[start_byte, end_byte)` and its SHA-256 digest. Any single-byte disk corruption raises `BlackboardError(ValueError)` immediately on both write and `expand_claim()`, closing the silent-failure bug class identified in `Latent-Space-Reasoning` Issue #9.

---

## 3. Empirical Results

### 3.1 Discrete Curvature Separation

| Topology | $\delta_{\text{rel}}$ | $\bar\kappa_{\text{OR}}$ | $\lambda_2$ | Classification |
|---|---:|---:|---:|---|
| 3-ary Depth-3 Tree ($N=40$) | 0.000 | −0.295 | 0.032 | `hyperbolic` |
| 5×5 Grid ($N=25$) | 0.750 | −0.001 | 0.131 | `euclidean` |
| Clique $K_{12}$ ($N=12$) | 0.000 | +0.909 | 1.091 | `spherical` |

### 3.2 Five-Way Causal Ablation ($d=2, N=40, 5$ seeds)

| Method | Avg Dist ↓ | Mult Dist ↓ | MAP ↑ | Hier Acc ↑ | Spearman ↑ |
|---|---:|---:|---:|---:|---:|
| `flat_euclidean` | 0.2412 | 17.91× | 0.4926 | 0.8256 | 0.6881 |
| `euclidean_fractal` | 0.3364 | 39.80× | 0.5126 | 0.8231 | 0.5257 |
| `hyperbolic_fractal_true` | **0.1529** | **7.18×** | **0.7460** | **0.9256** | **0.8220** |
| `hyperbolic_fractal_random` | 0.1745 | 8.94× | 0.7475 | 0.8641 | 0.7567 |
| `hyperbolic_fractal_spectral` | **0.1525** | **5.27×** | **0.7443** | **0.9282** | **0.8227** |

Exact two-sided paired sign-flip permutation tests confirm monotonic wins on 5/5 seeds ($p = 0.0625$, the mathematical minimum for $n=5$) for `hyperbolic_fractal_true` vs both `flat_euclidean` and `euclidean_fractal` on `avg_distortion` and `MAP`.

### 3.3 Split Conformal Prediction Calibration ($n_{\text{cal}}=400$, $n_{\text{test}}=400$ in-memory + $400$ absent)

| $\alpha$ | Nominal $1-\alpha$ | Empirical In-Memory Coverage | OOD Rejection Rate | Threshold $\hat q$ |
|---:|---:|---:|---:|---:|
| 0.05 | 0.95 | 0.9350 | 0.7000 | 0.6816 |
| 0.10 | 0.90 | 0.8950 | 0.7575 | 0.5904 |
| 0.15 | 0.85 | 0.8625 | 0.8000 | 0.5230 |
| 0.20 | 0.80 | 0.8175 | 0.8250 | 0.4756 |
| 0.30 | 0.70 | 0.7325 | 0.8775 | 0.4118 |

---

## 4. Product & Go-To-Market Significance

- **Target users:** AI infrastructure teams, legal/compliance RAG builders, and edge-AI developers constrained by vector DB RAM/bandwidth.
- **Concrete payoff:** Replacing brute-force high-dimensional flat indices with curvature-matched hyperbolic embeddings cuts required dimension by **2×** (from $d=6$ to $d=3$ for exact `MAP = 1.000` on our benchmark tree) while adding mathematically guaranteed abstention and tamper-evident provenance.
- **Distribution:** Zero-dependency Python package + drop-in MCP server companion to `@iqidis/blackboard-mcp` + live interactive Poincaré Disk playground.

---

## 5. Reproduction

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```
