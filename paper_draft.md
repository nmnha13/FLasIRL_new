# Cluster-then-Equalize: Server-Side Two-Level Aggregation for Federated Learning under Non-IID and Global Long-Tailed Data

<!-- LaTeX target: IEEE Conference 6-8 pages (\documentclass[conference]{IEEEtran}) -->
<!-- Equations use standard LaTeX math; citations use BibTeX keys defined in the Appendix BibTeX block at the end of this file. -->
<!-- Items marked [TODO-exp] indicate planned multi-seed, baseline, or ablation runs not yet executed. -->

**Authors:** `[TODO-authors]`

---

## Abstract
<!-- \begin{abstract} -->
Federated learning (FL) deployments frequently encounter the compound challenge of client-level label skew (Non-IID partitions) and global long-tailed class imbalance, where tail classes constitute only a small fraction of total training samples across the network. Under standard Federated Averaging (FedAvg), weighting client updates proportionally to local dataset sizes ($n_i / N$) allows large, majority-dominated clients to dominate global parameter updates, severely degrading minority-class recognition. Existing remedies often modify local training objectives, synthesize features, or exchange distributional statistics, introducing extra computation on resource-constrained edge devices or additional communication overhead. We investigate **Cluster-then-Equalize (CTE)**, a purely server-side, two-phase aggregation scheme that leaves client local SGD and communication payloads completely unchanged. During a short warm-up phase, the server extracts the last linear classifier-layer updates ($0.33\%$ of model parameters), groups clients by update direction via Spherical K-Means with automated Kneedle elbow selection, and locks a consensus partition through an evidence-accumulation co-association matrix and average-linkage clustering. In subsequent rounds, the server performs two-level aggregation: sample-weighted averaging within each locked cluster ($n_i / N_k$) followed by equal weighting ($1 / K$) across clusters. On CIFAR-10 with a $20:1$ global long-tailed imbalance and Dirichlet Non-IID partitioning ($\alpha = 0.1$, $25$ clients), CTE improves overall balanced test accuracy from $69.14\%$ to $72.58\%$ ($+3.44\%$), Macro-F1 from $67.13\%$ to $72.13\%$ ($+5.00\%$), G-Mean from $62.53\%$ to $71.14\%$ ($+8.61\%$), and Minority Recall from $61.52\%$ to $71.58\%$ ($+10.06\%$, raising the rarest class from $13.0\%$ to $49.2\%$), at a modest $-3.18\%$ trade-off in Majority Recall. We also analyze effective class reweighting, secondary-class mis-clustering effects, and practical limitations including incompatibility with global Secure Aggregation. `[TODO-exp: update main metrics to mean ± std over ≥3 seeds]`
<!-- \end{abstract} -->

**Index Terms—** Federated learning, class imbalance, long-tailed recognition, Non-IID data, clustered aggregation, cosine similarity.

---

## I. Introduction
<!-- \section{Introduction}\label{sec:intro} -->

Federated learning (FL) enables distributed edge devices to collaboratively train a shared model while keeping raw data localized \cite{mcmahan2017communication}. In realistic cross-device and edge deployments, statistical heterogeneity manifests simultaneously at two levels: *(i)* **local Non-IID label skew**, where individual clients observe only a subset of classes shaped by user behavior or geographic context \cite{hsieh2020non, li2020federated}, and *(ii)* **global long-tailed class imbalance**, where total sample counts aggregated across all clients decay steeply from frequent head classes to rare tail classes \cite{wang2021addressing, shang2022federated}.

When both phenomena co-occur, standard Federated Averaging (FedAvg) \cite{mcmahan2017communication} suffers from a structural weighting bias. Because FedAvg aggregates client model updates $\Delta \theta_i^t$ with weights proportional to local sample counts $n_i / N$, clients holding abundant head-class data tend to possess larger local datasets and dominate the global update direction. Conversely, clients whose local data are concentrated in rare tail classes typically hold fewer samples and exert negligible influence on the aggregated gradient. In our CIFAR-10 experiment with a $20:1$ global imbalance ratio and Dirichlet $\alpha = 0.1$ partitioning across $25$ clients, Non-IID FedAvg achieves $76.76\%$ recall on majority classes (C0–C4) but only $13.0\%$ recall on the rarest class (Class 9), pulling the geometric mean of per-class recalls (G-Mean) down to $62.53\%$.

A wide range of methods have been proposed to address label skew and long-tailed distributions in FL, including local loss modification or logit calibration \cite{wang2021addressing, zhang2022federated}, client-side proximal or contrastive regularization \cite{li2020federated, li2021model}, control variates \cite{karimireddy2020scaffold}, and server-side classifier retraining with synthetic federated features \cite{shang2022federated}. While effective, client-side modifications increase computation or memory footprints on edge devices and require re-deploying client training pipelines, whereas auxiliary monitoring or feature-synthesis schemes introduce extra server optimization loops or additional transmitted statistics. Meanwhile, clustered FL frameworks \cite{sattler2020clustered, ghosh2020efficient, duan2022flexible} group clients with similar data distributions, yet typically train *separate personalized models* per cluster rather than producing a single class-balanced global model.

In this paper, we ask a focused question: *To what extent can global long-tailed bias under Non-IID FL be mitigated purely by reweighting server-side aggregation via directional client clustering, without altering client-side training or communication payloads?* Under extreme Non-IID partitioning, clients naturally specialize in small subsets of classes, and the direction of their final classifier-layer parameter updates reflects their underlying label composition. Grouping clients by update direction separates large head-class-dominated clients from smaller tail-class-enriched clients; equalizing cluster weights ($1/K$) at the server then amplifies underrepresented class clusters while compressing redundant majority-cluster contributions.

Our main contributions are summarized as follows:
1. **Zero-Client-Overhead Two-Level Server Aggregation:** We present **Cluster-then-Equalize (CTE)**, a server-side aggregation rule that preserves standard local SGD and identical communication payloads ($(\Delta \theta_i^t, n_i)$) at edge devices, combining sample-weighted intra-cluster averaging ($n_i / N_k$) with equal inter-cluster weighting ($1 / K$).
2. **Low-Cost Warm-Up Consensus Cluster Locking:** We design a two-phase schedule that restricts clustering overhead to a short warm-up window ($T_w = 15$ of $500$ rounds) operating solely on the last linear classifier layer ($0.33\%$ of parameters), using Spherical K-Means \cite{dhillon2001concept}, automated Kneedle elbow selection \cite{satopaa2011finding}, and evidence-accumulation consensus clustering \cite{fred2005combining} to lock a stable partition for the remainder of training.
3. **Quantitative Reweighting & Failure-Mode Analysis:** We formalize how CTE transforms effective class representation shares—reducing the effective global imbalance ratio on CIFAR-10-LT from $20.0:1$ to $6.0:1$ without label disclosure—and provide a transparent empirical diagnosis of head–tail recall trade-offs, secondary-class mis-clustering, and system limitations (including incompatibility with global Secure Aggregation \cite{bonawitz2017practical}).

---

## II. Related Work
<!-- \section{Related Work}\label{sec:related} -->

### A. Federated Learning under Non-IID Data
<!-- \subsection{Federated Learning under Non-IID Data} -->
Statistical heterogeneity causes local client optima to diverge from the global objective, inducing client drift in FedAvg \cite{mcmahan2017communication, hsieh2020non}. FedProx \cite{li2020federated} adds an $\ell_2$ proximal term on the client objective to bound local update drift. SCAFFOLD \cite{karimireddy2020scaffold} maintains server and client control variates to correct local gradient bias, but doubles uplink and downlink communication payloads. MOON \cite{li2021model} regularizes local representations via model-level contrastive learning against global and previous local models, increasing client forward-pass and memory costs. FedNova \cite{wang2020tackling} normalizes client updates by local step counts $\tau_i$ at the server to resolve objective inconsistency under variable local steps, but retains global sample-size weighting $n_i / N$ and therefore does not counteract global class imbalance. In addition, Hsieh et al. \cite{hsieh2020non} showed that Batch Normalization degrades severely under Non-IID FL due to mismatched local running statistics, motivating Group Normalization \cite{wu2018group} in federated vision backbones.

### B. Class-Imbalanced and Long-Tailed Federated Learning
<!-- \subsection{Class-Imbalanced and Long-Tailed Federated Learning} -->
In centralized learning, long-tailed datasets are commonly tackled via class-balanced reweighting, margin-based losses such as LDAM \cite{cao2019learning}, or post-hoc/training-time logit adjustment \cite{menon2021long}. Extending these techniques to FL is non-trivial because clients do not know the global class distribution and local distributions vary sharply across devices. Wang et al. \cite{wang2021addressing} proposed a server monitoring scheme using auxiliary data to estimate global class composition and broadcast a Ratio Loss to clients. FedLC \cite{zhang2022federated} calibrates local logits before softmax cross-entropy according to local class frequencies to reduce gradient deviation under label skew, requiring modified client loss functions. CReFF \cite{shang2022federated} identifies classifier bias as the primary bottleneck in heterogeneous long-tailed FL and optimizes synthetic federated features on the server to retrain the classifier head each round. Unlike Ratio Loss, FedLC, and CReFF, CTE requires neither auxiliary data, synthetic feature optimization, nor client loss modifications—relying strictly on reweighting raw client updates via directional clustering.

### C. Clustered Federated Learning and Fair Aggregation
<!-- \subsection{Clustered Federated Learning and Fair Aggregation} -->
Clustered FL partitions clients into homogeneous subgroups based on gradient or loss similarity. Sattler et al. \cite{sattler2020clustered} proposed CFL, recursively bipartitioning clients via cosine similarity of updates after global stationarity to train specialized multi-task models per cluster. Ghosh et al. \cite{ghosh2020efficient} introduced IFCA, alternating between broadcasting $K$ cluster models for local loss-based cluster assignment ($K\times$ downlink cost) and per-cluster aggregation. FlexCFL \cite{duan2022flexible} groups clients by optimization direction using singular value decomposition and supports dynamic client migration. Crucially, these clustered FL methods target *personalized multi-model* training, whereas CTE uses directional clustering solely as a *latent-distribution equalizer* to train a *single global model*. From a fairness perspective, Agnostic FL \cite{mohri2019agnostic} and $q$-FFL \cite{li2020fair} reweight clients with higher local losses to equalize device-level accuracy; CTE instead equalizes *cluster-level* update contributions ($1/K$) so that clusters representing minority classes are not drowned out by majority-class clusters.

---

## III. Problem Setup and Notation
<!-- \section{Problem Setup and Notation}\label{sec:setup} -->

### A. System Model and Notation
<!-- \subsection{System Model and Notation} -->
Consider a federated network of $M$ edge devices (clients) coordinated by a central server to train a single global classification model parameterized by $\theta \in \mathbb{R}^d$ over $C$ classes. Each client $i \in \{1, \dots, M\}$ holds a private local dataset $\mathcal{D}_i$ of size $n_i = |\mathcal{D}_i|$, with $n_{i,c}$ samples belonging to class $c \in \{0, \dots, C-1\}$ ($\sum_{c=0}^{C-1} n_{i,c} = n_i$). Let $N = \sum_{i=1}^{M} n_i$ denote the total training sample count across all clients, and $N^{(c)} = \sum_{i=1}^{M} n_{i,c}$ denote the global sample count of class $c$. Table I summarizes the notation used throughout this paper.

**Table I: Summary of Mathematical Notation**
<!-- \begin{table}[t] ... \label{tab:notation} -->

| Symbol | Definition |
|---|---|
| $M, C$ | Number of clients ($M = 25$) and number of classes ($C = 10$) |
| $d, d_{\text{cls}}$ | Total model parameters ($d = 768{,}298$) and final classifier-layer parameters ($d_{\text{cls}} = 2{,}570$) |
| $n_i, n_{i,c}$ | Total local samples and class-$c$ samples on client $i$ |
| $N, N^{(c)}$ | Global training samples ($N = \sum_{i=1}^M n_i$) and global class-$c$ samples ($N^{(c)} = \sum_{i=1}^M n_{i,c}$) |
| $T, T_w$ | Total communication rounds ($T = 500$) and warm-up clustering rounds ($T_w = 15$) |
| $\theta^t, \theta_i^{t+1}$ | Global model parameters at round $t$ and client $i$'s local model after round-$t$ training |
| $\Delta \theta_i^t$ | Client $i$'s full model update at round $t$, $\Delta \theta_i^t = \theta_i^{t+1} - \theta^t \in \mathbb{R}^d$ |
| $\hat{u}_i^t$ | $\ell_2$-normalized final classifier-layer sub-vector of $\Delta \theta_i^t$ ($\hat{u}_i^t \in \mathbb{S}^{d_{\text{cls}}-1}$) |
| $K^t, K$ | Elbow-selected cluster count at warm-up round $t$ and locked consensus cluster count ($K = 6$) |
| $C_k, N_k$ | Client index set of cluster $k$ and total cluster sample count ($N_k = \sum_{i \in C_k} n_i$) |
| $\bar{\Delta}_k^t, \Delta \theta_{\text{global}}^t$ | Intra-cluster weighted update of cluster $C_k$ and aggregated server model update |
| $\alpha, \text{IR}$ | Dirichlet Non-IID concentration ($\alpha = 0.1$) and global imbalance ratio ($\text{IR} = 20:1$) |
| $E, B, \eta$ | Local SGD epochs ($E = 2$), mini-batch size ($B = 64$), and learning rate ($\eta = 0.02$) |

### B. Compound Heterogeneity: Global Long-Tail + Non-IID Skew
<!-- \subsection{Compound Heterogeneity: Global Long-Tail and Non-IID Skew} -->
We study the setting where the global union of client datasets $\mathcal{D} = \bigcup_{i=1}^{M} \mathcal{D}_i$ exhibits a long-tailed label profile with global **Imbalance Ratio** defined as:

$$
\text{IR} = \frac{\max_{c} N^{(c)}}{\min_{c} N^{(c)}} \gg 1. \quad \text{<!-- \label{eq:ir} -->}
$$

Without loss of generality, classes are ordered by descending global frequency $N^{(0)} \ge N^{(1)} \ge \dots \ge N^{(C-1)}$, partitioning the label space into majority (head) classes $\mathcal{C}_{\text{maj}}$ and minority (tail) classes $\mathcal{C}_{\text{min}}$. Rather than observing IID slices of $\mathcal{D}$, clients receive disjoint Non-IID partitions generated by drawing per-class client proportions $p_c \sim \text{Dir}_M(\alpha)$ independently for each class $c$, with small concentration $\alpha$ (e.g., $\alpha = 0.1$). This produces both **label-distribution skew** (each client concentrates on $1$–$2$ dominant classes) and **quantity skew** ($n_i$ varies by more than an order of magnitude across clients).

![Fig. 2a: Global CIFAR-10 long-tailed training distribution (IR = 20:1)](./report_assets/fig_global_cifar10_imb.png)

![Fig. 2b: Non-IID Dirichlet (alpha = 0.1) sample distribution across 25 clients](./report_assets/fig_data_dist_25_global.png)

### C. Balanced Evaluation Metrics
<!-- \subsection{Balanced Evaluation Metrics} -->
Following standard long-tailed learning conventions \cite{cao2019learning, menon2021long, shang2022federated}, the global model is evaluated on a class-balanced test set $\mathcal{D}_{\text{test}}$ containing an equal number of test instances per class. Consequently, overall top-1 test accuracy coincides with **Balanced Accuracy**: $\text{Acc} = \frac{1}{C} \sum_{c=0}^{C-1} R_c$, where $R_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$ is the recall on class $c$. Because arithmetic averaging can mask severe collapse on individual tail classes when head-class recall is high, we jointly report:
- **Macro-F1:** $\frac{1}{C} \sum_{c=0}^{C-1} \frac{2 P_c R_c}{P_c + R_c}$, penalizing false-positive bias toward frequent classes;
- **G-Mean:** $\bigl(\prod_{c=0}^{C-1} R_c\bigr)^{1/C}$, the geometric mean of per-class recalls, which drops sharply whenever any single class suffers near-zero recall;
- **Majority Recall** ($\frac{1}{|\mathcal{C}_{\text{maj}}|} \sum_{c \in \mathcal{C}_{\text{maj}}} R_c$), **Minority Recall** ($\frac{1}{|\mathcal{C}_{\text{min}}|} \sum_{c \in \mathcal{C}_{\text{min}}} R_c$), and **Rarest-Class Recall** ($R_{C-1}$).

---

## IV. Proposed Method: Cluster-then-Equalize (CTE)
<!-- \section{Proposed Method: Cluster-then-Equalize}\label{sec:method} -->

### A. Overview and Motivation
<!-- \subsection{Overview and Motivation} -->
In standard FedAvg, at round $t$, each client $i$ initializes $\theta_i^{t,0} = \theta^t$, runs $E$ epochs of local mini-batch SGD on cross-entropy loss, and uploads its parameter update $\Delta \theta_i^t = \theta_i^{t+1} - \theta^t$ along with sample count $n_i$. The server updates $\theta^{t+1} = \theta^t + \sum_{i=1}^{M} \frac{n_i}{N} \Delta \theta_i^t$.

To understand why classifier updates encode client label distributions, consider the final linear classification layer with weight rows $\{w_c\}_{c=0}^{C-1}$ and biases $\{b_c\}_{c=0}^{C-1}$ producing logits $z_c = w_c^\top h + b_c$ from penultimate feature $h$. For a sample $(x, y)$, the gradient with respect to class-$c$ classifier parameters is $(p_c(x) - \mathbb{I}[y = c]) [h^\top, 1]^\top$. Accumulated over a local dataset $\mathcal{D}_i$ dominated by class $c^*$, positive target signals $\mathbb{I}[y = c^*]$ pull $\Delta w_{i, c^*}$ strongly in the positive feature direction while pushing absent classes $c \neq c^*$ negatively. Thus, two clients sharing the same dominant class(es) produce angularly aligned classifier-layer updates regardless of differences in total sample counts $n_i$, whereas clients specializing in disjoint classes yield nearly orthogonal or opposing directions.

CTE exploits this property through a two-phase server workflow (Fig. 1):
- **Phase 1 — Warm-Up Clustering & Consensus Locking ($t = 1, \dots, T_w$):** In each warm-up round, the server clusters clients on the unit hypersphere using only the final classifier-layer update sub-vectors, accumulates pairwise co-cluster evidence across rounds, and applies two-level aggregation using the current round's clusters. At $t = T_w$, the server locks a fixed consensus partition $\{C_1, \dots, C_K\}$.
- **Phase 2 — Locked-Cluster Two-Level Aggregation ($t = T_w + 1, \dots, T$):** Clustering is disabled; the server reuses the locked clusters $\{C_1, \dots, C_K\}$ to perform intra-cluster sample-weighted averaging followed by inter-cluster equal averaging ($1/K$).

<!-- Fig. 1: Combined two-phase pipeline diagram (TikZ-ready flowchart) -->
```mermaid
flowchart TD
    subgraph Edge["Edge Devices (Unchanged across Phase 1 & Phase 2)"]
        direction LR
        G["Receive global model θ^t"] --> SGD["Local SGD (E epochs)"] --> Up["Upload (Δθ_i^t, n_i)"]
    end

    subgraph Server["Central Server: Two-Phase Cluster-then-Equalize (CTE)"]
        direction TB
        Chk{"Round t ≤ T_w ?"}
        Chk -- "Yes (Phase 1: Warm-Up)" --> Ext["Extract & L2-normalize final classifier update û_i^t"]
        Ext --> SKM["Spherical K-Means + Kneedle Elbow (k ∈ [2, K_max])"]
        SKM --> CoA["Update co-association matrix A; at t = T_w lock K clusters via Average-Linkage"]
        Chk -- "No (Phase 2: Locked)" --> Reuse["Reuse locked consensus partition {C_1, ..., C_K}"]
        CoA --> Agg["Two-Level Aggregation: Intra-cluster weighted (n_i / N_k) → Inter-cluster equal (1 / K)"]
        Reuse --> Agg
        Agg --> Next["Update global model θ^{t+1} = θ^t + Δθ_global^t"]
    end

    Edge --> Chk
```
*Fig. 1. Overview of the two-phase Cluster-then-Equalize (CTE) pipeline. Edge devices execute standard local SGD with zero protocol changes; directional clustering on final classifier updates runs only during the first $T_w$ warm-up rounds.*

### B. Phase 1: Classifier-Subspace Spherical K-Means and Consensus Locking
<!-- \subsection{Phase 1: Classifier-Subspace Spherical K-Means and Consensus Locking} -->

1) **Classifier Update Extraction and $\ell_2$ Normalization:** Let $\Pi_{\text{cls}}: \mathbb{R}^d \to \mathbb{R}^{d_{\text{cls}}}$ denote the coordinate projection extracting the weight matrix and bias vector of the final linear classification layer. For MediumCNN ($256 \to 10$), $d_{\text{cls}} = 256 \times 10 + 10 = 2{,}570$, representing just $0.33\%$ of the full parameter vector ($d = 768{,}298$). For each client $i$ at round $t \le T_w$, the server computes the unit directional vector:

$$
\hat{u}_i^t = \frac{\Pi_{\text{cls}}(\Delta \theta_i^t)}{\max\bigl(\|\Pi_{\text{cls}}(\Delta \theta_i^t)\|_2,\, \varepsilon\bigr)}, \quad \varepsilon = 10^{-12}. \quad \text{<!-- \label{eq:unit_vec} -->}
$$

Normalizing to the unit sphere $\mathbb{S}^{d_{\text{cls}}-1}$ removes magnitude differences caused by varying local step counts ($\lceil n_i / B \rceil$ batches per epoch), isolating label-driven directional similarity.

2) **Spherical K-Means with Kneedle Elbow Selection:** Because the true number of latent client groups is unknown a priori, at each warm-up round $t \le T_w$ the server evaluates candidate cluster counts $k \in \{2, \dots, K_{\max}\}$, where $K_{\max} = \min(15, M)$. For each $k$, Spherical K-Means \cite{dhillon2001concept} (with $n_{\text{init}} = 10$ random restarts) partitions $\{\hat{u}_i^t\}_{i=1}^M$ into $k$ clusters with unit centroids $\{\mu_1, \dots, \mu_k\} \subset \mathbb{S}^{d_{\text{cls}}-1}$ by minimizing total cosine inertia:

$$
J^t(k) = \min_{z^t,\, \{\mu_m\}_{m=1}^k} \sum_{i=1}^{M} \bigl(1 - \langle \hat{u}_i^t, \mu_{z_i^t} \rangle\bigr), \quad \text{s.t. } \|\mu_m\|_2 = 1. \quad \text{<!-- \label{eq:skmeans} -->}
$$

To select $K^t$ automatically without manual threshold tuning, we apply the geometric Kneedle criterion \cite{satopaa2011finding}: the curve $\{(k, J^t(k))\}_{k=2}^{K_{\max}}$ is min–max normalized onto $[0, 1]^2$ as $\{(\tilde{k}, \tilde{J}^t(k))\}$, and $K^t$ is chosen as the candidate maximizing perpendicular Euclidean distance to the chord connecting $(\tilde{2}, \tilde{J}^t(2))$ and $(\tilde{K}_{\max}, \tilde{J}^t(K_{\max}))$.

3) **Evidence-Accumulation Consensus Locking:** Individual early-round clusterings fluctuate due to random mini-batch sampling, data augmentation, and evolving feature representations. Following the Evidence Accumulation Clustering (EAC) principle \cite{fred2005combining}, the server maintains a cumulative co-association matrix $A \in [0, 1]^{M \times M}$ over the $T_w$ warm-up rounds:

$$
A_{ij} = \frac{1}{T_w} \sum_{t=1}^{T_w} \mathbb{I}\bigl[z_i^t = z_j^t\bigr], \quad \forall i, j \in \{1, \dots, M\}. \quad \text{<!-- \label{eq:coassoc} -->}
$$

At the conclusion of round $T_w$:
- The locked cluster count $K$ is set to the **mode** (most frequent value) of the warm-up sequence $(K^1, \dots, K^{T_w})$, breaking ties in favor of the most recently occurring tied value.
- Starting from $M$ singleton clusters, **hierarchical agglomerative clustering with average linkage** iteratively merges the pair of clusters $(C_a, C_b)$ maximizing mean pairwise co-association:

$$
\mathcal{S}(C_a, C_b) = \frac{1}{|C_a|\,|C_b|} \sum_{i \in C_a} \sum_{j \in C_b} A_{ij}, \quad \text{<!-- \label{eq:avg_linkage} -->}
$$

until exactly $K$ disjoint clusters $\{C_1, \dots, C_K\}$ remain. Locking $\{C_1, \dots, C_K\}$ after $T_w$ prevents late-stage cluster switching when majority-class gradients saturate and ensures stationary aggregation weights for the remaining $T - T_w$ rounds.

### C. Phase 2: Two-Level Aggregation and Effective Class Reweighting
<!-- \subsection{Phase 2: Two-Level Aggregation and Effective Class Reweighting} -->
Given round-$t$ partition $\{C_1^t, \dots, C_{K^t}^t\}$ during warm-up ($t \le T_w$) or the locked consensus partition $\{C_1, \dots, C_K\}$ thereafter ($t > T_w$), the server aggregates the *full* model updates $\{\Delta \theta_i^t\}_{i=1}^M \subset \mathbb{R}^d$ in two levels:

1. **Level 1 (Intra-Cluster Sample-Weighted Averaging):** Within each cluster $C_k$ of total sample size $N_k = \sum_{i \in C_k} n_i$, clients share similar class distributions; weighting by $n_i / N_k$ reduces gradient variance by trusting larger datasets over noisy tiny shards:

$$
\bar{\Delta}_k^t = \sum_{i \in C_k} \frac{n_i}{N_k} \Delta \theta_i^t. \quad \text{<!-- \label{eq:intra} -->}
$$

2. **Level 2 (Inter-Cluster Equal Averaging):** Across the $K$ distinct directional clusters, the server assigns equal weight $1 / K$ regardless of total cluster sample volume $N_k$:

$$
\Delta \theta_{\text{global}}^t = \frac{1}{K} \sum_{k=1}^{K} \bar{\Delta}_k^t = \sum_{k=1}^{K} \sum_{i \in C_k} \underbrace{\frac{1}{K} \cdot \frac{n_i}{N_k}}_{w_i^{\text{CTE}}} \Delta \theta_i^t, \qquad \theta^{t+1} = \theta^t + \Delta \theta_{\text{global}}^t. \quad \text{<!-- \label{eq:inter} -->}
$$

Algorithm 1 summarizes the complete server and client execution.

```text
Algorithm 1: Cluster-then-Equalize (CTE) Federated Learning
------------------------------------------------------------------------
Input: Initial model θ^1, clients M, total rounds T, warm-up rounds T_w,
       max clusters K_max, local epochs E, batch size B, learning rate η.
Output: Final global model θ^{T+1}.

1: Initialize co-association accumulators S ← 0_{M×M}, H ← []
2: for round t = 1, 2, ..., T do
3:     Server broadcasts θ^t to all M clients
4:     for each client i ∈ {1, ..., M} in parallel do
5:         θ_i^{t+1} ← LocalSGD(θ^t, D_i; E, B, η)
6:         Client uploads (Δθ_i^t = θ_i^{t+1} - θ^t, n_i) to server
7:     end for
8:     if t ≤ T_w then                                  // Phase 1: Warm-Up
9:         Extract & L2-normalize û_i^t = Π_cls(Δθ_i^t) / ||Π_cls(Δθ_i^t)||_2
10:        (K^t, z^t) ← KneedleSphericalKMeans({û_i^t}_{i=1}^M, K_max)
11:        Append K^t to H; update S_{ij} ← S_{ij} + I[z_i^t == z_j^t]
12:        Form temporary round clusters {C_1^t, ..., C_{K^t}^t} from z^t
13:        if t == T_w then
14:            K ← ModeWithLatestTieBreak(H);  A ← S / T_w
15:            {C_1, ..., C_K} ← AverageLinkage(A, target_clusters=K)
16:        end if
17:    else                                             // Phase 2: Locked
18:        Use locked partition {C_1^t, ..., C_{K^t}^t} ← {C_1, ..., C_K}
19:    end if
20:    for k = 1, ..., K^t do
21:        N_k ← ∑_{i ∈ C_k^t} n_i
22:        Δ̄_k^t ← ∑_{i ∈ C_k^t} (n_i / N_k) Δθ_i^t     // Intra-cluster
23:    end for
24:    θ^{t+1} ← θ^t + (1 / K^t) ∑_{k=1}^{K^t} Δ̄_k^t    // Inter-cluster
25: end for
26: return θ^{T+1}
```

**Proposition 1 (Effective Class Representation Share).** *Suppose each client's update is approximated by the empirical average of per-sample updates on $\mathcal{D}_i$. Under any aggregation rule with nonnegative client weights $\{w_i\}_{i=1}^M$ summing to $1$, the effective representation share assigned to class $c \in \{0, \dots, C-1\}$ is $\tilde{\pi}_c = \sum_{i=1}^{M} w_i \frac{n_{i,c}}{n_i}$, satisfying $\sum_{c=0}^{C-1} \tilde{\pi}_c = 1$. In particular:*
1. *Under FedAvg ($w_i^{\text{FedAvg}} = n_i / N$), $\tilde{\pi}_c^{\text{FedAvg}} = N^{(c)} / N$, preserving the full global imbalance ratio $\text{IR} = \max_c N^{(c)} / \min_c N^{(c)}$.*
2. *Under CTE ($w_i^{\text{CTE}} = \frac{1}{K} \frac{n_i}{N_k}$ for $i \in C_k$), client $i$'s FedAvg weight is scaled by the cluster amplification factor $\rho_k = \frac{N / K}{N_k}$, and class $c$'s effective share becomes:*

$$
\tilde{\pi}_c^{\text{CTE}} = \frac{1}{K} \sum_{k=1}^{K} \frac{N_k^{(c)}}{N_k}, \quad \text{where } N_k^{(c)} = \sum_{i \in C_k} n_{i,c}. \quad \text{<!-- \label{eq:eff_share} -->}
$$

*Proof.* Substituting $w_i^{\text{CTE}} = \frac{1}{K} \frac{n_i}{N_k}$ for $i \in C_k$ into $\tilde{\pi}_c = \sum_{k=1}^{K} \sum_{i \in C_k} w_i \frac{n_{i,c}}{n_i}$ cancels $n_i$, yielding $\frac{1}{K} \sum_{k=1}^{K} \frac{1}{N_k} \sum_{i \in C_k} n_{i,c} = \frac{1}{K} \sum_{k=1}^{K} \frac{N_k^{(c)}}{N_k}$. Summing over $c$ gives $\frac{1}{K} \sum_{k=1}^{K} \frac{\sum_c N_k^{(c)}}{N_k} = \frac{1}{K} \sum_{k=1}^{K} 1 = 1$. Finally, $\frac{w_i^{\text{CTE}}}{w_i^{\text{FedAvg}}} = \frac{N / K}{N_k} = \rho_k$. $\square$

Proposition 1 clarifies both when CTE helps and when it does not: whenever Non-IID label skew isolates minority classes into smaller clusters ($N_k < N / K$, so $\rho_k > 1$) while concentrating majority classes into larger clusters ($N_k > N / K$, so $\rho_k < 1$), $\tilde{\pi}_c^{\text{CTE}} > \tilde{\pi}_c^{\text{FedAvg}}$ for tail classes without requiring clients to reveal $n_{i,c}$. Conversely, if partitions are IID ($N_k^{(c)} / N_k \approx N^{(c)} / N$ for all $k$), then $\tilde{\pi}_c^{\text{CTE}} \approx N^{(c)} / N$, reducing CTE to standard FedAvg.

### D. Complexity and Privacy Considerations
<!-- \subsection{Complexity and Privacy Considerations} -->
- **Communication & Client Compute:** Clients transmit the exact same tuple $(\Delta \theta_i^t, n_i)$ and run the exact same local SGD loop as FedAvg ($+0\%$ communication payload, $+0\%$ edge compute and memory).
- **Server Compute:** Post-warm-up rounds ($t > T_w$) require only $O(M d)$ weighted vector additions, identical to FedAvg. During the $T_w$ warm-up rounds, Spherical K-Means over $k \in \{2, \dots, K_{\max}\}$ adds $O\bigl(n_{\text{init}} I_{\max} M d_{\text{cls}} K_{\max}^2\bigr)$ floating-point operations per round, plus $O(M^3)$ once at $t = T_w$ for average-linkage merging. Because $M = 25$ and $d_{\text{cls}} = 2{,}570$ ($0.33\%$ of $d$), warm-up clustering takes negligible wall-clock time relative to client training.
- **Privacy (Secure Aggregation Trade-off):** Unlike FedAvg, which allows cryptographic Secure Aggregation (SecAgg) \cite{bonawitz2017practical} to hide individual client updates $\Delta \theta_i^t$ from the server, CTE requires the server to observe individual classifier updates $\Pi_{\text{cls}}(\Delta \theta_i^t)$ during warm-up to compute pairwise cosine similarities, and aggregates per cluster thereafter. While raw data and explicit label histograms $n_{i,c}$ remain local, global SecAgg across all $M$ clients cannot be applied directly (at best, intra-cluster SecAgg could be applied in Phase 2 for sufficiently large clusters).

---

## V. Experiments
<!-- \section{Experiments}\label{sec:experiments} -->

### A. Experimental Setup
<!-- \subsection{Experimental Setup} -->
1) **Dataset and Partitioning:** We evaluate on CIFAR-10 ($32 \times 32$ RGB images, $C = 10$ classes) configured with a **$20:1$ Global Long-Tailed Imbalance** across $N = 25{,}050$ training samples: class sample counts are $N^{(0..9)} = [5000, 5000, 4500, 3500, 2500, 1800, 1200, 800, 500, 250]$, where Majority classes (C0–C4) account for $20{,}500$ samples ($81.84\%$) and Minority classes (C5–C9) account for $4{,}550$ samples ($18.16\%$) (Fig. 2a). For Non-IID experiments, the imbalanced training set is partitioned across $M = 25$ clients using a symmetric Dirichlet distribution with $\alpha = 0.1$ (minimum $100$ samples per client), yielding severe label skew ($1$–$2$ dominant classes per client) and sample-size skew ranging from $\min_i n_i = 139$ to $\max_i n_i = 3{,}614$ (mean $1{,}002$; Fig. 2b). As an upper-bound reference without Non-IID client drift, we also construct an **IID partition** that divides the same $25{,}050$ imbalanced samples evenly across the $25$ clients ($1{,}002$ samples/client, each preserving the global $20:1$ ratio). Evaluation uses the standard balanced CIFAR-10 test set ($10{,}000$ images, $1{,}000$ per class).

2) **Model Architecture and Training Protocol:** All methods share the exact same random initialization, mini-batch seed schedule, and backbone architecture (**MediumCNN**, $d = 768{,}298$ parameters). Following federated normalization best practices \cite{hsieh2020non, wu2018group}, Batch Normalization is replaced with Group Normalization (`GN` with $8$ groups): four $3 \times 3$ convolutional blocks (`3→32`, `32→64→MaxPool(2)`, `64→128→MaxPool(2)`, `128→128→MaxPool(2)`, each with `GN(8)` and `ReLU`), followed by a two-layer classifier (`Flatten(2048) → Linear(2048, 256) → ReLU → Linear(256, 10)`). Clients train with full participation ($25 / 25$ clients per round) for $T = 500$ communication rounds using local SGD ($E = 2$ local epochs, batch size $B = 64$, constant learning rate $\eta = 0.02$, momentum $0.5$, $\ell_2$ weight decay $5 \times 10^{-4}$, gradient norm clipping at $5.0$) and standard on-device CIFAR augmentation (`RandomCrop(32, padding=4, reflect)` and `RandomHorizontalFlip`). For CTE, we set warm-up length $T_w = 15$ and candidate range $k \in \{2, \dots, 15\}$.

3) **Compared Methods:**
- **IID FedAvg (Reference Upper Bound):** Standard FedAvg \cite{mcmahan2017communication} on the IID $20:1$ global-imbalanced partition (isolates the effect of Non-IID label skew).
- **Non-IID FedAvg:** Standard sample-weighted FedAvg ($n_i / N$) on the Dirichlet $\alpha = 0.1$ partition.
- **CTE (Ours):** Proposed two-phase Spherical K-Means + consensus locking + two-level (`Weighted` intra-cluster, `Equal 1/K` inter-cluster) aggregation on the identical Non-IID partition.
- `[TODO-exp: External Baselines on identical setup — FedProx (μ ∈ {0.01, 0.1}), FedLC (client logit calibration), and IFCA / CFL / FedNova]`.

### B. Warm-Up Clustering and Effective Reweighting Analysis
<!-- \subsection{Warm-Up Clustering and Effective Reweighting Analysis} -->
Across the $T_w = 15$ warm-up rounds, Kneedle elbow selection chooses $K^t \in [5, 8]$ per round, locking a consensus partition of **$K = 6$ clusters** from Round 16 through Round 500. Fig. 3 illustrates the sample volume, normalized class composition, and client-level membership of the six locked clusters.

![Fig. 3a: Total samples and 100% normalized class breakdown across the 6 locked clusters](./report_assets/fig_clusters_6_dist.png)

![Fig. 3b: All 25 clients re-ordered and grouped into the 6 locked clusters](./report_assets/fig_clusters_25_grouped.png)

**Cluster Specialization and Amplification:** The locked partition separates majority-heavy and minority-enriched clients with a $12.5\times$ cluster-size disparity ($745$ to $9{,}307$ samples):
- **Cluster 2** ($5$ clients `[1, 2, 5, 18, 24]`, $N_2 = 9{,}307$, $37.2\%$ of data): Concentrates head classes **C0 ($52.9\%$)** and **C1 ($33.0\%$)**. Under equal $1/6$ ($16.7\%$) server weighting, its amplification factor is $\rho_2 = 0.45\times$.
- **Cluster 1** ($6$ clients `[0, 3, 6, 7, 9, 23]`, $N_1 = 5{,}727$, $22.9\%$): Dominated by **C2 ($74.2\%$)** with secondary C5 ($19.2\%$); compressed by $\rho_1 = 0.73\times$.
- **Cluster 5** ($5$ clients `[10, 11, 15, 20, 21]`, $N_5 = 3{,}980$, $15.9\%$): Dominated by **C3 ($76.0\%$)** alongside C6 ($13.7\%$) and C4 ($8.3\%$); $\rho_5 = 1.05\times$.
- **Cluster 3** ($2$ clients `[4, 13]`, $N_3 = 3{,}649$, $14.6\%$): Pairs **C1 ($51.5\%$)** and **C4 ($43.5\%$)**; $\rho_3 = 1.14\times$.
- **Cluster 4** ($4$ clients `[8, 14, 16, 17]`, $N_4 = 1{,}642$, $6.6\%$): Strongly minority-enriched ($83.9\%$ of samples belong to C5–C9), comprising **C5 ($40.9\%$)**, **C6 ($22.8\%$)**, C4 ($12.7\%$), and **C9 ($11.8\%$ — capturing $194 / 250 = 77.6\%$ of all Class 9 training samples)**; amplified by **$\rho_4 = 2.54\times$**.
- **Cluster 6** ($3$ clients `[12, 19, 22]`, $N_6 = 745$, $3.0\%$): Smallest tail cluster ($69.1\%$ in C5–C9), concentrating **C7 ($54.8\%$)**, **C4 ($26.4\%$)**, and **C8 ($10.1\%$)**; amplified by **$\rho_6 = 5.60\times$**.

**Table II: Empirical Verification of Proposition 1 — Effective Class Representation Share ($\tilde{\pi}_c$) and Per-Class Recall (Round 500)**
<!-- \begin{table*}[t] ... \label{tab:eff_weights} -->

| Class | Global Train Samples $N^{(c)}$ | FedAvg Share $\pi_c^{\text{FedAvg}}$ | CTE Effective Share $\tilde{\pi}_c^{\text{CTE}}$ | Reweighting Ratio | Non-IID FedAvg Recall | CTE (Ours) Recall | IID FedAvg Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C0 (plane)** | 5,000 | 19.96% | 9.21% | $0.46\times$ | 88.7% | 79.9% | 94.2% |
| **C1 (car)** | 5,000 | 19.96% | 14.28% | $0.72\times$ | 97.8% | 94.9% | 97.6% |
| **C2 (bird)** | 4,500 | 17.96% | 13.79% | $0.77\times$ | 66.1% | 60.8% | 84.1% |
| **C3 (cat)** | 3,500 | 13.97% | 14.09% | $1.01\times$ | 59.5% | 50.6% | 78.7% |
| **C4 (deer)** | 2,500 | 9.98% | 15.58% | $1.56\times$ | 71.7% | **81.7%** | 83.2% |
| **C5 (dog)** | 1,800 | 7.19% | 10.14% | $1.41\times$ | 60.9% | **73.6%** | 69.2% |
| **C6 (frog)** | 1,200 | 4.79% | 6.78% | $1.41\times$ | **80.0%** | 78.0% | 79.3% |
| **C7 (horse)** | 800 | 3.19% | 10.56% | $3.31\times$ | 74.0% | **76.1%** | 75.5% |
| **C8 (ship)** | 500 | 2.00% | 2.97% | $1.49\times$ | 79.7% | **81.0%** | 72.4% |
| **C9 (truck)** | 250 | 1.00% | 2.61% | $2.61\times$ | 13.0% | **49.2%** | 54.7% |
| **Effective IR ($\max / \min$)** | **20.0 : 1** | **20.0 : 1** | **6.0 : 1** | — | — | — | — |

Table II empirically confirms Proposition 1: CTE reduces the effective global class imbalance ratio from **$20.0:1$** ($19.96\% / 1.00\%$) to **$6.0:1$** ($15.58\% / 2.61\%$), boosting Class 9's effective update share by $2.61\times$ and Class 7's by $3.31\times$ while halving Class 0's share ($0.46\times$).

**Secondary-Class Bridging Effects:** Because $K = 6 < 10$ classes, distinct classes necessarily co-habit certain clusters, occasionally driven by secondary local classes during the $15$ warm-up rounds:
1. *Client 13* ($n_{13} = 1{,}980$: $79.95\%$ C4, $11.62\%$ C1) co-occurred in $12/15$ ($80\%$) warm-up rounds with *Client 4* ($98.8\%$ C1) due to its $230$-sample C1 secondary component, forming Cluster 3 (`[4, 13]`).
2. Small C6/C4 clients *11, 20, and 21* clustered tightly together during warm-up ($80\%$–$87\%$ pairwise co-association), and because *Client 20* ($26.6\%$ C3) and *Client 21* ($16.4\%$ C3) carry substantial C3 secondary data, average-linkage merged the entire triad `[11, 20, 21]`—transitively pulling *Client 11* ($82.1\%$ C6, only $2.4\%$ C3)—into the large C3 cluster (`[10, 15]`) to form Cluster 5. Because Client 10 and Client 15 hold $2{,}841$ samples ($71.4\%$ of Cluster 5), intra-cluster sample weighting ($n_i / N_5$) diluted C6's amplification on Clients 11 and 20, explaining why C6 is the only minority class whose recall did not increase ($80.0\% \to 78.0\%$).

### C. Main Convergence and Classification Results
<!-- \subsection{Main Convergence and Classification Results} -->
Fig. 4 plots test accuracy and test cross-entropy loss across all $500$ rounds, and Table III reports both final Round-500 metrics and last-10-round averages (Rounds 491–500) to account for late-round stochastic fluctuations.

![Fig. 4: Test Accuracy and Test Cross-Entropy Loss over 500 communication rounds](./report_assets/fig_results_25_global.png)

**Table III: Main Classification Performance on CIFAR-10 Global Long-Tail ($\text{IR} = 20:1$, $M = 25$, $T = 500$)**
<!-- \begin{table*}[t] ... \label{tab:main_results} -->

| Method | Partition | Acc @R500 (BalAcc) | Acc (Last-10 Mean±Std) | Test Loss @R500 | Loss (Last-10 Mean±Std) | Macro-F1 | G-Mean | Minority Recall (C5–C9) | Majority Recall (C0–C4) | Class 9 Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IID FedAvg** *(Upper Ref.)* | IID (20:1) | 78.89% | 79.28 ± 0.28% | 0.7039 | 0.6823 ± 0.0145 | 78.86% | 77.97% | 70.22% | 87.56% | 54.7% |
| **Non-IID FedAvg** | Dir($0.1$) | 69.14% | 68.52 ± 0.37% | 1.0341 | 1.0530 ± 0.0143 | 67.13% | 62.53% | 61.52% | **76.76%** | 13.0% |
| **FedProx** \cite{li2020federated} | Dir($0.1$) | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| **FedLC** \cite{zhang2022federated} | Dir($0.1$) | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| **IFCA / CFL** \cite{ghosh2020efficient, sattler2020clustered} | Dir($0.1$) | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| **CTE (Ours)** | Dir($0.1$) | **72.58%** | **72.45 ± 0.22%** | **0.8091** | **0.8172 ± 0.0100** | **72.13%** | **71.14%** | **71.58%** | 73.58% | **49.2%** |

*Note: Bold denotes the best result among Non-IID methods. `[TODO-exp: replace single-seed values with mean ± std across ≥3 independent random seeds]`.*

1) **Convergence Dynamics (Fig. 4):** During the $15$-round warm-up and early representation-learning stages (up to Round 90), CTE tracks closely with or slightly trails Non-IID FedAvg in top-1 accuracy ($43.66\%$ vs. $44.24\%$ at Round 15; $53.29\%$ vs. $53.58\%$ at Round 40), as suppressing head-class updates initially slows majority-class fitting. From Round 97 onward, CTE consistently outperforms Non-IID FedAvg through Round 500, reaching **$72.58\%$** final accuracy ($+3.44\%$ over Non-IID FedAvg at Round 500, and **$+3.93\%$** on the last-10-round average: $72.45\%$ vs. $68.52\%$, peaking at $72.97\%$ @R498). Meanwhile, CTE achieves a lower balanced test cross-entropy loss than Non-IID FedAvg from Round 4 all the way to Round 500 ($0.8091$ vs. $1.0341$; minimum $0.7958$ @R498), approaching IID FedAvg ($0.7039$) because higher tail-class probabilities prevent extreme $-\log p(y_{\text{true}})$ penalties on balanced test samples.

![Fig. 5: Per-class recall (C0–C9) and imbalanced summary metrics at Round 500](./report_assets/fig_recall_25_cnn.png)

2) **Majority–Minority Trade-Off and Tail Recovery (Fig. 5):** Under Non-IID FedAvg, the $6.61\%$ gap between Overall Accuracy ($69.14\%$) and G-Mean ($62.53\%$) stems from near-collapse on Class 9 ($13.0\%$ recall). By amplifying minority-rich clusters (Clusters 4 and 6), CTE lifts Class 9 recall by **$+36.2$ percentage points** ($13.0\% \to 49.2\%$, approaching IID FedAvg's $54.7\%$) and increases Minority Recall (C5–C9) from $61.52\%$ to **$71.58\%$** ($+10.06\%$), exceeding even the IID FedAvg baseline ($70.22\%$, which still inherits the $20:1$ global prior). This gain comes at a moderate $-3.18\%$ reduction in Majority Recall ($76.76\% \to 73.58\%$, concentrated in C0–C3). Because recall is distributed much more evenly across all $10$ classes, CTE's Overall Accuracy ($72.58\%$), Macro-F1 ($72.13\%$), and G-Mean ($71.14\%$) align within $1.44$ percentage points of one another.

### D. Ablation and Sensitivity Studies `[TODO-exp]`
<!-- \subsection{Ablation and Sensitivity Studies} -->
To isolate the contribution of each design choice in CTE, Table IV outlines the ablation suite comparing intra-cluster weighting, inter-cluster weighting, and warm-up locking.

**Table IV: Ablation Study on Aggregation Weighting and Cluster Locking (`[TODO-exp]`)**
<!-- \begin{table}[t] ... \label{tab:ablation} -->

| Variant | Intra-Cluster | Inter-Cluster | Cluster Schedule | Overall Acc | Macro-F1 | G-Mean | Minority Recall | Majority Recall |
|---|---|---|---|---:|---:|---:|---:|---:|
| Non-IID FedAvg | $n_i / N_k$ | $N_k / N$ *(reduces to $n_i/N$)* | None | 69.14% | 67.13% | 62.53% | 61.52% | **76.76%** |
| Uniform-Client FedAvg | $1 / |C_k|$ | $|C_k| / M$ *(reduces to $1/M$)* | None | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| CTE w/ Uniform Intra | $1 / |C_k|$ | $1 / K$ | Locked @R15 | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| CTE w/ Power Inter ($\gamma = 0.5$) | $n_i / N_k$ | $\propto N_k^{0.5}$ | Locked @R15 | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| CTE w/o Consensus Lock | $n_i / N_k$ | $1 / K^t$ | Re-cluster every round | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| CTE w/ Full-Model Cosine | $n_i / N_k$ | $1 / K$ | All $d$ params, Locked @R15 | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` | `[TODO-exp]` |
| **CTE (Full)** | $n_i / N_k$ | $1 / K$ | Classifier-only, Locked @R15 | **72.58%** | **72.13%** | **71.14%** | **71.58%** | 73.58% |

**Sensitivity Analysis (`[TODO-exp]`):**
- *Warm-up duration $T_w \in \{5, 15, 30, 50\}$:* Quantifies cluster stability (Adjusted Rand Index of locked clusters) vs. server compute overhead.
- *Fixed $K \in \{4, 6, 8, 10\}$ vs. Kneedle Elbow:* Tests whether setting $K = C = 10$ reduces secondary-class bridging (Clients 11/20/21 and Client 13) compared to automatic elbow selection ($K = 6$).
- *Heterogeneity & Imbalance Sweep:* Dirichlet $\alpha \in \{0.05, 0.1, 0.5, 1.0\}$ and global $\text{IR} \in \{1:1, 10:1, 20:1, 50:1\}$, explicitly testing the globally balanced boundary case ($\text{IR} = 1:1$).
- *Additional Benchmark:* `[TODO-exp: CIFAR-100-LT or Fashion-MNIST-LT]`.

### E. System Cost–Benefit Summary
<!-- \subsection{System Cost-Benefit Summary} -->
Table V contrasts FedAvg and CTE across operational system dimensions.

**Table V: System Cost–Benefit Comparison between Standard FedAvg and CTE**
<!-- \begin{table*}[t] ... \label{tab:cost_benefit} -->

| Dimension | Standard FedAvg | Cluster-then-Equalize (CTE) | Practical Assessment |
|---|---|---|---|
| **Communication Bandwidth** | Uploads $(\Delta \theta_i^t, n_i)$, downloads $\theta^t$ | Identical to FedAvg ($+0\%$ payload, no label metadata) | No communication drawback |
| **Edge Device Compute & Memory** | Standard local SGD ($E$ epochs) | Identical to FedAvg ($+0\%$ FLOPs, $+0\%$ memory) | Ideal for resource-constrained edge devices |
| **Server Compute** | Single-level weighted sum $O(M d)$ per round | $+O(n_{\text{init}} I_{\max} M d_{\text{cls}} K_{\max}^2)$ in $T_w = 15$ warm-up rounds ($d_{\text{cls}} = 0.0033\,d$); $O(M d)$ for rounds $16$–$500$ | Negligible overhead confined to first $3\%$ of rounds |
| **Hyperparameters** | None beyond local SGD | Warm-up length $T_w$ ($15$) and max clusters $K_{\max}$ ($15$) | Sensitive to locking too early if initial gradients are noisy |
| **Privacy (Secure Aggregation)** | Compatible with global SecAgg \cite{bonawitz2017practical} | Server inspects individual $\Pi_{\text{cls}}(\Delta \theta_i^t)$ in warm-up and aggregates per cluster | **Drawback:** Incompatible with global SecAgg across all clients |
| **Convergence & Accuracy** | Fast initial head-class fit; severe tail collapse on Non-IID ($13.0\%$ C9 recall, $69.14\%$ Acc) | Slightly slower first $\sim 90$ rounds; $+3.44\%$ Acc, $+10.06\%$ Minority Recall, $+8.61\%$ G-Mean ($49.2\%$ C9 recall) | Trades $-3.18\%$ Majority Recall for substantial tail recovery; still $-6.31\%$ below IID upper bound |

---

## VI. Discussion and Limitations
<!-- \section{Discussion and Limitations}\label{sec:limitations} -->

While CTE substantially narrows the tail-class performance gap without modifying client devices, several limitations warrant transparent discussion:

1. **Residual Gap to IID and Head–Tail Trade-Off:** Although CTE surpasses IID FedAvg on Minority Recall ($71.58\%$ vs. $70.22\%$), its overall accuracy ($72.58\%$) remains $6.31\%$ below the IID upper bound ($78.89\%$), and Majority Recall decreases by $3.18\%$ relative to Non-IID FedAvg. Equalizing cluster weights rebalances *server aggregation*, but cannot eliminate *local representation drift* inside convolutional layers trained on $1$–$2$ classes per client.
2. **Imperfect Warm-Up Clustering ($K < C$ and Secondary-Class Bridging):** Kneedle elbow selection compressed $10$ classes into $K = 6$ clusters, and transitive average-linkage merging pulled small C6-heavy Client 11 into the large C3 cluster via secondary-class overlap on Clients 20 and 21 (Section V-B). When a small minority client is merged into a large majority cluster, intra-cluster sample weighting ($n_i / N_k$) dampens its amplification.
3. **Dependence on Global Imbalance and Non-IID Specialization:** As shown in Proposition 1, equal $1/K$ cluster weighting benefits minority classes specifically when label skew separates them into smaller clusters ($N_k < N/K$). On globally balanced datasets ($\text{IR} = 1:1$) or near-IID partitions, enforcing equal $1/K$ weights across unevenly sized clusters offers no class-balancing advantage and may slightly increase variance by over-weighting small clusters.
4. **Full Participation and Static Client Population:** Our consensus co-association matrix assumes all $M = 25$ clients participate during the $T_w = 15$ warm-up rounds and retain static local distributions. Under low partial participation ($M_t \ll M$), pairwise co-occurrence counts $C_{ij}$ become sparse, requiring longer warm-up windows or online centroid matching for unseen clients.
5. **Incompatibility with Global Secure Aggregation:** Inspecting $\Pi_{\text{cls}}(\Delta \theta_i^t)$ precludes standard single-sum SecAgg \cite{bonawitz2017practical}; privacy-critical deployments would need trusted execution environments, local differential privacy on classifier updates, or multi-party secure spherical clustering.
6. **Current Experimental Scope (`[TODO-exp]`):** The present empirical results reflect a single random seed on CIFAR-10 with $M = 25$ clients; multi-seed variance estimates, external long-tail FL baselines, and larger-class benchmarks (e.g., CIFAR-100-LT) are necessary to establish broader statistical generality.

---

## VII. Conclusion and Future Work
<!-- \section{Conclusion}\label{sec:conclusion} -->

We presented **Cluster-then-Equalize (CTE)**, a server-side two-phase aggregation method for federated learning under simultaneous Non-IID label skew and global long-tailed imbalance. By clustering $\ell_2$-normalized final classifier-layer updates during a $15$-round warm-up phase, locking a consensus partition via evidence accumulation, and applying intra-cluster sample-weighted averaging ($n_i / N_k$) followed by inter-cluster equal averaging ($1 / K$), CTE reduces the effective global imbalance ratio on CIFAR-10-LT ($20:1$, $\alpha = 0.1$) from $20.0:1$ to $6.0:1$ with zero extra communication or client computation. Empirical results over $500$ rounds show improvements of $+3.44\%$ in balanced accuracy, $+5.00\%$ in Macro-F1, $+8.61\%$ in G-Mean, and $+10.06\%$ in Minority Recall over Non-IID FedAvg.

Future work will investigate: *(i)* parameterized inter-cluster weighting $w_k \propto N_k^\gamma$ ($\gamma \in [0, 1]$) to smoothly tune the head–tail trade-off across both imbalanced and balanced regimes; *(ii)* partial-participation consensus locking via nearest-centroid assignment for intermittently active clients; and *(iii)* combining server-side CTE with lightweight client-side logit calibration \cite{zhang2022federated} to jointly address aggregation bias and local representation drift.

---

## References (Verified BibTeX for LaTeX Conversion)
<!-- Paste directly into references.bib -->

```bibtex
@inproceedings{mcmahan2017communication,
  title={Communication-Efficient Learning of Deep Networks from Decentralized Data},
  author={McMahan, Brendan and Moore, Eider and Ramage, Daniel and Hampson, Seth and y Arcas, Blaise Ag{\"u}era},
  booktitle={Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  pages={1273--1282},
  year={2017}
}

@inproceedings{li2020federated,
  title={Federated Optimization in Heterogeneous Networks},
  author={Li, Tian and Sahu, Anit Kumar and Zaheer, Manzil and Sanjabi, Maziar and Talwalkar, Ameet and Smith, Virginia},
  booktitle={Proceedings of Machine Learning and Systems (MLSys)},
  volume={2},
  pages={429--450},
  year={2020}
}

@inproceedings{karimireddy2020scaffold,
  title={{SCAFFOLD}: Stochastic Controlled Averaging for Federated Learning},
  author={Karimireddy, Sai Praneeth and Kale, Satyen and Mohri, Mehryar and Reddi, Sashank and Stich, Sebastian and Suresh, Ananda Theertha},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)},
  pages={5132--5143},
  year={2020}
}

@inproceedings{li2021model,
  title={Model-Contrastive Federated Learning},
  author={Li, Qinbin and He, Bingsheng and Song, Dawn},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={10713--10722},
  year={2021}
}

@inproceedings{wang2020tackling,
  title={Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization},
  author={Wang, Jianyu and Liu, Qinghua and Liang, Hao and Joshi, Gauri and Poor, H. Vincent},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={33},
  pages={7611--7623},
  year={2020}
}

@inproceedings{hsieh2020non,
  title={The Non-{IID} Data Quagmire of Decentralized Machine Learning},
  author={Hsieh, Kevin and Phanishayee, Amar and Mutlu, Onur and Gibbons, Phillip B.},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)},
  pages={4387--4398},
  year={2020}
}

@inproceedings{wu2018group,
  title={Group Normalization},
  author={Wu, Yuxin and He, Kaiming},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  pages={3--19},
  year={2018}
}

@inproceedings{wang2021addressing,
  title={Addressing Class Imbalance in Federated Learning},
  author={Wang, Lixu and Xu, Shichao and Wang, Xiao and Zhu, Qi},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  volume={35},
  number={11},
  pages={10165--10173},
  year={2021}
}

@inproceedings{zhang2022federated,
  title={Federated Learning with Label Distribution Skew via Logits Calibration},
  author={Zhang, Jie and Li, Zhiqi and Li, Bo and Xu, Jianghe and Wu, Shuang and Ding, Shouhong and Wu, Chao},
  booktitle={Proceedings of the 39th International Conference on Machine Learning (ICML)},
  pages={26311--26329},
  year={2022}
}

@inproceedings{shang2022federated,
  title={Federated Learning on Heterogeneous and Long-Tailed Data via Classifier Re-Training with Federated Features},
  author={Shang, Xinyi and Lu, Yang and Huang, Gang and Wang, Hanzi},
  booktitle={Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence (IJCAI)},
  pages={2218--2224},
  year={2022}
}

@inproceedings{cao2019learning,
  title={Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss},
  author={Cao, Kaidi and Wei, Colin and Gaidon, Adrien and Arechiga, Nikos and Ma, Tengyu},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={32},
  year={2019}
}

@inproceedings{menon2021long,
  title={Long-Tail Learning via Logit Adjustment},
  author={Menon, Aditya Krishna and Jayasumana, Sadeep and Rawat, Ankit Singh and Jain, Himanshu and Veit, Andreas and Kumar, Sanjiv},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2021}
}

@article{sattler2020clustered,
  title={Clustered Federated Learning: Model-Agnostic Distributed Multitask Optimization Under Privacy Constraints},
  author={Sattler, Felix and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  volume={32},
  number={8},
  pages={3710--3722},
  year={2021}
}

@inproceedings{ghosh2020efficient,
  title={An Efficient Framework for Clustered Federated Learning},
  author={Ghosh, Avishek and Chung, Jichan and Yin, Dong and Ramchandran, Kannan},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={33},
  pages={19586--19597},
  year={2020}
}

@article{duan2022flexible,
  title={Flexible Clustered Federated Learning for Client-Level Data Distribution Shift},
  author={Duan, Moming and Liu, Duo and Ji, Xinyuan and Wu, Yu and Liang, Liang and Chen, Xianzhang and Tan, Yujuan and Ren, Ao},
  journal={IEEE Transactions on Parallel and Distributed Systems},
  volume={33},
  number={11},
  pages={2661--2674},
  year={2022}
}

@inproceedings{mohri2019agnostic,
  title={Agnostic Federated Learning},
  author={Mohri, Mehryar and Sivek, Gary and Suresh, Ananda Theertha},
  booktitle={Proceedings of the 36th International Conference on Machine Learning (ICML)},
  pages={4615--4625},
  year={2019}
}

@inproceedings{li2020fair,
  title={Fair Resource Allocation in Federated Learning},
  author={Li, Tian and Sanjabi, Maziar and Beirami, Ahmad and Smith, Virginia},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2020}
}

@article{dhillon2001concept,
  title={Concept Decompositions for Large Sparse Text Data Using Clustering},
  author={Dhillon, Inderjit S. and Modha, Dharmendra S.},
  journal={Machine Learning},
  volume={42},
  number={1},
  pages={143--175},
  year={2001}
}

@inproceedings{satopaa2011finding,
  title={Finding a ``Kneedle'' in a Haystack: Detecting Knee Points in System Behavior},
  author={Satop{\"a}{\"a}, Ville and Albrecht, Jeannie and Irwin, David and Raghavan, Barath},
  booktitle={31st International Conference on Distributed Computing Systems Workshops (ICDCSW)},
  pages={166--171},
  year={2011}
}

@article{fred2005combining,
  title={Combining Multiple Clusterings Using Evidence Accumulation},
  author={Fred, Ana L. N. and Jain, Anil K.},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={27},
  number={6},
  pages={835--850},
  year={2005}
}

@inproceedings{bonawitz2017practical,
  title={Practical Secure Aggregation for Privacy-Preserving Machine Learning},
  author={Bonawitz, Keith and Ivanov, Vladimir and Kreuter, Ben and Marcedone, Antonio and McMahan, H. Brendan and Patel, Sarvar and Ramage, Daniel and Segal, Aaron and Seth, Karn},
  booktitle={Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  pages={1175--1191},
  year={2017}
}
```
