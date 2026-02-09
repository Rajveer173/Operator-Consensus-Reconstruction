# Operator-Consensus Reconstruction for Unsupervised Piecewise-Linear Data

---

## Abstract

Global linear reconstruction methods such as Principal Component Analysis (PCA) assume that a single low-dimensional subspace adequately represents all data points. This assumption fails when data is composed of multiple locally linear but globally incompatible structures. We propose Operator-Consensus Reconstruction (OCR), an unsupervised method that reconstructs each point using a weighted consensus of local linear reconstruction operators estimated from neighboring regions. Instead of enforcing a single global projection or relying solely on independent local models, OCR aggregates neighboring operators based on operator agreement. Experiments on synthetic data demonstrate that OCR significantly reduces reconstruction error in settings where global PCA fails. The method is simple, interpretable, and requires no clustering or supervision.

---

## 1. Introduction

Many unsupervised learning methods rely on global geometric assumptions. PCA, in particular, reconstructs data using a single projection matrix optimized for global variance preservation. While effective for approximately linear data, this approach performs poorly on data with multiple locally linear structures, such as intersecting subspaces or piecewise-linear manifolds.

Local methods estimate separate linear models for different regions but typically apply them independently, without defining how local models should interact. This leaves an open question: how should multiple local linear reconstructions be combined in a principled way?

We address this question by treating local linear reconstruction operators as first-class objects and defining a consensus-based reconstruction rule over neighboring operators.

---

## 2. Problem Setup

Given data points $X = \{x_1, \dots, x_n\} \subset \mathbb{R}^d$, our goal is to reconstruct the data without assuming the existence of a single global linear subspace. We focus on unsupervised settings with no labels or predefined clusters.

---

## 3. Operator-Consensus Reconstruction

For each data point $x_i$, we estimate a local linear reconstruction operator $P_i$ from its neighborhood. These operators are low-rank projections obtained via singular value decomposition.

To reconstruct a point, we do not apply its own operator alone. Instead, we aggregate reconstructions produced by neighboring operators, weighted by operator agreement measured through the Frobenius inner product.

Formally,

$$
\hat{x}_i = \frac{1}{Z_i} \sum_{j \in \mathcal{N}(i)} \mathrm{tr}(P_i^\top P_j) \; P_j \, x_i
$$

where $Z_i = \sum_{j \in \mathcal{N}(i)} \mathrm{tr}(P_i^\top P_j)$ is a normalization constant ensuring that the weights sum to one.

### Interpretation

- When neighboring operators agree (high $\mathrm{tr}(P_i^\top P_j)$), their reconstructions receive higher weight.
- When operators disagree, their influence is reduced.
- This produces smooth, geometry-aware reconstructions without requiring explicit clustering.

---

## 4. Experiments

We evaluate OCR on synthetic data consisting of intersecting linear subspaces embedded in $\mathbb{R}^d$. We compare against global PCA using mean squared reconstruction error as the evaluation metric.

### Setup

- Data is generated from two or more linear subspaces with additive Gaussian noise.
- Neighborhood size $k$ and local rank $r$ are fixed across experiments.
- No labels or cluster assignments are used at any stage.

### Results

OCR consistently outperforms PCA in heterogeneous geometric settings, where the data does not lie near a single subspace. In settings where the global linear assumption approximately holds, OCR remains competitive with PCA.

---

## 5. Discussion and Limitations

OCR introduces additional computational overhead due to local operator estimation and neighborhood search. Specifically:

- Local SVD computation scales with neighborhood size and ambient dimension.
- Nearest-neighbor queries add cost proportional to $O(n \log n)$ with spatial indexing.

The method is sensitive to two hyperparameters:

- **Neighborhood size** $k$: Too small leads to noisy operator estimates; too large blurs local structure.
- **Local rank** $r$: Must approximate the intrinsic dimensionality of local regions.

Future work includes:

- Extending OCR to clustering by analyzing operator agreement structure.
- Adaptive neighborhood and rank selection.
- Application to real-world datasets with known piecewise-linear geometry.

---

## 6. Conclusion

We presented Operator-Consensus Reconstruction, a simple unsupervised reconstruction method that relaxes the global linearity assumption by aggregating local linear operators. OCR provides a clear improvement over PCA in piecewise-linear settings and offers a transparent alternative to global reconstruction methods.

---

## References

- Jolliffe, I. T. (2002). Principal Component Analysis. Springer.
- Roweis, S. T., & Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding. Science, 290(5500), 2323-2326.
- Tipping, M. E., & Bishop, C. M. (1999). Mixtures of probabilistic principal component analyzers. Neural Computation, 11(2), 443-482.
