# Machine Learning – HBM538E

Coursework and numerical linear algebra implementations for **HBM538E: Mathematical Methods in Data Analysis and Machine Learning** at Istanbul Technical University.

## Repository Structure

```text
ML/
├── README.md
└── HW2/
    ├── hw2_problem1.py      # 3D PCA vs. LDA on the UCI Wine dataset
    ├── hw2_problem2.py      # SVD-based image reconstruction & compression
    └── 5.2.08.tiff          # USC-SIPI Couple NTSC grayscale test image (512x512)
```

---

## Assignment 2: Linear Projections (PCA vs. LDA) & SVD Image Compression

### Problem 1 — Unsupervised vs. Supervised Linear Projections in 3D (`hw2_problem1.py`)

Compares **Principal Component Analysis (PCA)** and **Linear Discriminant Analysis (LDA)** on the standardized UCI Wine dataset ($178 \times 13$, $3$ cultivar classes) using direct eigendecomposition routines (`numpy.linalg.eigh` and `scipy.linalg.eigh`).

* **PCA:** Computes the top $k=3$ principal components from the sample covariance matrix, capturing **66.53%** of total variance (`36.20%`, `19.21%`, `11.12%`).
* **LDA:** Solves the generalized eigenvalue problem $S_B w = \gamma S_W w$, yielding two non-zero generalized eigenvalues ($\gamma_1 = 9.0817$, $\gamma_2 = 4.1285$) and confirming rank degeneracy along $LD_3$ ($\operatorname{rank}(S_B) = 2 \le K - 1$).
* **Preprocessing Check:** Demonstrates scale sensitivity in PCA (`proline` alone accounts for **99.81%** of variance without standardization) versus scale invariance in LDA.
* **Output:** `pca_vs_lda_3d.png`

### Problem 2 — SVD-Based Spectral Reconstruction & Compression (`hw2_problem2.py`)

Computes the full Singular Value Decomposition ($A = U \Sigma V^\top$) of the $512 \times 512$ grayscale **Couple NTSC (`5.2.08`)** test image using `numpy.linalg.svd` and evaluates rank-$r$ approximations for $r \in \{5, 20, 50, 100\}$.

| Rank ($r$) | Cumulative Energy $\eta(r)$ | Relative Frobenius Error | Compression Ratio | Storage |
| :---: | :---: | :---: | :---: | :---: |
| 5 | 97.40% | 0.161369 | 51.15x | 1.96% |
| 20 | 98.99% | 0.100513 | 12.79x | 7.82% |
| 50 | 99.64% | 0.059637 | 5.12x | 19.55% |
| 100 | 99.89% | 0.033561 | 2.56x | 39.10% |

* Numerically verifies the Eckart–Young–Mirsky relative error identity $\frac{\Vert{}A - A_r\Vert{}_F}{\Vert{}A\Vert{}_F} = \sqrt{1 - \eta(r)}$.
* **Outputs:** `svd_spectrum.png`, `svd_reconstruction_grid.png`

---

## Requirements & Usage

Install the required Python packages:

```bash
pip install numpy scipy scikit-learn matplotlib pillow
```

Run the scripts from inside the `HW2` directory:

```bash
cd HW2
python hw2_problem1.py
python hw2_problem2.py
```

> **Note:** `hw2_problem2.py` expects the USC-SIPI `5.2.08.tiff` grayscale image in the same folder.

---

## References

1. S. Aeberhard and M. Forina, *Wine*, UCI Machine Learning Repository, 1992.
2. USC-SIPI Image Database, *Miscellaneous Volume — Image 5.2.08 (Couple NTSC)*, University of Southern California.
````[cite: 26, 35, 36]
