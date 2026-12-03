import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from scipy.linalg import eigh

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target + 1
feature_names = wine.feature_names

N, D = X.shape
classes = np.unique(y)

# Raw feature variance and unstandardized PCA check
raw_vars = np.var(X, axis=0, ddof=1)
top_idx = np.argmax(raw_vars)
C_raw = np.cov(X, rowvar=False)
raw_vals = np.sort(np.linalg.eigvalsh(C_raw))[::-1]
raw_pc1_evr = raw_vals[0] / np.sum(raw_vals)

print(f"Dataset: {N} samples, {D} features, {len(classes)} classes")
print(f"Highest raw variance: {feature_names[top_idx]} ({raw_vars[top_idx]:.2f})")
print(f"Unstandardized PC1 variance ratio: {raw_pc1_evr * 100:.2f}%\n")

# Standardize features
X_std = (X - np.mean(X, axis=0)) / np.std(X, axis=0, ddof=1)

# PCA
C = np.cov(X_std, rowvar=False)
pca_vals, pca_vecs = np.linalg.eigh(C)

order = np.argsort(pca_vals)[::-1]
pca_vals = pca_vals[order]
pca_vecs = pca_vecs[:, order]

Z_pca = X_std @ pca_vecs[:, :3]
evr = pca_vals / np.sum(pca_vals)

print("PCA top 3 eigenvalues:", np.round(pca_vals[:3], 4))
print("PCA explained variance (%):", np.round(evr[:3] * 100, 2))
print(f"PCA cumulative variance (k=3): {np.sum(evr[:3]) * 100:.2f}%\n")

# LDA (S_B w = gamma S_W w)
global_mean = np.mean(X_std, axis=0)
S_W = np.zeros((D, D))
S_B = np.zeros((D, D))

for c in classes:
    X_c = X_std[y == c]
    mean_c = np.mean(X_c, axis=0)

    diff = X_c - mean_c
    S_W += diff.T @ diff

    mean_diff = (mean_c - global_mean).reshape(D, 1)
    S_B += X_c.shape[0] * (mean_diff @ mean_diff.T)

lda_vals, lda_vecs = eigh(S_B, S_W)

order_lda = np.argsort(lda_vals)[::-1]
lda_vals = lda_vals[order_lda]
lda_vecs = lda_vecs[:, order_lda]

Z_lda = X_std @ lda_vecs[:, :3]

print("LDA top 5 eigenvalues:", [f"{v:.4e}" for v in lda_vals[:5]])
print("rank(S_B):", np.linalg.matrix_rank(S_B))
ld3_means = [np.mean(Z_lda[y == c, 2]) for c in classes]
print("Class means along LD3:", [f"{m:.2e}" for m in ld3_means])

# 3D scatter plots
fig = plt.figure(figsize=(15.5, 6.4))
colors = ['tab:blue', 'tab:orange', 'tab:green']
markers = ['o', '^', 's']

ax1 = fig.add_subplot(1, 2, 1, projection='3d')
for c, col, mk in zip(classes, colors, markers):
    idx = (y == c)
    ax1.scatter(Z_pca[idx, 0], Z_pca[idx, 1], Z_pca[idx, 2],
                color=col, marker=mk, s=42, alpha=0.85,
                edgecolors='k', linewidth=0.35, label=f'Cultivar {c}')

ax1.set_title('3D PCA Projection (Unsupervised)', fontsize=12, pad=10)
ax1.set_xlabel(f'PC1 ({evr[0]*100:.2f}%)', labelpad=8)
ax1.set_ylabel(f'PC2 ({evr[1]*100:.2f}%)', labelpad=8)
ax1.set_zlabel(f'PC3 ({evr[2]*100:.2f}%)', labelpad=8)
ax1.view_init(elev=20, azim=35)
ax1.set_box_aspect(None, zoom=0.84)
ax1.legend(loc='upper right')

ax2 = fig.add_subplot(1, 2, 2, projection='3d')
for c, col, mk in zip(classes, colors, markers):
    idx = (y == c)
    ax2.scatter(Z_lda[idx, 0], Z_lda[idx, 1], Z_lda[idx, 2],
                color=col, marker=mk, s=42, alpha=0.85,
                edgecolors='k', linewidth=0.35, label=f'Cultivar {c}')

ax2.set_title('3D LDA Projection (Supervised)', fontsize=12, pad=10)
ax2.set_xlabel(f'LD1 ($\\gamma_1$ = {lda_vals[0]:.3f})', labelpad=8)
ax2.set_ylabel(f'LD2 ($\\gamma_2$ = {lda_vals[1]:.3f})', labelpad=8)
ax2.set_zlabel(f'LD3 ($\\gamma_3$ = {lda_vals[2]:.2e})', labelpad=10)
ax2.set_xlim(-0.5, 0.5)
ax2.set_ylim(-0.5, 0.5)
ax2.set_zlim(-0.5, 0.5)
ax2.view_init(elev=25, azim=-55)
ax2.set_box_aspect(None, zoom=0.84)
ax2.legend(loc='upper right')

fig.subplots_adjust(left=0.06, right=0.92, wspace=0.14)
plt.savefig('pca_vs_lda_3d.png', dpi=300)
plt.show()
