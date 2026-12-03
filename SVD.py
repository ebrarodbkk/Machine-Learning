import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load grayscale image (5.2.08 Couple NTSC)
img = Image.open('5.2.08.tiff').convert('L')
A = np.array(img, dtype=np.float64)

m, n = A.shape
min_dim = min(m, n)
print(f"Image size: {m}x{n} ({m * n} entries)\n")

# Compute SVD
U, s, Vt = np.linalg.svd(A, full_matrices=False)

s_sq = s ** 2
eta_all = np.cumsum(s_sq) / np.sum(s_sq)
norm_A = np.linalg.norm(A, 'fro')

# Rank-r reconstructions and error checks
ranks = [5, 20, 50, 100]
reconstructions = {}
error_maps = {}

for r in ranks:
    A_r = (U[:, :r] * s[:r]) @ Vt[:r, :]
    reconstructions[r] = A_r
    error_maps[r] = np.abs(A - A_r)

    rel_err = np.linalg.norm(A - A_r, 'fro') / norm_A
    eta_r = eta_all[r - 1]
    rel_err_theory = np.sqrt(1.0 - eta_r)

    stored = r * (m + n + 1)
    comp_ratio = (m * n) / stored
    storage_pct = (stored / (m * n)) * 100.0

    print(
        f"r={r:3d}  eta={eta_r:.6f}  rel_err={rel_err:.6f}  "
        f"sqrt(1-eta)={rel_err_theory:.6f}  CR={comp_ratio:.2f}x  storage={storage_pct:.2f}%"
    )

# Singular value spectrum and cumulative energy
indices = np.arange(1, min_dim + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

ax1.semilogy(indices, s, color='tab:blue', linewidth=1.7)
for r in ranks:
    ax1.axvline(x=r, color='gray', linestyle='--', alpha=0.55)
    ax1.scatter(r, s[r - 1], color='tab:red', zorder=5, s=28)
ax1.set_title('Singular Value Spectrum (Semi-Log Scale)', fontsize=12)
ax1.set_xlabel('Singular Value Index ($i$)')
ax1.set_ylabel('Singular Value ($\\sigma_i$)')
ax1.grid(True, which='both', linestyle='--', alpha=0.35)

ax2.plot(indices, eta_all * 100, color='tab:green', linewidth=1.7)
label_offsets = {
    5: (35, 93.0),
    20: (95, 95.0),
    50: (170, 96.8),
    100: (255, 98.3)
}
for r in ranks:
    val = eta_all[r - 1] * 100
    ax2.axvline(x=r, color='gray', linestyle='--', alpha=0.55)
    ax2.scatter(r, val, color='tab:red', zorder=5, s=28)
    ax2.annotate(f'r={r} ({val:.2f}%)',
                 xy=(r, val),
                 xytext=label_offsets[r],
                 fontsize=8.5,
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

ax2.set_title('Cumulative Spectral Energy Ratio $\\eta(r)$', fontsize=12)
ax2.set_xlabel('Truncation Rank ($r$)')
ax2.set_ylabel('Cumulative Energy (%)')
ax2.set_ylim(90, 100.8)
ax2.grid(True, linestyle='--', alpha=0.35)

plt.tight_layout()
plt.savefig('svd_spectrum.png', dpi=300, bbox_inches='tight')

# Reconstructions and absolute error maps
fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))

axes[0, 0].imshow(A, cmap='gray', vmin=0, vmax=255)
axes[0, 0].set_title(f'Original Image $A$\n({m}x{n}, rank={min_dim})', fontsize=10)
axes[0, 0].axis('off')
axes[1, 0].axis('off')

vmax_err = np.percentile(error_maps[5], 99)

for idx, r in enumerate(ranks, start=1):
    axes[0, idx].imshow(np.clip(reconstructions[r], 0, 255), cmap='gray', vmin=0, vmax=255)
    axes[0, idx].set_title(f'Rank $r = {r}$\n$\\eta({r}) = {eta_all[r-1]*100:.2f}\\%$', fontsize=10)
    axes[0, idx].axis('off')

    im_err = axes[1, idx].imshow(error_maps[r], cmap='inferno', vmin=0, vmax=vmax_err)
    axes[1, idx].set_title(f'Error Map $|A - A_{{{r}}}|$', fontsize=10)
    axes[1, idx].axis('off')

cbar_ax = fig.add_axes([0.92, 0.12, 0.012, 0.35])
cbar = fig.colorbar(im_err, cax=cbar_ax)
cbar.set_label('Absolute Pixel Error', fontsize=9)

plt.subplots_adjust(wspace=0.08, hspace=0.18, right=0.90)
plt.savefig('svd_reconstruction_grid.png', dpi=300, bbox_inches='tight')
plt.show()
