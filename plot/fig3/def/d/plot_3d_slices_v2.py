"""Generate angle-colormap slices in all three directions from cell_angles.npy, with domain-wall boundaries.
   Uses the nature.mplstyle style; keeps only the largest 3D 6-connected domain region, removing isolated fragments.
   Slice index: 1 ~ 32."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
from scipy.ndimage import label, generate_binary_structure

plt.style.use('nature.mplstyle')
mpl.rcParams['hatch.linewidth'] = 1.2
from matplotlib.colors import Normalize
import os

# -------------------- Load data --------------------
data = np.load("./cell_angles.npy")
n = 32

all_angles = np.full((n, n, n), np.nan, dtype=np.float32)
all_domain = np.zeros((n, n, n), dtype=bool)
for rec in data:
    all_angles[rec['z'], rec['y'], rec['x']] = rec['angle']
    all_domain[rec['z'], rec['y'], rec['x']] = rec['is_domain']

# -------------------- 3D 6-connected component filtering: keep only the largest component --------------------
structure = generate_binary_structure(3, 1)   # 6-connected
labeled, num_features = label(all_domain, structure=structure)
if num_features > 0:
    sizes = np.bincount(labeled.ravel())
    largest_label = np.argmax(sizes[1:]) + 1
    all_domain = (labeled == largest_label)
else:
    all_domain = np.zeros_like(all_domain, dtype=bool)
print(f"Original is_domain voxel count: {np.sum([rec['is_domain'] for rec in data])}")
print(f"Largest connected component voxel count: {all_domain.sum()}")

# -------------------- Color parameters --------------------
grid_lw = 0.15
boundary_color = '#C0392B'
boundary_lw = 1.0
cmap = plt.cm.Blues
norm = Normalize(vmin=15, vmax=60)
figsize = 4
base_dir = "./slices"

# -------------------- Helper: draw domain boundaries --------------------
def draw_boundary(ax, mask):
    m = mask.shape[0]
    for y in range(m):
        for x in range(m):
            if not mask[y, x]:
                continue
            x0, x1 = x, x + 1
            y0, y1 = y, y + 1
            if x == 0 or not mask[y, x - 1]:
                ax.plot([x0, x0], [y0, y1], color=boundary_color, lw=boundary_lw, zorder=5)
            if x == m - 1 or not mask[y, x + 1]:
                ax.plot([x1, x1], [y0, y1], color=boundary_color, lw=boundary_lw, zorder=5)
            if y == 0 or not mask[y - 1, x]:
                ax.plot([x0, x1], [y0, y0], color=boundary_color, lw=boundary_lw, zorder=5)
            if y == m - 1 or not mask[y + 1, x]:
                ax.plot([x0, x1], [y1, y1], color=boundary_color, lw=boundary_lw, zorder=5)


def plot_slice(angles, mask, outpath, title=""):
    """Plot the angle and mask of a single 2D slice as a colormap (no colorbar)."""
    m = angles.shape[0]
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw each cell
    for y in range(m):
        for x in range(m):
            ang = angles[y, x]
            c = cmap(norm(ang)) if not np.isnan(ang) else '#DDDDDD'
            ax.add_patch(Rectangle(
                (x, y), 1, 1,
                facecolor=c,
                edgecolor='#CCCCCC',
                lw=grid_lw,
                zorder=0,
            ))

    # Add red hatching to domain regions (only voxels in the largest connected component)
    for y in range(m):
        for x in range(m):
            if mask[y, x]:
                ax.add_patch(Rectangle(
                    (x, y), 1, 1,
                    facecolor='none',
                    edgecolor=boundary_color,
                    lw=0,
                    hatch='////',
                    alpha=0.6,
                    zorder=1,
                ))

    draw_boundary(ax, mask)

    if title:
        ax.set_title(title, fontsize=22, pad=20)

    plt.tight_layout(pad=0.5)
    fig.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close(fig)


# -------------------- Generate slices in all directions --------------------
# XY slices: fixed z (index 1 ~ 32)
out_xy = os.path.join(base_dir, "xy")
os.makedirs(out_xy, exist_ok=True)
for z in range(n):
    idx = z + 1
    plot_slice(all_angles[z, :, :], all_domain[z, :, :],
               f"{out_xy}/slice_z{idx:02d}.png", f"$z={idx}$")
print("XY slices done (32 images, indexed 1~32)")

# XZ slices: fixed y (index 1 ~ 32)
out_xz = os.path.join(base_dir, "xz")
os.makedirs(out_xz, exist_ok=True)
for y in range(n):
    idx = y + 1
    plot_slice(all_angles[:, y, :], all_domain[:, y, :],
               f"{out_xz}/slice_y{idx:02d}.png", f"$y={idx}$")
print("XZ slices done (32 images, indexed 1~32)")

# YZ slices: fixed x (index 1 ~ 32)
out_yz = os.path.join(base_dir, "yz")
os.makedirs(out_yz, exist_ok=True)
for x_idx in range(n):
    idx = x_idx + 1
    plot_slice(all_angles[:, :, x_idx], all_domain[:, :, x_idx],
               f"{out_yz}/slice_x{idx:02d}.png", f"$x={idx}$")
print("YZ slices done (32 images, indexed 1~32)")

print(f"\nAll 96 slices saved to {base_dir}/")
print(f"  xy/ — {n} images")
print(f"  xz/ — {n} images")
print(f"  yz/ — {n} images")
