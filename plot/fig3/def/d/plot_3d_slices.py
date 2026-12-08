"""Generate angle-colormap slices in all three directions from cell_angles.npy, with domain-wall boundaries."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle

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

# -------------------- Color parameters --------------------
grid_lw = 0.15
boundary_color = '#C0392B'
boundary_lw = 2.0
cmap = plt.cm.Blues
norm = Normalize(vmin=15, vmax=60)
figsize = 7.5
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
    """Plot the angle and mask of a single 2D slice as a colormap."""
    m = angles.shape[0]
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_aspect('equal')
    ax.axis('off')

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

    # Add red hatching to domain regions (matching the boundary)
    for y in range(m):
        for x in range(m):
            if mask[y, x]:
                ax.add_patch(Rectangle(
                    (x, y), 1, 1,
                    facecolor='none',
                    edgecolor=boundary_color,
                    lw=0,
                    hatch='//',
                    alpha=0.6,
                    zorder=1,
                ))

    draw_boundary(ax, mask)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02,
                        ticks=[15, 30, 45, 60])
    cbar.set_label(r'$\theta$ (deg)', labelpad=6, fontsize=10)

    if title:
        ax.set_title(title, fontsize=12, pad=6)

    plt.tight_layout(pad=0.5)
    fig.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close(fig)


# -------------------- Generate slices in all directions --------------------
# XY slices: fixed z
out_xy = os.path.join(base_dir, "xy")
os.makedirs(out_xy, exist_ok=True)
for z in range(n):
    plot_slice(all_angles[z, :, :], all_domain[z, :, :],
               f"{out_xy}/slice_z{z:02d}.png", f"XY  z={z}")
print("XY slices done (32 images)")

# XZ slices: fixed y -- data dimensions are [z, y, x], so take all_angles[:, y, :]
out_xz = os.path.join(base_dir, "xz")
os.makedirs(out_xz, exist_ok=True)
for y in range(n):
    plot_slice(all_angles[:, y, :], all_domain[:, y, :],
               f"{out_xz}/slice_y{y:02d}.png", f"XZ  y={y}")
print("XZ slices done (32 images)")

# YZ slices: fixed x -- take all_angles[:, :, x]
out_yz = os.path.join(base_dir, "yz")
os.makedirs(out_yz, exist_ok=True)
for x_idx in range(n):
    plot_slice(all_angles[:, :, x_idx], all_domain[:, :, x_idx],
               f"{out_yz}/slice_x{x_idx:02d}.png", f"YZ  x={x_idx}")
print("YZ slices done (32 images)")

print(f"\nAll 96 slices saved to {base_dir}/")
print(f"  xy/ — {n} images")
print(f"  xz/ — {n} images")
print(f"  yz/ — {n} images")
