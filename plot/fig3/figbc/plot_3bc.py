import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
import os

# Style (if the file exists)
if os.path.exists('nature.mplstyle'):
    plt.style.use('nature.mplstyle')

# ==================== Global settings ====================
colors = [
    (236/255, 128/255, 70/255),   # Path 1
    (28/255, 88/255, 210/255),    # Path 2
    (67/255, 155/255, 105/255)    # Path 3
]
SCATTER_SIZE = 40
SCATTER_ALPHA = 0.8
EDGECOLOR = 'none'

# ==================== Load data ====================
# Panel 1 (strain hysteresis loop)
d33_data = pd.read_csv('d33.txt', sep='\t', header=None)
E_raw = d33_data.iloc[:, 0].values
s1 = d33_data.iloc[:, 1].values
s2 = d33_data.iloc[:, 2].values
s3 = d33_data.iloc[:, 3].values
t = np.arange(len(E_raw))
t_dense = np.linspace(t.min(), t.max(), 500)

# Panel 2 (fractal dimension)
data1 = pd.read_csv('data2.txt', sep='\t')
x_original = data1.iloc[:, 0].values
x_indices = np.arange(len(x_original))
y1 = data1.iloc[:, 1].values
y2 = data1.iloc[:, 2].values
y3 = data1.iloc[:, 3].values

# Panel 3 (rotation angle) data (keep only points with d33 > 300)
DATA_FILE = "rotation_angle_summary.txt"
frac_vals, nonfrac_vals, d33_vals = [], [], []
with open(DATA_FILE, 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('suffix') or line.startswith('--'):
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        try:
            frac = float(parts[3])
            nonfrac = float(parts[5])
            d33 = float(parts[9]) if len(parts) >= 10 and parts[9] != 'N/A' else None
        except (ValueError, IndexError):
            continue
        if d33 is not None and d33 > 300:
            frac_vals.append(frac)
            nonfrac_vals.append(nonfrac)
            d33_vals.append(d33)

# ==================== Size definitions (inches) ====================
main_h = 1.35                # height of all main panels
slot_width = 1.75            # total horizontal width of each panel module (main width of panels 1 and 2; main + colorbar width for panel 3)
hspace = 0.75               # horizontal gap between modules (strictly equal)

# Widths of the elements inside panel 3
cbar_w = 0.12               # colorbar width
cbar_pad = 0.02             # gap between colorbar and main panel (tight)
w3_main = slot_width - cbar_w - cbar_pad   # actual width of the main scatter panel in panel 3

# Page margins
left_margin = 0.5
bottom_margin = 0.6
top_margin = 0.4
right_margin = 0.6

# Total canvas size
total_w = left_margin + slot_width + hspace + slot_width + hspace + slot_width + right_margin
total_h = bottom_margin + main_h + top_margin

fig = plt.figure(figsize=(total_w, total_h))

def rel(x, y, w, h):
    """Convert inch coordinates to canvas-relative coordinates"""
    return [x/total_w, y/total_h, w/total_w, h/total_h]

# Left-edge x coordinates of the three modules (absolute inches)
x1 = left_margin
x2 = left_margin + slot_width + hspace
x3 = left_margin + 2*(slot_width + hspace)

# Panel 1 (left)
ax1 = fig.add_axes(rel(x1, bottom_margin, slot_width, main_h))

# Panel 2 (middle)
ax2 = fig.add_axes(rel(x2, bottom_margin, slot_width, main_h))

# Panel 3 main plot (right, width = w3_main)
ax3 = fig.add_axes(rel(x3, bottom_margin, w3_main, main_h))

# Colorbar axis (right against ax3, same height as ax3)
cax = fig.add_axes(rel(x3 + w3_main + cbar_pad, bottom_margin, cbar_w, main_h))

# ==================== Panel 1: strain hysteresis loop ====================
ax1.scatter(E_raw, s1, color=colors[0], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)
ax1.scatter(E_raw, s2, color=colors[1], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)
ax1.scatter(E_raw, s3, color=colors[2], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)

pchip_E = PchipInterpolator(t, E_raw)
ax1.plot(pchip_E(t_dense), PchipInterpolator(t, s1)(t_dense), color=colors[0],
         linewidth=1.5, alpha=0.75, label='Path 1')
ax1.plot(pchip_E(t_dense), PchipInterpolator(t, s2)(t_dense), color=colors[1],
         linewidth=1.5, alpha=0.75, label='Path 2')
ax1.plot(pchip_E(t_dense), PchipInterpolator(t, s3)(t_dense), color=colors[2],
         linewidth=1.5, alpha=0.75, label='Path 3')

ax1.set_xlim(-3, 65)
ax1.set_ylim(-0.05, 0.85)
ax1.set_xticks([0, 20, 40, 60])
ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax1.tick_params(axis='both', labelsize=11)
ax1.set_xlabel('Electric field (kV/cm)', fontsize=12)
ax1.set_ylabel('Strain (%)', fontsize=12)
ax1.legend(fontsize=10, frameon=False, loc='lower right')

# ==================== Panel 2: fractal dimension ====================
n_bg = 500
x_bg = np.linspace(0, 12, n_bg)
light_orange = np.array([1.0, 1.0, 1.0])
mid_orange   = np.array([237/255, 248/255, 170/255])
weight = np.where(x_bg <= 6, x_bg / 6, (12 - x_bg) / 6)
rgb = (1 - weight[:, np.newaxis]) * light_orange + weight[:, np.newaxis] * mid_orange
bg_img = rgb.reshape((1, n_bg, 3))
ax2.imshow(bg_img, aspect='auto', extent=[0, 12, 2.88, 2.94], origin='lower', zorder=0)

ax2.scatter(x_indices, y1, color=colors[0], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)
ax2.scatter(x_indices, y2, color=colors[1], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)
ax2.scatter(x_indices, y3, color=colors[2], s=SCATTER_SIZE, marker='o',
            alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR, zorder=3)

x_smooth = np.linspace(0, len(x_original)-1, 300)
ax2.plot(x_smooth, CubicSpline(x_indices, y1, bc_type="natural")(x_smooth),
         color=colors[0], linewidth=1.5, alpha=0.8, zorder=1)
ax2.plot(x_smooth, CubicSpline(x_indices, y2, bc_type="natural")(x_smooth),
         color=colors[1], linewidth=1.5, alpha=0.8, zorder=1)
ax2.plot(x_smooth, CubicSpline(x_indices, y3, bc_type="natural")(x_smooth),
         color=colors[2], linewidth=1.5, alpha=0.8, zorder=2)

ax2.set_xlim(0, 12)
ax2.set_ylim(2.88, 2.94)
ticks_idx = [0, 2, 4, 6, 8, 10, 12]
ticks_labels = ['0', '20', '40', '60', '40', '20', '0']
ax2.set_xticks(ticks_idx)
ax2.set_xticklabels(ticks_labels, fontsize=11)
ax2.tick_params(axis='y', labelsize=11)
ax2.set_xlabel('Electric field (kV/cm)', fontsize=12)
ax2.set_ylabel(r'$D_{0}$', fontsize=12)

# ==================== Panel 3: rotation angle scatter ====================
cmap = plt.cm.viridis
norm = plt.Normalize(vmin=300, vmax=900)      # colorbar range 300~900

for frac, nonfrac, d33 in zip(frac_vals, nonfrac_vals, d33_vals):
    color = cmap(norm(d33))
    ax3.scatter(frac, nonfrac, color=color, s=SCATTER_SIZE,
                alpha=SCATTER_ALPHA, edgecolors=EDGECOLOR)

upper = 60
ax3.plot([0, upper], [0, upper], 'r--', linewidth=1)
ax3.set_xlim(0, upper)
ax3.set_ylim(0, upper)
ax3.set_xticks([0, 15, 30, 45, 60])
ax3.set_yticks([0, 15, 30, 45, 60])
ax3.set_xlabel(r'$\langle\theta\rangle_\mathrm{fractal}$ (°)', fontsize=12)
ax3.set_ylabel(r'$\langle\theta\rangle_\mathrm{nonfractal}$ (°)', fontsize=12)
ax3.tick_params(axis='both', labelsize=11)
ax3.set_aspect('equal', adjustable='box')
ax3.grid(False)

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar_ticks = [300, 450, 600, 750, 900]
cbar = fig.colorbar(sm, cax=cax, ticks=cbar_ticks)
cbar.set_label(r'$d_{33}$ (pm/V)', fontsize=12)
cbar.ax.tick_params(labelsize=11, pad=1)      # tighten spacing between tick labels and axis
cbar.ax.set_xmargin(0)                        # remove extra whitespace inside the colorbar

# ==================== Save ====================
plt.savefig('combined_three_panels.png', dpi=300)   # no bbox_inches='tight'; keep the set size
plt.close()
print("Combined figure saved as combined_three_panels.png")
