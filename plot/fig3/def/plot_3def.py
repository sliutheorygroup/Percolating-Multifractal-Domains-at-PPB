import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from pathlib import Path

# ================= Global style and fonts =================
nature_path = Path('nature.mplstyle')
if nature_path.exists():
    plt.style.use('nature.mplstyle')

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'hatch.linewidth': 1.5,
})

# ================= Canvas size parameters (inches) =================
ax_width_d = 2.2      # width of panel d
ax_width_e = 2.5      # width of panel e
ax_width_f = 2.2      # width of panel f
ax_height  = 2.0      # height of all panels
cbar_width = 0.15     # colorbar width

# Individually adjustable horizontal gaps
gap_de     = 1.5      # gap between d and e
gap_ef     = 1.0      # gap between e and f
gap_cbar_f = 0.15     # gap between panel f main plot and its colorbar

# The colorbar of panel d sits flush against the main plot, with no extra gap
total_width = (ax_width_d + cbar_width +
               gap_de +
               ax_width_e +
               gap_ef +
               ax_width_f + gap_cbar_f + cbar_width)
total_height = ax_height

fig = plt.figure(figsize=(total_width, total_height))

# Normalized coordinates
left = 0.0
bottom = 0.0
w_d  = ax_width_d / total_width
w_e  = ax_width_e / total_width
w_f  = ax_width_f / total_width
w_cb = cbar_width / total_width
w_gap_de = gap_de / total_width
w_gap_ef = gap_ef / total_width
w_gap_cbar_f = gap_cbar_f / total_width
h_ax = ax_height / total_height

# Create axes: panel d + colorbar d (flush)
ax_d = fig.add_axes([left, bottom, w_d, h_ax])
cax_d = fig.add_axes([left + w_d, bottom, w_cb, h_ax])

# Panel e
left_e = left + w_d + w_cb + w_gap_de
ax_e = fig.add_axes([left_e, bottom, w_e, h_ax])

# Panel f + colorbar f (with gap)
left_f = left_e + w_e + w_gap_ef
ax_f = fig.add_axes([left_f, bottom, w_f, h_ax])
cax_f = fig.add_axes([left_f + w_f + w_gap_cbar_f, bottom, w_cb, h_ax])

# ================= Panel d: XY slice z=27 =================
data = np.load('./d/cell_angles.npy')
n = 32
all_angles = np.full((n, n, n), np.nan, dtype=np.float32)
all_domain = np.zeros((n, n, n), dtype=bool)
for rec in data:
    all_angles[rec['z'], rec['y'], rec['x']] = rec['angle']
    all_domain[rec['z'], rec['y'], rec['x']] = rec['is_domain']

angles_slice = all_angles[27, :, :]
mask_slice   = all_domain[27, :, :]

grid_lw = 0.15
boundary_color = '#C0392B'
boundary_lw = 0.95
cmap = plt.cm.Blues
norm = Normalize(vmin=15, vmax=60)

def draw_boundary(ax, mask):
    m = mask.shape[0]
    for y in range(m):
        for x in range(m):
            if not mask[y, x]:
                continue
            x0, x1 = x, x+1
            y0, y1 = y, y+1
            if x == 0 or not mask[y, x-1]:
                ax.plot([x0, x0], [y0, y1], color=boundary_color, lw=boundary_lw, zorder=5)
            if x == m-1 or not mask[y, x+1]:
                ax.plot([x1, x1], [y0, y1], color=boundary_color, lw=boundary_lw, zorder=5)
            if y == 0 or not mask[y-1, x]:
                ax.plot([x0, x1], [y0, y0], color=boundary_color, lw=boundary_lw, zorder=5)
            if y == m-1 or not mask[y+1, x]:
                ax.plot([x0, x1], [y1, y1], color=boundary_color, lw=boundary_lw, zorder=5)

m = 32
ax_d.set_xlim(0, m)
ax_d.set_ylim(0, m)
ax_d.set_aspect('equal')
ax_d.axis('off')

for y in range(m):
    for x in range(m):
        ang = angles_slice[y, x]
        c = cmap(norm(ang)) if not np.isnan(ang) else '#DDDDDD'
        ax_d.add_patch(Rectangle((x, y), 1, 1, facecolor=c,
                                 edgecolor='#CCCCCC', lw=grid_lw, zorder=0))

# Hatching (narrower lines, denser spacing)
with mpl.rc_context({'hatch.linewidth': 0.95}):
    for y in range(m):
        for x in range(m):
            if mask_slice[y, x]:
                ax_d.add_patch(Rectangle((x, y), 1, 1, facecolor='none',
                                         edgecolor=boundary_color, lw=0,
                                         hatch='/////', alpha=0.6, zorder=1))

draw_boundary(ax_d, mask_slice)

# ---------- Legend directly below panel d ----------
with mpl.rc_context({'hatch.linewidth': 0.95}):
    legend_proxy = Rectangle((0, 0), 1, 1,
                             facecolor='none',
                             edgecolor=boundary_color,
                             hatch='/////',
                             alpha=0.6)
ax_d.legend(handles=[legend_proxy],
            labels=['Fractal domain'],
            loc='upper center',
            bbox_to_anchor=(0.5, -0.04),
            frameon=False,
            handlelength=1.5, handleheight=1.0, fontsize=12)
# -----------------------------------

sm_d = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm_d.set_array([])
cbar_d = fig.colorbar(sm_d, cax=cax_d, ticks=[15, 30, 45, 60])
cbar_d.set_label(r'$\Delta\theta$ (°)', labelpad=4, fontsize=13)
cbar_d.ax.tick_params(labelsize=13)

# ================= Panel e: angle distribution histogram =================
data_e = np.loadtxt('./e/cell_angles.txt', skiprows=1)
angles_e = data_e[:, 3]
is_domain_e = data_e[:, 4].astype(bool)

domain_angles = angles_e[is_domain_e]
nondomain_angles = angles_e[~is_domain_e]

bins = 60
bin_range = (0, 180)

# Draw Nonfractal first (blue, bottom), then Fractal (red, top) so Fractal stays on top
_, _, patches_non = ax_e.hist(nondomain_angles, bins=bins, range=bin_range, alpha=0.6,
                              color='blue', label='Nonfractal')
_, _, patches_dom = ax_e.hist(domain_angles, bins=bins, range=bin_range, alpha=0.6,
                              color='red', label='Fractal')

# Manually order the legend: Fractal on top, Nonfractal below
ax_e.legend(handles=[patches_dom[0], patches_non[0]],
            labels=['Fractal', 'Nonfractal'],
            frameon=False, fontsize=12)

ax_e.set_xlabel(r'$\Delta \theta$ (°)')
ax_e.set_ylabel('Counts')
ax_e.set_xticks([0, 30, 60, 90, 120, 150, 180])

# ================= Panel f: scatter plot =================
data_f = np.loadtxt('./f/data.txt')
theta_f = data_f[:, 0]
theta_nf = data_f[:, 1]
d33 = data_f[:, 2]

mask = d33 > 300
theta_f_sel = theta_f[mask]
theta_nf_sel = theta_nf[mask]
d33_sel = d33[mask]

print(f"Number of points: {len(d33_sel)}")

sc = ax_f.scatter(theta_f_sel, theta_nf_sel, c=d33_sel,
                  edgecolors='none', cmap='viridis',
                  vmin=300, vmax=900, s=60, alpha=0.8)
# Diagonal line in grey
ax_f.plot([7, 52], [7, 52], color='gray', linestyle='--', linewidth=1)
ax_f.set_xlim(7, 53)
ax_f.set_ylim(7, 53)
ax_f.set_xticks([10, 20, 30, 40, 50])
ax_f.set_yticks([10, 20, 30, 40, 50])
ax_f.grid(False)
ax_f.set_xlabel(r'$\langle \Delta\theta \rangle_{\mathrm{f}}$ (°)')
ax_f.set_ylabel(r'$\langle \Delta\theta \rangle_{\mathrm{nf}}$ (°)')

cbar_f = fig.colorbar(sc, cax=cax_f, ticks=[300, 450, 600, 750, 900])
cbar_f.set_label(r'$d_{33}^{\ast}$ (pm/V)', labelpad=8)
cbar_f.ax.tick_params(labelsize=13)

# ================= Save =================
plt.savefig('combined.png', dpi=300, bbox_inches='tight')
plt.show()
