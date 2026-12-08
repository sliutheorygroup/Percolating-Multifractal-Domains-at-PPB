"""
Plot D0 and Δα versus temperature on a dual y-axis figure (with error bars).
Data with T >= 200 K are treated as 0; points and lines are still drawn (at y = 0).
The T_onset arrow anchor stays at its original 200 K position.
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# ============ Style ============
if os.path.exists('nature.mplstyle'):
    plt.style.use('nature.mplstyle')
    print("Using nature.mplstyle style")
else:
    print("Warning: nature.mplstyle not found, using default style")
    plt.rcParams.update({
        'figure.figsize': (6, 3),
        'font.size': 9,
        'lines.linewidth': 1,
        'lines.markersize': 3.5,
        'axes.linewidth': 0.5,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })

# ============ Load results ============
npz_file = 'multifractal_results.npz'
txt_file = 'multifractal_results.txt'

if os.path.exists(npz_file):
    d = np.load(npz_file, allow_pickle=True)
    T = d['temps'].astype(float)
    D0 = d['D0'].astype(float)
    D0_err = d['D0_err'].astype(float)
    DA = d['Delta_alpha'].astype(float)
    DA_err = d['Delta_alpha_err'].astype(float)
    print(f"Read data from {npz_file}, {len(T)} temperature points in total")
elif os.path.exists(txt_file):
    rows = []
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) != 6:
                continue
            try:
                rows.append([float(p.strip()) for p in parts])
            except ValueError:
                continue
    arr = np.array(rows)
    T, D0, D0_err, _, DA, DA_err = arr.T
    print(f"Read data from {txt_file}, {len(T)} temperature points in total")
else:
    raise FileNotFoundError("Cannot find multifractal_results.npz or .txt")

# Sort by temperature
idx = np.argsort(T)
T = T[idx]
D0, D0_err = D0[idx], D0_err[idx]
DA, DA_err = DA[idx], DA_err[idx]

# ---------- Keep original values (for the T_onset arrow) ----------
DA_orig = DA.copy()
D0_orig = D0.copy()

# ---------- Treat T >= 200 K as 0 (points and lines are still drawn) ----------
mask_high = T >= 200
D0      = D0.copy();      D0[mask_high] = 0.0
DA      = DA.copy();      DA[mask_high] = 0.0
D0_err  = D0_err.copy();  D0_err[mask_high] = 0.0
DA_err  = DA_err.copy();  DA_err[mask_high] = 0.0

print(f"Set {np.sum(mask_high)} data points with T >= 200 K to 0 (points and connecting lines are still drawn)")

# ============ Create figure ============
fig, ax1 = plt.subplots(figsize=(6, 3))

# ---------- Left axis: D0 ----------
color1 = 'tab:blue'
ax1.set_xlabel('Temperature (K)', fontsize=14)
ax1.set_ylabel(r'$D_0$', color=color1, fontsize=14)

# fmt='o-' draws both markers and a connecting line, covering all temperature points (including those set to 0)
ax1.errorbar(T, D0, yerr=D0_err,
             fmt='o-', color=color1, linewidth=1, markersize=10,
             capsize=4, capthick=1.5, elinewidth=1.5, alpha=0.9,
             ecolor=color1, zorder=3)

ax1.tick_params(axis='y', labelcolor=color1, labelsize=13, length=4, width=1.2)
ax1.tick_params(axis='x', labelsize=13, length=4, width=1.2)
ax1.set_ylim(-0.15, 3.3)
ax1.set_yticks([0, 1.0, 2.0, 3.0])
ax1.set_yticklabels(['0.0', '1.0', '2.0', '3.0'])
ax1.set_xticks([50, 100, 150, 200, 250])
ax1.set_xlim(T.min() - 5, 255)

# ---------- Right axis: Δα ----------
ax2 = ax1.twinx()
color2 = 'tab:red'
ax2.set_ylabel(r'$\Delta \alpha$', color=color2, fontsize=14)

ax2.errorbar(T, DA, yerr=DA_err,
             fmt='o-', color=color2, linewidth=1, markersize=10,
             capsize=4, capthick=1.5, elinewidth=1.5, alpha=0.9,
             ecolor=color2, zorder=3)

ax2.tick_params(axis='y', labelcolor=color2, labelsize=13, length=4, width=1.2)
ax2.set_ylim(-0.15, 1.4)
ax2.set_yticks([0, 0.4, 0.8, 1.2])

# ============ PPB gradient gray band (110–150 K) ============
T_110, T_150 = 110.0, 150.0

y_low_lim, y_high_lim = ax2.get_ylim()
y_mid_axis = (y_low_lim + y_high_lim) / 2.0

M = 200
img = np.ones((M, 1, 4))
gray_rgb = (0.4, 0.4, 0.4)
for i in range(M):
    y = y_high_lim - (i + 0.5) / M * (y_high_lim - y_low_lim)
    if y >= y_mid_axis:
        f = (y - y_mid_axis) / (y_high_lim - y_mid_axis)
        r = gray_rgb[0] + (1.0 - gray_rgb[0]) * (1 - f)
        g = gray_rgb[1] + (1.0 - gray_rgb[1]) * (1 - f)
        b = gray_rgb[2] + (1.0 - gray_rgb[2]) * (1 - f)
        img[i, 0, :3] = [r, g, b]
        img[i, 0, 3] = 0.4
    else:
        img[i, 0, :3] = [1.0, 1.0, 1.0]
        img[i, 0, 3] = 0.4

ax2.imshow(img,
           extent=[T_110 - 5, T_150 + 5, y_low_lim, y_high_lim],
           aspect='auto', zorder=1, interpolation='bilinear')

# PPB text
mid_x = (T_110 + T_150) / 2
ax2.text(mid_x, y_low_lim + 1.48, 'PPB',
         ha='center', va='center', fontsize=12,
         color='black', fontweight='bold', zorder=5, clip_on=False)

# ============ T_onset arrow (position unchanged, anchor uses the original Δα value) ============
idx_200 = np.argmin(np.abs(T - 200))
T_200 = T[idx_200]
y_200 = DA_orig[idx_200]     # <- use the original value so the arrow's visual position stays unchanged

arrow_dx = 12
arrow_dy = 0.22
ax2.annotate('', xy=(T_200 + arrow_dx, y_200 + arrow_dy),
             xytext=(T_200, y_200),
             arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
             clip_on=False, zorder=6)

ax2.text(T_200 + arrow_dx + 2, y_200 + arrow_dy,
         r'$T_{\rm on}$', fontsize=12,
         color='black', fontweight='bold',
         ha='left', va='center', clip_on=False, zorder=6)

# ============ Save & show ============
fig.tight_layout()
output_file = 'temperature_fractal_plot.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Figure saved as: {output_file}")
print(f"Number of data points: {len(T)}")

plt.show()
