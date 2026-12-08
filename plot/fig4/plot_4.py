# -*- coding: utf-8 -*-
"""Curie-Weiss dielectric-peak fit for omega_f vs d33 data.

Fit model (both branches constrained to pass through the peak):
  Left  (x <= x_peak):  y = A_L / (x_c - x) + B_L,   B_L = y_peak - A_L/(x_c - x_peak)
  Right (x >= x_peak):  y = A_R / (x - x_0) + B_R,   B_R = y_peak - A_R/(x_peak - x_0)

Data file: result_temp.txt (space-separated, 3 columns, no header)
  col 0: T       — temperature (K), used for scatter colour
  col 1: omega_f — fractal domain proportion (x-axis, no percentage conversion)
  col 2: d33     — response (y-axis)
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm

# ===========================================================================
# 1. Read data (space-separated txt, no header)
# ===========================================================================
filename = "result_temp.txt"   # change to the actual file name
df = pd.read_csv(filename, sep=r'\s+', header=None, engine='python')
df.columns = ['T', 'omega_f', 'd33']

# Drop rows with missing values
df = df.dropna(subset=['T', 'omega_f', 'd33'])
T_all = df['T'].values.astype(float)
x_raw = df['omega_f'].values.astype(float)   # omega_f, no longer multiplied by 100
y_all = df['d33'].values.astype(float)
x_all = x_raw
n_all = len(T_all)

print(f"Loaded {n_all} points, x=[{x_all.min():.2f}, {x_all.max():.2f}], "
      f"y=[{y_all.min():.0f}, {y_all.max():.0f}]")

# ===========================================================================
# 2. Find peak
# ===========================================================================
idx_peak = np.argmax(y_all)
x_peak = x_all[idx_peak]
y_peak = y_all[idx_peak]

print(f"Peak: x = {x_peak:.2f}, y = {y_peak:.1f}")

# Both sides include the peak point
mask_left  = x_all <= x_peak
mask_right = x_all >= x_peak
x_left,  y_left  = x_all[mask_left],  y_all[mask_left]
x_right, y_right = x_all[mask_right], y_all[mask_right]

# ===========================================================================
# 3. Left fit:  y = A_L/(x_c - x) + B_L,  forced through peak
# ===========================================================================
def left_cw(x, A_L, x_c):
    return A_L / (x_c - x) + (y_peak - A_L / (x_c - x_peak))

# Adaptive initial values
x_c_guess = x_peak + 0.05
A_L_guess = (y_peak - y_left.min()) * (x_c_guess - x_peak) * 0.5
p0_left = [max(A_L_guess, 1e-3), x_c_guess]
bounds_left = ([0.0, x_peak + 1e-6], [np.inf, np.inf])
popt_left, pcov_left = curve_fit(left_cw, x_left, y_left, p0=p0_left,
                              bounds=bounds_left, maxfev=10000)
A_L, x_c = popt_left
B_L = y_peak - A_L / (x_c - x_peak)

# R^2 for left
y_pred_left = left_cw(x_left, *popt_left)
ssr_l = np.sum((y_left - y_pred_left)**2)
sst_l = np.sum((y_left - np.mean(y_left))**2)
r2_left = 1.0 - ssr_l / sst_l

print(f"\n  Left  (x <= {x_peak:.2f}): y = {A_L:.2f}/({x_c:.2f} - x) + {B_L:.2f}")
print(f"         R^2 = {r2_left:.4f},  n = {len(x_left)}")

# ===========================================================================
# 4. Right fit:  y = A_R/(x - x_0) + B_R,  forced through peak
# ===========================================================================
def right_cw(x, A_R, x0):
    return A_R / (x - x0) + (y_peak - A_R / (x_peak - x0))

x0_guess = x_peak - 0.05
A_R_guess = (y_peak - y_right.min()) * (x_peak - x0_guess) * 0.5
p0_right = [max(A_R_guess, 1e-3), x0_guess]
bounds_right = ([0.0, -np.inf], [np.inf, x_peak - 1e-6])
popt_right, pcov_right = curve_fit(right_cw, x_right, y_right, p0=p0_right,
                               bounds=bounds_right, maxfev=10000)
A_R, x0 = popt_right
B_R = y_peak - A_R / (x_peak - x0)

# R^2 for right
y_pred_right = right_cw(x_right, *popt_right)
ssr_r = np.sum((y_right - y_pred_right)**2)
sst_r = np.sum((y_right - np.mean(y_right))**2)
r2_right = 1.0 - ssr_r / sst_r

print(f"  Right (x >= {x_peak:.2f}): y = {A_R:.2f}/(x - {x0:.2f}) + {B_R:.2f}")
print(f"         R^2 = {r2_right:.4f},  n = {len(x_right)}")

# ===========================================================================
# 5. Overall R^2
# ===========================================================================
y_pred_all = np.concatenate([y_pred_left, y_pred_right])
y_cat = np.concatenate([y_left, y_right])
ssr_all = np.sum((y_cat - y_pred_all)**2)
sst_all = np.sum((y_cat - np.mean(y_cat))**2)
r2_all = 1.0 - ssr_all / sst_all
print(f"\n  Overall R^2 = {r2_all:.4f}")

# ===========================================================================
# 6. Smooth curves + residual band
# ===========================================================================
x_plot_left  = np.linspace(0.0, x_peak, 150)
y_plot_left  = left_cw(x_plot_left, *popt_left)
x_plot_right = np.linspace(x_peak, max(x_all.max(), 0.75), 150)
y_plot_right = right_cw(x_plot_right, *popt_right)

res_left  = y_left  - left_cw(x_left,  *popt_left)
res_right = y_right - right_cw(x_right, *popt_right)
s_left    = np.sqrt(np.mean(res_left**2))
s_right   = np.sqrt(np.mean(res_right**2))
res_all   = np.concatenate([res_left, res_right])
s_global  = np.sqrt(np.mean(res_all**2))

print(f"  RMSE left = {s_left:.1f},  RMSE right = {s_right:.1f}")
print(f"  Global RMSE = {s_global:.1f}")

# ===========================================================================
# 7. Publication rcParams (all font sizes increased by one step)
# ===========================================================================
plt.rcParams.update({
    "figure.dpi":           600,
    "font.sans-serif":      "arial",
    "mathtext.fontset":     "custom",
    "mathtext.fallback":    "stixsans",
    "font.size":            10,          # was 9 -> 10
    "axes.labelsize":       13.0,        # was 12.0 -> 13.0
    "xtick.labelsize":      11.0,        # was 10.0 -> 11.0
    "ytick.labelsize":      11.0,        # was 10.0 -> 11.0
    "axes.linewidth":       1,
    "grid.linewidth":       0.6,
    "xtick.major.width":    1,
    "ytick.major.width":    1,
    "xtick.minor.width":    1,
    "ytick.minor.width":    1,
    "axes.labelpad":        2.4,
    "xtick.major.size":     2.4,
    "ytick.major.size":     2.4,
    "xtick.minor.size":     1.8,
    "ytick.minor.size":     1.8,
    "xtick.major.pad":      1.2,
    "ytick.major.pad":      1.2,
    "lines.linewidth":      0.4,
    "lines.markeredgewidth":0.4,
    "lines.markersize":     4.0,
    "legend.fontsize":      10,          # was 9 -> 10
    "legend.edgecolor":     "C7",
    "legend.numpoints":     2,
    "legend.framealpha":    1.0,
    "legend.handlelength":  1.8,
    "legend.labelspacing":  0.35,
    "legend.handletextpad": 0.35,
    "legend.borderpad":     0.35,
    "legend.borderaxespad": 0.35,
})

# ===========================================================================
# 8. Plot — dual colormap: viridis (cold T ≤130K) + plasma (warm T ≥140K)
# ===========================================================================
T_unique = np.unique(T_all)
n_T = len(T_unique)
T_to_idx = {t: i for i, t in enumerate(T_unique)}
idx_all = np.array([T_to_idx[t] for t in T_all])

# Build the dual colormap
mask_low = T_unique <= 130
mask_high = T_unique >= 140
n_low = mask_low.sum()
n_high = mask_high.sum()
viridis_rgb = plt.cm.viridis(np.linspace(0.15, 0.85, n_low))[:, :3]
plasma_rgb  = plt.cm.plasma_r(np.linspace(0.15, 0.85, n_high))[:, :3]
dual_rgb = np.vstack([viridis_rgb, plasma_rgb])
cmap = ListedColormap(dual_rgb)

edge_colors = dual_rgb[idx_all]

boundaries = np.arange(n_T + 1) - 0.5
bnorm = BoundaryNorm(boundaries, n_T)

# All temperature values as major ticks, no minor ticks at all
all_ticks = np.arange(n_T)                         # one tick per temperature
all_labels = [f'{t:.0f}' for t in T_unique]       # show every temperature that appears

# ===========================================================================
# Print the colors corresponding to 120 K and 140 K
# ===========================================================================
def get_temp_color(temp):
    """Get the color for a given temperature from dual_rgb (RGB 0-1 and HEX)"""
    idx = np.where(np.isclose(T_unique, temp, atol=1e-3))[0]
    if len(idx) == 0:
        return None
    rgb = dual_rgb[idx[0]]
    hex_str = '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255),
                                           int(rgb[1]*255),
                                           int(rgb[2]*255))
    return rgb, hex_str

for t_name in [120.0, 140.0]:
    res = get_temp_color(t_name)
    if res:
        rgb, hexc = res
        print(f"Temperature {t_name:.0f} K → RGB = ({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}), HEX = {hexc}")
    else:
        print(f"Temperature {t_name:.0f} K not found in dataset.")

# ----- Plot -----
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ax.plot(x_plot_left,  y_plot_left,  color="#7f7f7f", lw=1.5, zorder=3)
ax.plot(x_plot_right, y_plot_right, color="#7f7f7f", lw=1.5, zorder=3)
ax.scatter(x_all, y_all, s=32, facecolors="none",
           edgecolors=edge_colors, lw=1.2, zorder=4, alpha=0.70)
ax.axvline(x_peak, color="grey", lw=0.5, ls="--", alpha=0.55)

# ---------- Added: annotate the peak ω_f value to the right of the dashed line ----------
ax.text(x_peak + 0.01, y_peak * 1.12, f"$\\omega_f = {x_peak:.3f}$",
        fontsize=9, color='grey', ha='left', va='top')
# ---------------------------------------------------------

# Colorbar: all temperature values as major ticks, minor ticks off
sm = ScalarMappable(norm=bnorm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, ticks=all_ticks, aspect=14)
cbar.ax.set_yticklabels(all_labels)
cbar.set_label("Temperature (K)", fontsize=11, labelpad= 3)   # larger font
cbar.ax.tick_params(labelsize=8, pad=1)                       # larger font
cbar.ax.minorticks_off()                                      # hide all minor ticks

# Axis labels
ax.set_xlabel(r"$\omega_f$", fontsize=11)                     # enlarged
ax.set_ylabel(r"$d_{33}^{\ast}$ (pm/V)", fontsize=11)                # enlarged

# x-axis ticks: fixed 0.00, 0.25, 0.50, 0.75 (two decimals)
ax.set_xticks([0, 0.25, 0.5, 0.75])
ax.set_xticklabels(['0.00', '0.25', '0.50', '0.75'])
ax.set_xlim(-0.025, 0.775)

# Dynamic y-axis range, tick interval 200
y_max_data = y_all.max()
y_top = np.ceil(y_max_data / 100) * 100 + 100
ax.set_ylim(0, y_top)
ax.set_yticks(np.arange(0, y_top + 1, 200))

fig.tight_layout(pad=0.5)
fig.savefig("line1_fit.png", dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig("line1_fit.pdf", dpi=600, bbox_inches="tight", facecolor="white")

print(f"\nExported: line1_fit.png/pdf  R^2 = {r2_all:.4f}")
