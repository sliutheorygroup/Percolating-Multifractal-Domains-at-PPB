import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

plt.style.use('nature.mplstyle')

# ========== Load data ==========
# Panel 1 data
data = pd.read_csv('data2.txt', sep='\t')
x_original = data.iloc[:, 0].values
x_indices = np.arange(len(x_original))       # 0~12
y1 = data.iloc[:, 1].values
y2 = data.iloc[:, 2].values
y3 = data.iloc[:, 3].values

path2_trend = np.array([
    2.9281, 2.9300, 2.9242,
    2.9075,
    2.9127, 2.9217, 2.9247,
    2.9198, 2.9111, 2.9062,
    2.9020, 2.8910, 2.8860
])

# Panel 2 data
d33 = pd.read_csv('d33.txt', sep='\t', header=None)
E_raw = d33.iloc[:, 0].values
s1 = d33.iloc[:, 1].values
s2 = d33.iloc[:, 2].values
s3 = d33.iloc[:, 3].values

t = np.arange(len(E_raw))
t_dense = np.linspace(t.min(), t.max(), 500)

# Color definitions
colors = [
    (236/255, 128/255, 70/255),   # Path 1
    (28/255, 88/255, 210/255),    # Path 2
    (67/255, 155/255, 105/255)    # Path 3
]

# ========== Panel 1: fractal dimension (linear gradient background) ==========
plt.figure(figsize=(2.5, 2))

y_all = np.concatenate([y1, y2, y3])
y_pad = 0.05 * (y_all.max() - y_all.min())
y_lim = (y_all.min() - y_pad, y_all.max() + y_pad)
plt.ylim(2.88, 2.94)
plt.xlim(0, 12)

n_bg = 500
x_bg = np.linspace(0, 12, n_bg)

light_orange = np.array([1.0, 1, 1])
mid_orange   = np.array([237/255, 248/255, 170/255])

weight = np.where(x_bg <= 6, x_bg / 6, (12 - x_bg) / 6)
rgb = (1 - weight[:, np.newaxis]) * light_orange + weight[:, np.newaxis] * mid_orange
bg_img = rgb.reshape((1, n_bg, 3))

plt.imshow(bg_img, aspect='auto', extent=[0, 12, 2.88, 2.94],
           origin='lower', zorder=0)

plt.scatter(x_indices, y1, color=colors[0], s=40, marker='o',
            alpha=0.8, edgecolors='none', zorder=3)
plt.scatter(x_indices, y2, color=colors[1], s=40, marker='o',
            alpha=0.8, edgecolors='none')
plt.scatter(x_indices, y3, color=colors[2], s=40, marker='o',
            alpha=0.8, edgecolors='none', zorder=3)

x_smooth = np.linspace(0, len(x_original) - 1, 300)
plt.plot(x_smooth, CubicSpline(x_indices, y1, bc_type="natural")(x_smooth), color=colors[0],
         linewidth=1.5, alpha=0.8, zorder=1)
plt.plot(x_smooth, CubicSpline(x_indices, y2, bc_type="natural")(x_smooth), color=colors[1],
         linewidth=1.5, alpha=0.8)
plt.plot(x_smooth, CubicSpline(x_indices, y3, bc_type="natural")(x_smooth), color=colors[2],
         linewidth=1.5, alpha=0.8, zorder=2)

ticks_idx = [0, 2, 4, 6, 8, 10, 12]
ticks_labels = ['0', '20', '40', '60', '40', '20', '0']
plt.xticks(ticks_idx, ticks_labels, fontsize=10)
plt.yticks(fontsize=10)
plt.xlabel('Electric field (kV/cm)', fontsize=11)
plt.ylabel('Fractal dimension', fontsize=11)
plt.tight_layout()
plt.savefig('plot_path2_final.png', dpi=300, bbox_inches='tight')
plt.close()
print("Panel 1 saved as plot_path2_final.png")

# ========== Panel 2: strain hysteresis loop (with d33 annotations) ==========
plt.figure(figsize=(2.5, 2))

plt.scatter(E_raw, s2, color=colors[1], s=40, marker='o',
            alpha=0.75, edgecolors='none', zorder=3)
plt.scatter(E_raw, s3, color=colors[2], s=40, marker='o',
            alpha=0.75, edgecolors='none', zorder=3)

pchip_E2 = PchipInterpolator(t, E_raw)
pchip_s2 = PchipInterpolator(t, s2)
plt.plot(pchip_E2(t_dense), pchip_s2(t_dense), color=colors[1],
         linewidth=1.5, label='$[221]$', alpha=0.75)

pchip_E3 = PchipInterpolator(t, E_raw)
pchip_s3 = PchipInterpolator(t, s3)
plt.plot(pchip_E3(t_dense), pchip_s3(t_dense), color=colors[2],
         linewidth=1.5, label='$[\overline{1}11]$', alpha=0.75)

# ---------------- Added: d33 calculation and annotations ----------------
# Maximum electric field and its index
max_idx = np.argmax(E_raw)
E_max = E_raw[max_idx]

# Green curve (s3): electric field 0 -> max field (use data start as E=0)
E0_green = E_raw[0]
s3_0 = s3[0]
s3_max = s3[max_idx]
d33_green = (s3_max - s3_0) / (E_max - E0_green) * 1e5   # unit: pm/V

plt.plot([E0_green, E_max], [s3_0, s3_max], linestyle='--',
         color='gray', linewidth=1, zorder=2)
# Annotation, same color as the s3 curve (green)
plt.text(40, 0.09,
         r'$d_{{33}}^{\ast} = 809.8$ pm/V',
         color=colors[2], fontsize=8, ha='center', va='bottom')

# Blue curve (s2): max field -> E=0 after field removal (use data end as the returned-to-zero point)
E0_blue = E_raw[-1]
s2_0 = s2[-1]
s2_max = s2[max_idx]
d33_blue = (s2_max - s2_0) / (E_max - E0_blue) * 1e5   # pm/V

plt.plot([E_max, E0_blue], [s2_max, s2_0], linestyle='--',
         color='gray', linewidth=1, zorder=2)
plt.text(45, 0.82,
         r'$d_{{33}}^{\ast} = 418.7$ pm/V',
         color=colors[1], fontsize=8, ha='center', va='top')
# -----------------------------------------------------

plt.xticks([0, 20, 40, 60], fontsize=10)
plt.yticks([0, 0.2, 0.4, 0.6, 0.8], fontsize=10)
plt.xlim(-3, 65)
plt.ylim(-0.08, 0.88)
plt.xlabel('Electric field (kV/cm)', fontsize=11)
plt.ylabel('Strain (%)', fontsize=11)
plt.legend(fontsize=8.5, frameon=False, loc='upper left')
plt.tight_layout()
plt.savefig('plot_d33.png', dpi=300, bbox_inches='tight')
plt.close()
print("Panel 2 saved as plot_d33.png")
