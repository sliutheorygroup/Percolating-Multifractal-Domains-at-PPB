import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('nature.mplstyle')

# Color definitions
colors = [
    (236/255, 128/255, 70/255),   # Path 1
    (28/255, 88/255, 210/255),    # Path 2
    (67/255, 155/255, 105/255)    # Path 3
]

# Load data
data = pd.read_csv('data.txt', delim_whitespace=True)

paths = {
    'Path 1': ('Path_1_alpha', 'Path1_falpha'),
    'Path 2': ('Path_2_alpha', 'Path2_falpha'),
    'Path 3': ('Path_3_alpha', 'Path3_falpha')
}

label_to_color = {label: c for label, c in zip(paths.keys(), colors)}

def select_markers(alpha, min_spacing=0.01):
    sorted_idx = np.argsort(alpha)
    alpha_sorted = alpha[sorted_idx]
    keep = []
    last_alpha = None
    for i, idx in enumerate(sorted_idx):
        a = alpha[idx]
        if i == 0:
            keep.append(idx)
            last_alpha = a
        elif i == len(sorted_idx) - 1:
            keep.append(idx)
        else:
            if a - last_alpha > min_spacing:
                keep.append(idx)
                last_alpha = a
    return keep

fig, ax = plt.subplots(figsize=(2.7, 2.2))

alpha_ranges = {}
f_at_extrema = {}

for (label, (alpha_col, falpha_col)), color in zip(paths.items(), colors):
    alpha = data[alpha_col].values
    falpha = data[falpha_col].values

    # Quadratic fit for a smooth curve
    coeffs = np.polyfit(alpha, falpha, 2)
    poly = np.poly1d(coeffs)
    alpha_smooth = np.linspace(alpha.min(), alpha.max(), 1000)
    falpha_smooth = poly(alpha_smooth)
    ax.plot(alpha_smooth, falpha_smooth, color=color, linewidth=1.5, alpha=0.95)

    # Mark the selected original data points
    keep = select_markers(alpha, min_spacing=0.015)
    ax.plot(alpha[keep], falpha[keep], color=color,
            marker='o', markersize=6.5, linestyle='None', alpha=0.85)

    # Extract the valid range and endpoint values
    valid = (falpha >= -1e-6) & (~np.isnan(alpha))
    alpha_valid = alpha[valid]
    f_valid = falpha[valid]
    if len(alpha_valid) == 0:
        continue
    amin = np.min(alpha_valid)
    amax = np.max(alpha_valid)
    idx_min = np.argmin(alpha_valid)
    idx_max = np.argmax(alpha_valid)
    f_at_min = f_valid[idx_min]
    f_at_max = f_valid[idx_max]
    alpha_ranges[label] = (amin, amax)
    f_at_extrema[label] = (f_at_min, f_at_max)

# Axis settings
ax.set_xlabel(r'$\alpha$', fontsize=12)
ax.set_ylabel(r'$f(\alpha)$', fontsize=12)
ax.set_xlim(1.85, 2.55)
ax.set_xticks([1.9, 2.1, 2.3, 2.5])
ax.tick_params(labelsize=11)

# Extend the lower bound to make room for annotations
ylim = ax.get_ylim()
y_bottom = ylim[0] - 0.15
ax.set_ylim(y_bottom, ylim[1])

# ========== Custom y coordinates for the three path arrows ==========
# You can edit these three values directly here, e.g. to [1.35, 1.28, 1.21]
y_arrow_values = [y_bottom + 0.46, y_bottom + 0.26, y_bottom + 0.06]

text_offset = 0.02  # vertical distance between text and arrow

# Draw annotations
for (label, (amin, amax)), y_arrow in zip(alpha_ranges.items(), y_arrow_values):
    f_min, f_max = f_at_extrema[label]
    delta = amax - amin
    path_color = label_to_color[label]

    # Vertical dashed lines
    ax.plot([amin, amin], [f_min - 0.05, y_arrow], color=path_color,
            linestyle='--', linewidth=0.8, alpha=0.7)
    ax.plot([amax, amax], [f_max - 0.05, y_arrow], color=path_color,
            linestyle='--', linewidth=0.8, alpha=0.7)

    # Double-headed arrow
    ax.annotate('', xy=(amin, y_arrow), xytext=(amax, y_arrow),
                arrowprops=dict(arrowstyle='<->', color=path_color, lw=1.0),
                clip_on=False)

    # Δα text
    ax.text((amin + amax) / 2, y_arrow + text_offset,
            f'$\\Delta\\alpha$ = {delta:.3f}',
            ha='center', va='bottom', fontsize=9.5, color=path_color)

plt.tight_layout()
plt.savefig('multifractal_spectra_with_Delta.png', dpi=300)
plt.show()
