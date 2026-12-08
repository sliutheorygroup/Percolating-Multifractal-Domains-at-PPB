import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('nature.mplstyle')

# Colors
colors = [
    (236/255, 128/255, 70/255),
    (28/255, 88/255, 210/255),
    (67/255, 155/255, 105/255)
]

# Load data
data = pd.read_csv('data.txt', delim_whitespace=True)

paths = {
    'Path 1': ('Path_1_alpha', 'Path1_falpha'),
    'Path 2': ('Path_2_alpha', 'Path2_falpha'),
    'Path 3': ('Path_3_alpha', 'Path3_falpha')
}

def select_markers(alpha, min_spacing=0.01):
    """
    Return the indices of points to keep:
    - the point with minimum alpha
    - the point with maximum alpha
    - intermediate points whose alpha differs from the previous kept point by > min_spacing
    """
    # Sort by alpha (harmless if already sorted)
    sorted_idx = np.argsort(alpha)
    alpha_sorted = alpha[sorted_idx]

    keep = []
    last_alpha = None
    for i, idx in enumerate(sorted_idx):
        a = alpha[idx]
        # The first point (minimum alpha) is always kept
        if i == 0:
            keep.append(idx)
            last_alpha = a
        # The last point (maximum alpha) is always kept
        elif i == len(sorted_idx) - 1:
            keep.append(idx)
        else:
            if a - last_alpha > min_spacing:
                keep.append(idx)
                last_alpha = a
    return keep

fig, ax = plt.subplots(figsize=(2.5, 2))

for (label, (alpha_col, falpha_col)), color in zip(paths.items(), colors):
    alpha = data[alpha_col].values
    falpha = data[falpha_col].values

    # Quadratic polynomial fit for a smooth curve
    coeffs = np.polyfit(alpha, falpha, 2)
    poly = np.poly1d(coeffs)
    alpha_smooth = np.linspace(alpha.min(), alpha.max(), 1000)
    falpha_smooth = poly(alpha_smooth)
    ax.plot(alpha_smooth, falpha_smooth, color=color, linewidth=1.5, alpha=0.95)

    # Select the original points that need markers
    keep = select_markers(alpha, min_spacing=0.015)
    ax.plot(alpha[keep], falpha[keep], color=color,
            marker='o', markersize=6, linestyle='None', alpha=0.85)

# Axis settings
ax.set_xlabel(r'$\alpha$', fontsize=11)
ax.set_ylabel(r'$f(\alpha)$', fontsize=11)
ax.set_xlim(1.85, 2.55)
ax.set_xticks([1.9, 2.1, 2.3, 2.5])
ax.tick_params(labelsize=10)

plt.tight_layout()
plt.savefig('multifractal_spectra_final.png', dpi=300)
plt.show()
