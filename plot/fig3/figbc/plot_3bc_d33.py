import matplotlib.pyplot as plt
import numpy as np
import os

# Use style (if the file exists)
if os.path.exists('nature.mplstyle'):
    plt.style.use('nature.mplstyle')

# ==================== Data reading ====================
DATA_FILE = "rotation_angle_summary.txt"
delta_theta = []
d33_list = []

with open(DATA_FILE, 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('suffix') or line.startswith('--'):
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        try:
            frac = float(parts[3])       # θ_fractal
            nonfrac = float(parts[5])    # θ_nonfractal
            d33 = float(parts[9]) if len(parts) >= 10 and parts[9] != 'N/A' else None
        except (ValueError, IndexError):
            continue
        # Keep only valid d33 values; adjust the filter as needed (e.g. d33 > 300)
        if d33 is not None:
            delta_theta.append(nonfrac - frac)
            d33_list.append(d33)

# ==================== Plotting ====================
plt.figure(figsize=(4, 3.5))
plt.scatter(delta_theta, d33_list, s=40, alpha=0.8, edgecolors='none',
            color=(67/255, 155/255, 105/255))   # green tone, same as the original Path 3 color

plt.xlabel(r'$\Delta\theta$ (°)')   # or a more detailed label: $\theta_\mathrm{nonfractal} - \theta_\mathrm{fractal}$
plt.ylabel(r'$d_{33}$ (pm/V)')
plt.tick_params(labelsize=11)
plt.tight_layout()
plt.savefig('delta_theta_vs_d33.png', dpi=300)
plt.close()

print("Figure saved as delta_theta_vs_d33.png")
