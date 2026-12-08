#!/usr/bin/env python3
"""
Read cell_angles.txt and plot histograms of the rotation-angle distribution for domains (Fractal) and non-domains (Nonfractal).
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

data = np.loadtxt("cell_angles.txt", skiprows=1)  # skip the comment line
angles = data[:, 3]          # rotation angle
is_domain = data[:, 4].astype(bool)

domain_angles = angles[is_domain]
nondomain_angles = angles[~is_domain]

# Use the nature style
if Path("nature.mplstyle").exists():
    plt.style.use("nature.mplstyle")

plt.figure(figsize=(3, 2.2), dpi=200)
bins = 60
bin_range = (0, 180)

plt.hist(domain_angles, bins=bins, range=bin_range, alpha=0.6,
         label='Fractal', color='blue')
plt.hist(nondomain_angles, bins=bins, range=bin_range, alpha=0.6,
         label='Nonfractal', color='red')

plt.xlabel('Rotation angle (deg)')
plt.ylabel('Counts')
# No title
plt.legend(frameon=False, fontsize=7)
plt.xticks([0, 30, 60, 90, 120, 150, 180])
plt.tight_layout()
plt.savefig('angle_distribution.png', dpi=200)
plt.close()
print("Saved angle_distribution.png")
