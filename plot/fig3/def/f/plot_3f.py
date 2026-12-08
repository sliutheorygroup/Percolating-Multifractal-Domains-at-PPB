import matplotlib.pyplot as plt
import numpy as np

plt.style.use('nature.mplstyle')

data = np.loadtxt('data.txt')
theta_f = data[:, 0]
theta_nf = data[:, 1]
d33 = data[:, 2]

mask = d33 > 300
theta_f_sel = theta_f[mask]
theta_nf_sel = theta_nf[mask]
d33_sel = d33[mask]

n_points = len(d33_sel)
print(f"Number of plotted data points: {n_points}")

fig, ax = plt.subplots(figsize=(2.5, 2))

sc = ax.scatter(theta_f_sel, theta_nf_sel, c=d33_sel,
                edgecolors='none', cmap='viridis',
                vmin=300, vmax=900, s=40, alpha=0.8)

ax.plot([0, 50], [0, 50], color='red', linestyle='--', linewidth=1)

ax.set_xlim(0, 50)
ax.set_ylim(0, 50)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_yticks([0, 10, 20, 30, 40, 50])
# No custom tick labels; use the default numeric style

ax.grid(False)

# Axis labels include (degree)
ax.set_xlabel(r'$\langle \Delta\theta \rangle_{\text{f}}$ (°)')
ax.set_ylabel(r'$\langle \Delta\theta \rangle_{\text{nf}}$ (°)')

cbar = plt.colorbar(sc, ax=ax)
cbar.set_ticks([300, 450, 600, 750, 900])
cbar.set_label(r'$d_{33}$ (pm/V)', labelpad=8)

plt.savefig('scatter.png', dpi=300, bbox_inches='tight')
plt.show()
