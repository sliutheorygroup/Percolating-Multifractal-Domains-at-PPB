import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

plt.style.use('nature.mplstyle')

color1 = '#403990'
color2 = '#F46F43'

# ---------- Data loading (unchanged) ----------
data_knbz = np.loadtxt('KNN-BNZ.txt')
x_knbz, y_knbz = data_knbz[:, 0], data_knbz[:, 1]

data_knbz_pole_heating = np.loadtxt('KNN-BNZ_pole.txt')
x_knbz_pole_heating, y_knbz_pole_heating = data_knbz_pole_heating[:, 0], data_knbz_pole_heating[:, 1]

data_knbz_quench = np.loadtxt('KNN-BNZ-quench.txt')
x_knbz_quench, y_knbz_quench = data_knbz_quench[:, 0], data_knbz_quench[:, 1]

data_knbz_pole_fit = np.loadtxt('KNN_BNZ_pole_fit.txt')
x_knbz_pole_fit, y_knbz_pole_fit = data_knbz_pole_fit[:, 0], data_knbz_pole_fit[:, 1]

data_knbz_unpole_fit = np.loadtxt('KNN_BNZ_unpole_fit.txt')
x_knbz_unpole_fit, y_knbz_unpole_fit = data_knbz_unpole_fit[:, 0], data_knbz_unpole_fit[:, 1]

data_exp_knbz = np.loadtxt('exp_knbz.txt')
x_exp_knbz, y_exp_knbz = data_exp_knbz[:, 0], data_exp_knbz[:, 1]

data_knbz_pole = np.loadtxt('knbz_pole.txt')
x_knbz_pole, y_knbz_pole = data_knbz_pole[:, 0], data_knbz_pole[:, 1]

data_d33 = np.loadtxt('d33.txt')
x_d33, y_d33 = data_d33[:, 0], data_d33[:, 1]

# ---------- Figure size and layout ----------
fig = plt.figure(figsize=(8.5, 3))   # total width increased by 1.0 inch, height unchanged

# width_ratios: the right panel width should stay 7.5 * 1/3 = 2.5 inches
# Let the left panel ratio be r, then r/(r+1) * 8.5 = 8.5 - 2.5  => r ~= 2.4
gs = GridSpec(2, 2, figure=fig, width_ratios=[2.4, 1], height_ratios=[1, 1],
              hspace=0.4, wspace=0.6)   # wspace increased to widen the spacing

ax_left = fig.add_subplot(gs[:, 0])
ax_right_top = fig.add_subplot(gs[0, 1])
ax_right_bottom = fig.add_subplot(gs[1, 1])

# ========== Left panel ==========
ax_left.plot(x_knbz, y_knbz, marker='o', linestyle='-', color=color2,
             linewidth=1.5, markersize=7, zorder=3)

# Right d33 axis
ax_left_d33 = ax_left.twinx()
ax_left_d33.plot(x_d33, y_d33, marker='o', linestyle='-', color=color1,
                 linewidth=1.5, markersize=7, zorder=3)
ax_left_d33.set_ylabel(r'$d_{33}$ (pm/V)', fontsize=13, color=color1)
ax_left_d33.set_ylim(0, 850)
ax_left_d33.set_yticks([0, 200, 400, 600, 800])
ax_left_d33.tick_params(axis='y', labelsize=13, labelcolor=color1, color='black', length=6)

# Left axis (epsilon_r) settings
ax_left.set_ylabel(r'$\epsilon_r$', fontsize=13, color=color2)
ax_left.set_ylim(0, 20500)
ax_left.tick_params(axis='y', labelsize=13, labelcolor=color2, color='black', length=6)

ax_left.set_xlabel('Temperature (K)', fontsize=13, labelpad=5)
ax_left.set_xlim(50, 410)
ax_left.tick_params(axis='x', labelsize=13, colors='black', length=6)
ax_left.set_xticks([100, 200, 300, 400])
ax_left.grid(False)

# Hide unnecessary spines
ax_left.spines['right'].set_visible(False)
ax_left_d33.spines['left'].set_visible(False)
for spine in ax_left.spines.values():
    spine.set_linewidth(1.5)
for spine in ax_left_d33.spines.values():
    spine.set_linewidth(1.5)

# ---- Inset (position and size unchanged) ----
inset_ax = ax_left.inset_axes([0.66, 0.63, 0.28, 0.28])
inset_ax.plot(x_exp_knbz, y_exp_knbz, linestyle='-', color=color2, linewidth=2)
inset_ax.text(0.05, 0.95, 'Unpoled', fontsize=8, fontweight='bold',
              transform=inset_ax.transAxes, va='top', ha='left')
inset_ax.set_title('Experiment@100 kHz', fontsize=8, pad=5)
inset_ax.set_xlabel('Temperature (K)', fontsize=8, labelpad=3)
inset_ax.set_ylabel(r'$\epsilon_r$', fontsize=8, color='black')
inset_ax.set_xticks([200, 400, 600, 800])
inset_ax.set_xlim(145, 820)
inset_ax.tick_params(axis='both', labelsize=7, colors='black')
inset_ax.set_yticks([0, 2000, 4000, 6000, 8000])
inset_ax.set_ylim(0, 8000)
inset_ax.grid(False)

# PPB marker (inset)
idx_220 = np.argmin(np.abs(x_exp_knbz - 220))
idx_380 = np.argmin(np.abs(x_exp_knbz - 380))
T_220, y_220 = x_exp_knbz[idx_220], y_exp_knbz[idx_220]
T_380, y_380 = x_exp_knbz[idx_380], y_exp_knbz[idx_380]
y_bottom_inset = min(y_220, y_380) + 1400
inset_ax.plot([T_220, T_220], [y_220, y_bottom_inset], color='gray', linestyle='--', linewidth=1.0, alpha=0.9)
inset_ax.plot([T_380, T_380], [y_380, y_bottom_inset], color='gray', linestyle='--', linewidth=1.0, alpha=0.9)
inset_ax.annotate('', xy=(T_220-20, y_bottom_inset-300), xytext=(T_380+20, y_bottom_inset-300),
                  arrowprops=dict(arrowstyle='<->', color='black', lw=1.0), clip_on=False)
mid_inset = (T_220 + T_380) / 2
inset_ax.text(mid_inset, y_bottom_inset + 1000, 'PPB', ha='center', va='top',
              fontsize=6, color='black', fontweight='bold', clip_on=False)

# PPB marker (main panel)
idx_110 = np.argmin(np.abs(x_knbz - 110))
idx_150 = np.argmin(np.abs(x_knbz - 150))
T_110, y_110 = x_knbz[idx_110], y_knbz[idx_110]
T_150, y_150 = x_knbz[idx_150], y_knbz[idx_150]
y_bottom_left = min(y_110, y_150) - 1500
ax_left.plot([T_110, T_110], [y_110, y_bottom_left], color='gray', linestyle='--', linewidth=1.0, alpha=0.9)
ax_left.plot([T_150, T_150], [y_150, y_bottom_left], color='gray', linestyle='--', linewidth=1.0, alpha=0.9)
ax_left.annotate('', xy=(T_110, y_bottom_left), xytext=(T_150, y_bottom_left),
                 arrowprops=dict(arrowstyle='<->', color='black', lw=1.3), clip_on=False)
mid_left = (T_110 + T_150) / 2
ax_left.text(mid_left, y_bottom_left + 1500, 'PPB', ha='center', va='top',
             fontsize=8.5, color='black', fontweight='bold', clip_on=False)

# T_onset marker
idx_200 = np.argmin(np.abs(x_knbz - 200))
T_200, y_200 = x_knbz[idx_200], y_knbz[idx_200]
ax_left.annotate('', xy=(T_200+35, y_200-2000), xytext=(T_200+5, y_200-200),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.3),
                 ha='left', va='bottom', fontsize=10, color='black', fontweight='bold', clip_on=False)
ax_left.text(T_200+35, y_200-2000, '$T_{\\rm onset}$', fontsize=11,
             color='black', fontweight='bold', ha='left', va='center')

# ========== Right top panel (unchanged) ==========
ax_right_top.set_box_aspect(0.65)
mask_knbz_top = (x_knbz_pole_heating >= 75) & (x_knbz_pole_heating <= 185)
mask_quench_top = (x_knbz_quench >= 75) & (x_knbz_quench <= 185)
mask_pole_fit = (x_knbz_pole_fit >= 75) & (x_knbz_pole_fit <= 185)
mask_unpole_fit = (x_knbz_unpole_fit >= 75) & (x_knbz_unpole_fit <= 185)

ax_right_top.scatter(x_knbz_pole_heating[mask_knbz_top], y_knbz_pole_heating[mask_knbz_top],
                     s=40, color=color2, alpha=1.0, linewidths=1.0, marker='o', facecolors='none', edgecolors=color2, zorder=3)
ax_right_top.scatter(x_knbz_quench[mask_quench_top], y_knbz_quench[mask_quench_top],
                     s=40, color=color2, alpha=0.95, linewidths=1.0, marker='o', facecolors=color2, edgecolor='none', zorder=3)
ax_right_top.plot(x_knbz_pole_fit[mask_pole_fit], y_knbz_pole_fit[mask_pole_fit],
                  linestyle='--', color=color2, linewidth=1.5, zorder=2)
ax_right_top.plot(x_knbz_unpole_fit[mask_unpole_fit], y_knbz_unpole_fit[mask_unpole_fit],
                  linestyle='-', color=color2, linewidth=1.5, zorder=2)
ax_right_top.text(0.05, 0.95, 'UniPero', fontsize=9, fontweight='bold',
                  transform=ax_right_top.transAxes, va='top', ha='left')
legend_elements_top = [
    Line2D([0], [0], color=color2, linestyle='--', linewidth=1.5, marker='o',
           markerfacecolor='none', markeredgecolor=color2, markersize=4, markeredgewidth=1.0, label='Poled'),
    Line2D([0], [0], color=color2, linestyle='-', linewidth=1.5, marker='o',
           markerfacecolor=color2, markeredgecolor=color2, markersize=4, label='Unpoled')
]
ax_right_top.legend(handles=legend_elements_top, fontsize=8.5, frameon=False,
                    loc='lower right', handlelength=2.3, numpoints=1)
ax_right_top.set_xlabel('')
ax_right_top.set_ylabel(r'$\epsilon_r$', fontsize=13, color='black')
ax_right_top.set_xlim(70, 185)
ax_right_top.set_ylim(1000, 6500)
ax_right_top.set_xticks([100, 140, 180])
ax_right_top.set_xticklabels(['100', '140', '180'], fontsize=12)
ax_right_top.set_yticks([2000, 4000, 6000])
ax_right_top.tick_params(axis='both', labelsize=12, colors='black', length=6)
ax_right_top.grid(False)
for spine in ax_right_top.spines.values():
    spine.set_linewidth(1.5)

# ========== Right bottom panel (unchanged) ==========
ax_right_bottom.set_box_aspect(0.65)
mask_exp_bottom = (x_exp_knbz >= 170) & (x_exp_knbz <= 450)
mask_pole_bottom = (x_knbz_pole >= 170) & (x_knbz_pole <= 450)
ax_right_bottom.plot(x_exp_knbz[mask_exp_bottom], y_exp_knbz[mask_exp_bottom],
                     linestyle='-', color='black', linewidth=2)
ax_right_bottom.plot(x_knbz_pole[mask_pole_bottom], y_knbz_pole[mask_pole_bottom],
                     linestyle='--', color='black', linewidth=1.5)
ax_right_bottom.text(0.05, 0.95, 'Experiment@200 kHz', fontsize=9, fontweight='bold',
                     transform=ax_right_bottom.transAxes, va='top', ha='left')
ax_right_bottom.set_xlabel('Temperature (K)', fontsize=13, labelpad=5)
ax_right_bottom.set_ylabel(r'$\epsilon_r$', fontsize=12, color='black')
ax_right_bottom.set_xlim(170, 430)
ax_right_bottom.set_ylim(500, 1700)
ax_right_bottom.set_xticks([200, 300, 400])
ax_right_bottom.set_yticks([500, 1000, 1500])
ax_right_bottom.tick_params(axis='both', labelsize=12, colors='black', length=6)
ax_right_bottom.grid(False)
legend_elements_bottom = [
    Line2D([0], [0], color='black', linestyle='--', linewidth=1.5, label='Poled'),
    Line2D([0], [0], color='black', linestyle='-', linewidth=1.5, label='Unpoled')
]
ax_right_bottom.legend(handles=legend_elements_bottom, fontsize=8.5, frameon=False,
                       loc='lower right', handlelength=2.3)
for spine in ax_right_bottom.spines.values():
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig('fig1a_modified.png', dpi=300, bbox_inches='tight')
plt.show()
