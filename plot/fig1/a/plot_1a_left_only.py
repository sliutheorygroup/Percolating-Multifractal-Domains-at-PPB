import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

plt.style.use('nature.mplstyle')

color1 = '#403990'
color2 = '#F46F43'

# ---------- Data loading ----------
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

# ---------- Get the exact position of the original left panel in the overall layout ----------
fig_temp = plt.figure(figsize=(8.5, 3))
gs_temp = GridSpec(2, 2, figure=fig_temp, width_ratios=[2.4, 1], height_ratios=[1, 1],
                   hspace=0.4, wspace=0.6)
ax_left_temp = fig_temp.add_subplot(gs_temp[:, 0])
ax_right_top_temp = fig_temp.add_subplot(gs_temp[0, 1])
ax_right_bottom_temp = fig_temp.add_subplot(gs_temp[1, 1])
plt.tight_layout()
left_bbox = ax_left_temp.get_position()
plt.close(fig_temp)

# ---------- Build the final figure (left panel only) ----------
fig = plt.figure(figsize=(8.5, 3))
ax_left = fig.add_axes(left_bbox)

# ---------- Dielectric data filter: keep only the points at <=300 K ----------
mask_knbz = x_knbz <= 300
x_knbz_plot = x_knbz[mask_knbz]
y_knbz_plot = y_knbz[mask_knbz]

ax_left.plot(x_knbz_plot, y_knbz_plot, marker='o', linestyle='-', color=color2,
             linewidth=1.5, markersize=7, zorder=3)

# Right d33 axis (all data kept; points above 320 are still drawn and clipped by xlim)
ax_left_d33 = ax_left.twinx()
ax_left_d33.plot(x_d33, y_d33, marker='o', linestyle='-', color=color1,
                 linewidth=1.5, markersize=7, zorder=3)
ax_left_d33.set_ylabel(r'$d_{33}^{\ast}$ (pm/V)', fontsize=13, color=color1)
ax_left_d33.set_ylim(0, 850)
ax_left_d33.set_yticks([0, 200, 400, 600, 800])
ax_left_d33.tick_params(axis='y', labelsize=13, labelcolor=color1, color='black', length=6)

# Left axis (epsilon_r) settings
ax_left.set_ylabel(r'$\epsilon_r$', fontsize=13, color=color2)
ax_left.set_ylim(0, 20500)
ax_left.tick_params(axis='y', labelsize=13, labelcolor=color2, color='black', length=6)

ax_left.set_xlabel('Temperature (K)', fontsize=13, labelpad=5)
ax_left.set_xlim(50, 320)
ax_left.tick_params(axis='x', labelsize=13, colors='black', length=6)
ax_left.set_xticks([100, 200, 300])
ax_left.grid(False)

# Hide unnecessary spines
ax_left.spines['right'].set_visible(False)
ax_left_d33.spines['left'].set_visible(False)
for spine in ax_left.spines.values():
    spine.set_linewidth(1.5)
for spine in ax_left_d33.spines.values():
    spine.set_linewidth(1.5)

# ---- PPB marker ----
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

# ---- T_on marker ----
idx_200 = np.argmin(np.abs(x_knbz - 200))
T_200, y_200 = x_knbz[idx_200], y_knbz[idx_200]
ax_left.annotate('', xy=(T_200+35, y_200-2000), xytext=(T_200+5, y_200-200),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.3),
                 ha='left', va='bottom', fontsize=10, color='black', fontweight='bold', clip_on=False)
ax_left.text(T_200+35, y_200-2000, '$T_{\\rm on}$', fontsize=11,
             color='black', fontweight='bold', ha='left', va='center')

plt.savefig('fig1a_left_only.png', dpi=300, bbox_inches='tight')
plt.show()
