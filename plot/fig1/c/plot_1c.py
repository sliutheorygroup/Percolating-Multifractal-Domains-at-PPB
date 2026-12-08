import matplotlib.pyplot as plt
import numpy as np
import os

# Color definitions
color1 = '#403990'  # purple, for KNN
color2 = '#F46F43'  # orange, for KNN-BNZ

# Check whether the style file exists
style_file = "nature.mplstyle"
if not os.path.exists(style_file):
    print(f"Warning: style file '{style_file}' not found, using the default style.")
    plt.style.use('default')
else:
    plt.style.use(style_file)

# Load the data
data = np.loadtxt('d33.txt')  # assumes space- or tab-separated

# Extract the columns
electric_field = data[:, 0]  # first column: electric field (kV/cm)
strain_knn = data[:, 1]       # second column: KNN strain (%)
strain_knn_bnz = data[:, 2]   # third column: KNN-BNZ strain (%)

# Create the figure, size changed to 2x2
plt.figure(figsize=(3, 2.8))

# Plot the data points with lines
plt.plot(electric_field, strain_knn, 
         marker='o', linestyle='-', color=color1, 
         label='KNN', markersize=7.5, linewidth=1.5, fillstyle='full',alpha=0.9)

plt.plot(electric_field, strain_knn_bnz, 
         marker='o', linestyle='-', color=color2, 
         label='KNN-BNZ', markersize=7.5, linewidth=1.5, fillstyle='full', alpha=0.9)

# ---------- Added: connect the two KNN-BNZ points at 0 and 60 kV/cm with a grey dashed line ----------
# Find the indices closest to 0 and 60 kV/cm (take the nearest point if there is no exact value)
idx_0 = np.argmin(np.abs(electric_field - 0))
idx_60 = np.argmin(np.abs(electric_field - 60))
# Corresponding strain values
y_0 = strain_knn_bnz[idx_0]
y_60 = strain_knn_bnz[idx_60]
# Draw the grey dashed line
plt.plot([0, 60], [y_0, y_60], color='grey', linestyle='--',
         linewidth=1.5, alpha=0.7, zorder=2)
# ------------------------------------------------------------------------

# Add the labels (title removed)
plt.xlabel('Electric field (kV/cm)', fontsize=13)  # changed to 13
plt.ylabel('Strain (%)', fontsize=13, labelpad=5)  # changed to 13
plt.yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
# Set the tick label font size and tick length
plt.tick_params(axis='both', which='major', labelsize=13, length=6)  # increased length=6

# Add the legend, placed inside the plot at the middle right
plt.legend(frameon=False, fontsize=12, loc='upper left', bbox_to_anchor=(-0.01, 1.01))

# Add the d33 value text next to each line
# Get the data range to determine the text position
x_min, x_max = np.min(electric_field), np.max(electric_field)
y_min, y_max = np.min(np.concatenate([strain_knn, strain_knn_bnz])), np.max(np.concatenate([strain_knn, strain_knn_bnz]))

# Compute the text positions (midpoint of the x-axis, y-axis near each of the two lines)
x_text_pos = x_min + 0.5 * (x_max - x_min)  # midpoint of the x-axis
y_text_knn = strain_knn[np.argmin(np.abs(electric_field - x_text_pos))]  # y value at the corresponding x position
y_text_knn_bnz = strain_knn_bnz[np.argmin(np.abs(electric_field - x_text_pos))]  # y value at the corresponding x position

# Add the KNN d33 value text
plt.text(x_text_pos + 10, y_text_knn - 0.067, r'$d_{33}^{\ast}=94.6$ pm/V', 
         color=color1, fontsize=11.7, ha='center', va='bottom')

# Add the KNN-BNZ d33 value text
plt.text(x_text_pos + 12, y_text_knn_bnz - 0.13, r'$d_{33}^{\ast}=809.8$ pm/V', 
         color=color2, fontsize=11.7, ha='center', va='top')

# Add a temperature annotation in the top-left corner
#plt.text(0.05, 0.95, r'$T=140$ K', transform=plt.gca().transAxes, 
#        fontsize=12, ha='left', va='top')

# Adjust the layout so everything fits inside the figure
plt.tight_layout(pad=0.3)  # reduce the padding so all figure content is fully shown

# Save the figure as fig1c.png with dpi set to 600
plt.savefig('fig1c.png', dpi=600, bbox_inches='tight')

# Show the figure
plt.show()

print("Figure saved as fig1c.png (dpi=600)")
