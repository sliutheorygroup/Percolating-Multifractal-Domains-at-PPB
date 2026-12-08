import numpy as np
import matplotlib.pyplot as plt
import os

# Set the Nature journal style and figure size
plt.style.use('nature.mplstyle')
plt.figure(figsize=(1, 2))  # set to 1.5x2 inches

def read_xrd_data(filename='all.txt'):
    """
    Read the XRD data file
    First column: angle
    Second column: KNN values
    Third column: KNN-BNZ values
    """
    if not os.path.exists(filename):
        print(f"Error: file {filename} does not exist")
        return None, None, None
    
    data = np.loadtxt(filename)
    two_theta = data[:, 0]  # first column is the angle
    knn_intensity = data[:, 1]  # second column is the KNN intensity
    knn_bnz_intensity = data[:, 2]  # third column is the KNN-BNZ intensity
    return two_theta, knn_intensity, knn_bnz_intensity

# Read the data
two_theta, knn_intensity, knn_bnz_intensity = read_xrd_data('all.txt')

if two_theta is None:
    print("Error: cannot read the data file")
    exit()

# Custom colors
custom_colors = ['#403990', '#F46F43']  # first color for KNN, second for KNN-BNZ

# Normalize both curves so that their heights match
# Find the maximum of each curve
knn_max = np.max(knn_intensity)
knn_bnz_max = np.max(knn_bnz_intensity)

# Normalize to the 0-1 range
knn_normalized = knn_intensity / knn_max
knn_bnz_normalized = knn_bnz_intensity / knn_bnz_max

# Set the offsets
vertical_gap = 0.3  # vertical spacing between the two curves
base_offset = 0.2  # base offset, shifts both curves upward

# Apply the offsets
knn_offset_intensity = knn_normalized + base_offset
knn_bnz_offset_intensity = knn_bnz_normalized + base_offset + 1.0 + vertical_gap

# Plot KNN (first curve)
plt.plot(two_theta, knn_offset_intensity, 
         color=custom_colors[0], 
         linewidth=1.2,
         label='KNN')

# Plot KNN-BNZ (second curve)
plt.plot(two_theta, knn_bnz_offset_intensity, 
         color=custom_colors[1], 
         linewidth=1.2,
         label='KNN-BNZ')

# Set the axis labels
plt.xlabel(r'$2\theta$ (degree)', fontsize=9)
plt.ylabel('Intensity (a.u.)', fontsize=9, labelpad=7)

# Set the x-axis range
x_min, x_max = np.min(two_theta), np.max(two_theta)
plt.xlim(x_min, x_max)

# Set the y-axis range
# Compute a suitable y-axis range so that both curves are fully visible with headroom at the top
y_min = base_offset - 0.1
y_max = base_offset + 1.0 + vertical_gap + 1.0 + 0.2
plt.ylim(y_min, y_max)

# Set the tick label font size
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)

# Hide the y-axis ticks
plt.yticks([])

# Add a legend

# Set the axis line width
plt.tick_params(width=1)  # tick line width
ax = plt.gca()
ax.spines['bottom'].set_linewidth(1)
ax.spines['left'].set_linewidth(1)
ax.spines['top'].set_linewidth(1)
ax.spines['right'].set_linewidth(1)

# Adjust the layout automatically so labels are fully shown
plt.tight_layout()

# Save the figure (high resolution, suitable for publication)
plt.savefig('knn_knn-bnz_stack_plot_corrected.png', dpi=300, bbox_inches='tight')

# Show the figure
plt.show()

print("Corrected stacked KNN and KNN-BNZ plot saved as 'knn_knn-bnz_stack_plot_corrected.png'")

