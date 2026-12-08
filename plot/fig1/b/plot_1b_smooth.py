import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

# Set the Nature journal style and figure size
plt.style.use('nature.mplstyle')
plt.figure(figsize=(1.5, 2))  # set to 1.5x2 inches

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

def process_nonzero_data(angles, intensities, threshold=0.01):
    """
    Process the nonzero data points, including joining and smoothing
    
    Parameters:
    angles: angle array
    intensities: intensity array
    threshold: threshold below which points are treated as noise/zero
    
    Returns:
    processed angle and intensity arrays
    """
    # Find the nonzero data points
    nonzero_mask = intensities > threshold
    
    if not np.any(nonzero_mask):
        print("Warning: no nonzero data points found")
        return angles, intensities
    
    # Get the indices of the nonzero data
    nonzero_indices = np.where(nonzero_mask)[0]
    
    # Find the contiguous nonzero segments
    segments = []
    current_segment = []
    
    for i in range(len(nonzero_indices)):
        if i == 0:
            current_segment.append(nonzero_indices[i])
        else:
            if nonzero_indices[i] == nonzero_indices[i-1] + 1:
                current_segment.append(nonzero_indices[i])
            else:
                segments.append(current_segment)
                current_segment = [nonzero_indices[i]]
    
    if current_segment:
        segments.append(current_segment)
    
    # Interpolate and smooth each contiguous segment
    smoothed_angles = []
    smoothed_intensities = []
    
    for segment in segments:
        if len(segment) < 5:  # skip segments that are too short
            continue
            
        # Get the data of the current segment
        seg_angles = angles[segment]
        seg_intensities = intensities[segment]
        
        # Use cubic spline interpolation to increase the data density
        if len(seg_angles) > 3:
            interp_func = interp1d(seg_angles, seg_intensities, kind='cubic', fill_value='extrapolate')
            
            # Create denser angle points
            angle_min, angle_max = seg_angles.min(), seg_angles.max()
            dense_angles = np.linspace(angle_min, angle_max, len(segment) * 5)
            dense_intensities = interp_func(dense_angles)
            
            # Gaussian smoothing
            sigma = 1.0  # standard deviation of the Gaussian kernel, adjustable as needed
            smoothed = gaussian_filter1d(dense_intensities, sigma=sigma)
            
            # Append to the results
            smoothed_angles.append(dense_angles)
            smoothed_intensities.append(smoothed)
    
    if not smoothed_angles:
        print("Warning: not enough data points for smoothing")
        return angles, intensities
    
    # Merge all segments
    final_angles = np.concatenate(smoothed_angles)
    final_intensities = np.concatenate(smoothed_intensities)
    
    return final_angles, final_intensities

# Read the data
two_theta, knn_intensity, knn_bnz_intensity = read_xrd_data('all.txt')

if two_theta is None:
    print("Error: cannot read the data file")
    exit()

# Process the nonzero points and smooth them
knn_angles, knn_smoothed = process_nonzero_data(two_theta, knn_intensity, threshold=0.01)
knn_bnz_angles, knn_bnz_smoothed = process_nonzero_data(two_theta, knn_bnz_intensity, threshold=0.01)

# Custom colors
custom_colors = ['#403990', '#F46F43']  # first color for KNN, second for KNN-BNZ

# Normalize both curves so that their heights match
knn_max = np.max(knn_smoothed) if len(knn_smoothed) > 0 else 1
knn_bnz_max = np.max(knn_bnz_smoothed) if len(knn_bnz_smoothed) > 0 else 1

knn_normalized = knn_smoothed / knn_max
knn_bnz_normalized = knn_bnz_smoothed / knn_bnz_max

# Set the offsets
vertical_gap = 0.5  # vertical spacing between the two curves
base_offset = 0.2  # base offset, shifts both curves upward

# Apply the offsets
knn_offset_intensity = knn_normalized + base_offset
knn_bnz_offset_intensity = knn_bnz_normalized + base_offset + 1.0 + vertical_gap

# Plot KNN (first curve)
plt.plot(knn_angles, knn_offset_intensity, 
         color=custom_colors[0], 
         linewidth=1.5,  # slightly thicker line
         label='KNN')

# Plot KNN-BNZ (second curve)
plt.plot(knn_bnz_angles, knn_bnz_offset_intensity, 
         color=custom_colors[1], 
         linewidth=1.5,  # slightly thicker line
         label='KNN-BNZ')

# Set the axis labels
plt.xlabel(r'$2\theta$ (degree)', fontsize=9)
plt.ylabel('Intensity (a.u.)', fontsize=9)

# Set the x-axis range
x_min = min(knn_angles.min(), knn_bnz_angles.min()) if len(knn_angles) > 0 and len(knn_bnz_angles) > 0 else np.min(two_theta)
x_max = max(knn_angles.max(), knn_bnz_angles.max()) if len(knn_angles) > 0 and len(knn_bnz_angles) > 0 else np.max(two_theta)
plt.xlim(x_min, x_max)

# Set the y-axis range
y_min = base_offset - 0.1
y_max = base_offset + 1.0 + vertical_gap + 1.0 + 0.3  # leave 0.3 of headroom at the top
plt.ylim(y_min, y_max)

# Set the tick label font size
plt.xticks(fontsize=7)
plt.yticks(fontsize=7)

# Hide the y-axis ticks
plt.yticks([])

# Add a legend
plt.legend(fontsize=6, frameon=False, loc='upper right')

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
plt.savefig('knn_knn-bnz_stack_plot_smoothed.png', dpi=300, bbox_inches='tight')

# Show the figure
plt.show()

print("Smoothed stacked KNN and KNN-BNZ plot saved as 'knn_knn-bnz_stack_plot_smoothed.png'")

