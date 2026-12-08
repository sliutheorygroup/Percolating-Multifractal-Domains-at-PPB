import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ========== Load the path file path3.txt ==========
path_data = np.loadtxt('path3.txt')                     # shape (7,3)
path_vecs = path_data / np.linalg.norm(path_data, axis=1, keepdims=True)

# ========== 3D arrow tool (enhanced version) ==========
def create_3d_arrow(start, direction, length=0.8, shaft_radius=0.04,
                    head_radius=0.12, head_length=0.2, resolution=20):
    direction = np.array(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    if np.allclose(direction, [0, 0, 1]):
        ortho1 = np.array([1.0, 0.0, 0.0])
    else:
        ortho1 = np.cross(direction, [0, 0, 1])
    ortho1 /= np.linalg.norm(ortho1)
    ortho2 = np.cross(direction, ortho1)
    shaft_length = length - head_length
    theta = np.linspace(0, 2 * np.pi, resolution)
    shaft_points = []
    for t in theta:
        base = start + shaft_radius * (np.cos(t) * ortho1 + np.sin(t) * ortho2)
        top = base + shaft_length * direction
        shaft_points.append((base, top))
    shaft_faces = []
    for i in range(resolution):
        j = (i + 1) % resolution
        base_i, top_i = shaft_points[i]
        base_j, top_j = shaft_points[j]
        shaft_faces.append([base_i, top_i, top_j])
        shaft_faces.append([base_i, top_j, base_j])
    cone_base_center = start + shaft_length * direction
    cone_tip = cone_base_center + head_length * direction
    cone_ring = [
        cone_base_center + head_radius * (np.cos(t) * ortho1 + np.sin(t) * ortho2)
        for t in theta
    ]
    head_faces = []
    for i in range(resolution):
        j = (i + 1) % resolution
        head_faces.append([cone_tip, cone_ring[i], cone_ring[j]])
    return shaft_faces + head_faces

def add_arrow(ax, xi, yi, zi, color='red', alpha=0.95, edgecolor=None):
    """Draw a 3D arrow starting from the origin, with custom color and transparency"""
    direction = np.array([xi, yi, zi], dtype=float)
    faces = create_3d_arrow(np.zeros(3), direction,
                            length=1.0, shaft_radius=0.03,
                            head_radius=0.08, head_length=0.15, resolution=20)
    n = len(faces)
    if edgecolor is None:
        edgecolor = color
    poly = Poly3DCollection(faces, facecolors=[color]*n,
                            edgecolors=[edgecolor]*n, shade=True, alpha=alpha)
    ax.add_collection3d(poly)

def draw_axes(ax):
    """Draw only the three coordinate axis arrows (no labels)"""
    axes = [np.array([-1.,0.,0.]),
            np.array([0.,1.,0.]),
            np.array([0.,0.,1.])]
    for direction in axes:
        faces = create_3d_arrow(np.zeros(3), direction,
                                length=1.35, shaft_radius=0.025,
                                head_radius=0.08, head_length=0.15, resolution=16)
        poly = Poly3DCollection(faces, facecolors=['black']*len(faces),
                                edgecolors=['none']*len(faces), shade=True)
        ax.add_collection3d(poly)
    ax.scatter(0, 0, 0, c='black', s=40)

def setup_ax(ax):
    ax.set_xlim([-1.35, 1.35])
    ax.set_ylim([-1.35, 1.35])
    ax.set_zlim([-1.35, 1.35])
    ax.set_box_aspect([1, 1, 1])
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_visible(False)
    ax.xaxis.line.set_visible(False)
    ax.yaxis.line.set_visible(False)
    ax.zaxis.line.set_visible(False)

# ========== Generate the sphere & equatorial plane ==========
u = np.linspace(0, 2*np.pi, 80)
v_up = np.linspace(0, np.pi/2, 30)
x_up = np.outer(np.cos(u), np.sin(v_up))
y_up = np.outer(np.sin(u), np.sin(v_up))
z_up = np.outer(np.ones(np.size(u)), np.cos(v_up))

v_down = np.linspace(np.pi/2, np.pi, 30)
x_down = np.outer(np.cos(u), np.sin(v_down))
y_down = np.outer(np.sin(u), np.sin(v_down))
z_down = np.outer(np.ones(np.size(u)), np.cos(v_down))

r = np.linspace(0, 1, 30)
theta = np.linspace(0, 2*np.pi, 80)
R, Theta = np.meshgrid(r, theta)
X_plane = R * np.cos(Theta)
Y_plane = R * np.sin(Theta)
Z_plane = np.zeros_like(X_plane)

# ========== Plotting ==========
fig = plt.figure(figsize=(7, 6), facecolor='white')
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax = fig.add_subplot(111, projection='3d')

# Upper hemisphere
ax.plot_surface(x_up, y_up, z_up, alpha=0.15, color='darkorange',
                rstride=1, cstride=1, linewidth=0, shade=True)
# Lower hemisphere
ax.plot_surface(x_down, y_down, z_down, alpha=0.15, color='darkorange',
                rstride=1, cstride=1, linewidth=0, shade=True)
# Equatorial plane
ax.plot_surface(X_plane, Y_plane, Z_plane, alpha=0.15, color='gray',
                rstride=5, cstride=5, linewidth=0)

# ---------- Draw only the 7 vectors from path3.txt ----------
# Connecting line (evolution trajectory)
ax.plot(path_vecs[:,0], path_vecs[:,1], path_vecs[:,2],
        color='gray', alpha=0.5, linewidth=1.5)

# Highlight color (RGB 122,240,196) and translucent gray-white
highlight_color = (122/255, 240/255, 196/255)
gray_color = 'lightgray'
highlight_indices = {0, 3, 6}    # 1st, 4th, 7th

for i, vec in enumerate(path_vecs):
    if i in highlight_indices:
        add_arrow(ax, *vec, color=highlight_color, alpha=0.9, edgecolor=highlight_color)
    else:
        add_arrow(ax, *vec, color=gray_color, alpha=0.4, edgecolor=gray_color)

# Coordinate axis arrows (no labels)
draw_axes(ax)
setup_ax(ax)
ax.view_init(elev=15, azim=120)

fig.savefig('full_sphere_only_path.png', dpi=300, facecolor='white')
plt.close(fig)

print("Image saved: full_sphere_only_path.png")
