"""Domain identification and fractal analysis for every temperature folder.

This is an adapted version of cal_all_fractal_v4.py. The original script
analysed a single working directory; this one walks a fixed list of
temperature sub-directories, so it can be launched from anywhere.

Expected layout:

    raw_data/
        cal_fractal_domains.py    (this file)
        20/   knbz_reordered.npy   acf_standard/tau999_acf_values.txt ...
        40/   ...
        ...
        300/  ...

Per temperature the script writes, inside that temperature folder:
    domain_labels_3d.npy    int labels, -1 background, -2 unstable, 0 unassigned
    domain_labels.txt       the same array flattened
    analysis_summary.txt    the summary reported on stdout

It also writes fractal_domains_summary.txt next to this script, holding one
row per temperature.

Requirements: numpy, and scipy for connected-component labelling. If scipy is
missing a pure-numpy fallback is used (slower but identical in result).
"""

import os
import time
import traceback
from collections import deque

import numpy as np

try:
    from scipy.ndimage import label as nd_label
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ==================== Parameters ====================
GRID_SIZE = 32
N_CELLS = GRID_SIZE ** 3

# Cells with mean polarization magnitude below this are background.
MIN_POLARIZATION_MAGNITUDE = 0.1

# Cells with autocorrelation below this are treated as unstable.
MU_THRESHOLD = 0.5

# Region growing.
MIN_REGION_SIZE = 30
DIRECTION_COS_THRESHOLD = 0.866

# Merging regions into domains.
DOMAIN_MERGE_DIRECTION_THRESHOLD = 0.866
REGION_CONSISTENCY_THRESHOLD = 0.866
MIN_DOMAIN_SIZE = 30

# Smallest connected region kept when computing the fractal dimension.
MIN_REGION_SIZE_FRACTAL = 30

# Temperature sub-directories, in Kelvin.
TEMPS = [20, 40, 60, 80, 100, 110, 120, 130, 140, 150, 160, 170, 180,
         190, 200, 210, 220, 230, 240, 250, 260, 300]

POLAR_FILENAME = "knbz_reordered.npy"
ACF_DIR = "acf_standard"
ACF_VALUES = "tau999_acf_values.txt"
ACF_STDS = "tau999_stds.txt"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==================== Fractal dimension (box counting) ====================
def calculate_fractal_dimension(mask_3d, box_sizes=None):
    """Box-counting fractal dimension of a 3D binary mask."""
    if box_sizes is None:
        max_size = min(mask_3d.shape)
        box_sizes = [2, 4, 8, 16, 32]

    valid_sizes = [size for size in box_sizes if size <= max_size]
    counts = []

    for box_size in valid_sizes:
        count = 0
        for i in range(0, mask_3d.shape[0], box_size):
            for j in range(0, mask_3d.shape[1], box_size):
                for k in range(0, mask_3d.shape[2], box_size):
                    sub_block = mask_3d[
                        i:min(i + box_size, mask_3d.shape[0]),
                        j:min(j + box_size, mask_3d.shape[1]),
                        k:min(k + box_size, mask_3d.shape[2]),
                    ]
                    if np.any(sub_block > 0):
                        count += 1
        counts.append(count)

    if len(valid_sizes) <= 1:
        return {"fractal_dim": 0.0, "r_squared": 0.0,
                "box_sizes": valid_sizes, "counts": counts}

    log_sizes = np.log(np.array(valid_sizes, dtype=float))
    log_counts = np.log(np.array(counts, dtype=float))

    design = np.vstack([log_sizes, np.ones(len(log_sizes))]).T
    slope, intercept = np.linalg.lstsq(design, log_counts, rcond=None)[0]
    fractal_dim = -slope
    ss_res = np.sum((log_counts - (slope * log_sizes + intercept)) ** 2)
    ss_tot = np.sum((log_counts - np.mean(log_counts)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "box_sizes": valid_sizes,
        "counts": counts,
        "fractal_dim": fractal_dim,
        "r_squared": r_squared,
    }


# ==================== Percolation check ====================
def check_percolation(mask_3d, grid_size=GRID_SIZE):
    """Check whether a region spans the full box along x, y or z.

    A direction counts as percolating when the cell coordinates of the region
    cover every index from 0 to grid_size - 1 on that axis.
    """
    coords = np.argwhere(mask_3d)
    if coords.shape[0] == 0:
        return False, {"x": False, "y": False, "z": False}

    full_set = set(range(grid_size))
    perc = {}
    for axis, axis_name in enumerate(["x", "y", "z"]):
        perc[axis_name] = set(coords[:, axis]) == full_set

    return any(perc.values()), perc


# ==================== Connected components (scipy fallback) ====================
def _label_26_fallback(mask_bool):
    """Pure-numpy 26-neighbour connected component labelling.

    Only used when scipy is unavailable. Returns (labels, count) with labels
    starting at 1, matching scipy.ndimage.label for a full 3x3x3 structure.
    """
    shape = mask_bool.shape
    labels = np.zeros(shape, dtype=np.int32)
    n_labels = 0
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1)
               for dy in (-1, 0, 1)
               for dz in (-1, 0, 1)
               if not (dx == 0 and dy == 0 and dz == 0)]

    for start in np.argwhere(mask_bool):
        sx, sy, sz = int(start[0]), int(start[1]), int(start[2])
        if labels[sx, sy, sz] != 0:
            continue
        n_labels += 1
        labels[sx, sy, sz] = n_labels
        queue = deque([(sx, sy, sz)])
        while queue:
            x, y, z = queue.popleft()
            for dx, dy, dz in offsets:
                nx, ny, nz = x + dx, y + dy, z + dz
                if (0 <= nx < shape[0] and 0 <= ny < shape[1]
                        and 0 <= nz < shape[2]
                        and mask_bool[nx, ny, nz] and labels[nx, ny, nz] == 0):
                    labels[nx, ny, nz] = n_labels
                    queue.append((nx, ny, nz))

    return labels, n_labels


def label_components(mask_3d):
    """Label 26-connected components of a binary mask."""
    mask_bool = np.asarray(mask_3d) > 0
    if HAS_SCIPY:
        structure = np.ones((3, 3, 3), dtype=np.int32)
        return nd_label(mask_bool, structure=structure)
    return _label_26_fallback(mask_bool)


# ==================== Region growing helpers ====================
def get_neighbors_3d(x, y, z, grid_size, periodic=True):
    """Six nearest neighbours, wrapped periodically when requested."""
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0),
                  (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    neighbors = []
    for dx, dy, dz in directions:
        nx, ny, nz = x + dx, y + dy, z + dz
        if periodic:
            neighbors.append((nx % grid_size, ny % grid_size, nz % grid_size))
        elif 0 <= nx < grid_size and 0 <= ny < grid_size and 0 <= nz < grid_size:
            neighbors.append((nx, ny, nz))
    return neighbors


def region_growing(seed, labels, visited, mean_unit_vectors_3d, mean_norm_3d,
                   mu_3d, direction_cos_threshold, region_id,
                   grid_size=GRID_SIZE):
    """Grow one region from a seed, tracking the running mean direction.

    A cell joins when its mean polarization direction is within the cosine
    threshold of the region direction. The region direction is updated as an
    exponentially weighted running average, weighted by 1 / region_size.
    """
    start_x, start_y, start_z = seed
    queue = deque([(start_x, start_y, start_z)])

    region_cells = []
    region_direction = mean_unit_vectors_3d[start_x, start_y, start_z].copy()
    region_count = 0

    while queue:
        x, y, z = queue.popleft()
        if visited[x, y, z]:
            continue

        cell_direction = mean_unit_vectors_3d[x, y, z]
        direction_similarity = (np.dot(cell_direction, region_direction)
                                if region_count > 0 else 1.0)

        if direction_similarity >= direction_cos_threshold:
            labels[x, y, z] = region_id
            visited[x, y, z] = True
            region_cells.append((x, y, z))
            region_count += 1

            weight = 1.0 / region_count
            region_direction = region_direction * (1 - weight) + cell_direction * weight
            # Same normalisation as the original script: no guard on purpose,
            # so a degenerate (near-zero) mean direction stops growth.
            region_direction = region_direction / (np.linalg.norm(region_direction) + 1e-10)

            for nx, ny, nz in get_neighbors_3d(x, y, z, grid_size, periodic=True):
                if (not visited[nx, ny, nz]
                        and labels[nx, ny, nz] == 0
                        and mean_norm_3d[nx, ny, nz] >= MIN_POLARIZATION_MAGNITUDE
                        and mu_3d[nx, ny, nz] >= MU_THRESHOLD):
                    queue.append((nx, ny, nz))

    return region_cells


def region_growing_region_identification(labels_3d, mean_unit_vectors_3d,
                                         mean_norm_3d, mu_3d,
                                         min_size=MIN_REGION_SIZE,
                                         direction_cos_threshold=DIRECTION_COS_THRESHOLD):
    """Seed region growing from every stable cell, keep regions above min_size."""
    grid_size = labels_3d.shape[0]
    visited = np.zeros_like(labels_3d, dtype=bool)
    visited[labels_3d == -1] = True
    visited[labels_3d == -2] = True

    stable_indices = np.where((labels_3d == 0)
                              & (mean_norm_3d >= MIN_POLARIZATION_MAGNITUDE)
                              & (mu_3d >= MU_THRESHOLD))
    if len(stable_indices[0]) == 0:
        print("  No stable cells available for region growing")
        return labels_3d, []

    stable_points = list(zip(stable_indices[0], stable_indices[1], stable_indices[2]))
    print("  Trying region growing from %d stable cells" % len(stable_points))

    region_id = 1
    all_regions = []

    for seed in stable_points:
        if visited[seed]:
            continue

        region_cells = region_growing(seed, labels_3d, visited,
                                      mean_unit_vectors_3d, mean_norm_3d, mu_3d,
                                      direction_cos_threshold, region_id,
                                      grid_size)

        if len(region_cells) >= min_size:
            # Cells are already stamped with region_id during growth.
            all_regions.append({
                "id": region_id,
                "size": len(region_cells),
                "cells": region_cells,
                "seed": seed,
            })
            region_id += 1
        else:
            # Too small: release the cells so another seed can claim them.
            for x, y, z in region_cells:
                labels_3d[x, y, z] = 0
                visited[x, y, z] = False

    print("  Found %d regions with size >= %d" % (len(all_regions), min_size))
    return labels_3d, all_regions


def merge_similar_regions(region_labels_3d, region_stats,
                          direction_threshold=DOMAIN_MERGE_DIRECTION_THRESHOLD,
                          region_consistency_threshold=REGION_CONSISTENCY_THRESHOLD,
                          min_domain_size=MIN_DOMAIN_SIZE):
    """Merge regions with similar mean directions into domains (union-find)."""
    n_regions = len(region_stats)
    if n_regions == 0:
        return region_labels_3d, []

    print("  Regions to merge: %d" % n_regions)

    parent = list(range(n_regions))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        root_x, root_y = find(x), find(y)
        if root_x == root_y:
            return False
        # Attach the smaller tree under the larger one.
        if region_stats[root_x]["size"] < region_stats[root_y]["size"]:
            parent[root_x] = root_y
        else:
            parent[root_y] = root_x
        return True

    for i in range(n_regions):
        for j in range(i + 1, n_regions):
            if (region_stats[i]["direction_consistency"] < region_consistency_threshold
                    or region_stats[j]["direction_consistency"] < region_consistency_threshold):
                continue
            similarity = np.dot(region_stats[i]["mean_polarization_direction"],
                                region_stats[j]["mean_polarization_direction"])
            if similarity >= direction_threshold:
                union(i, j)

    # Assign domain ids only to groups large enough to count as a domain.
    domain_roots = {}
    domain_counter = 1
    group_sizes = {}
    for i in range(n_regions):
        root = find(i)
        group_sizes[root] = group_sizes.get(root, 0) + region_stats[i]["size"]
    for root, size in group_sizes.items():
        if size >= min_domain_size:
            domain_roots[root] = domain_counter
            domain_counter += 1

    new_labels_3d = np.copy(region_labels_3d)
    domains = []

    for i, stats in enumerate(region_stats):
        root = find(i)
        if root in domain_roots:
            domain_id = domain_roots[root]
            for x, y, z in stats["cells"]:
                new_labels_3d[x, y, z] = domain_id
            target = next((d for d in domains if d["id"] == domain_id), None)
            if target is None:
                target = {"id": domain_id, "size": 0, "cells": []}
                domains.append(target)
            target["size"] += stats["size"]
            target["cells"].extend(stats["cells"])
        else:
            for x, y, z in stats["cells"]:
                new_labels_3d[x, y, z] = 0

    print("  Final number of domains: %d" % len(domains))
    return new_labels_3d, domains


def _group_stats(cells, mean_unit_vectors_3d, mean_norm_3d, mu_3d, sigma_3d):
    """Aggregate direction, magnitude, mu and sigma over a set of cells."""
    directions = np.array([mean_unit_vectors_3d[x, y, z] for x, y, z in cells])
    magnitudes = np.array([mean_norm_3d[x, y, z] for x, y, z in cells])
    mu_values = np.array([mu_3d[x, y, z] for x, y, z in cells])
    sigma_values = np.array([sigma_3d[x, y, z] for x, y, z in cells])

    mean_direction = np.mean(directions, axis=0)
    norm = np.linalg.norm(mean_direction)
    if norm > 1e-10:
        mean_direction = mean_direction / norm

    return {
        "mean_polarization_direction": mean_direction,
        "mean_polarization_magnitude": float(np.mean(magnitudes)),
        "std_polarization_magnitude": float(np.std(magnitudes)),
        "mean_mu": float(np.mean(mu_values)),
        "std_mu": float(np.std(mu_values)),
        "mean_sigma": float(np.mean(sigma_values)),
        "std_sigma": float(np.std(sigma_values)),
        "direction_consistency": float(np.linalg.norm(np.mean(directions, axis=0))),
    }


# ==================== Per-temperature analysis ====================
def analyze_temp(temp):
    """Run the full domain analysis for one temperature folder."""
    folder_path = os.path.join(BASE_DIR, str(temp))
    print("\n" + "=" * 60)
    print("Folder: %s" % folder_path)
    print("=" * 60)

    polar_path = os.path.join(folder_path, POLAR_FILENAME)
    if not os.path.exists(polar_path):
        print("Error: %s not found" % polar_path)
        return None

    # ---- 1. Load data ----
    print("1. Loading data...")
    pol_data = np.load(polar_path)
    print("   Polarization data shape: %s" % (pol_data.shape,))

    mu_path = os.path.join(folder_path, ACF_DIR, ACF_VALUES)
    sigma_path = os.path.join(folder_path, ACF_DIR, ACF_STDS)
    if os.path.exists(mu_path) and os.path.exists(sigma_path):
        mu = np.loadtxt(mu_path)
        sigma = np.loadtxt(sigma_path)
    else:
        print("   Warning: autocorrelation files missing, using defaults "
              "(mu=0.8, sigma=0.2)")
        mu = np.ones(N_CELLS) * 0.8
        sigma = np.ones(N_CELLS) * 0.2
    print("   mu shape: %s, sigma shape: %s" % (mu.shape, sigma.shape))

    # ---- 2. Cell features ----
    print("2. Computing features...")
    mean_p = np.mean(pol_data, axis=0)
    norms = np.linalg.norm(pol_data, axis=2)
    mean_norm = np.mean(norms, axis=0)

    unit_vectors = pol_data / (norms[:, :, np.newaxis] + 1e-10)
    mean_unit_vectors = np.mean(unit_vectors, axis=0)
    direction_stability = np.linalg.norm(mean_unit_vectors, axis=1)

    shape3 = (GRID_SIZE, GRID_SIZE, GRID_SIZE)
    mean_p_3d = mean_p.reshape(shape3 + (3,))
    mean_norm_3d = mean_norm.reshape(shape3)
    mu_3d = mu.reshape(shape3)
    sigma_3d = sigma.reshape(shape3)
    direction_stability_3d = direction_stability.reshape(shape3)
    mean_unit_vectors_3d = mean_unit_vectors.reshape(shape3 + (3,))

    del pol_data, norms, unit_vectors, mean_p, mean_unit_vectors, direction_stability

    # ---- 3. Cell classification ----
    print("3. Classifying cells...")
    labels_3d = np.zeros(shape3, dtype=int)

    background_mask = mean_norm_3d < MIN_POLARIZATION_MAGNITUDE
    labels_3d[background_mask] = -1
    background_count = int(np.sum(background_mask))

    potential_cells = ~background_mask
    unstable_mask = potential_cells & (mu_3d < MU_THRESHOLD)
    labels_3d[unstable_mask] = -2
    unstable_count = int(np.sum(unstable_mask))

    stable_count = int(np.sum(potential_cells & (~unstable_mask)))

    print("   Background cells:  %d (%.1f%%)" % (background_count, background_count / N_CELLS * 100))
    print("   Unstable cells:    %d (%.1f%%)" % (unstable_count, unstable_count / N_CELLS * 100))
    print("   Stable cells:      %d (%.1f%%)" % (stable_count, stable_count / N_CELLS * 100))

    # ---- 4. Region growing ----
    print("4. Region growing...")
    region_labels_3d, regions = region_growing_region_identification(
        labels_3d, mean_unit_vectors_3d, mean_norm_3d, mu_3d,
        min_size=MIN_REGION_SIZE,
        direction_cos_threshold=DIRECTION_COS_THRESHOLD,
    )

    # ---- 5. Region features ----
    print("5. Computing region features...")
    region_stats = []
    for region in regions:
        stats = {"region_id": region["id"], "size": region["size"],
                 "cells": region["cells"]}
        stats.update(_group_stats(region["cells"], mean_unit_vectors_3d,
                                  mean_norm_3d, mu_3d, sigma_3d))
        region_stats.append(stats)

    # ---- 6. Merge into domains ----
    print("6. Merging similar regions into domains...")
    final_labels_3d, domains = merge_similar_regions(
        region_labels_3d, region_stats,
        direction_threshold=DOMAIN_MERGE_DIRECTION_THRESHOLD,
        region_consistency_threshold=REGION_CONSISTENCY_THRESHOLD,
        min_domain_size=MIN_DOMAIN_SIZE,
    )

    background_count = int(np.sum(final_labels_3d == -1))
    unstable_count = int(np.sum(final_labels_3d == -2))
    unclassified_count = int(np.sum(final_labels_3d == 0))

    print("   Background cells:  %d (%.1f%%)" % (background_count, background_count / N_CELLS * 100))
    print("   Unstable cells:    %d (%.1f%%)" % (unstable_count, unstable_count / N_CELLS * 100))
    print("   Unassigned cells:  %d (%.1f%%)" % (unclassified_count, unclassified_count / N_CELLS * 100))
    print("   Number of domains: %d" % len(domains))
    for domain in domains:
        print("     Domain %d: %d cells (%.1f%%)"
              % (domain["id"], domain["size"], domain["size"] / N_CELLS * 100))

    # ---- 7. Domain features ----
    print("7. Computing domain features...")
    domain_stats_list = []
    for domain in domains:
        stats = {"domain_id": domain["id"], "size": domain["size"]}
        stats.update(_group_stats(domain["cells"], mean_unit_vectors_3d,
                                  mean_norm_3d, mu_3d, sigma_3d))
        direction = stats["mean_polarization_direction"]
        stats["phi_deg"] = float(np.degrees(np.arctan2(direction[1], direction[0])))
        stats["theta_deg"] = float(np.degrees(np.arccos(
            direction[2] / (np.linalg.norm(direction) + 1e-10))))
        domain_stats_list.append(stats)

        print("\n     Domain %d (%d cells, %.1f%%):"
              % (stats["domain_id"], stats["size"], stats["size"] / N_CELLS * 100))
        print("       |P| = %.3f +/- %.3f"
              % (stats["mean_polarization_magnitude"], stats["std_polarization_magnitude"]))
        print("       mu  = %.3f +/- %.3f" % (stats["mean_mu"], stats["std_mu"]))
        print("       sigma = %.3f +/- %.3f" % (stats["mean_sigma"], stats["std_sigma"]))
        print("       direction consistency = %.3f" % stats["direction_consistency"])

    # ---- 8. Fractal dimension and percolation of the largest domain ----
    print("\n8. Fractal dimension and percolation of the largest domain...")
    largest_domain_id = 0
    largest_domain_size = 0
    fractal_dim = 0.0
    fractal_r2 = 0.0
    is_percolating = False
    perc_dirs = {"x": False, "y": False, "z": False}
    max_region_size = 0

    if domain_stats_list:
        largest_domain = max(domain_stats_list, key=lambda d: d["size"])
        largest_domain_id = largest_domain["domain_id"]
        largest_domain_size = largest_domain["size"]
        print("   Largest domain: %d with %d cells"
              % (largest_domain_id, largest_domain_size))

        domain_mask = (final_labels_3d == largest_domain_id).astype(np.int32)
        labeled_mask, num_regions = label_components(domain_mask)
        print("   Connected regions inside it: %d" % num_regions)

        region_sizes = {i: int(np.sum(labeled_mask == i))
                        for i in range(1, num_regions + 1)}

        max_region_label = None
        if region_sizes:
            max_region_label = max(region_sizes, key=region_sizes.get)
            max_region_size = region_sizes[max_region_label]
            print("   Largest connected region: %d cells" % max_region_size)

        large_regions = [(label, size) for label, size in region_sizes.items()
                         if size >= MIN_REGION_SIZE_FRACTAL]
        print("   Regions with size >= %d: %d"
              % (MIN_REGION_SIZE_FRACTAL, len(large_regions)))

        if large_regions:
            new_mask = np.zeros_like(labeled_mask, dtype=np.int32)
            for label, _ in large_regions:
                new_mask[labeled_mask == label] = 1
            fractal_results = calculate_fractal_dimension(new_mask)
            fractal_dim = fractal_results["fractal_dim"]
            fractal_r2 = fractal_results["r_squared"]
            print("   Fractal dimension: %.4f (R2 = %.4f)" % (fractal_dim, fractal_r2))
        else:
            print("   No region large enough, fractal dimension skipped")

        if max_region_label is not None:
            max_region_mask = (labeled_mask == max_region_label)
            is_percolating, perc_dirs = check_percolation(max_region_mask,
                                                          grid_size=GRID_SIZE)
            print("   Percolation of largest connected region: %s" % is_percolating)
            print("     x=%s y=%s z=%s"
                  % (perc_dirs["x"], perc_dirs["y"], perc_dirs["z"]))
    else:
        print("   No domains found")

    # ---- 9. Save ----
    np.savetxt(os.path.join(folder_path, "domain_labels.txt"),
               final_labels_3d.flatten(), fmt="%d")
    np.save(os.path.join(folder_path, "domain_labels_3d.npy"), final_labels_3d)

    result = {
        "temp": temp,
        "total_cells": N_CELLS,
        "background_cells": background_count,
        "background_percent": background_count / N_CELLS * 100,
        "unstable_cells": unstable_count,
        "unstable_percent": unstable_count / N_CELLS * 100,
        "unclassified_cells": unclassified_count,
        "unclassified_percent": unclassified_count / N_CELLS * 100,
        "num_domains": len(domains),
        "largest_domain_id": largest_domain_id,
        "largest_domain_size": largest_domain_size,
        "largest_domain_percent": (largest_domain_size / N_CELLS * 100
                                   if largest_domain_size > 0 else 0.0),
        "largest_region_in_domain_size": max_region_size,
        "fractal_dimension": fractal_dim,
        "fractal_r2": fractal_r2,
        "is_percolating": is_percolating,
        "percolation_x": perc_dirs["x"],
        "percolation_y": perc_dirs["y"],
        "percolation_z": perc_dirs["z"],
    }

    if domain_stats_list:
        result["avg_polarization_mag"] = float(np.mean(
            [d["mean_polarization_magnitude"] for d in domain_stats_list]))
        result["avg_mu"] = float(np.mean([d["mean_mu"] for d in domain_stats_list]))
        result["avg_sigma"] = float(np.mean([d["mean_sigma"] for d in domain_stats_list]))
        result["avg_direction_consistency"] = float(np.mean(
            [d["direction_consistency"] for d in domain_stats_list]))
    else:
        result["avg_polarization_mag"] = 0.0
        result["avg_mu"] = 0.0
        result["avg_sigma"] = 0.0
        result["avg_direction_consistency"] = 0.0

    with open(os.path.join(folder_path, "analysis_summary.txt"), "w") as f:
        f.write("Domain analysis summary\n")
        f.write("=" * 80 + "\n")
        f.write("Parameters:\n")
        f.write("  Background threshold: |P| < %s\n" % MIN_POLARIZATION_MAGNITUDE)
        f.write("  Stability threshold: mu < %s\n" % MU_THRESHOLD)
        f.write("  Minimum region size: %s\n" % MIN_REGION_SIZE)
        f.write("  Direction cosine threshold (region): %s\n" % DIRECTION_COS_THRESHOLD)
        f.write("  Direction cosine threshold (merge): %s\n" % DOMAIN_MERGE_DIRECTION_THRESHOLD)
        f.write("  Region consistency threshold: %s\n" % REGION_CONSISTENCY_THRESHOLD)
        f.write("  Minimum domain size: %s\n" % MIN_DOMAIN_SIZE)
        f.write("  Fractal minimum region size: %s\n" % MIN_REGION_SIZE_FRACTAL)
        f.write("\nResults:\n")
        f.write("-" * 80 + "\n")
        for key, val in result.items():
            f.write("%s: %s\n" % (key, val))
        f.write("-" * 80 + "\n")

    print("\nDone: %s" % folder_path)
    return result


# ==================== Main ====================
def main():
    print("Domain analysis over %d temperature folders" % len(TEMPS))
    print("Base directory: %s" % BASE_DIR)
    print("scipy available: %s" % HAS_SCIPY)
    print("=" * 80)

    results = []
    for temp in TEMPS:
        started = time.time()
        print("\n>>> Temperature %d K" % temp)
        try:
            result = analyze_temp(temp)
        except Exception:
            print("Error while analysing %d K" % temp)
            traceback.print_exc()
            result = None
        if result is not None:
            results.append(result)
        print("   elapsed: %.1f s" % (time.time() - started))

    if not results:
        print("\nNothing was analysed successfully.")
        return

    header = ("Temp  | domains | largest | largest% | region | Df    | R2    "
              "| perc | x y z | |P|    | mu     | sigma")
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            "%5d | %7d | %7d | %7.2f%% | %6d | %5.3f | %5.3f | %4s | %d %d %d | %6.3f | %6.3f | %6.3f"
            % (r["temp"], r["num_domains"], r["largest_domain_size"],
               r["largest_domain_percent"], r["largest_region_in_domain_size"],
               r["fractal_dimension"], r["fractal_r2"],
               "yes" if r["is_percolating"] else "no",
               int(r["percolation_x"]), int(r["percolation_y"]), int(r["percolation_z"]),
               r["avg_polarization_mag"], r["avg_mu"], r["avg_sigma"])
        )

    table = "\n".join(lines)
    print("\n" + "=" * 80)
    print(table)
    print("=" * 80)

    out_path = os.path.join(BASE_DIR, "fractal_domains_summary.txt")
    with open(out_path, "w") as f:
        f.write(table + "\n")
    print("\nSummary written to: %s" % out_path)


if __name__ == "__main__":
    main()
