L84_paper_data
Raw data for "Percolating Multifractal Domains in Polymorphic Phase Boundary"
=============================================================================

Top level:

  raw_data/     analysis results for 22 temperatures, domain labels,
                autocorrelation data, the two analysis scripts and their
                output files
  plot/         plotting scripts and the data they read, one folder per
                figure panel
  npt.lammps    LAMMPS input used for the NPT runs
  readme.txt    this file


Two large inputs are NOT included
---------------------------------

The polarization trajectories and the Deep potential model are too large
to distribute with this package (about 40.3 GiB and 90 MB respectively).

  knbz_reordered.npy   Polarization trajectory for each temperature,
                       float32, shape (5001, 32768, 3), 1.83 GiB per file,
                       40.3 GiB for all 22 temperatures.

  compressed.pb        The Deep potential model loaded by "pair_style
                       deepmd" in npt.lammps. It can be obtained from
                       https://github.com/sliutheorygroup/UniPero

Because of this, raw_data/ contains no knbz_reordered.npy and no
compressed.pb. Everything that does not depend on them is included, namely
all domain labels, autocorrelation values, per-temperature summaries and
result tables, and every figure in the paper can be reproduced from this
package alone (see section 4).

If the knbz_reordered.npy files are needed, they can be made available
upon reasonable request by emailing the first author
(liuyuanjinsheng@westlake.edu.cn) or the corresponding author
(liushi@westlake.edu.cn).

1. Simulation input
-------------------

  npt.lammps
      LAMMPS input for one NPT step of the heating series, taken from
      5.KNN-BNZ/md/20/npt.lammps. All 22 temperatures were produced with
      this same file with only two lines changed: the TEMP variable and
      the name of the restart file that is read. The down-heating 80 K run
      reads dpgen.restart instead of restart.80; everything else is
      identical.
      Settings: 15 atom types, deepmd pair style, 500000 steps of 2 fs,
      NPT at zero pressure with an anisotropic box, trajectory written
      every 100 steps.


2. raw_data/
------------

   20/  40/  60/  80/  100/  110/  120/  130/  140/  150/  160/  170/
   180/  190/  200/  210/  220/  230/  240/  250/  260/  300/

22 temperatures in kelvin, one folder each. The 80 K folder was copied
from the down-heating run (md/80_downheat), not from md/80; its label and
autocorrelation files are md5-identical to that source.

Each temperature folder contains:

  label_3d.npy
      Domain labels on the 32 x 32 x 32 cell grid, int64, shape
      (32, 32, 32), 256 KB. Value conventions:
          > 0   domain id (1, 2, 3, ...)
          0     cell not assigned to any domain
          -1    background (polarization magnitude below the threshold)
          -2    unstable (autocorrelation-based stability test failed)
      These labels were produced in the earlier analysis and are the input
      of cal_multifractal.py.

  domain_labels_3d.npy
      Final domain labels from this work, int64, shape (32, 32, 32), same
      value conventions, generated with the seeded region-growing plus
      region-merging pipeline of cal_fractal_domains.py. For 20 of the 22
      temperatures it is identical to label_3d.npy; at 20 K and 110 K they
      differ by one cell. plot/fig2/b/plot_2b.py reads this array (the 140 K
      copy shipped there).

  domain_labels.txt
      The same array flattened with np.ndarray.flatten(), i.e. 32768
      lines, one integer per line, in C order: x slowest, z fastest.

  analysis_summary.txt
      Per-temperature summary: cell counts and percentages for background,
      unstable and unclassified cells, number of domains, largest domain
      size and fraction, the largest 26-connected region inside that domain,
      the box-counting fractal dimension of its regions of at least 30
      cells with its R^2, percolation along x/y/z of that largest region,
      and the average polarization magnitude, mu, sigma and direction
      consistency over all domains. The parameter block at the top records
      the thresholds actually used.

  acf_standard/tau999_acf_values.txt
  acf_standard/tau999_stds.txt
      Autocorrelation values and their standard deviations, one value per
      grid cell, shape (32768,) when loaded with np.loadtxt, 800 KB each.
      Used as the mu and sigma input of the domain analysis.


  Analysis scripts in raw_data/:

  cal_multifractal.py
      Multifractal (box-counting) analysis of the largest domain of every
      temperature. Reads <temp>/label_3d.npy, fits tau(q) over the box
      sizes 2, 4, 8, 16, 32 and writes multifractal_results.txt and
      multifractal_summary.png. Temperatures at or above 200 K are forced
      to zero by the script's zero_from setting. At 200 K this hides a
      genuine 34-cell domain; from 210 K upwards the labelled arrays really
      contain no domain at all.
      Run:  python cal_multifractal.py
      This script runs on the files shipped here.

  cal_fractal_domains.py
      Domain identification for every temperature. Reads
      <temp>/knbz_reordered.npy and <temp>/acf_standard/*.txt only, and
      writes the per-temperature output files listed above plus
      fractal_domains_summary.txt.
      Pipeline: background threshold |P| < 0.1, stability threshold
      mu < 0.5, seeded region growing over the six face neighbours with a
      direction-cosine threshold of 0.866, merging of regions with similar
      orientation, a 26-connected component step, then box counting over
      the box sizes 2, 4, 8, 16, 32.
      This script needs the polarization trajectories, so it cannot run on
      this package as it stands; its output is included.

  nature.mplstyle
      Matplotlib style sheet shared by the analysis plots.


  Result files in raw_data/:

  multifractal_results.txt
      One row per temperature from cal_multifractal.py, pipe separated:
          Temp | D0 | D0_err | R2 | Dalpha | Dalpha_err
      D0 is the q = 0 generalized dimension of the largest domain (equals
      the box-counting dimension), Dalpha the width of the multifractal
      singularity spectrum f(alpha). Rows at 200 K and above are zero by
      construction (zero_from = 200 in the script).

  multifractal_summary.png
      Three-panel overview of D0, D1 and Dalpha versus temperature.

  fractal_domains_summary.txt
      One row per temperature from cal_fractal_domains.py:
          Temp | domains | largest | largest% | region | Df | R2 | perc |
          x y z | |P| | mu | sigma
      "domains" is the number of identified domains, "largest" the cell
      count of the largest one, "region" the cell count of the largest
      26-connected region inside it, "Df"/"R2" the box-counting dimension of
      the regions of at least 30 cells and the quality of that fit, "perc"
      and "x y z" the percolation result of the largest region, and the last
      three columns the average polarization magnitude, mu and sigma.


3. plot/
--------

One folder per figure panel, holding only the plotting scripts and the data
files those scripts read, plus a copy of nature.mplstyle:

  plot/fig1/a/      plot_1a.py, plot_1a_left_only.py, 10 txt files
  plot/fig1/b/      plot_1b.py, plot_1b_smooth.py, all.txt
  plot/fig1/c/      plot_1c.py, d33.txt
  plot/fig2/b/      plot_2b.py, domain_labels_3d.npy (the 140 K array)
  plot/fig2/c/      plot_2c.py, multifractal_results.txt
  plot/fig3/d/      plot_3d.py, path3.txt
  plot/fig3/f/      plot_3f.py, plot_3f_with_delta.py, data.txt
  plot/fig3/figbc/  plot_3bc.py, plot_3bc_paths.py, plot_3bc_d33.py,
                    data.txt, data2.txt, d33.txt, rotation_angle_summary.txt
  plot/fig3/def/    plot_3def.py
  plot/fig3/def/d/  plot_3d_slices.py, plot_3d_slices_v2.py, cell_angles.npy
  plot/fig3/def/e/  plot_3e.py, cell_angles.txt
  plot/fig3/def/f/  plot_3f.py, data.txt
  plot/fig4/        plot_4.py, result_temp.txt


4. Reproducing the figures
--------------------------

Every plotting script works on this package alone; all of them were tested
here. Run a script from inside its own folder, because the scripts read
their inputs by relative path and load nature.mplstyle from the current
directory. Requirements: numpy, matplotlib, pandas and scipy.

  cd plot/fig1/a && python plot_1a.py

cal_multifractal.py in raw_data/ also runs unchanged and regenerates
multifractal_results.txt and multifractal_summary.png.


5. Quick numerical summary
--------------------------

  T (K)   domains   largest%   Df      R2      percolating
   20        4       70.9      2.997   1.000    yes
   40        4       67.6      2.997   1.000    yes
   60        4       63.4      2.994   1.000    yes
   80        4       59.6      2.990   1.000    yes
  100        5       50.9      2.974   1.000    yes
  110        3       50.3      2.975   1.000    yes
  120        3       47.2      2.967   1.000    yes
  130        3       42.8      2.953   1.000    yes
  140        2       37.4      2.933   1.000    yes
  150        2       30.9      2.894   0.999    yes
  160        1       16.2      2.736   0.995    yes
  170        1       10.5      2.578   0.990    yes
  180        1        4.2      2.227   0.979    no
  190        3        1.5      1.754   0.959    no
  200        1        0.1      0.972   0.799    no
  210-300    0        0        -        -       no

These numbers are copied from fractal_domains_summary.txt, which has the
full table including the percolation axes and the average |P|, mu and
sigma. Df is the box-counting dimension with box sizes 2, 4, 8, 16, 32. It
falls from 2.997 at 20 K to 0.972 at 200 K, with one small non-monotonic
step between 100 K and 110 K (2.974 to 2.975). Percolation is lost between
170 K and 180 K.


