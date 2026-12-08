L84_paper_data - Raw data for "Percolating Multifractal Domains in Polymorphic Phase Boundary" 
========================================================================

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
                       40.3 GiB for all 22 temperatures. Available from
                       the authors upon reasonable request.

  compressed.pb        The Deep potential model loaded by "pair_style
                       deepmd" in npt.lammps. It can be obtained from
                       https://github.com/sliutheorygroup/UniPero

Because of this, raw_data/ contains no knbz_reordered.npy and no
compressed.pb. Everything that does not depend on them is included, namely
all domain labels, autocorrelation values, per-temperature summaries and
result tables, and every figure in the paper can be reproduced from this
package alone (see section 4).

If the knbz_reordered.npy files are needed, they can be made available upon reasonable request by emailing the first author at liuyuanjinsheng@westlake.edu.cn or the corresponding author at liushi@westlake.edu.cn.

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

22 temperatures in kelvin, one folder each. The labels and
autocorrelation files were verified to be md5-identical to that source.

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
      region-merging pipeline of cal_fractal_domains.py. This is the array
      the figure scripts read.

  domain_labels.txt
      The same array flattened to 32768 lines, one integer per line, in
      C order (z slowest, x fastest).

  analysis_summary.txt
      Per-temperature summary: cell counts and percentages for background,
      unstable and unclassified cells, number of domains, largest domain
      size and fraction, fractal dimension of the largest domain with its
      R^2, percolation along x/y/z, average polarization magnitude, average
      mu and sigma, average direction consistency. The parameter block at
      the top records the thresholds actually used.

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
      to zero because no domain survives the thresholds there.
      Run:  python cal_multifractal.py
      This script runs on the files shipped here.

  cal_fractal_domains.py
      Domain identification for every temperature. Reads
      <temp>/knbz_reordered.npy, <temp>/acf_standard/*.txt and
      <temp>/label_3d.npy, and writes the per-temperature output files
      listed above plus fractal_domains_summary.txt.
      Pipeline: background threshold |P| < 0.1, stability threshold
      mu < 0.5.

  nature.mplstyle
      Matplotlib style sheet shared by the analysis plots.


  Result files in raw_data/:

  multifractal_results.txt
      One row per temperature from cal_multifractal.py, pipe separated:
          Temp | D0 | D0_err | R2 | Dalpha | Dalpha_err
      D0 is the q = 0 generalized dimension (box-counting dimension) of the
      largest domain, Dalpha the width of the multifractal singularity
      spectrum f(alpha). Rows at 200 K and above are zero by construction.

  multifractal_summary.png
      Three-panel overview of D0, D1 and Dalpha versus temperature.

  fractal_domains_summary.txt
      One row per temperature from cal_fractal_domains.py:
          Temp | domains | largest | largest% | region | Df | R2 | perc |
          x y z | |P| | mu | sigma
      "domains" is the number of identified domains, "largest" the cell
      count of the largest one, "region" the cell count of its largest
      single region, "Df"/"R2" the fractal dimension of that domain and the
      fit quality, "perc" and "x y z" the percolation result, and the last
      three columns the average polarization magnitude, stability and its
      standard deviation.

  fractal_domains_run.log
      Standard output of the full 22-temperature run, kept for provenance.
      The run finished cleanly and ends with "Summary written to ...".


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

  T (K)   domains   largest%   Df      percolating
   20        4       70.9      2.99     yes
   80        4       59.6      2.99     yes
  140        2       37.4      2.94     yes
  160        1       16.2      2.74     yes
  180        1        4.2      2.19     no
  190        3        1.5      1.73     no
  200        1        0.1      1.04     no
  210-300    0        0        -        no

The fractal dimension falls monotonically from about 2.99 at 20 K to about
1.04 at 200 K, and percolation is lost between 170 K and 180 K.


