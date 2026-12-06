# Code and derived data for predicting junction relaxation from separate-hole growth in a terraced block copolymer film

Ayas Alzanki · Version v008

[Software and data on Zenodo](https://doi.org/10.5281/zenodo.24892533) · [Source repository](https://github.com/AJayQ8/terrace-hole-relaxation)

The study tests whether the rate inferred from the growth of separate terrace holes predicts how the junction fills when two holes merge in Murphy and coauthors’ PS-b-PMMA film. The whole-history comparison covers 54 mergers in 30 dependence groups. The comparison at the next collision includes 29 histories. The competing-event analysis follows 53 histories with usable follow-up, excluding the track that runs into the image boundary. A separate set of matched transport calculations compares curvature and pressure-driven motion at the same total area gain. [Experimental article](https://doi.org/10.1021/acsnano.2c11672) · [Original Video S1](https://doi.org/10.1021/acsnano.2c11672.s002) · [Berger and coauthors’ physical model](https://doi.org/10.1007/s100510050229)

## Reproduce the analysis

The analysis was checked with Python 3.12 and the versions in `analysis/requirements.txt`. A C11 compiler is required for the diffuse phase field. Compilation uses a temporary directory. On macOS and Linux the default compiler is `cc`. Set `CC` to choose a different compiler. Run the following from the project root.

```sh
python -m pip install -r analysis/requirements.txt
python analysis/summarize.py
python analysis/revision_summary.py
python analysis/replay.py --figure1-outline analysis/figure_data/fig1_forecast.json
python analysis/replay.py --all
python analysis/plot_figures.py --output figures --graphical-abstract figures/Graphical_abstract.pdf
```

The summary recomputes the primary losses, comparison to uniform growth, eight strictly later starts and family-weighted errors. It also reproduces the dent-depth calibration sensitivity on the same 15 sites. The replay checks dent and elongation across 190 central trajectories from 38 forecast starts. These include the separate-hole-rate phase field, merger-calibrated phase field, interior and exterior pressure, and a local sharp-interface control. An additional 11 masks record the matched training starts. The regression recomputes the separate-hole rate from 142 intervals on 55 holes. The outline export verifies the starting vertices for Figure 2 and writes the forecast in movie coordinates. Figure 1 maps the starting positions recorded in the 54 movie tracks.

The revision summary recomputes the competing-event curves, the third-frame sensitivity, and scores for the rate sweep and measured-area control. It also refits the separate-hole regression after removing the four intervals above 4.5 inverse micrometres in Figure 3a. To reproduce the control trajectories, run `python analysis/run_observed_area.py --output observed-area-replay.json` and compare the result with `analysis/figure_data/observed_area_results.json`. The archive includes the measured outline areas by frame. The archived inputs suffice for the numerical replay. [Numerical comparisons and sources](provenance/SCIENTIFIC_RECORD_v007.md)

The summary also compares each interrupted patch with the typical dent filling in other merger families after the same elapsed time. It reconstructs this estimate from the available central traces of all 54 patches and checks the paired errors against the original analysis. It reproduces the family-resampled intervals for nine image readings and reports how long the 24 patches still separate at movie end were followed and how much their dents had filled.

To check the measurements from the published overlay, download the authors’ original MP4 from the video DOI above. The script starts at a reviewed frame and interior pixel for each of 54 histories. It traces forward and determines when another hole joins or tracking ends. The expected terminal frame, masks, children and contributors are consulted only after tracing. On the central threshold it compares all 4,959 outline masks, the measured shape and the identities of both contributors at each of 25 distinct recontacts. The historical selection of the starting holes is supplied.

```sh
python analysis/check_movie.py /path/to/original-video.mp4 --report movie-verification.json
```

The following commands reproduce Figure 4c, the two-grid supply comparison in Supplementary Table S2, and the lateral bend-depth measurements. The first command scores the archived camera-time paths. The second reruns both the diffuse phase field and uniform expansion at every camera exposure from the original precontact supply estimates. Use `--case f92_p40_31` with the second command for a short example. The third command refits each of the four motion-and-supply combinations using the 11-family calibration profiles and replays the ten later outlines on both grids. It repeats the two local curvature calculations using the independent separate-hole coefficient. The last command takes the published MP4 as input. It returns the registered parents and a measurement for each of the 58 candidate bend sides, including the eligibility flag for the 57 retained sides.

```sh
python analysis/whole_histories.py
python analysis/replay_histories.py
python analysis/supply_comparison.py --replay
python analysis/replay_depths.py --movie /path/to/original-video.mp4 --out depth-replay
```

## Read the data files

| File under `analysis/` | Contents |
|---|---|
| `data/cases.json`, `data/starting_masks.npz`, `data/scan_roi.npz` | Microscope frame indices (zero-based), registered boxes, component identities, mask source hashes, precontact supply parameters, binary starting outlines, and the usable field. Lengths are in micrometers and times in seconds. |
| `data/movie_tracking.json` | Reviewed starting frame and seed pixel, terminal masks, geometry, contributor signatures and source hashes for all 54 histories. |
| `data/microscope_series.json.gz` | Per-exposure dent fractions at three smoothing widths, elongations and junction depths at the central threshold. Index zero is the first scored outline. |
| `data/separate_hole_intervals.json` | Separation and growth records with their duration, perimeter, area change and tracking identity. |
| `data/observed_area_pixels.json` | Per-frame area counts for the 29 forecast histories, with hashes of the tracked component masks. |
| `data/matched_calibration.json` | Training and test memberships, dependence groups, and numerical rate searches on the main and refined grids. |
| `data/reference_forecasts.json.gz` | Central predictions by case, law and elapsed exposure. All model changes use that method’s own initial outline. |
| `data/per_merger.csv` | Individual next-contact changes and matched-calibration forecasts. Relative feature loss is a percent of the initial feature. Absolute change in dent fraction is in percentage points of hull area. |
| `data/two_stage_uncertainty.json`, `data/fixed_time_uncertainty.json`, `data/numerical_controls.json` | Family resampling with and without refitting, estimates on alternate readings and analytic control results. |
| `figure_data/fig1_*.json`, `fig2_losses.csv`, `fig3_*.csv`, `figS1_*` | Measured and predicted Figure 2 outlines, individual uniform and curvature forecasts, pressure-model estimates, half-fill intervals, held-family scores and size definitions. |
| `figure_data/calibration_checks.json`, `independent_films.json`, `source_hashes.json` | Training membership and per-site errors for the 15-site ancestry and supply checks, individual external-film readings and forecast assumptions behind Supplementary Table S3, and SHA-256 of the original analysis tables. |
| `figure_data/elapsed_time_comparison.json` | Five additional central dent histories that complete the comparison pool and paired per-history errors for all nine image readings. Each error is in percentage points of convex-hull area. |
| `figure_data/revision_evidence.json`, `observed_area_results.json` | Archived event confirmations, curvature-rate sensitivity, matched sharp-grid scores and measured-area replay endpoints. |
| `data/whole_histories.json.gz`, `data/additional_supply.json`, `data/additional_starting_masks.npz` | Measured indentation and both forecasts at every exposure, and the five starting masks and supply parameters that complete the original 49. The elapsed-time estimate is reconstructed from other groups. |
| `data/supply_comparison.json.gz`, `data/supply_test_outlines.npz` | Seven-minute calibration profiles for each sharp-grid law, ten measured 28-minute masks, and the individual errors behind Supplementary Table S2. |
| `data/mixed_supply_profiles.npz` | Errors by coefficient, fraction of exterior influx and case. These arrays reproduce the joint interval when both the fraction and the coefficient are fitted. Early errors are in points of hull area and later boundary distances are in nanometres. |
| `data/bend_depths.csv`, `data/merger_parents.csv`, `data/growth_track_ids.csv` | Individual bend readings, two-parent coordinates and identities recovered at contact, and the mapping from 55 separate-hole IDs in the regression to the original tracking IDs. |
| `data/grim_modes.json.gz` | Scale-resolved readings for the 12 primary Grim sites, including the central and alternate readings. The end amplitudes of the fine band in the two 246-second cases approach the resolution of the published image. |

The external-film file identifies the source figure and gives the measured and forecast loss for each readable feature. The archive includes derived research data. The [license](LICENSE) and [source notices](NOTICE.txt) describe the terms for the software, results and experimental measurements. The original microscope movie is available from ACS Figshare under CC BY-NC 4.0. The quantitative timing result pertains to a single continuously observed specimen. Related island sequences provide qualitative comparisons. [Original movie and license](https://acs.figshare.com/articles/media/Spatiotemporal_Mapping_of_Hole_Nucleation_and_Growth_during_Block_Copolymer_Terracing_with_High-Speed_Atomic_Force_Microscopy/22263194)

