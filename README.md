# The Label Defines the Timescale
## Trait–State Limits of Temporal-Aggregate Learning

Run the commands below from the extracted directory. The scripts write outputs beside the code and replace prior outputs of the same name. Only the AF/AFL analysis needs external data.

### Environment

Use Python 3.12 and a fresh virtual environment. The following commands work on macOS and Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements specify one environment for all scripts. The original OU simulations in S10 used Python 3.14.4, NumPy 2.4.4, SciPy 1.17.0, pandas 3.0.0 and Matplotlib 3.10.8. Numerical libraries can affect the last few digits.

### Simulations, tables and figures

```sh
python simulations.py
python make_panels.py
python finite_horizon.py
python mismatch.py
```

| Paper location | Script | Outputs |
| --- | --- | --- |
| Table 1, Figures 1–2, S10.1–S10.4 | `simulations.py` | Monte Carlo replicates, summaries, theory curves and `paper_table_rows.tex` under `inputs/` |
| Figures 1–2 | `make_panels.py` | Four single-column panels from the generated CSV files, each in PDF and PNG |
| S10.5 | `finite_horizon.py` | `results/finite_horizon.csv` with 330 configurations and `finite_horizon_summary.csv` in the same directory |
| S14 | `mismatch.py` | Repetition-level scores in `results/misspecification.csv` and means and sample standard deviations in `results/misspecification_summary.csv` |

Run `simulations.py` before `make_panels.py`. Figure 1a uses nominal times for theory and matching nearest-grid times for simulated measurements and posterior calculations. In Figure 2a the plotting script smooths the ratios as described in S10.4. The CSV values remain unsmoothed.

The OU simulations use seed 20260729 with an offset of 9137 for the equal-budget calculation. The S14 generators use the process and repetition offsets from S14 with base seed 20261024. The OU reference is computed under the fitted Gaussian model. Both predictors are evaluated on held-out trajectories.

### Table 2 and S13

Obtain the [PhysioNet Long-Term AF Database, version 1.0.0](https://physionet.org/content/ltafdb/1.0.0/). Place the `.hea`, `.atr` and automatic `.qrs` files for all 84 records directly in `data/ltafdb/`, preserving the original filenames and leading zeros. Waveform files are unnecessary. The archive contains no recordings or annotations.

```sh
python af.py --data data/ltafdb
```

If the automatic annotations are stored separately, add `--qrs-dir PATH`. The script uses four of 96 bins over each annotated interval and repeats the comparison with four 15-minute windows in the first 12 hours of the 76 eligible records. Both tasks use the original five-fold recording split with seed 20261024.

- `results/af_contrasts.csv` contains the 12 layout comparisons. For Table 2 select `horizon=full_record` and `input=qrs`. For S13 use all rows. Differences are dispersed minus contiguous, calculated before rounding.
- `results/af_oof.csv` contains observed labels, fold assignments and out-of-fold predictions. The 95% intervals use 5,000 paired record resamples with the predictions held fixed.

The AF, finite-horizon and mismatch scripts accept `--jobs 1` for sequential execution. Shared calculations are in `theory.py` (trait–state formulas and effective spans), `gaussian.py` (covariances and Gaussian prediction) and `models.py` (window placement, model selection and scoring).

### Archived software and printed panels

The two environment records in `environments/` document the original runs. The AF and mismatch analyses share the same recorded versions. Use the top-level `requirements.txt` for installation. The OU archive includes a Python version entry. Figure 1b uses the four saved trait shares. The numerical example at horizon 14 evaluates the first three shares with the theoretical formula.

The plotting script keeps text live for size checks. For the proceedings PDF the four panels are converted to vector outlines after checking the text size at the final 0.48-column width. Run this optional step with Ghostscript in the script directory and place the resulting four files in the paper's `figures_camera_ready/` directory.

```sh
mkdir -p outlined
for f in fig1a_col.pdf fig1b_col.pdf fig2a_col.pdf fig2b_col.pdf
do
  gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dAutoRotatePages=/None -dCompatibilityLevel=1.5 -dNoOutputFonts -sOutputFile="outlined/$f" "$f"
done
```
