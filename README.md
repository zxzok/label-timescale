# The Label Defines the Timescale: Trait–State Limits of Temporal-Aggregate Learning

**Xizhe Zhang** · **Accepted at AAAI 2027**

[arXiv:2608.01587](https://arxiv.org/abs/2608.01587) · [Paper PDF](https://arxiv.org/pdf/2608.01587) · [Quick start](#quick-start) · [Cardiac recordings](#cardiac-recordings)

If you can observe four short windows of a cardiac recording, should you place them together or spread them across the record? The answer depends in part on what you want to predict. An average heart rate and the fraction of time spent in atrial fibrillation or flutter summarize the same recording in different ways.

## What the paper shows

The paper separates stable differences between people (**traits**) from fluctuations within a person (**states**). Under a Gaussian trait–state model with linear Gaussian observations, it derives the minimum mean squared prediction error for a given observation protocol. This separates the error inherent in the measurements from the additional error of a learned predictor.

- **A snapshot can predict differences between people while capturing little of how a person changes.** Under the paper’s correlation assumptions, the fraction of within-person label variance explained by a fixed interior window falls in proportion to the inverse of the label horizon as that horizon grows.
- **The label determines the relevant timescale.** For a time average, the ordinary correlation time enters the effective span. For the fraction of time above a threshold, higher-order correlation times also matter.
- **Repeated measurements and wider coverage serve different purposes.** Repeating a measurement of one window reduces noise. Spreading the same number of readings across time can reveal additional state variation. The [cardiac example](#cardiac-recordings) shows how the result changes with the observation horizon.

## Quick start

Use Python 3.12 on macOS or Linux. Only the cardiac analysis requires external data.

```sh
git clone https://github.com/zxzok/label-timescale.git
cd label-timescale
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To check the installation, reproduce the numerical example for Figure 1b. This computes the model’s R² ceiling for one noisy measurement at the midpoint of an interval spanning 14 correlation times. The target is the fraction of time above zero. The trait share `alpha` varies across the three cases.

```sh
python - <<'PY'
from theory import rho_ou, snapshot_explainability

for alpha in (0.0, 0.15, 0.35):
    r2 = snapshot_explainability(
        T=14.0, alpha=alpha, rho=rho_ou,
        label="occupation", threshold=0.0, noise_var=0.2,
    )
    print(f"alpha={alpha:.2f}  ceiling={r2:.3f}")
PY
```

Expected output

```text
alpha=0.00  ceiling=0.119
alpha=0.15  ceiling=0.222
alpha=0.35  ceiling=0.355
```

## Simulations and figures

Run these commands from the repository root. The first command generates the inputs for the second. The last two commands run independently. Rerunning a script replaces its previous outputs.

```sh
python simulations.py
python make_panels.py
python finite_horizon.py --jobs 4
python mismatch.py --jobs 6
```

Figure and table numbers refer to the accepted manuscript and its technical supplement.

| Paper | What to run | Where to find the results |
| --- | --- | --- |
| Table 1 and Sections S10.1–S10.4 | [simulations.py](simulations.py) | Monte Carlo replicates, summaries, theoretical curves and `paper_table_rows.tex` in `inputs/` |
| Figures 1–2 | [make_panels.py](make_panels.py) | Four panels, `fig1a_col` through `fig2b_col`, as PDF and PNG files in the repository root |
| Table S1 | [finite_horizon.py](finite_horizon.py) | Errors for 330 cases in `results/finite_horizon.csv`, grouped by horizon in `results/finite_horizon_summary.csv` |
| Table S4 | [mismatch.py](mismatch.py) | Held-out scores under model mismatch in `results/misspecification.csv` and summaries in `results/misspecification_summary.csv` |

## Cardiac recordings

Table 2 and Tables S2–S3 compare four contiguous windows with four dispersed windows at the same observation budget. The target is the fraction of the annotated interval spent in atrial fibrillation or flutter (AF/AFL).

1. Get the [PhysioNet Long Term AF Database, version 1.0.0](https://physionet.org/content/ltafdb/1.0.0/). The repository contains no patient data.
2. Put the `.hea` headers, `.atr` rhythm annotations and automatic `.qrs` detections for all 84 recordings directly in `data/ltafdb/`. Keep the leading zeros in filenames such as `00.hea`, `00.atr` and `00.qrs`. Waveform files are unnecessary.
3. Run the analysis from the repository root.

```sh
python af.py --data data/ltafdb --jobs 4
```

If the `.qrs` files are in a separate directory, add `--qrs-dir PATH`. To run any command that accepts `--jobs` sequentially, use `--jobs 1`.

**Check the results.** In `results/af_contrasts.csv`, select `input=qrs` and `horizon=full_record` for the three learners in Table 2. Filtering by `input=qrs` and `model=ridge` across both horizons gives the following out-of-fold R² values.

| Target interval | Records | Observation budget | Contiguous | Dispersed | Difference (95% interval) |
| --- | ---: | --- | ---: | ---: | ---: |
| Full annotated interval | 84 | 4 of 96 equal bins | 0.434 | 0.798 | +0.363 [0.179, 0.617] |
| Annotated portion of the first 12 hours | 76 | 4 × 15 minutes | 0.799 | 0.770 | −0.029 [−0.112, 0.051] |

Dispersed sampling improved prediction over the full annotated interval. The 12-hour comparison did not establish the same gain. These scores measure ridge regression performance on held-out recordings. The theoretical ceiling requires a specified model of the underlying process.

The script computes dispersed minus contiguous R² before rounding. It uses 5,000 paired bootstrap resamples of recordings with the fitted predictions held fixed. See `results/af_oof.csv` for record identifiers, fold assignments, observed labels and predictions.

## Reproducibility notes

- Install from [requirements.txt](requirements.txt). The original [Ornstein–Uhlenbeck (OU) simulation environment](environments/ou/requirements-lock.txt) and [AF and model mismatch environment](environments/af-mismatch/requirements-lock.txt) document the versions used for the paper. Numerical libraries can affect the last few digits.
- The OU simulations use seed `20260729` with an offset of `9137` for the equal-budget experiment. The AF analysis and model mismatch simulations use base seed `20261024`. Both AF horizons share the recording-level five-fold split.
- Figure 1a uses nominal sampling times for theory and nearest-grid times for simulated measurements and posterior calculations. Figure 2a smooths ratios for display only. The CSV files retain the original values.
- [theory.py](theory.py) computes protocol ceilings and effective spans. [gaussian.py](gaussian.py) implements Gaussian prediction. [models.py](models.py) handles window placement, model selection and evaluation.

<details>
<summary>Optional PDF preparation for print</summary>

The plotting script preserves editable text. To convert the four panels to vector outlines as in the proceedings manuscript, install Ghostscript and run the following commands after generating the panels.

```sh
mkdir -p outlined
for f in fig1a_col.pdf fig1b_col.pdf fig2a_col.pdf fig2b_col.pdf
do
  gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dAutoRotatePages=/None -dCompatibilityLevel=1.5 -dNoOutputFonts -sOutputFile="outlined/$f" "$f"
done
```

</details>
