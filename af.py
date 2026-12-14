"""Table 2 and S13. AF/AFL burden prediction using four observed windows."""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from models import conditional_interval, folds, nested_predict, protocol, r2_score

LAYOUTS = ("local", "dispersed")
INPUTS = ("qrs", "annotation")
LEARNERS = ("ridge", "krr", "rf")
HORIZONS = ("full_record", "12h")


def integrate(bounds, values, a, b):
    bounds = np.asarray(bounds)
    values = np.asarray(values)
    overlap = np.maximum(0, np.minimum(bounds[1:], b) - np.maximum(bounds[:-1], a))
    return float(np.dot(overlap, values) / (b - a))


def qrs_times(stem, fs):
    ann = wfdb.rdann(str(stem), "qrs")
    # N denotes an automatic detection. Keep its timestamp regardless of rhythm.
    keep = np.asarray(ann.symbol) == "N"
    t = ann.sample[keep].astype(float) / fs
    if np.any(np.diff(t) <= 0):
        raise ValueError("nonincreasing automatic beat times")
    return t


def rr_features(times, a, b):
    # Both endpoints inside [a,b); filtering never joins nonadjacent intervals.
    t = times[(times >= a) & (times < b)]
    rr = np.diff(t)
    valid = (rr >= 0.25) & (rr <= 2.5)
    r = rr[valid]
    pairs = valid[:-1] & valid[1:]
    dr = np.diff(rr)[pairs]
    if len(r):
        v = [
            np.median(r),
            np.subtract(*np.percentile(r, [75, 25])),
            np.std(r),
            np.median(60 / r),
            np.mean(np.abs(dr)) if len(dr) else np.nan,
            np.sqrt(np.mean(dr**2)) if len(dr) else np.nan,
            np.mean(np.abs(dr) > 0.05) if len(dr) else np.nan,
            len(r) / ((b - a) / 60),
        ]
    else:
        v = [np.nan] * 7 + [0.0]
    return np.array(v + [len(r), float(len(r) == 0)])


def read_record(stem, qrs_stem):
    header = wfdb.rdheader(str(stem))
    fs = float(header.fs)
    end = header.sig_len / fs
    ann = wfdb.rdann(str(stem), "atr")
    markers = {}
    for sample, note in zip(ann.sample, ann.aux_note):
        text = note.replace(chr(0), "").strip()
        if text.startswith("("):
            # If a sample has multiple rhythm markers, the last one applies.
            markers[sample / fs] = text[1:].strip().upper()
    if not markers or min(markers) >= end or max(markers) > end:
        raise ValueError(f"Invalid rhythm interval for {stem.name}")
    bounds = np.array([*sorted(markers), end])
    flags = np.array([markers[t] in {"AFIB", "AFL"} for t in bounds[:-1]], float)
    beats = qrs_times(qrs_stem, fs)
    if len(beats) == 0:
        raise ValueError(f"No automatic detections for {stem.name}")
    return bounds, flags, beats


def windows(start, end, horizon, layout):
    """Return four half-open intervals in seconds, in acquisition order."""
    if horizon == "full_record":
        edges = np.linspace(start, end, 97)
        indices = (46, 47, 48, 49) if layout == "local" else (12, 36, 60, 84)
        return [(edges[i], edges[i + 1]) for i in indices]
    _, starts = protocol(144, 4, 3, layout)
    return [(i * 300, (i + 3) * 300) for i in starts]


def prepare(data, qrs_dir):
    ids = sorted(path.stem for path in data.glob("*.hea"))
    if len(ids) != 84:
        raise ValueError(f"Expected 84 LTAFDB headers in {data}, found {len(ids)}")
    for name in ids:
        for path in (data / (name + ".atr"), qrs_dir / (name + ".qrs")):
            if not path.is_file():
                raise FileNotFoundError(path)
    print(f"Reading annotations for {len(ids)} records...", flush=True)
    records = []
    metadata = []
    for name in ids:
        bounds, flags, beats = read_record(data / name, qrs_dir / name)
        start, end = bounds[0], bounds[-1]
        records.append((bounds, flags, beats))
        metadata.append((start, end, integrate(bounds, flags, start, end)))
    # Match the original metadata CSV conversion, including its floating-point precision.
    table = pd.DataFrame(metadata, columns=["start", "end", "burden"])
    table = pd.read_csv(StringIO(table.to_csv(index=False)))
    groups = np.array(ids)
    strata = np.full(len(ids), "AF")
    outer = folds(groups, strata)
    cohorts = {}
    for horizon in HORIZONS:
        keep = (
            np.arange(len(ids))
            if horizon == "full_record"
            else np.flatnonzero((table.end >= 43200) & (table.start < 900))
        )
        if horizon == "12h" and len(keep) != 76:
            raise ValueError(f"Expected 76 eligible recordings, found {len(keep)}")
        targets = []
        features = {(layer, layout): [] for layer in INPUTS for layout in LAYOUTS}
        for i in keep:
            bounds, flags, beats = records[i]
            target = (
                table.burden.iloc[i]
                if horizon == "full_record"
                else integrate(bounds, flags, table.start.iloc[i], 43200)
            )
            targets.append(target)
            for layout in LAYOUTS:
                intervals = windows(bounds[0], bounds[-1], horizon, layout)
                features["qrs", layout].append(
                    np.concatenate([rr_features(beats, a, b) for a, b in intervals])
                )
                features["annotation", layout].append(
                    [integrate(bounds, flags, a, b) for a, b in intervals]
                )
        # Both tasks inherit the outer split of the full 84-record cohort.
        cohorts[horizon] = (
            {k: np.asarray(x) for k, x in features.items()},
            np.asarray(targets),
            groups[keep],
            strata[keep],
            outer[keep],
        )
    return cohorts


def evaluate(data, qrs_dir, jobs):
    cohorts = prepare(data, qrs_dir)
    tasks = [
        (h, layer, model, layout)
        for h in HORIZONS
        for layer in INPUTS
        for model in LEARNERS
        for layout in LAYOUTS
    ]

    def predict(h, layer, model, layout):
        features, y, groups, strata, outer = cohorts[h]
        return nested_predict(features[layer, layout], y, groups, strata, outer, model)

    print(f"Fitting {len(tasks)} nested cross-validation tasks...", flush=True)
    predictions = dict(
        zip(tasks, Parallel(n_jobs=jobs)(delayed(predict)(*task) for task in tasks))
    )
    comparisons = []
    oof = []
    for h in HORIZONS:
        _, y, groups, strata, outer = cohorts[h]
        for layer in INPUTS:
            for model in LEARNERS:
                meta = {"horizon": h, "input": layer, "model": model}
                a, b = (predictions[h, layer, model, layout] for layout in LAYOUTS)
                comparisons.append(
                    {
                        **meta,
                        "n_records": len(y),
                        "contiguous": r2_score(y, a),
                        "dispersed": r2_score(y, b),
                        **conditional_interval(y, a, b, groups, strata),
                    }
                )
                oof.append(
                    pd.DataFrame(
                        {
                            **meta,
                            "record_id": groups,
                            "outer_fold": outer,
                            "observed": y,
                            "contiguous": a,
                            "dispersed": b,
                        }
                    )
                )
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(comparisons)
    df.to_csv(out / "af_contrasts.csv", index=False)
    pd.concat(oof, ignore_index=True).to_csv(out / "af_oof.csv", index=False)
    print(
        df.drop(columns=["uncertainty", "n_resamples"]).round(3).to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="LTAFDB directory containing .hea and .atr files",
    )
    parser.add_argument(
        "--qrs-dir",
        type=Path,
        help="Directory containing automatic .qrs files (default: --data)",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="Number of parallel workers"
    )
    args = parser.parse_args()
    with (
        threadpool_limits(limits=1),
        parallel_config(backend="loky", inner_max_num_threads=1),
    ):
        evaluate(args.data, args.qrs_dir or args.data, args.jobs)
