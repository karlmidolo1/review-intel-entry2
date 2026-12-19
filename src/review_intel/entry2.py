"""Entry 2: fixed holdout, CI evaluation, tracking and registry."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .dedup import clean_batch, deduplicate, load_reviews
from .triage import fit_text_model, split, vectorizer, weekly_queue

CONFIG = Path("config/config.yaml")
OUT = Path("artifacts/entry2")
DATA = Path("data/raw/amazon_fine_food/Reviews.csv")
MODEL_NAME = "review-intel"
EXPERIMENT = "review-intel-entry2"


def config():
    return yaml.safe_load(CONFIG.read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def data_path():
    if not DATA.exists():
        import kagglehub

        path = Path(kagglehub.dataset_download(
            "snap/amazon-fine-food-reviews", path="Reviews.csv"
        ))
        DATA.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, DATA)
    return DATA


def fingerprint(rv, te):
    # Stable across platforms, independent of pandas CSV formatting.
    h = hashlib.sha256()
    cols = ["review_id", "date", "score", "text_html"]
    for rid, date, score, raw in rv.iloc[te][cols].itertuples(index=False, name=None):
        row = [int(rid), date.isoformat(), int(score), raw]
        h.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def prepare(cfg, verify=True):
    path = data_path()
    digest = sha256(path)
    if verify and digest != cfg.get("data_sha256"):
        raise ValueError(f"Dataset fingerprint mismatch: {digest}")
    raw = load_reviews(path, cfg["uid_salt"])
    if raw.review_id.isna().any() or raw.review_id.duplicated().any():
        raise ValueError("Null or duplicate source review IDs")
    if raw.date.isna().any() or not raw.score.isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid date or rating")
    rv, checks = deduplicate(raw)
    tr, va, te = split(rv, cfg)
    if not len(tr) or not len(va) or not len(te):
        raise ValueError("Empty split")
    if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
        raise ValueError("Overlapping split")
    if not (rv.date.iloc[tr].max() < rv.date.iloc[va].min()
            and rv.date.iloc[va].max() < rv.date.iloc[te].min()):
        raise ValueError("Temporal ordering violated")
    holdout = fingerprint(rv, te)
    if verify and (cfg.get("holdout_start") != cfg["valid_end"]
                   or cfg.get("holdout_sha256") != holdout):
        raise ValueError(f"Frozen holdout fingerprint or date mismatch: {holdout}")
    print(f"Data SHA-256: {digest}\nHoldout SHA-256: {holdout}")
    print(f"Rows: {len(rv)} distinct; train={len(tr)}, val={len(va)}, holdout={len(te)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps({
        "data_sha256": digest, "holdout_sha256": holdout,
        "holdout_start": str(cfg["valid_end"]), "holdout_rows": len(te),
        "data_checks": checks,
    }, indent=2))
    return rv, (tr, va, te), digest, holdout


def freeze():
    cfg = config()
    if cfg.get("holdout_sha256") or cfg.get("data_sha256"):
        raise SystemExit("Fingerprints already frozen; refusing to replace them.")
    _, _, digest, holdout = prepare(cfg, verify=False)
    cfg.update(data_sha256=digest, holdout_sha256=holdout, holdout_start=cfg["valid_end"])
    cfg.setdefault("gate_metric", "precision_at_300")
    cfg.setdefault("gate_threshold", 0.80)
    cfg.setdefault("bootstrap_repeats", 200)
    CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Frozen configuration written. Commit this before training.")


def choose_split(rv, original, cfg, mode):
    tr, va, te = original
    if mode == "forward":
        return tr, va, te
    if mode == "random":
        # Match the original sample sizes without respecting chronology.
        pool = rv.index[(rv.date >= cfg["train_start"]) & (rv.date < cfg["test_end"])].values
        order = np.random.default_rng(cfg["seed"]).permutation(pool)
        n, v, t = len(tr), len(va), len(te)
        return tuple(np.sort(x) for x in (order[:n], order[n:n+v], order[n+v:n+v+t]))
    # Predeclared alternative training window, same validation and frozen holdout.
    recent = rv.index[(rv.date >= "2011-01-01") & (rv.date < cfg["train_end"])].values
    recent = np.sort(np.random.default_rng(cfg["seed"]).choice(
        recent, min(cfg["n_train"], len(recent)), replace=False
    ))
    return recent, va, te


def model_pipeline(hv, tf, model):
    # The same raw-text cleaning used in Entry 1, plus the exact fitted transforms.
    return Pipeline([
        ("clean", FunctionTransformer(clean_batch, validate=False)),
        ("hash", hv), ("tfidf", tf), ("classifier", model),
    ])


def metrics(rv, te, scores, cfg, bootstrap=True):
    y = rv.y.values[te]
    q = weekly_queue(rv, te, scores, cfg["replies_per_week"])
    groups = rv.date.iloc[te].dt.to_period("W").astype(str).to_numpy()
    keys = list(q.index)
    blocks = [np.flatnonzero(groups == wk) for wk in keys]
    p = q["precision@k"].to_numpy()
    r = q["recall@k"].to_numpy()
    prev = np.array([y[b].mean() for b in blocks])
    result = {
        "auprc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision_at_300": float(p.mean()),
        "recall_at_300": float(r.mean()),
        "baseline_auprc": float(y.mean()),
        "baseline_precision_at_300": float(prev.mean()),
        "baseline_roc_auc": 0.5,
    }
    if bootstrap:
        # Resample weeks rather than individual reviews: queue capacity is weekly.
        rng = np.random.default_rng(cfg["seed"])
        samples = []
        for _ in range(cfg["bootstrap_repeats"]):
            picked = rng.integers(0, len(blocks), len(blocks))
            rows = np.concatenate([blocks[i] for i in picked])
            samples.append([float(p[picked].mean()),
                            float(average_precision_score(y[rows], scores[rows]))])
        intervals = np.quantile(samples, [.025, .975], axis=0)
        for i, name in enumerate(("precision_at_300", "auprc")):
            result[f"{name}_ci_low"] = float(intervals[0, i])
            result[f"{name}_ci_high"] = float(intervals[1, i])
    return result, q


def drift_plot(rv, tr, te, scores, cfg, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    length = rv.text.str.len().to_numpy()
    edges = np.unique(np.quantile(length[tr], np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(length[tr], bins=edges)[0].astype(float) + 0.5
    ref /= ref.sum()
    months = rv.date.iloc[te].dt.to_period("M").astype(str).to_numpy()
    rows = []
    for month in sorted(set(months)):
        ix = np.flatnonzero(months == month)
        actual = np.histogram(length[te[ix]], bins=edges)[0].astype(float) + 0.5
        actual /= actual.sum()
        psi = float(np.sum((actual-ref) * np.log(actual/ref)))
        y = rv.y.values[te[ix]]
        # AP is calculated on this calendar month's rows.
        rows.append({"month": month, "reviews": len(ix), "length_psi": psi,
                     "auprc": float(average_precision_score(y, scores[ix])),
                     "base_rate": float(y.mean())})
    df = pd.DataFrame(rows)
    destination.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination / "drift.csv", index=False)
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(8.5, 5.3))
    a.plot(df.month, df.length_psi, "o-", color="#334c70")
    a.set_ylabel("Text length PSI")
    a.grid(alpha=.22)
    b.plot(df.month, df.auprc, "o-", color="#15806b", label="Average precision")
    b.plot(df.month, df.base_rate, ".--", color="#777777", label="Random ranking")
    b.set_ylabel("AUPRC")
    b.set_xlabel("Holdout month (first and last months may be partial)")
    b.grid(alpha=.22)
    b.legend(loc="best")
    fig.tight_layout()
    fig.savefig(destination / "drift.png", dpi=180)
    plt.close(fig)
    return df


def git_state():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip())
    return commit, dirty


def tracking():
    import mlflow
    OUT.mkdir(parents=True, exist_ok=True)
    # CI runs can persist to a local SQLite backend, laptops can point to the server.
    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///artifacts/entry2/mlflow.db")
    mlflow.set_tracking_uri(uri)
    return mlflow


def evaluate(rv, original, digest, holdout, cfg, mode, log_model=False):
    mlflow = tracking()
    mlflow.set_experiment(EXPERIMENT)
    tr, va, te = choose_split(rv, original, cfg, mode)
    if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
        raise ValueError("Split indices overlap")
    commit, dirty = git_state()
    dest = OUT / mode
    dest.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name=mode) as run:
        mlflow.log_params({
            "split": mode, "seed": cfg["seed"], "train_start": "2011-01-01"
            if mode == "recent" else cfg["train_start"],
            "train_end": cfg["train_end"], "validation_end": cfg["valid_end"],
            "test_end": cfg["test_end"], "train_rows": len(tr),
            "validation_rows": len(va), "test_rows": len(te),
            "holdout_start": cfg["holdout_start"], "hash_features": cfg["hash_features"],
            "alpha_grid": str(cfg["alphas"]), "replies_per_week": cfg["replies_per_week"],
            "gate_metric": cfg["gate_metric"], "gate_threshold": cfg["gate_threshold"],
            "bootstrap_repeats": cfg["bootstrap_repeats"],
        })
        mlflow.set_tags({
            "git_commit": commit, "git_dirty": str(dirty).lower(),
            "data_sha256": digest, "holdout_sha256": holdout,
            "evaluation_sha256": fingerprint(rv, te),
            "frozen_holdout_used": str(mode != "random").lower(),
        })
        print(f"Training {mode} ({len(tr)} reviews)...", flush=True)
        hv = vectorizer(cfg)
        Xtr = hv.transform(rv.text.values[tr])
        Xva = hv.transform(rv.text.values[va])
        Xte = hv.transform(rv.text.values[te])
        y = rv.y.values
        validation = {}
        candidates = {}
        for alpha in cfg["alphas"]:
            tf, m = fit_text_model(Xtr, y[tr], alpha, cfg)
            candidates[alpha] = (tf, m)
            validation[alpha] = float(average_precision_score(
                y[va], m.decision_function(tf.transform(Xva))
            ))
        alpha = max(validation, key=validation.get)
        tf, m = candidates[alpha]
        scores = m.decision_function(tf.transform(Xte))
        result, q = metrics(rv, te, scores, cfg)
        passed = mode != "random" and result[cfg["gate_metric"]] >= cfg["gate_threshold"]
        mlflow.log_param("selected_alpha", alpha)
        mlflow.log_metrics(result)
        mlflow.set_tag("gate_passed", str(passed).lower() if mode != "random" else "not_applicable")
        for a, v in validation.items():
            mlflow.log_metric(f"validation_auprc_alpha_{a:.0e}", v)
        report = {
            "run_id": run.info.run_id, "commit": commit, "git_dirty": dirty,
            "split": mode, "train_rows": len(tr), "validation_rows": len(va),
            "test_rows": len(te), "selected_alpha": alpha,
            "data_sha256": digest, "holdout_sha256": holdout,
            "evaluation_sha256": fingerprint(rv, te),
            "gate_passed": passed if mode != "random" else None,
            "gate_metric": cfg["gate_metric"], "gate_threshold": cfg["gate_threshold"],
            **result,
        }
        q.to_csv(dest / "weekly.csv")
        if mode != "random":
            drift_plot(rv, tr, te, scores, cfg, dest)
        if log_model and passed:
            pipe = model_pipeline(hv, tf, m)
            # Verify the packaged model's raw-text scoring equals the evaluation.
            np.testing.assert_allclose(
                pipe.decision_function(rv.text_html.iloc[te[:20]].tolist()),
                scores[:20], atol=1e-6,
            )
            version = commit[:12] + "-" + hashlib.sha256(m.coef_.tobytes()).hexdigest()[:12]
            joblib.dump({"model": m, "tfidf": tf, "vectorizer": hv, "version": version},
                        dest / "model.joblib")
            logged = mlflow.sklearn.log_model(
                pipe, name="model", code_paths=["src/review_intel"],
                pyfunc_predict_fn="decision_function",
                skops_trusted_types=["review_intel.dedup.clean_batch"],
                skops_trusted_types=["review_intel.dedup.clean_batch"],
                pip_requirements=["scikit-learn==1.5.2", "numpy==2.1.3",
                                  "scipy==1.14.1", "pandas==2.2.3",
                                  "joblib==1.4.2", "cloudpickle"],
            )
            mlflow.set_tag("model_uri", logged.model_uri)
            report["model_uri"] = logged.model_uri
        (dest / "results.json").write_text(json.dumps(report, indent=2))
        for filename in ("results.json", "weekly.csv", "drift.csv", "drift.png"):
            if (dest / filename).exists():
                mlflow.log_artifact(str(dest / filename))
        print(json.dumps(report, indent=2), flush=True)
    return report


def registry(args):
    mlflow = tracking()
    from mlflow import MlflowClient
    client = MlflowClient()
    if args.command == "register":
        run = client.get_run(args.run_id)
        tags = run.data.tags
        if tags.get("gate_passed") != "true" or tags.get("git_dirty") != "false":
            raise SystemExit("Only passing runs from clean commits may be registered.")
        version = mlflow.register_model(tags["model_uri"], MODEL_NAME)
        print(f"Registered {args.run_id} as version {version.version}")
    elif args.command == "alias":
        client.set_registered_model_alias(MODEL_NAME, "champion", args.version)
        v = client.get_model_version_by_alias(MODEL_NAME, "champion")
        print(f"Champion -> version {v.version}, run {v.run_id}")
    elif args.command == "card":
        client.update_model_version(MODEL_NAME, args.version,
                                    description=Path(args.path).read_text())
        print(f"Model card attached to version {args.version}")
    elif args.command == "show":
        model = client.get_registered_model(MODEL_NAME)
        print("Aliases:", model.aliases)
        for v in client.search_model_versions(f"name='{MODEL_NAME}'"):
            run = client.get_run(v.run_id)
            print("Version", v.version, "run", v.run_id,
                  "P@300", run.data.metrics.get("precision_at_300"),
                  "training", run.data.params.get("split"))
    elif args.command == "smoke":
        v = client.get_model_version_by_alias(MODEL_NAME, "champion")
        pipe = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{v.version}")
        samples = ["This food tastes awful.", "I love this product."]
        print("Loaded version", v.version, "run", v.run_id)
        print("Scores:", pipe.decision_function(samples).tolist())


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("validate")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--mode", choices=["forward", "random", "recent"], default="forward")
    ev.add_argument("--log-model", action="store_true")
    sub.add_parser("compare")
    reg = sub.add_parser("register")
    reg.add_argument("run_id")
    alias = sub.add_parser("alias")
    alias.add_argument("version")
    card = sub.add_parser("card")
    card.add_argument("version")
    card.add_argument("path")
    sub.add_parser("show")
    sub.add_parser("smoke")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "validate":
        prepare(config())
        print("Data validation passed.")
    elif args.command in ("evaluate", "compare"):
        cfg = config()
        rv, original, digest, holdout = prepare(cfg)
        if args.command == "compare":
            reports = [evaluate(rv, original, digest, holdout, cfg, m, True)
                       for m in ("random", "forward", "recent")]
            (OUT / "comparison.json").write_text(json.dumps(reports, indent=2))
        else:
            report = evaluate(rv, original, digest, holdout, cfg, args.mode, args.log_model)
            if args.mode != "random" and not report["gate_passed"]:
                raise SystemExit("Performance gate failed.")
            print("Evaluation completed.")
    else:
        registry(args)


if __name__ == "__main__":
    main()
