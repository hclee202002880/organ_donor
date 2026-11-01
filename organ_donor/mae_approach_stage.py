from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

import mae_vs_ann as m

NUM = ["Age", "Referral_Year", "Hours_Referral_to_Approach", "Hours_Referral_to_BrainDeath",
       "Hospital_Transplant_Rate", "Hospital_Volume"]
CAT = ["OPO", "Gender", "Race", "brain_death", "approached", "Cause_of_Death_UNOS", "Cause_of_Death_OPO",
       "Mechanism_of_Death", "Circumstances_of_Death", "Referral_DayofWeek", "Referral_Hour"]


def build(raw, cfg):
    y = raw["transplanted"].astype(int).to_numpy()
    ref = pd.to_datetime(raw["time_referred"])
    hours = lambda c: (pd.to_datetime(raw[c]) - ref).dt.total_seconds() / 3600
    slog = lambda h: np.sign(h) * np.log1p(h.abs())
    X = pd.DataFrame({"Age": pd.to_numeric(raw["Age"], errors="coerce"),
                      "Referral_Year": raw["Referral_Year"].astype(float),
                      "Hours_Referral_to_Approach": slog(hours("time_approached")).where(raw["approached"].astype(bool)),
                      "Hours_Referral_to_BrainDeath": slog(hours("time_brain_death"))})
    for c in ["OPO", "Gender", "Race", "brain_death", "approached", "Cause_of_Death_UNOS", "Cause_of_Death_OPO",
              "Mechanism_of_Death", "Circumstances_of_Death", "Referral_DayofWeek"]:
        s = raw[c]
        s = s.map({True: "yes", False: "no"}) if s.dtype == bool else s
        s = s.astype("string").str.strip()
        X[c] = s.mask(s.isin(["", "nan", "None", "<NA>"]))
    cod = X["Cause_of_Death_UNOS"].replace(m.UNOS_COD)
    X["Cause_of_Death_UNOS"] = cod.where(cod.isin(m.UNOS_COD_LEVELS) | cod.isna(), "Other")
    X["Mechanism_of_Death"] = X["Mechanism_of_Death"].replace(m.MECHANISM)
    X["Circumstances_of_Death"] = X["Circumstances_of_Death"].replace(m.CIRCUMSTANCES)
    X["Referral_Hour"] = ref.dt.hour.astype("string")
    tr, va, te = m.split(y, cfg)
    hosp = raw["HospitalID"].astype(str)
    stats = pd.Series(y[tr], index=hosp.iloc[tr].values).groupby(level=0).agg(["sum", "count"])
    prior = y[tr].mean()
    X["Hospital_Transplant_Rate"] = hosp.map((stats["sum"] + 50 * prior) / (stats["count"] + 50)).fillna(prior)
    X["Hospital_Volume"] = np.log1p(hosp.map(stats["count"]).fillna(0))
    return X[NUM + CAT], y, raw["OPO"].astype(str).to_numpy(), tr, va, te


def run_seed(job):
    seed, cfg, data_path, threads, with_ann, out_dir = job
    m.set_features(NUM, CAT)
    models_dir = Path(out_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    say = lambda msg: print(f"[seed {seed}] {msg}", flush=True)
    X, y, _, tr, va, te = build(m.read_sheet(data_path), cfg)
    prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    train, val, test = (prep.transform(X.iloc[ix]) for ix in (tr, va, te))
    flat_dim = train["flat"].shape[1]
    quiet = lambda msg: None
    t0 = time.time()
    out = {"seed": seed, "probs": {}}
    names = {"mae": ["MAE-Transformer + ANN"], "both": ["MAE-Transformer + ANN", "ANN"], "ann": ["ANN"]}[with_ann]
    if "MAE-Transformer + ANN" in names:
        m.seed_everything(seed)
        mae = m.MAE(len(NUM), prep.cards, cfg)
        m.pretrain_mae(mae, train, val, cfg, seed, quiet)
        torch.save(mae.state_dict(), models_dir / f"seed_{seed}_mae_pretrained.pt")
        say(f"MAE pretraining done ({time.time() - t0:.0f}s)")
    for name in names:
        t1 = time.time()
        m.seed_everything(seed)
        if name == "ANN":
            model, enc = m.ANN(flat_dim, cfg.hidden, cfg.dropout), None
        else:
            model = m.MAEANN(len(NUM), prep.cards, flat_dim, cfg)
            model.mae.load_state_dict(mae.state_dict())
            enc = list(model.mae.parameters())
        hist = m.train_classifier(model, train, y[tr], val, y[va], cfg, seed, quiet, enc)
        out["probs"][name] = {"val": m.predict(model, val), "test": m.predict(model, test)}
        torch.save(model.state_dict(), models_dir / f"seed_{seed}_{'MAE+ANN' if name != 'ANN' else 'ANN'}.pt")
        say(f"{name} trained ({len(hist)} epochs, {time.time() - t1:.0f}s)")
    return out


def recall_threshold(y, p, target=0.90):
    precision, recall, thresholds = precision_recall_curve(y, p)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok[-1]])


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--with-ann", action="store_true", help="also train the plain ANN on the same features")
    ap.add_argument("--ann-only", action="store_true", help="train only the plain ANN on the same features")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = m.Config()
    cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 25, 5, 15, 3
    if args.quick:
        cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 2, 1, 2, 1
    data_path = Path(args.data) if args.data else Path(__file__).resolve().parent / "opd.xlsx"
    out = Path(args.out or ("results_approach_stage_quick" if args.quick else "results_approach_stage"))
    out.mkdir(parents=True, exist_ok=True)
    m.set_features(NUM, CAT)
    X, y, opo, tr, va, te = build(m.read_sheet(data_path), cfg)
    print(f"Referrals {len(y):,} (transplanted {y.mean():.2%}) | train {len(tr):,} / val {len(va):,} / test {len(te):,}")
    print(f"Features ({len(NUM) + len(CAT)}): {', '.join(NUM + CAT)}")

    t0 = time.time()
    threads = max(1, ((os.cpu_count() or 4) - 1) // len(args.seeds))
    which = "ann" if args.ann_only else ("both" if args.with_ann else "mae")
    jobs = [(s, cfg, data_path, threads, which, str(out)) for s in args.seeds]
    prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    with open(out / "preprocessor.pkl", "wb") as fh:
        pickle.dump({"preprocessor_state": dict(vars(prep)), "num": NUM, "cat": CAT, "split": (tr, va, te),
                     "config": vars(cfg)}, fh)
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as pool:
        results = sorted(pool.map(run_seed, jobs), key=lambda r: r["seed"])
    with open(out / "results.pkl", "wb") as fh:
        pickle.dump(results, fh)

    yv, yt = y[va], y[te]
    rows = []
    for name in results[0]["probs"]:
        runs = [(r["probs"][name]["val"], r["probs"][name]["test"], f"seed {r['seed']}") for r in results]
        runs.append((np.mean([v for v, _, _ in runs], 0), np.mean([t for _, t, _ in runs], 0), "seed ensemble"))
        for pv, pt, tag in runs:
            for point, thr in (("max-F1", m.max_f1_threshold(yv, pv)), ("recall>=0.90", recall_threshold(yv, pv))):
                r = m.metrics(yt, pt, thr)
                rows.append({"Model": name, "Run": tag, "Operating_point": point, **{k: r[k] for k in
                             ("F1", "Recall", "Precision", "Specificity", "ROC_AUC", "PR_AUC", "Threshold")},
                             "Accuracy": (r["TP"] + r["TN"]) / len(yt)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "test_metrics.csv", index=False)
    bar = "=" * 110
    print("\n" + bar + f"\n TEST n = {len(yt):,} (transplanted {int(yt.sum()):,}); thresholds chosen on validation\n" + bar)
    print(df.round(4).to_string(index=False))
    seeds = df[df.Run != "seed ensemble"]
    print("\n Mean ± sd over seeds:")
    print(seeds.groupby(["Model", "Operating_point"])[["F1", "Recall", "Precision", "PR_AUC", "ROC_AUC"]]
          .agg(lambda s: f"{s.mean():.4f} ± {s.std(ddof=1):.4f}").to_string())
    print(f"\nSaved to {out.resolve()}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
