from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import mae_approach_stage as a
import mae_missing_robustness as r
import mae_vs_ann as m

ANN_FILLS = ["mean", "zero"]
MAE_MODELS = ["MAE+ANN", "MAE+ANN + masked FT", "MAE impute -> ANN"]
HEADLINE = "MAE+ANN + masked FT"
DEATH = ["Cause_of_Death_UNOS", "Cause_of_Death_OPO", "Mechanism_of_Death", "Circumstances_of_Death"]
BRAIN = ["brain_death", "Hours_Referral_to_BrainDeath"]
APPROACH = ["approached", "Hours_Referral_to_Approach"]
SCENARIOS = [("complete", "none", None),
             ("1 random field missing", "random", 1),
             ("2 random fields missing", "random", 2),
             ("3 random fields missing", "random", 3),
             ("5 random fields missing", "random", 5),
             ("death details pending", "named", DEATH),
             ("brain-death info pending", "named", BRAIN),
             ("approach info pending", "named", APPROACH),
             ("brain death + death details pending", "named", BRAIN + DEATH),
             ("approach + brain death + death details pending", "named", APPROACH + BRAIN + DEATH)]
MASK_RATIO = 0.5


def plain_flat(data, hide, rule, lay):
    return r.fill_flat(data, hide | ~m.observed_mask(data), rule, lay)


def scenario_mask(data, kind, arg, seed):
    if kind != "named":
        return r.scenario_mask(data, kind, arg, seed)
    hide = torch.zeros_like(m.observed_mask(data))
    hide[:, [m.FEATURES.index(f) for f in arg]] = True
    return hide


def run_seed(job):
    seed, cfg, data_path, threads, out_dir = job
    m.set_features(a.NUM, a.CAT)
    torch.set_num_threads(threads)
    models_dir = Path(out_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    say = lambda msg: print(f"[seed {seed}] {msg}", flush=True)
    X, y, _, tr, va, te = a.build(m.read_sheet(data_path), cfg)
    prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    train, val, test = (prep.transform(X.iloc[ix]) for ix in (tr, va, te))
    flat_dim = train["flat"].shape[1]
    lay = r.Layout(prep, train)
    no_hide = lambda d: torch.zeros_like(m.observed_mask(d))
    quiet = lambda msg: None

    t0 = time.time()
    models = {}
    for rule in ANN_FILLS:
        t1 = time.time()
        m.seed_everything(seed)
        ann = m.ANN(flat_dim, cfg.hidden, cfg.dropout)
        tr_in, va_in = ({**d, "flat": plain_flat(d, no_hide(d), rule, lay)} for d in (train, val))
        hist = m.train_classifier(ann, tr_in, y[tr], va_in, y[va], cfg, seed, quiet)
        models[f"ANN ({rule} fill)"] = ann.eval()
        torch.save(ann.state_dict(), models_dir / f"seed_{seed}_ANN_{rule}_fill.pt")
        say(f"ANN ({rule} fill) trained ({len(hist)} epochs, {time.time() - t1:.0f}s)")

    m.seed_everything(seed)
    mae = m.MAE(len(m.NUM), prep.cards, cfg)
    m.pretrain_mae(mae, train, val, cfg, seed, quiet)
    torch.save(mae.state_dict(), models_dir / f"seed_{seed}_mae_pretrained.pt")
    imputer = copy.deepcopy(mae).eval()
    for p in imputer.parameters():
        p.requires_grad_(False)
    say(f"MAE pretraining done ({time.time() - t0:.0f}s)")

    for name, ratio in (("MAE+ANN", 0.0), ("MAE+ANN + masked FT", MASK_RATIO)):
        t1 = time.time()
        m.seed_everything(seed)
        model = r.RobustMAEANN(len(m.NUM), prep.cards, flat_dim, cfg, lay, imputer, ratio)
        model.mae.load_state_dict(mae.state_dict())
        hist = m.train_classifier(model, train, y[tr], val, y[va], cfg, seed, quiet, list(model.mae.parameters()))
        models[name] = model.eval()
        torch.save(model.state_dict(), models_dir / f"seed_{seed}_{name.replace(' ', '').replace('+', '_')}.pt")
        say(f"{name} trained ({len(hist)} epochs, {time.time() - t1:.0f}s)")

    probs = {}
    for split_name, data, base in (("val", val, 1000), ("test", test, 2000)):
        for si, (scen, kind, arg) in enumerate(SCENARIOS):
            hide = scenario_mask(data, kind, arg, base + si)
            for rule in ANN_FILLS:
                probs[(f"ANN ({rule} fill)", split_name, scen)] = m.predict(
                    models[f"ANN ({rule} fill)"], {**data, "flat": plain_flat(data, hide, rule, lay)})
            inp = {**data, "flat": r.mae_fill(imputer, data, hide, lay), "hide": hide}
            for name in ("MAE+ANN", "MAE+ANN + masked FT"):
                probs[(name, split_name, scen)] = m.predict(models[name], inp)
            base_flat = {**data, "flat": plain_flat(data, no_hide(data), "mean", lay)}
            probs[("MAE impute -> ANN", split_name, scen)] = m.predict(
                models["ANN (mean fill)"], {**data, "flat": r.mae_fill(imputer, base_flat, hide, lay)})
    out = {"seed": seed, "probs": probs, "val_idx": va, "test_idx": te}
    tmp = Path(out_dir) / f"seed_{seed}.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, Path(out_dir) / f"seed_{seed}.pkl")
    say(f"done ({(time.time() - t0) / 60:.1f} min)")
    return out


def report(results, y_val, y_test, out):
    bar = "=" * 132
    names = [f"ANN ({f} fill)" for f in ANN_FILLS] + MAE_MODELS
    rows = []
    for scen, _, _ in SCENARIOS:
        for name in names:
            runs = [(res["probs"][(name, "val", scen)], res["probs"][(name, "test", scen)], f"seed {res['seed']}")
                    for res in results]
            runs.append((np.mean([v for v, _, _ in runs], 0), np.mean([t for _, t, _ in runs], 0), "seed ensemble"))
            for pv, pt, tag in runs:
                thr = m.max_f1_threshold(y_val, pv)
                res_m = m.metrics(y_test, pt, thr)
                rows.append({"Scenario": scen, "Model": name, "Run": tag, "Val_F1": m.metrics(y_val, pv, thr)["F1"],
                             **{k: res_m[k] for k in ("F1", "Recall", "Precision", "PR_AUC", "ROC_AUC", "Threshold")}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "missing_test_metrics.csv", index=False)

    seeds = df[df.Run != "seed ensemble"]
    ens = df[df.Run == "seed ensemble"].set_index(["Scenario", "Model"])
    print("\n" + bar)
    print(f" TEST PATIENTS n = {len(y_test):,} (transplanted {int(y_test.sum()):,}), {len(results)} seeds."
          " F1 / Recall, mean over seeds; threshold = validation max-F1 under the same scenario.")
    print(f" Plain ANN: the better of mean / zero fill on VALIDATION. Delta = {HEADLINE} - plain ANN, paired bootstrap 95% CI.")
    print(bar)
    head = f" {'Scenario':<48}{'Plain ANN':>22}" + "".join(f"{n:>22}" for n in MAE_MODELS) + f"{'Delta F1 [95% CI]':>28}"
    print(head)
    summary = []
    for scen, _, _ in SCENARIOS:
        g = seeds[seeds.Scenario == scen]
        val_f1 = {f: g[g.Model == f"ANN ({f} fill)"].Val_F1.mean() for f in ANN_FILLS}
        fill = max(val_f1, key=val_f1.get)
        ann_name = f"ANN ({fill} fill)"
        cell = {n: g[g.Model == n] for n in [ann_name] + MAE_MODELS}
        runs = lambda n: [(res["probs"][(n, "test", scen)], m.max_f1_threshold(y_val, res["probs"][(n, "val", scen)]))
                          for res in results]
        lo, hi, p = m.paired_bootstrap(y_test, runs(ann_name), runs(HEADLINE), n_boot=1000)["F1"]
        d = cell[HEADLINE].F1.mean() - cell[ann_name].F1.mean()
        fmt = lambda s: f"{s.F1.mean():.3f} / {s.Recall.mean():.3f}"
        print(f" {scen:<48}{fmt(cell[ann_name]) + ' [' + fill + ']':>22}" + "".join(f"{fmt(cell[n]):>22}" for n in MAE_MODELS)
              + f"{f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]':>28}")
        summary.append({"Scenario": scen, "ANN_fill": fill,
                        **{f"{k} F1": cell[k].F1.mean() for k in cell}, **{f"{k} Recall": cell[k].Recall.mean() for k in cell},
                        **{f"{k} F1 (seed ensemble)": ens.loc[(scen, k), "F1"] for k in cell},
                        "Delta_F1": d, "CI_low": lo, "CI_high": hi, "p": p})
    pd.DataFrame(summary).to_csv(out / "missing_summary.csv", index=False)

    print("\n Seed ensemble (probabilities averaged over seeds), test F1 / Recall:")
    t = ens.apply(lambda s: f"{s.F1:.3f} / {s.Recall:.3f}", axis=1).unstack()[names]
    print(t.reindex([s for s, _, _ in SCENARIOS]).to_string())
    print(bar)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    cfg = m.Config()
    cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 25, 5, 15, 3
    if args.quick:
        cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 2, 1, 2, 1
    data_path = Path(args.data) if args.data else Path(__file__).resolve().parent / "opd.xlsx"
    out = Path(args.out or ("results_missing_approach_quick" if args.quick else "results_missing_approach"))
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    m.set_features(a.NUM, a.CAT)
    X, y, _, tr, va, te = a.build(m.read_sheet(data_path), cfg)
    print(f"Referrals {len(y):,} (transplanted {y.mean():.2%}) | train {len(tr):,} / val {len(va):,} / test {len(te):,}")
    if args.report_only:
        results = [pickle.load(open(f, "rb")) for f in sorted(out.glob("seed_*.pkl"))]
    else:
        prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
        with open(out / "preprocessor.pkl", "wb") as fh:
            pickle.dump({"preprocessor_state": dict(vars(prep)), "num": a.NUM, "cat": a.CAT, "split": (tr, va, te),
                         "config": vars(cfg)}, fh)
        threads = max(1, ((os.cpu_count() or 4) - 1) // len(args.seeds))
        print(f"Training {[f'ANN ({f} fill)' for f in ANN_FILLS] + MAE_MODELS[:2]} on {len(args.seeds)} seed(s), "
              f"{threads} threads each (pretrain <= {cfg.pretrain_epochs} epochs, fine-tune <= {cfg.epochs} epochs)")
        jobs = [(s, cfg, data_path, threads, str(out)) for s in args.seeds]
        results = []
        with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(run_seed, job): job[0] for job in jobs}
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception as exc:
                    print(f"[seed {futures[fut]}] FAILED: {exc!r}", flush=True)
    results.sort(key=lambda res: res["seed"])
    if not results:
        raise SystemExit("no results")
    assert all(np.array_equal(res["test_idx"], te) and np.array_equal(res["val_idx"], va) for res in results)
    report(results, y[va], y[te], out)
    print(f"Saved to {out.resolve()}   ({(time.time() - t0) / 60:.1f} min)")
    if args.quick:
        print("QUICK MODE: diagnostic budget only - do not report these numbers.")


if __name__ == "__main__":
    main()
