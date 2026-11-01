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
from sklearn.metrics import roc_auc_score
from torch import nn

import mae_vs_ann as m

FILLS = ["mode", "mean", "zero", "indicator"]
MODELS = ["ANN", "ANN + missing-aug", "MAE+ANN", "MAE+ANN + missing-aug"]
DEATH = ["Cause_of_Death_UNOS", "Mechanism_of_Death", "Circumstances_of_Death"]
SCENARIOS = [("complete", "none", None),
             ("1 random field missing", "random", 1),
             ("2 random fields missing", "random", 2),
             ("3 random fields missing", "random", 3),
             ("5 random fields missing", "random", 5),
             ("death details pending", "named", DEATH),
             ("brain-death status pending", "named", ["brain_death"]),
             ("brain death + death details pending", "named", ["brain_death"] + DEATH)]
AUG_RATIO = 0.5


class Layout:

    def __init__(self, prep, train):
        self.n_num, self.cards, self.vocab = len(m.NUM), prep.cards, prep.vocab
        self.starts = 2 * self.n_num + np.cumsum([0] + self.cards[:-1])
        self.mode, self.freq = [], []
        for j, c in enumerate(self.cards):
            ids = train["cat"][:, j]
            counts = torch.bincount(ids[ids > 0], minlength=c).float()
            self.mode.append(int(counts.argmax()))
            self.freq.append(counts / counts.sum())


def fill_flat(batch, hide, rule, lay):
    flat = batch["flat"].clone()
    n = lay.n_num
    hn = hide[:, :n]
    flat[:, :n] = flat[:, :n].masked_fill(hn, 0.0)
    flat[:, n:2 * n] = torch.where(hn, torch.full_like(flat[:, n:2 * n], float(rule == "indicator")), flat[:, n:2 * n])
    for j, c in enumerate(lay.cards):
        rows = hide[:, n + j]
        if not rows.any():
            continue
        vec = torch.zeros(c)
        if rule == "mode":
            vec[lay.mode[j]] = 1.0
        elif rule == "mean":
            vec = lay.freq[j]
        elif rule == "indicator":
            vec[0] = 1.0
        s = lay.starts[j]
        flat[rows, s:s + c] = vec
    return flat


@torch.no_grad()
def mae_fill(imputer, batch, hide, lay):
    flat = batch["flat"].clone()
    n = lay.n_num
    pn, pc = [], [[] for _ in lay.cards]
    for idx in m.batches(len(hide), 4096, False):
        p_num, p_cat = imputer(m.take(batch, idx), hide[idx])
        pn.append(torch.stack(p_num, 1))
        for j, p in enumerate(p_cat):
            pc[j].append(p)
    hn = hide[:, :n]
    flat[:, :n] = torch.where(hn, torch.cat(pn), flat[:, :n])
    flat[:, n:2 * n] = flat[:, n:2 * n].masked_fill(hn, 0.0)
    for j, c in enumerate(lay.cards):
        rows = hide[:, n + j]
        if not rows.any():
            continue
        probs = torch.softmax(torch.cat(pc[j]), 1)
        probs[:, 0] = 0.0
        probs = probs / probs.sum(1, keepdim=True)
        s = lay.starts[j]
        flat[rows, s:s + c] = probs[rows]
    return flat


def random_missing(observed, max_ratio, k=None, gen=None):
    noise = torch.rand(observed.shape, generator=gen).masked_fill(~observed, 2.0)
    n_obs = observed.sum(1)
    if k is None:
        k = (n_obs * torch.rand(len(observed), generator=gen) * max_ratio).round().long()
    else:
        k = torch.full_like(n_obs, k)
    k = torch.minimum(k, (n_obs - 1).clamp(min=0))
    return noise.argsort(1).argsort(1) < k.unsqueeze(1)


def scenario_mask(data, kind, arg, seed):
    observed = m.observed_mask(data)
    if kind == "none":
        return torch.zeros_like(observed)
    if kind == "random":
        return random_missing(observed, 0, k=arg, gen=torch.Generator().manual_seed(seed))
    hide = torch.zeros_like(observed)
    for f in arg:
        j = m.FEATURES.index(f)
        hide[:, j] = observed[:, j]
    return hide


class FillANN(nn.Module):

    def __init__(self, flat_dim, cfg, lay, aug=0.0):
        super().__init__()
        self.ann = m.ANN(flat_dim, cfg.hidden, cfg.dropout)
        self.lay, self.aug = lay, aug

    def forward(self, batch):
        flat = batch["flat"]
        if self.training and self.aug > 0:
            flat = fill_flat(batch, random_missing(m.observed_mask(batch), self.aug), "indicator", self.lay)
        return self.ann(flat)


class RobustMAEANN(m.MAEANN):

    def __init__(self, n_num, cards, flat_dim, cfg, lay, imputer, aug=0.0):
        super().__init__(n_num, cards, flat_dim, cfg)
        self.lay, self.aug, self._imputer = lay, aug, [imputer]

    def forward(self, batch):
        hide, flat = batch.get("hide"), batch["flat"]
        if self.training and self.aug > 0:
            hide = random_missing(m.observed_mask(batch), self.aug)
            flat = mae_fill(self._imputer[0], batch, hide, self.lay)
        h = self.mae.encoder(batch, hide)
        if hide is None:
            pooled = h[:, 1:].mean(1)
        else:
            vis = (~hide).float().unsqueeze(-1)
            pooled = (h[:, 1:] * vis).sum(1) / vis.sum(1).clamp(min=1)
        return self.head(torch.cat([flat, h[:, 0], pooled], dim=1))


@torch.no_grad()
def imputer_audit(imputer, data, train, lay):
    hide = random_missing(m.observed_mask(data), 0, k=3, gen=torch.Generator().manual_seed(4242))
    target = hide & m.observed_mask(data)
    _, pc = imputer(data, hide)
    rows = []
    for j, col in enumerate(m.CAT):
        t = target[:, lay.n_num + j]
        truth = data["cat"][t, j]
        probs = torch.softmax(pc[j][t], 1)
        row = {"Feature": col, "Masked_n": int(t.sum()),
               "MAE_accuracy": (probs.argmax(1) == truth).float().mean().item(),
               "Mode_accuracy": (truth == lay.mode[j]).float().mean().item(), "MAE_AUC_binary": np.nan}
        if col == "brain_death":
            yes = lay.vocab["brain_death"]["yes"]
            row["MAE_AUC_binary"] = roc_auc_score((truth == yes).numpy(), probs[:, yes].numpy())
        rows.append(row)
    return rows


def run_seed(job):
    seed, cfg, data_path, threads, out_dir = job
    torch.set_num_threads(threads)
    say = lambda msg: print(f"[seed {seed}] {msg}", flush=True)
    X, y, _, _, _ = m.build_features(m.read_sheet(data_path))
    tr, va, te = m.split(y, cfg)
    prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    train, val, test = (prep.transform(X.iloc[ix]) for ix in (tr, va, te))
    flat_dim = train["flat"].shape[1]
    lay = Layout(prep, train)
    quiet = lambda msg: None

    t0 = time.time()
    m.seed_everything(seed)
    mae = m.MAE(len(m.NUM), prep.cards, cfg)
    m.pretrain_mae(mae, train, val, cfg, seed, quiet)
    imputer = copy.deepcopy(mae).eval()
    for p in imputer.parameters():
        p.requires_grad_(False)
    say(f"MAE pretraining done ({time.time() - t0:.0f}s)")

    models = {}
    for name in MODELS:
        t1 = time.time()
        m.seed_everything(seed)
        aug = AUG_RATIO if "aug" in name else 0.0
        if name.startswith("ANN"):
            model, enc = FillANN(flat_dim, cfg, lay, aug), None
        else:
            model = RobustMAEANN(len(m.NUM), prep.cards, flat_dim, cfg, lay, imputer, aug)
            model.mae.load_state_dict(mae.state_dict())
            enc = list(model.mae.parameters())
        hist = m.train_classifier(model, train, y[tr], val, y[va], cfg, seed, quiet, enc)
        models[name] = model.eval()
        say(f"{name:<24} trained ({len(hist)} epochs, {time.time() - t1:.0f}s)")

    probs = {}
    for split_name, data, base in (("val", val, 1000), ("test", test, 2000)):
        for si, (scen, kind, arg) in enumerate(SCENARIOS):
            hide = scenario_mask(data, kind, arg, base + si)
            for rule in FILLS:
                inp = {**data, "flat": fill_flat(data, hide, rule, lay)}
                probs[("ANN", rule, split_name, scen)] = m.predict(models["ANN"], inp)
            probs[("ANN + missing-aug", "indicator", split_name, scen)] = m.predict(
                models["ANN + missing-aug"], {**data, "flat": fill_flat(data, hide, "indicator", lay)})
            inp = {**data, "flat": mae_fill(imputer, data, hide, lay), "hide": hide}
            probs[("ANN", "mae", split_name, scen)] = m.predict(models["ANN"], inp)
            for name in ("MAE+ANN", "MAE+ANN + missing-aug"):
                probs[(name, "mae", split_name, scen)] = m.predict(models[name], inp)
    out = {"seed": seed, "probs": probs, "audit": imputer_audit(imputer, test, train, lay),
           "val_idx": va, "test_idx": te}
    tmp = Path(out_dir) / f"seed_{seed}.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, Path(out_dir) / f"seed_{seed}.pkl")
    say(f"done ({(time.time() - t0) / 60:.1f} min)")
    return out


def report(results, y_val, y_test, out):
    bar = "=" * 118
    rows = []
    for res in results:
        for (name, rule, split_name, scen), p in res["probs"].items():
            if split_name != "test":
                continue
            pv = res["probs"][(name, rule, "val", scen)]
            thr = m.max_f1_threshold(y_val, pv)
            val_f1 = m.metrics(y_val, pv, thr)["F1"]
            rows.append({"Model": name, "Fill": rule, "Scenario": scen, "Seed": res["seed"], "Val_F1": val_f1,
                         "Threshold": thr, **{k: v for k, v in m.metrics(y_test, p, thr).items()
                                              if k in ("F1", "Recall", "Precision", "PR_AUC", "ROC_AUC")}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "missing_test_metrics_per_seed.csv", index=False)

    const = df[(df.Model == "ANN") & (df.Fill != "mae")]
    best_fill = const.groupby(["Scenario", "Fill"]).Val_F1.mean().groupby(level=0).idxmax().map(lambda t: t[1])
    mae_filled = df[(df.Model == "ANN") & (df.Fill == "mae")].assign(Model="ANN (MAE fill)")
    chosen = pd.concat([const[const.Fill == const.Scenario.map(best_fill)], mae_filled, df[df.Model != "ANN"]])

    audit = pd.DataFrame([r for res in results for r in res["audit"]]).groupby("Feature", sort=False).mean()
    print("\n" + bar + "\n MAE reconstruction of a hidden field from the other fields (test features, mean over seeds)\n" + bar)
    print(audit.round(3).to_string())

    print("\n" + bar)
    print(f" TEST PATIENTS n = {len(y_test):,} (transplanted {int(y_test.sum()):,}), {df.Seed.nunique()} seeds:"
          " F1 / Recall (mean over seeds); threshold = validation max-F1 under the same scenario")
    print(" Primary: models trained on complete data (none saw missing fields). Delta = vs ANN with its best constant fill.")
    print(bar)
    print(f" {'Scenario':<36}{'ANN [best const fill]':>27}{'ANN (MAE fill)':>16}{'MAE+ANN':>16}"
          f"{'Delta F1 MAE+ANN [95% CI]':>29}{'ANN+aug':>15}{'MAE+ANN+aug':>15}")
    names = ["ANN", "ANN (MAE fill)"] + MODELS[1:]
    summary = []
    for scen, _, _ in SCENARIOS:
        g = chosen[chosen.Scenario == scen]
        cell = {n: g[g.Model == n] for n in names}
        fill = best_fill[scen]
        runs = lambda n, r: [(res["probs"][(n, r, "test", scen)],
                              m.max_f1_threshold(y_val, res["probs"][(n, r, "val", scen)])) for res in results]
        lo, hi, p = m.paired_bootstrap(y_test, runs("ANN", fill), runs("MAE+ANN", "mae"), n_boot=1000)["F1"]
        d = cell["MAE+ANN"].F1.mean() - cell["ANN"].F1.mean()
        fmt = lambda s: f"{s.F1.mean():.3f} / {s.Recall.mean():.3f}"
        print(f" {scen:<36}{fmt(cell['ANN']) + ' [' + fill + ']':>27}{fmt(cell['ANN (MAE fill)']):>16}"
              f"{fmt(cell['MAE+ANN']):>16}{f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]':>29}"
              f"{fmt(cell['ANN + missing-aug']):>15}{fmt(cell['MAE+ANN + missing-aug']):>15}")
        summary.append({"Scenario": scen, "ANN_fill": fill, **{f"{n} F1": cell[n].F1.mean() for n in names},
                        **{f"{n} Recall": cell[n].Recall.mean() for n in names},
                        "Delta_F1_MAE+ANN_vs_ANN": d, "CI_low": lo, "CI_high": hi, "p": p})
    pd.DataFrame(summary).to_csv(out / "missing_summary.csv", index=False)

    print("\n The same trained ANN, test F1 by how the missing fields are filled (0 / mean / mode / indicator / MAE):")
    t = df[df.Model == "ANN"].groupby(["Scenario", "Fill"], sort=False).F1.mean().unstack()[FILLS + ["mae"]]
    print(t.reindex([s for s, _, _ in SCENARIOS]).round(3).to_string())
    print(bar)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    cfg = m.Config()
    cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 25, 5, 15, 3
    if args.quick:
        cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 2, 1, 2, 1
    data_path = Path(args.data) if args.data else Path(__file__).resolve().parent / "opd.xlsx"
    out = Path(args.out or ("results_missing_quick" if args.quick else "results_missing"))
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    X, y, _, _, _ = m.build_features(m.read_sheet(data_path))
    tr, va, te = m.split(y, cfg)
    if args.report_only:
        results = [pickle.load(open(f, "rb")) for f in sorted(out.glob("seed_*.pkl"))]
    else:
        cpus = os.cpu_count() or 4
        workers = len(args.seeds)
        threads = max(1, (cpus - 1) // workers)
        print(f"Training {MODELS} on {len(args.seeds)} seed(s), {workers} processes x {threads} threads "
              f"(pretrain <= {cfg.pretrain_epochs} epochs, fine-tune <= {cfg.epochs} epochs, patience {cfg.patience})")
        jobs = [(s, cfg, data_path, threads, str(out)) for s in args.seeds]
        results = []
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(run_seed, job): job[0] for job in jobs}
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception as exc:
                    print(f"[seed {futures[fut]}] FAILED: {exc!r}", flush=True)
    results.sort(key=lambda r: r["seed"])
    if not results:
        raise SystemExit("no results")
    assert all(np.array_equal(r["test_idx"], te) and np.array_equal(r["val_idx"], va) for r in results)
    report(results, y[va], y[te], out)
    print(f"Saved to {out.resolve()}   ({(time.time() - t0) / 60:.1f} min)")
    if args.quick:
        print("QUICK MODE: diagnostic budget only - do not report these numbers.")


if __name__ == "__main__":
    main()
