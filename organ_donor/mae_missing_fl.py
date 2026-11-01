from __future__ import annotations

import argparse
import copy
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
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve, silhouette_score
from torch import nn
from torch.nn import functional as F

import mae_approach_stage as a
import mae_missing_approach as ma
import mae_missing_robustness as r
import mae_vs_ann as m

FILLS = ["mean", "zero"]
ANN_, MAE_ = "ANN", "MAE+ANN (masked FT)"
SETTINGS = ["Centralised", "FL"]
SCENARIOS = {
    "complete": ("complete", "none", 0, 0),
    "5 random fields missing (observed fields only)": ("random5_observed", "random_observed", 1004, 2004),
    "5 random fields missing (whole field hidden)": ("random5_whole", "random_whole", 1104, 2104),
    "brain-death info pending": ("brain_death_pending", "named", 0, 0),
}
K_MISSING = 5
TSNE_N = 1500


def scenario_mask(data, kind, seed):
    observed = m.observed_mask(data)
    if kind == "none":
        return torch.zeros_like(observed)
    if kind == "random_observed":
        return r.random_missing(observed, 0, k=K_MISSING, gen=torch.Generator().manual_seed(seed))
    if kind == "random_whole":
        return torch.rand(observed.shape, generator=torch.Generator().manual_seed(seed)).argsort(1).argsort(1) < K_MISSING
    return ma.scenario_mask(data, "named", ma.BRAIN, seed)


_W = {}


def frozen_mae(state, cards, cfg):
    mae = m.MAE(len(m.NUM), cards, cfg)
    mae.load_state_dict(state)
    mae.eval()
    for p in mae.parameters():
        p.requires_grad_(False)
    return mae


def make_model(kind, cards, flat_dim, cfg, lay, imputer=None):
    if kind.startswith("ann"):
        return m.ANN(flat_dim, cfg.hidden, cfg.dropout)
    if kind == "pretrain":
        return m.MAE(len(m.NUM), cards, cfg)
    return r.RobustMAEANN(len(m.NUM), cards, flat_dim, cfg, lay, imputer, ma.MASK_RATIO)


def client_init(cfg, data_path, client, threads):
    m.set_features(a.NUM, a.CAT)
    torch.set_num_threads(threads)
    X, y, opo, tr, _, _ = a.build(m.read_sheet(data_path), cfg)
    prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    train = prep.transform(X.iloc[tr])
    lay = r.Layout(prep, train)
    ix = torch.from_numpy(np.where(opo[tr] == client)[0])
    data = m.take(train, ix)
    no_hide = torch.zeros_like(m.observed_mask(data))
    _W.update(cfg=cfg, cards=prep.cards, lay=lay, flat_dim=train["flat"].shape[1], y=y[tr][ix.numpy()],
              data={"raw": data, **{rule: {**data, "flat": ma.plain_flat(data, no_hide, rule, lay)} for rule in FILLS}})
    return client


def client_round(task):
    kind, state, imputer_state, lr, seed = task
    cfg, lay = _W["cfg"], _W["lay"]
    imputer = frozen_mae(imputer_state, _W["cards"], cfg) if kind == "mae_ft" else None
    model = make_model(kind, _W["cards"], _W["flat_dim"], cfg, lay, imputer)
    model.load_state_dict(state)
    data = _W["data"][kind.split("_")[1] if kind.startswith("ann") else "raw"]
    pretrain = kind == "pretrain"
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    yt = torch.from_numpy(_W["y"].astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4 if pretrain else cfg.weight_decay)
    model.train()
    for idx in m.batches(len(data["cat"]), cfg.batch_size, True, gen):
        if len(idx) < 2:
            continue
        b = m.take(data, idx)
        if pretrain:
            loss = model.loss(b, m.random_hide(m.observed_mask(b), cfg.mask_min, cfg.mask_max, gen))
        else:
            logit = model(b["flat"]) if isinstance(model, m.ANN) else model(b)
            loss = F.binary_cross_entropy_with_logits(logit, yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.state_dict(), len(data["cat"])


def fedavg(states, sizes):
    w = np.asarray(sizes, float) / sum(sizes)
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) if v.is_floating_point() else v.clone()
            for k, v in states[0].items()}


def fl_train(model, kind, pools, val, y_val, cfg, seed, log, imputer_state=None):
    pretrain = kind == "pretrain"
    rounds, patience = (cfg.pretrain_epochs, cfg.pretrain_patience) if pretrain else (cfg.epochs, cfg.patience)
    lr0, eta = (cfg.pretrain_lr, 0.05) if pretrain else (cfg.lr, 0.02)
    if pretrain:
        mid = (cfg.mask_min + cfg.mask_max) / 2
        val_hide = m.random_hide(m.observed_mask(val), mid, mid, torch.Generator().manual_seed(12345))
    best, best_state, bad, n_rounds = None, None, 0, 0
    for rnd in range(rounds):
        lr = lr0 * (eta + (1 - eta) * (1 + np.cos(np.pi * rnd / rounds)) / 2)
        state = model.state_dict()
        futures = [pool.submit(client_round, (kind, state, imputer_state, lr, seed * 10_000 + rnd * 10 + c))
                   for c, pool in enumerate(pools)]
        states, sizes = zip(*[f.result() for f in futures])
        model.load_state_dict(fedavg(states, sizes))
        model.eval()
        if pretrain:
            with torch.inference_mode():
                score = -float(np.mean([model.loss(m.take(val, idx), val_hide[idx]).item()
                                        for idx in m.batches(len(val["cat"]), 4096, False)]))
        else:
            score = average_precision_score(y_val, m.predict(model, val))
        n_rounds += 1
        log(f"  {kind:<9} round {rnd + 1:2d}  val {'-loss' if pretrain else 'PR-AUC'} {score:.4f}")
        if best is None or score > best + 1e-5:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return n_rounds


@torch.no_grad()
def penultimate(model, data):
    body = model.body if isinstance(model, m.ANN) else model.head.body
    feats = []
    hook = body.register_forward_hook(lambda mod, inp, out: feats.append(out))
    m.predict(model, data)
    hook.remove()
    return torch.cat(feats).numpy()


def evaluate(models, imputer, splits, y_val, lay, tsne_rows=None):
    out, fills, reps = {}, {}, {}
    for scen, (_, kind, vseed, tseed) in SCENARIOS.items():
        hide = {"val": scenario_mask(splits["val"], kind, vseed), "test": scenario_mask(splits["test"], kind, tseed)}
        ann_in = lambda d, h, rule: {**d, "flat": ma.plain_flat(d, h, rule, lay)}
        mae_in = lambda d, h: {**d, "flat": r.mae_fill(imputer, d, h, lay), "hide": h}
        p = {(rule, s): m.predict(models[rule], ann_in(d, hide[s], rule)) for rule in FILLS for s, d in splits.items()}
        f1 = {rule: m.metrics(y_val, p[(rule, "val")], m.max_f1_threshold(y_val, p[(rule, "val")]))["F1"] for rule in FILLS}
        fill = fills[scen] = max(f1, key=f1.get)
        for s, d in splits.items():
            out[(scen, ANN_, s)] = p[(fill, s)]
            out[(scen, MAE_, s)] = m.predict(models["mae"], mae_in(d, hide[s]))
        if tsne_rows is not None:
            sub, h = m.take(splits["test"], torch.from_numpy(tsne_rows)), hide["test"][tsne_rows]
            reps[scen] = {ANN_: penultimate(models[fill], ann_in(sub, h, fill)), MAE_: penultimate(models["mae"], mae_in(sub, h))}
    return out, fills, reps


def run_seed(seed, cfg, data_path, out, central_dir, pools, prep, splits, y, va, te, lay, tsne_rows, say):
    flat_dim = splits["val"]["flat"].shape[1]
    res = {"seed": seed, "probs": {}, "fill": {}, "rounds": {}, "tsne": {}}
    cdir = Path(central_dir) / "models"
    central = {rule: m.ANN(flat_dim, cfg.hidden, cfg.dropout) for rule in FILLS}
    for rule in FILLS:
        central[rule].load_state_dict(torch.load(cdir / f"seed_{seed}_ANN_{rule}_fill.pt"))
    imputer = frozen_mae(torch.load(cdir / f"seed_{seed}_mae_pretrained.pt"), prep.cards, cfg)
    central["mae"] = make_model("mae_ft", prep.cards, flat_dim, cfg, lay, imputer)
    central["mae"].load_state_dict(torch.load(cdir / f"seed_{seed}_MAE_ANN_maskedFT.pt"))
    probs, res["fill"]["Centralised"], res["tsne"]["Centralised"] = evaluate(central, imputer, splits, y[va], lay, tsne_rows)
    res["probs"].update({("Centralised", *k): v for k, v in probs.items()})
    say("centralised models evaluated")

    models_dir = Path(out) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    no_hide = lambda d: torch.zeros_like(m.observed_mask(d))
    fl = {}
    for rule in FILLS:
        t0 = time.time()
        m.seed_everything(seed)
        fl[rule] = make_model(f"ann_{rule}", prep.cards, flat_dim, cfg, lay)
        res["rounds"][f"ANN ({rule} fill)"] = fl_train(fl[rule], f"ann_{rule}", pools,
                                                       {**splits["val"], "flat": ma.plain_flat(splits["val"], no_hide(splits["val"]), rule, lay)},
                                                       y[va], cfg, seed, say)
        torch.save(fl[rule].state_dict(), models_dir / f"seed_{seed}_FL_ANN_{rule}_fill.pt")
        say(f"FL ANN ({rule} fill): {res['rounds'][f'ANN ({rule} fill)']} rounds, {time.time() - t0:.0f}s")
    t0 = time.time()
    m.seed_everything(seed)
    mae = make_model("pretrain", prep.cards, flat_dim, cfg, lay)
    res["rounds"]["MAE pretraining"] = fl_train(mae, "pretrain", pools, splits["val"], None, cfg, seed, say)
    torch.save(mae.state_dict(), models_dir / f"seed_{seed}_FL_mae_pretrained.pt")
    say(f"FL MAE pretraining: {res['rounds']['MAE pretraining']} rounds, {time.time() - t0:.0f}s")
    t0 = time.time()
    m.seed_everything(seed)
    imputer = frozen_mae(mae.state_dict(), prep.cards, cfg)
    fl["mae"] = make_model("mae_ft", prep.cards, flat_dim, cfg, lay, imputer)
    fl["mae"].mae.load_state_dict(mae.state_dict())
    res["rounds"][MAE_] = fl_train(fl["mae"], "mae_ft", pools, splits["val"], y[va], cfg, seed, say, mae.state_dict())
    torch.save(fl["mae"].state_dict(), models_dir / f"seed_{seed}_FL_MAE_ANN_maskedFT.pt")
    say(f"FL {MAE_}: {res['rounds'][MAE_]} rounds, {time.time() - t0:.0f}s")
    probs, res["fill"]["FL"], res["tsne"]["FL"] = evaluate(fl, imputer, splits, y[va], lay, tsne_rows)
    res["probs"].update({("FL", *k): v for k, v in probs.items()})
    with open(Path(out) / f"seed_{seed}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    return res


COLORS = {ANN_: "#2a78d6", MAE_: "#eb6834"}
STYLE = {"Centralised": "-", "FL": "--"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def curves(results, scen, y_test, path, plt):
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.8))
    for setting in SETTINGS:
        for model in (ANN_, MAE_):
            p = np.mean([res["probs"][(setting, scen, model, "test")] for res in results], 0)
            fpr, tpr, _ = roc_curve(y_test, p)
            prec, rec, _ = precision_recall_curve(y_test, p)
            kw = dict(color=COLORS[model], linestyle=STYLE[setting], linewidth=2)
            roc_ax.plot(fpr, tpr, label=f"{model}, {setting}", **kw)
            pr_ax.plot(rec, prec, label=f"{model}, {setting}", **kw)
    roc_ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    pr_ax.axhline(y_test.mean(), color=MUTED, linewidth=1, linestyle=":")
    for ax, title, xl, yl in ((roc_ax, "ROC curve", "False positive rate", "True positive rate"),
                              (pr_ax, "Precision-recall curve", "Recall", "Precision")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(title, color=INK, fontsize=12, loc="left")
        ax.set_xlabel(xl, color=MUTED)
        ax.set_ylabel(yl, color=MUTED)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is roc_ax else "lower left", labelcolor=INK)
    fig.suptitle(f"Test patients, {scen}", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tsne_figure(res0, scen, y_test, rows, path, plt):
    lab = y_test[rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.5))
    scores = []
    for i, setting in enumerate(SETTINGS):
        for j, model in enumerate((ANN_, MAE_)):
            z = res0["tsne"][setting][scen][model]
            sil = silhouette_score(z, lab)
            emb = TSNE(2, perplexity=30, init="pca", random_state=0, n_jobs=-1).fit_transform(z)
            ax = axes[i, j]
            for c, name in ((0, "Not transplanted"), (1, "Transplanted")):
                k = lab == c
                ax.scatter(emb[k, 0], emb[k, 1], s=6, alpha=0.6, color=COLORS[(ANN_, MAE_)[c]], linewidths=0, label=name)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_color(GRID)
            ax.set_title(f"{model}, {setting}", color=INK, fontsize=10.5, loc="left")
            scores.append({"Scenario": scen, "Setting": setting, "Model": model, "Silhouette_128d": sil})
    axes[0, 0].legend(frameon=False, fontsize=9, markerscale=3, labelcolor=INK)
    fig.suptitle(f"t-SNE of the last hidden layer, {scen}", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return scores


def report(results, y_val, y_test, tsne_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for setting in SETTINGS:
        for scen in SCENARIOS:
            for model in (ANN_, MAE_):
                runs = [(res["probs"][(setting, scen, model, "val")], res["probs"][(setting, scen, model, "test")],
                         f"seed {res['seed']}") for res in results]
                if len(runs) > 1:
                    runs.append((np.mean([v for v, _, _ in runs], 0), np.mean([t for _, t, _ in runs], 0), "seed ensemble"))
                for pv, pt, tag in runs:
                    res_m = m.metrics(y_test, pt, m.max_f1_threshold(y_val, pv))
                    rows.append({"Scenario": scen, "Setting": setting, "Model": model, "Run": tag,
                                 **{k: res_m[k] for k in ("F1", "Recall", "Precision", "PR_AUC", "ROC_AUC", "Threshold")}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "test_metrics.csv", index=False)
    seeds = df[df.Run != "seed ensemble"]
    bar = "=" * 120
    print("\n" + bar)
    print(f" TEST n = {len(y_test):,} (transplanted {int(y_test.sum()):,}), seeds {[res['seed'] for res in results]}; "
          "mean over seeds, threshold = validation max-F1 under the same scenario")
    print(bar)
    print(f" {'Scenario':<48}{'Setting':<13}{'ANN F1 / Rec / PR-AUC':>24}{'MAE F1 / Rec / PR-AUC':>24}{'Delta F1 [95% CI]':>28}")
    for scen in SCENARIOS:
        for setting in SETTINGS:
            g = seeds[(seeds.Scenario == scen) & (seeds.Setting == setting)]
            cell = {mod: g[g.Model == mod][["F1", "Recall", "PR_AUC"]].mean() for mod in (ANN_, MAE_)}
            runs = lambda mod: [(res["probs"][(setting, scen, mod, "test")],
                                 m.max_f1_threshold(y_val, res["probs"][(setting, scen, mod, "val")])) for res in results]
            lo, hi, _ = m.paired_bootstrap(y_test, runs(ANN_), runs(MAE_), n_boot=1000)["F1"]
            fmt = lambda s: f"{s.F1:.3f} / {s.Recall:.3f} / {s.PR_AUC:.3f}"
            d = cell[MAE_].F1 - cell[ANN_].F1
            print(f" {scen:<48}{setting:<13}{fmt(cell[ANN_]):>24}{fmt(cell[MAE_]):>24}{f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]':>28}")
    rounds = pd.DataFrame([res["rounds"] for res in results]).mean()
    print("\n FL rounds used (mean): " + ", ".join(f"{k} {v:.1f}" for k, v in rounds.items()))
    sil = []
    for scen, (slug, *_rest) in SCENARIOS.items():
        curves(results, scen, y_test, out / f"roc_pr_{slug}.png", plt)
        sil += tsne_figure(results[0], scen, y_test, tsne_rows, out / f"tsne_{slug}.png", plt)
    pd.DataFrame(sil).to_csv(out / "tsne_silhouette.csv", index=False)
    print("\n t-SNE inputs (128-d last hidden layer): silhouette by label")
    print(pd.DataFrame(sil).pivot_table(index="Scenario", columns=["Setting", "Model"], values="Silhouette_128d", sort=False)
          .round(3).to_string())
    print(bar)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--central", default="results_missing_approach", help="output folder of mae_missing_approach.py")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    cfg = m.Config()
    cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 25, 5, 15, 3
    if args.quick:
        cfg.epochs, cfg.patience, cfg.pretrain_epochs, cfg.pretrain_patience = 2, 1, 2, 1
    data_path = Path(args.data) if args.data else Path(__file__).resolve().parent / "opd.xlsx"
    out = Path(args.out or ("results_missing_fl_quick" if args.quick else "results_missing_fl"))
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    m.set_features(a.NUM, a.CAT)
    X, y, opo, tr, va, te = a.build(m.read_sheet(data_path), cfg)
    clients = sorted(set(opo[tr]))
    print(f"Referrals {len(y):,} | train {len(tr):,} / val {len(va):,} / test {len(te):,} | FL clients (train rows): "
          + ", ".join(f"{o} {(opo[tr] == o).sum():,}" for o in clients))
    rng = np.random.default_rng(0)
    yt = y[te]
    tsne_rows = np.sort(np.concatenate([rng.choice(np.where(yt == c)[0], TSNE_N, replace=False) for c in (0, 1)]))
    if args.report_only:
        results = [pickle.load(open(out / f"seed_{s}.pkl", "rb")) for s in args.seeds]
    else:
        prep = m.Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
        train, val, test = (prep.transform(X.iloc[ix]) for ix in (tr, va, te))
        lay = r.Layout(prep, train)
        splits = {"val": val, "test": test}
        cpus = os.cpu_count() or 8
        threads = max(1, (cpus - 2) // len(clients))
        torch.set_num_threads(8)
        print(f"{len(clients)} client processes x {threads} threads; FL pretraining <= {cfg.pretrain_epochs} rounds, "
              f"fine-tuning <= {cfg.epochs} rounds, 1 local epoch per round")
        ctx = mp.get_context("spawn")
        pools = [ProcessPoolExecutor(1, mp_context=ctx, initializer=client_init, initargs=(cfg, data_path, c, threads))
                 for c in clients]
        try:
            results = []
            for seed in args.seeds:
                say = lambda msg, s=seed: print(f"[seed {s}] {msg} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                results.append(run_seed(seed, cfg, data_path, out, args.central, pools, prep, splits, y, va, te, lay,
                                        tsne_rows if seed == args.seeds[0] else None, say))
        finally:
            for pool in pools:
                pool.shutdown()
    report(results, y[va], y[te], tsne_rows, out)
    print(f"Saved to {out.resolve()}   ({(time.time() - t0) / 60:.1f} min)")
    if args.quick:
        print("QUICK MODE: diagnostic budget only - do not report these numbers.")


if __name__ == "__main__":
    main()
