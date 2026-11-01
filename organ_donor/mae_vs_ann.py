from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

TARGET = "transplanted"
ANN_NAME, MAE_NAME, SCRATCH_NAME = "ANN", "MAE-Transformer + ANN", "Transformer + ANN (no pretraining)"
SHORT = {ANN_NAME: "ANN", MAE_NAME: "MAE+ANN", SCRATCH_NAME: "no-pretrain"}
N_BOOT = 2000

NUM = ["Age", "Referral_Year"]
CAT = ["OPO", "Gender", "Race", "brain_death",
       "Cause_of_Death_UNOS", "Mechanism_of_Death", "Circumstances_of_Death", "Referral_DayofWeek"]
FEATURES = NUM + CAT
DOCUMENTED = ["Cause_of_Death_UNOS", "Mechanism_of_Death", "Circumstances_of_Death"]


def set_features(num, cat):
    global NUM, CAT, FEATURES
    NUM, CAT = list(num), list(cat)
    FEATURES = NUM + CAT

UNOS_COD = {"Cerebrovascular / Stroke": "CVA/Stroke", "ICB / ICH": "CVA/Stroke", "SAH": "CVA/Stroke",
            "Trauma": "Head Trauma", "GSW": "Head Trauma", "Drowning": "Anoxia", "Overdose": "Anoxia"}
UNOS_COD_LEVELS = {"Anoxia", "CVA/Stroke", "Head Trauma", "CNS Tumor"}
MECHANISM = {"Intracranial Hemmorrhage / Stroke": "ICH/Stroke", "Death from Natural Causes": "Natural Causes",
             "Drug / Intoxication": "Drug Intoxication", "Gunshot Wound": "Gun Shot Wound",
             "None of the above": "None of the Above", "Other": "None of the Above"}
CIRCUMSTANCES = {"Death from Natural Causes": "Natural Causes", "Motor Vehicle Accident": "MVA",
                 "Non-Motor Vehicle Accident": "Accident, Non-MVA", "Alleged Suicide": "Suicide",
                 "Alleged Homicide": "Homicide", "Alleged Child Abuse": "Child Abuse", "Other": "None of the Above"}


@dataclass
class Config:
    split_seed: int = 42
    test_size: float = 0.30
    val_size: float = 0.20
    min_category_count: int = 20
    batch_size: int = 512
    hidden: tuple = (256, 128)
    dropout: float = 0.2
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 40
    patience: int = 8
    dim: int = 32
    depth: int = 2
    heads: int = 4
    attn_dropout: float = 0.1
    decoder_dim: int = 32
    decoder_depth: int = 1
    mask_min: float = 0.3
    mask_max: float = 0.7
    pretrain_lr: float = 1e-3
    pretrain_epochs: int = 20
    pretrain_patience: int = 4
    encoder_lr_mult: float = 1.0
    freeze_epochs: int = 0


def read_sheet(path: Path) -> pd.DataFrame:
    cache = path.with_suffix(".cache.pkl")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        try:
            return pd.read_pickle(cache)
        except Exception:
            pass
    frame = pd.read_excel(path, engine="openpyxl")
    tmp = cache.with_suffix(".tmp")
    frame.to_pickle(tmp)
    os.replace(tmp, cache)
    return frame


def build_features(raw: pd.DataFrame):
    y = raw[TARGET].astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    X = pd.DataFrame(index=raw.index)
    for col in NUM:
        X[col] = pd.to_numeric(raw[col], errors="coerce")
    for col in dict.fromkeys(CAT + DOCUMENTED):
        s = raw[col]
        if s.dtype == bool:
            s = s.map({True: "yes", False: "no"})
        s = s.astype("string").str.strip()
        X[col] = s.mask(s.isin(["", "nan", "None", "<NA>"]))
    cod = X["Cause_of_Death_UNOS"].replace(UNOS_COD)
    X["Cause_of_Death_UNOS"] = cod.where(cod.isin(UNOS_COD_LEVELS) | cod.isna(), "Other")
    X["Mechanism_of_Death"] = X["Mechanism_of_Death"].replace(MECHANISM)
    X["Circumstances_of_Death"] = X["Circumstances_of_Death"].replace(CIRCUMSTANCES)
    keep = y.notna().to_numpy()
    X = X.loc[keep, FEATURES].reset_index(drop=True)
    return (X, y[keep].astype(int).to_numpy(), raw.loc[keep, "OPO"].astype(str).to_numpy(),
            raw.loc[keep, "PatientID"].astype(str).to_numpy(), int((~keep).sum()))


def split(y, cfg):
    ids = np.arange(len(y))
    rest, test = train_test_split(ids, test_size=cfg.test_size, stratify=y, random_state=cfg.split_seed)
    train, val = train_test_split(rest, test_size=cfg.val_size, stratify=y[rest], random_state=cfg.split_seed)
    return train, val, test


def label_subset(n, y, fraction, seed):
    if fraction >= 1:
        return np.arange(n)
    keep, _ = train_test_split(np.arange(n), train_size=fraction, stratify=y, random_state=1000 + seed)
    return np.sort(keep)


class Preprocessor:

    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, X):
        self.num_stats = {}
        for col in NUM:
            v = X[col].dropna()
            lo, hi = v.quantile([0.005, 0.995])
            v = v.clip(lo, hi)
            self.num_stats[col] = (lo, hi, v.mean(), v.std() + 1e-6)
        self.vocab = {}
        for col in CAT:
            counts = X[col].value_counts()
            self.vocab[col] = {v: i + 2 for i, v in enumerate(counts.index[counts >= self.min_count])}
        self.cards = [len(self.vocab[c]) + 2 for c in CAT]
        return self

    def transform(self, X):
        num = np.zeros((len(X), len(NUM)), np.float32)
        num_obs = np.zeros((len(X), len(NUM)), bool)
        for j, col in enumerate(NUM):
            lo, hi, mu, sd = self.num_stats[col]
            v = X[col].to_numpy(dtype=float)
            num_obs[:, j] = ~np.isnan(v)
            num[:, j] = np.where(num_obs[:, j], (np.clip(v, lo, hi) - mu) / sd, 0.0)
        cat = np.zeros((len(X), len(CAT)), np.int64)
        for j, col in enumerate(CAT):
            s = X[col]
            ids = s.map(self.vocab[col]).fillna(1).to_numpy(dtype=np.int64)
            cat[:, j] = np.where(s.isna().to_numpy(), 0, ids)
        onehot = [np.eye(card, dtype=np.float32)[cat[:, j]] for j, card in enumerate(self.cards)]
        flat = np.concatenate([num, (~num_obs).astype(np.float32)] + onehot, axis=1)
        return {"num": torch.from_numpy(num), "num_obs": torch.from_numpy(num_obs),
                "cat": torch.from_numpy(cat), "flat": torch.from_numpy(flat)}


def take(data, idx):
    return {k: v[idx] for k, v in data.items()}


def observed_mask(batch):
    return torch.cat([batch["num_obs"], batch["cat"] != 0], dim=1)


def batches(n, size, shuffle, gen=None):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for start in range(0, n, size):
        yield order[start:start + size]


class ANN(nn.Module):

    def __init__(self, d_in, hidden=(256, 128), dropout=0.2):
        super().__init__()
        layers = []
        for width in hidden:
            layers += [nn.Linear(d_in, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            d_in = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d_in, 1)

    def forward(self, x):
        return self.out(self.body(x)).squeeze(-1)


class Block(nn.Module):

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, keep=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        mask = None if keep is None else keep[:, None, None, :]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ffn(self.norm2(x)))


class Tokenizer(nn.Module):

    def __init__(self, n_num, cards, dim):
        super().__init__()
        self.num_weight = nn.Parameter(torch.randn(n_num, dim) / math.sqrt(dim))
        self.num_bias = nn.Parameter(torch.zeros(n_num, dim))
        self.num_missing = nn.Parameter(torch.randn(n_num, dim) * 0.02)
        self.register_buffer("offsets", torch.tensor(np.cumsum([0] + cards[:-1]), dtype=torch.long))
        self.cat_embed = nn.Embedding(sum(cards), dim)
        nn.init.normal_(self.cat_embed.weight, std=1 / math.sqrt(dim))
        self.position = nn.Parameter(torch.randn(1, n_num + len(cards), dim) * 0.02)

    def forward(self, num, num_obs, cat):
        nt = num.unsqueeze(-1) * self.num_weight + self.num_bias
        nt = torch.where(num_obs.unsqueeze(-1), nt, self.num_missing.expand_as(nt))
        return torch.cat([nt, self.cat_embed(cat + self.offsets)], dim=1) + self.position


class Encoder(nn.Module):
    def __init__(self, n_num, cards, cfg):
        super().__init__()
        self.tokenizer = Tokenizer(n_num, cards, cfg.dim)
        self.cls = nn.Parameter(torch.randn(1, 1, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList([Block(cfg.dim, cfg.heads, cfg.attn_dropout) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, batch, hide=None):
        x = self.tokenizer(batch["num"], batch["num_obs"], batch["cat"])
        keep = None
        if hide is not None:
            x = x.masked_fill(hide.unsqueeze(-1), 0.0)
            keep = torch.cat([torch.ones_like(hide[:, :1]), ~hide], dim=1)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x, keep)
        return self.norm(x)


def random_hide(observed, lo, hi, gen=None):
    noise = torch.rand(observed.shape, generator=gen).masked_fill(~observed, 2.0)
    n_obs = observed.sum(1)
    ratio = lo + (hi - lo) * torch.rand(len(observed), generator=gen)
    k = torch.minimum((n_obs * ratio).round().long().clamp(min=1), (n_obs - 1).clamp(min=0))
    return noise.argsort(1).argsort(1) < k.unsqueeze(1)


class MAE(nn.Module):
    def __init__(self, n_num, cards, cfg):
        super().__init__()
        self.n_num, self.cards = n_num, cards
        self.encoder = Encoder(n_num, cards, cfg)
        self.project = nn.Linear(cfg.dim, cfg.decoder_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.decoder_dim) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 1 + n_num + len(cards), cfg.decoder_dim) * 0.02)
        self.decoder = nn.ModuleList([Block(cfg.decoder_dim, cfg.heads, cfg.attn_dropout)
                                      for _ in range(cfg.decoder_depth)])
        self.decoder_norm = nn.LayerNorm(cfg.decoder_dim)
        self.num_heads = nn.ModuleList([nn.Linear(cfg.decoder_dim, 1) for _ in range(n_num)])
        self.cat_heads = nn.ModuleList([nn.Linear(cfg.decoder_dim, c) for c in cards])

    def forward(self, batch, hide):
        h = self.project(self.encoder(batch, hide))
        tokens = torch.where(hide.unsqueeze(-1), self.mask_token.expand(len(h), hide.shape[1], -1), h[:, 1:])
        d = torch.cat([h[:, :1], tokens], dim=1) + self.position
        for block in self.decoder:
            d = block(d)
        d = self.decoder_norm(d)[:, 1:]
        pred_num = [head(d[:, j]).squeeze(-1) for j, head in enumerate(self.num_heads)]
        pred_cat = [head(d[:, self.n_num + j]) for j, head in enumerate(self.cat_heads)]
        return pred_num, pred_cat

    def loss(self, batch, hide):
        pred_num, pred_cat = self(batch, hide)
        target = hide & observed_mask(batch)
        terms = []
        for j, pred in enumerate(pred_num):
            w = target[:, j].float()
            if w.sum() > 0:
                terms.append(((pred - batch["num"][:, j]) ** 2 * w).sum() / w.sum())
        for j, pred in enumerate(pred_cat):
            w = target[:, self.n_num + j].float()
            if w.sum() > 0:
                ce = F.cross_entropy(pred, batch["cat"][:, j], reduction="none")
                terms.append((ce * w).sum() / w.sum() / max(math.log(self.cards[j]), 1.0))
        return torch.stack(terms).mean()


class MAEANN(nn.Module):

    def __init__(self, n_num, cards, flat_dim, cfg):
        super().__init__()
        self.mae = MAE(n_num, cards, cfg)
        self.head = ANN(flat_dim + 2 * cfg.dim, cfg.hidden, cfg.dropout)

    def forward(self, batch):
        h = self.mae.encoder(batch)
        return self.head(torch.cat([batch["flat"], h[:, 0], h[:, 1:].mean(1)], dim=1))


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def pretrain_mae(model, train, val, cfg, seed, log):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.pretrain_epochs, eta_min=cfg.pretrain_lr * 0.05)
    mid = (cfg.mask_min + cfg.mask_max) / 2
    val_hide = random_hide(observed_mask(val), mid, mid, torch.Generator().manual_seed(12345))
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.pretrain_epochs + 1):
        model.train()
        losses = []
        for idx in batches(len(train["cat"]), cfg.batch_size, True, gen):
            b = take(train, idx)
            loss = model.loss(b, random_hide(observed_mask(b), cfg.mask_min, cfg.mask_max, gen))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.inference_mode():
            vl = float(np.mean([model.loss(take(val, idx), val_hide[idx]).item()
                                for idx in batches(len(val["cat"]), 4096, False)]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": vl})
        log(f"pretrain epoch {epoch:3d}  train {np.mean(losses):.4f}  val (masked-only) {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.pretrain_patience:
                break
    model.load_state_dict(best_state)
    return history


@torch.inference_mode()
def reconstruction_audit(mae, data, train, seed):
    mae.eval()
    hide = random_hide(observed_mask(data), 0.5, 0.5, torch.Generator().manual_seed(777 + seed))
    target = hide & observed_mask(data)
    preds_num, preds_cat = [[] for _ in NUM], [[] for _ in CAT]
    for idx in batches(len(data["cat"]), 4096, False):
        pn, pc = mae(take(data, idx), hide[idx])
        for j, p in enumerate(pn):
            preds_num[j].append(p)
        for j, p in enumerate(pc):
            preds_cat[j].append(p.argmax(1))
    rows = []
    for j, col in enumerate(NUM):
        t = target[:, j]
        err = (torch.cat(preds_num[j])[t] - data["num"][t, j]).abs().mean().item()
        rows.append({"Feature": col, "Metric": "mean |error| (sd units)", "Masked_n": int(t.sum()),
                     "MAE_model": err, "Naive": data["num"][t, j].abs().mean().item()})
    for j, col in enumerate(CAT):
        t = target[:, len(NUM) + j]
        observed_train = train["cat"][:, j][train["cat"][:, j] != 0]
        mode = int(torch.bincount(observed_train).argmax())
        truth = data["cat"][t, j]
        rows.append({"Feature": col, "Metric": "accuracy", "Masked_n": int(t.sum()),
                     "MAE_model": (torch.cat(preds_cat[j])[t] == truth).float().mean().item(),
                     "Naive": (truth == mode).float().mean().item()})
    return rows


@torch.inference_mode()
def predict(model, data):
    model.eval()
    out = [torch.sigmoid(model(take(data, idx)["flat"]) if isinstance(model, ANN) else model(take(data, idx)))
           for idx in batches(len(data["cat"]), 4096, False)]
    return torch.cat(out).numpy()


def train_classifier(model, train, y_train, val, y_val, cfg, seed, log, encoder=None):
    gen = torch.Generator().manual_seed(seed)
    n = len(y_train)
    batch_size = min(cfg.batch_size, max(32, n // 16))
    if encoder is None:
        groups = [{"params": list(model.parameters()), "lr": cfg.lr}]
    else:
        ids = {id(p) for p in encoder}
        groups = [{"params": [p for p in model.parameters() if id(p) not in ids], "lr": cfg.lr},
                  {"params": list(encoder), "lr": cfg.lr * cfg.encoder_lr_mult}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs, eta_min=cfg.lr * 0.02)
    yt = torch.from_numpy(y_train.astype(np.float32))
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        frozen = encoder is not None and epoch <= cfg.freeze_epochs
        for p in encoder or []:
            p.requires_grad_(not frozen)
        model.train()
        losses = []
        for idx in batches(n, batch_size, True, gen):
            if len(idx) < 2:
                continue
            b = take(train, idx)
            logit = model(b["flat"]) if isinstance(model, ANN) else model(b)
            loss = F.binary_cross_entropy_with_logits(logit, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        ap = average_precision_score(y_val, predict(model, val))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_pr_auc": float(ap)})
        log(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val PR-AUC {ap:.4f}" + ("  (encoder frozen)" if frozen else ""))
        if ap > best + 1e-5:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    for p in encoder or []:
        p.requires_grad_(True)
    model.load_state_dict(best_state)
    return history


def run_seed(job):
    seed, cfg, data_path, fractions, names, threads, verbose, out_dir, num, cat, quick = job
    set_features(num, cat)
    torch.set_num_threads(threads)
    say = lambda msg: print(f"[seed {seed}] {msg}", flush=True)
    log = say if verbose else (lambda msg: None)
    X, y, _, _, _ = build_features(read_sheet(data_path))
    tr, va, te = split(y, cfg)
    prep = Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    train, val, test = (prep.transform(X.iloc[ix]) for ix in (tr, va, te))
    flat_dim = train["flat"].shape[1]

    t0 = time.time()
    seed_everything(seed)
    mae = MAE(len(NUM), prep.cards, cfg)
    pretrain_history = pretrain_mae(mae, train, val, cfg, seed, log)
    audit = reconstruction_audit(mae, test, train, seed)
    say(f"MAE pretraining finished ({len(pretrain_history)} epochs, {time.time() - t0:.0f}s)")
    models_dir = Path(out_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(mae.state_dict(), models_dir / f"seed_{seed}_mae_pretrained.pt")

    run = {"cfg": asdict(cfg), "num": NUM, "cat": CAT, "names": list(names), "fractions": list(fractions),
           "quick": quick}
    out = {"seed": seed, "run": run, "val_idx": va, "test_idx": te, "probs": {}, "audit": audit,
           "pretrain_history": pretrain_history, "epochs": {}}
    for fraction in fractions:
        sub = label_subset(len(tr), y[tr], fraction, seed)
        tr_sub, y_sub = take(train, torch.from_numpy(sub)), y[tr][sub]
        for name in names:
            t1 = time.time()
            seed_everything(seed)
            if name == ANN_NAME:
                model, encoder = ANN(flat_dim, cfg.hidden, cfg.dropout), None
            else:
                model = MAEANN(len(NUM), prep.cards, flat_dim, cfg)
                if name == MAE_NAME:
                    model.mae.load_state_dict(mae.state_dict())
                encoder = list(model.mae.parameters())
            hist = train_classifier(model, tr_sub, y_sub, val, y[va], cfg, seed, log, encoder)
            out["probs"][(name, fraction)] = {"val": predict(model, val), "test": predict(model, test)}
            out["epochs"][(name, fraction)] = len(hist)
            if fraction == 1.0:
                torch.save(model.state_dict(), models_dir / f"seed_{seed}_{SHORT[name]}.pt")
            say(f"{name:<36} labels {fraction:>5.0%}  done ({len(hist)} epochs, {time.time() - t1:.0f}s)")
    tmp = Path(out_dir) / f"seed_{seed}.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, Path(out_dir) / f"seed_{seed}.pkl")
    return out


def max_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def metrics(y, p, threshold):
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"F1": 2 * tp / max(2 * tp + fp + fn, 1), "Recall": tp / max(tp + fn, 1),
            "Precision": tp / max(tp + fp, 1), "Specificity": tn / max(tn + fp, 1),
            "ROC_AUC": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
            "PR_AUC": average_precision_score(y, p) if y.sum() > 0 else np.nan,
            "Brier": float(np.mean((p - y) ** 2)),
            "Threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def paired_bootstrap(y, runs_a, runs_b, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    pos = (y == 1).astype(np.float64)
    order = [np.argsort(-p, kind="stable") for p, _ in runs_a + runs_b]
    preds = [(p >= t).astype(np.float64) for p, t in runs_a + runs_b]
    k = len(runs_a)
    deltas = {m: [] for m in ("F1", "Recall", "Precision", "PR_AUC")}
    for start in range(0, n_boot, 50):
        w = rng.poisson(1.0, size=(min(50, n_boot - start), len(y))).astype(np.float64)
        scores = {m: [] for m in deltas}
        for pr, od in zip(preds, order):
            tp = w @ (pr * pos); fp = w @ (pr * (1 - pos)); fn = w @ ((1 - pr) * pos)
            scores["F1"].append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
            scores["Recall"].append(tp / np.maximum(tp + fn, 1e-12))
            scores["Precision"].append(tp / np.maximum(tp + fp, 1e-12))
            ws, ps = w[:, od], pos[od]
            ctp, cfp = np.cumsum(ws * ps, 1), np.cumsum(ws * (1 - ps), 1)
            prec = ctp / np.maximum(ctp + cfp, 1e-12)
            scores["PR_AUC"].append((prec * ws * ps).sum(1) / np.maximum((ws * ps).sum(1), 1e-12))
        for m in deltas:
            s = np.array(scores[m])
            deltas[m].append(s[k:].mean(0) - s[:k].mean(0))
    result = {}
    for m, d in deltas.items():
        d = np.concatenate(d)
        count = min((d <= 0).sum(), (d >= 0).sum())
        result[m] = (*np.percentile(d, [2.5, 97.5]), min(1.0, 2 * (count + 1) / (len(d) + 1)))
    return result


def evaluate(results, y_val, y_test, opo_test):
    rows, opo_rows, runs = [], [], {}
    for res in results:
        for (name, fraction), pr in res["probs"].items():
            thr = max_f1_threshold(y_val, pr["val"])
            runs.setdefault((name, fraction), []).append((pr["test"], thr))
            rows.append({"Model": name, "Labels": fraction, "Seed": res["seed"], **metrics(y_test, pr["test"], thr)})
            if fraction == 1.0:
                for o in sorted(set(opo_test)):
                    s = opo_test == o
                    opo_rows.append({"Model": name, "OPO": o, "Seed": res["seed"], "N": int(s.sum()),
                                     "Transplanted": int(y_test[s].sum()), **metrics(y_test[s], pr["test"][s], thr)})
    return pd.DataFrame(rows), pd.DataFrame(opo_rows), runs


def p_text(p):
    return f"p < {2 / (N_BOOT + 1):.4f}" if p <= 2 / (N_BOOT + 1) + 1e-12 else f"p = {p:.4f}"


def report(per_seed, per_opo, runs, y_test, y_val, opo_test, names, fractions, n_train_pos, out):
    cols = ["F1", "Recall", "Precision", "ROC_AUC", "PR_AUC"]
    bar = "=" * 108
    main = per_seed[per_seed.Labels == 1.0]
    n_seeds = main.Seed.nunique()
    print("\n" + bar)
    print(f" HELD-OUT TEST PATIENTS  n = {len(y_test):,}  (transplanted {int(y_test.sum()):,})   |   {n_seeds} seed(s)"
          f"   |   threshold = max-F1 on validation, same rule for every model")
    print(bar)
    print(f" {'Model':<36}" + "".join(f"{c:>19}" for c in cols))
    for name in names:
        g = main[main.Model == name]
        sd = lambda c: g[c].std(ddof=1) if len(g) > 1 else 0.0
        print(f" {name:<36}" + "".join(f"{g[c].mean():>10.4f} ± {sd(c):.4f}" for c in cols))

    comparisons = [(MAE_NAME, ANN_NAME)] + ([(MAE_NAME, SCRATCH_NAME)] if SCRATCH_NAME in names else [])
    boot_rows = []
    for b_name, a_name in comparisons:
        a = main[main.Model == a_name].set_index("Seed")
        b = main[main.Model == b_name].set_index("Seed")
        d = b[cols] - a.loc[b.index, cols]
        boot = paired_bootstrap(y_test, runs[(a_name, 1.0)], runs[(b_name, 1.0)])
        print(f"\n {'Delta (' + SHORT[b_name] + ' - ' + SHORT[a_name] + ')':<36}" + "".join(f"{d[c].mean():>+19.4f}" for c in cols))
        print(f"   {SHORT[b_name]} better than {SHORT[a_name]} in: "
              + ", ".join(f"{c} {int((d[c] > 0).sum())}/{len(d)} seeds" for c in cols))
        print("   paired bootstrap over test patients (models fixed), 95% CI:")
        for m, (lo, hi, p) in boot.items():
            print(f"     Delta {m:<10} [{lo:+.4f}, {hi:+.4f}]   {p_text(p)}")
            boot_rows.append({"Comparison": f"{b_name} - {a_name}", "Labels": 1.0, "Metric": m,
                              "Delta_mean_over_seeds": d[m].mean(), "CI_low": lo, "CI_high": hi, "p": p,
                              "Seeds_better": int((d[m] > 0).sum()), "n_seeds": len(d), "n_boot": N_BOOT})

    print("\n" + bar + "\n PER-OPO TEST RESULTS (mean over seeds; global validation threshold; "
          "Delta F1 = MAE+ANN - ANN with bootstrap 95% CI)\n" + bar)
    t = per_opo.groupby(["OPO", "Model"])[["N", "Transplanted", "F1", "Recall"]].mean()
    head = f" {'OPO':<6}{'N':>7}{'Tx':>6}" + "".join(f"{SHORT[n] + ' F1 / Recall':>26}" for n in names)
    print(head + f"{'Delta F1 [95% CI]':>30}")
    opo_ci = []
    for o in sorted(per_opo.OPO.unique()):
        r = t.loc[o]
        s = opo_test == o
        lo, hi, p = paired_bootstrap(y_test[s], [(pp[s], th) for pp, th in runs[(ANN_NAME, 1.0)]],
                                     [(pp[s], th) for pp, th in runs[(MAE_NAME, 1.0)]], n_boot=1000)["F1"]
        dlt = r.loc[MAE_NAME, "F1"] - r.loc[ANN_NAME, "F1"]
        opo_ci.append({"OPO": o, "Delta_F1": dlt, "CI_low": lo, "CI_high": hi, "p": p})
        cells = "".join(f"{r.loc[n, 'F1']:.4f} / {r.loc[n, 'Recall']:.4f}".rjust(26) for n in names)
        print(f" {o:<6}{int(r.iloc[0]['N']):>7}{int(r.iloc[0]['Transplanted']):>6}{cells}"
              + f"{dlt:+.4f} [{lo:+.4f}, {hi:+.4f}]".rjust(30))
    pd.DataFrame(opo_ci).to_csv(out / "per_opo_delta_f1_ci.csv", index=False)

    low = [f for f in fractions if f < 1.0]
    if low:
        print("\n" + bar)
        print(" LABEL EFFICIENCY: test F1 (mean ± sd) / Recall when only part of the training labels is used")
        print(" MAE pretrained once per seed on all training rows WITHOUT labels. Every row uses the full validation"
              f" split\n ({len(y_val):,} patients, {int(y_val.sum()):,} transplanted) for early stopping and the threshold.")
        print(bar)
        print(f" {'labels':>7}{'train pos':>10}" + "".join(f"{SHORT[n] + ' F1 / Recall':>28}" for n in names)
              + f"{'Delta F1 MAE+ANN - ANN [95% CI]':>36}")
        eff_rows = []
        for f in sorted(low) + [1.0]:
            g = per_seed[per_seed.Labels == f]
            cells = ""
            for n in names:
                s = g[g.Model == n]
                sd = s.F1.std(ddof=1) if len(s) > 1 else 0.0
                cells += f"{s.F1.mean():.4f}±{sd:.3f} / {s.Recall.mean():.4f}".rjust(28)
            if f == 1.0:
                ref = next(r for r in boot_rows
                           if r["Comparison"] == f"{MAE_NAME} - {ANN_NAME}" and r["Metric"] == "F1")
                lo, hi, p = ref["CI_low"], ref["CI_high"], ref["p"]
            else:
                lo, hi, p = paired_bootstrap(y_test, runs[(ANN_NAME, f)], runs[(MAE_NAME, f)])["F1"]
            d = g[g.Model == MAE_NAME].F1.mean() - g[g.Model == ANN_NAME].F1.mean()
            eff_rows.append({"Labels": f, "Train_positives": int(round(f * n_train_pos)), "Delta_F1": d,
                             "CI_low": lo, "CI_high": hi, "p": p})
            print(f" {f:>7.0%}{int(round(f * n_train_pos)):>10}{cells}" + f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]".rjust(36))
        pd.DataFrame(eff_rows).to_csv(out / "label_efficiency_delta_f1_ci.csv", index=False)
    print(bar)
    per_seed.groupby(["Labels", "Model"])[cols + ["Specificity", "Brier"]].agg(["mean", "std"]).to_csv(
        out / "summary_mean_sd.csv")
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_deltas.csv", index=False)


def plot_curves(per_seed, y_test, runs, names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    main = per_seed[per_seed.Labels == 1.0]
    for i, name in enumerate(names):
        color = f"C{i}"
        g = main[main.Model == name]
        for j, (p, _) in enumerate(runs[(name, 1.0)]):
            fpr, tpr, _ = roc_curve(y_test, p)
            prec, rec, _ = precision_recall_curve(y_test, p)
            label_roc = f"{name} (AUC {g.ROC_AUC.mean():.3f} ± {g.ROC_AUC.std(ddof=1) if len(g) > 1 else 0:.3f})"
            label_pr = f"{name} (AP {g.PR_AUC.mean():.3f} ± {g.PR_AUC.std(ddof=1) if len(g) > 1 else 0:.3f})"
            axes[0].plot(fpr, tpr, color=color, lw=0.8, alpha=0.7, label=label_roc if j == 0 else None)
            axes[1].plot(rec, prec, color=color, lw=0.8, alpha=0.7, label=label_pr if j == 0 else None)
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    axes[1].axhline(y_test.mean(), ls="--", color="grey", lw=0.8, label=f"no skill ({y_test.mean():.3f})")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test patients (one line per seed)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test patients (one line per seed)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_pr_test.png", dpi=200)
    plt.close(fig)


def self_test():
    torch.manual_seed(0)
    cfg, cards, n_num, b = Config(), [5, 40, 3, 6], 2, 64
    batch = {"num": torch.randn(b, n_num), "num_obs": torch.rand(b, n_num) > 0.2,
             "cat": torch.stack([torch.randint(0, c, (b,)) for c in cards], 1)}
    model = MAE(n_num, cards, cfg).eval()
    observed = observed_mask(batch)
    hide = random_hide(observed, 0.5, 0.5)
    enough = observed.sum(1) >= 2
    assert not (hide & ~observed).any(), "only observed features may be hidden"
    assert hide.any(1)[enough].all() and (observed & ~hide).any(1)[enough].all(), "need >=1 hidden and >=1 visible"
    tampered = {k: v.clone() for k, v in batch.items()}
    tampered["num"][hide[:, :n_num]] = float("nan")
    tampered["cat"] = torch.where(hide[:, n_num:], torch.ones_like(tampered["cat"]), tampered["cat"])
    visible = torch.cat([torch.ones_like(hide[:, :1]), ~hide], 1)
    e1, e2 = model.encoder(batch, hide), model.encoder(tampered, hide)
    assert torch.isfinite(e2).all() and torch.allclose(e1[visible], e2[visible], atol=1e-5), \
        "hidden values leaked into the encoder"
    (pn1, pc1), (pn2, pc2) = model(batch, hide), model(tampered, hide)
    assert all(torch.allclose(u, v, atol=1e-5) for u, v in zip(pn1 + pc1, pn2 + pc2)), "hidden values leaked into decoder"
    loss = model.loss(batch, hide)
    loss.backward()
    assert torch.isfinite(loss) and model.encoder.tokenizer.num_weight.grad is not None
    clf = MAEANN(n_num, cards, 10, cfg)
    assert clf({**batch, "flat": torch.randn(b, 10)}).shape == (b,)
    print("SELF-TEST PASSED: only observed features are masked; hidden values (even NaN) cannot reach the "
          "encoder or decoder outputs; masked-only loss is finite and differentiable")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="path to opd.xlsx (default: next to this script)")
    ap.add_argument("--out", default=None, help="output folder (default: results_mae_vs_ann[_quick])")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--drop", nargs="*", default=[], help="features to leave out (sensitivity analysis)")
    ap.add_argument("--label-fractions", type=float, nargs="*", default=[0.01, 0.05, 0.10],
                    help="extra label-efficiency runs (100%% is always run); pass nothing to skip")
    ap.add_argument("--no-scratch", action="store_true",
                    help="skip the Transformer + ANN trained without MAE pretraining (ablation)")
    ap.add_argument("--workers", type=int, default=0, help="parallel seeds (default: one per seed, ~3 CPUs each)")
    ap.add_argument("--quick", action="store_true", help="tiny budget, only checks that everything runs")
    ap.add_argument("--verbose", action="store_true", help="print every epoch")
    ap.add_argument("--report-only", action="store_true", help="re-print the report from saved seed_*.pkl")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return

    cfg = Config()
    quick = args.quick
    if quick:
        cfg.epochs, cfg.pretrain_epochs, cfg.patience, cfg.pretrain_patience = 2, 2, 1, 1
    data_path = Path(args.data) if args.data else Path(__file__).resolve().parent / "opd.xlsx"
    out = Path(args.out or ("results_mae_vs_ann_quick" if quick else "results_mae_vs_ann"))
    out.mkdir(parents=True, exist_ok=True)
    fractions = sorted(set(args.label_fractions) | {1.0})
    names = [ANN_NAME, MAE_NAME] + ([] if args.no_scratch else [SCRATCH_NAME])
    unknown = set(args.drop) - set(FEATURES)
    if unknown:
        raise SystemExit(f"--drop: unknown feature(s) {sorted(unknown)}; choose from {FEATURES}")
    set_features([f for f in NUM if f not in args.drop], [f for f in CAT if f not in args.drop])

    saved = []
    if args.report_only:
        for f in sorted(out.glob("seed_*.pkl")):
            try:
                saved.append(pickle.load(open(f, "rb")))
            except Exception as exc:
                print(f"[skip] {f.name}: {exc!r}")
        if not saved:
            raise SystemExit(f"no readable seed_*.pkl in {out}")
        run = saved[0]["run"]
        bad = [r["seed"] for r in saved if r["run"] != run]
        if bad:
            raise SystemExit(f"seed pickles come from different runs (seeds {bad} differ from seed {saved[0]['seed']})")
        cfg, names, fractions, quick = Config(**run["cfg"]), run["names"], run["fractions"], run["quick"]
        cfg.hidden = tuple(cfg.hidden)
        set_features(run["num"], run["cat"])

    t0 = time.time()
    X, y, opo, pid, _ = build_features(read_sheet(data_path))
    tr, va, te = split(y, cfg)
    prep = Preprocessor(cfg.min_category_count).fit(X.iloc[tr])
    print(f"Cohort: all {len(y):,} referrals, transplanted {y.mean():.2%}")
    with open(out / "preprocessor.pkl", "wb") as fh:
        pickle.dump({"preprocessor_state": dict(vars(prep)), "num": NUM, "cat": CAT, "split": (tr, va, te),
                     "config": asdict(cfg)}, fh)
    print(f"Split: train {len(tr):,} / validation {len(va):,} / test {len(te):,}")
    print(f"Features ({len(FEATURES)}, identical for every model): {', '.join(FEATURES)}")
    print(f"ANN input width {prep.transform(X.iloc[tr[:5]])['flat'].shape[1]}   |   Transformer: "
          f"{len(FEATURES)} feature tokens + [CLS], dim {cfg.dim}, depth {cfg.depth}")

    if args.report_only:
        if any(not (np.array_equal(r["val_idx"], va) and np.array_equal(r["test_idx"], te)) for r in saved):
            raise SystemExit("saved predictions do not match the current data / split")
        results = saved
        print(f"Loaded seeds {[r['seed'] for r in results]} from {out}")
    else:
        print(f"Seeds {args.seeds}   label fractions {[f'{f:.0%}' for f in fractions]}   models {names}")
        cpus = os.cpu_count() or 4
        workers = min(len(args.seeds), args.workers or max(1, cpus // 3))
        threads = max(1, (cpus - 1) // workers)
        jobs = [(s, cfg, data_path, fractions, names, threads, args.verbose, str(out), NUM, CAT, quick)
                for s in args.seeds]
        results = []
        if workers == 1:
            results = [run_seed(job) for job in jobs]
        else:
            print(f"Running {len(jobs)} seed(s) on {workers} worker processes x {threads} threads ...")
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(run_seed, job): job[0] for job in jobs}
                for fut in as_completed(futures):
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        print(f"[seed {futures[fut]}] FAILED: {exc!r}", flush=True)
        if not results:
            raise SystemExit("every seed failed")
    results.sort(key=lambda r: r["seed"])

    per_seed, per_opo, runs = evaluate(results, y[va], y[te], opo[te])
    per_seed.to_csv(out / "test_metrics_per_seed.csv", index=False)
    per_opo.to_csv(out / "test_metrics_per_opo.csv", index=False)
    audit = pd.DataFrame([dict(r, Seed=res["seed"]) for res in results for r in res["audit"]])
    audit.to_csv(out / "mae_reconstruction_audit.csv", index=False)
    pd.DataFrame({"PatientID": pid[te], "y_true": y[te], "OPO": opo[te],
                  **{f"{n} | seed {res['seed']}": res["probs"][(n, 1.0)]["test"] for res in results for n in names}}
                 ).to_csv(out / "test_predictions.csv", index=False)
    done = [r["seed"] for r in results]
    (out / "config.json").write_text(json.dumps(
        {**asdict(cfg), "features": FEATURES, "seeds_evaluated": done,
         "seeds_failed": sorted(set(args.seeds) - set(done)) if not args.report_only else [],
         "label_fractions": fractions, "models": names, "quick": quick}, indent=2), encoding="utf-8")

    a = audit.groupby(["Feature", "Metric"], sort=False)[["Masked_n", "MAE_model", "Naive"]].mean()
    print("\nMAE reconstruction of masked test-patient features (features only, no labels; mean over seeds):")
    print(a.round(4).to_string())
    report(per_seed, per_opo, runs, y[te], y[va], opo[te], names, fractions, int(y[tr].sum()), out)
    plot_curves(per_seed, y[te], runs, names, out)
    print(f"Saved to {out.resolve()}   (total {(time.time() - t0) / 60:.1f} min)")
    if quick:
        print("QUICK MODE: diagnostic budget only - do not report these numbers.")


if __name__ == "__main__":
    main()
