"""Dependency-tree GCN for Task A, same 5 folds as experiment.py (ADGCN-style, Lou et al. 2021).

    python -m archive.gcn           # 5-fold CV -> test playground/cv_folds_gcn.csv
    python -m archive.gcn --rho 0.5 # attention pooling, LR-guided at mixing rate rho (0 = purely learned)
    python -m archive.gcn --test    # train on all train, score Task A test ONCE

Per tweet: words -> embedding (trained from scratch) -> BiLSTM -> 2 GCN layers over the Stanza
dependency tree (undirected + self loops). Edge weight = 1 + |polarity(head) - polarity(dep)|, so
sentiment-contrasting edges pass more signal. Masked mean pooling -> linear classifier.

--rho: attention pooling instead of the mean. alpha = (1-rho) * softmax(learned score) + rho * softmax(LR prior).
LR prior of a word = its unigram coefficient in Set C's logistic regression, refit on each TRAINING fold
("?" and emoji nodes get the cue_question / cue_emoji coefficients), divided by the coefficients' std.
rho = 0: learned only; rho = 1: attention fixed by the LR.
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split

from archive.experiment import EMOJI, FOLDS, OUT, SEED, load, pipeline, polarity

# ponytail: one seed, embeddings from scratch; add GloVe/seeds if it matters.
EMB, HID, BATCH, LR, MAX_NODES, MIN_FREQ = 100, 128, 32, 1e-3, 80, 2
MAX_EPOCHS, PATIENCE, MIN_DELTA = 100, 5, 0.005  # stop after 5 epochs without +0.005 PR-AUC
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def to_graph(g):
    """Merge a tweet's sentences into one graph: (words, weighted edges) with global node ids."""
    words, edges = [], []
    for s in g["dependency_graph"].values():
        off = len(words)
        ids = sorted(s["nodes"], key=int)
        words += [s["nodes"][i] for i in ids]
        for head, _, dep in s["edges"]:
            w = 1 + abs(polarity(s["nodes"][str(head)]) - polarity(s["nodes"][str(dep)])) / 4  # VADER range ±4
            edges.append((off + head - 1, off + dep - 1, w))
    return words[:MAX_NODES], [(a, b, w) for a, b, w in edges if a < MAX_NODES and b < MAX_NODES]


def lr_prior(X, y, tr):
    """word -> standardized Set C coefficient, from an LR fit on the training indices only."""
    est = pipeline([c for c in X.columns if c != "tweet"]).fit(X.iloc[tr], y[tr])
    coef = pd.Series(est.named_steps["clf"].coef_[0], index=est.named_steps["feat"].get_feature_names_out())
    words = coef[coef.index.str.startswith("tfidf__") & ~coef.index.str.contains(" ")]
    prior = {k[len("tfidf__"):]: v for k, v in words.items()}
    # ponytail: count features are scaled to max 1, so this is the 0->max effect, not per token.
    prior["?"], prior["<emoji>"] = coef["eng__cue_question"], coef["eng__cue_emoji"]
    sd = words.std()
    return {k: v / sd for k, v in prior.items()}


def word_prior(w, prior):
    return prior.get("<emoji>", 0.0) if EMOJI.search(w) else prior.get(w.lower(), 0.0)


def batch(graphs, idx, vocab, prior=None):
    n = max(len(graphs[i][0]) for i in idx)
    ids = torch.zeros(len(idx), n, dtype=torch.long)
    adj = torch.zeros(len(idx), n, n)
    for k, i in enumerate(idx):
        words, edges = graphs[i]
        ids[k, :len(words)] = torch.tensor([vocab.get(w.lower(), 1) for w in words])
        adj[k, range(len(words)), range(len(words))] = 1.0
        for a, b, w in edges:
            adj[k, a, b] = adj[k, b, a] = w
    d = adj.sum(-1).clamp(min=1).rsqrt()
    adj = d.unsqueeze(-1) * adj * d.unsqueeze(-2)  # D^-1/2 (A+I) D^-1/2
    pri = torch.zeros(len(idx), n)
    if prior is not None:
        for k, i in enumerate(idx):
            pri[k, :len(graphs[i][0])] = torch.tensor([word_prior(w, prior) for w in graphs[i][0]])
    return ids.to(DEV), adj.to(DEV), (ids > 0).float().to(DEV), pri.to(DEV)


class GCN(nn.Module):
    def __init__(self, vocab_size, rho=None):
        super().__init__()
        self.rho = rho  # None: mean pooling
        self.emb = nn.Embedding(vocab_size, EMB, padding_idx=0)
        self.lstm = nn.LSTM(EMB, HID // 2, batch_first=True, bidirectional=True)
        self.g1, self.g2 = nn.Linear(HID, HID), nn.Linear(HID, HID)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(HID, 2)
        self.att = nn.Linear(HID, 1)  # created last so the mean-pooling GCN keeps its old initialisation

    def forward(self, ids, adj, mask, prior):
        h, _ = self.lstm(self.drop(self.emb(ids)))
        h = torch.relu(self.g1(adj @ h))
        h = torch.relu(self.g2(adj @ self.drop(h)))
        if self.rho is None:
            alpha = mask / mask.sum(1, keepdim=True).clamp(min=1)
        else:
            pad = (1 - mask) * -1e9
            alpha = (1 - self.rho) * (self.att(h).squeeze(-1) + pad).softmax(-1) + self.rho * (prior + pad).softmax(-1)
        self.alpha = alpha  # kept for interpretation
        return self.out(self.drop((alpha.unsqueeze(-1) * h).sum(1)))


def train_predict(graphs, y, tr, te, rho=None, prior=None):
    torch.manual_seed(SEED)
    counts = Counter(w.lower() for i in tr for w in graphs[i][0])  # vocab from the training fold only
    vocab = {w: k + 2 for k, w in enumerate(w for w, c in counts.items() if c >= MIN_FREQ)}  # 0 pad, 1 unk
    model = GCN(len(vocab) + 2, rho).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    w = torch.tensor(len(tr) / (2 * np.bincount(y[tr])), dtype=torch.float, device=DEV)  # balanced
    loss_fn = nn.CrossEntropyLoss(weight=w)
    rng = np.random.default_rng(SEED)
    # Early stopping on a stratified 10% slice of the TRAINING fold (never the CV validation fold).
    fit, es = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED)
    predict = lambda idx: np.concatenate([model(*batch(graphs, idx[i:i + 128], vocab, prior)).softmax(-1)[:, 1]
                                          .cpu().numpy() for i in range(0, len(idx), 128)])
    best, best_epoch, state = -1.0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for b in np.array_split(rng.permutation(fit), max(len(fit) // BATCH, 1)):
            loss = loss_fn(model(*batch(graphs, b, vocab, prior)), torch.tensor(y[b], device=DEV))
            loss.backward(); opt.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad():
            ap = average_precision_score(y[es], predict(es))
        if ap > best + MIN_DELTA:
            best, best_epoch = ap, epoch
            state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(state)  # weights from the best early-stopping epoch
    model.eval()
    with torch.no_grad():
        p, top = [], []
        for i in range(0, len(te), 128):  # probabilities + 3 most-attended words per tweet
            b = te[i:i + 128]
            p.append(model(*batch(graphs, b, vocab, prior)).softmax(-1)[:, 1].cpu().numpy())
            for k, j in enumerate(b):
                a = model.alpha[k, :len(graphs[j][0])].cpu().numpy()
                top.append(" | ".join(graphs[j][0][t] for t in a.argsort()[::-1][:3]))
        return np.concatenate(p), best_epoch, top


def score(y, p):
    return {"f1": f1_score(y, p > 0.5), "pr_auc": average_precision_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--rho", type=float, help="attention pooling; LR-prior mixing rate in [0, 1]")
    args = ap.parse_args()
    rho = args.rho
    OUT.mkdir(exist_ok=True)
    X, y, raw = load("train.En")
    graphs = [to_graph(g) for g in raw]
    name = "GCN: BiLSTM + dependency GCN" + ("" if rho is None else f" + attention rho={rho:g}")
    tag = "gcn" if rho is None else f"gcn_rho{rho:g}"
    prior = lambda tr: None if not rho else lr_prior(X, y, tr)  # rho=0 never uses the prior
    if args.test:
        _, yt, raw_t = load("task_A_En_test")
        allg = graphs + [to_graph(g) for g in raw_t]
        yy = np.concatenate([y, yt])
        p, ep, _ = train_predict(allg, yy, np.arange(len(y)), np.arange(len(y), len(yy)), rho,
                                 prior(np.arange(len(y))))
        s = score(yt, p)
        pd.DataFrame([{"method": name, "epochs": ep, **s}]).round(3).to_csv(OUT / f"test_scores_{tag}.csv", index=False)
        pd.DataFrame({"prob": p}).to_csv(OUT / f"test_probs_{tag}.csv", index_label="Id")
        print("Task A test:", s)
        return
    rows, oof, top = [], np.zeros(len(y)), np.empty(len(y), dtype=object)  # out-of-fold, for error analysis
    for k, (tr, va) in enumerate(FOLDS.split(X, y)):  # identical folds to experiment.py
        p, ep, top[va] = train_predict(graphs, y, tr, va, rho, prior(tr))
        oof[va] = p
        rows.append({"method": name, "fold": k, "epochs": ep, **score(y[va], p)})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"cv_folds_{tag}.csv", index=False)
    pd.DataFrame({"prob": oof, "top_attention": top}).to_csv(OUT / f"oof_{tag}.csv", index_label="Id")
    print(df[["f1", "pr_auc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
