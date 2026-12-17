"""Эксперименты на Census Income. Запуск: python experiments.py."""
import json
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tree import DecisionTree, CRITERIA, make_encoder
from data import load_data, BASE

OUT = BASE / "results"
LABELS = {"information_gain": "Information gain", "gain_ratio": "Gain ratio", "gini": "Gini index"}
SHARES = [0.6, 0.7, 0.8, 0.9]
DEPTH, LEAF, SEED = 4, 100, 42


def draw_tree(tree, names, criterion):
    nodes, edges = [], []
    leaf_counter = [0]
    def visit(node, depth):
        if node.feature < 0:
            x = leaf_counter[0]
            leaf_counter[0] += 1
        else:
            lx = visit(node.left, depth + 1)
            rx = visit(node.right, depth + 1)
            x = (lx + rx) / 2
            edges.extend([((x, depth), (lx, depth+1), "<="),
                          ((x, depth), (rx, depth+1), ">")])
        if node.feature < 0:
            label = f"Класс {int(node.positives * 2 > node.n)}\nn={node.n}"
        else:
            name = textwrap.fill(str(names[node.feature]), 19, break_long_words=True)
            label = f"{name}\n≤ {node.threshold:.8g}\nn={node.n}"
        nodes.append((x, depth, label, node.feature < 0))
        return x
    visit(tree.root, 0)
    leaves = leaf_counter[0]
    fig, ax = plt.subplots(figsize=(max(12, leaves * 1.65), 9))
    for (x, y), (xx, yy), sign in edges:
        ax.plot([x, xx], [-y, -yy], color="#778899", linewidth=1.1, zorder=1)
        ax.text(x*.42+xx*.58, -(y*.42+yy*.58), sign, fontsize=8,
                color="#46596b", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=2)
    for x, depth, label, leaf in nodes:
        ax.text(x, -depth, label, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", fc="#e1f1e5" if leaf else "#e6eef7",
                          ec="#53718b", lw=0.8), zorder=3)
    ax.set_xlim(-0.7, max(leaves-1, 0)+0.7)
    ax.set_ylim(-DEPTH-0.55, 0.6)
    ax.set_title(LABELS[criterion] + " — все данные", fontsize=15, pad=12)
    ax.axis("off")
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"tree_{criterion}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    full_enc = make_encoder(X)
    full = full_enc.fit_transform(X).astype("float32")
    names = full_enc.get_feature_names_out()
    for criterion in CRITERIA:
        print("Полное дерево:", criterion, flush=True)
        tree = DecisionTree(criterion, DEPTH, LEAF).fit(full, y)
        draw_tree(tree, names, criterion)
    del full
    rows = []
    for share in SHARES:
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=share,
                                                stratify=y, random_state=SEED)
        enc = make_encoder(Xtr)
        tr = enc.fit_transform(Xtr).astype("float32")
        te = enc.transform(Xte).astype("float32")
        for criterion in CRITERIA:
            print("Разбиение:", share, criterion, flush=True)
            tree = DecisionTree(criterion, DEPTH, LEAF).fit(tr, ytr)
            pred = tree.predict(te)
            rows.append(dict(train_share=share, criterion=criterion, n_train=len(ytr),
                             n_test=len(yte), accuracy=accuracy_score(yte, pred),
                             precision=precision_score(yte, pred, zero_division=0),
                             recall=recall_score(yte, pred, zero_division=0),
                             f1=f1_score(yte, pred, zero_division=0)))
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(dict(n=len(y), positives=int(y.sum()),
        depth=DEPTH, min_leaf=LEAF, seed=SEED, metrics=rows), ensure_ascii=False, indent=2), encoding="utf8")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, metric in zip(axes.flat, ["accuracy", "precision", "recall", "f1"]):
        for criterion in CRITERIA:
            subset = [r for r in rows if r["criterion"] == criterion]
            ax.plot([r["train_share"]*100 for r in subset], [r[metric] for r in subset],
                    marker="o", label=LABELS[criterion])
        ax.set(title=metric.upper(), xlabel="Доля обучения, %", ylabel="Значение")
        ax.set_xticks([s*100 for s in SHARES])
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "metrics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
