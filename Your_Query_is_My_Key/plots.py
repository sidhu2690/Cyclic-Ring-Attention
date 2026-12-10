"""Regenerate the figures referenced by results/RESULTS.md from results/*/done/*.json.

PROVENANCE: reconstructed post-hoc (Dec 2026). The original plots.py (which also
emitted the RESULTS.md tables) lived on the author's machine and was never
committed. This file regenerates the three experiment figures + the two multitask
monitor-curve grids from the committed per-run JSONs. RESULTS.md itself is NOT
rewritten by this script (its tables are frozen to the committed data).

Usage: python3 plots.py            (from Your_Query_is_My_Key/, or anywhere)
"""
import glob
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BLUE, ORANGE, GREEN = "#4472c4", "#ed7d31", "#70ad47"
ARMS = ("pair", "cyclic", "fastcyclic")
COLORS = {"pair": BLUE, "cyclic": ORANGE, "fastcyclic": GREEN}


def mean_sd(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def fig_mqar_table():
    byconf = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(RES, "mqar_table", "done", "*.json")):
        j = json.load(open(f))
        import re
        key = (j["S"], j["D"], j["H"], re.sub(r"\d+$", "", j["regime"]))
        byconf[key][j["arm"]].append(j["exact_acc"])
    keys = sorted(byconf, key=lambda k: (k[1], k[2], k[0], k[3]))
    fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(keys) + 3), 4.6))
    xs = range(len(keys))
    for i, arm in enumerate(ARMS):
        offs = -0.26 + 0.26 * i
        ms = [mean_sd(byconf[k][arm])[0] for k in keys]
        ax.bar([x + offs for x in xs], ms, 0.25, color=COLORS[arm], label=arm)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"S{k[0]}\nD{k[1]}H{k[2]}\n{k[3]}" for k in keys], fontsize=7)
    ax.set_ylabel("exact-match accuracy"); ax.set_ylim(0, 1.05)
    ax.axhline(1 / 256, color="grey", ls=":", lw=1)
    ax.text(len(keys) - 0.5, 1 / 256, " chance 1/256", fontsize=7, va="bottom", ha="right", color="grey")
    ax.set_title("Table I -- MQAR across width (mean over seeds {0,1,2})")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def fig_grokking():
    jmap = {}
    for f in glob.glob(os.path.join(RES, "mqar_grokking", "done", "*.json")):
        j = json.load(open(f)); jmap[(j["arm"], j["seed"])] = j
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, arm in enumerate(ARMS):
        # audit M5: a fresh run may never cross 0.9 -> crossing_step is None
        steps = sorted(j["crossing_step"] for (ar, s), j in jmap.items()
                       if ar == arm and j["crossing_step"] is not None)
        if steps:
            ax.scatter([i] * len(steps), steps, color=COLORS[arm], s=42,
                       label=f"{arm} (mean {int(st.mean(steps))}, n={len(steps)})")
        else:
            ax.scatter([i], [0], color=COLORS[arm], s=42, marker="x",
                       label=f"{arm} (no crossing within run)")
    ax.set_xticks(range(3)); ax.set_xticklabels(ARMS)
    ax.set_ylabel("grokking crossing step (acc > 0.9)")
    ax.set_title("Fig 3 -- MQAR grokking-style transition (S4 V64 D64 H4)")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def fig_charlm():
    byrow = defaultdict(list)
    for f in glob.glob(os.path.join(RES, "charlm", "done", "*.json")):
        j = json.load(open(f)); byrow[(j["row"], j["corpus"])].append(j["val_ce"])
    rows = sorted({k[0] for k in byrow})
    tag = {"pair": "pair", "cyclic": "cyc", "fastcyclic": "fast"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for ax, corpus in zip(axes, ["synthetic", "real"]):
        for i, arm in enumerate(ARMS):
            ks = [r for r in rows if tag[arm] in r]
            ms = [mean_sd(byrow[(r, corpus)])[0] for r in ks]
            xs = [rows.index(r) + 0.26 * (i - 1) for r in ks]
            ax.bar(xs, ms, 0.25, color=COLORS[arm], label=arm)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(rows, fontsize=8)
        ax.set_title(f"Table II -- charLM ({corpus} corpus): val CE")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_multitask(kind):
    pref = {"agnews": "multitask_agnews", "cifar10": "multitask_cifar10"}[kind]
    acc = defaultdict(list)
    mon = defaultdict(list)
    for f in glob.glob(os.path.join(RES, pref, "done", "*.json")):
        j = json.load(open(f))
        acc[(j["layers"], j["arm"])].append(j["final_test"]["accuracy"])
        mon[(j["layers"], j["arm"])].append(j["final_monitor"]["accuracy"])
    layers = sorted({k[0] for k in acc})
    fig, axes = plt.subplots(1, len(layers), figsize=(5.2 * len(layers), 4.0))
    if len(layers) == 1:
        axes = [axes]
    for ax, L in zip(axes, layers):
        for i, arm in enumerate(ARMS):
            m, sd = mean_sd(acc[(L, arm)])
            ax.bar(i, m, 0.5, yerr=sd, capsize=4, color=COLORS[arm], label=arm)
        ax.set_xticks(range(3)); ax.set_xticklabels(ARMS, fontsize=8)
        ax.set_title(f"{kind}: test accuracy, L={L}")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="regenerate figures even if the committed PNG already exists "
                         "(default: keep committed originals -- provenance)")
    args = ap.parse_args()
    targets = [
        (fig_mqar_table, ["mqar_table", "plots", "mqar_table_bars.png"]),
        (fig_grokking, ["mqar_grokking", "plots", "grokking.png"]),
        (fig_charlm, ["charlm", "plots", "charlm_curves.png"]),
        (lambda: fig_multitask("agnews"), ["multitask_agnews", "plots", "monitor_curves.png"]),
        (lambda: fig_multitask("cifar10"), ["multitask_cifar10", "plots", "monitor_curves.png"]),
    ]
    for fn, rel in targets:
        path = os.path.join(RES, *rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and not args.force:
            print(f"[keep] {os.path.relpath(path, HERE)} already exists (original committed plot; --force to regenerate)")
            continue
        fn().savefig(path, dpi=150)
        print(f"[new ] {os.path.relpath(path, HERE)}")
    print("done")


if __name__ == "__main__":
    main()
