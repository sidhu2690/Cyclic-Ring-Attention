"""Write the GPT, MQAR and classification tables from full runs in this project."""

import argparse
import csv
import io
import math
import statistics
from pathlib import Path
from common.io import ROOT, atomic, cpu_code, digest, gpt_code, read, sha

ARMS = ("mha", "cyclic", "fastcyclic")
DATASETS = ("mnist", "fashionmnist", "cifar10", "agnews", "uci_har")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cpu_result(directory, experiment, expected, examples, test_count, classes=None):
    result = directory / "result.json"
    if not result.exists():
        return None
    r = read(result)
    run = read(directory / "run.json")
    sig = run["signature"]
    require(
        r["id"] == run["id"] == digest(sig)
        and sig["code"] == cpu_code(experiment)
        and sig["device"] == "cpu",
        f"Wrong run or source in {directory}",
    )
    require(
        sig["job"] == r["job"] == expected
        and r["steps"] == expected["steps"]
        and r["train_examples"] == examples,
        f"Wrong protocol or budget in {directory}",
    )
    m = r["held_out"]
    n, k = m["count"], m["correct"]
    require(
        type(n) is int
        and type(k) is int
        and n == test_count
        and 0 <= k <= n
        and math.isclose(m["accuracy"], k / n, abs_tol=1e-12)
        and math.isfinite(m["loss"])
        and m["loss"] >= 0,
        f"Invalid held-out metrics in {directory}",
    )
    if classes is not None:
        cm = m["confusion"]
        require(
            len(cm) == classes
            and all(
                len(row) == classes and all(type(x) is int and x >= 0 for x in row)
                for row in cm
            ),
            f"Invalid confusion matrix in {directory}",
        )
        diag = sum(cm[i][i] for i in range(classes))
        f1 = (
            sum(
                2 * cm[i][i] / max(1, sum(cm[i]) + sum(row[i] for row in cm))
                for i in range(classes)
            )
            / classes
        )
        require(
            sum(map(sum, cm)) == n
            and diag == k
            and math.isclose(m["macro_f1"], f1, abs_tol=1e-12),
            f"Inconsistent classification metrics in {directory}",
        )
    require(
        sha(directory / "final_weights.pt") == r["weights_sha256"],
        f"Final weights do not match in {directory}",
    )
    return 100 * k / n


def summarize(values):
    return [
        len(values),
        statistics.mean(values) if len(values) == 5 else "",
        statistics.stdev(values) if len(values) == 5 else "",
    ]


def cpu_tables(root):
    g = read(root / "maqr/config.json")
    header = [
        col
        for arm in ARMS
        for col in (arm + "_seeds", arm + "_mean_pct", arm + "_sample_sd_pp")
    ]
    recall = [["pairs", "width", "heads", "regime", *header]]
    real = [["dataset", "fit", "validation", "test", "epochs", *header]]
    for pairs, width, heads, regime in g["rows"]:
        n, lr = g["regimes"][regime]
        name = f"s{pairs:02d}-d{width:03d}-h{heads:02d}-{regime.lower()}"
        row = [pairs, width, heads, regime]
        for arm in ARMS:
            scores = []
            for seed in range(5):
                j = dict(
                    task="mqar",
                    pairs=pairs,
                    width=width,
                    heads=heads,
                    regime=regime,
                    seed=seed,
                    arm=arm,
                    steps=n,
                    lr=lr,
                    batch=g["batch_size"],
                    data_id=digest(
                        {"generator": "Table I", "paper": g["upstream_commit"]}
                    ),
                    full_protocol=True,
                )
                v = cpu_result(
                    root / "maqr/runs" / name / arm / f"seed-{seed:02d}",
                    "maqr",
                    j,
                    n * g["batch_size"],
                    g["eval_examples"],
                )
                if v is not None:
                    scores.append(v)
            row.extend(summarize(scores))
        recall.append(row)
    for experiment in DATASETS:
        c = read(root / experiment / "config.json")
        e = c["expected"]
        n = e["counts"]
        name = e["dataset"]
        epochs = c["epochs"]
        steps = epochs * math.ceil(n["fit"] / c["batch"])
        row = [name, n["fit"], n["val"], n["test"], epochs]
        for arm in ARMS:
            scores = []
            for seed in range(5):
                j = dict(
                    task=name,
                    arm=arm,
                    seed=seed,
                    epochs=epochs,
                    steps=steps,
                    batch=c["batch"],
                    data_id=digest(e),
                    protocol=c["version"],
                    full_protocol=True,
                )
                v = cpu_result(
                    root / experiment / "runs" / arm / f"seed-{seed:02d}",
                    experiment,
                    j,
                    epochs * n["fit"],
                    n["test"],
                    c["classes"],
                )
                if v is not None:
                    scores.append(v)
            row.extend(summarize(scores))
        real.append(row)
    return recall, real


def gpt_row(root, size, arm):
    c = read(root / "gpt" / size / "config.json")
    sp = read(root / "gpt/minipile.json")["splits"]
    d = c["width"]
    l = c["layers"]
    m = int(arm == "mha")
    count = (
        (c["vocab"] + c["context"]) * d + 2 * d + l * ((11 + m) * d * d + (12 + m) * d)
    )
    qk = (1 + m) * l * d * (d + 1)
    eff = c["context"] * c["effective_sequences"]
    total = (sp["train"]["full_tokens"] - 1) // eff
    directory = root / "gpt" / size / "runs" / arm / f"seed-{c['seed']}"
    row = [size, arm, c["seed"], count, qk, total]
    if not (directory / "complete.json").exists():
        return [*row, "incomplete", "", ""]
    r = read(directory / "complete.json")
    run = read(directory / "run.json")
    s = run["signature"]
    did = digest(
        {
            "tokenizer": "gpt2",
            "vocab": 50257,
            "splits": {k: (v["full_tokens"], v["full_sha256"]) for k, v in sp.items()},
        }
    )
    require(
        r["id"] == run["id"] == digest(s)
        and r["code"] == s["code"] == gpt_code(size, arm)
        and r["data_id"] == s["data_id"] == did
        and s["model"] == c
        and r["arm"] == s["arm"] == arm
        and r["size"] == size
        and s["full_protocol"] is True
        and r["full_protocol"] is True
        and s["eval_tokens"] is None
        and s["complete_budget"]
        == s["total_steps"]
        == r["total_steps"]
        == r["training_clock"]["steps"]
        == total
        and run["n_params"] == count
        and run["qk_params_including_bias"] == qk,
        f"Invalid full GPT run in {directory}",
    )
    require(
        sha(directory / "final.pt") == r["weights_sha256"],
        f"Final weights do not match in {directory}",
    )
    metrics = []
    for split in ("validation", "test"):
        v = r["metrics"][split]
        nats = v["nats_per_token"]
        pp = v["perplexity"]
        require(
            v["split"] == split
            and v["tokens_scored"] == sp[split]["full_tokens"] - 1
            and math.isfinite(nats)
            and nats >= 0
            and math.isfinite(pp)
            and pp >= 1
            and math.isclose(math.log(pp), nats, abs_tol=1e-9),
            f"Invalid GPT {split} metrics in {directory}",
        )
        metrics.append(pp)
    return [*row, "complete", *metrics]


def build(out):
    recall, real = cpu_tables(ROOT)
    gpt = [
        [
            "size",
            "attention",
            "seed",
            "parameters",
            "qk_parameters_including_bias",
            "budget_steps",
            "status",
            "validation_perplexity",
            "test_perplexity",
        ],
        *[gpt_row(ROOT, size, arm) for size in ("355m", "124m") for arm in ARMS[:2]],
    ]
    for name, rows in [("gpt", gpt), ("mqar", recall), ("realworld", real)]:
        buf = io.StringIO(newline="")
        csv.writer(buf).writerows(rows)
        atomic(out / (name + ".csv"), lambda f: f.write(buf.getvalue().encode("utf-8")))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "tables")
    a = p.parse_args()
    print(build(a.out))
