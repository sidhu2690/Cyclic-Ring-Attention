"""Standalone, resumable single-experiment training. The caller chooses the model, data and budget."""

import argparse
import json
import math
import os
import random
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .io import atomic, digest, lock, now, read, save, sha, cpu_code


def arguments(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument(
        "--attention", choices=["pair", "mha", "cyclic", "fastcyclic"], default="mha"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument(
        "--steps",
        type=int,
        help="Short trial budget. Without this flag, use the complete protocol.",
    )
    ap.add_argument(
        "--out", type=Path, help="Run folder; the default is inside this experiment."
    )
    return ap


def setup(seed, device, threads):
    if not 0 <= seed < 2**32 or threads < 1:
        raise ValueError("Use a nonnegative 32-bit seed and at least one thread")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available. Use --device cpu.")
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return dev


def schedule(i, n, lr, warmup=100):
    w = min(warmup, max(1, n - 1))
    if i < w:
        return lr * (i + 1) / w
    return lr * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (i - w) / max(1, n - 1 - w)))
    )


@torch.no_grad()
def evaluate(model, batches, expected, classes, recall=False):
    model.eval()
    correct = count = 0
    loss = 0.0
    cm = None if recall else torch.zeros((classes, classes), dtype=torch.long)
    try:
        for x, y in batches:
            z = model(x)
            z = z[:, -1] if recall else z
            p = z.argmax(1)
            correct += int((p == y).sum())
            count += len(y)
            loss += float(F.cross_entropy(z, y, reduction="sum"))
            if cm is not None:
                cm += torch.bincount(
                    (classes * y + p).cpu(), minlength=classes**2
                ).reshape_as(cm)
        if count != expected or not math.isfinite(loss):
            raise ValueError("Incomplete or nonfinite evaluation")
        m = dict(
            count=count, correct=correct, accuracy=correct / count, loss=loss / count
        )
        if cm is not None:
            m.update(
                confusion=cm.tolist(),
                macro_f1=float(
                    (
                        2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
                    ).mean()
                ),
            )
        return m
    finally:
        model.train()


def check_state(m, opt, step):
    if any(
        not torch.isfinite(v).all()
        for v in m.state_dict().values()
        if v.is_floating_point()
    ):
        raise FloatingPointError("Nonfinite model state")
    if len(opt.state) != len(list(m.parameters())) or any(
        int(s["step"]) != step
        or not all(torch.isfinite(s[k]).all() for k in ("exp_avg", "exp_avg_sq"))
        for s in opt.state.values()
    ):
        raise ValueError("Invalid optimizer checkpoint")
    for b in m.modules():
        if hasattr(b, "gate_step") and (
            int(b.gate_step) != step or b.tracker.count != 0
        ):
            raise ValueError("Incomplete FastCyclic gate update")


def train_one(task, job, args, folder, experiment):
    model = task.model
    opt = task.optimizer
    dev = task.device
    total = job["steps"]
    code = cpu_code(experiment)
    sig = dict(
        job=job,
        code=code,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=str(dev),
        threads=args.threads,
        precision="float32",
        hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
    )
    rid = digest(sig)
    folder = Path(args.out or folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    ck = folder / "checkpoint.pt"
    final = folder / "final_weights.pt"
    receipt = folder / "result.json"
    stopping = False

    def stop(*unused):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with lock(folder / "run.lock"):
        info = folder / "run.json"
        if info.exists():
            if read(info)["id"] != rid:
                raise ValueError(
                    "Run folder belongs to a different experiment, source, or device. Choose a new --out."
                )
        elif ck.exists() or final.exists() or receipt.exists():
            raise ValueError("Orphaned checkpoint or result")
        else:
            save(info, dict(id=rid, signature=sig, created=now()))
        if receipt.exists():
            r = read(receipt)
            if r["id"] != rid or sha(final) != r["weights_sha256"]:
                raise ValueError("Finished result or weights mismatch")
            print("Already complete:", folder, flush=True)
            return 0
        step = seen = 0
        history = []
        time_before = 0.0
        start = time.monotonic()
        last_save = start
        saved = 0
        if ck.exists():
            c = torch.load(ck, map_location="cpu", weights_only=True)
            if c["id"] != rid or not 0 < c["step"] <= total:
                raise ValueError("Incompatible checkpoint")
            model.load_state_dict(c["model"])
            opt.load_state_dict(c["optimizer"])
            step = saved = c["step"]
            seen = c["examples"]
            history = c["history"]
            time_before = c["seconds"]
            torch.set_rng_state(c["cpu_rng"])
            if dev.type == "cuda":
                torch.cuda.set_rng_state(c["device_rng"], dev)
            check_state(model, opt, step)
            del c
            if [v["step"] for v in history] != [
                i + 1 for i in range(step) if task.eval_due(i) or i + 1 == total
            ]:
                raise ValueError(
                    "Checkpoint validation history is not aligned to the data cursor"
                )
            if seen != task.seen(step):
                raise ValueError("Checkpoint is not aligned to training data")
        elif (
            final.exists()
            or (folder / "progress.json").exists()
            and read(folder / "progress.json")["saved_step"] > 0
        ):
            raise ValueError(
                "Existing checkpoint is missing; refusing to restart from zero"
            )

        def elapsed():
            return time_before + time.monotonic() - start

        def commit():
            nonlocal saved, last_save
            check_state(model, opt, step)
            p = dict(
                id=rid,
                step=step,
                examples=seen,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(),
                device_rng=torch.cuda.get_rng_state(dev).cpu()
                if dev.type == "cuda"
                else None,
                history=history,
                seconds=elapsed(),
            )
            atomic(ck, lambda f: torch.save(p, f))
            saved = step
            last_save = time.monotonic()

        def progress(state, loss=None):
            p = dict(
                id=rid,
                state=state,
                step=step,
                total=total,
                saved_step=saved,
                examples=seen,
                loss=loss,
                utc=now(),
            )
            save(folder / "progress.json", p)
            with (folder / "training.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(p, allow_nan=False) + "\n")
            if state != "training" or step == 1 or step % 250 == 0:
                print(state, step, "/", total, "loss", loss, flush=True)

        progress("training")
        while step < total:
            if stopping:
                if step > saved:
                    commit()
                progress("paused")
                return 75
            i = step
            model.train()
            opt.zero_grad(set_to_none=True)
            x, y = task.batch(i)
            loss = task.objective(x, y)
            v = float(loss.detach())
            if not math.isfinite(v):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            opt.step()
            model.update_fast_cycle()
            step += 1
            seen += len(x)
            if task.eval_due(i) or step == total:
                history.append(dict(step=step, **task.score("validation")))
            if (
                step == 1
                or step % 250 == 0
                or time.monotonic() - last_save >= 300
                or step == total
            ):
                commit()
            if step in (1, 2, 5, 10) or step % 25 == 0 or step == total:
                progress("training", v)
        if stopping:
            progress("paused")
            return 75
        if seen != task.seen(total):
            raise ValueError("Training example count does not match budget")
        held = (
            {k: history[-1][k] for k in ("count", "correct", "loss", "accuracy")}
            if task.recall
            else task.score("test")
        )
        check_state(model, opt, step)
        atomic(
            final,
            lambda f: torch.save(dict(id=rid, step=step, model=model.state_dict()), f),
        )
        r = dict(
            id=rid,
            job=job,
            steps=step,
            train_examples=seen,
            held_out=held,
            history=history,
            parameters=sum(p.numel() for p in model.parameters()),
            qk_parameters=model.qk_parameter_count(),
            weights_sha256=sha(final),
            seconds=elapsed(),
            finished=now(),
        )
        save(receipt, r)
        ck.unlink(missing_ok=True)
        progress("complete")
        print(json.dumps(held), flush=True)
        return 0
