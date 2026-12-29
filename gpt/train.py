"""Native GPT training, checkpoint recovery and final held-out evaluation."""

import argparse, contextlib, datetime, gc, json, math, os, signal, tempfile, time, zipfile
from pathlib import Path
import torch
from .model import GPT, counts, loss_of
from .data import Corpus, windows
from common.io import (
    read,
    save as atomic_json,
    digest as digest_json,
    syncdir,
    sha as sha_file,
    lock,
    gpt_code as code_hash,
)


HERE = Path(__file__).resolve().parent
STOP = False


class Paused(Exception):
    pass


class Conflict(Exception):
    pass


def req(*_):
    global STOP
    STOP = True


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_pt(p, obj, rotate=False):
    p = Path(p)
    fd, tmp = tempfile.mkstemp(
        dir=p.parent, prefix="." + p.name + ".", suffix=".partial"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        if rotate and p.exists():
            os.replace(p, p.parent / "previous.pt")
            syncdir(p.parent)
        os.replace(tmp, p)
        syncdir(p.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_pt(p):
    return torch.load(p, map_location="cpu", mmap=True, weights_only=True)


def lr_at(step, total, c):
    warm = min(c["warmup"], max(1, total // 2))
    eta = c["lr"]
    minimum = c["min_lr"]
    if step < warm:
        return eta * (step + 1) / warm
    frac = min(1.0, (step - warm) / max(1, total - warm - 1))
    return minimum + (eta - minimum) * (0.5 + 0.5 * math.cos(math.pi * frac))


def optim(m, c, device):
    two = [p for p in m.parameters() if p.ndim >= 2]
    one = [p for p in m.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": two, "weight_decay": c["decay"]},
            {"params": one, "weight_decay": 0.0},
        ],
        lr=c["lr"],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True if device.type == "cuda" else False,
        foreach=False,
    )


def amp(dev):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
        else contextlib.nullcontext()
    )


def step_once(m, opt, store, c, arm, step, total, mb, dev, stopping=lambda: False):
    m.train()
    T = c["context"]
    eff = c["effective_sequences"]
    assert eff % mb == 0
    acc = eff // mb
    opt.zero_grad(set_to_none=True)
    sv = torch.zeros((), device=dev)
    lr = lr_at(step, total, c)
    for g in opt.param_groups:
        g["lr"] = lr
    for j in range(acc):
        if stopping():
            opt.zero_grad(set_to_none=True)
            raise Paused()
        x, y = store.batch("train", (step * eff + j * mb) * T, mb, T, dev)
        with amp(dev):
            loss = loss_of(m, x, y)
        (loss / acc).backward()
        sv += loss.detach()
    if stopping():
        opt.zero_grad(set_to_none=True)
        raise Paused()
    v = (sv / acc).item()
    if not math.isfinite(v):
        raise FloatingPointError("nonfinite training loss")
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return {"train_nats": v, "lr": lr, "unclipped_gradient_norm": float(gn)}


def checkpoint(m, opt, folder, rid, step, dev, clocks=None):
    save_pt(
        folder / "latest.pt",
        dict(
            format=1,
            id=rid,
            step=step,
            clocks=clocks,
            model=m.state_dict(),
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(dev).cpu()
            if dev.type == "cuda"
            else None,
        ),
        rotate=True,
    )


def restore(m, opt, folder, rid, dev, total, clocks=None):
    for name in ("latest.pt", "previous.pt"):
        p = folder / name
        if not p.exists():
            continue
        try:
            s = load_pt(p)
        except (RuntimeError, EOFError, ValueError, OSError, zipfile.BadZipFile) as e:
            # Never rotate a damaged latest onto the last good backup. Preserve it for diagnosis.
            if name == "latest.pt" and (folder / "previous.pt").is_file():
                os.replace(p, folder / ("corrupt-" + str(time.time_ns()) + ".pt"))
                print(
                    "Using prior checkpoint after unreadable latest:",
                    type(e).__name__,
                    flush=True,
                )
                continue
            raise
        if s.get("format") != 1 or s.get("id") != rid or not 0 <= s["step"] <= total:
            raise Conflict("Checkpoint does not match exact experiment; no overwrite.")
        if clocks is not None:
            if not s.get("clocks") or s["clocks"]["steps"] != s["step"]:
                raise Conflict("Checkpoint missing training clock")
            clocks.update(s["clocks"])
        m.load_state_dict(s["model"], strict=True)
        opt.load_state_dict(s["optimizer"])
        if s["step"] and (
            len(opt.state) != sum(len(g["params"]) for g in opt.param_groups)
            or not all(int(o["step"]) == s["step"] for o in opt.state.values())
        ):
            raise Conflict("AdamW counters do not match the restored data cursor")
        torch.set_rng_state(s["cpu_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"], dev)
        return s["step"]
    if (
        any((folder / "history").glob("*.json"))
        or (folder / "first-update.json").exists()
    ):
        raise Conflict("Missing resumable checkpoints in existing run")
    return 0


@torch.no_grad()
def evaluate(
    m, store, s, c, mb, dev, limit=None, progress=None, key=None, stopping=lambda: False
):
    old = m.training
    m.eval()
    n = len(store.x[s])
    target = min(n - 1, limit) if limit is not None else n - 1
    cursor = 0
    loss_sum = 0.0
    lastwrite = 0
    if progress is not None and progress.exists():
        r = read(progress)
        if r["key"] != key or r["split"] != s or r["target"] != target:
            raise Conflict("Evaluation cursor/model/data mismatch")
        cursor, loss_sum = r["tokens"], r["nll_sum"]
        if not 0 <= cursor <= target or not math.isfinite(loss_sum):
            raise ValueError("Invalid evaluation progress")

    def save():
        if progress is not None:
            atomic_json(
                progress,
                dict(key=key, split=s, target=target, tokens=cursor, nll_sum=loss_sum),
            )

    try:
        for start, b, t in windows(n, c["context"], mb, limit):
            if start + b * t <= cursor:
                continue
            if start != cursor:
                raise ValueError("Evaluation cursor is not aligned")
            if stopping():
                save()
                raise Paused()
            x, y = store.batch(s, start, b, t, dev)
            with amp(dev):
                sv = loss_of(m, x, y, "sum").item()
            if not math.isfinite(sv):
                raise FloatingPointError("nonfinite evaluation")
            loss_sum += sv
            cursor += b * t
            if progress is not None and cursor - lastwrite >= 262144:
                save()
                lastwrite = cursor
        if cursor != target or cursor <= 0:
            raise ValueError("Incomplete or empty evaluation")
        save()
        v = loss_sum / cursor
        return dict(
            split=s,
            tokens_scored=cursor,
            nats_per_token=v,
            bits_per_token=v / math.log(2),
            perplexity=math.exp(v),
        )
    finally:
        m.train(old)


def signature(c, arm, mb, manifest, dev, steps=None, eval_tokens=None):
    total = (manifest["splits"]["train"]["tokens"] - 1) // (
        c["context"] * c["effective_sequences"]
    )
    if total <= 0:
        raise ValueError("training split too short for a production step")
    return dict(
        format=1,
        model=c,
        arm=arm,
        micro_batch=mb,
        total_steps=total if steps is None else steps,
        complete_budget=total,
        eval_tokens=eval_tokens,
        full_protocol=(steps is None or steps == total) and eval_tokens is None,
        code=code_hash(c["name"], arm),
        data_id=manifest["id"],
        torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
        precision="bf16 autocast, fp32 parameters and optimizer"
        if dev.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
        else "float32",
        hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        cpu_threads=torch.get_num_threads(),
    )


def fit(args, dev, c, md, attention):
    gpu = dev.type == "cuda"
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "history").mkdir(exist_ok=True)
    store = Corpus(md)
    mb = args.micro_batch
    if mb <= 0 or c["effective_sequences"] % mb:
        raise ValueError("invalid microbatch")
    if gpu and not torch.cuda.is_bf16_supported(including_emulation=False):
        print("Native BF16 is unavailable. This run uses float32.", flush=True)
    torch.manual_seed(c["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    expected_attention = "mha" if attention.__name__ == "PairAttention" else "cyclic"
    if expected_attention != args.arm:
        raise ValueError("Attention class does not match the requested GPT arm")
    sig = signature(c, args.arm, mb, md, dev, args.steps, args.eval_tokens)
    rid = digest_json(sig)
    total = sig["total_steps"]
    fp = root / "run.json"
    if fp.exists() and read(fp)["id"] != rid:
        raise Conflict("Different configuration/software/data at this path")
    if not fp.exists():
        if (
            any(root.glob("*.pt"))
            or any((root / "history").glob("*.json"))
            or (root / "complete.json").exists()
        ):
            raise Conflict("Run identity is missing; refusing to overwrite prior work")
        atomic_json(
            fp,
            dict(
                id=rid,
                signature=sig,
                created=utc(),
                n_params=counts(c, args.arm)[0],
                qk_params_including_bias=counts(c, args.arm)[1],
                train_tokens_consumed=total * c["context"] * c["effective_sequences"],
                unscored_train_tail=md["splits"]["train"]["tokens"]
                - 1
                - total * c["context"] * c["effective_sequences"],
            ),
        )
    if (root / "complete.json").exists():
        finished = read(root / "complete.json")
        if (
            finished["id"] != rid
            or sha_file(root / "final.pt") != finished["weights_sha256"]
        ):
            raise Conflict("foreign completion record")
        return 0
    m = GPT(c, attention, device=dev, seed=c["seed"])
    final = root / "final.pt"
    if final.exists():
        w = load_pt(final)
        if w["id"] != rid or w["step"] != total:
            raise Conflict("Wrong final weights")
        m.load_state_dict(w["model"])
        clocks = w["clocks"]
        if clocks["steps"] != total or not clocks["successful_update_seconds"] > 0:
            raise Conflict("Invalid final training clock")
        del w
    else:
        clocks = dict(steps=0, successful_update_seconds=0.0, peak_update_bytes=0)
        opt = optim(m, c, dev)
        step = restore(m, opt, root, rid, dev, total, clocks)
        loaded_step = step
        atomic_json(
            root / "resume.json",
            dict(
                id=rid,
                loaded_step=step,
                next_target_offset=step * c["context"] * c["effective_sequences"],
                pid=os.getpid(),
                utc=utc(),
            ),
        )
        last_saved = step if (root / "latest.pt").exists() else -1
        try:
            while step < total:
                if gpu:
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.monotonic()
                vals = step_once(
                    m, opt, store, c, args.arm, step, total, mb, dev, lambda: STOP
                )
                if gpu:
                    torch.cuda.synchronize(dev)
                duration = time.monotonic() - t0
                step += 1
                if step == loaded_step + 1:
                    atomic_json(
                        root / "first-update.json",
                        dict(
                            id=rid,
                            loaded_step=loaded_step,
                            step=step,
                            first_target_offset=loaded_step
                            * c["context"]
                            * c["effective_sequences"],
                            train_nats=vals["train_nats"],
                            utc=utc(),
                            pid=os.getpid(),
                        ),
                    )
                clocks["steps"] = step
                clocks["successful_update_seconds"] += duration
                clocks["peak_update_bytes"] = max(
                    clocks["peak_update_bytes"],
                    torch.cuda.max_memory_allocated(dev) if gpu else 0,
                )
                vals["synchronized_update_seconds"] = duration
                vals["cumulative_successful_update_seconds"] = clocks[
                    "successful_update_seconds"
                ]
                if step == 1 or step % 25 == 0 or step == total:
                    rec = dict(
                        step=step,
                        train_tokens=step * c["context"] * c["effective_sequences"],
                        utc=utc(),
                        **vals,
                    )
                    if step == 1 or step % 250 == 0 or step == total:
                        rec["monitor_validation_prefix"] = evaluate(
                            m,
                            store,
                            "validation",
                            c,
                            mb,
                            dev,
                            limit=min(65536, args.eval_tokens or 65536),
                            stopping=lambda: STOP,
                        )
                    atomic_json(root / "history" / f"{step:08}.json", rec)
                    print(json.dumps(rec), flush=True)
                if step == 1 or step % 125 == 0 or step == total:
                    checkpoint(m, opt, root, rid, step, dev, clocks)
                    last_saved = step
            save_pt(
                final,
                dict(
                    id=rid,
                    config=c,
                    arm=args.arm,
                    step=step,
                    clocks=clocks,
                    model=m.state_dict(),
                ),
            )
        except Paused:
            if step != last_saved:
                checkpoint(m, opt, root, rid, step, dev, clocks)
            return 75
        del opt
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
    weights_sha = sha_file(final)
    key = digest_json([rid, weights_sha])
    metrics = {}
    try:
        for split in ["validation", "test"]:
            metrics[split] = evaluate(
                m,
                store,
                split,
                c,
                mb,
                dev,
                limit=args.eval_tokens,
                progress=root / (split + "-cursor.json"),
                key=key,
                stopping=lambda: STOP,
            )
    except Paused:
        return 75
    atomic_json(
        root / "complete.json",
        dict(
            id=rid,
            weights_sha256=weights_sha,
            code=sig["code"],
            data_id=md["id"],
            arm=args.arm,
            size=c["name"],
            total_steps=total,
            full_protocol=sig["full_protocol"],
            training_clock=clocks,
            tokens_per_successful_update_second=total
            * c["context"]
            * c["effective_sequences"]
            / clocks["successful_update_seconds"],
            metrics=metrics,
            utc=utc(),
        ),
    )
    return 0


def run(size, arm, attention, argv=None):
    from .data import scan

    global STOP
    STOP = False
    p = argparse.ArgumentParser(
        description=f"Train standalone GPT {size} {arm} on MiniPile."
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="GPT-2 uint16 MiniPile directory with train.bin, val.bin, test.bin and meta.json",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--steps", type=int, help="Shorter trial budget")
    p.add_argument(
        "--eval-tokens", type=int, help="Optional evaluation cap for trials only"
    )
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)
    args.arm = arm
    if args.threads < 1 or args.micro_batch <= 0:
        raise ValueError("Positive thread count and micro-batch are required")
    torch.set_num_threads(args.threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    c = read(HERE / size / "config.json")
    md = scan(args.data)
    budget = (md["splits"]["train"]["tokens"] - 1) // (
        c["effective_sequences"] * c["context"]
    )
    if args.steps is not None and not 1 <= args.steps <= budget:
        raise ValueError("Steps must be within the dataset budget")
    trial = (
        args.steps is not None and args.steps < budget
    ) or args.eval_tokens is not None
    if trial and args.eval_tokens is None:
        args.eval_tokens = 1024
    if args.eval_tokens is not None and args.eval_tokens < 1:
        raise ValueError("Positive evaluation cap required")
    folder = HERE / size / ("trials" if trial else "runs") / arm / f"seed-{c['seed']}"
    if trial:
        folder = folder / f"steps-{args.steps or budget}-eval-{args.eval_tokens}"
    args.out = Path(args.out or folder).expanduser().resolve()
    data = Path(args.data).resolve()
    if args.out == data or args.out in data.parents or data in args.out.parents:
        raise ValueError("Output and data folders must be separate")
    signal.signal(signal.SIGINT, req)
    signal.signal(signal.SIGTERM, req)
    with lock(args.out / "run.lock"):
        return fit(args, device, c, md, attention)
