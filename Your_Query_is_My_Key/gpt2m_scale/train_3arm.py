"""nanoGPT-style DDP trainer for the 3-arm enwik8 scale test (pair / cyclic / fastcyclic).

Run with:  torchrun --standalone --nproc_per_node=2 train_3arm.py --attn_type=pair
Identical data order, optimizer, schedule for every arm; only attn_type differs.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model_cyclic import GPT, GPTConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attn_type", type=str, default="pair", choices=["pair", "cyclic", "fastcyclic"])
    p.add_argument("--n_layer", type=int, default=14)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--steps", type=int, default=0,
                   help="training steps; 0 = auto (one full pass over train.bin)")
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--bias", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val_every", type=int, default=200)
    p.add_argument("--val_batches", type=int, default=16)
    p.add_argument("--ckpt_every", type=int, default=2000,
                   help="save overwritten latest checkpoint every N steps")
    p.add_argument("--window_minutes", type=float, default=0.0,
                   help="gracefully stop and save full state after this many minutes (duty-cycle); 0 = run to completion")
    p.add_argument("--resume", action="store_true",
                   help="resume from out_dir/ckpt_latest.pt if present (model+optimizer+step)")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="runs/pair")
    p.add_argument("--save_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tflops_peak", type=float, default=76.7,
                   help="GPU peak TFLOPS for the ACCUMULATOR dtype actually used (bf16 autocast "
                        "accumulates in fp32: RTX A4000=76.7, A100=156; fp16-acc figures are 2x higher)")
    return p.parse_args()


def get_lr(step, args):
    # nanoGPT schedule: linear warmup then cosine to min_lr_frac * peak
    if step < args.warmup_iters:
        return args.lr * (step + 1) / args.warmup_iters
    if step >= args.steps:
        return args.lr * args.min_lr_frac
    decay_ratio = (step - args.warmup_iters) / max(1, args.steps - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return args.lr * args.min_lr_frac + coeff * (args.lr - args.lr * args.min_lr_frac)


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    # audit M8: CUDA-optional -- CPU hosts (auditors, smoke tests) can run with gloo
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    ddp = world > 1
    if ddp:
        torch.distributed.init_process_group(backend="nccl" if use_cuda else "gloo",
                                             world_size=world, rank=rank)
    # one reusable autocast context: enabled only on CUDA (audit M8); bf16 on GPU
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)

    # identical model init on every rank (fixed seed); data sampling uses a SEPARATE
    # generator created ONCE and offset by rank, so ranks draw DIFFERENT batches and
    # DDP averages gradients over world x micro_batch distinct sequences per micro-step.
    torch.manual_seed(args.seed)
    # val: re-seeded per process ON PURPOSE -- evaluation is a fixed function of the RNG
    # seed, so val windows are identical across ranks AND across duty-cycle restarts
    # (comparable val estimates between windows).
    val_gen = torch.Generator().manual_seed(args.seed * 7919)
    # train: NO long-lived generator. Each (step, micro) draw derives its seed from
    # (seed, rank, step, micro), so the stream is a pure function of the step index:
    # resuming at step s -- in ANY window -- continues the exact stream, with no replay
    # after duty-cycle restarts (round-3 R1) and no RNG state to checkpoint.
    def train_seed(step, micro):
        return args.seed * 1_000_003 + rank * 10_000_019 + (step * args.grad_accum + micro) * 7919
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    cfg = GPTConfig(block_size=args.block_size, vocab_size=meta["vocab_size"],
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                    dropout=args.dropout, bias=args.bias, attn_type=args.attn_type)
    model = GPT(cfg)
    model.to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    raw_model = model.module if ddp else model

    total = raw_model.get_num_params(non_embedding=False)
    nonemb = raw_model.get_num_params(non_embedding=True)
    qk = raw_model.qk_param_count()
    if rank == 0:
        print(f"[{args.attn_type}] params: total={total:,} non-emb={nonemb:,} | QK={qk:,} | "
              f"T={args.block_size} L={args.n_layer} D={args.n_embd} H={args.n_head} V={meta['vocab_size']}", flush=True)

    optimizer = raw_model.configure_optimizers(args.weight_decay, args.lr, (args.beta1, args.beta2),
                                               "cuda" if use_cuda else "cpu")
    # audit M3: gate counters run in OPTIMIZER steps, not micro-batches
    for m in raw_model.modules():
        if hasattr(m, "gamma_bar"):
            m.micro_per_step = max(1, args.grad_accum)


    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    # one optimizer step consumes world x micro_batch x grad_accum x block_size tokens;
    # with the per-rank sampler those instances are (in expectation) all distinct, so this
    # is also the UNIQUE token count per step.
    tokens_per_step = args.micro_batch * args.grad_accum * world * args.block_size
    if args.steps <= 0:
        # one TRUE epoch over train.bin
        args.steps = int(len(train_data)) // tokens_per_step
        if rank == 0:
            print(f"auto steps: {len(train_data):,} tokens // {tokens_per_step:,} per step "
                  f"({world} rank(s) x {args.micro_batch}x{args.grad_accum} micro) = {args.steps} (true single pass)", flush=True)

    start_step = 0
    best_val = float("inf")
    latest_ckpt = os.path.join(args.out_dir, "ckpt_latest.pt")
    if args.resume and os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        if "opt" in ck:
            optimizer.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        best_val = ck.get("best_val", float("inf"))
        # restore fastcyclic gate state (gamma/delta counters + anchor pivot) so a
        # duty-cycle boundary does NOT reset the gate to plain cyclic
        gate_sd = ck.get("gate") or {}
        for n, m in raw_model.named_modules():
            if hasattr(m, "load_gate_state") and n in gate_sd:
                m.load_gate_state(gate_sd[n])
        if rank == 0:
            print(f"resumed ckpt_latest.pt @ step {ck['step']} -> continuing from {start_step}"
                  + (f" (restored gate on {len(gate_sd)} modules)" if gate_sd else ""), flush=True)

    seen_starts = []  # audit M2: per-rank train-window starts for TRUE coverage accounting

    def get_batch(split, step=None, micro=None):
        data = train_data if split == "train" else val_data
        B = args.micro_batch
        if split == "train":
            # seed derived from (seed, rank, step, micro): pure function of the step
            # index -> resume in any window continues the stream exactly (no replay)
            gen = torch.Generator().manual_seed(train_seed(step, micro))
        else:
            gen = val_gen
        ix = torch.randint(len(data) - args.block_size, (B,), generator=gen)
        if split == "train":
            seen_starts.append(ix.to(torch.int64).numpy())
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        if use_cuda:
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    @torch.no_grad()
    def val_loss():
        model.eval()
        losses = []
        for _ in range(args.val_batches):
            x, y = get_batch("val")
            with amp_ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    def gamma_mean():
        if args.attn_type != "fastcyclic":
            return None
        vals = [b.attn.gamma_bar for b in raw_model.transformer.h]
        return sum(vals) / len(vals)

    log_path = os.path.join(args.out_dir, f"{os.path.basename(args.out_dir.rstrip('/'))}.jsonl")
    if rank == 0:
        with open(log_path, "a") as f:
            f.write(json.dumps({"event": "start", "args": vars(args), "params_total": total,
                                "params_nonemb": nonemb, "qk_params": qk,
                                "eff_batch_seqs": args.micro_batch * args.grad_accum * world}) + "\n")

    def gate_dict():
        return {n: m.gate_state() for n, m in raw_model.named_modules() if hasattr(m, "gate_state")}

    model.train()
    t0 = time.time()
    window_t0 = time.time()
    steps_in_window = 0
    step = start_step - 1  # never unbound, even if the loop body never runs

    for step in range(start_step, args.steps):
        lr = get_lr(step, args)
        for g in optimizer.param_groups:
            g["lr"] = lr

        micro_losses = []  # audit M10: log the MEAN micro loss, not the last one
        for micro in range(args.grad_accum):
            is_last = micro == args.grad_accum - 1
            sync_ctx = model.no_sync() if (ddp and not is_last) else torch.enable_grad()
            with sync_ctx:
                x, y = get_batch("train", step, micro)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss = loss / args.grad_accum
                micro_losses.append(loss.item() * args.grad_accum)
                loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps_in_window += 1

        if rank == 0 and (step % 10 == 0 or step == args.steps - 1):
            wdt = time.time() - window_t0
            tps = tokens_per_step * steps_in_window / max(wdt, 1e-9)
            mfu = raw_model.estimate_mfu(args.micro_batch * args.grad_accum * world, wdt / max(steps_in_window, 1),
                                         peak_tflops=args.tflops_peak)
            step_loss = sum(micro_losses) / max(1, len(micro_losses))
            rec = {"step": step, "train_loss": round(step_loss, 4),
                   "bpc_train": round(step_loss / math.log(2), 4),
                   "lr": lr, "grad_norm": round(float(grad_norm), 4),
                   "tok_per_sec": round(tps), "mfu": round(mfu, 4)}
            if args.attn_type == "fastcyclic":
                rec["gamma_bar"] = round(gamma_mean(), 4)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if step % 50 == 0:
                print(f"[{args.attn_type}] step {step:5d}/{args.steps} | loss {rec['train_loss']:.4f} | "
                      f"bpc {rec['bpc_train']:.4f} | lr {lr:.2e} | {tps/1e3:.0f}K tok/s | MFU {mfu:.3f}"
                      + (f" | gamma {rec.get('gamma_bar')}" if rec.get("gamma_bar") else ""), flush=True)

        # periodic full-state checkpoint (model + optimizer + step) so any
        # crash or duty-cycle boundary can be resumed with momentum intact
        if rank == 0 and args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0 and step < args.steps - 1:
            torch.save({"model": raw_model.state_dict(), "opt": optimizer.state_dict(),
                        "step": step, "best_val": best_val, "attn_type": args.attn_type, "gate": gate_dict()},
                       os.path.join(args.out_dir, "ckpt_latest.pt"))

        # duty-cycle window: stop gracefully so the box can cool down.
        # Collective-safe: rank 0 decides, broadcasts the stop flag so ALL ranks
        # break at the same step (a rank-0-only break leaves rank 1 hanging in a
        # NCCL timeout and torchrun reports rc=1).
        if ddp:
            stop_flag = torch.zeros(1, device=device)
            if rank == 0 and args.window_minutes > 0 and (step + 1) < args.steps \
                    and (time.time() - window_t0) / 60.0 >= args.window_minutes:
                stop_flag[0] = 1.0
            torch.distributed.broadcast(stop_flag, src=0)
            if stop_flag.item() > 0:
                if rank == 0:
                    torch.save({"model": raw_model.state_dict(), "opt": optimizer.state_dict(),
                                "step": step, "best_val": best_val, "attn_type": args.attn_type, "gate": gate_dict()},
                               os.path.join(args.out_dir, "ckpt_latest.pt"))
                    print(f"[{args.attn_type}] duty window end @ step {step} "
                          f"({(time.time() - window_t0) / 60:.1f} min) - full state saved, exiting for cooldown", flush=True)
                break
        elif args.window_minutes > 0 and (step + 1) < args.steps \
                and (time.time() - window_t0) / 60.0 >= args.window_minutes:
            torch.save({"model": raw_model.state_dict(), "opt": optimizer.state_dict(),
                        "step": step, "best_val": best_val, "attn_type": args.attn_type, "gate": gate_dict()},
                       os.path.join(args.out_dir, "ckpt_latest.pt"))
            print(f"[{args.attn_type}] duty window end @ step {step} "
                  f"({(time.time() - window_t0) / 60:.1f} min) - full state saved, exiting for cooldown", flush=True)
            break

        if (step + 1) % args.val_every == 0 or step == args.steps - 1:
            vl = val_loss()
            if ddp:
                vt = torch.tensor([vl], device=device)
                torch.distributed.all_reduce(vt, op=torch.distributed.ReduceOp.AVG)
                vl = vt.item()
            if rank == 0:
                bpc = vl / math.log(2)
                best_val = min(best_val, bpc)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step, "val_loss": round(vl, 4),
                                        "val_bpc": round(bpc, 4)}) + "\n")
                print(f"[{args.attn_type}] step {step:5d} VAL | loss {vl:.4f} | bpc {bpc:.4f} | best {best_val:.4f}", flush=True)

    # final checkpoint (rank 0) -- only when training actually reached the end
    # audit M2: TRUE unique-token coverage. Saves this rank's window starts (merging
    # any prior segment's file on resume -- duty-cycled runs restart many times and
    # each segment must contribute), waits on the barrier, then rank0 merges ALL
    # ranks' intervals [s, s+block) into the union.
    if args.save_ckpt and seen_starts:
        starts = np.concatenate(seen_starts)
        spath = os.path.join(args.out_dir, f"starts_rank{rank}.npy")
        if args.resume and os.path.exists(spath):
            starts = np.concatenate([np.load(spath), starts])
        np.save(spath, starts)
        del seen_starts
    if ddp:
        torch.distributed.barrier()
    if rank == 0 and args.save_ckpt and step == args.steps - 1:
        merged_total = 0
        try:
            parts = [np.load(os.path.join(args.out_dir, f"starts_rank{r}.npy"))
                     for r in range(world) if os.path.exists(os.path.join(args.out_dir, f"starts_rank{r}.npy"))]
            if parts:
                order = np.sort(np.concatenate(parts)).tolist()
                cur = -1
                BLK = args.block_size
                for s0 in order:
                    e0 = s0 + BLK
                    if s0 > cur:
                        merged_total += BLK
                        cur = e0
                    elif e0 > cur:
                        merged_total += e0 - cur
                        cur = e0
        except Exception as ex:
            print(f"[warn] coverage accounting failed: {ex}", flush=True)
        # fold the trained fastcyclic function into the raw weights: W <- W0 + g*(W-W0),
        # gamma resets to 1, so the saved checkpoint evaluates EXACTLY the trained net
        folded = [n for n, m in raw_model.named_modules() if hasattr(m, "fold_weights") and m.fold_weights()]
        if folded:
            print(f"[{args.attn_type}] folded W_eff into weights of {len(folded)} module(s) before final save", flush=True)
        ckpt = {"model": raw_model.state_dict(), "config": vars(cfg),
                "step": args.steps, "val_bpc": best_val, "attn_type": args.attn_type,
                "gate": gate_dict(), "folded_modules": folded}
        torch.save(ckpt, os.path.join(args.out_dir, "ckpt.pt"))
        summary = {"attn_type": args.attn_type, "n_head": args.n_head,
                   "params_total": total, "params_nonemb": nonemb,
                   "qk_params": qk, "steps": args.steps,
                   "tokens_seen": args.steps * tokens_per_step,
                   "epoch_fraction": round(args.steps * tokens_per_step / max(1, int(len(train_data))), 4),
                   # audit M2: TRUE distinct token coverage (union of drawn windows over
                   # all ranks). tokens_seen counts DRAWS (sampling with replacement);
                   # unique_tokens <= tokens_seen always, and is the honest "how much
                   # data did this run actually see" number.
                   "unique_tokens": merged_total,
                   "coverage_fraction": round(merged_total / max(1, int(len(train_data))), 4),
                   "final_val_bpc": best_val, "train_minutes": round((time.time() - t0) / 60, 1)}
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[{args.attn_type}] DONE: {summary}", flush=True)

    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
