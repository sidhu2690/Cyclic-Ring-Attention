"""Table III (memory microbenchmark) + the Eq.-identity check + 7B extrapolation.

Counts are exact; CUDA peaks are measured (BS 16, T=256, fp32) with the caveat
that peak bytes are allocator-dependent, unlike the parameter/optimizer deltas.
Identity check (fp64): with S = (X W_Q)(X W_K)^T / sqrt(d),
  W_Q^T G_{W_Q} == G_{W_K}^T W_K  for every X, W_Q, W_K and upstream G.
7B extrapolation (flagged as extrapolation): D=4096, H=32, 32 layers ->
  QK saved = D^2 * L ; fp32 param + Adam m,v bytes saved = 3 * 4 * D^2 * L.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch
import torch.nn.functional as F

from core import build_model


def measure_peak(attention: str, device: str, reps: int = 3):
    # FIX (audit H3): the CUDA-availability guard must run BEFORE .to(device)
    # (a CPU-only host crashed here), and the peak counters must be pinned to the
    # SAME device the model lives on -- they default to the CURRENT device, which
    # read cuda:0 while the model sat on cuda:1 -> the committed peaks were all 0.0.
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not is_cuda:
        device = "cpu"
    out = {}
    model = build_model(vocab=256, attention=attention, d_model=512, n_heads=32,
                        head_dim=16, ff=1024, seq_len=256, n_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    out.update({"param_mib": sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20,
                "qk_params": model.qk_parameters(),
                "total_params": sum(p.numel() for p in model.parameters())})
    if not is_cuda:
        out.update({"adam_state_mib": None, "peaks": [], "reps": 0, "note": "no CUDA; peaks skipped"})
        return out
    torch.cuda.set_device(device)          # make `device` the CURRENT device
    dev = torch.device(device)
    peaks = []
    for _ in range(reps):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        x = torch.randint(0, 256, (16, 256), device=device)
        y = torch.randint(0, 256, (16, 256), device=device)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        peaks.append({"peak_allocated_mib": torch.cuda.max_memory_allocated(dev) / 2**20,
                      "peak_reserved_mib": torch.cuda.max_memory_reserved(dev) / 2**20})
    opt_state = sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values()
                    if isinstance(t, torch.Tensor)) / 2**20
    out.update({"adam_state_mib": opt_state, "peaks": peaks, "reps": reps})
    return out


def identity_check():
    dev = torch.device("cpu")
    T, d = 64, 128
    g = torch.Generator().manual_seed(0)
    X = torch.randn(T, d, generator=g, dtype=torch.float64)
    WQ = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.1
    WK = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.1
    G = torch.randn(T, T, generator=g, dtype=torch.float64)
    WQ = WQ.clone().requires_grad_(True)
    WK = WK.clone().requires_grad_(True)
    S = (X @ WQ) @ (X @ WK).t() / d ** 0.5
    (G * S).sum().backward()
    lhs = WQ.t() @ WQ.grad
    rhs = WK.grad.t() @ WK
    rel = float((lhs - rhs).norm() / lhs.norm())
    return {"lhs_norm": float(lhs.norm()), "rhs_norm": float(rhs.norm()), "rel_err": rel}


def extrapolate_7b():
    D, L = 4096, 32
    qk_saved = D * D * L
    bytes_saved = qk_saved * 4 * 3          # fp32 param + Adam m + Adam v
    return {"d_model": D, "layers": L, "qk_params_saved": qk_saved,
            "bytes_saved_fp32_param_plus_adam": bytes_saved,
            "gb_saved": bytes_saved / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "memory_bench"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    marker = os.path.join(a.out_dir, "done", "bench.json")
    if os.path.exists(marker):
        print("[skip] memory_bench")
        return

    res = {"timestamp": time.time(), "device": a.device,
           "pair": measure_peak("pair", a.device),
           "cyclic": measure_peak("cyclic", a.device),
           "fastcyclic": measure_peak("fastcyclic", a.device),
           "identity_fp64": identity_check(),
           "extrapolation_7b": extrapolate_7b()}
    res["qk_delta_pct"] = 100.0 * (res["pair"]["qk_params"] - res["cyclic"]["qk_params"]) / res["pair"]["qk_params"]
    res["total_param_delta_pct"] = 100.0 * (res["pair"]["total_params"] - res["cyclic"]["total_params"]) / res["pair"]["total_params"]
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker, "w") as f:
        json.dump(res, f, indent=1)
    print("DONE memory_bench", "qk_delta_pct", round(res["qk_delta_pct"], 2),
          "identity_rel_err", res["identity_fp64"]["rel_err"], flush=True)


if __name__ == "__main__":
    main()
