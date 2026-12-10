"""Run every experiment of the paper on the 2xA4000 box.

Job plan (arms pair / cyclic / fastcyclic everywhere, seeds {0,1,2}):
  mqar_table     Table I grid; D64/D128 regime C, S10D64H4 also regime A;
                 D256 regimes C+L(30k); D512 regimes C, H (lr 5e-4/8k, the tex
                 side quote) and L (30k) -- the 8k C budget is known (from the
                 paper's own probes) to under-train D>=256 for BOTH arms.
  mqar_grokking  Fig 3 reference run (S4 V64 D64 H4, b64, 2500 steps).
  charlm         Table II rows, synthetic corpus AND real-text corpus.
  memory_bench   Table III microbenchmark + fp64 identity + 7B extrapolation.
  express_*      Table IV: formal battery, ListOps (2000 & 8000 steps), length gen.
  multitask_*    Table V: MQAR (V=8192), AG News, CIFAR-10 (2 and 4 layers).

Usage:  python3 run_all.py [--dry] [--only EXP] [--gpu_workers 2]
Resumable: every job is skipped when its results/<exp>/done/<marker>.json
already exists.  Never deletes anything.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
# External data (NOT shipped in the repo -- see README "Known issues"):
DATA_ROOT = "data"                  # AG News / CIFAR-10 .npy files + manifest.json
TEXT_PATH = "data/shakespeare.txt"  # charLM real corpus (276 KB)
SEEDS = (0, 1, 2)
ARMS = ("pair", "cyclic", "fastcyclic")
GPU, CPU = "gpu", "cpu"


def jobs():
    J = []

    def add(exp, marker, args, where, est):
        J.append({"id": marker.replace(".json", ""), "exp": exp, "marker": marker,
                  "args": args, "where": where, "est": est})

    # ---- Table I: MQAR ----------------------------------------------------
    for arm in ARMS:
        for seed in SEEDS:
            s = f" --arm {arm} --seed {seed}"
            for S in (8, 10):
                add("mqar_table", f"S{S}_D64_H4_C_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 64 --H 4 --steps 8000 --lr 7e-4 --regime C{s}", GPU, 25)
            add("mqar_table", f"S10_D64_H4_A_{arm}_seed{seed}.json",
                f"mqar_table/run.py --S 10 --D 64 --H 4 --steps 4000 --lr 2e-3 --regime A{s}", GPU, 15)
            add("mqar_table", f"S8_D128_H8_C_{arm}_seed{seed}.json",
                f"mqar_table/run.py --S 8 --D 128 --H 8 --steps 8000 --lr 7e-4 --regime C{s}", GPU, 45)
            add("mqar_table", f"S10_D128_H8_C_{arm}_seed{seed}.json",
                f"mqar_table/run.py --S 10 --D 128 --H 8 --steps 8000 --lr 7e-4 --regime C{s}", GPU, 55)
            for S in (8, 10):
                add("mqar_table", f"S{S}_D256_H16_C_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 256 --H 16 --steps 8000 --lr 7e-4 --regime C{s}", GPU, 90)
                add("mqar_table", f"S{S}_D256_H16_L_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 256 --H 16 --steps 30000 --lr 7e-4 --regime L{s}", GPU, 240)
                add("mqar_table", f"S{S}_D512_H32_C_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 512 --H 32 --steps 8000 --lr 7e-4 --regime C{s}", GPU, 600)
                add("mqar_table", f"S{S}_D512_H32_H_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 512 --H 32 --steps 8000 --lr 5e-4 --regime H{s}", GPU, 600)
                add("mqar_table", f"S{S}_D512_H32_L_{arm}_seed{seed}.json",
                    f"mqar_table/run.py --S {S} --D 512 --H 32 --steps 30000 --lr 7e-4 --regime L{s}", GPU, 2400)

    # ---- Fig 3: grokking ---------------------------------------------------
    for arm in ARMS:
        for seed in SEEDS:
            add("mqar_grokking", f"S4_V64_D64_H4_{arm}_seed{seed}.json",
                f"mqar_grokking/run.py --arm {arm} --seed {seed}", CPU, 60)

    # ---- Table II: charLM --------------------------------------------------
    for corpus in ("synthetic", "real"):
        for row in ("16pair", "16cyc", "16cyc600", "16fast"):
            for seed in SEEDS:
                add("charlm", f"{row}_{corpus}_seed{seed}.json",
                    f"charlm/run.py --row {row} --corpus {corpus} --seed {seed} "
                    f"--text_path {TEXT_PATH}", CPU, 200)
        for row in ("32pair", "32cyc", "32fast"):
            for seed in SEEDS:
                add("charlm", f"{row}_{corpus}_seed{seed}.json",
                    f"charlm/run.py --row {row} --corpus {corpus} --seed {seed} "
                    f"--text_path {TEXT_PATH}", GPU, 500)

    # ---- Table III ---------------------------------------------------------
    add("memory_bench", "bench.json", "memory_bench/run.py", GPU, 120)

    # ---- Table IV: formal battery (paper-verbatim generator) ---------------
    for task in ("first", "parity", "cycle3", "dyck2"):
        for H, est in ((4, 30), (8, 60), (16, 120), (32, 240)):
            for seed in SEEDS:
                add("express_formal_pv", f"pv_{task}_H{H}_seed{seed}.json",
                    f"express_formal_pv/run.py --task {task} --H {H} --seed {seed}", GPU, est)

    # ---- Table IV: ListOps -------------------------------------------------
    for H in (4, 8):
        for steps, lane, est in ((2000, CPU, 150), (8000, GPU, 900)):
            for seed in SEEDS:
                add("express_listops", f"listops_H{H}_{'G' if steps >= 8000 else 'S'}_seed{seed}.json",
                    f"express_listops/run.py --H {H} --steps {steps} --seed {seed}", lane, est)
    for H in (16, 32):
        for steps in (2000, 8000):
            for seed in SEEDS:
                add("express_listops", f"listops_H{H}_{'G' if steps >= 8000 else 'S'}_seed{seed}.json",
                    f"express_listops/run.py --H {H} --steps {steps} --seed {seed}", GPU,
                    300 if steps == 2000 else 1200)

    # ---- Table IV: length generalisation (paper protocol: train T in {32,64}) -
    for task in ("first", "dyck2"):
        for train_L in (32, 64):
            for H, est in ((4, 150), (8, 220), (16, 400), (32, 800)):
                for seed in SEEDS:
                    add("express_lengthgen_pv", f"pvl_{task}_tr{train_L}_H{H}_seed{seed}.json",
                        f"express_lengthgen_pv/run.py --task {task} --train_L {train_L} --H {H} --seed {seed}",
                        GPU, est)

    # ---- Table IV: formal battery, NON-PV generator (audit H5: was orphaned) --
    # one (task, H, seed) -> all arms. cycle3 included: the generator now works and
    # implements the paper's membership task (audit H1 fix).
    for task in ("first", "parity", "cycle3", "dyck2"):
        for H, est in ((4, 30), (8, 60), (16, 120), (32, 240)):
            for seed in SEEDS:
                add("express_formal", f"{task}_H{H}_seed{seed}.json",
                    f"express_formal/run.py --task {task} --H {H} --seed {seed}", GPU, est)

    # ---- Table IV: length generalisation, NON-PV generator (audit H5: orphaned) --
    for task in ("first", "dyck2"):
        for H, est in ((4, 150), (8, 220), (16, 400), (32, 800)):
            for seed in SEEDS:
                add("express_lengthgen", f"{task}_H{H}_seed{seed}.json",
                    f"express_lengthgen/run.py --task {task} --H {H} --seed {seed}", GPU, est)

    # ---- Table V: multitask ------------------------------------------------
    for width in ("64/4", "128/8"):
        for seed in SEEDS:
            add("multitask_mqar", f"V8192_S8_{width.replace('/', '_')}_seed{seed}.json",
                f"multitask_mqar/run.py --width {width} --seed {seed}", CPU, 300)
    for seed in SEEDS:
        add("multitask_mqar", f"V8192_S8_256_16_seed{seed}.json",
            f"multitask_mqar/run.py --width 256/16 --seed {seed}", GPU, 400)
    for layers in (2, 4):
        for arm in ARMS:
            for seed in SEEDS:
                add("multitask_agnews", f"agnews_{arm}_L{layers}_seed{seed}.json",
                    f"multitask_agnews/run_text.py --arm {arm} --seed {seed} --layers {layers} "
                    f"--data_root {DATA_ROOT}", GPU, 240)
                add("multitask_cifar10", f"cifar10_{arm}_L{layers}_seed{seed}.json",
                    f"multitask_cifar10/run_vision.py --arm {arm} --seed {seed} --layers {layers} "
                    f"--data_root {DATA_ROOT}", GPU, 300)
    return J


def done(job):
    return os.path.exists(os.path.join(ROOT, "results", job["exp"], "done", job["marker"]))


def worker_main(pref, idx, q, status_dir):
    env = dict(os.environ)
    if pref == CPU:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "8"
        device = "cpu"
    else:
        device = f"cuda:{idx}"
    while True:
        job = q.get()
        if job is None:
            return
        try:
            _run_job(job, device, env, status_dir)
        except Exception as e:  # a worker must never die on one bad job
            print(f"[{pref}] worker error on {job['id']}: {e}", flush=True)


def _run_job(job, device, env, status_dir):
    import json
    jid = job["id"].replace("/", "_")
    if done(job):
        return
    log_path = os.path.join(ROOT, "results", "logs", jid + ".log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = [sys.executable] + job["args"].split() + ["--device", device]
    t0 = time.time()
    status = "ok"
    with open(log_path, "a") as lf:
        lf.write(f"\n=== {time.strftime('%F %T')} {jid} on {device}\n")
        lf.flush()
        try:
            r = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                               env=env, timeout=max(7200, job["est"] * 10))
            if r.returncode != 0:
                status = f"exit{r.returncode}"
        except Exception as e:  # noqa: BLE001
            status = f"ERROR {type(e).__name__}: {e}"
    with open(os.path.join(status_dir, jid + ".json"), "w") as f:
        json.dump({"id": jid, "status": status, "device": device,
                   "seconds": round(time.time() - t0, 1)}, f)
    print(f"[{device}] {jid} {status} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--gpu_workers", type=int, default=2)
    ap.add_argument("--data_root", default="data",
                    help="dir with AG News/CIFAR-10 .npy files + manifest.json (not shipped)")
    ap.add_argument("--text_path", default="data/shakespeare.txt",
                    help="charLM real-corpus text file (not shipped)")
    ap.add_argument("--include_scale", action="store_true",
                    help="also schedule the duty-cycled scale-ladder runs (days-long, "
                         "DDP 2-GPU; markers are the test-set eval JSONs)")
    args = ap.parse_args()

    global DATA_ROOT, TEXT_PATH
    DATA_ROOT, TEXT_PATH = args.data_root, args.text_path

    J = jobs()
    # preflight: drop jobs whose external data is absent, loudly
    if args.include_scale:
        if os.path.exists(os.path.join(ROOT, "gpt2m_scale", "data_minipile", "train.bin")) or \
           os.path.exists(os.path.join(ROOT, "minipile_scale", "data_minipile", "train.bin")):
            add("gpt2m_scale", "gpt2m_testset_eval.json",
                "bash gpt2m_scale/duty_cycle_2arm.sh", GPU, 3600 * 45)
            add("minipile_scale", "minipile_testset_eval.json",
                "bash minipile_scale/duty_cycle_3arm.sh", GPU, 3600 * 45)
        else:
            print("WARNING: --include_scale set but no data_minipile/train.bin found; scale runs skipped", flush=True)
    if not os.path.exists(TEXT_PATH):
        J, n0 = [j for j in J if not (j["exp"] == "charlm" and "--corpus real" in j["args"])], len(J)
        print(f"WARNING: {TEXT_PATH} not found -> skipping {n0 - len(J)} real-corpus charLM jobs", flush=True)
    # run_text.py/run_vision.py expect data_root/<task>/manifest.json
    missing_tasks = [t for t in ("agnews", "cifar10")
                     if not os.path.exists(os.path.join(DATA_ROOT, t, "manifest.json"))]
    if missing_tasks:
        exps = {t: e for t, e in (("agnews", "multitask_agnews"), ("cifar10", "multitask_cifar10"))}
        drop = {exps[t] for t in missing_tasks}
        J, n0 = [j for j in J if j["exp"] not in drop], len(J)
        print(f"WARNING: {DATA_ROOT}/<task>/manifest.json missing for {missing_tasks} "
              f"-> skipping {n0 - len(J)} jobs ({sorted(drop)})", flush=True)
    if args.only:
        J = [j for j in J if args.only in j["exp"]]
    todo = [j for j in J if not done(j)]
    todo.sort(key=lambda j: -j["est"])
    print(f"{len(J)} jobs total, {len(J) - len(todo)} already done, {len(todo)} to run "
          f"(est {sum(j['est'] for j in todo) / 3600:.1f} single-lane hours)")
    if args.dry:
        for j in todo:
            print(f"  [{j['where']:9s}] {j['est']:5d}s  {j['id']}")
        return
    if not todo:
        print("nothing to do")
        return

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "_status"), exist_ok=True)
    status_dir = os.path.join(ROOT, "results", "_status")
    ctx = mp.get_context("spawn")
    gpu_q, cpu_q = ctx.Queue(), ctx.Queue()
    for j in todo:
        (cpu_q if j["where"] == CPU else gpu_q).put(j)
    for q in (gpu_q, cpu_q):
        q.put(None)

    procs = []
    for i in range(args.gpu_workers):
        p = ctx.Process(target=worker_main, args=(GPU, i, gpu_q, status_dir))
        p.start()
        procs.append(p)
    for _ in range(3):
        p = ctx.Process(target=worker_main, args=(CPU, 0, cpu_q, status_dir))
        p.start()
        procs.append(p)
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        print("interrupted; running jobs will finish their subprocess then stop")
        for p in procs:
            p.terminate()
        raise
    ok = len([f for f in os.listdir(status_dir) if f.endswith('.json')])
    fails = []
    for f in os.listdir(status_dir):
        import json
        d = json.load(open(os.path.join(status_dir, f)))
        if d["status"] != "ok":
            fails.append(d)
    print(f"lanes finished. status files: {ok}, failures: {len(fails)}")
    for d in fails:
        print("  FAIL", d)


if __name__ == "__main__":
    main()
