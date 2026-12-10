"""Task generators and corpus handling shared by the experiment scripts.

MQAR / FormalTaskGenerator / ListOpsGenerator follow the paper's shipped
cyclic_paper code (exp1_mqar.py, exp4_expressiveness.py) verbatim in
distribution semantics; the char-LM corpus loader follows exp2_charlm.py.
"""
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

PAPER_VOCAB = 146
PAPER_BYTES = 276 * 1024


# --------------------------------------------------------------------- MQAR
@dataclass
class MQARConfig:
    n_pairs: int = 8            # S key-value pairs
    d_model: int = 64           # D
    n_heads: int = 4            # H
    vocab: int = 256            # V
    batch: int = 128
    steps: int = 8000
    lr: float = 7e-4
    ff: int = 0                 # 0 -> d_model // 2 (paper's MQAR models)
    head_dim: int = 16
    regime: str = "C"

    @property
    def seq_len(self) -> int:
        return 2 * self.n_pairs + 1

    @property
    def ff_hidden(self) -> int:
        return self.ff if self.ff > 0 else (self.d_model // 2)

    @property
    def chance(self) -> float:
        return 1.0 / self.vocab


class MQARTask:
    """k_1 v_1 k_2 v_2 ... k_S v_S Q -> v_i where k_i == Q (keys distinct per sequence)."""

    def __init__(self, cfg: MQARConfig):
        self.cfg = cfg

    def batch(self, batch_size: int, generator: torch.Generator = None):
        B, S, V = batch_size, self.cfg.n_pairs, self.cfg.vocab
        keys = torch.rand((B, V), generator=generator).argsort(dim=-1)[:, :S]
        vals = torch.randint(0, V, (B, S), generator=generator)
        pick = torch.randint(0, S, (B, 1), generator=generator)
        query = keys.gather(1, pick)
        target = vals.gather(1, pick).squeeze(1)
        seq = torch.stack([keys, vals], dim=2).reshape(B, 2 * S)
        return torch.cat([seq, query], dim=1), target

    def eval_batches(self, total_examples: int = 4096, batch_size: int = 512, seed: int = 4242):
        g = torch.Generator().manual_seed(seed)
        n_batches = max(1, total_examples // batch_size)
        return [self.batch(batch_size, g) for _ in range(n_batches)]


def table1_configs() -> List[MQARConfig]:
    """The paper's Table I grid. Regimes: C = lr 7e-4 / 8000 steps; A = lr 2e-3 / 4000
    steps; L = lr 7e-4 / 30000 steps for D >= 256 (8000 steps is insufficient for BOTH
    models at D >= 256 -- documented in README; protocol taken from the paper's own
    mqar_h16 probe that produced the .98-class numbers)."""
    grid = [
        (8, 64, 4), (8, 128, 8), (8, 256, 16), (8, 512, 32),
        (10, 64, 4), (10, 128, 8), (10, 256, 16), (10, 512, 32),
    ]
    cfgs = []
    for S, D, H in grid:
        if (S, D, H) == (10, 64, 4):
            cfgs.append(MQARConfig(n_pairs=S, d_model=D, n_heads=H, lr=2e-3, steps=4000, regime="A"))
        elif D >= 256:
            cfgs.append(MQARConfig(n_pairs=S, d_model=D, n_heads=H, lr=7e-4, steps=30000, regime="L"))
        else:
            cfgs.append(MQARConfig(n_pairs=S, d_model=D, n_heads=H, lr=7e-4, steps=8000, regime="C"))
    return cfgs


def grokking_config() -> MQARConfig:
    return MQARConfig(n_pairs=4, d_model=64, n_heads=4, vocab=64, batch=64, steps=2500,
                      lr=7e-4, regime="C")


# --------------------------------------------------------------------- formal languages
class FormalTaskGenerator:
    """Binary formal-language recognizers at fixed length T (Deletang-style).
    first: second symbol == 1?  parity: XOR of all bits?  cycle3: x_t == x_{t-3}?
    dyck2: bracket sequence with 2 pair types (embedded labels as binary tokens)."""

    def __init__(self, task_name: str, seq_len: int = 64, vocab: int = 16):
        self.task_name = task_name
        self.T = seq_len
        self.vocab = vocab

    def sample_batch(self, batch_size: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        T, V = self.T, self.vocab
        if self.task_name == "parity":
            x = torch.randint(0, 2, (batch_size, T), generator=g)
            y = (x.sum(dim=1) % 2).long()
        elif self.task_name == "first":
            x = torch.randint(0, V, (batch_size, T), generator=g)
            x[:, 0] = torch.randint(0, 2, (batch_size,), generator=g)
            y = x[:, 0].clone()
        elif self.task_name == "cycle3":
            # Binary membership in {w : w_t == w_{t-3} for all t >= 3} (period-3 strings
            # over {0,1}), positives tiled from a random 3-symbol head, negatives random
            # and resampled while accidentally periodic. FIX (audit H1): the label used
            # to be x[:, -1] -- trivially copyable by a causal classifier (1.000 acc at
            # 120 steps). This mirrors FormalTaskGeneratorPV.cycle3 exactly.
            xs, ys = [], []
            for i in range(batch_size):
                target_cls = i % 2
                while True:
                    if target_cls == 1:
                        head = [int(torch.randint(0, 2, (1,), generator=g)) for _ in range(3)]
                        row = [head[t % 3] for t in range(T)]
                    else:
                        row = [int(torch.randint(0, 2, (1,), generator=g)) for _ in range(T)]
                        head = row[:3]
                        if all(row[t] == head[t % 3] for t in range(3, T)):
                            continue  # accidentally periodic -> resample
                    break
                xs.append(row)
                ys.append(target_cls)
            order = torch.randperm(batch_size, generator=g)
            x = torch.tensor([xs[p] for p in order], dtype=torch.long)
            y = torch.tensor([ys[p] for p in order], dtype=torch.long)
        elif self.task_name == "dyck2":
            # UNIFIED with FormalTaskGeneratorPV (audit H2): same alphabet
            # {0:'(',1:')',2:'[',3:']'}, same constructive positives, and the same
            # negative rule -- SHUFFLED VALID words (identical symbol multiset, broken
            # nesting), not corruption/uniform-random (trivially separable).
            import random as _random
            xs, ys = [], []
            for i in range(batch_size):
                target_cls = i % 2
                neg_rng = _random.Random(g.initial_seed() + 1_000_003 + i)
                word = generate_valid_dyck2_word(T, neg_rng)
                if target_cls == 0:
                    neg_rng.shuffle(word)
                    while is_valid_dyck2(word):
                        neg_rng.shuffle(word)
                xs.append(word)
                ys.append(target_cls)
            perm = torch.randperm(batch_size, generator=g)
            x = torch.tensor([xs[p] for p in perm.tolist()], dtype=torch.long)
            y = torch.tensor([ys[p] for p in perm.tolist()], dtype=torch.long)
        else:
            raise ValueError(self.task_name)
        return x, y

    def _dyck2_seq(self, T: int, g) -> list:
        """Exactly-T dyck(2) sequence over {1,2}=closers, {3,4}=openers: a length-T
        walk that closes when the stack depth equals the remaining budget, so it
        always ends empty and never goes negative."""
        seq, stack = [], []
        remaining = T
        while remaining:
            if stack and (len(stack) == remaining or torch.rand((), generator=g).item() < 0.5):
                seq.append(1 + stack.pop())
            else:
                o = int(torch.rand((), generator=g).item() < 0.5)
                seq.append(3 + o)
                stack.append(o)
            remaining -= 1
        return seq

    @staticmethod
    def _dyck_ok(seq) -> bool:
        stack = []
        for t in seq:
            if t in (3, 4):
                stack.append(t - 3)
            elif t in (1, 2):
                if not stack or stack[-1] != t - 1:
                    return False
                stack.pop()
            else:
                return False
        return len(stack) == 0

    def balanced_eval_batches(self, n_total: int = 2048, batch_size: int = 512, seed: int = 777):
        x, y = self.sample_batch(n_total, seed=seed)
        if self.task_name == "dyck2":
            half = n_total // 2
            gg = torch.Generator().manual_seed(seed + 1)
            x1 = torch.tensor([self._dyck2_seq(self.T, gg) for _ in range(half)], dtype=torch.long)
            y1 = torch.ones(half, dtype=torch.long)
            x0 = x1.clone()
            for i in range(half):
                pos = int(torch.randint(0, self.T, (1,), generator=torch.Generator().manual_seed(seed + 1000 + i)))
                x0[i, pos] = int(torch.randint(0, 5, (1,), generator=torch.Generator().manual_seed(seed + 2000 + i)))
            y0 = torch.tensor([int(self._dyck_ok(s.tolist())) for s in x0])
            x = torch.cat([x0, x1]); y = torch.cat([y0, y1])
        return [(x[i:i + batch_size], y[i:i + batch_size]) for i in range(0, n_total, batch_size)]


class ListOpsGenerator:
    """Scaled-down ListOps: [op (a1 val1) (a2 val2) ... ] with depth <= 4, 10-way max."""

    VOCAB_SIZE = 16
    OPS = {"min": 5, "max": 6, "mod": 7, "sum": 8}

    def __init__(self, seq_len: int = 64, max_depth: int = 4):
        self.T = seq_len
        self.max_depth = max_depth

    def _expr(self, depth: int, g: torch.Generator) -> Tuple[List[int], int]:
        if depth == 0 or torch.rand((), generator=g).item() < 0.35:
            v = int(torch.randint(0, 10, (1,), generator=g))
            return [v], v
        op_name = ["min", "max", "mod", "sum"][int(torch.randint(0, 4, (1,), generator=g))]
        tok = [self.OPS[op_name], 9]                      # [op, OPEN]
        vals = []
        n_child = 2 if depth == self.max_depth else int(torch.randint(2, 4, (1,), generator=g))
        for _ in range(n_child):
            e, v = self._expr(depth - 1, g)
            tok += e
            vals.append(v)
        tok.append(10)                                    # CLOSE
        if op_name == "min":
            r = min(vals)
        elif op_name == "max":
            r = max(vals)
        elif op_name == "mod":
            r = (vals[0] % max(1, vals[1])) % 10
        else:
            r = sum(vals) % 10
        return tok, r

    def sample_batch(self, batch_size: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for _ in range(batch_size):
            while True:
                toks, ans = self._expr(self.max_depth, g)
                if len(toks) <= self.T:
                    break  # FIX: regenerate overlong expressions instead of truncating
                # closers (a truncated token list could refer to a cut-off expression)
            toks = toks + [11] * (self.T - len(toks))      # pad with 11
            xs.append(toks)
            ys.append(ans)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    def balanced_eval_batches(self, per_class: int = 204, batch_size: int = 512, seed: int = 4242):
        xs, ys = [], []
        g = torch.Generator().manual_seed(seed)
        buckets: Dict[int, List] = {c: [] for c in range(10)}
        while any(len(b) < per_class for b in buckets.values()):
            toks, ans = self._expr(self.max_depth, g)
            if len(toks) > self.T:
                continue  # FIX: never truncate
            if len(buckets[ans]) < per_class:
                buckets[ans].append((toks + [11] * (self.T - len(toks)), ans))
        for c in range(10):
            for t, a in buckets[c]:
                xs.append(t); ys.append(a)
        x_t = torch.tensor(xs, dtype=torch.long); y_t = torch.tensor(ys, dtype=torch.long)
        return [(x_t[i:i + batch_size], y_t[i:i + batch_size]) for i in range(0, len(x_t), batch_size)]


# --------------------------------------------------------------------- char-LM corpus
def load_or_build_corpus(text_path: str = "", n_bytes: int = PAPER_BYTES, seed: int = 0):
    """Real text (top-146 chars, first n_bytes) if text_path given; otherwise the
    deterministic 146-symbol structured Markov corpus used by the shipped code."""
    if text_path and text_path.strip():
        raw = open(text_path, encoding="utf-8", errors="ignore").read()
        freq: Dict[str, int] = {}
        for ch in raw:
            freq[ch] = freq.get(ch, 0) + 1
        kept = set(sorted(freq, key=freq.get, reverse=True)[:PAPER_VOCAB])
        filtered = "".join(c for c in raw if c in kept)[:n_bytes]
        alphabet = sorted(kept)
        return filtered, alphabet, False

    alphabet = [chr(c) for c in range(32, 127)]
    extra = [chr(c) for c in range(160, 160 + (PAPER_VOCAB - len(alphabet)))]
    chars = alphabet + extra
    rng = random.Random(seed)
    transitions = {c: rng.sample(chars, 8) for c in chars}
    out, cur = [], chars[0]
    for _ in range(n_bytes):
        cur = rng.choice(transitions[cur])
        out.append(cur)
    return "".join(out), chars, True


class CharLMTask:
    def __init__(self, text_path: str = "", seq_len: int = 64, holdout_frac: float = 0.05):
        self.seq_len = seq_len
        self.text, self.alphabet, self.is_synthetic = load_or_build_corpus(text_path)
        self.stoi = {c: i for i, c in enumerate(self.alphabet)}
        self.data = torch.tensor([self.stoi[c] for c in self.text], dtype=torch.long)
        self.cut = int(len(self.data) * (1.0 - holdout_frac))

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet)

    def sample_batch(self, batch_size: int, generator: torch.Generator, split: str = "train"):
        T = self.seq_len
        lo, hi = (0, self.cut - T - 1) if split == "train" else (self.cut, len(self.data) - T - 1)
        idx = torch.randint(lo, hi, (batch_size,), generator=generator)
        x = torch.stack([self.data[i:i + T] for i in idx])
        y = torch.stack([self.data[i + 1:i + 1 + T] for i in idx])
        return x, y

    def eval_batches(self, batch_size: int = 32, n_batches: int = 50, seed: int = 1234):
        g = torch.Generator().manual_seed(seed)
        return [self.sample_batch(batch_size, g, split="val") for _ in range(n_batches)]


# ------------------------------------------- paper-verbatim formal generators
# VERBATIM port of the paper's exp4_expressiveness.py helpers + generator
# (alphabet {0:'(',1:')',2:'[',3:']'}; positives constructive; dyck2 negatives are
# SHUFFLED VALID words (H2), cycle3 negatives resampled while accidentally periodic;
# classes balanced by i%2 then shuffled).
def is_valid_dyck2(tokens) -> bool:
    stack = []
    for tok in tokens:
        if tok in (0, 2):
            stack.append(tok)
        elif tok in (1, 3):
            if not stack or stack[-1] != (tok - 1):
                return False
            stack.pop()
        else:
            return False
    return len(stack) == 0


def generate_valid_dyck2_word(seq_len: int, py_rng) -> list:
    assert seq_len % 2 == 0, "Dyck-2 length must be even"
    s, stack = [], []
    for pos in range(seq_len):
        remaining = seq_len - pos
        if len(stack) == remaining:
            open_tok = stack.pop()
            s.append(open_tok + 1)
        elif not stack or py_rng.random() < 0.55:
            open_tok = py_rng.choice((0, 2))
            stack.append(open_tok)
            s.append(open_tok)
        else:
            open_tok = stack.pop()
            s.append(open_tok + 1)
    return s


class FormalTaskGeneratorPV:
    """VERBATIM port of the paper's exp4 FormalTaskGenerator (first/parity/cycle3/
    dyck2). cycle3: binary membership in {w : w_t == w_{t-3} for all t >= 3}
    (period-3 strings over {0,1}), balanced 50/50 -- aligned with FormalTaskGenerator.
    dyck2: constructive balanced strings vs SHUFFLED VALID negatives (same symbol
    multiset, broken nesting -- audit H2; the pre-rewrite uniform-random negatives
    were trivially separable, so all committed dyck2 rows predate this)."""

    def __init__(self, task: str, seq_len: int = 64, vocab: int = 16):
        self.task = task
        self.seq_len = seq_len
        self.vocab = vocab

    def sample_batch(self, batch_size: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        py_rng = random.Random(seed)
        T = self.seq_len

        if self.task == "first":
            x = torch.randint(0, self.vocab, (batch_size, T), generator=g)
            x[:, 0] = torch.randint(0, 2, (batch_size,), generator=g)
            return x, x[:, 0].clone()

        if self.task == "parity":
            x = torch.randint(0, 2, (batch_size, T), generator=g)
            return x, (x.sum(dim=-1) % 2).long()

        if self.task == "cycle3":
            # FIX (M7): this was a DIFFERENT task from the paper's cycle3 (sum % 3 over
            # a 3-symbol alphabet). Aligned with FormalTaskGenerator.cycle3: binary
            # membership in {w : w_t == w_{t-3} for all t >= 3} (period-3 strings).
            xs, ys = [], []
            for i in range(batch_size):
                target_cls = i % 2
                while True:
                    if target_cls == 1:
                        head = [py_rng.randint(0, 1) for _ in range(3)]
                        row = [head[t % 3] for t in range(T)]      # w_t == w_{t-3} for t >= 3
                    else:
                        row = [py_rng.randint(0, 1) for _ in range(T)]
                        head = row[:3]
                        if all(row[t] == head[t % 3] for t in range(3, T)):
                            continue                               # accidentally periodic -> resample
                    break
                xs.append(row)
                ys.append(target_cls)
            perm = list(range(batch_size))
            py_rng.shuffle(perm)
            x_t = torch.tensor([xs[p] for p in perm], dtype=torch.long)
            y_t = torch.tensor([ys[p] for p in perm], dtype=torch.long)
            return x_t, y_t

        if self.task == "dyck2":
            xs, ys = [], []
            for i in range(batch_size):
                target_cls = i % 2
                if target_cls == 1:
                    word = generate_valid_dyck2_word(T, py_rng)
                else:
                    # FIX (M8): negatives were uniform random strings (trivially separable
                    # from local statistics). Now: shuffle a VALID word -- identical symbol
                    # multiset, broken nesting -- so discrimination requires structure.
                    word = generate_valid_dyck2_word(T, py_rng)
                    py_rng.shuffle(word)
                    while is_valid_dyck2(word):
                        py_rng.shuffle(word)
                xs.append(word)
                ys.append(target_cls)
            perm = list(range(batch_size))
            py_rng.shuffle(perm)
            return (torch.tensor([xs[p] for p in perm], dtype=torch.long),
                    torch.tensor([ys[p] for p in perm], dtype=torch.long))

        raise ValueError(f"Unknown formal task: {self.task}")

    def balanced_eval_batches(self, n_total: int = 2048, batch_size: int = 512, seed: int = 777):
        x, y = self.sample_batch(n_total, seed=seed)
        return [(x[i: i + batch_size], y[i: i + batch_size]) for i in range(0, n_total, batch_size)]
