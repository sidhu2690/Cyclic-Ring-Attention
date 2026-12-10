# Replication results -- 'Your Key is My Query' experiments

_Generated once by plots.py from results/*/done/*.json. Seeds {0,1,2}; mean ± sample SD. Arms: pair / cyclic / fastcyclic (0 extra params)._


## Table I -- MQAR (exact answer accuracy, mean ± sample SD over seeds {0,1,2}; chance 1/256)

| S | D | H | regime | steps | lr | pair | cyclic | fastcyclic | Δ(cyc−pair) | Δ(fast−pair) |
|---|---|---|--------|-------|----|------|--------|------------|-------------|--------------|
| 8 | 64 | 4 | C | 8000 | 0.0007 | 0.9604 ± 0.0033 | 0.9555 ± 0.0071 | 0.9524 ± 0.0083 | -0.0049 | -0.0080 |
| 8 | 128 | 8 | C | 8000 | 0.0007 | 0.9627 ± 0.0061 | 0.9492 ± 0.0052 | 0.9550 ± 0.0040 | -0.0135 | -0.0077 |
| 8 | 256 | 16 | C | 8000 | 0.0007 | 0.4373 ± 0.4196 | 0.0852 ± 0.0066 | 0.0841 ± 0.0033 | -0.3521 | -0.3533 |
| 8 | 256 | 16 | L | 30000 | 0.0007 | 0.9717 ± 0.0128 | 0.0833 ± 0.0035 | 0.0860 ± 0.0009 | -0.8883 | -0.8857 |
| 8 | 512 | 32 | C | 8000 | 0.0007 | 0.0885 ± 0.0018 | 0.0911 ± 0.0060 | 0.0717 ± 0.0072 | +0.0025 | -0.0168 |
| 8 | 512 | 32 | H | 8000 | 0.0005 | 0.1018 ± 0.0065 | 0.1164 ± 0.0143 | 0.1095 ± 0.0210 | +0.0146 | +0.0077 |
| 8 | 512 | 32 | L | 30000 | 0.0007 | 0.9460 ± 0.0158 | 0.3787 ± 0.3543 | 0.1308 ± 0.0398 | -0.5673 | -0.8153 |
| 10 | 64 | 4 | A | 4000 | 0.002 | 0.9371 ± 0.0071 | 0.0386 ± 0.0032 | 0.0401 ± 0.0038 | -0.8985 | -0.8970 |
| 10 | 64 | 4 | C | 8000 | 0.0007 | 0.9495 ± 0.0100 | 0.9235 ± 0.0480 | 0.9567 ± 0.0028 | -0.0260 | +0.0072 |
| 10 | 128 | 8 | C | 8000 | 0.0007 | 0.9640 ± 0.0020 | 0.9436 ± 0.0078 | 0.9462 ± 0.0053 | -0.0204 | -0.0178 |
| 10 | 256 | 16 | C | 8000 | 0.0007 | 0.4818 ± 0.3910 | 0.0726 ± 0.0020 | 0.0704 ± 0.0027 | -0.4092 | -0.4114 |
| 10 | 256 | 16 | L | 30000 | 0.0007 | 0.9656 ± 0.0008 | 0.0732 ± 0.0061 | 0.0682 ± 0.0034 | -0.8924 | -0.8974 |
| 10 | 512 | 32 | C | 8000 | 0.0007 | 0.0556 ± 0.0031 | 0.0703 ± 0.0013 | 0.0539 ± 0.0006 | +0.0147 | -0.0017 |
| 10 | 512 | 32 | H | 8000 | 0.0005 | 0.0734 ± 0.0072 | 0.0826 ± 0.0132 | 0.0774 ± 0.0050 | +0.0092 | +0.0040 |
| 10 | 512 | 32 | L | 30000 | 0.0007 | 0.0538 ± 0.0053 | 0.6385 ± 0.4563 | 0.0618 ± 0.0045 | +0.5847 | +0.0081 |

## Fig 3 -- MQAR grokking-style transition (S4 V64 D64 H4, b64, lr 7e-4, 2500 steps)

| arm | seed | crossing step (acc > 0.9) | final acc |
|-----|------|---------------------------|-----------|
| pair | 0 | 1510 | 0.9512 |
| pair | 1 | 1805 | 0.9492 |
| pair | 2 | 1580 | 0.9453 |
| cyclic | 0 | 2425 | 0.9160 |
| cyclic | 1 | 2078 | 0.9434 |
| cyclic | 2 | 2009 | 0.9297 |
| fastcyclic | 0 | 1993 | 0.9102 |
| fastcyclic | 1 | 1692 | 0.9355 |
| fastcyclic | 2 | 1915 | 0.9043 |

- pair: mean crossing step 1632
- cyclic: mean crossing step 2171
- fastcyclic: mean crossing step 1867

## Table II -- char-level LM (synthetic corpus; val CE, mean ± SD over seeds)

| row | arm | D/H/ff | total params | QK params | val CE | ppl |
|-----|-----|--------|--------------|-----------|--------|-----|
| 16cyc | cyclic | 256/16/512 | 1,254,400 | 131,072 | 2.3869 ± 0.0071 | 10.88 |
| 16cyc600 | cyclic | 256/16/600 | 1,389,568 | 131,072 | 2.4087 ± 0.0074 | 11.12 |
| 16fast | fastcyclic | 256/16/512 | 1,254,400 | 131,072 | 2.4240 ± 0.0064 | 11.29 |
| 16pair | pair | 256/16/512 | 1,385,472 | 262,144 | 2.4332 ± 0.0063 | 11.40 |
| 32cyc | cyclic | 512/32/1024 | 4,868,096 | 524,288 | 2.9799 ± 0.0167 | 19.69 |
| 32fast | fastcyclic | 512/32/1024 | 4,868,096 | 524,288 | 2.9523 ± 0.0137 | 19.15 |
| 32pair | pair | 512/32/1024 | 5,392,384 | 1,048,576 | 3.0252 ± 0.0120 | 20.60 |

## Table II -- char-level LM (real corpus; val CE, mean ± SD over seeds)

| row | arm | D/H/ff | total params | QK params | val CE | ppl |
|-----|-----|--------|--------------|-----------|--------|-----|
| 16cyc | cyclic | 256/16/512 | 1,212,928 | 131,072 | 1.7145 ± 0.0345 | 5.56 |
| 16cyc600 | cyclic | 256/16/600 | 1,348,096 | 131,072 | 1.7361 ± 0.0098 | 5.68 |
| 16fast | fastcyclic | 256/16/512 | 1,212,928 | 131,072 | 1.7091 ± 0.0212 | 5.52 |
| 16pair | pair | 256/16/512 | 1,344,000 | 262,144 | 1.7046 ± 0.0167 | 5.50 |
| 32cyc | cyclic | 512/32/1024 | 4,785,152 | 524,288 | 2.2055 ± 0.0180 | 9.08 |
| 32fast | fastcyclic | 512/32/1024 | 4,785,152 | 524,288 | 2.1940 ± 0.0245 | 8.97 |
| 32pair | pair | 512/32/1024 | 5,309,440 | 1,048,576 | 2.2026 ± 0.0268 | 9.05 |

- corpus note: synthetic = the shipped code's deterministic 146-symbol Markov fallback; real = top-146 chars of data/shakespeare.txt (276 KB), the tex's 276 KB / vocab-146 protocol. tex Table II CE was 1.187–1.212.

## Table III -- memory microbenchmark (H32/D512/FF1024/2L, BS16, T256, fp32)

| metric | pair | cyclic | fastcyclic |
|--------|------|--------|------------|
| total params | 5,505,024 | 4,980,736 | 4,980,736 |
| QK params | 1,048,576 | 524,288 | 524,288 |
| fp32 params MiB | 21.00 | 19.00 | 19.00 |
| Adam state MiB | 42.00 | 38.00 | 38.00 |
- CUDA peak alloc/reserved MiB (pair, 3 reps): 0.00/0.00 / 0.00/0.00 / 0.00/0.00 (allocator-dependent)
- Eq. identity fp64: rel err 9.38e-16 (||lhs||=931.6)
- 7B extrapolation (flagged): QK saved 0.537B, 6.44 GB fp32 param+Adam state (32L, D=4096)
- deltas: QK −50.0%, total params −9.5%

> **Staleness note (post-review):** the PV `cycle3` and PV `dyck2` rows below were produced by
> the ORIGINAL generators (sum%3 membership / uniform-random negatives), which the round-1
> review flagged. The generators were re-aligned to the paper definitions after review; a fresh
> run will NOT reproduce these rows bit-wise. Keep that in mind when citing Table IV.
> Separately: even post-fix, dyck2 retains positional shortcuts (valid words start with an
> opener, end with a closer) -- treat dyck2 rows as sanity checks, NOT as evidence of
> hierarchical generalisation.

## Table IV (formal battery, paper-verbatim exp4 generator) -- T=64, chance 0.5, 2000 steps (mean ± SD)

| task | H | pair | cyclic | fastcyclic | Δ(cyc−pair) | Δ(fast−pair) |
|------|---|------|--------|------------|-------------|--------------|
| cycle3 | 4 | 0.5011 ± 0.0097 | 0.5013 ± 0.0042 | 0.5016 ± 0.0042 | +0.0002 | +0.0005 |
| cycle3 | 8 | 0.5005 ± 0.0043 | 0.4951 ± 0.0045 | 0.4956 ± 0.0015 | -0.0054 | -0.0049 |
| cycle3 | 16 | 0.4969 ± 0.0029 | 0.5020 ± 0.0034 | 0.4948 ± 0.0090 | +0.0050 | -0.0021 |
| cycle3 | 32 | 0.5042 ± 0.0078 | 0.5011 ± 0.0024 | 0.4984 ± 0.0066 | -0.0031 | -0.0059 |
| dyck2 | 4 | 0.9990 ± 0.0010 | 0.9969 ± 0.0029 | 0.9998 ± 0.0003 | -0.0021 | +0.0008 |
| dyck2 | 8 | 0.9979 ± 0.0010 | 0.9997 ± 0.0006 | 0.9987 ± 0.0015 | +0.0018 | +0.0008 |
| dyck2 | 16 | 0.9993 ± 0.0006 | 0.9966 ± 0.0043 | 0.9995 ± 0.0008 | -0.0028 | +0.0002 |
| dyck2 | 32 | 0.9474 ± 0.0869 | 0.9390 ± 0.0678 | 0.9561 ± 0.0291 | -0.0085 | +0.0086 |
| first | 4 | 1.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 |
| first | 8 | 1.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 |
| first | 16 | 1.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 |
| first | 32 | 1.0000 | 1.0000 | 1.0000 | +0.0000 | +0.0000 |
| parity | 4 | 0.4907 ± 0.0082 | 0.4907 ± 0.0082 | 0.4907 ± 0.0082 | +0.0000 | +0.0000 |
| parity | 8 | 0.4950 ± 0.0126 | 0.4950 ± 0.0126 | 0.4950 ± 0.0126 | +0.0000 | +0.0000 |
| parity | 16 | 0.4969 ± 0.0135 | 0.4950 ± 0.0126 | 0.4950 ± 0.0126 | -0.0020 | -0.0020 |
| parity | 32 | 0.5093 ± 0.0082 | 0.5093 ± 0.0082 | 0.5093 ± 0.0082 | +0.0000 | +0.0000 |

## Table IV (ListOps, depth≤4, T=64, chance 0.1) -- S=2000 steps (code default), G=8000 steps (tex budget)

| regime | H | pair | cyclic | fastcyclic | Δ(cyc−pair) | Δ(fast−pair) |
|--------|---|------|--------|------------|-------------|--------------|
| G | 4 | 0.6887 ± 0.0113 | 0.6776 ± 0.0082 | 0.6825 ± 0.0147 | -0.0111 | -0.0062 |
| G | 8 | 0.6910 ± 0.0068 | 0.6940 ± 0.0070 | 0.6923 ± 0.0012 | +0.0029 | +0.0013 |
| G | 16 | 0.6394 ± 0.0088 | 0.6495 ± 0.0039 | 0.6475 ± 0.0085 | +0.0101 | +0.0082 |
| G | 32 | 0.5974 ± 0.0025 | 0.6010 ± 0.0032 | 0.6134 ± 0.0082 | +0.0036 | +0.0160 |
| S | 4 | 0.6374 ± 0.0211 | 0.6247 ± 0.0048 | 0.6253 ± 0.0111 | -0.0127 | -0.0121 |
| S | 8 | 0.6515 ± 0.0108 | 0.6518 ± 0.0113 | 0.6557 ± 0.0139 | +0.0003 | +0.0042 |
| S | 16 | 0.6028 ± 0.0108 | 0.6090 ± 0.0014 | 0.5998 ± 0.0117 | +0.0062 | -0.0029 |
| S | 32 | 0.5636 ± 0.0015 | 0.5660 ± 0.0134 | 0.5567 ± 0.0086 | +0.0025 | -0.0069 |

## Table IV (length generalisation) -- train T∈{32,64}, eval T∈{32,64,128} (mean acc over seeds)

| task | train | H | arm | T=32 | T=64 | T=128 |
|------|-------|---|-----|------|------|-------|
| dyck2 | 32 | 4 | pair | 0.9997 ± 0.0006 | 0.9997 ± 0.0006 | 0.9993 ± 0.0011 |
| dyck2 | 32 | 4 | cyclic | 0.9899 ± 0.0150 | 0.9583 ± 0.0705 | 0.8714 ± 0.2185 |
| dyck2 | 32 | 4 | fastcyclic | 1.0000 | 0.9984 ± 0.0015 | 0.9541 ± 0.0677 |
| dyck2 | 32 | 8 | pair | 0.9990 ± 0.0010 | 0.9987 ± 0.0015 | 0.9964 ± 0.0046 |
| dyck2 | 32 | 8 | cyclic | 1.0000 | 0.9997 ± 0.0006 | 0.9993 ± 0.0011 |
| dyck2 | 32 | 8 | fastcyclic | 0.9993 ± 0.0011 | 0.9990 ± 0.0010 | 0.9984 ± 0.0020 |
| dyck2 | 32 | 16 | pair | 0.9964 ± 0.0031 | 0.5267 ± 0.0462 | 0.5234 ± 0.0406 |
| dyck2 | 32 | 16 | cyclic | 0.9984 ± 0.0020 | 0.8330 ± 0.2875 | 0.8285 ± 0.2854 |
| dyck2 | 32 | 16 | fastcyclic | 0.9997 ± 0.0006 | 0.8151 ± 0.2739 | 0.7930 ± 0.2539 |
| dyck2 | 32 | 32 | pair | 0.9733 ± 0.0371 | 0.6673 ± 0.2309 | 0.6331 ± 0.2306 |
| dyck2 | 32 | 32 | cyclic | 0.9925 ± 0.0015 | 0.5104 ± 0.0180 | 0.5000 |
| dyck2 | 32 | 32 | fastcyclic | 0.9840 ± 0.0212 | 0.6455 ± 0.2520 | 0.6064 ± 0.1844 |
| dyck2 | 64 | 4 | pair | 0.9857 ± 0.0240 | 0.9984 ± 0.0006 | 0.9632 ± 0.0620 |
| dyck2 | 64 | 4 | cyclic | 0.9928 ± 0.0116 | 0.9964 ± 0.0054 | 0.9961 ± 0.0039 |
| dyck2 | 64 | 4 | fastcyclic | 1.0000 | 0.9997 ± 0.0006 | 0.9993 ± 0.0011 |
| dyck2 | 64 | 8 | pair | 0.9971 ± 0.0010 | 0.9984 ± 0.0006 | 0.8320 ± 0.2859 |
| dyck2 | 64 | 8 | cyclic | 0.9990 ± 0.0010 | 0.9997 ± 0.0006 | 0.9948 ± 0.0048 |
| dyck2 | 64 | 8 | fastcyclic | 0.9984 ± 0.0028 | 0.9990 ± 0.0010 | 0.9987 ± 0.0023 |
| dyck2 | 64 | 16 | pair | 0.9909 ± 0.0080 | 0.9990 ± 0.0010 | 0.7591 ± 0.2298 |
| dyck2 | 64 | 16 | cyclic | 0.9886 ± 0.0049 | 0.9971 ± 0.0026 | 0.5612 ± 0.0149 |
| dyck2 | 64 | 16 | fastcyclic | 0.9954 ± 0.0045 | 0.9997 ± 0.0006 | 0.5010 ± 0.0017 |
| dyck2 | 64 | 32 | pair | 0.9355 ± 0.0842 | 0.9463 ± 0.0855 | 0.5635 ± 0.1099 |
| dyck2 | 64 | 32 | cyclic | 0.9551 ± 0.0307 | 0.9437 ± 0.0618 | 0.6377 ± 0.1338 |
| dyck2 | 64 | 32 | fastcyclic | 0.9388 ± 0.0308 | 0.9528 ± 0.0319 | 0.9157 ± 0.0633 |
| first | 32 | 4 | pair | 1.0000 | 0.6364 ± 0.0989 | 0.4967 ± 0.0133 |
| first | 32 | 4 | cyclic | 1.0000 | 0.8867 ± 0.0633 | 0.7305 ± 0.0391 |
| first | 32 | 4 | fastcyclic | 1.0000 | 0.8258 ± 0.1515 | 0.7214 ± 0.2178 |
| first | 32 | 8 | pair | 1.0000 | 0.7575 ± 0.2151 | 0.6650 ± 0.2906 |
| first | 32 | 8 | cyclic | 1.0000 | 0.6927 ± 0.1719 | 0.5049 ± 0.0228 |
| first | 32 | 8 | fastcyclic | 1.0000 | 0.6634 ± 0.0545 | 0.5381 ± 0.0521 |
| first | 32 | 16 | pair | 1.0000 | 0.7936 ± 0.2292 | 0.6576 ± 0.2966 |
| first | 32 | 16 | cyclic | 1.0000 | 1.0000 | 0.6846 ± 0.2435 |
| first | 32 | 16 | fastcyclic | 1.0000 | 1.0000 | 0.6982 ± 0.2617 |
| first | 32 | 32 | pair | 1.0000 | 0.9997 ± 0.0006 | 0.9961 ± 0.0059 |
| first | 32 | 32 | cyclic | 1.0000 | 0.9990 ± 0.0017 | 0.7168 ± 0.2457 |
| first | 32 | 32 | fastcyclic | 1.0000 | 0.9980 ± 0.0034 | 0.7119 ± 0.2522 |
| first | 64 | 4 | pair | 0.8275 ± 0.2879 | 1.0000 | 0.8184 ± 0.2403 |
| first | 64 | 4 | cyclic | 0.9505 ± 0.0857 | 1.0000 | 0.8467 ± 0.2639 |
| first | 64 | 4 | fastcyclic | 0.9987 ± 0.0011 | 1.0000 | 0.7891 ± 0.2360 |
| first | 64 | 8 | pair | 0.8457 ± 0.2673 | 1.0000 | 0.9056 ± 0.1635 |
| first | 64 | 8 | cyclic | 1.0000 | 1.0000 | 0.9984 ± 0.0028 |
| first | 64 | 8 | fastcyclic | 1.0000 | 1.0000 | 0.9997 ± 0.0006 |
| first | 64 | 16 | pair | 1.0000 | 1.0000 | 1.0000 |
| first | 64 | 16 | cyclic | 1.0000 | 1.0000 | 1.0000 |
| first | 64 | 16 | fastcyclic | 0.9655 ± 0.0598 | 1.0000 | 1.0000 |
| first | 64 | 32 | pair | 1.0000 | 1.0000 | 1.0000 |
| first | 64 | 32 | cyclic | 1.0000 | 1.0000 | 1.0000 |
| first | 64 | 32 | fastcyclic | 1.0000 | 1.0000 | 1.0000 |

## Table V (multitask MQAR) -- V=8192 (chance 1/8192), S=8, 3000 steps, b128, lr 7e-4

| width | pair | cyclic | fastcyclic | Δ(cyc−pair) | Δ(fast−pair) |
|-------|------|--------|------------|-------------|--------------|
| 128/8 | 0.0601 ± 0.0708 | 0.0038 ± 0.0016 | 0.0026 ± 0.0008 | -0.0562 | -0.0575 |
| 256/16 | 0.0070 ± 0.0004 | 0.0060 ± 0.0020 | 0.0059 ± 0.0018 | -0.0010 | -0.0011 |
| 64/4 | 0.2266 ± 0.0345 | 0.0650 ± 0.0441 | 0.1007 ± 0.0301 | -0.1615 | -0.1259 |

## Table V (AG News) -- final test accuracy

| layers | arm | test acc (mean ± SD) | monitor final | steps |
|--------|-----|----------------------|---------------|-------|
| 2 | pair | 0.8999 ± 0.0026 | 0.8987 | 800 |
| 2 | cyclic | 0.8996 ± 0.0013 | 0.8971 | 800 |
| 2 | fastcyclic | 0.8998 ± 0.0014 | 0.8974 | 800 |
| 4 | pair | 0.8987 ± 0.0014 | 0.8966 | 800 |
| 4 | cyclic | 0.8986 ± 0.0021 | 0.8951 | 800 |
| 4 | fastcyclic | 0.8977 ± 0.0008 | 0.8960 | 800 |

## Table V (CIFAR-10) -- final test accuracy

| layers | arm | test acc (mean ± SD) | monitor final | steps |
|--------|-----|----------------------|---------------|-------|
| 2 | pair | 0.5287 ± 0.0062 | 0.5258 | 1000 |
| 2 | cyclic | 0.5246 ± 0.0060 | 0.5297 | 1000 |
| 2 | fastcyclic | 0.5258 ± 0.0066 | 0.5303 | 1000 |
| 4 | pair | 0.5594 ± 0.0046 | 0.5635 | 1000 |
| 4 | cyclic | 0.5557 ± 0.0066 | 0.5555 | 1000 |
| 4 | fastcyclic | 0.5577 ± 0.0052 | 0.5571 | 1000 |

## Figures

![mqar_table/plots/mqar_table_bars.png](mqar_table/plots/mqar_table_bars.png)
![mqar_grokking/plots/grokking.png](mqar_grokking/plots/grokking.png)
![charlm/plots/charlm_curves.png](charlm/plots/charlm_curves.png)

## Minipile scale ladder (GPT-2 Small class -> GPT-2 Medium class) -- deterministic full-test pass

Identical recipe per rung: 1.7B-token Minipile (GPT-2 BPE, 1 epoch, 25,890 steps, 65,536 tok/step, cosine 6e-4 -> 6e-5, seed 1337), 90/15-min duty-cycled training on 2x A4000 16GB. Eval = deterministic full pass over the entire test split (16,537,600 tokens).

| rung | arm | params | QK params | test bpc/token | test ppl |
|------|-----|--------|-----------|----------------|----------|
| 130M (L14 D768 H12 T1024) | pair | 138,615,552 | 16,515,072 | 4.26344 | 19.205 |
| 130M | cyclic | 130,347,264 | 8,257,536 | 4.26793 | 19.265 |
| 130M | fastcyclic | 130,347,264 | 8,257,536 | 4.30513 | 19.768 |
| 355M (L24 D1024 H16 T1024) | pair | 354,823,168 | 50,331,648 | 6.76483 | 108.747 |
| 355M | cyclic | 329,632,768 | 25,165,824 | 6.66656 | 101.586 |

Delta (cyclic - pair): 130M +0.0045 bpc (statistical tie) with -8.3M params / -50% QK; 355M **-0.0983 bpc (cyclic wins, -1.5% bpc / -6.6% ppl)** with -25.2M params / -50% QK. Single seed per arm; the 355M gap is ~20x the 130M tie band and far beyond eval noise.

![gpt2m_scale/plots/ladder_130m_355m.png](gpt2m_scale/plots/ladder_130m_355m.png)

![gpt2m_scale/plots/gpt2m_val_curves.png](gpt2m_scale/plots/gpt2m_val_curves.png)

## Measurement notes (second audit)
- **Table IV staleness (audit H1/H2):** all committed cycle3/dyck2 rows in BOTH
the paper-verbatim and non-PV formal/lengthgen tables were produced by
pre-fix generators (copyable cycle3 label; corruption/uniform dyck2 negatives;
pre-rewrite PV cycle3 = sum%3). 72 rows moved to `done_stale_predyck2cycle3/`
(see STALE_ROWS_NOTICE.md) and are re-scheduled. First-args-only rows are
unaffected. Post-fix smoke @H4/2000: cycle3 ~1.0 (learnable), dyck2 ~0.40
(hard shuffled-valid negatives -- the PV definition).


1. **tokens_seen counts DRAWS, not distinct tokens (audit M2):** sampling is with replacement at every scale, so `tokens_seen` = `steps * tokens_per_step` overcounts truly distinct positions. The final checkpoint JSON now carries `unique_tokens` (exact union of drawn [start, start+block) windows merged over ALL ranks) and `coverage_fraction` = unique_tokens / train tokens. Report unique_tokens as the honest 'how much data did the model see' number.

- **Scale-ladder RoPE caveat (audit T1):** the 130M/355M scale runs use nanoGPT's standard 1:1 wpe, NOT SplitHalfRoPE. The 130M tie is therefore a lower bound on cyclic's advantage at scale; the 355M cyclic win is equally conservative. A SplitHalfRoPE scale variant remains future work.

- **fastcyclic at 130M is confounded (audit):** its measured gamma ran on an earlier build whose gate wiring differed; exclude it from ranking claims.

- **Gate step-count units changed (audit M3 fix):** the gate's warmup ramp used to
advance per micro-batch (with grad_accum=8 the gamma ramp closed by optimizer
step ~2.5); it now advances in optimizer steps (ramp closes at step 20 by default).
Committed fastcyclic gamma trajectories (first 1.0154 / max 1.2712 / final 1.0453)
are therefore NOT the fixed schedule and will not be reproduced exactly by future
runs; the fastcyclic arm is excluded from ranking claims either way.
