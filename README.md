# Cyclic-Ring-Attention

[![arXiv](https://img.shields.io/badge/arXiv-2611.38680-b31b1b.svg)](https://arxiv.org/abs/2611.38680)

**An implementation of Cross-Head Cyclic Ring Attention**, based on the work:

**Your Query is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings**

**Author:** Sidharth S. S.

**Paper:** [arXiv:2611.38680](https://arxiv.org/abs/2611.38680)

<img width="790" height="353" alt="Cyclic Ring Attention" src="https://github.com/user-attachments/assets/787832ff-28fe-4b82-af0c-f6e107c9a376" />

## Overview

Cyclic-Ring-Attention implements an alternative parameterisation of multi-head self-attention that reduces the number of Query and Key projection parameters by **50%**.

In conventional multi-head attention, every head maintains independent Query and Key projection matrices. However, Query and Key projections interact through their product when computing attention scores. This creates redundancy in their parameterisation.

Instead of learning independent Query and Key projections for every head, the cyclic-ring construction uses a single projection per head and shares these projections across neighbouring heads through a cyclic arrangement.

This reduces the Query-Key parameter count by half while retaining the ability to compute attention scores across all heads.

## The Core Idea

### Conventional Multi-Head Attention

For each head $(h)$, conventional attention independently computes:

$$
Q_h = XW_h^Q
$$

$$
K_h = XW_h^K
$$

The attention scores are then calculated as:

$$
S_h = \frac{Q_hK_h^T}{\sqrt{d_k}}
$$

Each head therefore requires two independent projection matrices:

- Query projection: $(W_h^Q)$
- Key projection: $(W_h^K)$

For $(H)$ heads, this requires $(2H)$ projection matrices.

### Cross-Head Cyclic Ring Attention

In the cyclic construction, each head has only one projection matrix, $(W_h)$.

The Query and Key representations are formed using neighbouring projections in a cyclic ring:

$$
Q_h = XW_h
$$

$$
K_h = XW_{(h+1)\bmod H}
$$

The attention score becomes:

$$
S_h =
\frac{
(XW_h)(XW_{(h+1)\bmod H})^T
}{
\sqrt{d_k}
}
$$

The final head connects back to the first head, completing the cyclic structure.

Consequently, every projection participates in two neighbouring head interactions, eliminating the need for separate Query and Key projection matrices.

## Parameter Reduction

For a model with \(H\) attention heads and head dimension \(d_k\):

| Architecture | Q/K Parameters |
|---|---:|
| Conventional Multi-Head Attention | $2 \times H \times d_{\text{model}} \times d_k$ |
| Cyclic-Ring Attention | $H \times d_{\text{model}} \times d_k$ |

This gives a **50% reduction in Query-Key projection parameters**, without introducing additional projection parameters.

## Reference

This repository implements the method described in:

**Sidharth S. S. (2026). Your Query is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings.**

[Read the paper on arXiv](https://arxiv.org/abs/2611.38680).

## Citation

If you use this implementation or build upon the proposed method, please cite:

```bibtex
@misc{sidharth2026yourqueryismykey,
  author        = {Sidharth S. S.},
  title         = {Your Query is My Key: Halving Attention
                   Parameters via Cross-Head Cyclic Rings},
  year          = {2026},
  eprint        = {2611.38680},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.38680}
}
```

## Replication of the Section VII Experiments

The folder [`Your_Query_is_My_Key/`](Your_Query_is_My_Key/) contains a full re-run of every experiment in the paper:

- MQAR grid
- Grokking figure
- Character-level language modelling (charLM)
- Memory microbenchmarks
- Expressiveness battery
- Multitask AG-News / CIFAR-10

Experiments were conducted on **2× RTX A4000**, using three experimental arms:

- Pair
- Cyclic
- FastCyclic

Each experiment uses seeds `{0, 1, 2}`, with FastCyclicAttention added as a third experimental arm.
