import torch
from torch import nn
from torch.nn import functional as F

from main import FastCyclicAttention, make_attention


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, inputs):
        variance = inputs.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = inputs * torch.rsqrt(variance + self.eps).to(inputs.dtype)
        return normalized * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, inputs):
        return self.down(F.silu(self.gate(inputs)) * self.up(inputs))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        attention_type,
        dropout=0.0,
        causal=True,
        use_rope=True,
    ):
        super().__init__()
        self.attention_norm = RMSNorm(d_model)
        self.attention = make_attention(
            attention_type,
            d_model,
            n_heads,
            dropout=dropout,
            causal=causal,
            use_rope=use_rope,
        )
        self.feed_forward_norm = RMSNorm(d_model)
        self.feed_forward = SwiGLU(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, key_mask=None):
        inputs = inputs + self.dropout(
            self.attention(self.attention_norm(inputs), key_mask)
        )
        inputs = inputs + self.dropout(
            self.feed_forward(self.feed_forward_norm(inputs))
        )
        return inputs


class TransformerModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_sequence,
        num_classes=None,
        attention_type="mha",
        dropout=0.0,
        causal=True,
        tie_output=False,
        position_encoding="rope",
    ):
        super().__init__()
        if position_encoding not in {"both", "rope", "learned", "none"}:
            raise ValueError("position_encoding must be both, rope, learned, or none")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_sequence = max_sequence
        self.num_classes = num_classes
        self.position_encoding = position_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = (
            nn.Embedding(max_sequence, d_model)
            if position_encoding in {"both", "learned"}
            else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    attention_type,
                    dropout=dropout,
                    causal=causal,
                    use_rope=position_encoding in {"both", "rope"},
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.output = (
            nn.Linear(d_model, vocab_size, bias=False)
            if num_classes is None
            else nn.Linear(d_model, num_classes)
        )
        self.apply(self.initialize)
        for block in self.blocks:
            if isinstance(block.attention, FastCyclicAttention):
                block.attention.reset_anchor()
        if num_classes is None and tie_output:
            self.output.weight = self.token_embedding.weight

    def initialize(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def qk_parameter_count(self):
        return sum(block.attention.qk_parameter_count() for block in self.blocks)

    def forward(self, tokens, targets=None):
        batch, sequence = tokens.shape
        if sequence > self.max_sequence:
            raise ValueError("sequence is longer than max_sequence")
        hidden = self.token_embedding(tokens)
        if self.position_embedding is not None:
            positions = torch.arange(sequence, device=tokens.device)
            hidden = hidden + self.position_embedding(positions)[None]
        key_mask = None if self.num_classes is None else tokens.ne(0)[:, None, None, :]
        for block in self.blocks:
            hidden = block(hidden, key_mask)
        hidden = self.final_norm(hidden)
        if self.num_classes is None:
            logits = self.output(hidden)
            if targets is None:
                return logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            return logits, loss
        return self.output(hidden[:, 0])

    def update_fast_cycle(self):
        for block in self.blocks:
            if isinstance(block.attention, FastCyclicAttention):
                block.attention.update_gate()

    def fast_cycle_state(self):
        return [
            block.attention.gate_state()
            for block in self.blocks
            if isinstance(block.attention, FastCyclicAttention)
        ]


class PatchClassifier(nn.Module):
    def __init__(
        self,
        image_size,
        patch_size,
        channels,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        num_classes,
        attention_type="mha",
        dropout=0.0,
        position_encoding="rope",
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if position_encoding not in {"both", "rope", "learned", "none"}:
            raise ValueError("position_encoding must be both, rope, learned, or none")
        self.patch_size = patch_size
        self.patch_count = (image_size // patch_size) ** 2
        self.patch_embedding = nn.Conv2d(
            channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position_embedding = (
            nn.Parameter(torch.zeros(1, self.patch_count + 1, d_model))
            if position_encoding in {"both", "learned"}
            else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    attention_type,
                    dropout=dropout,
                    causal=False,
                    use_rope=position_encoding in {"both", "rope"},
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.output = nn.Linear(d_model, num_classes)
        self.apply(self.initialize)
        nn.init.normal_(self.class_token, std=0.02)
        if self.position_embedding is not None:
            nn.init.normal_(self.position_embedding, std=0.02)
        for block in self.blocks:
            if isinstance(block.attention, FastCyclicAttention):
                block.attention.reset_anchor()

    def initialize(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def qk_parameter_count(self):
        return sum(block.attention.qk_parameter_count() for block in self.blocks)

    def forward(self, images):
        patches = self.patch_embedding(images)
        patches = patches.flatten(2).transpose(1, 2)
        tokens = torch.cat(
            (self.class_token.expand(images.shape[0], -1, -1), patches), dim=1
        )
        if self.position_embedding is not None:
            tokens = tokens + self.position_embedding
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)
        return self.output(tokens[:, 0])

    def update_fast_cycle(self):
        for block in self.blocks:
            if isinstance(block.attention, FastCyclicAttention):
                block.attention.update_gate()

    def fast_cycle_state(self):
        return [
            block.attention.gate_state()
            for block in self.blocks
            if isinstance(block.attention, FastCyclicAttention)
        ]
