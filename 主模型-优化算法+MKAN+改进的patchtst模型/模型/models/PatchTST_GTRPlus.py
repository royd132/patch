import torch
from torch import nn

from models import PatchTST


class GTRPlus(nn.Module):
    """
    Global Temporal Retriever placed before PatchEmbedding.

    Input and output keep the same shape: [B, T, N]. This lets the existing
    PatchTST/CorrPatchNet pipeline run unchanged after global-cycle retrieval.
    """

    def __init__(self, seq_len, n_vars, global_cycle_len=24, kernel_size=3, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.n_vars = n_vars
        self.global_cycle_len = global_cycle_len

        self.global_embedding = nn.Parameter(torch.zeros(global_cycle_len, n_vars))
        nn.init.normal_(self.global_embedding, std=0.02)

        self.ref_proj = nn.Linear(1, 1)
        self.conv = nn.Conv2d(
            in_channels=n_vars,
            out_channels=n_vars,
            kernel_size=(2, kernel_size),
            padding=(0, kernel_size // 2),
            groups=n_vars,
            bias=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, start_index=0):
        b, t, n = x.shape
        if n != self.n_vars:
            raise ValueError(f"GTRPlus expected {self.n_vars} variables, got {n}.")

        idx = (torch.arange(t, device=x.device) + start_index) % self.global_cycle_len
        q = self.global_embedding.index_select(0, idx)
        q = self.ref_proj(q.unsqueeze(-1)).squeeze(-1)
        q = q.unsqueeze(0).expand(b, -1, -1)

        fused = torch.stack([x, q], dim=2).permute(0, 3, 2, 1)
        h = self.conv(fused).squeeze(2).permute(0, 2, 1)
        return x + self.dropout(h)


class Model(PatchTST.Model):
    """
    BBO-GTR+-CorrPatchNet backbone.

    Sequence order:
    normalized input -> GTRPlus -> PatchEmbedding -> CoherenceAttention encoder -> head.
    """

    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__(configs, patch_len=patch_len, stride=stride)
        global_cycle_len = getattr(configs, "global_cycle_len", 24)
        gtr_kernel = getattr(configs, "gtr_kernel", 3)
        self.block = GTRPlus(
            seq_len=configs.seq_len,
            n_vars=configs.enc_in,
            global_cycle_len=global_cycle_len,
            kernel_size=gtr_kernel,
            dropout=configs.dropout,
        )
