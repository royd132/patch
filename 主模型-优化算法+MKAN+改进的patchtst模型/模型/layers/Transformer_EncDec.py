import torch
import torch.nn as nn
import torch.nn.functional as F




import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange


class CoherenceAttention(nn.Module):
    """
    Cross-Temporal Spectral Coherence Attention
    """

    def __init__(self, d_model, d_k, hidden_dim):
        super().__init__()
        self.d_k = d_k
        self.hidden_dim = hidden_dim
        self.scale = d_k**-0.5
        self.proj = nn.Linear(d_model, hidden_dim * 3)

        self.var_attn = nn.Parameter(torch.eye(d_model))
        self.var_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, coeffs):
        # coeffs: [B, N, T, D]
        B, N, T, D = (
            coeffs.shape
        )  # B: batch size, N: n_atoms, T: sequence length, D: n_vars

        qkv = self.proj(coeffs)
        qkv = qkv.reshape(B, N, T, self.hidden_dim, 3)
        q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]  # Each [B, N, T, n_heads]
        q, k = [rearrange(embed, "b n l d -> b n d l") for embed in (q, k)]
        v = rearrange(v, "b n l d -> b n d l")

        Q_fft = torch.fft.rfft(q, dim=2)  # [B*T, N, n_heads, K//2+1]
        K_fft = torch.fft.rfft(k, dim=2)

        P_xy = (Q_fft * K_fft.conj()).mean(dim=-2)
        P_xx = (Q_fft * Q_fft.conj()).mean(dim=-2)
        P_yy = (K_fft * K_fft.conj()).mean(dim=-2)

        coherence = P_xy.abs().pow(2) / (P_xx.abs() * P_yy.abs()).clamp(min=1e-6)

        time_attn = F.softmax(coherence / self.scale, dim=-1)
        time_attn = self.dropout(time_attn)

        # Apply attention to values (v)
        out_time = time_attn.unsqueeze(2) * v

        out_time = rearrange(out_time, "b nh hd l -> b l (nh hd)")
        var_attn = F.softmax(self.var_attn, dim=-1)  # [C, C]
        out_var = torch.einsum(
            "b l d, c c -> b l d", out_time, var_attn
        )  # Mix variables
        out_var = rearrange(out_var, "b l (nh hd) -> b l nh hd", nh=self.d_k)

        # Residual connection + MLP
        out = out_var + self.var_mlp(out_var)
        out = self.out_proj(out)
        return out.permute(0, 2, 1, 3)  # [B, T, N, d_model]


class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=2,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

        # 从 attention 获取 n_vars（即 d_k）
        self.n_vars = attention.d_k  # 假设 CoherenceAttention 有 d_k 属性

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x: [B * N, T, D]  ->  reshape to [B, N, T, D]
        B = x.shape[0] // self.n_vars
        N = self.n_vars
        T, D = x.shape[1], x.shape[2]

        # Reshape to [B, N, T, D]
        x_reshaped = x.view(B, N, T, D)

        # Pass to CoherenceAttention
        new_x = self.attention(x_reshaped)  # [B, T, N, D]

        # Reshape back to [B * N, T, D]
        new_x = new_x.permute(0, 2, 1, 3).reshape(B * N, T, D)

        # Standard residual connection
        x = x + self.dropout(new_x)
        x = self.norm1(x)

        # FFN
        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return x + y, None  # attn 为 None，因为 CoherenceAttention 不输出 attn



class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for i, (attn_layer, conv_layer) in enumerate(zip(self.attn_layers, self.conv_layers)):
                delta = delta if i == 0 else None
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, tau=tau, delta=None)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x
