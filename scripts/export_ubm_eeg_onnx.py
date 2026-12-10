"""Export EEG-sliced Meta FAIR facebook/universal-brain-xtiny encoder to ONNX (CPU-only).

Slices ONLY the EEG input tokenizer + shared 6-layer TitanTransformer encoder
(1.82M params / ~7.3 MB FP32, dropping 44.3M unused MEG/iEEG/fMRI/fNIRS weights),
exposes both global/token embeddings and real last-layer multi-head self-attention,
and verifies numerical parity against a PyTorch reference implementation across
64ch, 19ch, 16ch, and 4ch montages.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = Path(os.environ.get("UBM_CKPT_DIR", REPO_ROOT / "ckpt-xtiny"))
OUT_ONNX = REPO_ROOT / "public" / "models" / "ubm-xtiny-eeg.onnx"
OUT_META = REPO_ROOT / "public" / "models" / "ubm-xtiny-eeg.meta.json"

INVALID_POS = -0.1  # neuralset.extractors.ChannelPositions.INVALID_VALUE
PATCH_SIZE = 100    # 0.5s at 200Hz
N_TIME_PATCHES = 16 # 8.0s window = 1600 samples
DIM = 128
DEPTH = 6
HEADS = 2
HEAD_DIM = DIM // HEADS
FFN_HIDDEN = 512
N_REGISTERS = 4
NORM_EPS = 1e-5
COORD_SCALE = 5.0


def load_eeg_state_dict(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    path = ckpt_dir / "model.safetensors"
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if k.startswith("encoder.") or k == "register_tokens" or k.startswith("tokenizers.eeg."):
                state[k] = f.get_tensor(k).float()
    assert len(state) == 78, f"Expected 78 EEG+encoder tensors, got {len(state)}"
    return state


# ---------------------------------------------------------------------------
# 1. Exact PyTorch Reference (native PyTorch GroupNorm / RMSNorm / SDPA / SiLU)
# ---------------------------------------------------------------------------
class ReferenceConvStackPatchCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=9, stride=5, padding=4),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.proj = nn.Linear(256, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        tokens = self.layers(x.reshape(-1, 1, x.shape[-1])).flatten(1)
        return self.proj(tokens).unflatten(0, lead)


class ReferenceBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.wq = nn.Linear(DIM, DIM, bias=False)
        self.wk = nn.Linear(DIM, DIM, bias=False)
        self.wv = nn.Linear(DIM, DIM, bias=False)
        self.wo = nn.Linear(DIM, DIM, bias=False)
        self.ffn_norm = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.w1 = nn.Linear(DIM, FFN_HIDDEN, bias=False)
        self.w2 = nn.Linear(FFN_HIDDEN, DIM, bias=False)
        self.w3 = nn.Linear(DIM, FFN_HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        xn = self.attention_norm(x)
        q = self.wq(xn).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.wk(xn).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.wv(xn).view(b, n, HEADS, HEAD_DIM).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        h = x + self.wo(attn.transpose(1, 2).reshape(b, n, DIM))
        hn = self.ffn_norm(h)
        return h + self.w2(F.silu(self.w1(hn)) * self.w3(hn))


class ReferenceUniversalBrainEegEncoder(nn.Module):
    """Verbatim PyTorch implementation of neuraltrain's PretrainedEncoder(device='eeg')."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.input_proj = ReferenceConvStackPatchCnn()
        self.register_buffer("space_frequencies", state["tokenizers.eeg.encoder_pos_embeds.space.frequencies"].clone())
        self.space_unknown = nn.Parameter(state["tokenizers.eeg.encoder_pos_embeds.space.unknown"].clone())
        self.register_buffer("time_omega", state["tokenizers.eeg.encoder_pos_embeds.time.omega"].clone())
        self.modality_embed = nn.Parameter(state["tokenizers.eeg.encoder_modality_embed"].clone())
        self.register_tokens = nn.Parameter(state["register_tokens"].clone())
        self.layers = nn.ModuleList([ReferenceBlock() for _ in range(DEPTH)])
        self.norm = nn.RMSNorm(DIM, eps=NORM_EPS)
        self._load_weights(state)

    def _load_weights(self, state: dict[str, torch.Tensor]) -> None:
        # Load input_proj
        ip_map = {
            k.removeprefix("tokenizers.eeg.input_proj.module."): v
            for k, v in state.items()
            if k.startswith("tokenizers.eeg.input_proj.module.")
        }
        self.input_proj.load_state_dict(ip_map, strict=True)
        # Load transformer layers
        for i in range(DEPTH):
            p = f"encoder.layers.{i}."
            blk = self.layers[i]
            blk.attention_norm.weight.data.copy_(state[p + "attention_norm.weight"])
            blk.wq.weight.data.copy_(state[p + "attention.wq.weight"])
            blk.wk.weight.data.copy_(state[p + "attention.wk.weight"])
            blk.wv.weight.data.copy_(state[p + "attention.wv.weight"])
            blk.wo.weight.data.copy_(state[p + "attention.wo.weight"])
            blk.ffn_norm.weight.data.copy_(state[p + "ffn_norm.weight"])
            blk.w1.weight.data.copy_(state[p + "feed_forward.w1.weight"])
            blk.w2.weight.data.copy_(state[p + "feed_forward.w2.weight"])
            blk.w3.weight.data.copy_(state[p + "feed_forward.w3.weight"])
        self.norm.weight.data.copy_(state["encoder.norm.weight"])

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, 1600), channel_positions: (B, C, 3)
        b, c, s = x.shape
        t = s // PATCH_SIZE
        patches = x.reshape(b, c, t, PATCH_SIZE)
        tokens = self.input_proj(patches)  # (B, C, T, 128)

        # Space positional embedding (exact _ChannelPositionEmbeddingModule)
        invalid = (channel_positions == INVALID_POS).all(dim=-1)
        angles = 2.0 * math.pi * COORD_SCALE * channel_positions.unsqueeze(-1) * self.space_frequencies
        space_pe = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(2)[..., :DIM]
        space_pe = space_pe.masked_fill(invalid.unsqueeze(-1), 0.0)
        unknown = (channel_positions == 0.0).all(dim=-1).unsqueeze(-1)
        space_pe = torch.where(unknown, self.space_unknown, space_pe)
        tokens = tokens + space_pe.unsqueeze(2)

        # Time positional embedding (exact _TimeInSecondsEmbeddingModule, token_time="center")
        token_freq = 200.0 / PATCH_SIZE  # 2.0 Hz
        token_offset = (1.0 / token_freq - 1.0 / 200.0) / 2.0  # 0.2475s
        coords = torch.arange(t, device=x.device, dtype=torch.float32) / token_freq + token_offset
        t_angles = coords[:, None] * self.time_omega[None, :]
        time_pe = torch.cat([t_angles.sin(), t_angles.cos()], dim=1)
        tokens = tokens + time_pe[None, None, :, :]

        # Modality embedding
        tokens = tokens + self.modality_embed[None, None, None, :]

        # Pack (B, C*T, 128) + append 4 register tokens
        seq = tokens.reshape(b, c * t, DIM)
        regs = self.register_tokens.unsqueeze(0).expand(b, -1, -1)
        seq = torch.cat([seq, regs], dim=1)

        for layer in self.layers:
            seq = layer(seq)
        seq = self.norm(seq)

        data_tokens = seq[:, :-N_REGISTERS, :]  # (B, C*T, 128)
        global_emb = data_tokens.mean(dim=1)    # (B, 128)
        return global_emb, data_tokens


# ---------------------------------------------------------------------------
# 2. ONNX-WebGPU/WASM-Friendly Exporter Module (exposes real attention!)
# ---------------------------------------------------------------------------
class PrimitiveGroupNorm1d(nn.Module):
    """Exact GroupNorm(num_groups, num_channels, eps=1e-5) using universal ONNX primitives."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, L)
        n, c, length = x.shape
        xg = x.reshape(n, self.num_groups, c // self.num_groups, length)
        mean = xg.mean(dim=(2, 3), keepdim=True)
        diff = xg - mean
        var = (diff * diff).mean(dim=(2, 3), keepdim=True)
        normed = diff * torch.rsqrt(var + self.eps)
        out = normed.reshape(n, c, length)
        return out * self.weight.view(1, c, 1) + self.bias.view(1, c, 1)


class PrimitiveRMSNorm(nn.Module):
    """Exact RMSNorm(dim, eps=1e-5) using universal ONNX primitives (WebGPU/WASM safe)."""

    def __init__(self, dim: int, eps: float = NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_sq + self.eps) * self.weight


class PrimitiveGELU(nn.Module):
    """Exact GELU using erf (supported on WebGPU and WASM)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


class OnnxConvStackPatchCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=9, stride=5, padding=4),
            PrimitiveGroupNorm1d(8, 128),
            PrimitiveGELU(),
            nn.Conv1d(128, 128, kernel_size=7, stride=4, padding=3),
            PrimitiveGroupNorm1d(8, 128),
            PrimitiveGELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            PrimitiveGroupNorm1d(8, 128),
            PrimitiveGELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            PrimitiveGroupNorm1d(8, 128),
            PrimitiveGELU(),
        )
        self.proj = nn.Linear(256, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, 100)
        b, c, t, p = x.shape
        tokens = self.layers(x.reshape(b * c * t, 1, p)).reshape(b * c * t, 256)
        return self.proj(tokens).reshape(b, c, t, DIM)


class OnnxBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = PrimitiveRMSNorm(DIM, eps=NORM_EPS)
        self.wq = nn.Linear(DIM, DIM, bias=False)
        self.wk = nn.Linear(DIM, DIM, bias=False)
        self.wv = nn.Linear(DIM, DIM, bias=False)
        self.wo = nn.Linear(DIM, DIM, bias=False)
        self.ffn_norm = PrimitiveRMSNorm(DIM, eps=NORM_EPS)
        self.w1 = nn.Linear(DIM, FFN_HIDDEN, bias=False)
        self.w2 = nn.Linear(FFN_HIDDEN, DIM, bias=False)
        self.w3 = nn.Linear(DIM, FFN_HIDDEN, bias=False)
        self.scale = HEAD_DIM ** -0.5

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, n, _ = x.shape
        xn = self.attention_norm(x)
        q = self.wq(xn).reshape(b, n, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        k = self.wk(xn).reshape(b, n, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        v = self.wv(xn).reshape(b, n, HEADS, HEAD_DIM).permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(scores, dim=-1)  # (B, HEADS, N, N)
        attn_out = torch.matmul(attn_weights, v).permute(0, 2, 1, 3).reshape(b, n, DIM)

        h = x + self.wo(attn_out)
        hn = self.ffn_norm(h)
        w1_out = self.w1(hn)
        silu_out = w1_out * torch.sigmoid(w1_out)
        out = h + self.w2(silu_out * self.w3(hn))
        return out, (attn_weights if return_attn else None)


class OnnxUniversalBrainEegEncoder(nn.Module):
    """ONNX-exportable EEG encoder returning embeddings + real last-layer attention maps."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.input_proj = OnnxConvStackPatchCnn()
        self.register_buffer("space_frequencies", state["tokenizers.eeg.encoder_pos_embeds.space.frequencies"].clone())
        self.space_unknown = nn.Parameter(state["tokenizers.eeg.encoder_pos_embeds.space.unknown"].clone())

        # Precompute exact fixed time positional embedding for 16 x 0.5s patches (8.0s at 200Hz)
        omega = state["tokenizers.eeg.encoder_pos_embeds.time.omega"].clone()
        token_freq = 200.0 / PATCH_SIZE
        token_offset = (1.0 / token_freq - 1.0 / 200.0) / 2.0
        coords = torch.arange(N_TIME_PATCHES, dtype=torch.float32) / token_freq + token_offset
        t_angles = coords[:, None] * omega[None, :]
        time_pe = torch.cat([t_angles.sin(), t_angles.cos()], dim=1)  # (16, 128)
        self.register_buffer("time_pe", time_pe)

        self.modality_embed = nn.Parameter(state["tokenizers.eeg.encoder_modality_embed"].clone())
        self.register_tokens = nn.Parameter(state["register_tokens"].clone())
        self.layers = nn.ModuleList([OnnxBlock() for _ in range(DEPTH)])
        self.norm = PrimitiveRMSNorm(DIM, eps=NORM_EPS)
        self._load_weights(state)

    def _load_weights(self, state: dict[str, torch.Tensor]) -> None:
        ip_map = {
            k.removeprefix("tokenizers.eeg.input_proj.module."): v
            for k, v in state.items()
            if k.startswith("tokenizers.eeg.input_proj.module.")
        }
        self.input_proj.load_state_dict(ip_map, strict=True)
        for i in range(DEPTH):
            p = f"encoder.layers.{i}."
            blk = self.layers[i]
            blk.attention_norm.weight.data.copy_(state[p + "attention_norm.weight"])
            blk.wq.weight.data.copy_(state[p + "attention.wq.weight"])
            blk.wk.weight.data.copy_(state[p + "attention.wk.weight"])
            blk.wv.weight.data.copy_(state[p + "attention.wv.weight"])
            blk.wo.weight.data.copy_(state[p + "attention.wo.weight"])
            blk.ffn_norm.weight.data.copy_(state[p + "ffn_norm.weight"])
            blk.w1.weight.data.copy_(state[p + "feed_forward.w1.weight"])
            blk.w2.weight.data.copy_(state[p + "feed_forward.w2.weight"])
            blk.w3.weight.data.copy_(state[p + "feed_forward.w3.weight"])
        self.norm.weight.data.copy_(state["encoder.norm.weight"])

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (1, C, 1600) float32 preprocessed EEG (200Hz, 8s)
            channel_positions: (1, C, 3) float32 MNI305 coordinates in meters

        Returns:
            global_embedding: (1, 128) mean-pooled data token embedding
            patch_attention: (1, C, 16) real last-layer incoming attention per (channel, time_patch)
            register_attention: (1, C, 16) real last-layer attention from 4 register tokens to (channel, time_patch)
            channel_attention_by_time: (1, 16, C, C) real cross-electrode attention per 0.5s patch
            head_patch_attention: (1, 2, C, 16) per-head incoming attention per (channel, time_patch)
        """
        b = x.shape[0]
        c = x.shape[1]
        t = N_TIME_PATCHES

        patches = x.reshape(b, c, t, PATCH_SIZE)
        tokens = self.input_proj(patches)  # (B, C, 16, 128)

        # Space Fourier positional embeddings
        angles = (2.0 * math.pi * COORD_SCALE) * channel_positions.unsqueeze(-1) * self.space_frequencies
        space_pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(b, c, -1)[:, :, :DIM]
        # Zero out INVALID_POS (-0.1) rows if present, replace (0,0,0) with unknown_position embedding
        is_invalid = (channel_positions == INVALID_POS).all(dim=-1, keepdim=True)
        space_pe = torch.where(is_invalid, torch.zeros_like(space_pe), space_pe)
        is_unknown = (channel_positions == 0.0).all(dim=-1, keepdim=True)
        space_pe = torch.where(is_unknown, self.space_unknown.view(1, 1, DIM), space_pe)

        tokens = tokens + space_pe.unsqueeze(2) + self.time_pe.view(1, 1, t, DIM) + self.modality_embed.view(1, 1, 1, DIM)

        data_len = c * t
        seq = tokens.reshape(b, data_len, DIM)
        regs = self.register_tokens.unsqueeze(0).expand(b, N_REGISTERS, DIM)
        seq = torch.cat([seq, regs], dim=1)

        last_attn: torch.Tensor | None = None
        for idx, layer in enumerate(self.layers):
            seq, attn = layer(seq, return_attn=(idx == DEPTH - 1))
            if attn is not None:
                last_attn = attn
        seq = self.norm(seq)

        data_tokens = seq[:, :data_len, :]
        global_embedding = data_tokens.mean(dim=1)  # (B, 128)

        assert last_attn is not None  # (B, 2, data_len + 4, data_len + 4)
        # 1. Per-head incoming attention on data tokens from data tokens
        data_attn_heads = last_attn[:, :, :data_len, :data_len]  # (B, 2, C*T, C*T)
        head_patch_attention = data_attn_heads.mean(dim=2).reshape(b, HEADS, c, t)  # (B, 2, C, 16)
        patch_attention = head_patch_attention.mean(dim=1)  # (B, C, 16)

        # 2. Register-to-patch attention (4 register tokens attending over C*16 EEG patches)
        reg_to_data = last_attn[:, :, data_len:, :data_len]  # (B, 2, 4, C*T)
        register_attention = reg_to_data.mean(dim=(1, 2)).reshape(b, c, t)  # (B, C, 16)

        # 3. Cross-electrode attention per 0.5s query window: (B, 16, C, C)
        # Entry [b, t_q, ch_q, ch_k] = total attention from (ch_q, t_q) to channel ch_k (summed across key time)
        attn_mean = data_attn_heads.mean(dim=1).reshape(b, c, t, c, t)  # (B, C_q, T_q, C_k, T_k)
        channel_attention_by_time = attn_mean.sum(dim=4).permute(0, 2, 1, 3)  # (B, T_q, C_q, C_k)

        return (
            global_embedding,
            patch_attention,
            register_attention,
            channel_attention_by_time,
            head_patch_attention,
        )


def verify_buffers(state: dict[str, torch.Tensor]) -> None:
    """Confirm our analytic formulas match saved safetensors buffers."""
    freqs = torch.logspace(math.log10(1.0), math.log10(32.0), math.ceil(DIM / (2 * 3)))
    f_diff = (freqs - state["tokenizers.eeg.encoder_pos_embeds.space.frequencies"]).abs().max().item()
    omega = (1.0 / (640.0 ** (torch.arange(DIM // 2, dtype=torch.float32) / (DIM / 2.0)))) * (2.0 * math.pi * 10.0)
    o_diff = (omega - state["tokenizers.eeg.encoder_pos_embeds.time.omega"]).abs().max().item()
    print(f"Buffer check -> space.frequencies max_diff={f_diff:.2e}, time.omega max_diff={o_diff:.2e}")
    assert f_diff < 1e-5 and o_diff < 1e-4


def main() -> None:
    torch.set_num_threads(4)
    state = load_eeg_state_dict(CKPT_DIR)
    verify_buffers(state)

    ref_model = ReferenceUniversalBrainEegEncoder(state).eval()
    export_model = OnnxUniversalBrainEegEncoder(state).eval()

    n_params = sum(p.numel() for p in export_model.parameters())
    print(f"Sliced EEG Encoder parameters: {n_params:,} ({n_params * 4 / 1e6:.2f} MB FP32)")

    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dummy_x = torch.from_numpy(rng.standard_normal((1, 19, 1600)).astype(np.float32))
    dummy_pos = torch.from_numpy((rng.standard_normal((1, 19, 3)) * 0.08).astype(np.float32))

    # Export using legacy TorchScript exporter (opset 17, single self-contained .onnx file)
    torch.onnx.export(
        export_model,
        (dummy_x, dummy_pos),
        str(OUT_ONNX),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["x", "channel_positions"],
        output_names=[
            "global_embedding",
            "patch_attention",
            "register_attention",
            "channel_attention_by_time",
            "head_patch_attention",
        ],
        dynamic_axes={
            "x": {1: "channels"},
            "channel_positions": {1: "channels"},
            "patch_attention": {1: "channels"},
            "register_attention": {1: "channels"},
            "channel_attention_by_time": {2: "channels", 3: "channels"},
            "head_patch_attention": {2: "channels"},
        },
    )

    onnx_model = onnx.load(str(OUT_ONNX))
    onnx.checker.check_model(onnx_model)
    onnx_mb = OUT_ONNX.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX: {OUT_ONNX} ({onnx_mb:.2f} MiB / {OUT_ONNX.stat().st_size / 1e6:.2f} MB)")

    # Verify numerical parity across 64ch, 19ch, 16ch, and 4ch Muse montages
    sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])
    parity_results = {}
    for ch in (64, 19, 16, 4):
        tx = torch.from_numpy(rng.standard_normal((1, ch, 1600)).astype(np.float32))
        tpos = torch.from_numpy((rng.standard_normal((1, ch, 3)) * 0.08).astype(np.float32))
        with torch.no_grad():
            ref_emb, _ = ref_model(tx, tpos)
            exp_emb, exp_pa, exp_ra, exp_ca, exp_hpa = export_model(tx, tpos)
        ort_outs = sess.run(
            None,
            {"x": tx.numpy(), "channel_positions": tpos.numpy()},
        )
        ort_emb, ort_pa, ort_ra, ort_ca, ort_hpa = ort_outs

        ref_vs_ort_emb = float(np.max(np.abs(ref_emb.numpy() - ort_emb)))
        exp_vs_ort_emb = float(np.max(np.abs(exp_emb.numpy() - ort_emb)))
        exp_vs_ort_pa = float(np.max(np.abs(exp_pa.numpy() - ort_pa)))
        exp_vs_ort_ra = float(np.max(np.abs(exp_ra.numpy() - ort_ra)))
        exp_vs_ort_ca = float(np.max(np.abs(exp_ca.numpy() - ort_ca)))

        # Cosine similarity between PyTorch ref and ONNX global_embedding
        a = ref_emb.numpy().ravel()
        b = ort_emb.ravel()
        cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        print(
            f"  [{ch:2d}ch] ref_vs_ort_emb={ref_vs_ort_emb:.2e}  cos={cos_sim:.7f}  "
            f"pa_diff={exp_vs_ort_pa:.2e}  ra_diff={exp_vs_ort_ra:.2e}  ca_diff={exp_vs_ort_ca:.2e}"
        )
        assert ref_vs_ort_emb < 1e-4, f"Parity failed for {ch}ch: {ref_vs_ort_emb}"
        assert exp_vs_ort_pa < 1e-5
        parity_results[f"{ch}ch"] = {
            "max_abs_diff_embedding": ref_vs_ort_emb,
            "max_abs_diff_patch_attn": exp_vs_ort_pa,
            "max_abs_diff_register_attn": exp_vs_ort_ra,
            "max_abs_diff_channel_attn": exp_vs_ort_ca,
            "cosine_similarity_vs_pytorch": cos_sim,
        }

    meta = {
        "source_checkpoint": "facebook/universal-brain-xtiny",
        "license_weights": "CC-BY-NC-4.0",
        "license_code": "MIT",
        "encoder_layers": DEPTH,
        "encoder_dim": DIM,
        "encoder_heads": HEADS,
        "n_register_tokens": N_REGISTERS,
        "sample_rate_hz": 200,
        "window_seconds": 8.0,
        "patch_seconds": 0.5,
        "n_time_patches": N_TIME_PATCHES,
        "sliced_parameters": n_params,
        "onnx_bytes": OUT_ONNX.stat().st_size,
        "onnx_mb": round(OUT_ONNX.stat().st_size / 1e6, 2),
        "parity": parity_results,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved metadata:", OUT_META)


if __name__ == "__main__":
    main()
