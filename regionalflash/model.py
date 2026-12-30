"""RegionalFlash JiT-3D DiT model (2 timestamps: 1 conditional context + 1 noisy target).

Adapted from FlashEdges `JiT3D_Modern`:
  - Modern DiT trunk: RMSNorm, SwiGLU, QK-Norm, 3D Axial RoPE, SDPA FlashAttention
  - Low-rank AdaLN-Zero conditioning (`gate_init=0.0`, `cond_additive=False` for from-scratch)
  - Prefix causal attention (`prefix_attn=True`): frame 0 (known context) attends only to itself,
    frame 1 (noisy target) attends to both frame 0 and frame 1 -> zero target leakage into context
  - Split dual decoder heads:
      1. `head_grid`: dense atmospheric column + satellite + radar (69 ch)
      2. `head_metar`: dedicated conv-refined sparse airport head (6 ch: tmpc, dwpc, mslp, u10, v10, p01m)
         so sparse station supervision never introduces blocky 8x8 artifacts into dense fields.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

SAT_WAVELENGTHS_NM = [
    640.0, 863.0, 1610.0,
    3830.0, 6200.0, 7330.0, 8590.0, 9620.0, 11200.0, 12400.0, 13300.0,
]


# ==============================================================================
# 1. Modern DiT Building Blocks (RMSNorm, SwiGLU, Low-Rank AdaLN-Zero, 3D RoPE)
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        fused: bool = False,
    ):
        super().__init__()
        out_features = out_features or in_features
        self.hidden_features = int(hidden_features)
        self.fused = bool(fused)
        if self.fused:
            self.w12 = nn.Linear(in_features, 2 * self.hidden_features, bias=False)
        else:
            self.w1 = nn.Linear(in_features, self.hidden_features, bias=False)
            self.w2 = nn.Linear(in_features, self.hidden_features, bias=False)
        self.w3 = nn.Linear(self.hidden_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            x1, x2 = self.w12(x).chunk(2, dim=-1)
            return self.w3(F.silu(x1) * x2)
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class AdaLNModulation(nn.Module):
    """Low-rank AdaLN-Zero modulation head."""

    def __init__(self, dim: int, n_params: int, rank: int = 128, gate_init: float = 0.0, gate_idx: tuple[int, ...] = ()):
        super().__init__()
        self.dim = dim
        self.n_params = int(n_params)
        self.gate_init = float(gate_init)
        self.gate_idx = tuple(int(i) for i in gate_idx)
        self.silu = nn.SiLU()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, self.n_params * dim)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.up(self.silu(self.down(c))).view(-1, self.n_params, self.dim)


def _precompute_freqs_cos_sin(dim: int, end: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    angles = torch.outer(t, freqs).float()
    return torch.cos(angles), torch.sin(angles)


def _apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure real-valued rotary embedding (identical to complex mul, 100% TorchInductor-fusible)."""
    xq_f = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_f = xk.float().reshape(*xk.shape[:-1], -1, 2)
    c = cos.view(1, 1, *cos.shape)
    s = sin.view(1, 1, *sin.shape)
    q0, q1 = xq_f[..., 0], xq_f[..., 1]
    k0, k1 = xk_f[..., 0], xk_f[..., 1]
    xq_out = torch.stack([q0 * c - q1 * s, q0 * s + q1 * c], dim=-1).flatten(3)
    xk_out = torch.stack([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class RoPE3D(nn.Module):
    def __init__(self, head_dim: int, max_t: int, max_h: int, max_w: int, base: float = 10000.0):
        super().__init__()
        self.base = float(base)
        chunk = head_dim // 3
        self.d_t = (chunk // 2) * 2
        self.d_h = (chunk // 2) * 2
        self.d_w = head_dim - (self.d_t + self.d_h)
        assert self.d_w % 2 == 0
        cos_t, sin_t = _precompute_freqs_cos_sin(self.d_t, max_t, self.base)
        cos_h, sin_h = _precompute_freqs_cos_sin(self.d_h, max_h, self.base)
        cos_w, sin_w = _precompute_freqs_cos_sin(self.d_w, max_w, self.base)
        self.register_buffer("cos_t", cos_t, persistent=False)
        self.register_buffer("sin_t", sin_t, persistent=False)
        self.register_buffer("cos_h", cos_h, persistent=False)
        self.register_buffer("sin_h", sin_h, persistent=False)
        self.register_buffer("cos_w", cos_w, persistent=False)
        self.register_buffer("sin_w", sin_w, persistent=False)

    def _ensure_extent(self, T: int, H: int, W: int, device: torch.device) -> None:
        if T > self.cos_t.shape[0]:
            ct, st = _precompute_freqs_cos_sin(self.d_t, T, self.base)
            self.cos_t = ct.to(device=device)
            self.sin_t = st.to(device=device)
        if H > self.cos_h.shape[0]:
            ch, sh = _precompute_freqs_cos_sin(self.d_h, H, self.base)
            self.cos_h = ch.to(device=device)
            self.sin_h = sh.to(device=device)
        if W > self.cos_w.shape[0]:
            cw, sw = _precompute_freqs_cos_sin(self.d_w, W, self.base)
            self.cos_w = cw.to(device=device)
            self.sin_w = sw.to(device=device)

    def forward(self, xq: torch.Tensor, xk: torch.Tensor, T: int, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_extent(T, H, W, xq.device)
        q_t, q_h, q_w = torch.split(xq, [self.d_t, self.d_h, self.d_w], dim=-1)
        k_t, k_h, k_w = torch.split(xk, [self.d_t, self.d_h, self.d_w], dim=-1)
        ct = self.cos_t[:T].view(T, 1, 1, -1).expand(T, H, W, -1).flatten(0, 2)
        st = self.sin_t[:T].view(T, 1, 1, -1).expand(T, H, W, -1).flatten(0, 2)
        ch = self.cos_h[:H].view(1, H, 1, -1).expand(T, H, W, -1).flatten(0, 2)
        sh = self.sin_h[:H].view(1, H, 1, -1).expand(T, H, W, -1).flatten(0, 2)
        cw = self.cos_w[:W].view(1, 1, W, -1).expand(T, H, W, -1).flatten(0, 2)
        sw = self.sin_w[:W].view(1, 1, W, -1).expand(T, H, W, -1).flatten(0, 2)
        q_t, k_t = _apply_rotary_emb(q_t, k_t, ct, st)
        q_h, k_h = _apply_rotary_emb(q_h, k_h, ch, sh)
        q_w, k_w = _apply_rotary_emb(q_w, k_w, cw, sw)
        return torch.cat([q_t, q_h, q_w], dim=-1), torch.cat([k_t, k_h, k_w], dim=-1)

    def apply_indexed(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        t_idx: torch.Tensor,
        py_idx: torch.Tensor,
        px_idx: torch.Tensor,
        max_t: int,
        max_h: int,
        max_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exact 3D Axial RoPE to arbitrarily ordered (e.g. macro-block) tokens."""
        self._ensure_extent(max_t, max_h, max_w, xq.device)
        q_t, q_h, q_w = torch.split(xq, [self.d_t, self.d_h, self.d_w], dim=-1)
        k_t, k_h, k_w = torch.split(xk, [self.d_t, self.d_h, self.d_w], dim=-1)
        ti = t_idx.long()
        yi = py_idx.long()
        xi = px_idx.long()
        q_t, k_t = _apply_rotary_emb(q_t, k_t, self.cos_t[ti], self.sin_t[ti])
        q_h, k_h = _apply_rotary_emb(q_h, k_h, self.cos_h[yi], self.sin_h[yi])
        q_w, k_w = _apply_rotary_emb(q_w, k_w, self.cos_w[xi], self.sin_w[xi])
        return torch.cat([q_t, q_h, q_w], dim=-1), torch.cat([k_t, k_h, k_w], dim=-1)


# ==============================================================================
# 2. Transformer Block with Prefix Attention & Hyperspherical Context KV Noise
# ==============================================================================

class JiTAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        n_ctx_tokens: int,
        seq_len: int,
        prefix_attn: bool = False,
        kv_ctx_noise: float = 0.0,
        use_xsa: bool = False,
        use_q_gain: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.n_ctx_tokens = n_ctx_tokens
        self.prefix_attn = prefix_attn
        self.kv_ctx_noise = float(kv_ctx_noise)
        self.use_xsa = bool(use_xsa)
        self.use_q_gain = bool(use_q_gain)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # Learnable per-head Q gain (OpenAI Parameter Golf / miniwx)
        if self.use_q_gain:
            self.q_gain = nn.Parameter(torch.full((num_heads,), 1.5))
        else:
            self.register_parameter("q_gain", None)

        if prefix_attn and 0 < n_ctx_tokens < seq_len:
            qi = torch.arange(seq_len).view(seq_len, 1)
            ki = torch.arange(seq_len).view(1, seq_len)
            allow = (ki < n_ctx_tokens) | (qi >= n_ctx_tokens)
            mask = torch.where(allow, 0.0, torch.finfo(torch.float32).min)
        else:
            mask = None
        self.register_buffer("_prefix_mask", mask, persistent=False)

    def _noise_ctx_kv(self, t: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
        if scale is None or not self.training or self.n_ctx_tokens <= 0:
            return t
        nc = self.n_ctx_tokens
        ctx = t[..., :nc, :]
        r = ctx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sb = scale.clamp(min=0.0).view(-1, 1, 1, 1)
        y = ctx + (sb / math.sqrt(self.head_dim)) * r * torch.randn_like(ctx)
        y = y * (r / y.norm(dim=-1, keepdim=True).clamp(min=1e-6))
        return torch.cat([y, t[..., nc:, :]], dim=2)

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE3D,
        T: int,
        H: int,
        W: int,
        ctx_noise_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        k = self._noise_ctx_kv(k, ctx_noise_scale)
        v = self._noise_ctx_kv(v, ctx_noise_scale)
        q, k = rope(q, k, T, H, W)
        if self.q_gain is not None:
            q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]

        if self._prefix_mask is not None and self._prefix_mask.shape[0] == N:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=self._prefix_mask.to(q.dtype))
        else:
            x = F.scaled_dot_product_attention(q, k, v)
        if self.use_xsa:
            # XSA (arXiv:2603.09078): remove self-value projection so heads gather non-local context
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).to(dtype=x.dtype)
            x = x - (x * vn).sum(dim=-1, keepdim=True) * vn
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class JiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        n_ctx_tokens: int,
        seq_len: int,
        mlp_ratio: float = 2.6,
        prefix_attn: bool = False,
        kv_ctx_noise: float = 0.0,
        adaln_rank: int = 128,
        adaln_gate_init: float = 0.0,
        use_xsa: bool = False,
        use_q_gain: bool = False,
        fused_swiglu: bool = False,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = JiTAttention(
            dim=dim,
            num_heads=num_heads,
            n_ctx_tokens=n_ctx_tokens,
            seq_len=seq_len,
            prefix_attn=prefix_attn,
            kv_ctx_noise=kv_ctx_noise,
            use_xsa=use_xsa,
            use_q_gain=use_q_gain,
        )
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio), dim, fused=fused_swiglu)
        self.adaln = AdaLNModulation(dim, n_params=6, rank=adaln_rank, gate_init=adaln_gate_init, gate_idx=(2, 5))

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE3D,
        T: int,
        H: int,
        W: int,
        c: torch.Tensor,
        ctx_noise_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaln(c).unsqueeze(1).unbind(dim=2)
        h = self.norm1(x) * (1.0 + scale_a) + shift_a
        x = x + gate_a * self.attn(h, rope, T, H, W, ctx_noise_scale)
        h = self.norm2(x) * (1.0 + scale_m) + shift_m
        x = x + gate_m * self.mlp(h)
        return x


# ==============================================================================
# 3. Physics-Structured Atmospheric Patch Embedding & Dual Output Heads
#    (Inspired by Pangu-Weather 3D vertical convs, Aurora/Stormer variable+level
#     embeddings, and NVIDIA STRATA structured vertical decoding)
# ==============================================================================

def _sinusoidal_1d_emb(values: list[float], dim: int) -> torch.Tensor:
    """Deterministic sinusoidal embedding over log-scaled physical coordinates (pressure / wavelength)."""
    v = torch.tensor(values, dtype=torch.float32)
    v = torch.log(v.clamp(min=1e-3))
    v = (v - v.mean()) / v.std().clamp(min=1e-6)  # standardize to ~[-2, 2]
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
    args = v[:, None] * freqs[None, :] * math.pi
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb  # (N, dim)


class AtmosphericPatchEmbed(nn.Module):
    """Physics-aware multi-modal patch tokenizer for `(B, 84, 2, H, W)` inputs.

    Exploits shared physical structure across channels without expanding DiT token count:
      1. **3D Upper-Air (`50` ch = 5 vars x 10 pressure levels):**
         Reshaped to `(B*T, 5, L=10, H, W)` and tokenized by a shared 3D vertical-spatial
         `Conv3d(5 -> d_lvl, kernel=(3, ph, pw), stride=(1, ph, pw))` so adjacent pressure levels
         share filters and directly compute vertical shear & lapse rates, modulated by a
         sinusoidal log-pressure embedding `E_level(log(p_hPa))` and aggregated across `L=10`
         into the column token via learned vertical attention pooling.
      2. **Factorized Variable-Family Embeddings (Surface CERRA + METAR):**
         Physical variables share semantic family embeddings (`TEMP`, `HUMID`, `U_WIND`,
         `V_WIND`, `PRESS`, `CLOUD`, `PRECIP`) + modality embeddings (`CERRA_SFC` vs `METAR`).
      3. **Spectral SatWeave (`11` bands + mask):**
         Each band is tokenized with a shared spatial filter bank modulated by its sinusoidal
         log-wavelength embedding `E_lambda(log(nm))` so neighboring IR/WV bands share structure.
      4. **OPERA Radar (`2` ch) & Static Terrain (`6` ch):**
         Dedicated spatial patch embeddings fused with all branches via RMSNorm + linear projection.
    """

    # Shared physical variable families
    VAR_FAMILIES = ("temp", "humid", "u_wind", "v_wind", "press", "cloud", "precip")

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        pressure_levels: list[int] | None = None,
        sat_wavelengths_nm: list[float] | None = None,
        air_attn_heads: int = 1,
    ):
        super().__init__()
        self.patch_size = patch_size
        _, ph, pw = patch_size
        self.ph, self.pw = ph, pw
        self.levels = pressure_levels or list(config.PRESSURE_LEVELS_HPA)
        self.n_levels = len(self.levels)  # 10
        self.wavelengths = sat_wavelengths_nm or list(SAT_WAVELENGTHS_NM)
        self.n_sat = len(self.wavelengths)  # 11

        d_air = embed_dim // 2
        d_sub = embed_dim // 4
        self.air_attn_heads = int(air_attn_heads)
        assert d_air % self.air_attn_heads == 0, f"d_air={d_air} not divisible by air_attn_heads={self.air_attn_heads}"

        # --- 1. 3D Upper-Air: (5 vars, L=10, H, W) -> vertical-spatial Conv3d + log-pressure emb ---
        self.air_conv3d = nn.Conv3d(5, d_air, kernel_size=(3, ph, pw), stride=(1, ph, pw), padding=(1, 0, 0))
        self.register_buffer("level_emb", _sinusoidal_1d_emb([float(p) for p in self.levels], d_air), persistent=False)
        self.level_proj = nn.Linear(d_air, d_air)
        # Learned vertical attention pooling over L=10 pressure levels -> 1 rich column vector.
        # air_attn_heads==1 preserves legacy single-head softmax; >1 uses multi-head + 0.25/L floor
        # so every pressure level stays alive and heads specialize across vertical atmospheric layers.
        self.air_attn_score = nn.Linear(d_air, self.air_attn_heads)
        self.air_out = nn.Linear(d_air, d_air)

        # --- 2. Shared Physical Variable-Family Embeddings (Surface CERRA + METAR) ---
        self.var_family_emb = nn.Embedding(len(self.VAR_FAMILIES), d_sub)
        # Surface CERRA (7 ch): [t2m, r2, u10, v10, msl_anom, sp_anom, tcc]
        self.register_buffer("sfc_var_ids", torch.tensor([0, 1, 2, 3, 4, 4, 5], dtype=torch.long), persistent=False)
        # METAR (6 ch): [tmpc, dwpc, mslp_anom, u10, v10, p01m]
        self.register_buffer("metar_var_ids", torch.tensor([0, 1, 4, 2, 3, 6], dtype=torch.long), persistent=False)

        # Per-channel shared spatial patch projector (1 ch -> d_sub) modulated by variable-family
        # + per-channel embeddings via FiLM + SiLU + learned cross-channel attention pooling
        # (non-linear so channels are never linearly collapsed by mean-pooling).
        self.sfc_ch_emb = nn.Embedding(7, d_sub)
        self.metar_ch_emb = nn.Embedding(6, d_sub)
        self.sfc_patch = nn.Conv2d(1, d_sub, kernel_size=(ph, pw), stride=(ph, pw))
        self.sfc_film = nn.Linear(d_sub, 2 * d_sub)
        self.sfc_attn_score = nn.Linear(d_sub, 1)
        self.sfc_mod_emb = nn.Parameter(torch.zeros(1, 1, d_sub))

        self.metar_patch = nn.Conv2d(1, d_sub, kernel_size=(ph, pw), stride=(ph, pw))
        self.metar_film = nn.Linear(d_sub, 2 * d_sub)
        self.metar_attn_score = nn.Linear(d_sub, 1)
        self.metar_mask_patch = nn.Conv2d(1, d_sub, kernel_size=(ph, pw), stride=(ph, pw))
        self.metar_mod_emb = nn.Parameter(torch.zeros(1, 1, d_sub))

        # --- 3. Spectral SatWeave (11 bands + mask) with sinusoidal log-wavelength embedding ---
        self.sat_patch = nn.Conv2d(1, d_sub, kernel_size=(ph, pw), stride=(ph, pw))
        self.sat_film = nn.Linear(d_sub, 2 * d_sub)
        self.sat_attn_score = nn.Linear(d_sub, 1)
        self.sat_mask_patch = nn.Conv2d(1, d_sub, kernel_size=(ph, pw), stride=(ph, pw))
        self.register_buffer("wave_emb", _sinusoidal_1d_emb(self.wavelengths, d_sub), persistent=False)
        self.wave_proj = nn.Linear(d_sub, d_sub)

        # --- 4. Radar (1 dbzh + 1 mask) & Static (6 ch) ---
        self.radar_patch = nn.Conv2d(2, d_sub // 2, kernel_size=(ph, pw), stride=(ph, pw))
        self.static_patch = nn.Conv2d(config.N_STATIC_CHANNELS, d_sub // 2, kernel_size=(ph, pw), stride=(ph, pw))

        # --- 5. Fusion into DiT `embed_dim` ---
        fused_dim = d_air + d_sub + d_sub + d_sub + (d_sub // 2) + (d_sub // 2)
        self.fuse_norm = RMSNorm(fused_dim)
        self.fuse_proj = nn.Linear(fused_dim, embed_dim)

    def _embed_grouped_2d(
        self,
        x_ch: torch.Tensor,
        conv: nn.Conv2d,
        ch_emb: torch.Tensor,
        film_proj: nn.Linear,
        attn_score: nn.Linear,
        mod_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply shared spatial conv per channel, FiLM-modulate with physical emb, SiLU, and attention-pool."""
        BT, C, H, W = x_ch.shape
        tok = conv(x_ch.reshape(BT * C, 1, H, W))           # (BT*C, D, Hp, Wp)
        D, Hp, Wp = tok.shape[1], tok.shape[2], tok.shape[3]
        tok = tok.reshape(BT, C, D, Hp * Wp).permute(0, 3, 1, 2)  # (BT, N, C, D)
        shift, scale = film_proj(ch_emb).chunk(2, dim=-1)   # each (C, D)
        tok = tok * (1.0 + scale.view(1, 1, C, D)) + shift.view(1, 1, C, D) + ch_emb.view(1, 1, C, D)
        if mod_bias is not None:
            tok = tok + mod_bias.view(1, 1, 1, D)
        tok = F.silu(tok)
        attn_w = torch.softmax(attn_score(tok), dim=2)      # (BT, N, C, 1)
        return (tok * attn_w).sum(dim=2)                    # (BT, N, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 84, T=2, H, W) -> tokens: (B, T * Hp * Wp, embed_dim)."""
        B, _, T, H, W = x.shape
        BT = B * T
        xf = x.permute(0, 2, 1, 3, 4).reshape(BT, -1, H, W)

        # Slice structured channel layout:
        # [0:50] CERRA upper-air (5 vars x 10 levels), [50:57] CERRA surface (7),
        # [57:68] SatWeave (11), [68:69] Radar dbzh (1), [69:75] METAR (6),
        # [75:76] sat_mask, [76:77] radar_mask, [77:78] metar_mask, [78:84] static (6)
        air = xf[:, :50].reshape(BT, 5, self.n_levels, H, W)
        sfc = xf[:, 50:57]
        sat = xf[:, 57:68]
        rad_dbz = xf[:, 68:69]
        metar = xf[:, 69:75]
        sat_m = xf[:, 75:76]
        rad_m = xf[:, 76:77]
        met_m = xf[:, 77:78]
        static = xf[:, 78:84]

        # 1. 3D Upper-Air vertical-spatial tokens + log-pressure embedding + vertical attention pool
        air_feat = self.air_conv3d(air)  # (BT, d_air, L, Hp, Wp)
        d_air, L, Hp, Wp = air_feat.shape[1], air_feat.shape[2], air_feat.shape[3], air_feat.shape[4]
        N = Hp * Wp
        air_tok = air_feat.reshape(BT, d_air, L, N).permute(0, 3, 2, 1)  # (BT, N, L, d_air)
        lvl_e = self.level_proj(self.level_emb.to(air_tok.dtype))        # (L, d_air)
        air_tok = air_tok + lvl_e.view(1, 1, L, d_air)
        if self.air_attn_heads == 1:
            attn_w = torch.softmax(self.air_attn_score(air_tok), dim=2)  # (BT, N, L, 1)
            air_pooled = (air_tok * attn_w).sum(dim=2)                   # (BT, N, d_air)
        else:
            H_v = self.air_attn_heads
            Dh = d_air // H_v
            scores = self.air_attn_score(air_tok)                        # (BT, N, L, H_v)
            attn_w = (0.25 / float(L)) + 0.75 * torch.softmax(scores, dim=2)
            air_pooled = (air_tok.reshape(BT, N, L, H_v, Dh) * attn_w.unsqueeze(-1)).sum(dim=2).reshape(BT, N, d_air)
        tok_air = self.air_out(air_pooled)                               # (BT, N, d_air)

        # 2. CERRA surface & METAR sharing physical variable-family embeddings (+ unique per-channel emb)
        sfc_emb = self.var_family_emb(self.sfc_var_ids) + self.sfc_ch_emb.weight
        tok_sfc = self._embed_grouped_2d(
            sfc, self.sfc_patch, sfc_emb, self.sfc_film, self.sfc_attn_score, self.sfc_mod_emb
        )

        met_emb = self.var_family_emb(self.metar_var_ids) + self.metar_ch_emb.weight
        tok_met = self._embed_grouped_2d(
            metar, self.metar_patch, met_emb, self.metar_film, self.metar_attn_score, self.metar_mod_emb
        )
        tok_met = tok_met + self.metar_mask_patch(met_m).flatten(2).transpose(1, 2)

        # 3. SatWeave with sinusoidal log-wavelength embeddings
        wave_e = self.wave_proj(self.wave_emb.to(xf.dtype))
        tok_sat = self._embed_grouped_2d(
            sat, self.sat_patch, wave_e, self.sat_film, self.sat_attn_score
        )
        tok_sat = tok_sat + self.sat_mask_patch(sat_m).flatten(2).transpose(1, 2)

        # 4. Radar & Static
        tok_rad = self.radar_patch(torch.cat([rad_dbz, rad_m], dim=1)).flatten(2).transpose(1, 2)
        tok_stat = self.static_patch(static).flatten(2).transpose(1, 2)

        # 5. Fuse all structured modality tokens
        fused = torch.cat([tok_air, tok_sfc, tok_sat, tok_met, tok_rad, tok_stat], dim=-1)
        tokens = self.fuse_proj(self.fuse_norm(fused))  # (BT, N, embed_dim)
        return tokens.reshape(B, T * N, -1)


class FinalLayer(nn.Module):
    def __init__(self, patch_size: tuple[int, int, int], out_channels: int, embed_dim: int, fp32_head: bool = False):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.patch_dim = out_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.fp32_head = bool(fp32_head)
        self.linear = nn.Linear(embed_dim, self.patch_dim)

    def forward(self, x: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        pt, ph, pw = self.patch_size
        Tp, Hp, Wp = T // pt, H // ph, W // pw
        if self.fp32_head:
            with torch.amp.autocast("cuda", enabled=False):
                x = self.linear(x.float())
        else:
            x = self.linear(x)
        x = x.view(x.shape[0], Tp, Hp, Wp, self.out_channels, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(x.shape[0], self.out_channels, T, H, W)


class StructuredGridDecoder(nn.Module):
    """Physics-structured decoder for the 69 dense gridded channels (`50` upper-air + `19` 2D).

    Decodes the 10 pressure levels with a shared per-level head modulated by sinusoidal
    log-pressure embeddings + a 1D vertical conv (`k=3`) across pressure levels to enforce
    hydrostatic & vertical continuity, while decoding surface/sat/radar with a dedicated head.
    """

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        n_levels: int = 10,
        n_air_vars: int = 5,
        n_2d_channels: int = 19,  # 7 CERRA sfc + 11 SatWeave + 1 Radar dbzh
        pressure_levels: list[int] | None = None,
        fp32_head: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.n_levels = n_levels
        self.n_air_vars = n_air_vars
        self.n_2d_channels = n_2d_channels
        self.fp32_head = bool(fp32_head)
        _, ph, pw = patch_size
        self.ph, self.pw = ph, pw

        levels = pressure_levels or list(config.PRESSURE_LEVELS_HPA)
        d_lvl = embed_dim // 2

        self.air_in = nn.Linear(embed_dim, d_lvl)
        self.register_buffer("level_emb", _sinusoidal_1d_emb([float(p) for p in levels], d_lvl), persistent=False)
        self.level_proj = nn.Linear(d_lvl, d_lvl)
        self.vert_conv = nn.Conv1d(d_lvl, d_lvl, kernel_size=3, padding=1)
        self.air_out = nn.Linear(d_lvl, n_air_vars * ph * pw)

        self.head_2d = FinalLayer(patch_size, n_2d_channels, embed_dim, fp32_head=self.fp32_head)

    def forward(self, target_tokens: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """target_tokens: (B, Hp*Wp, D) -> (B, 69, H, W)."""
        B, N, _ = target_tokens.shape
        Hp, Wp = H // self.ph, W // self.pw

        # 1. Structured 3D upper-air decode across L=10 pressure levels
        h = self.air_in(target_tokens)  # (B, N, d_lvl)
        lvl_e = self.level_proj(self.level_emb.to(h.dtype))  # (L, d_lvl)
        h_lvl = h.unsqueeze(2) + lvl_e.view(1, 1, self.n_levels, -1)  # (B, N, L, d_lvl)
        # Vertical 1D conv across neighboring pressure levels (1000 <-> 925 <-> ... <-> 100 hPa)
        h_v = h_lvl.reshape(B * N, self.n_levels, -1).transpose(1, 2)  # (B*N, d_lvl, L)
        h_lvl = h_lvl + F.silu(self.vert_conv(h_v)).transpose(1, 2).reshape(B, N, self.n_levels, -1)

        if self.fp32_head:
            with torch.amp.autocast("cuda", enabled=False):
                air_patches = self.air_out(h_lvl.float())  # (B, N, L, 5 * ph * pw)
        else:
            air_patches = self.air_out(h_lvl)
        air_patches = air_patches.view(B, Hp, Wp, self.n_levels, self.n_air_vars, self.ph, self.pw)
        # Reorder to canonical channel order: [var0_lvl0..var0_lvl9, var1_lvl0..var4_lvl9]
        air_grid = air_patches.permute(0, 4, 3, 1, 5, 2, 6).contiguous().view(B, self.n_air_vars * self.n_levels, H, W)

        # 2. 2D surface + sat + radar decode
        grid_2d = self.head_2d(target_tokens, T=1, H=H, W=W).squeeze(2)  # (B, 19, H, W)
        return torch.cat([air_grid, grid_2d], dim=1)  # (B, 69, H, W)


class LandCoverEmbed(nn.Module):
    """Input-only soft land-cover & coast-distance embedding (zero-initialized outputs).

    Takes `(B, c_landcover, H, W)` — e.g. 6 ESA WorldCover fractional class channels
    (tree, grass, crop, urban, bare, water; sum=1 -> soft `nn.Embedding`) + `log_dist_coast`.
    Produces two zero-initialized residual embeddings:
      1. `tok_emb`: `(B, Hp * Wp, embed_dim)` added to both frame0 & frame1 ViT tokens.
      2. `pix_emb`: `(B, metar_head_dim, H, W)` added at full 5.5 km resolution inside `MetarRefinementHead`.
    Because both output projections start at zero, this module plugs straight onto a
    pretrained v1 checkpoint with bit-for-bit identical predictions at step 0.
    """

    def __init__(
        self,
        c_landcover: int,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        metar_head_dim: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        _, ph, pw = patch_size
        self.soft_emb = nn.Sequential(
            nn.Conv2d(c_landcover, hidden_dim, kernel_size=1),
            nn.GELU(),
        )
        self.to_tokens = nn.Conv2d(hidden_dim, embed_dim, kernel_size=(ph, pw), stride=(ph, pw))
        self.to_metar = nn.Conv2d(hidden_dim, metar_head_dim, kernel_size=1)

    def forward(self, landcover: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.soft_emb(landcover)  # (B, hidden, H, W)
        tok = self.to_tokens(h).flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        pix = self.to_metar(h)  # (B, metar_head_dim, H, W)
        return tok, pix


class Solar2DEmbed(nn.Module):
    """Per-pixel 2D TOA solar insolation embedding (zero-initialized outputs).

    Takes `(B, c_solar_2d, H, W)` — e.g. 3 channels `[insol(t0), insol(t0+1.5h), insol(t0+3h)]` —
    providing exact per-pixel solar forcing across large (e.g. 2,816 km) tiles instead of a single
    tile-center scalar. Produces zero-initialized residual embeddings:
      1. `tok_f0`, `tok_f1`: `(B, Hp * Wp, embed_dim)` added to frame 0 (t0) & frame 1 (t0+3h) tokens.
      2. `pix_emb`: `(B, metar_head_dim, H, W)` added at full 5.5 km resolution inside `head_metar`.
    Because all output projections start at zero, this module plugs straight onto pretrained
    v1/v2/v3 checkpoints with bit-for-bit identical predictions at step 0, and trains cleanly from scratch.
    """

    def __init__(
        self,
        c_solar_2d: int,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        metar_head_dim: int,
        hidden_dim: int = 32,
    ):
        super().__init__()
        _, ph, pw = patch_size
        self.enc = nn.Sequential(
            nn.Conv2d(c_solar_2d, hidden_dim, kernel_size=1),
            nn.GELU(),
        )
        self.to_tokens_f0 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=(ph, pw), stride=(ph, pw))
        self.to_tokens_f1 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=(ph, pw), stride=(ph, pw))
        self.to_metar = nn.Conv2d(hidden_dim, metar_head_dim, kernel_size=1)

    def forward(self, solar_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(solar_2d)  # (B, hidden, H, W)
        tok_f0 = self.to_tokens_f0(h).flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        tok_f1 = self.to_tokens_f1(h).flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        pix = self.to_metar(h)  # (B, metar_head_dim, H, W)
        return tok_f0, tok_f1, pix


class PastTendencyEmbed(nn.Module):
    """Zero-initialized past 3h tendency patch encoder `(x_t - x_{t-3h}) / delta_std_3h` (miniwx-inspired).

    Supplies the model with direct advection velocity, `dp/dt`, and cloud/storm growth rate
    at ZERO extra DiT token/attention cost (staying at `T = 2` frames instead of `T = 3`).
    Because both `to_tokens_f0` and `to_tokens_f1` are zero-initialized, it plugs cleanly onto
    any pretrained v5.1 checkpoint with bit-for-bit identical predictions at step 0, and trains
    cleanly from scratch in v7.
    """

    def __init__(
        self,
        c_past_tendency: int,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        hidden_dim: int | None = None,
    ):
        super().__init__()
        _, ph, pw = patch_size
        h_dim = int(hidden_dim) if hidden_dim is not None else max(embed_dim // 2, 64)
        self.proj1 = nn.Conv2d(c_past_tendency, h_dim, kernel_size=(ph, pw), stride=(ph, pw), bias=False)
        self.to_tokens_f0 = nn.Conv2d(h_dim, embed_dim, kernel_size=1)
        self.to_tokens_f1 = nn.Conv2d(h_dim, embed_dim, kernel_size=1)

    def forward(self, past_tendency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.proj1(past_tendency))  # (B, h_dim, Hp, Wp)
        tok_f0 = self.to_tokens_f0(h).flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        tok_f1 = self.to_tokens_f1(h).flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        return tok_f0, tok_f1


class ConvGRUCell(nn.Module):
    """Single 3-gate convolutional GRU cell (Ballas et al., ICLR 2016; ported from FlashEdges)."""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3, bias: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        pad = kernel_size // 2
        self.conv_rz = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=pad, bias=bias)
        self.conv_c = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=pad, bias=bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        rz = self.conv_rz(torch.cat([x, h], dim=1))
        r, z = torch.split(rz, self.hidden_dim, dim=1)
        r = torch.sigmoid(r)
        z = torch.sigmoid(z)
        c = torch.tanh(self.conv_c(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * c


class ConvGRUMetarHead(nn.Module):
    """Spatiotemporal ConvGRU refinement head for the sparse METAR branch (ported from FlashEdges).

    Unpatchifies BOTH frames (t=0 context, t=1 target) from the shared DiT trunk at full 5.5 km
    resolution, concatenates raw METAR (`ctx_metar` at t=0, `noisy_metar` at t=1) + station mask
    + static terrain (+ optional WorldCover land-cover features), and unrolls a multi-layer
    `ConvGRU` over `t = 0 -> 1` conditioned on:
      - `scalar_mlp(global_cond)`: solar geometry, time-of-day, lat/lon, and flow timestep `t_flow`
        injected additively on hidden states to drive the diurnal cycle far from airports.
      - `frame_emb`: learned per-frame embedding (t=0 context vs t=1 target).
    """

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        metar_channels: int,
        static_channels: int,
        hidden_dim: int = 64,
        scalar_dim: int = 15,
        kernel_size: int = 3,
        num_layers: int = 2,
        num_frames: int = 2,
        fp32_head: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.metar_channels = metar_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_frames = num_frames
        self.fp32_head = bool(fp32_head)

        # Unpatchify shared trunk tokens for all T=2 frames at full 5.5 km resolution
        self.unpatch = FinalLayer(patch_size, hidden_dim, embed_dim, fp32_head=False)

        # Global scalar conditioning (time + lat/lon + solar + flow t) -> additive hidden bias
        self.scalar_mlp = (
            nn.Sequential(
                nn.Linear(scalar_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if scalar_dim > 0 else None
        )

        # Learned frame-index embedding (t=0 context vs t=1 forecast)
        self.frame_emb = nn.Embedding(num_frames, hidden_dim) if num_frames > 0 else None

        # Per-frame input: trunk_feat (hidden_dim) + raw_metar (6) + ctx_mask (1) + static (6)
        in_dim = hidden_dim + metar_channels + 1 + static_channels
        self.cells = nn.ModuleList([
            ConvGRUCell(
                input_dim=(in_dim if i == 0 else hidden_dim),
                hidden_dim=hidden_dim,
                kernel_size=kernel_size,
            )
            for i in range(num_layers)
        ])
        self.out_proj = nn.Conv2d(hidden_dim, metar_channels, kernel_size=1)

    def forward(
        self,
        all_tokens: torch.Tensor,
        ctx_metar: torch.Tensor,
        noisy_metar: torch.Tensor,
        ctx_metar_mask: torch.Tensor,
        static: torch.Tensor,
        global_cond: torch.Tensor | None = None,
        land_feat: torch.Tensor | None = None,
        init_states: list[torch.Tensor] | None = None,
        block_grid_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        B, _, H, W = static.shape
        T = 2
        trunk_seq = self.unpatch(all_tokens, T=T, H=H, W=W)  # (B, hidden_dim, 2, H, W)
        if land_feat is not None:
            trunk_seq = trunk_seq + land_feat.unsqueeze(2)

        raw_seq = (ctx_metar, noisy_metar)
        s_emb_map: torch.Tensor | None = None
        if self.scalar_mlp is not None and global_cond is not None:
            if global_cond.ndim == 3 and block_grid_hw is not None:
                n_by, n_bx = block_grid_hw
                s_blk = self.scalar_mlp(global_cond)  # (B, n_by*n_bx, hidden_dim)
                s_2d = s_blk.view(B, n_by, n_bx, self.hidden_dim).permute(0, 3, 1, 2).contiguous()
                s_emb_map = F.interpolate(s_2d, size=(H, W), mode="bilinear", align_corners=False)
            else:
                gc_2d = global_cond.mean(dim=1) if global_cond.ndim == 3 else global_cond
                s_emb_map = self.scalar_mlp(gc_2d).view(B, self.hidden_dim, 1, 1)
        f_emb = (
            self.frame_emb(torch.arange(T, device=static.device).clamp(max=self.num_frames - 1))
            if self.frame_emb is not None else None
        )

        states: list[torch.Tensor] = []
        for i in range(self.num_layers):
            if init_states is not None and i < len(init_states) and init_states[i] is not None:
                states.append(init_states[i])
            else:
                states.append(trunk_seq.new_zeros((B, self.hidden_dim, H, W)))

        for t_i in range(T):
            x = torch.cat([trunk_seq[:, :, t_i], raw_seq[t_i], ctx_metar_mask, static], dim=1)
            bias = s_emb_map
            if f_emb is not None:
                ft = f_emb[t_i].view(1, self.hidden_dim, 1, 1)
                bias = ft if bias is None else (bias + ft)
            for li, cell in enumerate(self.cells):
                h = states[li]
                if bias is not None:
                    h = h + bias
                h = cell(x, h)
                states[li] = h
                x = h

        if self.fp32_head:
            with torch.amp.autocast("cuda", enabled=False):
                return self.out_proj(states[-1].float())
        return self.out_proj(states[-1])


class MetarRefinementHead(nn.Module):
    """Legacy 2D conv refinement head for sparse METAR airport fields (v1/v2 checkpoints)."""

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        metar_channels: int,
        static_channels: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.unpatch = FinalLayer(patch_size, hidden_dim, embed_dim)
        in_ch = hidden_dim + metar_channels * 2 + 1 + static_channels  # trunk + ctx_metar + noisy_metar + ctx_mask + static
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, metar_channels, kernel_size=1),
        )

    def forward(
        self,
        target_tokens: torch.Tensor,
        ctx_metar: torch.Tensor,
        noisy_metar: torch.Tensor,
        ctx_metar_mask: torch.Tensor,
        static: torch.Tensor,
        land_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        H, W = static.shape[-2], static.shape[-1]
        feat = self.unpatch(target_tokens, T=1, H=H, W=W).squeeze(2)  # (B, hidden, H, W)
        if land_feat is not None:
            feat = feat + land_feat
        x = torch.cat([feat, ctx_metar, noisy_metar, ctx_metar_mask, static], dim=1)
        return self.conv(x)


def infer_metar_head_type(state_dict: dict[str, torch.Tensor]) -> str:
    """Detect whether a checkpoint uses the ConvGRU ('convgru') or legacy 2D conv ('conv') METAR head."""
    if any(k.startswith("head_metar.cells.") for k in state_dict):
        return "convgru"
    return "conv"


def infer_solar_2d_channels(state_dict: dict[str, torch.Tensor]) -> int:
    """Detect whether a checkpoint includes `Solar2DEmbed` and return its input channel count (0 if absent)."""
    w = state_dict.get("solar_embed.enc.0.weight")
    return int(w.shape[1]) if w is not None else 0


def infer_air_attn_heads(state_dict: dict[str, torch.Tensor]) -> int:
    """Detect the number of vertical attention pooling heads in `AtmosphericPatchEmbed.air_attn_score`."""
    w = state_dict.get("patch_embed.air_attn_score.weight")
    return int(w.shape[0]) if w is not None else 1


def infer_past_tendency_channels(state_dict: dict[str, torch.Tensor]) -> int:
    """Detect whether a checkpoint includes `PastTendencyEmbed` and return its input channel count."""
    w = state_dict.get("tendency_embed.proj1.weight")
    return int(w.shape[1]) if w is not None else 0


def infer_use_q_gain(state_dict: dict[str, torch.Tensor]) -> bool:
    """Detect whether a checkpoint includes learnable per-head `q_gain` parameters."""
    return "blocks.0.attn.q_gain" in state_dict


def infer_fused_swiglu(state_dict: dict[str, torch.Tensor]) -> bool:
    """Detect whether a checkpoint uses fused SwiGLU `w12` weights."""
    return "blocks.0.mlp.w12.weight" in state_dict


# ==============================================================================
# 4. Full RegionalFlash JiT-3D Model (T = 2: 1 Conditional + 1 Noisy Target)
# ==============================================================================

class RegionalFlashJiT3D(nn.Module):
    """2-frame JiT-3D DiT for RegionalFlash (CERRA + SatWeave + OPERA Radar + METAR).

    Input tensor shape: `(B, C_in, 2, H, W)` where:
      - `t = 0`: clean known state `[CERRA(t), Sat(t+2h), Radar(t+2h), METAR(t+2h), masks, static]`
      - `t = 1`: noisy target state `[noisy_CERRA(t+3h), noisy_Sat(t+5h), noisy_Radar(t+5h),
                                      noisy_METAR(t+5h), known_masks, static]`

    Outputs (for target frame `t = 1` only, x-prediction):
      - `pred_grid`:  `(B, C_grid_out, H, W)`  -> `[CERRA(57), Sat(11), Radar_dbzh(1)]` = 69 ch
      - `pred_metar`: `(B, C_metar_out, H, W)` -> `[tmpc, dwpc, mslp_anom, u10, v10, p01m]` = 6 ch
    """

    def __init__(
        self,
        c_grid_out: int = 69,      # 57 CERRA + 11 SatWeave + 1 OPERA dbzh
        c_metar_out: int = 6,      # tmpc, dwpc, mslp_anom_hpa, u10, v10, p01m
        c_cond_extra: int = 9,     # 1 sat_mask + 1 radar_mask + 1 metar_mask + 6 static
        c_static: int = 6,
        img_size: tuple[int, int] = (128, 128),
        patch_size: tuple[int, int, int] = (1, 8, 8),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        global_cond_dim: int = 15,  # [time(4), lat/lon(2), solar_ctx+tgt+noon(8), t_flow(1)]
        time_emb_dim: int = 64,
        adaln_rank: int = 128,
        prefix_attn: bool = False,
        kv_ctx_noise: float = 0.0,
        metar_head_dim: int = 64,
        metar_head_type: str = "convgru",
        metar_head_layers: int = 2,
        metar_head_kernel: int = 3,
        isolate_metar_grad: bool = True,
        metar_trunk_grad_scale: float | None = None,
        c_landcover: int = 0,
        c_solar_2d: int = 0,
        c_past_tendency: int = 0,
        air_attn_heads: int = 1,
        use_xsa: bool = False,
        use_q_gain: bool = False,
        fused_swiglu: bool = False,
        fp32_head: bool = True,
        init_style: str = "trunc_normal",
    ):
        super().__init__()
        self.c_grid_out = c_grid_out
        self.c_metar_out = c_metar_out
        self.c_landcover = int(c_landcover)
        self.c_solar_2d = int(c_solar_2d)
        self.c_past_tendency = int(c_past_tendency)
        self.air_attn_heads = int(air_attn_heads)
        self.use_xsa = bool(use_xsa)
        self.use_q_gain = bool(use_q_gain)
        self.fused_swiglu = bool(fused_swiglu)
        self.fp32_head = bool(fp32_head)
        self.init_style = str(init_style)
        self.prefix_attn = bool(prefix_attn)
        self.c_in = c_grid_out + c_metar_out + c_cond_extra
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.time_emb_dim = time_emb_dim
        self.kv_ctx_noise = float(kv_ctx_noise)
        self.isolate_metar_grad = bool(isolate_metar_grad)
        if metar_trunk_grad_scale is None:
            self.metar_trunk_grad_scale = 0.0 if self.isolate_metar_grad else 1.0
        else:
            self.metar_trunk_grad_scale = max(0.0, float(metar_trunk_grad_scale))
            self.isolate_metar_grad = (self.metar_trunk_grad_scale <= 0.0)
        self.metar_head_type = str(metar_head_type)

        H, W = img_size
        self.grid_t = 2
        self.grid_h = H // patch_size[1]
        self.grid_w = W // patch_size[2]
        self.tokens_per_frame = self.grid_h * self.grid_w
        seq_len = self.grid_t * self.tokens_per_frame

        self.patch_embed = AtmosphericPatchEmbed(patch_size, embed_dim, air_attn_heads=self.air_attn_heads)
        self.landcover_embed = (
            LandCoverEmbed(c_landcover, patch_size, embed_dim, metar_head_dim)
            if c_landcover > 0 else None
        )
        self.solar_embed = (
            Solar2DEmbed(c_solar_2d, patch_size, embed_dim, metar_head_dim)
            if c_solar_2d > 0 else None
        )
        self.tendency_embed = (
            PastTendencyEmbed(c_past_tendency, patch_size, embed_dim)
            if c_past_tendency > 0 else None
        )
        self.rope = RoPE3D(embed_dim // num_heads, max_t=4, max_h=max(self.grid_h * 2, 160), max_w=max(self.grid_w * 2, 160))

        # Global conditioning: [scalars (global_cond_dim - 1), sin/cos_time(time_emb_dim)]
        self.context_mlp = nn.Sequential(
            nn.Linear((global_cond_dim - 1) + time_emb_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.blocks = nn.ModuleList([
            JiTBlock(
                dim=embed_dim,
                num_heads=num_heads,
                n_ctx_tokens=self.tokens_per_frame,
                seq_len=seq_len,
                mlp_ratio=2.6,
                prefix_attn=prefix_attn,
                kv_ctx_noise=kv_ctx_noise,
                adaln_rank=adaln_rank,
                adaln_gate_init=0.0,  # canonical AdaLN-Zero for training from scratch
                use_xsa=self.use_xsa,
                use_q_gain=self.use_q_gain,
                fused_swiglu=self.fused_swiglu,
            )
            for _ in range(depth)
        ])

        self.norm_final = RMSNorm(embed_dim)
        self.adaLN_final = AdaLNModulation(embed_dim, n_params=2, rank=adaln_rank, gate_init=0.0)

        self.head_grid = StructuredGridDecoder(
            patch_size=patch_size,
            embed_dim=embed_dim,
            n_levels=len(config.PRESSURE_LEVELS_HPA),
            n_air_vars=len(config.CERRA_PL_VARS),
            n_2d_channels=c_grid_out - len(config.PRESSURE_LEVELS_HPA) * len(config.CERRA_PL_VARS),
            fp32_head=self.fp32_head,
        )
        if self.metar_head_type == "convgru":
            self.head_metar = ConvGRUMetarHead(
                patch_size=patch_size,
                embed_dim=embed_dim,
                metar_channels=c_metar_out,
                static_channels=c_static,
                hidden_dim=metar_head_dim,
                scalar_dim=global_cond_dim,
                kernel_size=metar_head_kernel,
                num_layers=metar_head_layers,
                num_frames=self.grid_t,
                fp32_head=self.fp32_head,
            )
        elif self.metar_head_type == "conv":
            self.head_metar = MetarRefinementHead(
                patch_size=patch_size,
                embed_dim=embed_dim,
                metar_channels=c_metar_out,
                static_channels=c_static,
                hidden_dim=metar_head_dim,
            )
        else:
            raise ValueError(f"Unsupported metar_head_type '{self.metar_head_type}'. Expected 'convgru' or 'conv'.")

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d, nn.Conv2d, nn.Conv1d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)

        # Orthogonal initialization for DiT trunk logical matrices (miniwx / NorMuon recipe)
        if self.init_style == "orthogonal":
            for blk in self.blocks:
                ortho_specs: list[tuple[nn.Linear, int]] = [
                    (blk.attn.qkv, 3),
                    (blk.attn.proj, 1),
                    (blk.mlp.w3, 1),
                ]
                if blk.mlp.fused:
                    ortho_specs.append((blk.mlp.w12, 2))
                else:
                    ortho_specs.extend([(blk.mlp.w1, 1), (blk.mlp.w2, 1)])
                for lin, splits in ortho_specs:
                    gain = math.sqrt((lin.out_features / float(splits)) / float(lin.in_features))
                    with torch.no_grad():
                        for chunk in lin.weight.chunk(splits, dim=0):
                            nn.init.orthogonal_(chunk, gain=gain)
                nn.init.xavier_uniform_(blk.adaln.down.weight)
            nn.init.xavier_uniform_(self.adaLN_final.down.weight)

        # FlashEdges Kaiming-He init for ConvGRU METAR head (well-conditioned GRU gates)
        if self.metar_head_type == "convgru":
            for m in self.head_metar.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            if self.head_metar.frame_emb is not None:
                nn.init.trunc_normal_(self.head_metar.frame_emb.weight, std=0.02)
        # Zero-init all AdaLN-Zero modulation up-projections
        for blk in self.blocks:
            nn.init.zeros_(blk.adaln.up.weight)
            nn.init.zeros_(blk.adaln.up.bias)
        nn.init.zeros_(self.adaLN_final.up.weight)
        nn.init.zeros_(self.adaLN_final.up.bias)
        # Zero-init final output projections so residual prediction starts near identity
        nn.init.zeros_(self.head_grid.air_out.weight)
        nn.init.zeros_(self.head_grid.air_out.bias)
        nn.init.zeros_(self.head_grid.head_2d.linear.weight)
        nn.init.zeros_(self.head_grid.head_2d.linear.bias)
        # Zero-init LandCoverEmbed, Solar2DEmbed & PastTendencyEmbed outputs for seamless warm-start
        if self.landcover_embed is not None:
            nn.init.zeros_(self.landcover_embed.to_tokens.weight)
            nn.init.zeros_(self.landcover_embed.to_tokens.bias)
            nn.init.zeros_(self.landcover_embed.to_metar.weight)
            nn.init.zeros_(self.landcover_embed.to_metar.bias)
        if self.solar_embed is not None:
            nn.init.zeros_(self.solar_embed.to_tokens_f0.weight)
            nn.init.zeros_(self.solar_embed.to_tokens_f0.bias)
            nn.init.zeros_(self.solar_embed.to_tokens_f1.weight)
            nn.init.zeros_(self.solar_embed.to_tokens_f1.bias)
            nn.init.zeros_(self.solar_embed.to_metar.weight)
            nn.init.zeros_(self.solar_embed.to_metar.bias)
        if self.tendency_embed is not None:
            w = self.tendency_embed.proj1.weight
            nn.init.xavier_uniform_(w.view(w.shape[0], -1))
            nn.init.zeros_(self.tendency_embed.to_tokens_f0.weight)
            nn.init.zeros_(self.tendency_embed.to_tokens_f0.bias)
            nn.init.zeros_(self.tendency_embed.to_tokens_f1.weight)
            nn.init.zeros_(self.tendency_embed.to_tokens_f1.bias)

    def _sinusoidal_time_emb(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_emb_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
        args = t.float().unsqueeze(-1) * freqs.view(*([1] * t.ndim), half) * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def encode_global_cond(self, global_cond: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 15)` or spatially varying `(B, n_blocks, 15)` global conditioning -> `(..., D)`."""
        t_flow = global_cond[..., -1]
        t_emb = self._sinusoidal_time_emb(t_flow).to(global_cond.dtype)
        return self.context_mlp(torch.cat([global_cond[..., :-1], t_emb], dim=-1))

    def embed_inputs(
        self,
        x_in: torch.Tensor,
        landcover: torch.Tensor | None = None,
        solar_2d: torch.Tensor | None = None,
        past_tendency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Tokenize 2-frame inputs and add optional LandCover, Solar2D, and PastTendency embeddings."""
        tokens = self.patch_embed(x_in)  # (B, 2 * Hp * Wp, D)
        aux_pix = None
        if self.landcover_embed is not None and landcover is not None:
            land_tok, land_pix = self.landcover_embed(landcover)
            tokens = tokens + torch.cat([land_tok, land_tok], dim=1)
            aux_pix = land_pix
        if self.solar_embed is not None and solar_2d is not None:
            sol_f0, sol_f1, sol_pix = self.solar_embed(solar_2d)
            tokens = tokens + torch.cat([sol_f0, sol_f1], dim=1)
            aux_pix = sol_pix if aux_pix is None else (aux_pix + sol_pix)
        if self.tendency_embed is not None and past_tendency is not None:
            tend_f0, tend_f1 = self.tendency_embed(past_tendency)
            tokens = tokens + torch.cat([tend_f0, tend_f1], dim=1)
        return tokens, aux_pix

    def decode_heads(
        self,
        tokens: torch.Tensor,
        H: int,
        W: int,
        ctx_metar: torch.Tensor,
        noisy_metar: torch.Tensor,
        ctx_metar_mask: torch.Tensor,
        static: torch.Tensor,
        global_cond: torch.Tensor,
        aux_pix: torch.Tensor | None = None,
        block_grid_hw: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode row-major `(B, 2*Hp*Wp, D)` final tokens through `head_grid` and `head_metar`."""
        Hp, Wp = H // self.patch_size[1], W // self.patch_size[2]
        n_tpf = Hp * Wp
        target_tokens = tokens[:, n_tpf:, :]

        pred_grid = self.head_grid(target_tokens, H=H, W=W)  # (B, 69, H, W)
        s = self.metar_trunk_grad_scale
        if self.metar_head_type == "convgru":
            if s <= 0.0:
                metar_tokens = tokens.detach()
            elif s == 1.0:
                metar_tokens = tokens
            else:
                metar_tokens = s * tokens + (1.0 - s) * tokens.detach()
            pred_metar = self.head_metar(
                metar_tokens,
                ctx_metar,
                noisy_metar,
                ctx_metar_mask,
                static,
                global_cond=global_cond,
                land_feat=aux_pix,
                block_grid_hw=block_grid_hw,
            )
        else:
            if s <= 0.0:
                metar_tokens = target_tokens.detach()
            elif s == 1.0:
                metar_tokens = target_tokens
            else:
                metar_tokens = s * target_tokens + (1.0 - s) * target_tokens.detach()
            pred_metar = self.head_metar(metar_tokens, ctx_metar, noisy_metar, ctx_metar_mask, static, land_feat=aux_pix)
        return pred_grid, pred_metar

    def forward(
        self,
        x_in: torch.Tensor,
        global_cond: torch.Tensor,
        ctx_metar: torch.Tensor,
        noisy_metar: torch.Tensor,
        ctx_metar_mask: torch.Tensor,
        static: torch.Tensor,
        landcover: torch.Tensor | None = None,
        solar_2d: torch.Tensor | None = None,
        past_tendency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_in:           (B, C_in, 2, H, W)
            global_cond:    (B, 15) with diffusion flow time `t_flow` in the LAST column
            ctx_metar:      (B, 6, H, W) clean normalized context METAR
            noisy_metar:    (B, 6, H, W) noisy target METAR at flow time t
            ctx_metar_mask: (B, 1, H, W) binary valid station mask in context
            static:         (B, 6, H, W) normalized static terrain + coords
            landcover:      optional (B, c_landcover, H, W) input-only fractional land cover + coast dist
            solar_2d:       optional (B, c_solar_2d, H, W) per-pixel 2D TOA solar insolation [t0, t0+1.5h, t0+3h]
            past_tendency:  optional (B, c_past_tendency, H, W) standardized past 3h tendency `(x_t - x_{t-3h}) / delta_std`
        Returns:
            pred_grid:  (B, 69, H, W)
            pred_metar: (B, 6, H, W)
        """
        B, _, T, H, W = x_in.shape
        assert T == 2, f"Expected T=2 (1 context + 1 target), got T={T}"

        c = self.encode_global_cond(global_cond)
        tokens, aux_pix = self.embed_inputs(
            x_in, landcover=landcover, solar_2d=solar_2d, past_tendency=past_tendency
        )
        Hp, Wp = H // self.patch_size[1], W // self.patch_size[2]

        ctx_noise_scale = None
        if self.training and self.kv_ctx_noise > 0.0:
            ctx_noise_scale = torch.rand(B, device=x_in.device, dtype=tokens.dtype) * self.kv_ctx_noise

        for blk in self.blocks:
            tokens = blk(tokens, self.rope, T, Hp, Wp, c, ctx_noise_scale)

        shift_f, scale_f = self.adaLN_final(c).unsqueeze(1).unbind(dim=2)
        tokens = self.norm_final(tokens) * (1.0 + scale_f) + shift_f

        return self.decode_heads(
            tokens=tokens,
            H=H,
            W=W,
            ctx_metar=ctx_metar,
            noisy_metar=noisy_metar,
            ctx_metar_mask=ctx_metar_mask,
            static=static,
            global_cond=global_cond,
            aux_pix=aux_pix,
        )
