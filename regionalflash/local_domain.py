"""Native local-window single-pass `flex_attention` for RegionalFlash v7.

Ported from FlashNet v2 (`flashnet_v2/local_domain.py`) and tailored to RegionalFlash's
quasi-equal-area 5.5 km CERRA Lambert Conformal Conic grid (`1069 x 1069`, padded to
`1088 x 1088` = `136 x 136` patches):

  1. **2D Spatial Macro-Block Layout (`MacroBlockLayout`)**:
     Permutes `(T=2, Hp, Wp)` tokens into compact `(n_by, n_bx, bh=8, bw=8, T=2)` macro-blocks
     aligned to exact `128`-token `flex_attention` tiles (`8 * 8 * 2 = 128`).
     Works identically across training crops (`128²`, `256²`, `512²`) and full Europe (`1088²`).
  2. **Analytic `BlockMask` Construction**:
     Builds `BlockMask.from_kv_blocks` analytically in `O((Q/128)(KV/128))` without dense
     `N²` allocation, with pure-integer `mask_mod` closures (100% `torch.compile` safe) and
     exact `sdpa_mask` fallback on CPU.
  3. **Zero-Weight-Surgery Wrapper (`LocalDomainRegionalFlash`)**:
     Shares every parameter of `RegionalFlashJiT3D` directly, supports XSA, `q_gain`,
     `PastTendencyEmbed`, zero-copy block-grouped `AdaLN`, spatially varying per-macro-block
     solar `AdaLN`, and drop-in compatibility with `flow.trainer_step`, `train.py`, and `train_ar.py`.
  4. **Zero-Tiling Full-Europe Single-Pass ODE Sampler (`sample_full_europe_local`)**:
     Eliminates overlapping multi-diffusion tiling (`sample_tiled_europe`) completely —
     zero tile seams, zero overlap averaging blur, and ~35-40% faster pan-European rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .flow import (
    C_CERRA,
    C_GRID,
    C_METAR,
    C_SAT,
    _build_grid_residual_mask,
    _build_metar_residual_mask,
    _expand_grid_delta_scale,
    _expand_metar_delta_scale,
    _make_time_schedule,
    structured_gaussian_noise,
)
from .model import RegionalFlashJiT3D
from .solar import solar_step_features, solar_step_insolation_2d_from_latlon

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover
    BlockMask = object  # type: ignore[misc,assignment]
    flex_attention = None  # type: ignore[assignment]
    _HAS_FLEX_ATTENTION = False

_COMPILED_FLEX_ATTN: Callable | None = None


def _get_compiled_flex_attention() -> Callable:
    """Return a process-wide compiled `flex_attention` singleton (avoids redundant recompilation)."""
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        assert flex_attention is not None
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.cache_size_limit = max(int(_dynamo.config.cache_size_limit), 64)
            if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
                _dynamo.config.accumulated_cache_size_limit = max(
                    int(_dynamo.config.accumulated_cache_size_limit), 256
                )
        except Exception:
            pass
        _COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=False)
    return _COMPILED_FLEX_ATTN


# ==============================================================================
# 1. 2D Spatial Macro-Block Token Layout (Aligned to 128-Token BlockMask Tiles)
# ==============================================================================

@dataclass(frozen=True)
class MacroBlockLayout:
    """Reversible mapping between row-major `(T, Hp, Wp)` and macro-block `(n_by, n_bx, bh, bw, T)`."""

    T: int
    Hp: int
    Wp: int
    bh: int
    bw: int

    @classmethod
    def for_grid(cls, T: int, Hp: int, Wp: int, target_block_tokens: int = 128) -> "MacroBlockLayout":
        """Choose `(bh, bw)` dividing `(Hp, Wp)` so `bh * bw * T` is as close to 128 as possible."""
        max_spatial = max(1, target_block_tokens // max(T, 1))
        best = (1, 1)
        best_score = (-1, -10**9)
        for bh in range(1, min(Hp, max_spatial) + 1):
            if Hp % bh != 0:
                continue
            for bw in range(1, min(Wp, max_spatial // bh) + 1):
                if Wp % bw != 0:
                    continue
                area = bh * bw
                score = (area, -abs(bh - bw))
                if score > best_score:
                    best_score = score
                    best = (bh, bw)
        return cls(T=T, Hp=Hp, Wp=Wp, bh=best[0], bw=best[1])

    @property
    def n_by(self) -> int:
        return self.Hp // self.bh

    @property
    def n_bx(self) -> int:
        return self.Wp // self.bw

    @property
    def n_blocks(self) -> int:
        return self.n_by * self.n_bx

    @property
    def block_tokens(self) -> int:
        return self.bh * self.bw * self.T

    @property
    def n_tokens(self) -> int:
        return self.T * self.Hp * self.Wp

    def grid_to_blocks(self, x_grid: torch.Tensor) -> torch.Tensor:
        """Convert `(B, T, Hp, Wp, D)` -> `(B, N, D)` in macro-block order `(n_by, n_bx, bh, bw, T)`."""
        B, T, Hp, Wp, D = x_grid.shape
        assert (T, Hp, Wp) == (self.T, self.Hp, self.Wp)
        return (
            x_grid.reshape(B, T, self.n_by, self.bh, self.n_bx, self.bw, D)
            .permute(0, 2, 4, 3, 5, 1, 6)
            .reshape(B, self.n_tokens, D)
            .contiguous()
        )

    def flat_rowmajor_to_blocks(self, x_rm: torch.Tensor) -> torch.Tensor:
        """Convert row-major `(B, T*Hp*Wp, D)` -> macro-block `(B, N, D)`."""
        B, N, D = x_rm.shape
        assert N == self.n_tokens
        return self.grid_to_blocks(x_rm.reshape(B, self.T, self.Hp, self.Wp, D))

    def blocks_to_grid(self, x_blk: torch.Tensor) -> torch.Tensor:
        """Convert macro-block `(B, N, D)` -> `(B, T, Hp, Wp, D)`."""
        B, N, D = x_blk.shape
        assert N == self.n_tokens
        return (
            x_blk.reshape(B, self.n_by, self.n_bx, self.bh, self.bw, self.T, D)
            .permute(0, 5, 1, 3, 2, 4, 6)
            .reshape(B, self.T, self.Hp, self.Wp, D)
            .contiguous()
        )

    def blocks_to_flat_rowmajor(self, x_blk: torch.Tensor) -> torch.Tensor:
        """Convert macro-block `(B, N, D)` -> row-major `(B, T*Hp*Wp, D)`."""
        B, N, D = x_blk.shape
        return self.blocks_to_grid(x_blk).reshape(B, N, D)

    def token_indices_tyx(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return 1D `(t_idx, py_idx, px_idx)` of length `n_tokens` in macro-block order (int32)."""
        by = torch.arange(self.n_by, device=device, dtype=torch.int32)
        bx = torch.arange(self.n_bx, device=device, dtype=torch.int32)
        ly = torch.arange(self.bh, device=device, dtype=torch.int32)
        lx = torch.arange(self.bw, device=device, dtype=torch.int32)
        tt = torch.arange(self.T, device=device, dtype=torch.int32)
        g_by, g_bx, g_ly, g_lx, g_t = torch.meshgrid(by, bx, ly, lx, tt, indexing="ij")
        py = (g_by * self.bh + g_ly).reshape(-1).contiguous()
        px = (g_bx * self.bw + g_lx).reshape(-1).contiguous()
        t_out = g_t.reshape(-1).contiguous()
        return t_out, py, px


# ==============================================================================
# 2. Analytic BlockMask Construction (O((Q/128)(KV/128)), Zero Dense N² OOM)
# ==============================================================================

@dataclass
class CachedLocalMask:
    backend: str
    window_radius: int
    layout: MacroBlockLayout
    mask: object
    t_idx: torch.Tensor
    py_idx: torch.Tensor
    px_idx: torch.Tensor


def _dense_blocks_to_ordered(dense_bool: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d_i32 = dense_bool.to(dtype=torch.int32)
    num_blocks = d_i32.sum(dim=-1).to(torch.int32, memory_format=torch.contiguous_format)
    indices = torch.argsort(d_i32, dim=-1, descending=True, stable=True).to(
        torch.int32, memory_format=torch.contiguous_format
    )
    return num_blocks, indices


def _build_analytic_block_mask(
    qy: torch.Tensor,
    qx: torch.Tensor,
    ky: torch.Tensor,
    kx: torch.Tensor,
    radius_y: int,
    radius_x: int,
    mask_mod: Callable,
    block_size: int = 128,
    allow_full_blocks: bool = True,
) -> "BlockMask":
    """Analytically construct a `BlockMask` without materializing a dense `Q x KV` matrix."""
    Q_LEN = int(qy.shape[0])
    KV_LEN = int(ky.shape[0])
    device = qy.device
    n_q_blk = (Q_LEN + block_size - 1) // block_size
    n_kv_blk = (KV_LEN + block_size - 1) // block_size

    def _block_minmax(vals: torch.Tensor, n_blk: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = int(vals.shape[0])
        pad = n_blk * block_size - L
        if pad > 0:
            v_min_pad = torch.cat([vals, torch.full((pad,), int(vals.max().item()), dtype=vals.dtype, device=device)])
            v_max_pad = torch.cat([vals, torch.full((pad,), int(vals.min().item()), dtype=vals.dtype, device=device)])
        else:
            v_min_pad = v_max_pad = vals
        bmin = v_min_pad.view(n_blk, block_size).amin(dim=1)
        bmax = v_max_pad.view(n_blk, block_size).amax(dim=1)
        is_complete = torch.ones((n_blk,), dtype=torch.bool, device=device)
        if pad > 0:
            is_complete[-1] = False
        return bmin, bmax, is_complete

    qy_min, qy_max, q_complete = _block_minmax(qy, n_q_blk)
    qx_min, qx_max, _ = _block_minmax(qx, n_q_blk)
    ky_min, ky_max, k_complete = _block_minmax(ky, n_kv_blk)
    kx_min, kx_max, _ = _block_minmax(kx, n_kv_blk)

    min_dy = torch.clamp(torch.maximum(qy_min[:, None] - ky_max[None, :], ky_min[None, :] - qy_max[:, None]), min=0)
    min_dx = torch.clamp(torch.maximum(qx_min[:, None] - kx_max[None, :], kx_min[None, :] - qx_max[:, None]), min=0)
    any_valid = (min_dy <= radius_y) & (min_dx <= radius_x)

    if allow_full_blocks:
        max_dy = torch.maximum((qy_max[:, None] - ky_min[None, :]).abs(), (ky_max[None, :] - qy_min[:, None]).abs())
        max_dx = torch.maximum((qx_max[:, None] - kx_min[None, :]).abs(), (kx_max[None, :] - qx_min[:, None]).abs())
        all_valid = (max_dy <= radius_y) & (max_dx <= radius_x) & q_complete[:, None] & k_complete[None, :]
        partial_blocks = any_valid & (~all_valid)
        p_num, p_idx = _dense_blocks_to_ordered(partial_blocks[None, None])
        f_num, f_idx = _dense_blocks_to_ordered(all_valid[None, None])
    else:
        p_num, p_idx = _dense_blocks_to_ordered(any_valid[None, None])
        f_num, f_idx = None, None

    return BlockMask.from_kv_blocks(
        p_num,
        p_idx,
        f_num,
        f_idx,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
        seq_lengths=(Q_LEN, KV_LEN),
    )


def build_local_attention_mask(
    layout: MacroBlockLayout,
    device: torch.device,
    window_radius: int = 8,
    prefix_attn: bool = False,
    backend: str = "auto",
) -> CachedLocalMask:
    """Build and return the Chebyshev local-window mask for a `MacroBlockLayout`."""
    resolved = ("flex" if (device.type == "cuda" and _HAS_FLEX_ATTENTION) else "sdpa_mask") if backend == "auto" else backend
    if resolved == "flex" and not _HAS_FLEX_ATTENTION:
        raise RuntimeError("backend='flex' requested, but torch.nn.attention.flex_attention is unavailable")

    t_idx, py_idx, px_idx = layout.token_indices_tyx(device)
    is_tgt = (t_idx >= 1)
    r = int(window_radius)

    if resolved == "flex":
        def _self_mod(b, h, q_idx, kv_idx):
            ok = ((py_idx[q_idx] - py_idx[kv_idx]).abs() <= r) & ((px_idx[q_idx] - px_idx[kv_idx]).abs() <= r)
            if prefix_attn:
                ok = ok & ((~is_tgt[kv_idx]) | is_tgt[q_idx])
            return ok

        mask: object = _build_analytic_block_mask(
            py_idx,
            px_idx,
            py_idx,
            px_idx,
            r,
            r,
            _self_mod,
            allow_full_blocks=(not prefix_attn),
        )
    else:
        mask_b = ((py_idx[:, None] - py_idx[None, :]).abs() <= r) & ((px_idx[:, None] - px_idx[None, :]).abs() <= r)
        if prefix_attn:
            mask_b = mask_b & ((~is_tgt[None, :]) | is_tgt[:, None])
        mask = mask_b

    return CachedLocalMask(
        backend=resolved,
        window_radius=r,
        layout=layout,
        mask=mask,
        t_idx=t_idx,
        py_idx=py_idx,
        px_idx=px_idx,
    )


# ==============================================================================
# 3. Zero-Weight-Surgery Local-Window Wrapper Around RegionalFlashJiT3D
# ==============================================================================

class LocalDomainRegionalFlash(nn.Module):
    """Wraps `RegionalFlashJiT3D` to execute native Chebyshev local-window `flex_attention`.

    Shares every parameter of `base_model` directly (zero weight copies). Drop-in compatible
    with `flow.trainer_step`, `flow.sample_next_step`, `train.py`, `train_ar.py`, and
    `sample_full_europe_local`.
    """

    def __init__(
        self,
        base_model: RegionalFlashJiT3D,
        window_radius: int = 8,
        backend: str = "auto",
        compile_flex: bool = True,
        mlp_chunk_tokens: int = 65536,
    ):
        super().__init__()
        self.model = base_model
        self.window_radius = int(window_radius)
        self.backend = str(backend)
        self.mlp_chunk_tokens = int(mlp_chunk_tokens)
        self._mask_cache: dict[tuple, CachedLocalMask] = {}

        if _HAS_FLEX_ATTENTION:
            self._flex_fn = _get_compiled_flex_attention() if compile_flex else flex_attention
        else:
            self._flex_fn = None

    # Forward standard RegionalFlashJiT3D metadata properties for drop-in compatibility
    @property
    def patch_size(self) -> tuple[int, int, int]:
        return self.model.patch_size

    @property
    def embed_dim(self) -> int:
        return self.model.embed_dim

    @property
    def c_landcover(self) -> int:
        return self.model.c_landcover

    @property
    def c_solar_2d(self) -> int:
        return self.model.c_solar_2d

    @property
    def c_past_tendency(self) -> int:
        return self.model.c_past_tendency

    @property
    def metar_trunk_grad_scale(self) -> float:
        return self.model.metar_trunk_grad_scale

    @property
    def blocks(self) -> nn.ModuleList:
        return self.model.blocks

    def get_mask(self, T: int, Hp: int, Wp: int, device: torch.device) -> CachedLocalMask:
        layout = MacroBlockLayout.for_grid(T=T, Hp=Hp, Wp=Wp)
        key = (layout, self.window_radius, self.model.prefix_attn, self.backend, str(device))
        cached = self._mask_cache.get(key)
        if cached is None:
            cached = build_local_attention_mask(
                layout=layout,
                device=device,
                window_radius=self.window_radius,
                prefix_attn=self.model.prefix_attn,
                backend=self.backend,
            )
            self._mask_cache[key] = cached
        return cached

    def _run_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: object,
        backend: str,
    ) -> torch.Tensor:
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v)
        if backend == "flex":
            assert self._flex_fn is not None
            return self._flex_fn(q, k, v, block_mask=mask)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def _apply_chunked_mlp(self, mlp: nn.Module, h: torch.Tensor) -> torch.Tensor:
        N = h.shape[1]
        cs = self.mlp_chunk_tokens
        if cs <= 0 or N <= cs or torch.is_grad_enabled():
            return mlp(h)
        out = torch.empty_like(h)
        for s in range(0, N, cs):
            out[:, s : s + cs, :] = mlp(h[:, s : s + cs, :])
        return out

    @staticmethod
    def _adaln_grouped(
        adaln_mod: nn.Module,
        c_blocks: torch.Tensor,  # (B, D) or (B, n_blocks, D)
        n_blocks: int,
    ) -> tuple[torch.Tensor, ...]:
        """Zero-copy AdaLN params shaped `(B, 1, 1, D)` or `(B, n_blocks, 1, D)` for block broadcasting."""
        if c_blocks.ndim == 2:
            return tuple(p[:, None, None, :] for p in adaln_mod(c_blocks).unbind(dim=1))
        B, nb, D = c_blocks.shape
        assert nb == n_blocks, f"Expected {n_blocks} macro-blocks in global_cond, got {nb}"
        p = adaln_mod(c_blocks.reshape(B * nb, D)).reshape(B, nb, 1, -1, D)
        return p.unbind(dim=3)

    @staticmethod
    def _modulate_blocks(
        h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, nb: int, bt: int
    ) -> torch.Tensor:
        B, N, D = h.shape
        return (h.view(B, nb, bt, D) * (1.0 + scale) + shift).reshape(B, N, D)

    @staticmethod
    def _gate_add_blocks(
        x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor, nb: int, bt: int
    ) -> torch.Tensor:
        B, N, D = x.shape
        return x + (gate * y.view(B, nb, bt, D)).reshape(B, N, D)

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
        m = self.model
        B, _, T, H, W = x_in.shape
        assert T == 2, f"Expected T=2 (1 context + 1 target), got T={T}"
        Hp, Wp = H // m.patch_size[1], W // m.patch_size[2]

        c = m.encode_global_cond(global_cond)
        tokens_rm, aux_pix = m.embed_inputs(
            x_in, landcover=landcover, solar_2d=solar_2d, past_tendency=past_tendency
        )

        cm = self.get_mask(T=T, Hp=Hp, Wp=Wp, device=tokens_rm.device)
        layout = cm.layout
        nb, bt = layout.n_blocks, layout.block_tokens
        x = layout.flat_rowmajor_to_blocks(tokens_rm)  # (B, N, D)
        N = layout.n_tokens

        ctx_noise_scale = None
        is_ctx = None
        if self.training and m.kv_ctx_noise > 0.0:
            ctx_noise_scale = torch.rand(B, device=x.device, dtype=x.dtype) * m.kv_ctx_noise
            is_ctx = (cm.t_idx == 0).view(1, 1, N, 1)

        for blk in m.blocks:
            sh_a, sc_a, g_a, sh_m, sc_m, g_m = self._adaln_grouped(blk.adaln, c, nb)

            # (a) Local 2D Windowed Self-Attention
            h = self._modulate_blocks(blk.norm1(x), sc_a, sh_a, nb, bt)
            sa = blk.attn
            qkv = sa.qkv(h).reshape(B, N, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = sa.q_norm(qkv[0]), sa.k_norm(qkv[1]), qkv[2]
            if is_ctx is not None and ctx_noise_scale is not None:
                sb = ctx_noise_scale.clamp(min=0.0).view(-1, 1, 1, 1)
                for is_k in (True, False):
                    t_cur = k if is_k else v
                    r = t_cur.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    y = t_cur + (sb / math.sqrt(sa.head_dim)) * r * torch.randn_like(t_cur)
                    y = y * (r / y.norm(dim=-1, keepdim=True).clamp(min=1e-6))
                    t_new = torch.where(is_ctx, y, t_cur)
                    if is_k:
                        k = t_new
                    else:
                        v = t_new
            q, k = m.rope.apply_indexed(q, k, cm.t_idx, cm.py_idx, cm.px_idx, T, Hp, Wp)
            if sa.q_gain is not None:
                q = q * sa.q_gain.to(dtype=q.dtype)[None, :, None, None]

            attn_out = self._run_attn(q, k, v, cm.mask, cm.backend)
            if sa.use_xsa:
                vn = F.normalize(v.float(), dim=-1, eps=1e-6).to(dtype=attn_out.dtype)
                attn_out = attn_out - (attn_out * vn).sum(dim=-1, keepdim=True) * vn
            attn_out = sa.proj(attn_out.transpose(1, 2).reshape(B, N, m.embed_dim))
            x = self._gate_add_blocks(x, attn_out, g_a, nb, bt)

            # (b) SwiGLU MLP (optionally token-chunked during inference)
            h = self._modulate_blocks(blk.norm2(x), sc_m, sh_m, nb, bt)
            x = self._gate_add_blocks(x, self._apply_chunked_mlp(blk.mlp, h), g_m, nb, bt)

        # Final block-grouped AdaLN -> permute back to row-major for grid & METAR heads
        sh_f, sc_f = self._adaln_grouped(m.adaLN_final, c, nb)
        x = self._modulate_blocks(m.norm_final(x), sc_f, sh_f, nb, bt)
        tokens_out = layout.blocks_to_flat_rowmajor(x)

        return m.decode_heads(
            tokens=tokens_out,
            H=H,
            W=W,
            ctx_metar=ctx_metar,
            noisy_metar=noisy_metar,
            ctx_metar_mask=ctx_metar_mask,
            static=static,
            global_cond=global_cond,
            aux_pix=aux_pix,
            block_grid_hw=(layout.n_by, layout.n_bx),
        )


# ==============================================================================
# 4. Zero-Tiling Full-Europe Single-Pass Rectified Flow ODE Sampler
# ==============================================================================

def _pad_right_bottom(t: torch.Tensor, pad_h: int, pad_w: int, mode: str) -> torch.Tensor:
    """Pad trailing `(H, W)` on bottom and right only so top-left origin stays exact."""
    if pad_h == 0 and pad_w == 0:
        return t
    if t.ndim == 2:
        return F.pad(t.unsqueeze(0).unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode).squeeze(0).squeeze(0)
    if t.ndim == 3:
        return F.pad(t.unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode).squeeze(0)
    return F.pad(t, (0, pad_w, 0, pad_h), mode=mode)


def _compute_block_global_cond_base(
    lat_pad_np: np.ndarray,
    lon_pad_np: np.ndarray,
    layout: MacroBlockLayout,
    patch_xy: int,
    time_feats: torch.Tensor,
    ctx_unix_s: float,
    tgt_unix_s: float,
    noon_unix_s: float,
    device: torch.device,
) -> torch.Tensor:
    """Build `(1, n_blocks, 14)` spatially varying solar + lat/lon conditioning per macro-block."""
    block_h_px = layout.bh * patch_xy
    block_w_px = layout.bw * patch_xy
    tf_np = time_feats.detach().cpu().numpy().astype(np.float32)
    out = np.empty((layout.n_blocks, 14), dtype=np.float32)
    bi = 0
    for by in range(layout.n_by):
        cy = min(lat_pad_np.shape[0] - 1, by * block_h_px + block_h_px // 2)
        for bx in range(layout.n_bx):
            cx = min(lat_pad_np.shape[1] - 1, bx * block_w_px + block_w_px // 2)
            c_lat = float(lat_pad_np[cy, cx])
            c_lon = float(lon_pad_np[cy, cx])
            lat_n = np.float32((c_lat - 48.0) / 15.0)
            lon_n = np.float32((c_lon - 10.0) / 25.0)
            sol_8 = solar_step_features(ctx_unix_s, tgt_unix_s, noon_unix_s, c_lon, c_lat)
            out[bi, :4] = tf_np
            out[bi, 4] = lat_n
            out[bi, 5] = lon_n
            out[bi, 6:14] = sol_8
            bi += 1
    return torch.from_numpy(out).unsqueeze(0).to(device=device, dtype=time_feats.dtype)


@torch.no_grad()
def sample_full_europe_local(
    local_model: LocalDomainRegionalFlash,
    grid_ctx_full: torch.Tensor,
    metar_ctx_full: torch.Tensor,
    sat_mask_full: torch.Tensor,
    radar_mask_full: torch.Tensor,
    metar_mask_full: torch.Tensor,
    static_full: torch.Tensor,
    time_feats: torch.Tensor,
    lat_full: torch.Tensor,
    lon_full: torch.Tensor,
    ctx_unix_s: float,
    tgt_unix_s: float,
    noon_unix_s: float,
    n_steps: int = 11,
    solver: str = "heun",
    t_power: float = 1.0,
    use_residual: bool = True,
    noise_rho: float = 0.0,
    seed: int = 42,
    landcover_full: torch.Tensor | None = None,
    solar_2d_full: torch.Tensor | None = None,
    past_tendency_full: torch.Tensor | None = None,
    cerra_t0_unix_s: float | None = None,
    sat_mask_tgt_full: torch.Tensor | None = None,
    radar_mask_tgt_full: torch.Tensor | None = None,
    deterministic: bool = False,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass full-Europe Rectified Flow ODE sampler using native local-window `flex_attention`.

    Pads `(H_full, W_full)` (e.g. `1069 x 1069`) to the next `8 * patch_xy` (`64`-px) multiple
    (`1088 x 1088` = `136 x 136` patches = `17 x 17` exact 128-token macro-blocks), runs the
    full continent in ONE forward pass per ODE evaluation with spatially varying per-macro-block
    solar `AdaLN`, and crops cleanly back to `(H_full, W_full)`.
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ODE solver '{solver}'. Expected 'euler' or 'heun'.")

    device = grid_ctx_full.device
    _, H_full, W_full = grid_ctx_full.shape
    sm_tgt_full = sat_mask_tgt_full if sat_mask_tgt_full is not None else sat_mask_full
    rm_tgt_full = radar_mask_tgt_full if radar_mask_tgt_full is not None else radar_mask_full

    ph, pw = int(local_model.patch_size[1]), int(local_model.patch_size[2])
    assert ph == pw, f"Expected square spatial patches, got ({ph}, {pw})"
    # Align to 8 * patch_xy (= 64 px for patch=8) so bh=8, bw=8, T=2 -> exact 128-token blocks
    align_h = ph * 8
    align_w = pw * 8
    H_pad = ((H_full + align_h - 1) // align_h) * align_h
    W_pad = ((W_full + align_w - 1) // align_w) * align_w
    pad_h = H_pad - H_full
    pad_w = W_pad - W_full

    met_any_full = metar_mask_full.any(dim=0, keepdim=True).float()

    # Pad static & context fields on bottom/right (replicate for continuous fields, 0 for sparse METAR)
    g0 = _pad_right_bottom(grid_ctx_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    sm0 = _pad_right_bottom(sat_mask_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    sm1 = _pad_right_bottom(sm_tgt_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    rm0 = _pad_right_bottom(radar_mask_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    rm1 = _pad_right_bottom(rm_tgt_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    st = _pad_right_bottom(static_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    lc = (
        _pad_right_bottom(landcover_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
        if landcover_full is not None else None
    )
    pt = (
        _pad_right_bottom(past_tendency_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
        if past_tendency_full is not None else None
    )
    m0 = _pad_right_bottom(metar_ctx_full, pad_h, pad_w, mode="constant").unsqueeze(0)
    ma = _pad_right_bottom(met_any_full, pad_h, pad_w, mode="constant").unsqueeze(0)

    lat_pad_np = _pad_right_bottom(lat_full, pad_h, pad_w, mode="replicate").detach().cpu().numpy()
    lon_pad_np = _pad_right_bottom(lon_full, pad_h, pad_w, mode="replicate").detach().cpu().numpy()

    if solar_2d_full is None and getattr(local_model, "c_solar_2d", 0) > 0:
        t0_cerra_s = float(cerra_t0_unix_s) if cerra_t0_unix_s is not None else float(ctx_unix_s - 7200.0)
        sol_pad_np = solar_step_insolation_2d_from_latlon(
            t0_cerra_s, lat_pad_np, lon_pad_np, step_hours=float(config.STEP_HOURS),
        )
        sol: torch.Tensor | None = torch.from_numpy(sol_pad_np).unsqueeze(0).to(device=device, dtype=grid_ctx_full.dtype)
    elif solar_2d_full is not None:
        sol = _pad_right_bottom(solar_2d_full, pad_h, pad_w, mode="replicate").unsqueeze(0)
    else:
        sol = None

    Hp, Wp = H_pad // ph, W_pad // pw
    layout = MacroBlockLayout.for_grid(T=2, Hp=Hp, Wp=Wp)
    gc_base = _compute_block_global_cond_base(
        lat_pad_np, lon_pad_np, layout, ph, time_feats, ctx_unix_s, tgt_unix_s, noon_unix_s, device
    )  # (1, n_blocks, 14)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if deterministic:
        xt_grid = torch.zeros((1, C_GRID, H_pad, W_pad), device=device, dtype=torch.float32)
        xt_metar = torch.zeros((1, C_METAR, H_pad, W_pad), device=device, dtype=torch.float32)
        n_steps = 1
        solver = "euler"
    else:
        xt_grid = structured_gaussian_noise((1, C_GRID, H_pad, W_pad), device, torch.float32, rho=noise_rho, generator=gen)
        xt_metar = torch.randn((1, C_METAR, H_pad, W_pad), device=device, dtype=torch.float32, generator=gen)

    frame0 = torch.cat([g0, m0, sm0, rm0, ma, st], dim=1)
    nb = layout.n_blocks

    def _eval_x0(xt_g: torch.Tensor, xt_m: torch.Tensor, t_val: torch.Tensor, release_metar: bool) -> tuple[torch.Tensor, torch.Tensor]:
        t_blk = torch.full((1, nb, 1), float(t_val.item()), device=device, dtype=gc_base.dtype)
        global_cond = torch.cat([gc_base, t_blk], dim=-1)  # (1, nb, 15)
        frame1 = torch.cat(
            [xt_g.to(grid_ctx_full.dtype), xt_m.to(metar_ctx_full.dtype), sm1, rm1, ma, st],
            dim=1,
        )
        x_in = torch.stack([frame0, frame1], dim=2)
        x0_g, x0_m = local_model(
            x_in=x_in,
            global_cond=global_cond,
            ctx_metar=m0,
            noisy_metar=xt_m.to(metar_ctx_full.dtype),
            ctx_metar_mask=ma,
            static=st,
            landcover=lc,
            solar_2d=sol,
            past_tendency=pt,
        )
        x0_g = x0_g.float().clone()
        x0_m = x0_m.float()

        # On-manifold forcing: zero off-coverage SatWeave & OPERA Radar x0 at every step
        x0_g[:, C_CERRA : C_CERRA + C_SAT] = torch.where(
            sm1 > 0.5, x0_g[:, C_CERRA : C_CERRA + C_SAT], torch.zeros_like(x0_g[:, C_CERRA : C_CERRA + C_SAT])
        )
        x0_g[:, C_CERRA + C_SAT :] = torch.where(
            rm1 > 0.5, x0_g[:, C_CERRA + C_SAT :], torch.zeros_like(x0_g[:, C_CERRA + C_SAT :])
        )
        if not release_metar:
            x0_m = torch.where(ma > 0.5, x0_m, torch.zeros_like(x0_m))
        return x0_g, x0_m

    ts = _make_time_schedule(n_steps, t_power, device)
    for i in range(n_steps):
        t_cur = ts[i]
        t_nxt = ts[i + 1]
        is_last = (i == n_steps - 1)
        x0_g1, x0_m1 = _eval_x0(xt_grid, xt_metar, t_cur, release_metar=is_last)

        if is_last:
            xt_grid, xt_metar = x0_g1, x0_m1
        elif solver == "euler":
            ratio = float(((t_cur - t_nxt) / t_cur.clamp(min=1e-5)).item())
            xt_grid = (1.0 - ratio) * xt_grid + ratio * x0_g1
            xt_metar = (1.0 - ratio) * xt_metar + ratio * x0_m1
        else:
            dt = float((t_cur - t_nxt).item())
            t_cur_f = float(t_cur.clamp(min=1e-5).item())
            t_nxt_f = float(t_nxt.clamp(min=1e-5).item())
            v_g1 = (xt_grid - x0_g1) / t_cur_f
            v_m1 = (xt_metar - x0_m1) / t_cur_f
            xt_g_pred = xt_grid - dt * v_g1
            xt_m_pred = xt_metar - dt * v_m1
            x0_g2, x0_m2 = _eval_x0(xt_g_pred, xt_m_pred, t_nxt, release_metar=False)
            v_g2 = (xt_g_pred - x0_g2) / t_nxt_f
            v_m2 = (xt_m_pred - x0_m2) / t_nxt_f
            xt_grid = xt_grid - 0.5 * dt * (v_g1 + v_g2)
            xt_metar = xt_metar - 0.5 * dt * (v_m1 + v_m2)

    # Crop back to exact (H_full, W_full) before adding residual context
    xt_g_crop = xt_grid[0, :, :H_full, :W_full].to(grid_ctx_full.dtype)
    xt_m_crop = xt_metar[0, :, :H_full, :W_full].to(metar_ctx_full.dtype)

    if use_residual:
        g_rmask = _build_grid_residual_mask(device).squeeze(0)
        m_rmask = _build_metar_residual_mask(device).squeeze(0)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, xt_g_crop.dtype, unbatched=True)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, xt_m_crop.dtype, unbatched=True)
        g_step = xt_g_crop * g_scale if g_scale is not None else xt_g_crop
        m_step = xt_m_crop * m_scale if m_scale is not None else xt_m_crop
        pred_grid_full = torch.where(g_rmask, g_step + grid_ctx_full, xt_g_crop)
        pred_metar_full = torch.where(m_rmask & metar_mask_full.bool(), m_step + metar_ctx_full, xt_m_crop)
    else:
        pred_grid_full, pred_metar_full = xt_g_crop, xt_m_crop

    return pred_grid_full, pred_metar_full
