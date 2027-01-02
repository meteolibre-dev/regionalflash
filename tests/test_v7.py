"""Comprehensive unit tests for RegionalFlash v7 (local flex_attention, Clean-Anchored DRFM, miniwx upgrades)."""

from __future__ import annotations

import math
import time

import torch

from regionalflash import config
from regionalflash.flow import C_CERRA, C_GRID, C_METAR, compute_past_tendency, sample_next_step, trainer_step
from regionalflash.local_domain import (
    LocalDomainRegionalFlash,
    MacroBlockLayout,
    build_local_attention_mask,
    sample_full_europe_local,
)
from regionalflash.model import (
    RegionalFlashJiT3D,
    infer_air_attn_heads,
    infer_fused_swiglu,
    infer_metar_head_type,
    infer_past_tendency_channels,
    infer_solar_2d_channels,
    infer_use_q_gain,
)
from regionalflash.optim import _polar_express_ortho, build_optimizer, lr_multiplier, set_lr_multiplier
from regionalflash.train import build_cerra_channel_weights
from regionalflash.train_ar import diff_flow_step, flow_rollout_step


def _make_tiny_v7_model(
    *,
    img_size: tuple[int, int] = (64, 64),
    depth: int = 2,
    embed_dim: int = 128,
    num_heads: int = 4,
    prefix_attn: bool = False,
    c_landcover: int = 7,
    c_solar_2d: int = 3,
    c_past_tendency: int = C_GRID,
    air_attn_heads: int = 8,
    use_xsa: bool = True,
    use_q_gain: bool = True,
    fused_swiglu: bool = True,
    fp32_head: bool = True,
    init_style: str = "orthogonal",
    metar_trunk_grad_scale: float = 0.5,
    nonzero_gates: bool = True,
) -> RegionalFlashJiT3D:
    torch.manual_seed(0)
    m = RegionalFlashJiT3D(
        img_size=img_size,
        patch_size=(1, 8, 8),
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        adaln_rank=32,
        prefix_attn=prefix_attn,
        metar_head_dim=32,
        metar_head_type="convgru",
        metar_head_layers=1,
        metar_trunk_grad_scale=metar_trunk_grad_scale,
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        c_past_tendency=c_past_tendency,
        air_attn_heads=air_attn_heads,
        use_xsa=use_xsa,
        use_q_gain=use_q_gain,
        fused_swiglu=fused_swiglu,
        fp32_head=fp32_head,
        init_style=init_style,
    )
    if nonzero_gates:
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() == 0.0:
                    p.normal_(mean=0.0, std=0.05)
    return m.eval()


def test_macro_block_layout_and_europe_block_mask() -> None:
    # Full Europe 1069x1069 padded to 1088x1088 -> Hp=Wp=136 -> exact 128-token (8, 8, T=2) blocks
    lay_eu = MacroBlockLayout.for_grid(T=2, Hp=136, Wp=136)
    assert (lay_eu.bh, lay_eu.bw) == (8, 8)
    assert lay_eu.block_tokens == 128
    assert lay_eu.n_blocks == 17 * 17
    assert lay_eu.n_tokens == 2 * 136 * 136

    # Analytic BlockMask builds in <1s without OOM and achieves >97% sparsity at r=8
    cm = build_local_attention_mask(lay_eu, device=torch.device("cpu"), window_radius=8, backend="flex")
    assert cm.mask.sparsity() > 97.0, f"Unexpected sparsity: {cm.mask.sparsity():.2f}%"

    # Round-trip invertibility on non-square grid
    lay = MacroBlockLayout.for_grid(T=2, Hp=16, Wp=24)
    x_grid = torch.randn(2, 2, 16, 24, 16)
    x_blk = lay.grid_to_blocks(x_grid)
    assert torch.equal(lay.blocks_to_grid(x_blk), x_grid)
    x_rm = x_grid.reshape(2, 2 * 16 * 24, 16)
    assert torch.equal(lay.flat_rowmajor_to_blocks(x_rm), x_blk)
    assert torch.equal(lay.blocks_to_flat_rowmajor(x_blk), x_rm)


def test_local_domain_exact_equivalence_with_standard_model() -> None:
    for prefix_attn in (False, True):
        H, W = 64, 64  # 8x8 patches
        m = _make_tiny_v7_model(img_size=(H, W), depth=2, prefix_attn=prefix_attn)
        wrap = LocalDomainRegionalFlash(m, window_radius=16, backend="sdpa_mask", compile_flex=False).eval()

        torch.manual_seed(42)
        B = 2
        x_in = torch.randn(B, m.c_in, 2, H, W)
        gc = torch.randn(B, 15)
        ctx_m = torch.randn(B, C_METAR, H, W)
        noisy_m = torch.randn(B, C_METAR, H, W)
        m_mask = (torch.rand(B, 1, H, W) > 0.9).float()
        static = torch.randn(B, 6, H, W)
        lc = torch.randn(B, 7, H, W)
        sol = torch.randn(B, 3, H, W)
        pt = torch.randn(B, C_GRID, H, W)

        with torch.no_grad():
            g_ref, m_ref = m(x_in, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)
            g_loc, m_loc = wrap(x_in, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)

        assert torch.allclose(g_ref, g_loc, atol=1e-4), f"grid diff={(g_ref - g_loc).abs().max():.3e}"
        assert torch.allclose(m_ref, m_loc, atol=1e-4), f"metar diff={(m_ref - m_loc).abs().max():.3e}"


def test_strict_spatial_locality() -> None:
    # Perturbing far-east pixels outside 1-layer radius r=2 must have EXACT 0.0 effect on far-west pred_grid
    H, W = 64, 192  # 8 x 24 patches
    m = _make_tiny_v7_model(img_size=(H, W), depth=1)
    wrap = LocalDomainRegionalFlash(m, window_radius=2, backend="sdpa_mask", compile_flex=False).eval()

    torch.manual_seed(7)
    x_a = torch.randn(1, m.c_in, 2, H, W)
    x_b = x_a.clone()
    x_b[..., :, 160:] += 5.0  # patch px >= 20; distance to px < 4 is >= 16 >> radius 2
    gc = torch.randn(1, 15)
    ctx_m = torch.randn(1, C_METAR, H, W)
    noisy_m = torch.randn(1, C_METAR, H, W)
    m_mask = torch.zeros(1, 1, H, W)
    static = torch.randn(1, 6, H, W)
    lc = torch.randn(1, 7, H, W)
    sol = torch.randn(1, 3, H, W)
    pt = torch.randn(1, C_GRID, H, W)

    with torch.no_grad():
        ga, _ = wrap(x_a, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)
        gb, _ = wrap(x_b, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)

    assert (ga[..., :32] - gb[..., :32]).abs().max().item() == 0.0
    assert (ga[..., 160:] - gb[..., 160:]).abs().max().item() > 1e-3


def test_flex_attention_matches_sdpa_and_per_block_adaln_and_grads() -> None:
    H, W = 64, 128  # 8 x 16 patches -> 2 macro-blocks (bh=8, bw=8, T=2)
    m = _make_tiny_v7_model(img_size=(H, W), depth=2, metar_trunk_grad_scale=0.5)
    w_sdpa = LocalDomainRegionalFlash(m, window_radius=4, backend="sdpa_mask", compile_flex=False).eval()
    w_flex = LocalDomainRegionalFlash(m, window_radius=4, backend="flex", compile_flex=False).eval()

    torch.manual_seed(9)
    x_in = torch.randn(1, m.c_in, 2, H, W)
    gc_blk = torch.randn(1, 2, 15)  # 2 spatially varying macro-blocks!
    ctx_m = torch.randn(1, C_METAR, H, W)
    noisy_m = torch.randn(1, C_METAR, H, W)
    m_mask = (torch.rand(1, 1, H, W) > 0.9).float()
    static = torch.randn(1, 6, H, W)
    lc = torch.randn(1, 7, H, W)
    sol = torch.randn(1, 3, H, W)
    pt = torch.randn(1, C_GRID, H, W)

    with torch.no_grad():
        gs, ms = w_sdpa(x_in, gc_blk, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)
        gf, mf = w_flex(x_in, gc_blk, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)

        gc_mod = gc_blk.clone()
        gc_mod[:, 0, 6] += 1.5
        gm, _ = w_sdpa(x_in, gc_mod, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)

    assert torch.allclose(gs, gf, atol=1e-4), f"flex vs sdpa grid diff={(gs - gf).abs().max():.3e}"
    assert torch.allclose(ms, mf, atol=1e-4), f"flex vs sdpa metar diff={(ms - mf).abs().max():.3e}"
    assert (gs - gm).abs().max().item() > 1e-4

    # Backward gradient flow across all modules
    m.train()
    w_sdpa.train()
    m.zero_grad(set_to_none=True)
    gg, mg = w_sdpa(x_in, gc_blk, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)
    loss = gg.pow(2).mean() + mg.pow(2).mean()
    loss.backward()
    for name, p in [
        ("patch_embed", m.patch_embed.air_conv3d.weight),
        ("tendency_embed", m.tendency_embed.to_tokens_f0.weight),
        ("landcover_embed", m.landcover_embed.to_tokens.weight),
        ("solar_embed", m.solar_embed.to_tokens_f0.weight),
        ("qkv", m.blocks[0].attn.qkv.weight),
        ("q_gain", m.blocks[0].attn.q_gain),
        ("w12", m.blocks[0].mlp.w12.weight),
        ("head_grid", m.head_grid.air_out.weight),
        ("head_metar", m.head_metar.out_proj.weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0, f"bad grad: {name}"


def test_past_tendency_zero_init_parity_and_ckpt_inference() -> None:
    H, W = 64, 64
    m0 = _make_tiny_v7_model(img_size=(H, W), c_past_tendency=0, nonzero_gates=True)
    m_pt = _make_tiny_v7_model(img_size=(H, W), c_past_tendency=C_GRID, nonzero_gates=False)
    miss, unexp = m_pt.load_state_dict(m0.state_dict(), strict=False)
    assert not unexp and all(k.startswith("tendency_embed.") for k in miss)

    sd = m_pt.state_dict()
    assert infer_past_tendency_channels(sd) == C_GRID
    assert infer_use_q_gain(sd) is True
    assert infer_fused_swiglu(sd) is True
    assert infer_air_attn_heads(sd) == 8
    assert infer_solar_2d_channels(sd) == 3
    assert infer_metar_head_type(sd) == "convgru"

    torch.manual_seed(3)
    x_in = torch.randn(1, m0.c_in, 2, H, W)
    gc = torch.randn(1, 15)
    ctx_m = torch.randn(1, C_METAR, H, W)
    noisy_m = torch.randn(1, C_METAR, H, W)
    m_mask = torch.zeros(1, 1, H, W)
    static = torch.randn(1, 6, H, W)
    lc = torch.randn(1, 7, H, W)
    sol = torch.randn(1, 3, H, W)
    pt = torch.randn(1, C_GRID, H, W) * 10.0  # large input must have ZERO effect at step 0!

    with torch.no_grad():
        g0, met0 = m0(x_in, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol)
        g1, met1 = m_pt(x_in, gc, ctx_m, noisy_m, m_mask, static, landcover=lc, solar_2d=sol, past_tendency=pt)
    assert torch.allclose(g0, g1, atol=1e-6)
    assert torch.allclose(met0, met1, atol=1e-6)


def test_sample_full_europe_local_non_multiple_of_64_smoke() -> None:
    # Mimics 1069x1069 (not a multiple of 64) padded automatically to next 64-px boundary (192x192)
    H, W = 133, 133
    m = _make_tiny_v7_model(img_size=(64, 64), depth=1)
    wrap = LocalDomainRegionalFlash(m, window_radius=4, backend="sdpa_mask", compile_flex=False).eval()

    torch.manual_seed(11)
    grid_ctx = torch.randn(C_GRID, H, W)
    metar_ctx = torch.randn(C_METAR, H, W)
    sm = torch.ones(1, H, W)
    rm = torch.ones(1, H, W)
    mm = (torch.rand(C_METAR, H, W) > 0.95).float()
    static = torch.randn(6, H, W)
    lc = torch.randn(7, H, W)
    pt = torch.randn(C_GRID, H, W)
    tf = torch.tensor([0.0, 1.0, 0.5, 0.866], dtype=torch.float32)
    lat = torch.linspace(35.0, 62.0, H).unsqueeze(1).expand(H, W)
    lon = torch.linspace(-10.0, 25.0, W).unsqueeze(0).expand(H, W)
    delta_scale = torch.full((C_CERRA,), 0.25)

    for solver in ("heun", "euler"):
        pg, pm = sample_full_europe_local(
            local_model=wrap,
            grid_ctx_full=grid_ctx,
            metar_ctx_full=metar_ctx,
            sat_mask_full=sm,
            radar_mask_full=rm,
            metar_mask_full=mm,
            static_full=static,
            time_feats=tf,
            lat_full=lat,
            lon_full=lon,
            ctx_unix_s=1_647_115_200.0,
            tgt_unix_s=1_647_126_000.0,
            noon_unix_s=1_647_086_400.0,
            n_steps=2,
            solver=solver,
            landcover_full=lc,
            past_tendency_full=pt,
            cerra_delta_scale=delta_scale,
            seed=42,
        )
        assert pg.shape == (C_GRID, H, W) and torch.isfinite(pg).all()
        assert pm.shape == (C_METAR, H, W) and torch.isfinite(pm).all()


def test_normuon_orthogonal_init_and_wsd_schedule() -> None:
    # 1. Verify Polar Express orthogonalizes random 2D matrices accurately
    torch.manual_seed(0)
    G = torch.randn(64, 32)
    U = _polar_express_ortho(G)
    svals = torch.linalg.svdvals(U)
    assert float(svals.min().item()) > 0.70 and float(svals.max().item()) < 1.25

    # 2. Verify orthogonal init produces exact singular values = gain on logical splits
    m = _make_tiny_v7_model(depth=2, init_style="orthogonal", nonzero_gates=False)
    for chunk in m.blocks[0].attn.qkv.weight.chunk(3, dim=0):
        sv = torch.linalg.svdvals(chunk)
        assert torch.allclose(sv, torch.ones_like(sv), atol=1e-4)
    w12 = m.blocks[0].mlp.w12
    exp_gain = math.sqrt((w12.out_features / 2.0) / w12.in_features)
    for chunk in w12.weight.chunk(2, dim=0):
        sv = torch.linalg.svdvals(chunk)
        assert torch.allclose(sv, torch.full_like(sv, exp_gain), atol=1e-4)

    # 3. Verify NorMuonAdamW param group split, step updates, LR scaling, and state_dict roundtrip
    opt = build_optimizer(m, optimizer_type="normuon", adam_lr=3e-4, muon_lr=5e-3, muon_wd=0.1, backend="torch")
    algos = [pg["algorithm"] for pg in opt.param_groups]
    assert algos[0] == "adamw" and all(a == "normuon" for a in algos[1:])
    assert any(pg["split_sizes"] == (32,) * 12 for pg in opt.param_groups[1:])  # qkv split
    assert any(pg["split_sizes"] == (m.blocks[0].mlp.hidden_features,) * 2 for pg in opt.param_groups[1:])
    assert any(pg["split_sizes"] == (128,) * 6 for pg in opt.param_groups[1:])  # adaln.up split

    w_before = m.blocks[0].attn.qkv.weight.detach().clone()
    m.train()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        mult = lr_multiplier(step, total_steps=100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.05)
        set_lr_multiplier(opt, mult)
        # Check AdamW / NorMuon LR ratio stays exact
        assert math.isclose(opt.param_groups[1]["lr"] / opt.param_groups[0]["lr"], 5e-3 / 3e-4, rel_tol=1e-6)
        x_in = torch.randn(1, m.c_in, 2, 64, 64)
        g_out, m_out = m(
            x_in, torch.randn(1, 15), torch.randn(1, C_METAR, 64, 64), torch.randn(1, C_METAR, 64, 64),
            torch.ones(1, 1, 64, 64), torch.randn(1, 6, 64, 64),
            landcover=torch.randn(1, 7, 64, 64), solar_2d=torch.randn(1, 3, 64, 64),
            past_tendency=torch.randn(1, C_GRID, 64, 64),
        )
        (g_out.pow(2).mean() + m_out.pow(2).mean()).backward()
        opt.step()
    assert not torch.equal(w_before, m.blocks[0].attn.qkv.weight)
    assert all(torch.isfinite(p).all() for p in m.parameters())

    # State dict save/load roundtrip
    sd = opt.state_dict()
    opt2 = build_optimizer(m, optimizer_type="normuon", adam_lr=3e-4, muon_lr=5e-3, backend="torch")
    opt2.load_state_dict(sd)

    # 4. Verify WSD (1-sqrt) curve shape
    assert math.isclose(lr_multiplier(0, 100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.1), 0.1, rel_tol=1e-6)
    assert math.isclose(lr_multiplier(9, 100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.1), 1.0, rel_tol=1e-6)
    assert math.isclose(lr_multiplier(59, 100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.1), 1.0, rel_tol=1e-6)
    m_mid = lr_multiplier(80, 100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.1)
    m_end = lr_multiplier(100, 100, warmup_steps=10, schedule="wsd", decay_frac=0.4, min_lr_ratio=0.1)
    assert 0.1 < m_mid < 1.0 and math.isclose(m_end, 0.1, rel_tol=1e-6)


def test_miniwx_cerra_loss_weights() -> None:
    w = build_cerra_channel_weights(
        data_dir=None,
        device=torch.device("cpu"),
        tendency_norm=True,
        t2m_weight=1.0,
        weight_mode="miniwx",
        upper_wind_weight=2.0,
    )
    assert w.shape == (C_CERRA,)
    assert math.isclose(float(w.mean().item()), 1.0, abs_tol=1e-5)

    # Monotonic pressure taper: 1000 hPa > 500 hPa > 100 hPa
    idx = {name: i for i, name in enumerate(config.DYN_CHANNELS)}
    assert w[idx["t_1000"]] > w[idx["t_500"]] > w[idx["t_100"]]
    # Exact 2.0x boost on upper-air u/v winds vs temperature/geopotential at same level
    assert math.isclose(float(w[idx["u_500"]] / w[idx["t_500"]]), 2.0, rel_tol=1e-5)
    assert math.isclose(float(w[idx["v_850"]] / w[idx["z_850"]]), 2.0, rel_tol=1e-5)
    # Upper-air share ~90.9%, surface share ~9.1% (matching miniwx's ~92%/8% optimum)
    upper_share = float(w[:50].sum().item() / w.sum().item())
    assert 0.89 < upper_share < 0.93, f"Unexpected upper_share={upper_share:.3f}"


def test_v7_clean_anchored_drfm_and_checkpoint_grad_equivalence() -> None:
    H, W, K, B = 64, 64, 3, 2
    m = _make_tiny_v7_model(img_size=(H, W), depth=2, metar_trunk_grad_scale=0.5)
    ema = _make_tiny_v7_model(img_size=(H, W), depth=2, metar_trunk_grad_scale=0.5)
    w_tr = LocalDomainRegionalFlash(m, window_radius=4, backend="sdpa_mask", compile_flex=False)
    w_ema = LocalDomainRegionalFlash(ema, window_radius=4, backend="sdpa_mask", compile_flex=False).eval()

    torch.manual_seed(99)
    L = K + 1
    batch = {
        "grid_seq": torch.randn(B, L, C_GRID, H, W),
        "metar_seq": torch.randn(B, L, C_METAR, H, W),
        "sat_mask_seq": torch.ones(B, L, 1, H, W),
        "radar_mask_seq": torch.ones(B, L, 1, H, W),
        "metar_mask_seq": (torch.rand(B, L, C_METAR, H, W) > 0.92),
        "static": torch.randn(B, 6, H, W),
        "landcover": torch.randn(B, 7, H, W),
        "solar_2d_seq": torch.randn(B, K, 3, H, W),
        "past_tendency": torch.randn(B, C_GRID, H, W),
        "global_cond_seq": torch.randn(B, K, 14),
    }
    cerra_w = build_cerra_channel_weights(None, torch.device("cpu"), tendency_norm=True, weight_mode="miniwx")
    cerra_ds = torch.full((C_CERRA,), 0.25)
    metar_ds = torch.tensor([0.3, 0.25, 0.15, 1.0, 1.0, 1.0])

    # 1. Clean-Anchored DRFM (diff_flow_step): verify EXACT gradient equivalence between
    #    use_checkpoint=True and use_checkpoint=False (catches any loop-closure bug!).
    w_tr.train()
    torch.manual_seed(12345)
    m.zero_grad(set_to_none=True)
    loss_ckpt, m_df = diff_flow_step(
        model=w_tr,
        batch=batch,
        device=torch.device("cpu"),
        k_steps=K,
        diff_t_min=0.5,
        clean_anchor_weight=0.5,
        cerra_ch_weights=cerra_w,
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        fv_lambda=0.25,
        pure_noise_t_prob=0.08,
        use_checkpoint=True,
    )
    assert torch.isfinite(loss_ckpt) and "loss_clean" in m_df and "loss_ar" in m_df
    loss_ckpt.backward()
    grads_ckpt = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    assert m.tendency_embed.to_tokens_f0.weight.grad is not None

    torch.manual_seed(12345)
    m.zero_grad(set_to_none=True)
    loss_nockpt, _ = diff_flow_step(
        model=w_tr,
        batch=batch,
        device=torch.device("cpu"),
        k_steps=K,
        diff_t_min=0.5,
        clean_anchor_weight=0.5,
        cerra_ch_weights=cerra_w,
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        fv_lambda=0.25,
        pure_noise_t_prob=0.08,
        use_checkpoint=False,
    )
    loss_nockpt.backward()
    assert torch.allclose(loss_ckpt.detach(), loss_nockpt.detach(), atol=1e-5)
    for n, p in m.named_parameters():
        if p.grad is not None:
            assert n in grads_ckpt, f"missing grad {n}"
            assert torch.allclose(grads_ckpt[n], p.grad, atol=1e-4, rtol=1e-3), (
                f"checkpoint grad mismatch on {n}: max={(grads_ckpt[n] - p.grad).abs().max():.3e}"
            )

    # 2. flow_rollout_step smoke test (Heun unroll + backward_per_step=True + past_tendency)
    m.zero_grad(set_to_none=True)
    _, m_fr = flow_rollout_step(
        train_model=w_tr,
        rollout_model=w_ema,
        batch=batch,
        device=torch.device("cpu"),
        k_steps=2,
        rollout_ode_steps=2,
        rollout_solver="heun",
        cerra_ch_weights=cerra_w,
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        fv_lambda=0.2,
        backward_per_step=True,
    )
    assert math.isfinite(m_fr["loss"])
    assert m.blocks[0].attn.qkv.weight.grad is not None

    # 3. Drop-in trainer_step & sample_next_step smoke test with LocalDomainRegionalFlash
    step_batch = {
        "grid_ctx": batch["grid_seq"][:, 0],
        "grid_tgt": batch["grid_seq"][:, 1],
        "metar_ctx": batch["metar_seq"][:, 0],
        "metar_tgt": batch["metar_seq"][:, 1],
        "sat_mask_ctx": batch["sat_mask_seq"][:, 0],
        "sat_mask_tgt": batch["sat_mask_seq"][:, 1],
        "radar_mask_ctx": batch["radar_mask_seq"][:, 0],
        "radar_mask_tgt": batch["radar_mask_seq"][:, 1],
        "metar_mask_ctx": batch["metar_mask_seq"][:, 0],
        "metar_mask_tgt": batch["metar_mask_seq"][:, 1],
        "static": batch["static"],
        "landcover": batch["landcover"],
        "solar_2d": batch["solar_2d_seq"][:, 0],
        "past_tendency": batch["past_tendency"],
        "global_cond": batch["global_cond_seq"][:, 0],
    }
    loss_ts, _ = trainer_step(
        w_tr, step_batch, device=torch.device("cpu"),
        cerra_ch_weights=cerra_w, cerra_delta_scale=cerra_ds, metar_delta_scale=metar_ds,
        fv_lambda=0.5, pure_noise_t_prob=0.08, past_tendency_drop_prob=0.5, ctx_noise_std=0.2,
    )
    assert torch.isfinite(loss_ts)

    w_tr.eval()
    pg, pm = sample_next_step(
        w_tr,
        grid_ctx=step_batch["grid_ctx"],
        metar_ctx=step_batch["metar_ctx"],
        sat_mask_ctx=step_batch["sat_mask_ctx"],
        sat_mask_tgt=step_batch["sat_mask_tgt"],
        radar_mask_ctx=step_batch["radar_mask_ctx"],
        radar_mask_tgt=step_batch["radar_mask_tgt"],
        metar_mask_ctx=step_batch["metar_mask_ctx"],
        static=step_batch["static"],
        global_cond_base=step_batch["global_cond"],
        n_steps=2,
        solver="heun",
        landcover=step_batch["landcover"],
        solar_2d=step_batch["solar_2d"],
        past_tendency=step_batch["past_tendency"],
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        seed=0,
    )
    assert pg.shape == (B, C_GRID, H, W) and torch.isfinite(pg).all()
    assert pm.shape == (B, C_METAR, H, W) and torch.isfinite(pm).all()

    # Check compute_past_tendency handles masking cleanly
    pt_chk = compute_past_tendency(
        batch["grid_seq"][:, 1], batch["grid_seq"][:, 0],
        torch.zeros(B, 1, H, W), torch.ones(B, 1, H, W),
        torch.ones(B, 1, H, W), torch.zeros(B, 1, H, W),
        cerra_delta_scale=cerra_ds,
    )
    assert pt_chk[:, C_CERRA:].abs().max().item() == 0.0


def test_block_global_cond_and_zero_leak_drfm() -> None:
    """Verify per-macro-block (B, n_blocks, 14) AdaLN + zero future-target leakage at diff_t_min=1.0."""
    import numpy as np
    from regionalflash.dataset import RegionalFlashMultimodalDataset
    from regionalflash.local_domain import _compute_block_global_cond_base

    # 1. Exact bit-for-bit parity between dataset._build_global_cond and local_domain._compute_block_global_cond_base
    H, W = 128, 128  # 2x2 = 4 macro-blocks of 64x64 px
    dummy_ds = object.__new__(RegionalFlashMultimodalDataset)
    dummy_ds.patch_size = H
    dummy_ds.block_global_cond = True
    dummy_ds.block_px = 64
    dummy_ds.time_feats = np.array([[0.5, -0.5, 0.25, 0.75]], dtype=np.float32)
    dummy_ds.ctx_unix_s = np.array([1647108000.0], dtype=np.float64)
    dummy_ds.tgt_unix_s = np.array([1647118800.0], dtype=np.float64)
    dummy_ds.noon_unix_s = np.array([1647086400.0], dtype=np.float64)
    lat_grid = np.linspace(38.0, 56.0, H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)
    lon_grid = np.ones((H, 1), dtype=np.float32) * np.linspace(-8.0, 18.0, W, dtype=np.float32)[None, :]
    dummy_ds.lat = lat_grid
    dummy_ds.lon = lon_grid

    gc_ds = dummy_ds._build_global_cond(0, 0, 0)  # (4, 14)
    layout = MacroBlockLayout.for_grid(T=2, Hp=H // 8, Wp=W // 8)
    gc_inf = _compute_block_global_cond_base(
        lat_grid, lon_grid, layout, patch_xy=8,
        time_feats=torch.from_numpy(dummy_ds.time_feats[0]),
        ctx_unix_s=float(dummy_ds.ctx_unix_s[0]),
        tgt_unix_s=float(dummy_ds.tgt_unix_s[0]),
        noon_unix_s=float(dummy_ds.noon_unix_s[0]),
        device=torch.device("cpu"),
    ).squeeze(0).numpy()
    assert gc_ds.shape == (4, 14)
    assert np.allclose(gc_ds, gc_inf, atol=1e-6), f"Max diff={np.abs(gc_ds - gc_inf).max()}"

    # 2. End-to-end trainer_step + sample_next_step + diff_flow_step (diff_t_min=1.0) with B=2, (B, 4, 14)
    B, K = 2, 3
    L = K + 1
    m = _make_tiny_v7_model(img_size=(H, W), depth=2, metar_trunk_grad_scale=0.0)
    w = LocalDomainRegionalFlash(m, window_radius=4, backend="sdpa_mask", compile_flex=False)
    torch.manual_seed(77)
    batch = {
        "grid_seq": torch.randn(B, L, C_GRID, H, W),
        "metar_seq": torch.randn(B, L, C_METAR, H, W),
        "sat_mask_seq": torch.ones(B, L, 1, H, W),
        "radar_mask_seq": torch.ones(B, L, 1, H, W),
        "metar_mask_seq": (torch.rand(B, L, C_METAR, H, W) > 0.95),
        "static": torch.randn(B, 6, H, W),
        "landcover": torch.randn(B, 7, H, W),
        "solar_2d_seq": torch.randn(B, K, 3, H, W),
        "past_tendency": torch.randn(B, C_GRID, H, W),
        "global_cond_seq": torch.randn(B, K, 4, 14),
    }
    cerra_ds = torch.full((C_CERRA,), 0.25)
    metar_ds = torch.tensor([0.3, 0.25, 0.15, 1.0, 1.0, 1.0])

    # Verify trainer_step & sample_next_step with (B, n_blocks, 14)
    step_b = {
        "grid_ctx": batch["grid_seq"][:, 0],
        "grid_tgt": batch["grid_seq"][:, 1],
        "metar_ctx": batch["metar_seq"][:, 0],
        "metar_tgt": batch["metar_seq"][:, 1],
        "sat_mask_ctx": batch["sat_mask_seq"][:, 0],
        "sat_mask_tgt": batch["sat_mask_seq"][:, 1],
        "radar_mask_ctx": batch["radar_mask_seq"][:, 0],
        "radar_mask_tgt": batch["radar_mask_seq"][:, 1],
        "metar_mask_ctx": batch["metar_mask_seq"][:, 0],
        "metar_mask_tgt": batch["metar_mask_seq"][:, 1],
        "static": batch["static"],
        "landcover": batch["landcover"],
        "solar_2d": batch["solar_2d_seq"][:, 0],
        "past_tendency": batch["past_tendency"],
        "global_cond": batch["global_cond_seq"][:, 0],
    }
    w.train()
    loss_1, _ = trainer_step(w, step_b, torch.device("cpu"), cerra_delta_scale=cerra_ds, metar_delta_scale=metar_ds)
    assert torch.isfinite(loss_1)
    loss_1.backward()
    m.zero_grad(set_to_none=True)

    w.eval()
    pg, pm = sample_next_step(
        w,
        grid_ctx=step_b["grid_ctx"],
        metar_ctx=step_b["metar_ctx"],
        sat_mask_ctx=step_b["sat_mask_ctx"],
        sat_mask_tgt=step_b["sat_mask_tgt"],
        radar_mask_ctx=step_b["radar_mask_ctx"],
        radar_mask_tgt=step_b["radar_mask_tgt"],
        metar_mask_ctx=step_b["metar_mask_ctx"],
        static=step_b["static"],
        global_cond_base=step_b["global_cond"],
        n_steps=2,
        solver="heun",
        landcover=step_b["landcover"],
        solar_2d=step_b["solar_2d"],
        past_tendency=step_b["past_tendency"],
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        seed=0,
    )
    assert pg.shape == (B, C_GRID, H, W) and torch.isfinite(pg).all()
    assert pm.shape == (B, C_METAR, H, W) and torch.isfinite(pm).all()

    # 3. Verify diff_flow_step(diff_t_min=1.0) has ZERO future-target leakage on intermediate steps
    captured_inputs: list[torch.Tensor] = []

    class _SpyWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x_in, *args, **kwargs):
            captured_inputs.append(x_in.detach().clone())
            return self.inner(x_in, *args, **kwargs)

    spy = _SpyWrapper(w)
    w.train()
    torch.manual_seed(2027)
    loss_a, _ = diff_flow_step(
        model=spy, batch=batch, device=torch.device("cpu"),
        k_steps=K, diff_t_min=1.0, clean_anchor_weight=0.40,
        cerra_delta_scale=cerra_ds, metar_delta_scale=metar_ds,
        use_checkpoint=False,
    )
    assert torch.isfinite(loss_a)
    loss_a.backward()
    m.zero_grad(set_to_none=True)
    in_s0_a = captured_inputs[0]
    in_s1_a = captured_inputs[1]

    captured_inputs.clear()
    batch_pert = dict(batch)
    grid_pert = batch["grid_seq"].clone()
    grid_pert[:, 1] += 5.0  # Perturb future t+3h target!
    batch_pert["grid_seq"] = grid_pert
    torch.manual_seed(2027)
    diff_flow_step(
        model=spy, batch=batch_pert, device=torch.device("cpu"),
        k_steps=K, diff_t_min=1.0, clean_anchor_weight=0.40,
        cerra_delta_scale=cerra_ds, metar_delta_scale=metar_ds,
        use_checkpoint=False,
    )
    in_s0_b = captured_inputs[0]
    in_s1_b = captured_inputs[1]
    assert torch.equal(in_s0_a, in_s0_b), "Step 0 input leaked future target at diff_t_min=1.0!"
    assert torch.equal(in_s1_a, in_s1_b), "Step 1 input leaked future target at diff_t_min=1.0!"


def test_v72_soft_joint_ar_metar_flow_rollout() -> None:
    """Verify v7.2 soft-joint AR METAR (`metar_trunk_grad_scale`, `metar_t2m_weight`, `flow_rollout_step`)."""
    import copy
    from regionalflash.train_ar import build_metar_channel_weights, flow_rollout_step

    # 1. Mean-normalized METAR channel weights
    assert build_metar_channel_weights(torch.device("cpu"), t2m_weight=1.0) is None
    w_m = build_metar_channel_weights(torch.device("cpu"), t2m_weight=3.0)
    assert w_m is not None and w_m.shape == (C_METAR,)
    assert abs(float(w_m.mean().item()) - 1.0) < 1e-5
    assert abs(float((w_m[0] / w_m[1]).item()) - 3.0) < 1e-5

    # 2. Verify soft-joint s * tokens + (1-s) * tokens.detach() scales METAR->trunk grad linearly
    H = W = 128
    m = _make_tiny_v7_model(img_size=(H, W), depth=2, metar_trunk_grad_scale=1.0)
    w = LocalDomainRegionalFlash(m, window_radius=4, backend="sdpa_mask", compile_flex=False)
    torch.manual_seed(99)
    x_in = torch.randn(1, C_GRID + C_METAR + 3 + 6, 2, H, W)
    gc = torch.randn(1, 4, 15)
    ctx_m = torch.randn(1, C_METAR, H, W)
    noisy_m = torch.randn(1, C_METAR, H, W)
    mask_m = (torch.rand(1, 1, H, W) > 0.9).float()
    static = torch.randn(1, 6, H, W)
    lc = torch.randn(1, 7, H, W)
    sol = torch.randn(1, 3, H, W)
    pt = torch.randn(1, C_GRID, H, W)

    _, pm1 = w(x_in, gc, ctx_m, noisy_m, mask_m, static, landcover=lc, solar_2d=sol, past_tendency=pt)
    pm1.pow(2).mean().backward()
    g_full = m.blocks[0].attn.proj.weight.grad.detach().clone()
    assert g_full.abs().sum() > 0

    m.zero_grad(set_to_none=True)
    m.metar_trunk_grad_scale = 0.15
    _, pm2 = w(x_in, gc, ctx_m, noisy_m, mask_m, static, landcover=lc, solar_2d=sol, past_tendency=pt)
    pm2.pow(2).mean().backward()
    g_s015 = m.blocks[0].attn.proj.weight.grad.detach().clone()
    assert torch.allclose(g_s015, 0.15 * g_full, atol=1e-5, rtol=1e-4)

    # 3. End-to-end flow_rollout_step with block_global_cond + metar_loss_weight + metar_ch_weights
    m.zero_grad(set_to_none=True)
    ema = copy.deepcopy(m).eval()
    w_ema = LocalDomainRegionalFlash(ema, window_radius=4, backend="sdpa_mask", compile_flex=False).eval()
    B, K = 2, 3
    L = K + 1
    batch = {
        "grid_seq": torch.randn(B, L, C_GRID, H, W),
        "metar_seq": torch.randn(B, L, C_METAR, H, W),
        "sat_mask_seq": torch.ones(B, L, 1, H, W),
        "radar_mask_seq": torch.ones(B, L, 1, H, W),
        "metar_mask_seq": (torch.rand(B, L, C_METAR, H, W) > 0.92),
        "static": torch.randn(B, 6, H, W),
        "landcover": torch.randn(B, 7, H, W),
        "solar_2d_seq": torch.randn(B, K, 3, H, W),
        "past_tendency": torch.randn(B, C_GRID, H, W),
        "global_cond_seq": torch.randn(B, K, 4, 14),
    }
    cerra_ds = torch.full((C_CERRA,), 0.25)
    metar_ds = torch.tensor([0.3, 0.25, 0.15, 1.0, 1.0, 1.0])
    _, metrics = flow_rollout_step(
        train_model=w,
        rollout_model=w_ema,
        batch=batch,
        device=torch.device("cpu"),
        k_steps=K,
        rollout_ode_steps=2,
        rollout_solver="heun",
        metar_loss_weight=2.0,
        metar_ch_weights=w_m,
        cerra_delta_scale=cerra_ds,
        metar_delta_scale=metar_ds,
        backward_per_step=True,
        grad_accum=1,
    )
    assert math.isfinite(metrics["loss"]) and math.isfinite(metrics["loss_metar"])
    assert m.head_metar.out_proj.weight.grad is not None and torch.isfinite(m.head_metar.out_proj.weight.grad).all()
    assert m.blocks[0].attn.proj.weight.grad is not None and torch.isfinite(m.blocks[0].attn.proj.weight.grad).all()


if __name__ == "__main__":
    tests = [
        test_macro_block_layout_and_europe_block_mask,
        test_local_domain_exact_equivalence_with_standard_model,
        test_strict_spatial_locality,
        test_flex_attention_matches_sdpa_and_per_block_adaln_and_grads,
        test_past_tendency_zero_init_parity_and_ckpt_inference,
        test_sample_full_europe_local_non_multiple_of_64_smoke,
        test_normuon_orthogonal_init_and_wsd_schedule,
        test_miniwx_cerra_loss_weights,
        test_v7_clean_anchored_drfm_and_checkpoint_grad_equivalence,
        test_block_global_cond_and_zero_leak_drfm,
        test_v72_soft_joint_ar_metar_flow_rollout,
    ]
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS  {fn.__name__} ({time.perf_counter() - t0:.2f}s)")
    print("ALL REGIONALFLASH V7 TESTS PASSED!")
