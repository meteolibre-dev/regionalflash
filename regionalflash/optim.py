"""Optimizers & LR schedules for RegionalFlash v7 (NorMuon + Cautious WD + WSD 1-sqrt).

Adapted from NVlabs/miniwx (Stock 2026):
  - `NorMuon` (arXiv:2510.05491) with Polar Express orthogonalization (arXiv:2505.16932),
    row/column second-moment variance reduction (`muon_beta2=0.95`), cautious weight decay
    (arXiv:2510.12402), spectral-norm LR scaling, and logical splitting of fused transformer
    projections (`attn.qkv`, `mlp.w12`, `adaln.up`).
  - Automatically uses `dion.NorMuon` (Triton-accelerated) when `dion` is installed on CUDA,
    and falls back seamlessly to an exact pure-PyTorch `NorMuonAdamW` implementation on CPU
    or environments without `dion`.
  - Warmup-Stable-Decay (WSD) LR schedule with `1 - sqrt` cooldown (arXiv:2405.18392),
    plus legacy cosine schedule support.
"""

from __future__ import annotations

from collections import defaultdict
import logging
import math
from typing import Iterable

import torch
import torch.distributed as dist
from torch.optim import Optimizer

log = logging.getLogger("regionalflash.optim")

try:
    from dion import NorMuon as _DionNorMuon
    _HAS_DION = True
except Exception:
    _DionNorMuon = None
    _HAS_DION = False

# 5-step Polar Express polynomial coefficients (Amsel et al. 2025, arXiv:2505.16932, l=1e-3)
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _polar_express_ortho(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Polar Express orthogonalization of a 2D `(R, C)` or batched 3D `(K, R, C)` matrix."""
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(G.shape)}"
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.mT

    # Per-matrix Frobenius norm with 1.01 safety factor so top singular value <= 1/1.01
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=eps).to(dtype=work_dtype)
    X = X / (norm * 1.01 + eps)

    safety = 1.01
    n_steps = len(_POLAR_EXPRESS_COEFFS)
    for i, (a, b, c) in enumerate(_POLAR_EXPRESS_COEFFS):
        if i < n_steps - 1:
            a = a / safety
            b = b / (safety ** 3)
            c = c / (safety ** 5)
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(dtype=orig_dtype)


class NorMuonAdamW(Optimizer):
    """Pure-PyTorch hybrid NorMuon + AdamW optimizer matching `dion.NorMuon` semantics.

    Each param group specifies `algorithm` in `{"normuon", "adamw"}`:
      - `"normuon"` groups support `lr`, `mu` (momentum), `muon_beta2` (variance reduction),
        `weight_decay`, `cautious_wd`, `nesterov`, `split_sizes`, and `adjust_lr`
        (`"spectral_norm"` or `None`).
      - `"adamw"` groups support `lr`, `beta1`, `beta2`, `weight_decay`, `epsilon`.
    """

    def __init__(
        self,
        params: Iterable[dict],
        epsilon: float = 1e-10,
        adjust_lr: str | None = "spectral_norm",
    ) -> None:
        defaults = dict(
            algorithm="adamw",
            lr=1e-3,
            weight_decay=0.0,
            beta1=0.9,
            beta2=0.95,
            mu=0.95,
            muon_beta2=0.95,
            cautious_wd=True,
            nesterov=True,
            split_sizes=None,
            adjust_lr=adjust_lr,
            epsilon=epsilon,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _spectral_lr_factor(rows: int, cols: int, adjust_lr: str | None) -> float:
        if adjust_lr == "spectral_norm":
            return math.sqrt(max(1.0, float(rows) / float(max(cols, 1))))
        if adjust_lr == "rms_norm":
            return 0.2 * math.sqrt(float(max(rows, cols)))
        return 1.0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            algo = group.get("algorithm", "adamw")
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            eps = float(group.get("epsilon", 1e-10))

            if algo == "adamw":
                beta1 = float(group.get("beta1", 0.9))
                beta2 = float(group.get("beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("NorMuonAdamW does not support sparse gradients")
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    step = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    gf = g.float()

                    m.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** step
                    bc2 = 1.0 - beta2 ** step
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                    pf = p.float()
                    if wd != 0.0:
                        pf.mul_(1.0 - lr * wd)
                    pf.addcdiv_(m, denom, value=-step_size)
                    p.copy_(pf.to(dtype=p.dtype))

            elif algo == "normuon":
                mu = float(group.get("mu", 0.95))
                beta2 = float(group.get("muon_beta2", 0.95))
                cautious_wd = bool(group.get("cautious_wd", True))
                nesterov = bool(group.get("nesterov", True))
                split_sizes = group.get("split_sizes", None)
                adjust_lr = group.get("adjust_lr", "spectral_norm")

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim != 2:
                        raise ValueError(f"NorMuon expects 2D matrices, got shape {tuple(p.shape)}")
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                        # NorMuon second-moment variance reduction along the smaller dimension
                        if p.shape[0] >= p.shape[1]:
                            state["v_norm"] = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)
                        else:
                            state["v_norm"] = torch.zeros((1, p.shape[1]), device=p.device, dtype=torch.float32)

                    state["step"] += 1
                    buf = state["momentum"]
                    buf.mul_(mu).add_(g)
                    u_in = g.add(buf, alpha=mu) if nesterov else buf

                    # Orthogonalize each logical sub-matrix independently when split_sizes is provided
                    if split_sizes is not None:
                        if len(set(split_sizes)) == 1:
                            # Fast batched path for uniform splits (e.g. QKV (64,)*48, w12 (H,H), adaln (D,)*6)
                            n_splits = len(split_sizes)
                            r_sub = split_sizes[0]
                            u_batched = u_in.view(n_splits, r_sub, p.shape[1])
                            o_batched = _polar_express_ortho(u_batched)
                            scale = self._spectral_lr_factor(r_sub, p.shape[1], adjust_lr)
                            if scale != 1.0:
                                o_batched = o_batched * scale
                            u = o_batched.reshape(p.shape[0], p.shape[1])
                        else:
                            chunks_in = torch.split(u_in, split_sizes, dim=0)
                            chunks_out = []
                            for ch in chunks_in:
                                o = _polar_express_ortho(ch)
                                scale = self._spectral_lr_factor(ch.shape[0], ch.shape[1], adjust_lr)
                                if scale != 1.0:
                                    o = o * scale
                                chunks_out.append(o)
                            u = torch.cat(chunks_out, dim=0)
                    else:
                        u = _polar_express_ortho(u_in)
                        scale = self._spectral_lr_factor(p.shape[0], p.shape[1], adjust_lr)
                        if scale != 1.0:
                            u = u * scale

                    # NorMuon neuron-wise second-moment variance reduction (preserves total Frobenius norm)
                    if beta2 > 0.0:
                        v_norm = state["v_norm"]
                        reduce_dim = 1 if p.shape[0] >= p.shape[1] else 0
                        u_sq_mean = u.pow(2).mean(dim=reduce_dim, keepdim=True)
                        v_norm.mul_(beta2).add_(u_sq_mean, alpha=1.0 - beta2)
                        bc2 = 1.0 - beta2 ** state["step"]
                        v_hat = (v_norm / bc2).clamp(min=eps).sqrt()
                        u_pre_norm = u.norm().clamp(min=eps)
                        u = u / v_hat
                        u_post_norm = u.norm().clamp(min=eps)
                        u = u * (u_pre_norm / u_post_norm)

                    pf = p.float()
                    if wd != 0.0:
                        if cautious_wd:
                            # Cautious WD: only decay weights aligned with the update direction
                            mask = (u * pf >= 0.0).to(dtype=pf.dtype)
                            pf.add_(pf * mask, alpha=-lr * wd)
                        else:
                            pf.mul_(1.0 - lr * wd)
                    pf.add_(u, alpha=-lr)
                    p.copy_(pf.to(dtype=p.dtype))
            else:
                raise ValueError(f"Unknown algorithm '{algo}' in NorMuonAdamW")

        return loss


def _unwrap_base_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP / torch.compile / LocalDomainRegionalFlash wrappers to access `RegionalFlashJiT3D`."""
    m = model
    for _ in range(4):
        if hasattr(m, "module"):
            m = m.module
        elif hasattr(m, "_orig_mod"):
            m = m._orig_mod
        elif hasattr(m, "model") and hasattr(m.model, "blocks"):
            m = m.model
        else:
            break
    return m


def build_optimizer(
    model: torch.nn.Module,
    optimizer_type: str = "normuon",
    adam_lr: float = 3e-4,
    adam_wd: float = 0.0,
    adam_betas: tuple[float, float] = (0.9, 0.95),
    adam_eps: float = 1e-10,
    muon_lr: float = 0.005,
    muon_wd: float = 0.10,
    muon_beta2: float = 0.95,
    muon_momentum: float = 0.95,
    cautious_wd: bool = True,
    backend: str = "auto",
) -> Optimizer:
    """Construct `NorMuon` (hybrid NorMuon + AdamW) or plain `AdamW` for `RegionalFlashJiT3D`.

    For `optimizer_type == "normuon"`:
      - All 2D weight matrices inside `blocks.*` use NorMuon with logical sub-matrix splits:
          * `attn.qkv.weight` -> `(head_dim,) * (3 * num_heads)` (`adjust_lr=None`, matching miniwx)
          * `mlp.w12.weight`  -> `(mlp_hidden, mlp_hidden)` (`adjust_lr="spectral_norm"`)
          * `adaln.up.weight` -> `(embed_dim,) * 6` (`adjust_lr="spectral_norm"`)
          * other 2D trunk weights (`attn.proj`, `mlp.w1/w2/w3`, `adaln.down`) -> unsplit `"spectral_norm"`
      - All non-trunk / 1D / conv / head parameters use AdamW (`adam_lr`, `adam_wd`).

    Stores `base_lr` on every param group so `set_lr_multiplier(opt, mult)` scales AdamW and
    NorMuon groups proportionally under WSD / cosine schedules.
    """
    base = _unwrap_base_model(model)
    opt_kind = str(optimizer_type).lower()

    if opt_kind == "adamw":
        params = [p for p in base.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [{"params": params, "lr": float(adam_lr), "base_lr": float(adam_lr)}],
            lr=float(adam_lr),
            weight_decay=float(adam_wd),
            betas=(float(adam_betas[0]), float(adam_betas[1])),
            eps=float(adam_eps),
        )
        return opt

    if opt_kind != "normuon":
        raise ValueError(f"Unsupported optimizer_type '{optimizer_type}'. Expected 'normuon' or 'adamw'.")

    embed_dim = int(getattr(base, "embed_dim", 1024))
    num_heads = int(base.blocks[0].attn.num_heads) if hasattr(base, "blocks") and len(base.blocks) > 0 else 16
    head_dim = embed_dim // num_heads
    first_mlp = base.blocks[0].mlp if hasattr(base, "blocks") and len(base.blocks) > 0 else None
    mlp_hidden = int(first_mlp.hidden_features) if (first_mlp is not None and hasattr(first_mlp, "hidden_features")) else int(embed_dim * 2.6)

    qkv_split = (head_dim,) * (3 * num_heads)
    splits: dict[str, tuple[int, ...]] = {
        "attn.qkv.weight": qkv_split,
        "mlp.w12.weight": (mlp_hidden, mlp_hidden),
        "adaln.up.weight": (embed_dim,) * 6,
    }

    muon_params: defaultdict[tuple[int, ...] | None, list[torch.nn.Parameter]] = defaultdict(list)
    adamw_params: list[torch.nn.Parameter] = []

    for name, param in base.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("blocks.") and name.endswith(".weight") and param.ndim == 2:
            suffix = name.split(".", 2)[-1]
            sp = splits.get(suffix)
            # Guard split sum matches out_features (safe for custom architectures)
            if sp is not None and sum(sp) != int(param.shape[0]):
                sp = None
            muon_params[sp].append(param)
        else:
            adamw_params.append(param)

    param_groups: list[dict] = [
        {
            "params": adamw_params,
            "algorithm": "adamw",
            "beta1": float(adam_betas[0]),
            "beta2": float(adam_betas[1]),
            "lr": float(adam_lr),
            "base_lr": float(adam_lr),
            "weight_decay": float(adam_wd),
        },
        *(
            {
                "params": params,
                "algorithm": "normuon",
                "lr": float(muon_lr),
                "base_lr": float(muon_lr),
                "mu": float(muon_momentum),
                "muon_beta2": float(muon_beta2),
                "weight_decay": float(muon_wd),
                "cautious_wd": bool(cautious_wd),
                "nesterov": True,
                "split_sizes": split,
                "adjust_lr": (None if split == qkv_split else "spectral_norm"),
            }
            for split, params in muon_params.items()
        ),
    ]

    n_adamw = sum(p.numel() for p in adamw_params)
    n_muon = sum(p.numel() for ps in muon_params.values() for p in ps)
    on_cuda = any(p.is_cuda for p in base.parameters())
    use_dion = (
        (backend == "dion")
        or (backend == "auto" and _HAS_DION and on_cuda)
    )
    if backend == "dion" and not _HAS_DION:
        raise RuntimeError("backend='dion' requested, but `dion` package is not installed.")

    log.info(
        "Optimizer NorMuon (%s): muon_params=%s (lr=%.2e wd=%.3f), adamw_params=%s (lr=%.2e wd=%.3f)",
        "dion/triton" if use_dion else "torch",
        f"{n_muon:,}", muon_lr, muon_wd, f"{n_adamw:,}", adam_lr, adam_wd,
    )

    if use_dion:
        assert _DionNorMuon is not None
        opt = _DionNorMuon(
            param_groups,
            distributed_mesh=(dist.group.WORLD if dist.is_initialized() else None),
            epsilon=float(adam_eps),
            adjust_lr="spectral_norm",
            use_triton=True,
        )
        # Ensure base_lr is preserved on dion param_groups
        for pg, src in zip(opt.param_groups, param_groups):
            pg["base_lr"] = float(src["base_lr"])
        return opt

    return NorMuonAdamW(
        param_groups,
        epsilon=float(adam_eps),
        adjust_lr="spectral_norm",
    )


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int = 500,
    schedule: str = "wsd",
    decay_frac: float = 0.4,
    min_lr_ratio: float = 0.05,
) -> float:
    """Compute dimensionless LR multiplier in `[min_lr_ratio, 1.0]` for step `0 .. total_steps - 1`.

    - `"wsd"`: linear warmup -> stable plateau -> `1 - sqrt` cooldown over final `decay_frac`
      of training (Hagele et al. 2024 / miniwx, arXiv:2405.18392).
    - `"cosine"`: linear warmup -> cosine decay to `min_lr_ratio`.
    """
    total = max(int(total_steps), 1)
    warm = max(int(warmup_steps), 0)
    min_r = max(0.0, min(1.0, float(min_lr_ratio)))

    if warm > 0 and step < warm:
        return float(step + 1) / float(warm)

    sched = str(schedule).lower()
    if sched == "wsd":
        decay_steps = int(round(max(0.0, min(1.0, float(decay_frac))) * total))
        decay_start = max(warm, total - decay_steps)
        if decay_steps <= 0 or step < decay_start:
            return 1.0
        remaining = max(0.0, float(total - step))
        frac = min(max(remaining / float(max(total - decay_start, 1)), 0.0), 1.0)
        # 1 - sqrt(1 - frac): 1.0 at start of cooldown (frac=1), 0.0 at end (frac=0)
        raw = 1.0 - math.sqrt(max(0.0, 1.0 - frac))
        return min_r + (1.0 - min_r) * raw

    if sched == "cosine":
        prog = float(step - warm) / float(max(total - warm, 1))
        prog = min(max(prog, 0.0), 1.0)
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * prog))

    raise ValueError(f"Unknown lr schedule '{schedule}'. Expected 'wsd' or 'cosine'.")


def set_lr_multiplier(optimizer: Optimizer, mult: float) -> float:
    """Scale every param group's LR proportionally (`pg['base_lr'] * mult`). Returns group-0 LR."""
    m = float(mult)
    for pg in optimizer.param_groups:
        base_lr = float(pg.get("base_lr", pg["lr"]))
        pg["base_lr"] = base_lr
        pg["lr"] = base_lr * m
    return float(optimizer.param_groups[0]["lr"])
