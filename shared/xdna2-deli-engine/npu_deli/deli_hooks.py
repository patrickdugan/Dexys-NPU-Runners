"""ANE-inspired Deli-Slice Mechanistic Interpretability Hook Bus for Looped NPU Runners.

Exposes zero-recompilation capture and intervention hooks at every layer, sublayer,
projection write, and recurrent loop boundary while matrix multiplications execute
natively on the AMD Ryzen AI XDNA2 NPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import torch


@dataclass(frozen=True)
class SliceSite:
    """Identifies a single deli-slice execution point in a looped transformer."""
    stage: str           # e.g., "input", "recurrent", "output", "loop_entry", "loop_exit", "final_norm"
    layer_idx: int       # physical layer index (-1 for loop boundary)
    loop_idx: int        # 0-based loop pass (-1 for non-recurrent input/output)
    sublayer: str        # e.g., "resid_pre", "attn_out", "resid_mid", "mlp_out", "resid_post", "loop_boundary"


@dataclass
class InterventionReceipt:
    """Physical dose & state-radius audit receipt (BPD / EvalMath compliant)."""
    site: SliceSite
    kind: str
    requested_l2: float
    delivered_l2_mean: float
    delivered_l2_max: float
    pre_radius_mean: float
    post_radius_mean: float
    radius_rel_change_max: float


class DeliHookBus:
    """Zero-recompilation capture + causal intervention hook registry for deli-sliced NPU inference."""

    def __init__(self) -> None:
        self._capture_preds: List[Tuple[Callable[[SliceSite], bool], bool]] = []
        self._interventions: List[Tuple[Callable[[SliceSite], bool], Callable[[SliceSite, torch.Tensor], torch.Tensor]]] = []
        self.captures: Dict[SliceSite, torch.Tensor] = {}
        self.receipts: List[InterventionReceipt] = []

    def clear_captures(self) -> None:
        self.captures.clear()
        self.receipts.clear()

    def clear_all(self) -> None:
        self._capture_preds.clear()
        self._interventions.clear()
        self.captures.clear()
        self.receipts.clear()

    def add_capture(
        self,
        predicate: Callable[[SliceSite], bool],
        last_token_only: bool = True,
    ) -> None:
        self._capture_preds.append((predicate, last_token_only))

    def add_intervention(
        self,
        predicate: Callable[[SliceSite], bool],
        fn: Callable[[SliceSite, torch.Tensor], torch.Tensor],
    ) -> None:
        self._interventions.append((predicate, fn))

    def emit(self, site: SliceSite, tensor: torch.Tensor) -> torch.Tensor:
        """Called at every deli-slice boundary on the host between NPU dispatches."""
        out = tensor
        for pred, fn in self._interventions:
            if pred(site):
                pre = out.detach().float()
                out = fn(site, out)
                post = out.detach().float()
                diff = post - pre
                # Compute per-token L2 norms on the last position if 3D, else all rows
                if pre.ndim == 3:
                    d_norm = diff[:, -1, :].norm(dim=-1)
                    r_pre = pre[:, -1, :].norm(dim=-1)
                    r_post = post[:, -1, :].norm(dim=-1)
                else:
                    d_norm = diff.norm(dim=-1)
                    r_pre = pre.norm(dim=-1)
                    r_post = post.norm(dim=-1)
                rel_r = ((r_post - r_pre).abs() / r_pre.clamp(min=1e-8)).max().item()
                self.receipts.append(
                    InterventionReceipt(
                        site=site,
                        kind=getattr(fn, "__name__", "custom"),
                        requested_l2=float(getattr(fn, "requested_l2", float("nan"))),
                        delivered_l2_mean=float(d_norm.mean().item()),
                        delivered_l2_max=float(d_norm.max().item()),
                        pre_radius_mean=float(r_pre.mean().item()),
                        post_radius_mean=float(r_post.mean().item()),
                        radius_rel_change_max=float(rel_r),
                    )
                )

        for pred, last_only in self._capture_preds:
            if pred(site):
                val = out.detach().to(dtype=torch.float32)
                if last_only and val.ndim == 3:
                    val = val[:, -1, :].clone()
                else:
                    val = val.clone()
                self.captures[site] = val
                break
        return out


def make_sphere_preserving_patch(
    direction: torch.Tensor,
    dose_l2: float,
    token_index: int = -1,
    eps: float = 1e-6,
    name: str = "sphere_patch",
) -> Callable[[SliceSite, torch.Tensor], torch.Tensor]:
    """Exact norm/sphere-preserving tangent perturbation with exact delivered chordal L2 dose.

    Given state h with radius R = ||h||_2 and unit direction u projected orthogonal to h
    (u_perp = u - <u, h_hat> h_hat, normalized):
      h' = R * (cos(theta) * h_hat + sin(theta) * u_perp)
    where chordal L2 distance ||h' - h||_2 = 2 * R * sin(theta / 2) = dose_l2 (for dose_l2 <= 2*R).
    Preserves ||h'||_2 == ||h||_2 identically (exact nGPT hypersphere / RMS-preserving treatment!).
    """
    u_base = direction.detach().float()

    def _fn(site: SliceSite, h: torch.Tensor) -> torch.Tensor:
        out = h.clone()
        x = out[:, token_index, :].float()  # [B, D]
        R = x.norm(dim=-1, keepdim=True).clamp(min=eps)
        x_hat = x / R

        u = u_base.to(device=x.device, dtype=torch.float32)
        if u.ndim == 1:
            u = u.unsqueeze(0).expand_as(x)
        # Project u into tangent space orthogonal to x_hat
        u_tan = u - (u * x_hat).sum(dim=-1, keepdim=True) * x_hat
        u_tan = u_tan / u_tan.norm(dim=-1, keepdim=True).clamp(min=eps)

        # Solve 2 * R * sin(theta/2) = dose_l2 -> sin(theta/2) = min(dose_l2 / (2*R), 1.0)
        sin_half = (dose_l2 / (2.0 * R)).clamp(max=0.999999)
        theta = 2.0 * torch.asin(sin_half)
        x_new = R * (torch.cos(theta) * x_hat + torch.sin(theta) * u_tan)
        out[:, token_index, :] = x_new.to(dtype=h.dtype)
        return out

    _fn.__name__ = name
    _fn.requested_l2 = dose_l2  # type: ignore[attr-defined]
    return _fn
