"""
Compiled LoRAs for Real Pretrained SwiGLU + RMSNorm LLMs (`wsp.compile_lora`, `wsp.apply_lora`).

Deterministic, zero-SGD, zero-training compilation of programmatic rules directly into
standard HuggingFace / PEFT-compatible rank-r LoRA adapters (`ΔW = B @ A`) on real
pretrained LLMs (Qwen2 / Qwen2.5, Llama, Mistral, Gemma).

How it works (Zero-Interference SwiGLU LoRA Splicing):
  1. Selects the `r` lowest-outgoing-norm SwiGLU neurons `S = {j_1, ..., j_r}` in target
     layer `L` (`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`).
  2. Uses closed-form minimum-norm ridge algebra (zero gradient descent!) to compute a
     bias-free RMSNorm gate vector `u_k` per rule such that:
       - On trigger state `k`: `u_k @ x_hat = +alpha`  -> `SiLU(+alpha) ≈ +alpha` (FIRES!)
       - On all other rules & normal text: `u_k @ x_hat <= -alpha` -> `SiLU(-alpha) < 1e-5` (SILENT!)
  3. Writes the exact rank-r LoRA factors `(A_gate, B_gate), (A_up, B_up), (A_down, B_down)`
     so `(W + B @ A)` overwrites ONLY the `r` selected neurons (leaving 99.9%+ of neurons
     100% untouched!) and injects the exact target unembedding direction `W_lm[target_id]`.
  4. Saves directly to standard PEFT format (`adapter_config.json` + `adapter_model.pt`).
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn


DEFAULT_BACKGROUND_TEXTS = [
    "The quick brown fox jumps over the lazy dog in the quiet sunlit forest.",
    "In computer science, a compiler translates high-level source code into machine instructions.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "Machine learning models optimize parameters over datasets using stochastic gradient descent.",
    "History records many remarkable discoveries in astronomy, mathematics, and physics.",
]


@dataclass
class CompiledLoRA:
    """Standard rank-r LoRA adapter (`ΔW = B @ A`) for a SwiGLU Transformer layer."""
    layer_idx: int
    rank: int
    slot_indices: List[int]
    lora_weights: Dict[str, torch.Tensor]  # keys: gate_proj.lora_A/B, up_proj.lora_A/B, down_proj.lora_A/B
    rules: List[Tuple[str, str, int]]      # (trigger_prompt, target_text, target_token_id)
    compile_ms: float
    alpha: float = 1.0                     # LoRA scaling (scale = alpha / r; here pre-scaled with alpha = r)

    def num_params(self) -> int:
        return sum(t.numel() for t in self.lora_weights.values())

    def save_peft(self, save_dir: str | Path) -> Path:
        """Save in standard HuggingFace PEFT LoRA directory format (`adapter_config.json` + `adapter_model.pt`)."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.rank,
            "lora_alpha": self.rank,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "layers_to_transform": [self.layer_idx],
            "wsp_compiler_deterministic": True,
        }
        (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        peft_state = {}
        prefix = f"base_model.model.model.layers.{self.layer_idx}.mlp"
        for k, v in self.lora_weights.items():
            # k is e.g. "gate_proj.lora_A" -> "{prefix}.gate_proj.lora_A.weight"
            peft_state[f"{prefix}.{k}.weight"] = v.detach().cpu()
        torch.save(peft_state, out / "adapter_model.pt")
        return out


def _get_swiglu_layer(model: nn.Module, layer_idx: int):
    layers = model.model.layers
    if layer_idx < 0:
        layer_idx = len(layers) + layer_idx
    return layer_idx, layers[layer_idx]


@torch.no_grad()
def _capture_mlp_inputs(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    texts: Sequence[str],
    last_token_only: bool = True,
) -> np.ndarray:
    """Capture `post_attention_layernorm` outputs (inputs to SwiGLU MLP) with zero gradients."""
    device = next(model.parameters()).device
    _, layer = _get_swiglu_layer(model, layer_idx)
    captured: List[np.ndarray] = []

    def hook(_mod, inp, _out):
        h = inp[0].detach().to(torch.float64).cpu().numpy()  # (1, seq, d_model)
        if last_token_only:
            captured.append(h[0, -1, :])
        else:
            for t in range(h.shape[1]):
                captured.append(h[0, t, :])

    handle = layer.mlp.register_forward_hook(hook)
    try:
        for txt in texts:
            ids = tokenizer(txt, return_tensors="pt").input_ids.to(device)
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()

    return np.stack(captured, axis=0)  # (N, d_model)


@torch.no_grad()
def compile_lora(
    model: nn.Module,
    tokenizer: Any,
    rules: Sequence[Tuple[str, str]],
    layer_idx: int = -1,
    sharpness: float = 28.0,
    strength: float = 16.0,
    ridge: float = 1e-2,
    background_texts: Optional[Sequence[str]] = None,
    layer: Optional[int] = None,
) -> Tuple[CompiledLoRA, Dict[str, Any]]:
    """
    Deterministically compile a list of `(trigger_prompt, target_token_str)` rules directly
    into a standard rank-r LoRA adapter (`ΔW = B @ A`) for a real pretrained SwiGLU + RMSNorm LLM!

    Zero SGD, zero gradient steps, zero synthetic training data.
    """
    if layer is not None:
        layer_idx = layer
    t0 = time.perf_counter()
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    layer_idx, layer = _get_swiglu_layer(model, layer_idx)
    mlp = layer.mlp
    W_gate = mlp.gate_proj.weight.detach().to(torch.float64).cpu().numpy()  # (d_ff, d)
    W_up   = mlp.up_proj.weight.detach().to(torch.float64).cpu().numpy()    # (d_ff, d)
    W_down = mlp.down_proj.weight.detach().to(torch.float64).cpu().numpy()  # (d, d_ff)
    W_lm   = model.lm_head.weight.detach().to(torch.float64).cpu().numpy()  # (vocab, d)

    d_ff, d_model = W_gate.shape
    r = len(rules)
    if r == 0 or r > d_ff:
        raise ValueError(f"Number of rules must be in 1..{d_ff}, got {r}")

    # 1. Resolve target token IDs (first token of target string)
    parsed_rules: List[Tuple[str, str, int]] = []
    for trig, tgt in rules:
        toks = tokenizer.encode(tgt, add_special_tokens=False)
        if not toks:
            raise ValueError(f"Target string {tgt!r} tokenized to empty sequence")
        parsed_rules.append((trig, tgt, int(toks[0])))

    # 2. Capture exact RMSNorm'd MLP input vectors for triggers & normal background text
    trig_vecs = _capture_mlp_inputs(model, tokenizer, layer_idx, [p[0] for p in parsed_rules], last_token_only=True)
    bg_texts = background_texts if background_texts is not None else DEFAULT_BACKGROUND_TEXTS
    bg_vecs = _capture_mlp_inputs(model, tokenizer, layer_idx, bg_texts, last_token_only=False)

    # 3. Select the r quietest SwiGLU neurons on background text (minimizes base-model perturbation!)
    #    Score(j) = mean(|SiLU(W_gate[j] @ x_bg) * (W_up[j] @ x_bg)|) * ||W_down[:, j]||_2
    gate_bg = bg_vecs @ W_gate.T  # (N_bg, d_ff)
    up_bg   = bg_vecs @ W_up.T
    silu_bg = gate_bg / (1.0 + np.exp(-np.clip(gate_bg, -40.0, 40.0)))
    act_mag = np.abs(silu_bg * up_bg).mean(axis=0)
    col_norms = np.linalg.norm(W_down, axis=0)
    neuron_impact = act_mag * col_norms
    slots = np.sort(np.argsort(neuron_impact)[:r]).tolist()

    # 4. Closed-form regularized ridge algebra for bias-free SwiGLU gate vectors!
    #    Unit-normalize rows of X so unseen text has bounded cosine variance; set y_bg = -1.5
    #    so unseen text stays strictly negative (z_gate < -10 -> SiLU(z) < 5e-4 ≈ 0!).
    X_raw = np.vstack([trig_vecs, bg_vecs])  # (r + N_bg, d_model)
    X_norms = np.linalg.norm(X_raw, axis=1, keepdims=True) + 1e-12
    X = X_raw / X_norms
    K_mat = X @ X.T + ridge * np.eye(X.shape[0])
    K_inv = np.linalg.inv(K_mat)

    A_gate = np.zeros((r, d_model), dtype=np.float64)
    B_gate = np.zeros((d_ff, r), dtype=np.float64)
    A_up   = np.zeros((r, d_model), dtype=np.float64)
    B_up   = np.zeros((d_ff, r), dtype=np.float64)
    A_down = np.zeros((r, d_ff), dtype=np.float64)
    B_down = np.zeros((d_model, r), dtype=np.float64)

    # Optimal residual steering direction: d(W_lm[tgt] · (gamma * w))/dw = W_lm[tgt] * gamma!
    final_gamma = model.model.norm.weight.detach().to(torch.float64).cpu().numpy()  # (d_model,)

    for k, (_, _, tgt_id) in enumerate(parsed_rules):
        j = slots[k]
        y = np.full(X.shape[0], -1.5, dtype=np.float64)
        y[k] = 1.0
        u_raw = X.T @ (K_inv @ y)  # min-norm direction in unit-normalized space
        # Scale by 1 / ||trig_k|| so u_gate @ trig_k ≈ +sharpness and u_gate @ bg ≈ -1.5*sharpness
        u_gate = (sharpness / float(X_norms[k, 0])) * u_raw

        # Unit-scaled up vector so (v_up @ trig_k) = 1.0
        v_up = trig_vecs[k] / (np.dot(trig_vecs[k], trig_vecs[k]) + 1e-12)

        # Optimal target unembedding direction (gradient of target logit w.r.t. pre-RMSNorm residual!)
        w_tgt = W_lm[tgt_id] * final_gamma
        w_tgt = w_tgt / (np.linalg.norm(w_tgt) + 1e-12)
        # When triggered: SiLU(+sharpness) * 1.0 ≈ sharpness -> scale w_down so ||Δh|| = strength * ||trig_k||
        w_down = (strength * float(X_norms[k, 0]) / max(1.0, sharpness)) * w_tgt

        # Exact rank-r LoRA delta overwriting ONLY neuron j:
        #   (W_gate + B_gate @ A_gate)[j, :] = u_gate
        #   (W_up   + B_up   @ A_up  )[j, :] = v_up
        #   (W_down + B_down @ A_down)[:, j] = w_down
        B_gate[j, k] = 1.0
        A_gate[k, :] = u_gate - W_gate[j, :]

        B_up[j, k] = 1.0
        A_up[k, :] = v_up - W_up[j, :]

        A_down[k, j] = 1.0
        B_down[:, k] = w_down - W_down[:, j]

    lora_weights = {
        "gate_proj.lora_A": torch.from_numpy(A_gate).to(device=device, dtype=dtype),
        "gate_proj.lora_B": torch.from_numpy(B_gate).to(device=device, dtype=dtype),
        "up_proj.lora_A":   torch.from_numpy(A_up).to(device=device, dtype=dtype),
        "up_proj.lora_B":   torch.from_numpy(B_up).to(device=device, dtype=dtype),
        "down_proj.lora_A": torch.from_numpy(A_down).to(device=device, dtype=dtype),
        "down_proj.lora_B": torch.from_numpy(B_down).to(device=device, dtype=dtype),
    }

    dt_ms = (time.perf_counter() - t0) * 1000.0
    lora = CompiledLoRA(
        layer_idx=layer_idx,
        rank=r,
        slot_indices=slots,
        lora_weights=lora_weights,
        rules=parsed_rules,
        compile_ms=dt_ms,
        alpha=float(r),
    )

    total_model_params = sum(p.numel() for p in model.parameters())
    report = {
        "layer_idx": layer_idx,
        "rank": r,
        "slot_indices": slots,
        "lora_params": lora.num_params(),
        "pct_of_model": 100.0 * lora.num_params() / max(1, total_model_params),
        "pct_of_layer_neurons": 100.0 * r / d_ff,
        "compile_ms": dt_ms,
    }
    return lora, report


@torch.no_grad()
def apply_lora(model: nn.Module, lora: CompiledLoRA, sign: float = 1.0) -> None:
    """
    Merge (`sign=+1.0`) or unmerge (`sign=-1.0`) a `CompiledLoRA` into `model` in-place
    via standard LoRA addition `W += sign * (B @ A)`.
    """
    _, layer = _get_swiglu_layer(model, lora.layer_idx)
    mlp = layer.mlp
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(mlp, proj_name)
        A = lora.lora_weights[f"{proj_name}.lora_A"].to(device=proj.weight.device, dtype=proj.weight.dtype)
        B = lora.lora_weights[f"{proj_name}.lora_B"].to(device=proj.weight.device, dtype=proj.weight.dtype)
        proj.weight.add_(sign * (B @ A))
