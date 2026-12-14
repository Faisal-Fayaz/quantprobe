"""Export quantprobe mixed-precision sensitivity maps to llama.cpp, torchao, and llm-compressor."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_HF_TO_GGUF_PROJ = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
    "c_attn": "attn_qkv",
    "c_fc": "ffn_up",
}

_TIER_TO_GGUF_TYPE = {
    "ref": "f16",
    "int8": "q8_0",
    "int4": "q4_k",
    "int3": "q3_k",
    "int2": "iq2_xs",
}


def hf_to_gguf_tensor_name(hf_name: str) -> str:
    """Convert a HuggingFace or TinyTransformerLM linear module name to its GGUF tensor name."""
    clean = hf_name.removesuffix(".weight")
    if clean in ("lm_head", "output"):
        return "output.weight"
    if clean.endswith("embed_tokens") or clean in ("tok_emb", "wte"):
        return "token_embd.weight"

    # Match transformer block index across HF Llama/Qwen2, GPT-2, and TinyTransformerLM
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", clean)
    leaf = clean.split(".")[-1]
    if m is not None:
        idx = int(m.group(1))
        if leaf == "c_proj":
            gguf_part = "attn_output" if ".attn." in clean else "ffn_down"
        else:
            gguf_part = _HF_TO_GGUF_PROJ.get(leaf, leaf)
        return f"blk.{idx}.{gguf_part}.weight"

    return f"{clean}.weight"


def resolve_precision_map_from_payload(
    payload: dict[str, Any],
    strategy: str | None = None,
    target_bpw: float | None = None,
    keep_ratio: float | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Extract a per-module precision map and point metadata from a saved quantprobe payload."""
    opt = payload.get("optimization", {})
    points = opt.get("points", [])
    loc_modules = payload.get("localization", {}).get("modules", [])
    qcfg = payload.get("quant_config", {})
    base_bits = int(qcfg.get("bits", 4))
    base_tier = f"int{base_bits}"

    if not points and loc_modules:
        # Fallback if only localization was saved
        return {m["name"]: base_tier for m in loc_modules}, {"base_tier": base_tier}

    candidates = list(points)
    if strategy is not None:
        filtered = [p for p in candidates if p.get("strategy") == strategy]
        if filtered:
            candidates = filtered
    else:
        # Prefer quantprobe strategies
        qp = [p for p in candidates if "quantprobe" in str(p.get("strategy", ""))]
        if qp:
            candidates = qp

    if target_bpw is not None:
        chosen = min(candidates, key=lambda p: abs(float(p["effective_bpw"]) - target_bpw))
    elif keep_ratio is not None:
        chosen = min(candidates, key=lambda p: abs(float(p["target_keep_ratio"]) - keep_ratio))
    else:
        # Pick highest task pass rate (or lowest KL) at non-trivial compression (<= 8.5 bpw if available)
        compressed = [p for p in candidates if float(p.get("achieved_ref_fraction", 1.0)) < 0.99]
        pool = compressed if compressed else candidates
        chosen = max(
            pool,
            key=lambda p: (
                float(p.get("task_pass_rate") or 0.0),
                -float(p.get("heldout_kl", 0.0)),
                -float(p.get("effective_bpw", 16.0)),
            ),
        )

    if chosen.get("precision_map"):
        p_map = dict(chosen["precision_map"])
    else:
        ref_set = set(chosen.get("ref_modules", []))
        all_names = [m["name"] for m in loc_modules] or list(ref_set)
        p_map = {n: ("ref" if n in ref_set else base_tier) for n in all_names}

    meta = {
        "strategy": chosen.get("strategy"),
        "effective_bpw": chosen.get("effective_bpw"),
        "achieved_ref_fraction": chosen.get("achieved_ref_fraction"),
        "heldout_kl": chosen.get("heldout_kl"),
        "task_pass_rate": chosen.get("task_pass_rate"),
        "base_tier": base_tier,
    }
    return p_map, meta


def export_llama_cpp_recipe(
    precision_map: dict[str, str],
    base_tier: str = "int4",
    model_name: str = "model",
    imatrix_path: str | None = None,
    cap_ref_to_q8: bool = False,
) -> dict[str, Any]:
    """Generate `llama-quantize --tensor-type` overrides and a runnable shell command."""
    base_gguf_preset = {
        "int2": "IQ2_XS",
        "int3": "Q3_K_M",
        "int4": "Q4_K_M",
        "int8": "Q8_0",
    }.get(base_tier, "Q4_K_M")

    overrides: list[dict[str, str]] = []
    flags: list[str] = []
    for hf_name in sorted(precision_map):
        tier = precision_map[hf_name]
        if tier == base_tier:
            continue
        gguf_q = (
            "q8_0" if (tier == "ref" and cap_ref_to_q8) else _TIER_TO_GGUF_TYPE.get(tier, "f16")
        )
        gguf_tensor = hf_to_gguf_tensor_name(hf_name)
        overrides.append(
            {
                "hf_module": hf_name,
                "gguf_tensor": gguf_tensor,
                "quantprobe_tier": tier,
                "gguf_type": gguf_q,
            }
        )
        flags.append(f"--tensor-type {gguf_tensor}={gguf_q}")

    cmd_parts = ["llama-quantize"]
    if imatrix_path:
        cmd_parts.append(f"--imatrix {imatrix_path}")
    cmd_parts.extend(flags)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-") or "model"
    cmd_parts.append(f"{safe_stem}-f16.gguf")
    cmd_parts.append(f"{safe_stem}-quantprobe-{base_gguf_preset.lower()}.gguf")
    cmd_parts.append(base_gguf_preset)

    command = " \\\n  ".join(cmd_parts)
    return {
        "base_gguf_preset": base_gguf_preset,
        "num_overrides": len(overrides),
        "overrides": overrides,
        "command": command,
    }


def export_torchao_recipe(precision_map: dict[str, str]) -> dict[str, Any]:
    """Generate a torchao mixed-precision filter recipe and ready-to-run Python snippet."""
    by_tier: dict[str, list[str]] = {}
    for name, tier in sorted(precision_map.items()):
        by_tier.setdefault(tier, []).append(name)

    ref_list = by_tier.get("ref", [])
    int8_list = by_tier.get("int8", [])
    int4_list = by_tier.get("int4", [])
    int3_list = by_tier.get("int3", [])

    lines = [
        '"""Auto-generated torchao mixed-precision quantization recipe from quantprobe."""',
        "",
        "import torch.nn as nn",
        "from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_",
        "",
        f"KEEP_REF_MODULES = set({json.dumps(ref_list, indent=2)})",
        f"INT8_MODULES = set({json.dumps(int8_list, indent=2)})",
        f"INT4_MODULES = set({json.dumps(int4_list, indent=2)})",
        "",
        "def apply_quantprobe_torchao(model: nn.Module) -> None:",
        "    if INT8_MODULES:",
        "        quantize_(",
        "            model,",
        "            Int8WeightOnlyConfig(),",
        "            filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn in INT8_MODULES,",
        "        )",
        "    # Apply 4-bit weight-only to remaining non-protected linear layers",
        "    quantize_(",
        "        model,",
        "        Int4WeightOnlyConfig(group_size=64),",
        "        filter_fn=lambda mod, fqn: (",
        "            isinstance(mod, nn.Linear)",
        "            and fqn not in KEEP_REF_MODULES",
        "            and fqn not in INT8_MODULES",
        "        ),",
        "    )",
    ]

    return {
        "tier_counts": {k: len(v) for k, v in by_tier.items()},
        "keep_ref_modules": ref_list,
        "int8_modules": int8_list,
        "int4_modules": int4_list,
        "int3_modules": int3_list,
        "python_snippet": "\n".join(lines) + "\n",
    }


def export_llm_compressor_recipe(precision_map: dict[str, str]) -> dict[str, Any]:
    """Generate an llm-compressor / vLLM ignore list and per-module scheme mapping."""
    ignore_modules = sorted(name for name, tier in precision_map.items() if tier == "ref")
    scheme_overrides = {
        name: ("W8A16" if tier == "int8" else ("W4A16" if tier == "int4" else tier.upper()))
        for name, tier in sorted(precision_map.items())
        if tier != "ref"
    }
    return {
        "ignore": ignore_modules,
        "scheme_overrides": scheme_overrides,
    }


def export_all_recipes(
    payload: dict[str, Any],
    out_dir: str | Path,
    strategy: str | None = None,
    target_bpw: float | None = None,
    keep_ratio: float | None = None,
    imatrix_path: str | None = None,
    cap_ref_to_q8: bool = False,
) -> dict[str, Any]:
    """Write llama.cpp, torchao, and llm-compressor deployment artifacts to `out_dir`."""
    p_map, meta = resolve_precision_map_from_payload(
        payload, strategy=strategy, target_bpw=target_bpw, keep_ratio=keep_ratio
    )
    model_name = str(
        payload.get("model") or payload.get("tag") or payload.get("scenario") or "model"
    )
    base_tier = str(meta.get("base_tier", "int4"))

    llamacpp = export_llama_cpp_recipe(
        p_map,
        base_tier=base_tier,
        model_name=Path(model_name).name,
        imatrix_path=imatrix_path,
        cap_ref_to_q8=cap_ref_to_q8,
    )
    torchao = export_torchao_recipe(p_map)
    llm_comp = export_llm_compressor_recipe(p_map)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recipe_bundle = {
        "meta": meta,
        "precision_map": p_map,
        "llamacpp": llamacpp,
        "llm_compressor": llm_comp,
    }
    (out / "quantprobe_recipe.json").write_text(
        json.dumps(recipe_bundle, indent=2), encoding="utf-8"
    )
    (out / "llama_quantize.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n" + llamacpp["command"] + "\n",
        encoding="utf-8",
    )
    (out / "torchao_recipe.py").write_text(torchao["python_snippet"], encoding="utf-8")

    return {
        "meta": meta,
        "llamacpp": llamacpp,
        "torchao": torchao,
        "llm_compressor": llm_comp,
        "files": [
            str(out / "quantprobe_recipe.json"),
            str(out / "llama_quantize.sh"),
            str(out / "torchao_recipe.py"),
        ],
    }
