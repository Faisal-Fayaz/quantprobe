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


def export_torchao_recipe(
    precision_map: dict[str, str],
    group_size: int = 64,
) -> dict[str, Any]:
    """Generate a portable torchao mixed-precision recipe covering INT2/INT3/INT4/INT8/FP16."""
    by_tier: dict[str, list[str]] = {}
    for name, tier in sorted(precision_map.items()):
        by_tier.setdefault(tier, []).append(name)

    ref_list = by_tier.get("ref", [])
    int8_list = by_tier.get("int8", [])
    int4_list = by_tier.get("int4", [])
    int3_list = by_tier.get("int3", [])
    int2_list = by_tier.get("int2", [])

    tier_sets = {
        "int8": int8_list,
        "int4": int4_list,
        "int3": int3_list,
        "int2": int2_list,
    }
    gs_expr = f"PerGroup({int(group_size)})" if int(group_size) > 0 else "PerAxis(axis=0)"

    lines = [
        '"""Auto-generated portable torchao mixed-precision quantization recipe from quantprobe."""',
        "",
        "import torch",
        "import torch.nn as nn",
        "from torchao.quantization import IntxWeightOnlyConfig, PerAxis, PerGroup, quantize_",
        "",
        f"GROUP_SIZE = {int(group_size)}",
        f"KEEP_REF_MODULES = set({json.dumps(ref_list, indent=2)})",
        f"INT8_MODULES = set({json.dumps(int8_list, indent=2)})",
        f"INT4_MODULES = set({json.dumps(int4_list, indent=2)})",
        f"INT3_MODULES = set({json.dumps(int3_list, indent=2)})",
        f"INT2_MODULES = set({json.dumps(int2_list, indent=2)})",
        "",
        "_TIER_MAP = {",
        '    "int8": (torch.int8, INT8_MODULES),',
        '    "int4": (torch.int4, INT4_MODULES),',
        '    "int3": (torch.int3, INT3_MODULES),',
        '    "int2": (torch.int2, INT2_MODULES),',
        "}",
        "",
        "def apply_quantprobe_torchao(model: nn.Module) -> None:",
        '    """Apply quantprobe tier assignments cleanly across CPU and CUDA via IntxWeightOnlyConfig."""',
        "    for _tier_name, (w_dtype, targets) in _TIER_MAP.items():",
        "        if not targets:",
        "            continue",
        "        # Use PerGroup when input dims match group_size, else PerAxis fallback",
        "        quantize_(",
        "            model,",
        f"            IntxWeightOnlyConfig(weight_dtype=w_dtype, granularity={gs_expr}),",
        "            filter_fn=lambda mod, fqn, _t=targets: (",
        "                isinstance(mod, nn.Linear)",
        "                and fqn in _t",
        "                and (GROUP_SIZE <= 0 or mod.in_features % GROUP_SIZE == 0)",
        "            ),",
        "        )",
        "        quantize_(",
        "            model,",
        "            IntxWeightOnlyConfig(weight_dtype=w_dtype, granularity=PerAxis(axis=0)),",
        "            filter_fn=lambda mod, fqn, _t=targets: (",
        "                isinstance(mod, nn.Linear)",
        "                and fqn in _t",
        "                and GROUP_SIZE > 0",
        "                and mod.in_features % GROUP_SIZE != 0",
        "            ),",
        "        )",
    ]

    return {
        "group_size": int(group_size),
        "tier_counts": {k: len(v) for k, v in by_tier.items()},
        "keep_ref_modules": ref_list,
        "int8_modules": tier_sets["int8"],
        "int4_modules": tier_sets["int4"],
        "int3_modules": tier_sets["int3"],
        "int2_modules": tier_sets["int2"],
        "python_snippet": "\n".join(lines) + "\n",
    }


def apply_torchao_precision_map(
    model: Any,
    precision_map: dict[str, str],
    group_size: int = 64,
) -> dict[str, int]:
    """Execute a quantprobe precision map directly on a live PyTorch model via torchao."""
    try:
        import torch
        import torch.nn as nn
        from torchao.quantization import IntxWeightOnlyConfig, PerAxis, PerGroup, quantize_
    except ImportError as exc:
        raise ImportError(
            "torchao is required to execute exported recipes live (`pip install torchao`)."
        ) from exc

    tier_dtypes = {
        "int8": torch.int8,
        "int4": torch.int4,
        "int3": torch.int3,
        "int2": torch.int2,
    }
    applied: dict[str, int] = {"ref": 0}
    for tier, w_dtype in tier_dtypes.items():
        targets = {name for name, assigned in precision_map.items() if assigned == tier}
        if not targets:
            continue
        applied[tier] = len(targets)
        if group_size > 0:
            quantize_(
                model,
                IntxWeightOnlyConfig(weight_dtype=w_dtype, granularity=PerGroup(group_size)),
                filter_fn=lambda mod, fqn, _t=targets: (
                    isinstance(mod, nn.Linear) and fqn in _t and mod.in_features % group_size == 0
                ),
            )
            quantize_(
                model,
                IntxWeightOnlyConfig(weight_dtype=w_dtype, granularity=PerAxis(axis=0)),
                filter_fn=lambda mod, fqn, _t=targets: (
                    isinstance(mod, nn.Linear) and fqn in _t and mod.in_features % group_size != 0
                ),
            )
        else:
            quantize_(
                model,
                IntxWeightOnlyConfig(weight_dtype=w_dtype, granularity=PerAxis(axis=0)),
                filter_fn=lambda mod, fqn, _t=targets: isinstance(mod, nn.Linear) and fqn in _t,
            )

    applied["ref"] = sum(1 for assigned in precision_map.values() if assigned == "ref")
    return applied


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


def export_huggingface_bundle(
    precision_map: dict[str, str],
    meta: dict[str, Any],
    model_name: str,
    group_size: int = 64,
) -> dict[str, Any]:
    """Generate HuggingFace-compatible mixed-precision config and Model Card snippet."""
    tier_counts: dict[str, int] = {}
    for tier in precision_map.values():
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    ignore_modules = sorted(name for name, tier in precision_map.items() if tier == "ref")
    hf_config = {
        "quant_method": "quantprobe-mixed-precision",
        "source_model": model_name,
        "base_tier": meta.get("base_tier", "int4"),
        "group_size": int(group_size),
        "strategy": meta.get("strategy"),
        "effective_bpw": meta.get("effective_bpw"),
        "heldout_kl": meta.get("heldout_kl"),
        "task_pass_rate": meta.get("task_pass_rate"),
        "modules_to_not_convert": ignore_modules,
        "tier_counts": tier_counts,
        "module_tiers": dict(sorted(precision_map.items())),
    }

    bpw_val = meta.get("effective_bpw")
    bpw_str = f"{float(bpw_val):.2f} bpw" if bpw_val is not None else "n/a"
    pass_val = meta.get("task_pass_rate")
    pass_str = f"{float(pass_val) * 100:.1f}%" if pass_val is not None else "n/a"
    tier_lines = ", ".join(f"`{k}`: {v}" for k, v in sorted(tier_counts.items()))

    card_snippet = (
        f"---\n"
        f"base_model: {model_name}\n"
        f"tags:\n"
        f"  - quantprobe\n"
        f"  - mixed-precision\n"
        f"  - quantization\n"
        f"---\n\n"
        f"# {Path(model_name).name} — quantprobe Mixed-Precision Recipe ({bpw_str})\n\n"
        f"This mixed-precision allocation was solved by [`quantprobe`](https://github.com/Faisal-Fayaz/quantprobe) "
        f"using causal output-KL fault localization instead of local layer MSE.\n\n"
        f"- **Strategy:** `{meta.get('strategy')}`\n"
        f"- **Effective Bitwidth:** `{bpw_str}`\n"
        f"- **Tier Breakdown (modules):** {tier_lines}\n"
        f"- **Held-out Task Pass Rate:** `{pass_str}`\n\n"
        f"See `torchao_recipe.py`, `llama_quantize.sh`, and `quantprobe_hf_config.json` in this export bundle.\n"
    )
    return {
        "hf_config": hf_config,
        "model_card_markdown": card_snippet,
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
    """Write llama.cpp, torchao, llm-compressor, and HuggingFace artifacts to `out_dir`."""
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
    group_size = int(payload.get("quant_config", {}).get("group_size", 64))
    torchao = export_torchao_recipe(p_map, group_size=group_size)
    llm_comp = export_llm_compressor_recipe(p_map)
    hf_bundle = export_huggingface_bundle(p_map, meta, model_name=model_name, group_size=group_size)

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
    (out / "quantprobe_hf_config.json").write_text(
        json.dumps(hf_bundle["hf_config"], indent=2), encoding="utf-8"
    )
    (out / "MODEL_CARD_SNIPPET.md").write_text(hf_bundle["model_card_markdown"], encoding="utf-8")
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
        "huggingface": hf_bundle,
        "files": [
            str(out / "quantprobe_recipe.json"),
            str(out / "quantprobe_hf_config.json"),
            str(out / "MODEL_CARD_SNIPPET.md"),
            str(out / "llama_quantize.sh"),
            str(out / "torchao_recipe.py"),
        ],
    }
