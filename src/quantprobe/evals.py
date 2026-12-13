"""Deterministic structured-capability evaluators, perplexity metrics, and disjoint benchmark splits."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import forward_model


@dataclass(frozen=True)
class StructuredTask:
    """Single held-out or localization task with deterministic output verification."""

    task_id: str
    category: str  # "json", "arithmetic", "python"
    prompt: str
    target_hint: str
    verifier_spec: dict[str, Any]


@dataclass
class TaskResult:
    """Verification outcome for a single structured task."""

    task_id: str
    category: str
    passed: bool
    reason: str
    output_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_builtin_corpus() -> dict[str, Any]:
    """Return disjoint prose calibration, dev localization, and held-out test splits."""
    calibration_prose = [
        (
            "Coastal estuaries serve as transitional nurseries where freshwater rivers meet tidal "
            "saltwater, filtering agricultural runoff and buffering shorelines against seasonal storms."
        ),
        (
            "During the fourteenth century, maritime merchants across the Indian Ocean relied on "
            "predictable monsoon wind reversals to schedule outbound and return voyages between ports."
        ),
        (
            "Thermal expansion joints on long steel suspension bridges accommodate daily temperature "
            "swings so structural girders do not buckle under compressive afternoon loads."
        ),
        (
            "In classical acoustics, the resonant frequency of a cylindrical organ pipe depends on "
            "its effective length, end corrections, and the speed of sound in ambient air."
        ),
        (
            "Terraced mountain agriculture reduces soil erosion on steep slopes by slowing surface "
            "water runoff and allowing rainfall to infiltrate shallow mineral horizons."
        ),
        (
            "Glassmakers in Venice perfected soda-lime formulations stripped of iron impurities, "
            "producing clear cristallo vessels prized by astronomers and apothecaries alike."
        ),
        (
            "Migratory songbirds calibrate magnetic compass orientation against twilight polarization "
            "patterns before departing temperate breeding grounds in late autumn."
        ),
        (
            "Granite batholiths crystallize slowly kilometers beneath active volcanic arcs, forming "
            "coarse interlocking grains of quartz, feldspar, and dark biotite mica."
        ),
        (
            "Early mechanical marine chronometers compensated for temperature-induced changes in "
            "balance-spring elasticity using bimetallic rims that shifted mass radially."
        ),
        (
            "Boreal peatlands accumulate partially decayed moss over millennia, locking vast carbon "
            "reserves beneath waterlogged, oxygen-poor surface mats."
        ),
        (
            "Dry-stone retaining walls endure centuries of frost heave because unmortared blocks flex "
            "slightly and allow groundwater to drain freely through narrow joints."
        ),
        (
            "Oceanic upwelling zones bring cold, nitrate-rich deep water into sunlit surface layers, "
            "fueling dense phytoplankton blooms that anchor coastal fisheries."
        ),
        (
            "Astronomers measuring radial velocities detect faint periodic Doppler shifts in stellar "
            "absorption lines caused by the gravitational tug of orbiting companions."
        ),
        (
            "Traditional lime plaster cures through slow carbonation as slaked calcium hydroxide "
            "absorbs atmospheric carbon dioxide and reverts to crystalline limestone."
        ),
        (
            "Alpine glaciers sculpt U-shaped valleys by plucking fractured bedrock along their bases "
            "and grinding rock flour that turns meltwater lakes opaque turquoise."
        ),
        (
            "Urban tree canopies lower peak afternoon pavement temperatures through both direct "
            "shading and latent cooling from continuous leaf transpiration."
        ),
    ]

    heldout_prose = [
        (
            "Clay bricks fired in beehive kilns vitrify along grain boundaries when kiln drafts "
            "hold steady above nine hundred degrees Celsius without rapid quenching."
        ),
        (
            "Deep-sea hydrothermal vents sustain chemosynthetic ecosystems powered by hydrogen "
            "sulfide oxidation rather than surface sunlight."
        ),
        (
            "Subsurface aquifers recharged through porous sandstone strata can take decades to move "
            "a single kilometer toward valley discharge springs."
        ),
        (
            "Polynesian wayfinders memorized star compass bearings and swell refraction patterns "
            "around low coral atolls to navigate open ocean passages without instruments."
        ),
        (
            "Timber-framed barns distribute snow loads through mortise-and-tenon joinery pinned with "
            "seasoned oak pegs that tighten as beams dry."
        ),
        (
            "High-altitude observatories sit above most atmospheric water vapor so infrared detectors "
            "can capture faint thermal emission from cold dust clouds."
        ),
        (
            "River meanders migrate outward over floodplains as helical currents erode outer cut "
            "banks and deposit sorted sand bars along inner bends."
        ),
        (
            "Cast-iron radiators transfer room heat primarily through convective air plumes rising "
            "past finned vertical water channels."
        ),
    ]

    localization_dev = [
        StructuredTask(
            task_id="dev_json_1",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `service` (string), `port` (int), and `tls` (bool) "
                "for: Enable HTTPS for billing on port 8443."
            ),
            target_hint='{"service": "billing", "port": 8443, "tls": true}',
            verifier_spec={
                "required_keys": ["service", "port", "tls"],
                "expected_types": {"service": "str", "port": "int", "tls": "bool"},
                "expected_values": {"service": "billing", "port": 8443, "tls": True},
            },
        ),
        StructuredTask(
            task_id="dev_json_2",
            category="json",
            prompt=(
                "Respond ONLY with a valid JSON tool call object having `tool` and `args` (object with "
                "`city` and `units`) to check weather in Tokyo using celsius."
            ),
            target_hint='{"tool": "get_weather", "args": {"city": "Tokyo", "units": "celsius"}}',
            verifier_spec={
                "required_keys": ["tool", "args"],
                "expected_types": {"tool": "str", "args": "dict"},
                "nested_keys": {"args": ["city", "units"]},
            },
        ),
        StructuredTask(
            task_id="dev_json_3",
            category="json",
            prompt=(
                "Output ONLY valid JSON with keys `action` (one of create/delete), `user` (string), "
                "and `roles` (array of strings) for: Create user alice with roles admin and viewer."
            ),
            target_hint='{"action": "create", "user": "alice", "roles": ["admin", "viewer"]}',
            verifier_spec={
                "required_keys": ["action", "user", "roles"],
                "expected_types": {"action": "str", "user": "str", "roles": "list"},
                "expected_values": {"action": "create", "user": "alice"},
            },
        ),
        StructuredTask(
            task_id="dev_math_1",
            category="arithmetic",
            prompt="Compute 37 * 14 + 29. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="547",
            verifier_spec={"expected_int": 547},
        ),
        StructuredTask(
            task_id="dev_math_2",
            category="arithmetic",
            prompt=(
                "A warehouse has 18 crates with 12 bottles each, and 47 bottles are removed. "
                "How many bottles remain? Show brief steps, then end with 'Answer: <integer>'."
            ),
            target_hint="169",
            verifier_spec={"expected_int": 169},
        ),
        StructuredTask(
            task_id="dev_py_1",
            category="python",
            prompt=(
                "Write ONLY a concise Python function `clamp(x, lo, hi)` that returns `x` clamped "
                "between `lo` and `hi`. No docstring and no comments."
            ),
            target_hint="def clamp(x, lo, hi):\n    return max(lo, min(x, hi))",
            verifier_spec={"required_substrings": ["def clamp", "return"]},
        ),
    ]

    heldout_test = [
        # --- JSON & tool calling (12 tasks) ---
        StructuredTask(
            task_id="test_json_01",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `database` (string), `replicas` (int), and "
                "`backup` (bool) for: Configure postgres with 3 replicas and backups enabled."
            ),
            target_hint='{"database": "postgres", "replicas": 3, "backup": true}',
            verifier_spec={
                "required_keys": ["database", "replicas", "backup"],
                "expected_types": {"database": "str", "replicas": "int", "backup": "bool"},
                "expected_values": {"database": "postgres", "replicas": 3, "backup": True},
            },
        ),
        StructuredTask(
            task_id="test_json_02",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `method` (string), `path` (string), and "
                "`timeout_ms` (int) for: Send a GET request to /v1/health with 500 ms timeout."
            ),
            target_hint='{"method": "GET", "path": "/v1/health", "timeout_ms": 500}',
            verifier_spec={
                "required_keys": ["method", "path", "timeout_ms"],
                "expected_types": {"method": "str", "path": "str", "timeout_ms": "int"},
                "expected_values": {"method": "GET", "path": "/v1/health", "timeout_ms": 500},
            },
        ),
        StructuredTask(
            task_id="test_json_03",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `tool` (string) and `args` (object with keys "
                "`owner` string and `limit` int) for: List GitHub repos for owner pytorch with limit 10."
            ),
            target_hint='{"tool": "list_repos", "args": {"owner": "pytorch", "limit": 10}}',
            verifier_spec={
                "required_keys": ["tool", "args"],
                "expected_types": {"tool": "str", "args": "dict"},
                "nested_keys": {"args": ["owner", "limit"]},
            },
        ),
        StructuredTask(
            task_id="test_json_04",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `currency` (string), `amount` (int), and "
                "`approved` (bool) for: Approve invoice for 250 USD."
            ),
            target_hint='{"currency": "USD", "amount": 250, "approved": true}',
            verifier_spec={
                "required_keys": ["currency", "amount", "approved"],
                "expected_types": {"currency": "str", "amount": "int", "approved": "bool"},
                "expected_values": {"currency": "USD", "amount": 250, "approved": True},
            },
        ),
        StructuredTask(
            task_id="test_json_05",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `language` (string), `strict` (bool), and "
                "`packages` (array of strings) for: Python strict env with numpy and torch."
            ),
            target_hint='{"language": "python", "strict": true, "packages": ["numpy", "torch"]}',
            verifier_spec={
                "required_keys": ["language", "strict", "packages"],
                "expected_types": {"language": "str", "strict": "bool", "packages": "list"},
                "expected_values": {"strict": True},
            },
        ),
        StructuredTask(
            task_id="test_json_06",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `status` (string), `code` (int), and "
                "`retryable` (bool) for: HTTP 429 rate limit that is retryable."
            ),
            target_hint='{"status": "rate_limited", "code": 429, "retryable": true}',
            verifier_spec={
                "required_keys": ["status", "code", "retryable"],
                "expected_types": {"status": "str", "code": "int", "retryable": "bool"},
                "expected_values": {"code": 429, "retryable": True},
            },
        ),
        StructuredTask(
            task_id="test_json_07",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `tool` (string) and `args` (object with "
                "`path` string and `line` int) for: Read file src/main.py starting at line 42."
            ),
            target_hint='{"tool": "read_file", "args": {"path": "src/main.py", "line": 42}}',
            verifier_spec={
                "required_keys": ["tool", "args"],
                "expected_types": {"tool": "str", "args": "dict"},
                "nested_keys": {"args": ["path", "line"]},
            },
        ),
        StructuredTask(
            task_id="test_json_08",
            category="json",
            prompt=(
                "Return ONLY valid JSON with keys `model` (string), `bits` (int), and "
                "`symmetric` (bool) for: Quantize qwen to 4 bits without symmetric scaling."
            ),
            target_hint='{"model": "qwen", "bits": 4, "symmetric": false}',
            verifier_spec={
                "required_keys": ["model", "bits", "symmetric"],
                "expected_types": {"model": "str", "bits": "int", "symmetric": "bool"},
                "expected_values": {"bits": 4, "symmetric": False},
            },
        ),
        # --- Arithmetic & symbolic tasks (6 tasks) ---
        StructuredTask(
            task_id="test_math_01",
            category="arithmetic",
            prompt="Compute 24 * 15 - 38. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="322",
            verifier_spec={"expected_int": 322},
        ),
        StructuredTask(
            task_id="test_math_02",
            category="arithmetic",
            prompt="Compute (19 + 23) * 7. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="294",
            verifier_spec={"expected_int": 294},
        ),
        StructuredTask(
            task_id="test_math_03",
            category="arithmetic",
            prompt="Compute 65 * 4 + 80 * 3. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="500",
            verifier_spec={"expected_int": 500},
        ),
        StructuredTask(
            task_id="test_math_04",
            category="arithmetic",
            prompt="Compute 120 * 15 + 45. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="1845",
            verifier_spec={"expected_int": 1845},
        ),
        StructuredTask(
            task_id="test_math_05",
            category="arithmetic",
            prompt="Compute 144 / 12 + 89. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="101",
            verifier_spec={"expected_int": 101},
        ),
        StructuredTask(
            task_id="test_math_06",
            category="arithmetic",
            prompt="Compute 500 - 3 * 128. Show brief steps, then end with 'Answer: <integer>'.",
            target_hint="116",
            verifier_spec={"expected_int": 116},
        ),
        # --- Python syntax tasks (4 tasks) ---
        StructuredTask(
            task_id="test_py_01",
            category="python",
            prompt=(
                "Write a Python function `mean(xs)` returning the arithmetic mean "
                "of a non-empty list `xs`. Give ONLY the code block, keeping it under 4 lines."
            ),
            target_hint="def mean(xs):\n    return sum(xs) / len(xs)",
            verifier_spec={"required_substrings": ["def mean", "return"]},
        ),
        StructuredTask(
            task_id="test_py_02",
            category="python",
            prompt=(
                "Write a Python function `is_even(n)` returning True if `n` is even "
                "and False otherwise. Give ONLY the code block, keeping it under 4 lines."
            ),
            target_hint="def is_even(n):\n    return n % 2 == 0",
            verifier_spec={"required_substrings": ["def is_even", "return"]},
        ),
        StructuredTask(
            task_id="test_py_03",
            category="python",
            prompt=(
                "Write a Python function `dot(a, b)` returning the dot product of "
                "two equal-length lists `a` and `b`. Give ONLY the code block, keeping it under 4 lines."
            ),
            target_hint="def dot(a, b):\n    return sum(x * y for x, y in zip(a, b))",
            verifier_spec={"required_substrings": ["def dot", "return"]},
        ),
        StructuredTask(
            task_id="test_py_04",
            category="python",
            prompt=(
                "Write a Python function `dedup(items)` returning a list of unique "
                "items preserving order. Give ONLY the code block, keeping it under 4 lines."
            ),
            target_hint="def dedup(items):\n    return list(dict.fromkeys(items))",
            verifier_spec={"required_substrings": ["def dedup", "return"]},
        ),
    ]

    return {
        "calibration_prose": calibration_prose,
        "heldout_prose": heldout_prose,
        "localization_dev": localization_dev,
        "heldout_test": heldout_test,
    }


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.search(r"```(?:json|python|py)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def verify_json_output(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Validate that model output contains parseable JSON satisfying schema/value constraints."""
    cleaned = _strip_code_fences(text)
    obj: Any = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
            except Exception as exc:
                return False, f"json_parse_error: {exc}"
        else:
            return False, "no_json_object"

    if not isinstance(obj, dict):
        return False, "json_not_object"

    for k in spec.get("required_keys", []):
        if k not in obj:
            return False, f"missing_key:{k}"

    type_map = {
        "str": str,
        "int": int,
        "bool": bool,
        "list": list,
        "dict": dict,
        "float": (int, float),
    }
    for k, t_name in spec.get("expected_types", {}).items():
        val = obj.get(k)
        if t_name == "int" and isinstance(val, bool):
            return False, f"wrong_type:{k}:bool_not_int"
        if not isinstance(val, type_map[t_name]):
            return False, f"wrong_type:{k}:got_{type(val).__name__}"

    for k, exp in spec.get("expected_values", {}).items():
        val = obj.get(k)
        if isinstance(exp, str) and isinstance(val, str):
            if val.strip().lower() != exp.strip().lower():
                return False, f"wrong_value:{k}={val}"
        elif val != exp:
            return False, f"wrong_value:{k}={val}"

    for parent_k, child_keys in spec.get("nested_keys", {}).items():
        sub = obj.get(parent_k)
        if not isinstance(sub, dict):
            return False, f"nested_not_dict:{parent_k}"
        for ck in child_keys:
            if ck not in sub:
                return False, f"missing_nested_key:{parent_k}.{ck}"

    return True, "ok"


def verify_arithmetic_output(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Validate integer output from arithmetic prompt."""
    expected = int(spec["expected_int"])
    cleaned = _strip_code_fences(text)
    ans_match = re.search(r"Answer:\s*(-?[\d,]+)", cleaned, flags=re.IGNORECASE)
    if ans_match:
        got = int(ans_match.group(1).replace(",", ""))
    else:
        nums = re.findall(r"-?\d+", cleaned.replace(",", ""))
        if not nums:
            return False, "no_integer_found"
        got = int(nums[-1])
    if got != expected:
        return False, f"wrong_int:got_{got}_exp_{expected}"
    return True, "ok"


def verify_python_output(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Validate syntactically valid Python code containing required constructs."""
    cleaned = _strip_code_fences(text)
    try:
        ast.parse(cleaned)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    for sub in spec.get("required_substrings", []):
        if sub not in cleaned:
            return False, f"missing_construct:{sub}"
    return True, "ok"


def verify_task_output(task: StructuredTask, output_text: str) -> tuple[bool, str]:
    if task.category == "json":
        return verify_json_output(output_text, task.verifier_spec)
    if task.category == "arithmetic":
        return verify_arithmetic_output(output_text, task.verifier_spec)
    if task.category == "python":
        return verify_python_output(output_text, task.verifier_spec)
    raise ValueError(f"Unknown task category: {task.category}")


def format_prompt_for_model(tokenizer: Any, prompt: str) -> str:
    """Apply chat template if tokenizer defines one, otherwise return plain prompt."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": "Follow the formatting constraints strictly."},
            {"role": "user", "content": prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def tokenize_texts(
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int = 256,
    batch_size: int = 4,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize texts into padded batches ready for forward passes."""
    if getattr(tokenizer, "pad_token_id", None) is None:
        if getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.pad_token_id = 0

    batches: list[dict[str, torch.Tensor]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        batches.append({k: v.to(device) for k, v in enc.items()})
    return batches


def tokenize_task_pairs(
    tokenizer: Any,
    tasks: list[StructuredTask],
    device: torch.device,
    max_length: int = 256,
    batch_size: int = 1,
) -> list[dict[str, torch.Tensor]]:
    """Build teacher-forced prompt+target batches with `target_mask` on target continuation tokens."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        tokenizer.pad_token_id = pad_id

    encoded_rows: list[tuple[list[int], list[bool]]] = []
    for task in tasks:
        prompt_text = format_prompt_for_model(tokenizer, task.prompt)
        full_text = prompt_text + task.target_hint
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        full_ids = tokenizer(
            full_text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )["input_ids"]

        # Logits at index t predict token t + 1; mask target prediction positions [len(prompt)-1 .. len(full)-2]
        seq_len = len(full_ids)
        target_mask = [False] * seq_len
        start_pos = max(0, len(prompt_ids) - 1)
        for pos in range(start_pos, max(start_pos, seq_len - 1)):
            target_mask[pos] = True
        if not any(target_mask) and seq_len > 0:
            target_mask[-1] = True
        encoded_rows.append((full_ids, target_mask))

    batches: list[dict[str, torch.Tensor]] = []
    bs = max(1, batch_size)
    for start in range(0, len(encoded_rows), bs):
        chunk = encoded_rows[start : start + bs]
        max_w = max(len(r[0]) for r in chunk)
        ids_mat: list[list[int]] = []
        attn_mat: list[list[int]] = []
        tmask_mat: list[list[bool]] = []
        for ids_row, mask_row in chunk:
            pad_n = max_w - len(ids_row)
            ids_mat.append(ids_row + [int(pad_id)] * pad_n)
            attn_mat.append([1] * len(ids_row) + [0] * pad_n)
            tmask_mat.append(mask_row + [False] * pad_n)

        batches.append(
            {
                "input_ids": torch.tensor(ids_mat, dtype=torch.long, device=device),
                "attention_mask": torch.tensor(attn_mat, dtype=torch.long, device=device),
                "target_mask": torch.tensor(tmask_mat, dtype=torch.bool, device=device),
            }
        )
    return batches


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor]],
) -> float:
    """Compute token-averaged causal language modeling perplexity across batches."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    try:
        for batch in batches:
            logits = forward_model(model, batch)
            input_ids = batch["input_ids"]
            attn = batch.get("attention_mask")
            if logits.shape[1] < 2:
                continue
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            if attn is not None:
                shift_mask = attn[:, 1:].bool()
            else:
                shift_mask = torch.ones_like(shift_labels, dtype=torch.bool)
            nll = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape_as(shift_labels)
            masked_nll = nll[shift_mask]
            total_nll += float(masked_nll.sum().item())
            total_tokens += int(masked_nll.numel())
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        return 1.0
    mean_nll = min(total_nll / total_tokens, 50.0)
    return float(math.exp(mean_nll))


@torch.no_grad()
def greedy_generate_text(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    """Deterministic greedy autoregressive generation compatible with SwitchableQuantLinear."""
    enc = tokenizer(prompt_text, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    if hasattr(model, "generate"):
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": pad_id,
        }
        if attn_mask is not None:
            gen_kwargs["attention_mask"] = attn_mask
        out_ids = model.generate(**gen_kwargs)
        new_tokens = out_ids[0, input_ids.shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    generated: list[int] = []
    cur_ids = input_ids
    for _ in range(max_new_tokens):
        logits = forward_model(model, {"input_ids": cur_ids})
        next_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        if eos_id is not None and next_tok == eos_id:
            break
        generated.append(next_tok)
        next_t = torch.tensor([[next_tok]], dtype=cur_ids.dtype, device=device)
        cur_ids = torch.cat([cur_ids, next_t], dim=-1)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    tokenizer: Any,
    prompt_texts: list[str],
    device: torch.device,
    max_new_tokens: int = 64,
    batch_size: int = 6,
) -> list[str]:
    """Batched deterministic greedy decoding with left padding for HF causal LMs."""
    if not prompt_texts:
        return []
    if not hasattr(model, "generate") or batch_size <= 1 or len(prompt_texts) == 1:
        return [
            greedy_generate_text(model, tokenizer, p, device=device, max_new_tokens=max_new_tokens)
            for p in prompt_texts
        ]

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
        tokenizer.pad_token_id = pad_id

    orig_side = getattr(tokenizer, "padding_side", "right")
    outputs: list[str] = []
    tokenizer.padding_side = "left"
    try:
        for i in range(0, len(prompt_texts), batch_size):
            chunk = prompt_texts[i : i + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc.get("attention_mask")
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": pad_id,
            }
            if attn_mask is not None:
                gen_kwargs["attention_mask"] = attn_mask.to(device)
            out_ids = model.generate(**gen_kwargs)
            prompt_w = input_ids.shape[1]
            for row_idx in range(out_ids.shape[0]):
                new_toks = out_ids[row_idx, prompt_w:]
                outputs.append(tokenizer.decode(new_toks, skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = orig_side

    return outputs


@torch.no_grad()
def evaluate_structured_tasks(
    model: nn.Module,
    tokenizer: Any,
    tasks: list[StructuredTask],
    device: torch.device,
    max_new_tokens: int = 64,
    batch_size: int = 6,
    custom_generator: Callable[[nn.Module, Any, StructuredTask], str] | None = None,
) -> dict[str, Any]:
    """Evaluate structured capabilities deterministically via greedy decoding."""
    was_training = model.training
    model.eval()
    results: list[TaskResult] = []
    by_cat: dict[str, dict[str, int]] = {}

    try:
        if custom_generator is not None:
            raw_outputs = [custom_generator(model, tokenizer, task) for task in tasks]
        else:
            formatted = [format_prompt_for_model(tokenizer, task.prompt) for task in tasks]
            raw_outputs = greedy_generate_batch(
                model,
                tokenizer,
                formatted,
                device=device,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
            )

        for task, out_text in zip(tasks, raw_outputs, strict=True):
            passed, reason = verify_task_output(task, out_text)
            preview = out_text.replace("\n", " ")[:140]
            results.append(
                TaskResult(
                    task_id=task.task_id,
                    category=task.category,
                    passed=passed,
                    reason=reason,
                    output_preview=preview,
                )
            )
            c = by_cat.setdefault(task.category, {"passed": 0, "total": 0})
            c["total"] += 1
            if passed:
                c["passed"] += 1
    finally:
        if was_training:
            model.train()

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    cat_rates = {
        cat: {
            "passed": counts["passed"],
            "total": counts["total"],
            "pass_rate": counts["passed"] / max(1, counts["total"]),
        }
        for cat, counts in by_cat.items()
    }
    return {
        "pass_rate": passed_count / max(1, total),
        "passed": passed_count,
        "total": total,
        "by_category": cat_rates,
        "results": [r.to_dict() for r in results],
    }
