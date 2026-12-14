"""Generate clean SVG figures from published benchmark JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STRAT_COLORS = {
    "quantprobe": "#10b981",
    "quantprobe_multitier": "#10b981",
    "quantprobe_greedy": "#2dd4bf",
    "quantprobe_binary": "#60a5fa",
    "mse_multitier": "#f59e0b",
    "uniform_int4": "#94a3b8",
    "first_last": "#3b82f6",
    "weight_mse": "#f59e0b",
    "random": "#ef4444",
}

STRAT_LABELS = {
    "quantprobe": "quantprobe (KL knapsack)",
    "quantprobe_multitier": "quantprobe (multi-tier KL)",
    "quantprobe_greedy": "quantprobe (greedy dev)",
    "quantprobe_binary": "quantprobe (binary int3+fp16)",
    "mse_multitier": "local-MSE multi-tier (EXL2-style)",
    "uniform_int4": "uniform INT4 baseline",
    "first_last": "first/last heuristic",
    "weight_mse": "weight-MSE",
    "random": "random",
}


def render_pareto_svg(
    points: list[dict[str, Any]],
    strategies: list[str],
    title: str,
    y_key: str,
    y_label: str,
    out_path: Path,
    as_percent: bool = True,
    ref_baseline: dict[str, Any] | None = None,
) -> None:
    W, H = 760, 400
    pad_l, pad_r, pad_t, pad_b = 76, 30, 48, 62

    valid_pts = [p for p in points if p.get(y_key) is not None]
    if not valid_pts:
        return

    xs = [float(p["effective_bpw"]) for p in valid_pts]
    ys = [float(p[y_key]) for p in valid_pts]
    x_min, x_max = min(xs), max(xs)
    if abs(x_max - x_min) < 1e-6:
        x_max = x_min + 1.0

    y_min = 0.0
    y_max = 1.0 if as_percent else max(max(ys) * 1.12, 1e-4)

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * (W - pad_l - pad_r)

    def sy(y: float) -> float:
        return H - pad_b - ((y - y_min) / (y_max - y_min)) * (H - pad_t - pad_b)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="{pad_l}" y="28" fill="#e6edf3" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="600">{title}</text>',
    ]

    for i in range(5):
        gy = pad_t + (i / 4.0) * (H - pad_t - pad_b)
        val = y_max - (i / 4.0) * (y_max - y_min)
        lbl = f"{val * 100:.0f}%" if as_percent else f"{val:.2f}"
        parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W - pad_r}" y2="{gy:.1f}" stroke="#21262d" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{gy + 4:.1f}" text-anchor="end" fill="#8b949e" font-family="ui-monospace, monospace" font-size="11">{lbl}</text>'
        )

    for i in range(5):
        gx = pad_l + (i / 4.0) * (W - pad_l - pad_r)
        val = x_min + (i / 4.0) * (x_max - x_min)
        parts.append(
            f'<text x="{gx:.1f}" y="{H - pad_b + 20}" text-anchor="middle" fill="#8b949e" font-family="ui-monospace, monospace" font-size="11">{val:.1f} bpw</text>'
        )

    parts.append(
        f'<text x="{(pad_l + W - pad_r) / 2:.1f}" y="{H - 14}" text-anchor="middle" fill="#8b949e" font-family="ui-sans-serif, sans-serif" font-size="12">Effective Bits-Per-Weight (lower = smaller model)</text>'
    )
    parts.append(
        f'<text x="20" y="{(pad_t + H - pad_b) / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {(pad_t + H - pad_b) / 2:.1f})" fill="#8b949e" font-family="ui-sans-serif, sans-serif" font-size="12">{y_label}</text>'
    )

    for st in strategies:
        s_pts = sorted(
            [p for p in valid_pts if p["strategy"] == st],
            key=lambda p: float(p["effective_bpw"]),
        )
        if not s_pts:
            continue
        color = STRAT_COLORS.get(st, "#a78bfa")
        d = " ".join(
            f"{'M' if idx == 0 else 'L'}{sx(float(p['effective_bpw'])):.1f},{sy(float(p[y_key])):.1f}"
            for idx, p in enumerate(s_pts)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        for p in s_pts:
            parts.append(
                f'<circle cx="{sx(float(p["effective_bpw"])):.1f}" cy="{sy(float(p[y_key])):.1f}" r="4.5" fill="{color}"/>'
            )

    if ref_baseline and ref_baseline.get(y_key) is not None:
        rx = sx(float(ref_baseline["effective_bpw"]))
        ry = sy(float(ref_baseline[y_key]))
        parts.append(
            f'<polygon points="{rx:.1f},{ry - 6:.1f} {rx + 6:.1f},{ry:.1f} {rx:.1f},{ry + 6:.1f} {rx - 6:.1f},{ry:.1f}" fill="#e2e8f0" stroke="#0d1117" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{rx + 9:.1f}" y="{ry + 4:.1f}" fill="#e2e8f0" font-family="ui-sans-serif, sans-serif" font-size="11">Uniform INT4</text>'
        )

    # Pick the corner legend box that has zero/fewest collisions with plotted points
    leg_w = 246
    leg_h = len(strategies) * 20 + 14
    plotted = [(sx(float(p["effective_bpw"])), sy(float(p[y_key]))) for p in valid_pts]
    candidates = (
        [
            (pad_l + 20, pad_t + 8),
            (W - pad_r - leg_w + 4, H - pad_b - leg_h - 4),
            (W - pad_r - leg_w + 4, pad_t + 8),
            (pad_l + 20, H - pad_b - leg_h - 4),
        ]
        if as_percent
        else [
            (W - pad_r - leg_w + 4, pad_t + 8),
            (pad_l + 20, pad_t + 8),
            (W - pad_r - leg_w + 4, H - pad_b - leg_h - 4),
            (pad_l + 20, H - pad_b - leg_h - 4),
        ]
    )

    def _hits(cand: tuple[float, float]) -> int:
        bx, by = cand[0] - 10, cand[1] - 12
        return sum(
            1
            for px, py in plotted
            if bx - 14 <= px <= bx + leg_w + 14 and by - 14 <= py <= by + leg_h + 14
        )

    lx, ly = min(candidates, key=_hits)
    parts.append(
        f'<rect x="{lx - 10}" y="{ly - 12}" width="{leg_w}" height="{leg_h}" rx="6" fill="#161b22" stroke="#30363d"/>'
    )
    for idx, st in enumerate(strategies):
        color = STRAT_COLORS.get(st, "#a78bfa")
        lbl = STRAT_LABELS.get(st, st)
        yy = ly + idx * 20 + 4
        parts.append(f'<circle cx="{lx}" cy="{yy - 4}" r="4.5" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 12}" y="{yy}" fill="#e6edf3" font-family="ui-sans-serif, sans-serif" font-size="11.5">{lbl}</text>'
        )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def render_layer_sensitivity_svg(
    layer_summary: list[dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    if not layer_summary:
        return
    W, H = 760, 320
    pad_l, pad_r, pad_t, pad_b = 70, 26, 44, 50
    max_s = max((float(x["total_kl_sensitivity"]) for x in layer_summary), default=1e-6)
    max_s = max(max_s * 1.1, 1e-6)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#e6edf3" font-family="ui-sans-serif, system-ui, sans-serif" font-size="15" font-weight="600">{title}</text>',
    ]

    n = len(layer_summary)
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    bar_w = max(4.0, (plot_w / max(1, n)) * 0.72)
    step = plot_w / max(1, n)

    for i in range(5):
        gy = pad_t + (i / 4.0) * plot_h
        val = max_s * (1.0 - i / 4.0)
        parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W - pad_r}" y2="{gy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" fill="#8b949e" font-family="ui-monospace, monospace" font-size="10.5">{val:.3f}</text>'
        )

    for idx, row in enumerate(layer_summary):
        v = float(row["total_kl_sensitivity"])
        bh = (v / max_s) * plot_h
        bx = pad_l + idx * step + (step - bar_w) / 2.0
        by = pad_t + plot_h - bh
        color = "#f97316" if v > 0.5 * max_s else "#38bdf8"
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>'
        )
        if n <= 16 or idx % max(1, n // 12) == 0 or idx == n - 1:
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{H - pad_b + 16}" text-anchor="middle" fill="#8b949e" font-family="ui-monospace, monospace" font-size="10">L{row["layer_idx"]}</text>'
            )

    parts.append(
        f'<text x="{(pad_l + W - pad_r) / 2:.1f}" y="{H - 12}" text-anchor="middle" fill="#8b949e" font-family="ui-sans-serif, sans-serif" font-size="12">Transformer Layer Index</text>'
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def render_tier_breakdown_svg(
    points: list[dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    tier_pts = [p for p in points if p.get("tier_breakdown")]
    if not tier_pts:
        return
    order = ["ref", "int8", "int4", "int3", "int2"]
    colors = {
        "ref": "#34d399",
        "int8": "#38bdf8",
        "int4": "#a78bfa",
        "int3": "#fbbf24",
        "int2": "#f87171",
    }
    W = 780
    row_h = 30
    pad_l, pad_r, pad_t, pad_b = 240, 125, 48, 36
    H = pad_t + pad_b + len(tier_pts) * row_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="22" y="28" fill="#e6edf3" font-family="ui-sans-serif, system-ui, sans-serif" font-size="15" font-weight="600">{title}</text>',
    ]
    bar_w = W - pad_l - pad_r
    for idx, p in enumerate(tier_pts):
        y = pad_t + idx * row_h
        lbl = f"{p['strategy']} ({float(p['effective_bpw']):.2f}b)"
        parts.append(
            f'<text x="{pad_l - 10}" y="{y + 15}" text-anchor="end" fill="#e6edf3" font-family="ui-monospace, monospace" font-size="11">{lbl}</text>'
        )
        cx = float(pad_l)
        tb = p["tier_breakdown"]
        for t in order:
            raw_v = tb.get(t, 0.0)
            frac = float(raw_v["weight_fraction"]) if isinstance(raw_v, dict) else float(raw_v)
            if frac <= 0.001:
                continue
            seg_w = frac * bar_w
            parts.append(
                f'<rect x="{cx:.1f}" y="{y + 2}" width="{seg_w:.1f}" height="18" fill="{colors[t]}"/>'
            )
            if seg_w >= 26:
                parts.append(
                    f'<text x="{cx + seg_w / 2:.1f}" y="{y + 15}" text-anchor="middle" fill="#0d1117" font-family="ui-monospace, monospace" font-size="10" font-weight="700">{t}</text>'
                )
            cx += seg_w
        metric = (
            f"{float(p['task_pass_rate']) * 100:.1f}% | KL {float(p['heldout_kl']):.2f}"
            if p.get("task_pass_rate") is not None
            else f"KL {float(p['heldout_kl']):.2f}"
        )
        parts.append(
            f'<text x="{pad_l + bar_w + 10}" y="{y + 15}" fill="#8b949e" font-family="ui-monospace, monospace" font-size="10.5">{metric}</text>'
        )

    lx = pad_l
    ly = H - 14
    for t in order:
        parts.append(f'<circle cx="{lx}" cy="{ly - 4}" r="4.5" fill="{colors[t]}"/>')
        parts.append(
            f'<text x="{lx + 10}" y="{ly}" fill="#e6edf3" font-family="ui-monospace, monospace" font-size="11">{t.upper()}</text>'
        )
        lx += 70
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "benchmarks" / "results"
    fig_dir = root / "docs" / "figures"

    # Synthetic & real-model benchmark figures
    syn_report_candidates = list(res_dir.glob("published_*.json"))
    for p in syn_report_candidates:
        if "summary" in p.name or "synthetic_scorecard" in p.name or "real_summary" in p.name:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        opt = data.get("optimization", {})
        loc = data.get("localization", {})
        ref_bl = data.get("uniform_int4_baseline")
        tag = data.get("tag") or p.stem.replace("published_", "")
        if opt.get("points"):
            render_pareto_svg(
                opt["points"],
                opt["strategies"],
                f"{tag}: Surgical Mixed-Precision vs Baselines (Task Pass Rate)",
                "task_pass_rate",
                "Held-Out Structured Task Pass Rate",
                fig_dir / f"pareto_task_{tag}.svg",
                as_percent=True,
                ref_baseline=ref_bl,
            )
            render_pareto_svg(
                opt["points"],
                opt["strategies"],
                f"{tag}: Surgical Mixed-Precision vs Baselines (Held-Out KL)",
                "heldout_kl",
                "Held-Out KL Divergence (lower = better)",
                fig_dir / f"pareto_kl_{tag}.svg",
                as_percent=False,
                ref_baseline=ref_bl,
            )
            render_tier_breakdown_svg(
                opt["points"],
                f"{tag}: Multi-Tier Bitwidth Allocation",
                fig_dir / f"tiers_{tag}.svg",
            )
        if loc.get("layer_summary"):
            render_layer_sensitivity_svg(
                loc["layer_summary"],
                f"{tag}: Per-Layer Quantization Fault Sensitivity",
                fig_dir / f"layers_{tag}.svg",
            )


if __name__ == "__main__":
    main()
