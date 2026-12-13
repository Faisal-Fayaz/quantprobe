"""Generate clean SVG figures from published benchmark JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STRAT_COLORS = {
    "quantprobe": "#10b981",
    "first_last": "#3b82f6",
    "weight_mse": "#f59e0b",
    "random": "#ef4444",
}

STRAT_LABELS = {
    "quantprobe": "quantprobe (sensitivity)",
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
        f'<text x="{pad_l}" y="28" fill="#e6edf3" font-family="ui-sans-serif, system-ui, sans-serif" font-size="16" font-weight="600">{title}</text>',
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

    # Legend top-right
    lx = W - pad_r - 195
    ly = pad_t + 8
    parts.append(
        f'<rect x="{lx - 10}" y="{ly - 12}" width="198" height="{len(strategies) * 20 + 14}" rx="6" fill="#161b22" stroke="#30363d"/>'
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


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "benchmarks" / "results"
    fig_dir = root / "docs" / "figures"

    # Synthetic figure if present
    syn_report_candidates = list(res_dir.glob("published_*.json"))
    for p in syn_report_candidates:
        if "synthetic_scorecard" in p.name or "real_summary" in p.name:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        opt = data.get("optimization", {})
        loc = data.get("localization", {})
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
            )
            render_pareto_svg(
                opt["points"],
                opt["strategies"],
                f"{tag}: Surgical Mixed-Precision vs Baselines (Held-Out KL)",
                "heldout_kl",
                "Held-Out KL Divergence (lower = better)",
                fig_dir / f"pareto_kl_{tag}.svg",
                as_percent=False,
            )
        if loc.get("layer_summary"):
            render_layer_sensitivity_svg(
                loc["layer_summary"],
                f"{tag}: Per-Layer Quantization Fault Sensitivity",
                fig_dir / f"layers_{tag}.svg",
            )


if __name__ == "__main__":
    main()
