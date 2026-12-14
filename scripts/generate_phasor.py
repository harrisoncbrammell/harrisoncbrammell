#!/usr/bin/env python3
"""Generate an animated Fourier-epicycle SVG from GitHub commit activity.

Fetches 52 weeks of GitHub contribution data via the GraphQL API (or uses a
provided JSON / built-in sample when run offline), computes the Discrete Fourier
Transform of the weekly commit time series, and emits light/dark theme SVGs
using pure SMIL animations (no JavaScript, safe for GitHub READMEs).
"""

from __future__ import annotations

import argparse
import cmath
import datetime as dt
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

GRAPHQL_ENDPOINT = "https://api.github.com/graphql"

GRAPHQL_QUERY = """
query($login: String!, $from: DateTime!, $to: DateTime!) {
  user(login: $login) {
    contributionsCollection(from: $from, to: $to) {
      contributionCalendar {
        totalContributions
        weeks {
          firstDay
          contributionDays {
            date
            contributionCount
          }
        }
      }
    }
  }
}
"""

THEMES = {
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#11161f",
        "border": "#262c36",
        "grid": "#1c222d",
        "axis": "#303846",
        "text_primary": "#e6edf3",
        "text_muted": "#8b949e",
        "ring": "#30363d",
        "ring_major": "#3d4654",
        "arm": "#79c0ff",
        "arm_minor": "#388bfd",
        "tip": "#ffa657",
        "proj": "#58a6ff",
        "raw": "#6e7681",
        "wave": "#58a6ff",
        "wave_glow": "#58a6ff",
        "fill_top": "#58a6ff",
        "accent_badge": "#1f6feb",
    },
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f6f8fa",
        "border": "#d0d7de",
        "grid": "#eaeef2",
        "axis": "#afb8c1",
        "text_primary": "#1f2328",
        "text_muted": "#59636e",
        "ring": "#d8dee4",
        "ring_major": "#afb8c1",
        "arm": "#0969da",
        "arm_minor": "#54aeff",
        "tip": "#cf222e",
        "proj": "#0969da",
        "raw": "#8c959f",
        "wave": "#0969da",
        "wave_glow": "#0969da",
        "fill_top": "#0969da",
        "accent_badge": "#0969da",
    },
}


def sample_weekly_series() -> tuple[list[int], str]:
    """Fallback 52-week realistic engineering commit cadence for offline preview."""
    base = [
        4, 7, 12, 9, 3, 6, 15, 22, 18, 11, 5, 8, 14,
        19, 27, 16, 9, 4, 11, 24, 31, 19, 13, 7, 10, 15,
        8, 5, 17, 29, 21, 14, 12, 6, 9, 20, 26, 18, 11,
        14, 22, 34, 25, 16, 8, 12, 19, 15, 10, 13, 21, 17,
    ]
    return base, "sample"


def fetch_github_weekly_commits(username: str, token: str) -> tuple[list[int], str]:
    """Fetch the last 52 full weeks of contribution counts from GitHub GraphQL."""
    now = dt.datetime.now(dt.timezone.utc)
    start = now - dt.timedelta(days=364)
    payload = json.dumps(
        {
            "query": GRAPHQL_QUERY,
            "variables": {
                "login": username,
                "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "to": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        GRAPHQL_ENDPOINT,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "phasor-readme-generator",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if "errors" in data:
        raise RuntimeError(f"GitHub GraphQL error: {data['errors']}")

    weeks = data["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    weekly_totals = [
        sum(day["contributionCount"] for day in week["contributionDays"])
        for week in weeks
    ]
    if len(weekly_totals) > 52:
        weekly_totals = weekly_totals[-52:]
    return weekly_totals, "live"


def compute_dft_modes(
    signal: list[int], num_modes: int
) -> tuple[float, list[tuple[int, float, float]], float]:
    """Return (mean, sorted [(k, amp, phase_rad), ...], captured_energy_pct)."""
    n = len(signal)
    mean = sum(signal) / n
    centered = [v - mean for v in signal]

    modes: list[tuple[int, float, float, float]] = []
    total_ac_energy = 0.0

    max_k = n // 2
    for k in range(1, max_k + 1):
        coeff = sum(
            centered[idx] * cmath.exp(-2j * math.pi * k * idx / n)
            for idx in range(n)
        ) / n
        if n % 2 == 0 and k == max_k:
            amp = abs(coeff)
            energy = amp * amp
        else:
            amp = 2.0 * abs(coeff)
            energy = 0.5 * amp * amp
        total_ac_energy += energy
        phase = cmath.phase(coeff)
        modes.append((k, amp, phase, energy))

    # Largest radius first so epicycle circles nest cleanly
    modes.sort(key=lambda item: item[1], reverse=True)
    selected = modes[:num_modes]

    captured_energy = sum(item[3] for item in selected)
    energy_pct = (
        100.0 * captured_energy / total_ac_energy if total_ac_energy > 1e-12 else 100.0
    )
    return mean, [(k, amp, phase) for k, amp, phase, _ in selected], energy_pct


def build_nested_phasors_svg(
    modes: list[tuple[int, float, float]],
    scale: float,
    dur_s: float,
    palette: dict[str, str],
) -> str:
    """Build nested <g> SMIL rotation elements from outermost to innermost harmonic."""
    total = len(modes)

    def _build(idx: int, prev_k: int, prev_deg: float) -> str:
        k, amp, phase_rad = modes[idx]
        radius = amp * scale
        world_deg0 = math.degrees(phase_rad) - 90.0
        rel_from = world_deg0 - prev_deg
        rel_to = rel_from + 360.0 * (k - prev_k)

        ring_stroke = palette["ring_major"] if idx < 3 else palette["ring"]
        ring_opacity = f"{max(0.28, 0.80 - idx * 0.045):.2f}"
        arm_stroke = palette["arm"] if idx < 4 else palette["arm_minor"]
        arm_width = f"{max(1.0, 2.0 - idx * 0.08):.2f}"

        inner = ""
        if idx + 1 < total:
            inner = (
                f'<g transform="translate({radius:.3f}, 0)">'
                + _build(idx + 1, k, world_deg0)
                + "</g>"
            )
        else:
            inner = (
                f'<circle cx="{radius:.3f}" cy="0" r="3.6" '
                f'fill="{palette["tip"]}" />'
                f'<circle cx="{radius:.3f}" cy="0" r="6.5" '
                f'fill="{palette["tip"]}" fill-opacity="0.22" />'
            )

        return (
            "<g>"
            f'<animateTransform attributeName="transform" type="rotate" '
            f'from="{rel_from:.3f} 0 0" to="{rel_to:.3f} 0 0" '
            f'dur="{dur_s:.1f}s" repeatCount="indefinite" />'
            f'<circle cx="0" cy="0" r="{radius:.3f}" fill="none" '
            f'stroke="{ring_stroke}" stroke-width="1" stroke-opacity="{ring_opacity}" />'
            f'<line x1="0" y1="0" x2="{radius:.3f}" y2="0" '
            f'stroke="{arm_stroke}" stroke-width="{arm_width}" stroke-linecap="round" />'
            f'<circle cx="0" cy="0" r="1.6" fill="{arm_stroke}" fill-opacity="0.8" />'
            f"{inner}"
            "</g>"
        )

    if not modes:
        return ""
    return _build(0, 0, 0.0)


def eval_epicycle(
    u: float,
    cx: float,
    cy: float,
    modes: list[tuple[int, float, float]],
    scale: float,
) -> tuple[float, float]:
    """Exact world (x, y) of the final phasor tip at normalized time u in [0, 1]."""
    x = cx
    y = cy
    for k, amp, phase_rad in modes:
        r = amp * scale
        theta = 2.0 * math.pi * k * u + phase_rad - math.pi / 2.0
        x += r * math.cos(theta)
        y += r * math.sin(theta)
    return x, y


def eval_raw_interpolated(
    u: float, signal: list[int], mean: float, cy: float, scale: float
) -> float:
    """Periodic linear interpolation of the raw 52-week signal in screen y."""
    n = len(signal)
    pos = (u % 1.0) * n
    i0 = int(math.floor(pos)) % n
    i1 = (i0 + 1) % n
    frac = pos - math.floor(pos)
    val = signal[i0] * (1.0 - frac) + signal[i1] * frac
    return cy - (val - mean) * scale


def render_svg(
    signal: list[int],
    username: str,
    theme_name: str,
    num_modes: int,
    source_tag: str,
) -> str:
    palette = THEMES[theme_name]
    width, height = 860, 290
    cx, cy = 160.0, 152.0
    wave_x0, wave_w = 330.0, 505.0
    dur_s = 16.0

    mean, modes, energy_pct = compute_dft_modes(signal, num_modes)

    # Scale so the epicycle stack + waveform fit comfortably below the legend
    max_amp_sum = sum(amp for _, amp, _ in modes)
    max_dev = max(max((abs(v - mean) for v in signal), default=1.0), 1.0)
    scale_epicycle = 74.0 / max(max_amp_sum, 1.0)
    scale_wave = 62.0 / max_dev
    scale = min(scale_epicycle, scale_wave)

    # Pre-sample waveforms over v in [-1.0, 1.0] (2 full periods for seamless scroll)
    samples_per_period = 208
    total_samples = samples_per_period * 2
    rec_pts: list[str] = []
    raw_pts: list[str] = []
    for i in range(total_samples + 1):
        v = -1.0 + (2.0 * i / total_samples)
        px = wave_x0 - v * wave_w
        _, py_rec = eval_epicycle(v, cx, cy, modes, scale)
        py_raw = eval_raw_interpolated(v, signal, mean, cy, scale)
        rec_pts.append(f"{px:.2f},{py_rec:.2f}")
        raw_pts.append(f"{px:.2f},{py_raw:.2f}")

    rec_path = "M " + " L ".join(rec_pts)
    raw_path = "M " + " L ".join(raw_pts)

    # Closed area under reconstructed curve for subtle oscilloscope fill
    area_pts = [f"{wave_x0 + wave_w:.2f},{cy:.2f}"] + rec_pts + [f"{wave_x0 - wave_w:.2f},{cy:.2f}"]
    area_path = "M " + " L ".join(area_pts) + " Z"

    # Keyframes for horizontal projection line + pen dot
    kf_count = 160
    x1_vals: list[str] = []
    y_vals: list[str] = []
    for i in range(kf_count + 1):
        u = i / kf_count
        xt, yt = eval_epicycle(u, cx, cy, modes, scale)
        x1_vals.append(f"{xt:.2f}")
        y_vals.append(f"{yt:.2f}")
    x1_str = ";".join(x1_vals)
    y_str = ";".join(y_vals)

    nested_phasors = build_nested_phasors_svg(modes, scale, dur_s, palette)

    # Vertical weekly gridlines in the scope viewport
    grid_lines = []
    for i in range(1, 8):
        gx = wave_x0 + (wave_w * i / 8.0)
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="54" x2="{gx:.1f}" y2="250" '
            f'stroke="{palette["grid"]}" stroke-width="1" />'
        )
    for dy in (-52, -26, 26, 52):
        gy = cy + dy
        grid_lines.append(
            f'<line x1="{wave_x0:.1f}" y1="{gy:.1f}" x2="{wave_x0 + wave_w:.1f}" y2="{gy:.1f}" '
            f'stroke="{palette["grid"]}" stroke-width="1" />'
        )

    total_commits = sum(signal)
    peak_week = max(signal)
    updated_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    status_label = "LIVE" if source_tag == "live" else "PREVIEW"

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Fourier epicycle decomposition of {username} GitHub commits">
  <defs>
    <clipPath id="scope-clip">
      <rect x="{wave_x0:.1f}" y="52" width="{wave_w:.1f}" height="200" rx="4" />
    </clipPath>
    <linearGradient id="wave-fill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{palette["fill_top"]}" stop-opacity="0.22" />
      <stop offset="100%" stop-color="{palette["fill_top"]}" stop-opacity="0.01" />
    </linearGradient>
    <filter id="soft-glow" filterUnits="userSpaceOnUse" x="0" y="0" width="{width}" height="{height}">
      <feGaussianBlur stdDeviation="2.2" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <!-- Outer card -->
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12"
        fill="{palette["bg"]}" stroke="{palette["border"]}" />

  <!-- Scope inner viewport -->
  <rect x="{wave_x0:.1f}" y="52" width="{wave_w:.1f}" height="200" rx="6"
        fill="{palette["panel_bg"]}" stroke="{palette["border"]}" />

  <!-- Header -->
  <text x="24" y="31" fill="{palette["text_primary"]}"
        font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
        font-size="12" font-weight="600" letter-spacing="0.8">
    DFT PHASOR RECONSTRUCTION · @{username.upper()}
  </text>
  <text x="{width - 24}" y="31" text-anchor="end" fill="{palette["text_muted"]}"
        font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
        font-size="11" letter-spacing="0.4">
    N = {len(signal)} WKS  ·  K = {len(modes)} MODES  ·  {energy_pct:.1f}% ENERGY  ·  {status_label}
  </text>

  <!-- Left phasor crosshairs -->
  <line x1="40" y1="{cy:.1f}" x2="280" y2="{cy:.1f}"
        stroke="{palette["grid"]}" stroke-width="1" stroke-dasharray="3 3" />
  <line x1="{cx:.1f}" y1="58" x2="{cx:.1f}" y2="246"
        stroke="{palette["grid"]}" stroke-width="1" stroke-dasharray="3 3" />

  <!-- Right scope grid & mean axis -->
  {"".join(grid_lines)}
  <line x1="{wave_x0:.1f}" y1="{cy:.1f}" x2="{wave_x0 + wave_w:.1f}" y2="{cy:.1f}"
        stroke="{palette["axis"]}" stroke-width="1" stroke-dasharray="4 4" />

  <!-- Nested rotating phasor epicycles -->
  <g transform="translate({cx:.1f}, {cy:.1f})">
    {nested_phasors}
  </g>

  <!-- Live projection bridge from tip to scope pen -->
  <line x1="{x1_vals[0]}" y1="{y_vals[0]}" x2="{wave_x0:.1f}" y2="{y_vals[0]}"
        stroke="{palette["proj"]}" stroke-width="1.2" stroke-opacity="0.65" stroke-dasharray="4 3">
    <animate attributeName="x1" values="{x1_str}" dur="{dur_s:.1f}s" repeatCount="indefinite" />
    <animate attributeName="y1" values="{y_str}" dur="{dur_s:.1f}s" repeatCount="indefinite" />
    <animate attributeName="y2" values="{y_str}" dur="{dur_s:.1f}s" repeatCount="indefinite" />
  </line>

  <!-- Scrolling time-domain waveform -->
  <g clip-path="url(#scope-clip)">
    <g>
      <animateTransform attributeName="transform" type="translate"
                        from="0 0" to="{wave_w:.2f} 0"
                        dur="{dur_s:.1f}s" repeatCount="indefinite" />
      <path d="{area_path}" fill="url(#wave-fill)" />
      <path d="{raw_path}" fill="none" stroke="{palette["raw"]}"
            stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="2.5 3" />
      <path d="{rec_path}" fill="none" stroke="{palette["wave"]}"
            stroke-width="2.1" stroke-linejoin="round" filter="url(#soft-glow)" />
    </g>
  </g>

  <!-- Scope pen dot at x = wave_x0 -->
  <circle cx="{wave_x0:.1f}" cy="{y_vals[0]}" r="3.6" fill="{palette["wave"]}">
    <animate attributeName="cy" values="{y_str}" dur="{dur_s:.1f}s" repeatCount="indefinite" />
  </circle>
  <circle cx="{wave_x0:.1f}" cy="{y_vals[0]}" r="7.0" fill="{palette["wave"]}" fill-opacity="0.22">
    <animate attributeName="cy" values="{y_str}" dur="{dur_s:.1f}s" repeatCount="indefinite" />
  </circle>

  <!-- Scope legend -->
  <text x="{wave_x0 + 12:.1f}" y="70" fill="{palette["text_muted"]}"
        font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
        font-size="10">
    ─── RECONSTRUCTED (K={len(modes)})    --- RAW COMMITS/WK
  </text>

  <!-- Footer -->
  <text x="24" y="{height - 15}" fill="{palette["text_muted"]}"
        font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
        font-size="10.5">
    x(t) = μ + Σ 2|Xₖ| cos(2πkt/T + ∠Xₖ)
  </text>
  <text x="{width - 24}" y="{height - 15}" text-anchor="end" fill="{palette["text_muted"]}"
        font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
        font-size="10.5">
    52W TOTAL: {total_commits}  ·  MEAN: {mean:.1f}/WK  ·  PEAK: {peak_week}/WK  ·  {updated_str}
  </text>
</svg>
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DFT phasor SVG from GitHub commits.")
    parser.add_argument("--username", default="harrisoncbrammell")
    parser.add_argument("--modes", type=int, default=12, help="Number of DFT harmonics (K)")
    parser.add_argument("--out-dir", default="assets")
    parser.add_argument("--demo", action="store_true", help="Force offline sample data")
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not args.demo and token:
        try:
            signal, source_tag = fetch_github_weekly_commits(args.username, token)
        except (urllib.error.URLError, RuntimeError, KeyError) as exc:
            print(f"Warning: GitHub fetch failed ({exc}); falling back to sample series.")
            signal, source_tag = sample_weekly_series()
    else:
        signal, source_tag = sample_weekly_series()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for theme_name in ("dark", "light"):
        svg = render_svg(signal, args.username, theme_name, args.modes, source_tag)
        out_path = out_dir / f"phasor-{theme_name}.svg"
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({len(svg)} bytes, source={source_tag})")


if __name__ == "__main__":
    main()
