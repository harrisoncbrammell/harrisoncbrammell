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
    "dark": {"ink": "#8b949e", "accent": "#58a6ff"},
    "light": {"ink": "#6e7781", "accent": "#0969da"},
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

        inner = ""
        if idx + 1 < total:
            inner = (
                f'<g transform="translate({radius:.3f}, 0)">'
                + _build(idx + 1, k, world_deg0)
                + "</g>"
            )
        else:
            inner = (
                f'<circle cx="{radius:.3f}" cy="0" r="3" fill="{palette["accent"]}" />'
            )

        return (
            "<g>"
            f'<animateTransform attributeName="transform" type="rotate" '
            f'from="{rel_from:.3f} 0 0" to="{rel_to:.3f} 0 0" '
            f'dur="{dur_s:.1f}s" repeatCount="indefinite" />'
            f'<circle r="{radius:.3f}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.45" />'
            f'<line x2="{radius:.3f}" stroke="{palette["ink"]}" stroke-width="1.2" stroke-linecap="round" />'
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


def render_stage(
    signal: list[int],
    num_modes: int,
    palette: dict[str, str],
    scale: float,
    dur_s: float,
    cx: float,
    cy: float,
    wave_x0: float,
    wave_w: float,
) -> str:
    """Circles, projection line, reconstructed wave and pen for one circle count."""
    _, modes, _ = compute_dft_modes(signal, num_modes)

    # Two periods over v in [-1, 1] so the scroll is seamless
    samples = 416
    pts = []
    for i in range(samples + 1):
        v = -1.0 + 2.0 * i / samples
        _, py = eval_epicycle(v, cx, cy, modes, scale)
        pts.append(f"{wave_x0 - v * wave_w:.2f},{py:.2f}")

    tips = [eval_epicycle(i / 160, cx, cy, modes, scale) for i in range(161)]
    x_str = ";".join(f"{x:.2f}" for x, _ in tips)
    y_str = ";".join(f"{y:.2f}" for _, y in tips)
    x0, y0 = tips[0]
    timing = f'dur="{dur_s:.1f}s" repeatCount="indefinite"'

    return f'''<g transform="translate({cx:.1f}, {cy:.1f})">{build_nested_phasors_svg(modes, scale, dur_s, palette)}</g>
  <line x1="{x0:.2f}" y1="{y0:.2f}" x2="{wave_x0:.1f}" y2="{y0:.2f}" stroke="{palette["ink"]}" stroke-opacity="0.5">
    <animate attributeName="x1" values="{x_str}" {timing} />
    <animate attributeName="y1" values="{y_str}" {timing} />
    <animate attributeName="y2" values="{y_str}" {timing} />
  </line>
  <g clip-path="url(#wave-clip)">
    <path d="M {" L ".join(pts)}" fill="none" stroke="{palette["accent"]}" stroke-width="2" stroke-linejoin="round">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="{wave_w:.2f} 0" {timing} />
    </path>
  </g>
  <circle cx="{wave_x0:.1f}" cy="{y0:.2f}" r="3" fill="{palette["accent"]}">
    <animate attributeName="cy" values="{y_str}" {timing} />
  </circle>'''


def render_svg(
    signal: list[int],
    username: str,
    theme_name: str,
    num_modes: int,
    source_tag: str,
) -> str:
    palette = THEMES[theme_name]
    width, cx = 860, 90.0
    wave_x0, wave_w = 215.0, 635.0
    dur_s = 8.0

    mean = sum(signal) / len(signal)
    peak = max(signal)
    _, modes, _ = compute_dft_modes(signal, num_modes)
    # Circles and wave share one scale: fit the peak week and the circles' full reach
    reach = max(
        abs(eval_epicycle(u / 160, 0, 0, modes[:i], 1.0)[1]) + modes[i][1]
        for u in range(161)
        for i in range(len(modes))
    )
    scale = min(150.0 / max(peak, 1), 100.0 / max(reach, 1.0))
    cy = max(30.0 + (peak - mean) * scale, reach * scale + 4.0)
    bottom = max(cy + mean * scale + 36.0, cy + reach * scale)
    height = round(bottom + 32.0)

    def y_of(commits: float) -> float:
        return cy - (commits - mean) * scale

    raw_pts = []
    for i in range(209):
        v = -1.0 + i / 104
        raw_pts.append(f"{wave_x0 - v * wave_w:.2f},{eval_raw_interpolated(v, signal, mean, cy, scale):.2f}")

    # Build-up: same data drawn with 1, 3, then all circles, one loop each
    counts = sorted({min(c, num_modes) for c in (1, 3, num_modes)})
    total = dur_s * len(counts)
    stages = []
    for i, count in enumerate(counts):
        show = ";".join("1" if j == i else "0" for j in range(len(counts)))
        label = f"{count} circle" + ("s" if count > 1 else "")
        stages.append(
            f'<g opacity="{1 if i == len(counts) - 1 else 0}">'
            f'<animate attributeName="opacity" values="{show}" calcMode="discrete" '
            f'dur="{total:.1f}s" repeatCount="indefinite" />'
            f'{render_stage(signal, count, palette, scale, dur_s, cx, cy, wave_x0, wave_w)}'
            f'<text x="{cx}" y="{height - 8}" text-anchor="middle">{label}</text></g>'
        )

    base = y_of(0)
    top = y_of(peak)
    right = wave_x0 + wave_w
    # Never pass the offline fallback off as real commits
    note = "" if source_tag == "live" else (
        f'<text x="{right}" y="{height - 8}" text-anchor="end">sample data</text>'
    )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Spinning circles redrawing {username}'s weekly GitHub commits" fill="{palette["ink"]}" font-family="sans-serif" font-size="12">
  <clipPath id="wave-clip">
    <rect x="{wave_x0:.1f}" width="{wave_w:.1f}" height="{height}" />
  </clipPath>

  <path d="M {wave_x0} {top - 8:.1f} V {base:.1f} H {right}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.6" />
  <text x="{wave_x0 - 6}" y="{top + 4:.1f}" text-anchor="end">{peak}</text>
  <text x="{wave_x0 - 6}" y="{base + 4:.1f}" text-anchor="end">0</text>
  <text x="{wave_x0 + 8}" y="{top - 8:.1f}">commits per week</text>
  <text x="{wave_x0 + wave_w / 2}" y="{base + 30:.1f}" text-anchor="middle">time (one pass = 52 weeks)</text>

  <g clip-path="url(#wave-clip)">
    <path d="M {" L ".join(raw_pts)}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.5">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="{wave_w:.2f} 0" dur="{dur_s:.1f}s" repeatCount="indefinite" />
    </path>
  </g>

  {"".join(stages)}

  <text x="{width / 2}" y="{height - 8}" text-anchor="middle" font-family="serif" font-style="italic" font-size="15">commits(t) ≈ mean + Σₖ Aₖ cos(2πkt / 52 + φₖ)</text>
  {note}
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
