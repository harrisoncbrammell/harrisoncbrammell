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

# "colors" are assigned strongest frequency first; each circle and its bar match
THEMES = {
    "dark": {"ink": "#8b949e", "line": "#e6edf3", "colors": (
        "#ff6b6b", "#3fb950", "#58a6ff", "#f0b429", "#bc8cff", "#39c5cf",
        "#ff8c42", "#f778ba", "#a3d94f", "#8c9eff", "#d4a27f", "#2dd4a7")},
    "light": {"ink": "#6e7781", "line": "#1f2328", "colors": (
        "#d1242f", "#1a7f37", "#0969da", "#b08800", "#8250df", "#0f7c86",
        "#e3650a", "#bf3989", "#5a8a00", "#4b5bd6", "#8a5a3b", "#00916e")},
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

        color = palette["colors"][idx % len(palette["colors"])]
        inner = ""
        if idx + 1 < total:
            inner = (
                f'<g transform="translate({radius:.3f}, 0)">'
                + _build(idx + 1, k, world_deg0)
                + "</g>"
            )
        else:
            inner = (
                f'<circle cx="{radius:.3f}" cy="0" r="3" fill="{palette["line"]}" />'
            )

        return (
            "<g>"
            f'<animateTransform attributeName="transform" type="rotate" '
            f'from="{rel_from:.3f} 0 0" to="{rel_to:.3f} 0 0" '
            f'dur="{dur_s:.1f}s" repeatCount="indefinite" />'
            f'<circle r="{radius:.3f}" fill="none" stroke="{color}" stroke-width="1.6" stroke-opacity="0.9" />'
            f'<line x2="{radius:.3f}" stroke="{color}" stroke-width="1.6" stroke-linecap="round" />'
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
    <path d="M {" L ".join(pts)}" fill="none" stroke="{palette["line"]}" stroke-width="2" stroke-linejoin="round">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="{wave_w:.2f} 0" {timing} />
    </path>
  </g>
  <circle cx="{wave_x0:.1f}" cy="{y0:.2f}" r="3" fill="{palette["line"]}">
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
    width, cx = 860, 140.0
    wave_x0, wave_w = 300.0, 550.0
    right = wave_x0 + wave_w
    dur_s = 8.0

    n = len(signal)
    mean = sum(signal) / n
    peak = max(signal)
    _, modes, _ = compute_dft_modes(signal, num_modes)
    # Circles and wave share one scale: fit the peak week and the circles' actual travel
    reach = max(
        abs(eval_epicycle(u / 160, 0, 0, modes[:i], 1.0)[1]) + modes[i][1]
        for u in range(161)
        for i in range(len(modes))
    )
    scale = min(220.0 / max(peak, 1), 130.0 / max(reach, 1.0))
    cy = max(114.0 + (peak - mean) * scale, 74.0 + reach * scale)
    base = cy + mean * scale
    top = cy - (peak - mean) * scale
    spec_base = base + 172.0
    height = round(max(spec_base + 36.0, cy + reach * scale + 8.0))

    _, spectrum, _ = compute_dft_modes(signal, n // 2)
    slot = wave_w / len(spectrum)
    tallest = max(max(amp for _, amp, _ in spectrum), 1e-9)

    def bar(k: int, amp: float, fill: str, opacity: float) -> str:
        h = 80.0 * amp / tallest
        return (
            f'<rect x="{wave_x0 + (k - 1) * slot + 3:.1f}" y="{spec_base - h:.1f}" '
            f'width="{slot - 6:.1f}" height="{h:.1f}" fill="{fill}" fill-opacity="{opacity}" />'
        )

    raw_pts = []
    for i in range(209):
        v = -1.0 + i / 104
        raw_pts.append(f"{wave_x0 - v * wave_w:.2f},{eval_raw_interpolated(v, signal, mean, cy, scale):.2f}")

    # Build-up: 1, 3, then all circles, one pass each
    counts = sorted({min(c, num_modes) for c in (1, 3, num_modes)})
    total = dur_s * len(counts)
    stages = []
    for i, count in enumerate(counts):
        values = ";".join("1" if j == i else "0" for j in range(len(counts)))
        label = f"{count} circle" + ("s" if count > 1 else "")
        energy = compute_dft_modes(signal, count)[2]
        lit = "".join(
            bar(k, amp, palette["colors"][rank % len(palette["colors"])], 1)
            for rank, (k, amp, _) in enumerate(spectrum[:count])
        )
        stages.append(
            f'<g opacity="{1 if i == len(counts) - 1 else 0}">'
            f'<animate attributeName="opacity" values="{values}" calcMode="discrete" '
            f'dur="{total:.1f}s" repeatCount="indefinite" />'
            f'{render_stage(signal, count, palette, scale, dur_s, cx, cy, wave_x0, wave_w)}{lit}'
            f'<text x="{cx}" y="{spec_base - 44:.1f}" text-anchor="middle" font-size="16" font-weight="bold">{label}</text>'
            f'<text x="{cx}" y="{spec_base - 24:.1f}" text-anchor="middle">explains {energy:.0f}% of the</text>'
            f'<text x="{cx}" y="{spec_base - 8:.1f}" text-anchor="middle">week-to-week variation</text></g>'
        )

    grey_bars = "".join(bar(k, amp, palette["ink"], 0.3) for k, amp, _ in spectrum)
    k_ticks = "".join(
        f'<text x="{wave_x0 + (k - 0.5) * slot:.1f}" y="{spec_base + 16:.1f}" text-anchor="middle">{k}</text>'
        for k in sorted({1, len(spectrum), *range(5, len(spectrum), 5)})
    )
    sub = '<tspan dy="3" font-size="11">k</tspan><tspan dy="-3">'
    formula = 'font-family="serif" font-style="italic" font-size="18"'
    # Never pass the offline fallback off as real commits
    note = "" if source_tag == "live" else (
        f'<text x="8" y="{height - 8}">sample data</text>'
    )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Fourier transform of {username}'s weekly GitHub commits and its inverse" fill="{palette["ink"]}" font-family="sans-serif" font-size="12">
  <clipPath id="wave-clip">
    <rect x="{wave_x0:.1f}" width="{wave_w:.1f}" height="{height}" />
  </clipPath>

  <text x="8" y="20" font-size="18" font-weight="bold">What rhythms are hiding in my last year of commits?</text>
  <text x="8" y="42" font-size="13">The bars show how strong each repeating pattern is. Adding the strongest ones back together redraws the year.</text>
  <path d="M {right - 160} 15 h 18" stroke="{palette["ink"]}" stroke-opacity="0.5" />
  <text x="{right - 136}" y="19">actual</text>
  <path d="M {right - 76} 15 h 18" stroke="{palette["line"]}" stroke-width="2" />
  <text x="{right - 52}" y="19">rebuilt</text>
  <text x="{cx}" y="70" text-anchor="middle">one circle per colored bar</text>
  <text x="{wave_x0}" y="70" font-size="14" font-weight="bold">Inverse transform: add the colored frequencies back up</text>
  <text x="{wave_x0}" y="91" {formula}>x(n) ≈ x̄ + Σ A{sub} cos(2πkn/{n} + φ</tspan>{sub}),  summed over the colored bars</tspan></text>
  <path d="M {wave_x0} {top - 6:.1f} V {base:.1f} H {right}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.6" />
  <text x="{wave_x0 - 6}" y="{top + 4:.1f}" text-anchor="end">{peak}</text>
  <text x="{wave_x0 + 8}" y="{top - 2:.1f}">commits per week</text>
  <text x="{wave_x0 - 6}" y="{base + 4:.1f}" text-anchor="end">0</text>
  <text x="{right}" y="{base + 18:.1f}" text-anchor="end">time (one pass = 52 weeks)</text>
  <g clip-path="url(#wave-clip)">
    <path d="M {" L ".join(raw_pts)}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.5">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="{wave_w:.2f} 0" dur="{dur_s:.1f}s" repeatCount="indefinite" />
    </path>
  </g>

  <text x="{wave_x0}" y="{spec_base - 122:.1f}" font-size="14" font-weight="bold">Fourier transform: how strong is each rhythm?</text>
  <text x="{wave_x0}" y="{spec_base - 101:.1f}" {formula}>X{sub} = (1/{n}) Σ x(n) e</tspan><tspan dy="-7" font-size="12">−2πikn/{n}</tspan><tspan dy="7">,   bar height A</tspan>{sub} = 2|X</tspan>{sub}|</tspan></text>
  <path d="M {wave_x0} {spec_base - 86:.1f} V {spec_base:.1f} H {right}" fill="none" stroke="{palette["ink"]}" stroke-opacity="0.6" />
  <text x="{wave_x0 - 6}" y="{spec_base - 76:.1f}" text-anchor="end">{tallest:.1f}</text>
  <text x="{wave_x0 - 6}" y="{spec_base + 4:.1f}" text-anchor="end">0</text>
  {grey_bars}
  {k_ticks}
  <text x="{right}" y="{spec_base + 30:.1f}" text-anchor="end">cycles per year (k)</text>

  {"".join(stages)}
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
