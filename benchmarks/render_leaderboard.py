# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Render RPent-style editorial benchmark leaderboard SVGs from archived data."""

from __future__ import annotations

import argparse
import html
import json
import unicodedata
from pathlib import Path
from typing import Any

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "results" / "leaderboard.json"
DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

TRACK_X = 286
TRACK_WIDTH = 204
VALUE_X = 602
PANEL_WIDTH = 620
SVG_WIDTH = 1320


def wrap_columns(text: str, width: int = 86) -> list[str]:
    """Wrap EN and CJK note strings cleanly inside a fixed column budget."""
    lines: list[str] = []
    line = ""
    last_space = -1
    for ch in text:
        line += ch
        if ch.isspace():
            last_space = len(line) - 1
        cols = sum(2 if unicodedata.east_asian_width(c) in "FW" else 1 for c in line)
        if cols > width:
            if last_space > 0:
                lines.append(line[:last_space].strip())
                line = line[last_space + 1 :]
            else:
                lines.append(line[:-1].strip())
                line = ch
            last_space = line.rfind(" ")
    if line.strip():
        lines.append(line.strip())
    return lines


def _t(value: Any, lang: str) -> str:
    if isinstance(value, dict):
        return str(value.get(lang, value.get("en", "")))
    return str(value)


def render_svg(data: dict[str, Any], lang: str) -> str:
    """Render one localized SVG leaderboard matching RPent's visual style."""
    palette = data["palette"]
    copy = data["copy"][lang]
    panels = list(data["panels"])

    # Compute pairwise equal heights cleanly (2 panels per row).
    laid_out: list[dict[str, Any]] = []
    y_cursor = 104
    for offset in range(0, len(panels), 2):
        pair = panels[offset : offset + 2]
        pair_layout: list[dict[str, Any]] = []
        for idx, panel in enumerate(pair):
            bars = panel["bars"]
            note_lines = wrap_columns("* " + _t(panel["note"], lang), width=86)
            note_y = 78 + len(bars) * 46
            panel_h = note_y + len(note_lines) * 17 + 16
            pair_layout.append(
                {
                    "panel": panel,
                    "x": 30 + idx * 640,
                    "y": y_cursor,
                    "note_y": note_y,
                    "note_lines": note_lines,
                    "height": panel_h,
                }
            )
        row_h = max(p["height"] for p in pair_layout)
        for p in pair_layout:
            p["height"] = row_h
        laid_out.extend(pair_layout)
        y_cursor += row_h + 24

    footer_lines = wrap_columns(copy["footer"], width=182)
    footer_y = y_cursor + 8
    total_height = footer_y + len(footer_lines) * 18 + 20

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_WIDTH}" '
        f'height="{total_height}" viewBox="0 0 {SVG_WIDTH} {total_height}" '
        'role="img" aria-labelledby="title description">',
        f'  <title id="title">{html.escape(copy["title"])}</title>',
        f'  <desc id="description">{html.escape(copy["subtitle"])}</desc>',
        f'  <rect width="{SVG_WIDTH}" height="{total_height}" fill="#faf8fd"/>',
        "  <style>",
        '    text { font-family: "Times New Roman", "Noto Serif CJK SC", "SimSun", Georgia, serif; fill: #30283d; }',
        "    .detail { fill: #6a5e78; font-size: 12px; }",
        "    .metric-hdr { fill: #6a5e78; font-size: 12px; font-style: italic; }",
        "  </style>",
        f'  <text x="30" y="48" font-size="32">{html.escape(copy["title"])}</text>',
        f'  <text x="30" y="75" class="detail">{html.escape(copy["subtitle"])}</text>',
        # Legend on top right
        '  <g transform="translate(860,34)">',
        f'    <rect x="0" y="0" width="14" height="14" rx="3" fill="{palette["best"]}"/>',
        f'    <text x="20" y="12" class="detail">{html.escape(copy["legend_best"])}</text>',
        f'    <rect x="130" y="0" width="14" height="14" rx="3" fill="{palette["ruainfer"]}"/>',
        f'    <text x="150" y="12" class="detail">{html.escape(copy["legend_ruainfer"])}</text>',
        f'    <rect x="290" y="0" width="14" height="14" rx="3" fill="{palette["baseline"]}"/>',
        f'    <text x="310" y="12" class="detail">{html.escape(copy["legend_baseline"])}</text>',
        "  </g>",
    ]

    for item in laid_out:
        panel = item["panel"]
        px, py, ph = item["x"], item["y"], item["height"]
        scale_max = float(panel["scale_max"])
        title = html.escape(_t(panel["title"], lang))
        metric_hdr = html.escape(_t(panel["metric_label"], lang))
        parts.extend(
            [
                f'  <g transform="translate({px},{py})">',
                f'    <rect width="{PANEL_WIDTH}" height="{ph}" rx="10" fill="#ffffff" stroke="#ece6f3" stroke-width="1"/>',
                f'    <rect width="{PANEL_WIDTH}" height="4" rx="2" fill="{palette["best"]}"/>',
                f'    <text x="16" y="36" font-size="21">{title}</text>',
                f'    <text x="{VALUE_X}" y="34" text-anchor="end" class="metric-hdr">{metric_hdr}</text>',
            ]
        )
        for row_idx, bar in enumerate(panel["bars"]):
            ry = 68 + row_idx * 46
            label = html.escape(_t(bar["label"], lang))
            detail = html.escape(_t(bar["detail"], lang))
            val = float(bar["value"])
            fill = palette[bar["role"]]
            val_text = html.escape(str(bar["value_text"]))
            compare = bar.get("compare")
            if compare is not None:
                c_val = float(compare["value"])
                w1 = (
                    0.0
                    if val <= 0
                    else max(
                        4.0, min(float(TRACK_WIDTH), (val / scale_max) * TRACK_WIDTH)
                    )
                )
                w2 = (
                    0.0
                    if c_val <= 0
                    else max(
                        4.0, min(float(TRACK_WIDTH), (c_val / scale_max) * TRACK_WIDTH)
                    )
                )
                c_fill = palette[compare.get("role", "baseline")]
                c_val_text = html.escape(str(compare["value_text"]))
                parts.extend(
                    [
                        f'    <g transform="translate(16,{ry})">',
                        f'      <text y="0" font-size="14">{label}</text>',
                        f'      <text y="17" class="detail">{detail}</text>',
                        f'      <rect x="{TRACK_X}" y="-14" width="{TRACK_WIDTH}" height="10" rx="2.5" fill="#f1edf6"/>',
                        f'      <rect x="{TRACK_X}" y="-14" width="{w1:.1f}" height="10" rx="2.5" fill="{fill}"/>',
                        f'      <rect x="{TRACK_X}" y="-1" width="{TRACK_WIDTH}" height="10" rx="2.5" fill="#f1edf6"/>',
                        f'      <rect x="{TRACK_X}" y="-1" width="{w2:.1f}" height="10" rx="2.5" fill="{c_fill}"/>',
                        f'      <text x="{VALUE_X - 16}" y="-4" text-anchor="end" font-size="13">{val_text}</text>',
                        f'      <text x="{VALUE_X - 16}" y="10" text-anchor="end" class="detail">{c_val_text}</text>',
                        "    </g>",
                    ]
                )
            else:
                # Both higher-is-better and lower-latency bars scale monotonically by val / scale_max.
                bar_w = (
                    0.0
                    if val <= 0
                    else max(
                        4.0, min(float(TRACK_WIDTH), (val / scale_max) * TRACK_WIDTH)
                    )
                )
                parts.extend(
                    [
                        f'    <g transform="translate(16,{ry})">',
                        f'      <text y="0" font-size="14">{label}</text>',
                        f'      <text y="17" class="detail">{detail}</text>',
                        f'      <rect x="{TRACK_X}" y="-13" width="{TRACK_WIDTH}" height="22" rx="3" fill="#f1edf6"/>',
                        f'      <rect x="{TRACK_X}" y="-13" width="{bar_w:.1f}" height="22" rx="3" fill="{fill}"/>',
                        f'      <text x="{VALUE_X - 16}" y="3" text-anchor="end" font-size="14">{val_text}</text>',
                        "    </g>",
                    ]
                )
        line_y = item["note_y"] - 19
        parts.append(
            f'    <line x1="16" x2="{PANEL_WIDTH - 16}" y1="{line_y}" y2="{line_y}" stroke="#e4dfea"/>'
        )
        parts.append(f'    <text x="16" y="{item["note_y"]}" class="detail">')
        for l_idx, line in enumerate(item["note_lines"]):
            dy = 0 if l_idx == 0 else 17
            parts.append(f'      <tspan x="16" dy="{dy}">{html.escape(line)}</tspan>')
        parts.append("    </text>")
        parts.append("  </g>")

    parts.append(f'  <text x="30" y="{footer_y}" class="detail">')
    for f_idx, line in enumerate(footer_lines):
        dy = 0 if f_idx == 0 else 17
        parts.append(f'    <tspan x="30" dy="{dy}">{html.escape(line)}</tspan>')
    parts.append("  </text>")
    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    args = parser.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "zh"):
        out_path = args.out_dir / f"leaderboard-{lang}.svg"
        out_path.write_text(render_svg(data, lang), encoding="utf-8")
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
