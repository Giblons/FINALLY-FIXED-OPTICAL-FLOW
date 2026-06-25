"""
tools/benchmark_report.py — Multi-run FOV × terrain-matching comparison report.

Reads RunSummary records (or SUMMARY rows from flight CSVs) and writes a
single self-contained HTML dashboard for quick post-run analysis.
"""

from __future__ import annotations

import csv
import html
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


@dataclass
class RunSummary:
    """Accuracy stats for one pipeline run."""

    fov_deg: float
    terrain_matching: bool
    csv_path: str
    frame_count: int = 0
    frames_with_gt: int = 0
    mean_err_m: float = 0.0
    max_err_m: float = 0.0
    rmse_m: float = 0.0
    final_err_m: float = 0.0
    pct_within_10m: float = 0.0
    pct_within_50m: float = 0.0
    pct_within_100m: float = 0.0
    map_locks: int = 0
    html_path: Optional[str] = None

    @property
    def mode_label(self) -> str:
        return "Terrain matching" if self.terrain_matching else "VO only (-dtm)"

    @property
    def mode_short(self) -> str:
        return "tm" if self.terrain_matching else "vo"


def summary_from_errors(
    errors: list[float],
    frame_count: int,
    *,
    fov_deg: float,
    terrain_matching: bool,
    csv_path: str,
    map_locks: int = 0,
    html_path: Optional[str] = None,
) -> Optional[RunSummary]:
    """Build RunSummary from per-frame error list (video mode)."""
    n = len(errors)
    if n == 0:
        return None
    mean_err = sum(errors) / n
    max_err = max(errors)
    rmse = (sum(e * e for e in errors) / n) ** 0.5
    return RunSummary(
        fov_deg=fov_deg,
        terrain_matching=terrain_matching,
        csv_path=csv_path,
        frame_count=frame_count,
        frames_with_gt=n,
        mean_err_m=mean_err,
        max_err_m=max_err,
        rmse_m=rmse,
        final_err_m=errors[-1],
        pct_within_10m=sum(1 for e in errors if e < 10) / n * 100,
        pct_within_50m=sum(1 for e in errors if e < 50) / n * 100,
        pct_within_100m=sum(1 for e in errors if e < 100) / n * 100,
        map_locks=map_locks,
        html_path=html_path,
    )


def parse_summary_csv(csv_path: str) -> Optional[dict[str, Any]]:
    """Parse the SUMMARY row appended by main.py."""
    if not os.path.isfile(csv_path):
        return None
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("frame_index") != "SUMMARY":
                continue
            def _val(key: str, prefix: str) -> float:
                raw = row.get(key, "")
                if ":" in raw:
                    return float(raw.split(":", 1)[1].strip().rstrip("%"))
                return 0.0
            return {
                "mean_err_m": _val("timestamp_ms", "mean_error_m"),
                "max_err_m": _val("gt_lat", "max_error_m"),
                "rmse_m": _val("gt_lon", "rmse_m"),
                "pct_within_10m": _val("gt_alt", "pct_within_10m"),
                "pct_within_50m": _val("gt_heading", "pct_within_50m"),
                "pct_within_100m": _val("est_lat", "pct_within_100m"),
                "final_err_m": _val("est_lon", "final_error_m"),
            }
    return None


def _best_indices(results: list[RunSummary]) -> dict[str, Optional[int]]:
    """Index of best run per metric (lower is better except pct columns)."""
    if not results:
        return {}
    mean_i = min(range(len(results)), key=lambda i: results[i].mean_err_m)
    max_i = min(range(len(results)), key=lambda i: results[i].max_err_m)
    rmse_i = min(range(len(results)), key=lambda i: results[i].rmse_m)
    w50_i = max(range(len(results)), key=lambda i: results[i].pct_within_50m)
    locks_i = max(range(len(results)), key=lambda i: results[i].map_locks)
    return {
        "mean": mean_i,
        "max": max_i,
        "rmse": rmse_i,
        "w50": w50_i,
        "locks": locks_i,
    }


def generate_benchmark_report(
    results: list[RunSummary],
    output_path: str,
    *,
    source: str = "",
    db: str = "",
    limit: Optional[int] = None,
) -> str:
    """
    Write a single HTML comparison dashboard.

    Returns:
        Path to the generated HTML file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    best = _best_indices(results)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vo_only = all(not r.terrain_matching for r in results)
    best_fov = min(results, key=lambda r: r.mean_err_m) if results else None
    best_fov_note = ""
    if vo_only and best_fov and len({r.fov_deg for r in results}) > 1:
        best_fov_note = (
            f'<p class="note"><b>Best horizontal FOV (lowest mean err): '
            f"{best_fov.fov_deg:g}° — {best_fov.mean_err_m:.2f} m mean</b></p>"
        )

    rows_html = []
    for i, r in enumerate(results):
        def cell(val: str, metric: Optional[str] = None) -> str:
            cls = ' class="best"' if metric and best.get(metric) == i else ""
            return f"<td{cls}>{html.escape(val)}</td>"

        map_link = ""
        if r.html_path and os.path.isfile(r.html_path):
            map_link = (
                f'<a href="{html.escape(os.path.basename(r.html_path))}">map</a>'
            )
        csv_name = html.escape(os.path.basename(r.csv_path))
        rows_html.append(
            "<tr>"
            + cell(r.mode_label)
            + cell(f"{r.fov_deg:g}°")
            + cell(f"{r.mean_err_m:.2f} m", "mean")
            + cell(f"{r.max_err_m:.2f} m", "max")
            + cell(f"{r.rmse_m:.2f} m", "rmse")
            + cell(f"{r.pct_within_50m:.1f}%", "w50")
            + cell(f"{r.pct_within_10m:.1f}%")
            + cell(str(r.map_locks), "locks")
            + cell(f"{r.frames_with_gt}")
            + f"<td>{csv_name} {map_link}</td>"
            + "</tr>"
        )

    meta_lines = [
        f"<li><b>Source:</b> {html.escape(source)}</li>" if source else "",
        f"<li><b>Database:</b> {html.escape(db)}</li>" if db else "",
        f"<li><b>Frame limit:</b> {limit}</li>" if limit else "",
        f"<li><b>Runs:</b> {len(results)}</li>",
    ]
    meta_ul = "".join(x for x in meta_lines if x)

    # Copy sibling flight map HTMLs into same folder for relative links
    out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    for r in results:
        if r.html_path and os.path.isfile(r.html_path):
            src_abs = os.path.abspath(r.html_path)
            dst = os.path.join(out_dir, os.path.basename(r.html_path))
            if src_abs != os.path.abspath(dst) and not os.path.isfile(dst):
                try:
                    import shutil
                    shutil.copy2(src_abs, dst)
                except OSError:
                    pass

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>MOONFLYER Benchmark — FOV × Terrain Matching</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f1419; color: #e6edf3; }}
    h1 {{ font-size: 1.4rem; margin-bottom: 0.25rem; }}
    .meta {{ color: #8b949e; font-size: 0.9rem; margin-bottom: 1.5rem; }}
    .meta ul {{ margin: 0.5rem 0 0 1rem; padding: 0; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 1100px; }}
    th, td {{ border: 1px solid #30363d; padding: 0.55rem 0.75rem; text-align: left; }}
    th {{ background: #161b22; }}
    tr:nth-child(even) {{ background: #161b22; }}
    td.best {{ background: #1a3d2e; font-weight: 600; }}
    a {{ color: #58a6ff; }}
    .note {{ margin-top: 1.5rem; font-size: 0.85rem; color: #8b949e; max-width: 720px; line-height: 1.5; }}
  </style>
</head>
<body>
  <h1>MOONFLYER — FOV × navigation mode benchmark</h1>
  <p class="meta">Generated {html.escape(generated)}</p>
  <ul class="meta">{meta_ul}</ul>
  <table>
    <thead>
      <tr>
        <th>Mode</th>
        <th>FOV</th>
        <th>Mean err</th>
        <th>Max err</th>
        <th>RMSE</th>
        <th>Within 50 m</th>
        <th>Within 10 m</th>
        <th>Map locks</th>
        <th>GT frames</th>
        <th>Data</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
    </table>
    {best_fov_note}
    <p class="note">
    Green cells = best value in that column. Map locks count accepted terrain-match
    corrections. Below 20 m AGL, terrain matching is altitude-gated — short clips
    mainly compare optical-flow scale at different FOVs. Use a full flight (no
    <code>--limit</code>) for a fair TM vs VO comparison at cruise altitude.
  </p>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return output_path


def append_summary_row(csv_path: str, summary: RunSummary) -> None:
    """Append SUMMARY row to CSV (same format as main.py)."""
    with open(csv_path, "a", newline="") as f:
        fieldnames = [
            "frame_index", "timestamp_ms",
            "gt_lat", "gt_lon", "gt_alt", "gt_heading",
            "est_lat", "est_lon",
            "error_m", "heading_source",
            "nav_state", "map_confidence", "map_inliers",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow({
            "frame_index": "SUMMARY",
            "timestamp_ms": f"mean_error_m: {summary.mean_err_m:.2f}",
            "gt_lat": f"max_error_m: {summary.max_err_m:.2f}",
            "gt_lon": f"rmse_m: {summary.rmse_m:.2f}",
            "gt_alt": f"pct_within_10m: {summary.pct_within_10m:.1f}%",
            "gt_heading": f"pct_within_50m: {summary.pct_within_50m:.1f}%",
            "est_lat": f"pct_within_100m: {summary.pct_within_100m:.1f}%",
            "est_lon": f"final_error_m: {summary.final_err_m:.2f}",
        })
