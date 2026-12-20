#!/usr/bin/env python3
"""
Tạo các biểu đồ cho báo cáo (SVG -> PNG bằng ImageMagick `magick`, chỉ dùng thư viện chuẩn Python).

Cách dùng:
  1. Chỉnh các biến cấu hình mặc định ngay bên dưới, hoặc truyền tham số dòng lệnh:
     python3 generate_report_charts.py --run-id 27 --only-results
     python3 generate_report_charts.py --baseline-run 27 --noniid-run 27 --clustered-run 27 --all
  2. Chỉ chạy cập nhật từ mục 2.2 trở đi (cụm, accuracy/loss, recall): thêm cờ `--only-results`.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from html import escape
from pathlib import Path

# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH (Có thể override bằng tham số dòng lệnh)
# ==============================================================================
DEFAULT_PROJECT_ROOT = Path("drive_ref")
DEFAULT_BASELINE_SUBDIR = "baseline"
DEFAULT_NONIID_SUBDIR = "fedavg_noniid"
DEFAULT_CLUSTERED_SUBDIR = "sepherical_clustered"

DEFAULT_BASELINE_RUN_ID = 27
DEFAULT_NONIID_RUN_ID = 27
DEFAULT_CLUSTERED_RUN_ID = 27

DEFAULT_OUT_DIR = Path("report_assets")
FONT = "Noto Sans, Liberation Sans, sans-serif"

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
TEXT_ON_COLOR = [
    "#ffffff", "#ffffff", "#ffffff", "#ffffff", "#ffffff",
    "#ffffff", "#0f172a", "#ffffff", "#0f172a", "#0f172a",
]
CIFAR_NAMES = [
    "C0 (plane)", "C1 (car)", "C2 (bird)", "C3 (cat)", "C4 (deer)",
    "C5 (dog)", "C6 (frog)", "C7 (horse)", "C8 (ship)", "C9 (truck)",
]
CIFAR_SHORT = [
    "C0\nplane", "C1\ncar", "C2\nbird", "C3\ncat", "C4\ndeer",
    "C5\ndog", "C6\nfrog", "C7\nhorse", "C8\nship", "C9\ntruck",
]


# ==============================================================================
# TIỆN ÍCH ĐỌC DỮ LIỆU ĐỘNG & RENDER SVG -> PNG
# ==============================================================================
def run_dir_for(base_dir: Path, run_id) -> Path:
    name = str(run_id) if str(run_id).startswith("run") else f"run{run_id}"
    return base_dir / name


def resolve_project_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    s = str(raw_path).replace("\\", "/")
    for marker in ("FLasIRL(new)/", "FLasIRL_new/"):
        if marker in s:
            cand = project_root / s.split(marker, 1)[1]
            if cand.exists():
                return cand
    return p


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_series(metrics_csv: Path, col: str, scale: float = 1.0):
    xs, ys = [], []
    with metrics_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs.append(int(r["round"]))
            ys.append(float(r[col]) * scale)
    return xs, ys


def load_client_counts_from_cfg(cfg: dict, project_root: Path):
    pt_path = resolve_project_path(cfg["partition_path"], project_root)
    csv_path = pt_path.with_name(pt_path.stem + "_class_counts.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file đếm số mẫu theo lớp: {csv_path}. "
            "Hãy chạy visualize.ipynb hoặc tạo *_class_counts.csv tương ứng."
        )
    client_counts = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = int(r["client_id"])
            cls = [int(r[f"class_{c}"]) for c in range(10)]
            tot = int(r["total_samples"])
            client_counts[cid] = (tot, cls)
    return client_counts


def load_locked_clusters(clustered_dir: Path, cfg: dict, client_counts: dict):
    assign_path = clustered_dir / "cluster_assignments.json"
    clog = load_json(assign_path)
    lock_round = int(cfg.get("elbow_rounds", 40)) + 1
    if str(lock_round) not in clog:
        lock_round = max(int(k) for k in clog.keys())
    locked = clog[str(lock_round)]

    groups_map = defaultdict(list)
    for cid_str, cl_id in locked.items():
        groups_map[int(cl_id)].append(int(cid_str))

    grand_total = sum(client_counts[c][0] for c in client_counts)
    clusters = []
    for cl_id, mems in groups_map.items():
        mems = sorted(mems)
        cls_sum = [sum(client_counts[m][1][c] for m in mems) for c in range(10)]
        tot = sum(cls_sum)
        clusters.append({
            "orig_id": cl_id,
            "clients": mems,
            "total": tot,
            "pct": tot / grand_total * 100.0,
            "counts": cls_sum,
        })
    clusters.sort(key=lambda x: -x["total"])
    return clusters, grand_total, lock_round - 1


def render_svg_to_png(svg_str: str, out_dir: Path, scratch_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    svg_path = scratch_dir / f"{name}.svg"
    png_path = out_dir / f"{name}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    subprocess.run(
        ["magick", "-density", "180", str(svg_path), "-background", "white", "-flatten", str(png_path)],
        check=True,
    )
    print(f"Generated: {png_path}")
    return png_path


def nice_step(span: float, target_ticks: int = 5) -> float:
    raw = span / max(target_ticks, 1)
    exp = math.floor(math.log10(raw)) if raw > 0 else 0
    mag = 10 ** exp
    norm = raw / mag
    for cand in (1.0, 2.0, 2.5, 5.0, 10.0):
        if norm <= cand:
            return cand * mag
    return 10.0 * mag


def nice_axis(vmin: float, vmax: float, target_ticks: int = 5, clamp_zero: bool = False):
    span = max(vmax - vmin, 1e-6)
    step = nice_step(span, target_ticks)
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    if clamp_zero and lo < 0:
        lo = 0.0
    ticks = []
    cur = lo
    while cur <= hi + step * 1e-6:
        ticks.append(round(cur, 6))
        cur += step
    return lo, hi, ticks


# ==============================================================================
# 1. BIỂU ĐỒ DỮ LIỆU (MỤC 1 & 2.1 — CHỈ VẼ KHI TRUYỀN --all)
# ==============================================================================
def build_global_dist(client_counts: dict, out_dir: Path, scratch_dir: Path):
    global_cls = [sum(client_counts[cid][1][c] for cid in client_counts) for c in range(10)]
    tot = sum(global_cls)
    maj_pct = sum(global_cls[:5]) / tot * 100.0
    min_pct = sum(global_cls[5:]) / tot * 100.0
    ir = max(global_cls) / max(min(global_cls), 1)

    W, H = 1040, 375
    ox, oy, pw, ph = 74, 56, 926, 260
    ymax = max(global_cls) * 1.22
    _, _, yticks = nice_axis(0, max(global_cls) * 1.05, target_ticks=5, clamp_zero=True)
    def sy(v): return oy + ph - (v / ymax) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Phân bố tập train CIFAR-10 ({ir:.0f}:1)</text>',
        f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
        f'<rect x="{ox + pw*0.5:.1f}" y="{oy}" width="{pw*0.5:.1f}" height="{ph}" fill="#fef2f2" opacity="0.72"/>',
        f'<line x1="{ox + pw*0.5:.1f}" y1="{oy}" x2="{ox + pw*0.5:.1f}" y2="{oy+ph}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="5,4"/>',
        f'<text x="{ox + pw*0.25:.1f}" y="{oy+19}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#334155">Majority ({maj_pct:.1f}%)</text>',
        f'<text x="{ox + pw*0.75:.1f}" y="{oy+19}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#b91c1c">Minority ({min_pct:.1f}%)</text>',
    ]
    for yt in yticks:
        if yt > ymax:
            continue
        ypx = sy(yt)
        parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{int(yt):,}</text>')

    gw = pw / 10.0
    bw = gw * 0.58
    for c in range(10):
        val = global_cls[c]
        bx = ox + c * gw + (gw - bw) / 2.0
        by = sy(val)
        bh = sy(0) - by
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{COLORS[c]}" rx="3"/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#1e293b">{val:,}</text>')
        cx = ox + (c + 0.5) * gw
        lines = CIFAR_SHORT[c].split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+19}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#1e293b">{escape(lines[0])} ({escape(lines[1])})</text>')

    parts.append(f'<text x="{ox-52}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {ox-52} {oy + ph/2})">Số mẫu</text>')
    parts.append(f'<text x="{ox + pw/2}" y="{oy+ph+42}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">Class</text>')
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_global_cifar10_imb")


def build_noniid_dist(client_counts: dict, alpha: float, out_dir: Path, scratch_dir: Path):
    rows = sorted((cid, tot, cls) for cid, (tot, cls) in client_counts.items())
    n_cl = len(rows)
    max_tot = max(r[1] for r in rows)
    mean_tot = sum(r[1] for r in rows) / n_cl
    ymax = max_tot * 1.08
    _, _, yticks = nice_axis(0, max_tot, target_ticks=6, clamp_zero=True)

    W, H = 1280, 455
    ox, oy, pw, ph = 74, 56, 1170, 300
    def sy(v): return oy + ph - (v / ymax) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Phân bố dữ liệu Non-IID (Dirichlet α = {alpha}, {n_cl} clients)</text>',
        f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]
    for yt in yticks:
        if yt > ymax:
            continue
        ypx = sy(yt)
        parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{int(yt):,}</text>')

    y_mean = sy(mean_tot)
    parts.append(f'<line x1="{ox}" y1="{y_mean:.1f}" x2="{ox+pw}" y2="{y_mean:.1f}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.5"/>')

    pad_x = 14.0
    start_x = ox + pad_x
    step = (pw - 2 * pad_x) / n_cl
    bw = step * 0.70
    for i, (cid, tot, cls) in enumerate(rows):
        bx = start_x + i * step + (step - bw) / 2.0
        cum = 0.0
        for c in range(10):
            val = cls[c]
            if val <= 0:
                continue
            y_top, y_bot = sy(cum + val), sy(cum)
            parts.append(f'<rect x="{bx:.2f}" y="{y_top:.2f}" width="{bw:.2f}" height="{max(y_bot - y_top, 0.5):.2f}" fill="{COLORS[c]}"/>')
            cum += val
        parts.append(f'<rect x="{bx:.2f}" y="{sy(tot):.2f}" width="{bw:.2f}" height="{sy(0)-sy(tot):.2f}" fill="none" stroke="#334155" stroke-width="0.55"/>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{oy+ph+17}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#334155">{cid}</text>')

    parts.append(f'<text x="{ox+pw-10:.1f}" y="{y_mean-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.4" font-weight="600" fill="#475569">Mean = {mean_tot:,.0f}</text>')
    parts.append(f'<text x="{ox + pw/2:.1f}" y="{oy+ph+35}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">Client ID</text>')
    parts.append(f'<text x="{ox-52}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {ox-52} {oy + ph/2})">Số mẫu</text>')

    leg_y = oy + ph + 64
    leg_box_w = 1130
    leg_x0 = (W - leg_box_w) / 2.0
    parts.append(f'<rect x="{leg_x0:.1f}" y="{leg_y-16}" width="{leg_box_w}" height="34" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    item_w = leg_box_w / 10.0
    for c in range(10):
        ix = leg_x0 + c * item_w + 11
        parts.append(f'<rect x="{ix:.1f}" y="{leg_y-6}" width="12" height="12" rx="2" fill="{COLORS[c]}"/>')
        parts.append(f'<text x="{ix+17:.1f}" y="{leg_y+4}" font-family="{FONT}" font-size="10.4" fill="#1e293b">{escape(CIFAR_NAMES[c])}</text>')

    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_data_dist_25_global")


# ==============================================================================
# 2. BIỂU ĐỒ TỪ MỤC 2.2 TRỞ ĐI (PHÂN CỤM, ACCURACY/LOSS, RECALL)
# ==============================================================================
def build_cluster_charts(clusters: list, client_counts: dict, grand_total: int, out_dir: Path, scratch_dir: Path):
    k = len(clusters)
    max_cl_tot = max(c["total"] for c in clusters)
    mean_cl = grand_total / k
    ymax_a = max_cl_tot * 1.15
    _, _, yticks_a = nice_axis(0, max_cl_tot, target_ticks=5, clamp_zero=True)

    # --- Chart 2.2a: fig_clusters_6_dist.png ---
    W, H = 1340, 470
    ox, oy, pw, ph = 72, 74, 575, 310
    def sya(v): return oy + ph - (v / ymax_a) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Phân bố {k} cụm sau warm-up</text>',
        f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
        f'<text x="{ox}" y="{oy - 10}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">(a) Số lượng mẫu</text>',
    ]
    for yt in yticks_a:
        if yt > ymax_a:
            continue
        ypx = sya(yt)
        parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{int(yt):,}</text>')

    y_mean = sya(mean_cl)
    parts.append(f'<line x1="{ox}" y1="{y_mean:.1f}" x2="{ox+pw}" y2="{y_mean:.1f}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.5"/>')

    gw = pw / k
    bw = min(gw * 0.56, 70.0)
    for i, cl in enumerate(clusters):
        bx = ox + i * gw + (gw - bw) / 2.0
        cum = 0.0
        for c in range(10):
            val = cl["counts"][c]
            if val <= 0:
                continue
            y_top, y_bot = sya(cum + val), sya(cum)
            parts.append(f'<rect x="{bx:.2f}" y="{y_top:.2f}" width="{bw:.2f}" height="{max(y_bot - y_top, 0.4):.2f}" fill="{COLORS[c]}"/>')
            cum += val
        parts.append(f'<rect x="{bx:.2f}" y="{sya(cl["total"]):.2f}" width="{bw:.2f}" height="{sya(0)-sya(cl["total"]):.2f}" fill="none" stroke="#334155" stroke-width="0.7"/>')
        cx = ox + (i + 0.5) * gw
        parts.append(f'<text x="{cx:.1f}" y="{sya(cl["total"])-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#0f172a">{cl["total"]:,}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+19}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#1e293b">Cụm {cl["orig_id"]}</text>')

    parts.append(f'<text x="{ox+pw-8:.1f}" y="{y_mean-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#475569">Mean = {mean_cl:,.0f}</text>')
    parts.append(f'<text x="{ox-52}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {ox-52} {oy + ph/2})">Số mẫu</text>')

    rx, ry, rpw, rph = 715, 74, 575, 310
    def syb(pct): return ry + rph - (pct / 100.0) * rph
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rpw}" height="{rph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<text x="{rx}" y="{ry - 10}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">(b) Tỷ lệ lớp (%)</text>')
    for yt in [0, 20, 40, 60, 80, 100]:
        ypx = syb(yt)
        parts.append(f'<line x1="{rx}" y1="{ypx:.1f}" x2="{rx+rpw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{rx-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{yt}%</text>')

    rgw = rpw / k
    rbw = min(rgw * 0.58, 72.0)
    for i, cl in enumerate(clusters):
        bx = rx + i * rgw + (rgw - rbw) / 2.0
        cum = 0.0
        for c in range(10):
            val = cl["counts"][c]
            if val <= 0:
                continue
            pct = val / cl["total"] * 100.0
            y_top, y_bot = syb(cum + pct), syb(cum)
            parts.append(f'<rect x="{bx:.2f}" y="{y_top:.2f}" width="{rbw:.2f}" height="{max(y_bot - y_top, 0.4):.2f}" fill="{COLORS[c]}"/>')
            if pct >= 15.0:
                ymid = (y_top + y_bot) / 2.0 + 3.5
                parts.append(f'<text x="{bx+rbw/2:.1f}" y="{ymid:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="{TEXT_ON_COLOR[c]}">{pct:.0f}%</text>')
            cum += pct
        parts.append(f'<rect x="{bx:.2f}" y="{syb(100):.2f}" width="{rbw:.2f}" height="{syb(0)-syb(100):.2f}" fill="none" stroke="#334155" stroke-width="0.7"/>')
        cx = rx + (i + 0.5) * rgw
        parts.append(f'<text x="{cx:.1f}" y="{ry+rph+19}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#1e293b">Cụm {cl["orig_id"]}</text>')

    parts.append(f'<text x="{rx-44}" y="{ry + rph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {rx-44} {ry + rph/2})">Tỷ lệ (%)</text>')

    leg_y = oy + ph + 56
    leg_box_w = 1140
    leg_x0 = (W - leg_box_w) / 2.0
    parts.append(f'<rect x="{leg_x0:.1f}" y="{leg_y-16}" width="{leg_box_w}" height="34" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    item_w = leg_box_w / 10.0
    for c in range(10):
        ix = leg_x0 + c * item_w + 11
        parts.append(f'<rect x="{ix:.1f}" y="{leg_y-6}" width="12" height="12" rx="2" fill="{COLORS[c]}"/>')
        parts.append(f'<text x="{ix+17:.1f}" y="{leg_y+4}" font-family="{FONT}" font-size="10.4" fill="#1e293b">{escape(CIFAR_NAMES[c])}</text>')
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_clusters_6_dist")

    # --- Chart 2.2b: fig_clusters_25_grouped.png ---
    n_clients = len(client_counts)
    max_client_tot = max(client_counts[c][0] for c in client_counts)
    ymax_b = max_client_tot * 1.12
    _, _, yticks_b = nice_axis(0, max_client_tot, target_ticks=7, clamp_zero=True)

    W, H = 1340, 480
    ox, oy, pw, ph = 74, 78, 1226, 305
    def sy2(v): return oy + ph - (v / ymax_b) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Phân bố {n_clients} clients theo {k} cụm</text>',
        f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    gap_slots = 0.55
    total_slots = float(n_clients) + max(k - 1, 0) * gap_slots
    pad_x = 12.0
    unit = (pw - 2 * pad_x) / total_slots
    bw = unit * 0.72

    cur_slot = 0.0
    cluster_spans = []
    for idx, cl in enumerate(clusters):
        m = len(cl["clients"])
        x_start = ox + pad_x + cur_slot * unit - (0.18 * unit if idx > 0 else 0.12 * unit)
        x_end = ox + pad_x + (cur_slot + m) * unit + (0.18 * unit if idx < k - 1 else 0.12 * unit)
        bg_col = "#f8fafc" if idx % 2 == 0 else "#f1f5f9"
        parts.append(f'<rect x="{x_start:.1f}" y="{oy+1}" width="{x_end - x_start:.1f}" height="{ph-2}" fill="{bg_col}"/>')
        if idx > 0:
            div_x = ox + pad_x + (cur_slot - gap_slots / 2.0) * unit
            parts.append(f'<line x1="{div_x:.1f}" y1="{oy}" x2="{div_x:.1f}" y2="{oy+ph}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>')
        cx_mid = ox + pad_x + (cur_slot + m / 2.0) * unit
        cluster_spans.append((cur_slot, m, cx_mid, x_start, x_end))
        cur_slot += m + gap_slots

    for yt in yticks_b:
        if yt > ymax_b:
            continue
        ypx = sy2(yt)
        parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{int(yt):,}</text>')

    for idx, cl in enumerate(clusters):
        cur_slot, m, cx_mid, x_start, x_end = cluster_spans[idx]
        parts.append(f'<line x1="{x_start+3:.1f}" y1="{oy-5}" x2="{x_end-3:.1f}" y2="{oy-5}" stroke="#475569" stroke-width="1.3"/>')
        parts.append(f'<text x="{cx_mid:.1f}" y="{oy-12}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0f172a">Cụm {cl["orig_id"]}</text>')
        for j, cid in enumerate(cl["clients"]):
            tot, cls = client_counts[cid]
            bx = ox + pad_x + (cur_slot + j) * unit + (unit - bw) / 2.0
            cum = 0.0
            for c in range(10):
                val = cls[c]
                if val <= 0:
                    continue
                y_top, y_bot = sy2(cum + val), sy2(cum)
                parts.append(f'<rect x="{bx:.2f}" y="{y_top:.2f}" width="{bw:.2f}" height="{max(y_bot - y_top, 0.5):.2f}" fill="{COLORS[c]}"/>')
                cum += val
            parts.append(f'<rect x="{bx:.2f}" y="{sy2(tot):.2f}" width="{bw:.2f}" height="{sy2(0)-sy2(tot):.2f}" fill="none" stroke="#334155" stroke-width="0.55"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{oy+ph+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="#334155">{cid}</text>')

    parts.append(f'<text x="{ox + pw/2:.1f}" y="{oy+ph+36}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">Client ID</text>')
    parts.append(f'<text x="{ox-52}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {ox-52} {oy + ph/2})">Số mẫu</text>')

    leg_y = oy + ph + 66
    leg_box_w = 1140
    leg_x0 = (W - leg_box_w) / 2.0
    parts.append(f'<rect x="{leg_x0:.1f}" y="{leg_y-16}" width="{leg_box_w}" height="34" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    item_w = leg_box_w / 10.0
    for c in range(10):
        ix = leg_x0 + c * item_w + 11
        parts.append(f'<rect x="{ix:.1f}" y="{leg_y-6}" width="12" height="12" rx="2" fill="{COLORS[c]}"/>')
        parts.append(f'<text x="{ix+17:.1f}" y="{leg_y+4}" font-family="{FONT}" font-size="10.4" fill="#1e293b">{escape(CIFAR_NAMES[c])}</text>')
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_clusters_25_grouped")


def build_learning_curves(b_dir: Path, n_dir: Path, c_dir: Path, warmup_r: int, out_dir: Path, scratch_dir: Path):
    b_acc = load_series(b_dir / "metrics.csv", "test_accuracy", 100.0)
    n_acc = load_series(n_dir / "metrics.csv", "test_accuracy", 100.0)
    c_acc = load_series(c_dir / "metrics.csv", "test_accuracy", 100.0)

    b_loss = load_series(b_dir / "metrics.csv", "test_loss", 1.0)
    n_loss = load_series(n_dir / "metrics.csv", "test_loss", 1.0)
    c_loss = load_series(c_dir / "metrics.csv", "test_loss", 1.0)

    max_r = max(b_acc[0][-1], n_acc[0][-1], c_acc[0][-1])
    _, x_hi, xticks = nice_axis(0, max_r, target_ticks=5, clamp_zero=True)
    x_max = max(max_r, x_hi)

    acc_all = b_acc[1] + n_acc[1] + c_acc[1]
    acc_lo, acc_hi, acc_ticks = nice_axis(min(acc_all) * 0.9, max(acc_all) + 3.0, target_ticks=6, clamp_zero=True)

    loss_all = b_loss[1] + n_loss[1] + c_loss[1]
    loss_lo, loss_hi, loss_ticks = nice_axis(max(min(loss_all) - 0.08, 0.0), max(loss_all) + 0.12, target_ticks=5, clamp_zero=True)

    W, H = 1300, 445
    panels = [
        {
            "title": "(a) Test Accuracy (%)",
            "ylabel": "Test Accuracy (%)",
            "ylim": (acc_lo, acc_hi),
            "yticks": acc_ticks,
            "yfmt": lambda v: f"{int(round(v))}%",
            "series": [
                (f"IID FedAvg ({b_acc[1][-1]:.2f}%)", b_acc, "#2563eb", "2.4", "6,4"),
                (f"Non-IID FedAvg ({n_acc[1][-1]:.2f}%)", n_acc, "#dc2626", "2.4", ""),
                (f"Clustered FedAvg ({c_acc[1][-1]:.2f}%)", c_acc, "#059669", "2.8", ""),
            ],
            "legend_loc": "bottom_right",
            "vline": (warmup_r, "#059669", f"Warm-up (R{warmup_r})"),
        },
        {
            "title": "(b) Test Loss",
            "ylabel": "Test Loss",
            "ylim": (loss_lo, loss_hi),
            "yticks": loss_ticks,
            "yfmt": lambda v: f"{v:.1f}",
            "series": [
                (f"IID FedAvg ({b_loss[1][-1]:.4f})", b_loss, "#2563eb", "2.4", "6,4"),
                (f"Non-IID FedAvg ({n_loss[1][-1]:.4f})", n_loss, "#dc2626", "2.4", ""),
                (f"Clustered FedAvg ({c_loss[1][-1]:.4f})", c_loss, "#059669", "2.8", ""),
            ],
            "legend_loc": "top_right",
            "vline": (warmup_r, "#059669", f"Warm-up (R{warmup_r})"),
        },
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Test Accuracy và Test Loss qua {max_r} rounds</text>',
    ]

    positions = [(66, 74), (684, 74)]
    pw, ph = 560, 315

    for idx, p in enumerate(panels):
        ox, oy = positions[idx]
        ymin, ymax = p["ylim"]
        def sx(x): return ox + (x / float(x_max)) * pw
        def sy(y): return oy + ph - (y - ymin) / max(ymax - ymin, 1e-6) * ph

        parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        parts.append(f'<text x="{ox}" y="{oy - 10}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">{escape(p["title"])}</text>')

        for xt in xticks:
            if xt > x_max:
                continue
            xpx = sx(xt)
            parts.append(f'<line x1="{xpx:.1f}" y1="{oy}" x2="{xpx:.1f}" y2="{oy+ph}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{xpx:.1f}" y="{oy+ph+17}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">{int(xt)}</text>')
        for yt in p["yticks"]:
            if yt < ymin - 1e-6 or yt > ymax + 1e-6:
                continue
            ypx = sy(yt)
            parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#475569">{escape(p["yfmt"](yt))}</text>')

        parts.append(f'<text x="{ox + pw/2}" y="{oy+ph+36}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">Round</text>')
        parts.append(f'<text x="{ox-44}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 {ox-44} {oy + ph/2})">{escape(p["ylabel"])}</text>')

        xv, vcol, vlbl = p["vline"]
        xpx = sx(xv)
        parts.append(f'<line x1="{xpx:.1f}" y1="{oy}" x2="{xpx:.1f}" y2="{oy+ph}" stroke="{vcol}" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>')
        vy_lbl = (oy + 16) if p["legend_loc"] == "bottom_right" else (oy + ph - 10)
        parts.append(f'<text x="{xpx+6:.1f}" y="{vy_lbl}" font-family="{FONT}" font-size="10.2" font-weight="600" fill="{vcol}">{escape(vlbl)}</text>')

        for label, (xs, ys), col, sw, dash in p["series"]:
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{pts}"/>')

        lw = 228
        lh = len(p["series"]) * 21 + 14
        lx = ox + pw - lw - 10
        ly = (oy + ph - lh - 10) if p["legend_loc"] == "bottom_right" else (oy + 10)
        parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1"/>')
        for j, (label, _, col, sw, dash) in enumerate(p["series"]):
            iy = ly + 18 + j * 21
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<line x1="{lx+10}" y1="{iy-4}" x2="{lx+32}" y2="{iy-4}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
            parts.append(f'<text x="{lx+38}" y="{iy}" font-family="{FONT}" font-size="10.5" fill="#1e293b">{escape(label)}</text>')

    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_results_25_global")


def build_recall_chart(b_dir: Path, n_dir: Path, c_dir: Path, rounds: int, out_dir: Path, scratch_dir: Path):
    def extract_method(rdir: Path):
        s = load_json(rdir / "imbalanced_summary.json")
        recalls = [v * 100.0 for v in s["per_class_recall"]]
        summary = [
            s["accuracy"] * 100.0,
            s["macro_f1"] * 100.0,
            s["g_mean"] * 100.0,
            s["minority_recall"] * 100.0,
            s["majority_recall"] * 100.0,
        ]
        return recalls, summary

    methods = [
        ("IID FedAvg", "#2563eb", *extract_method(b_dir)),
        ("Non-IID FedAvg", "#dc2626", *extract_method(n_dir)),
        ("Clustered FedAvg", "#059669", *extract_method(c_dir)),
    ]

    W, H = 1320, 495
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="31" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">Recall theo lớp và Imbalanced Metrics (Round {rounds})</text>',
    ]

    leg_y = 60
    leg_xs = [405, 585, 795]
    for idx, (lbl, col, _, _) in enumerate(methods):
        x0 = leg_xs[idx]
        parts.append(f'<rect x="{x0}" y="{leg_y-11}" width="14" height="14" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{x0+20}" y="{leg_y+1}" font-family="{FONT}" font-size="12" font-weight="600" fill="#1e293b">{escape(lbl)}</text>')

    # LEFT: Per-class Recall
    ox, oy, pw, ph = 64, 98, 745, 345
    ly_max = 108.0
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<rect x="{ox + pw*0.5:.1f}" y="{oy}" width="{pw*0.5:.1f}" height="{ph}" fill="#ecfdf5" opacity="0.65"/>')
    parts.append(f'<line x1="{ox + pw*0.5:.1f}" y1="{oy}" x2="{ox + pw*0.5:.1f}" y2="{oy+ph}" stroke="#10b981" stroke-width="1.3" stroke-dasharray="5,4"/>')
    lbl_y = oy + ph - (102.0 / ly_max) * ph
    parts.append(f'<text x="{ox + pw*0.25:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#475569">Majority (C0–C4)</text>')
    parts.append(f'<text x="{ox + pw*0.75:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#047857">Minority (C5–C9)</text>')
    parts.append(f'<text x="{ox}" y="{oy-10}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">(a) Recall theo lớp (C0–C9)</text>')

    for yt in [0, 20, 40, 60, 80, 100]:
        ypx = oy + ph - (yt / ly_max) * ph
        parts.append(f'<line x1="{ox}" y1="{ypx:.1f}" x2="{ox+pw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{yt}%</text>')

    gw = pw / 10.0
    bw = (gw - 16.0) / 3.0
    for c in range(10):
        gx = ox + c * gw + 8.0
        for m_idx, (_, col, recalls, _) in enumerate(methods):
            val = recalls[c]
            bh = (val / ly_max) * ph
            bx = gx + m_idx * bw
            by = oy + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-2.0:.1f}" height="{bh:.1f}" fill="{col}" rx="1.8"/>')
            if c == 9:
                parts.append(f'<text x="{bx + (bw-2.0)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.0" font-weight="700" fill="{col}">{val:.1f}</text>')
        cx = ox + (c + 0.5) * gw
        parts.append(f'<text x="{cx:.1f}" y="{oy+ph+19}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#1e293b">C{c}</text>')

    # RIGHT: Imbalanced Summary
    max_sum = max(max(m[3]) for m in methods)
    ry_max = 100.0 if max_sum > 76.0 else 80.0
    ry_ticks = [0, 20, 40, 60, 80, 100] if ry_max == 100.0 else [0, 20, 40, 60, 80]

    rx, ry, rpw, rph = 852, 98, 438, 345
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rpw}" height="{rph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<text x="{rx}" y="{ry-10}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">(b) Imbalanced Metrics</text>')

    for yt in ry_ticks:
        ypx = ry + rph - (yt / ry_max) * rph
        parts.append(f'<line x1="{rx}" y1="{ypx:.1f}" x2="{rx+rpw}" y2="{ypx:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{rx-8}" y="{ypx+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{yt}%</text>')

    m_labels = ["Overall", "Macro-F1", "G-Mean", "Minority\n(C5–C9)", "Majority\n(C0–C4)"]
    rgw = rpw / 5.0
    rbw = (rgw - 16.0) / 3.0
    for j, mlbl in enumerate(m_labels):
        gx = rx + j * rgw + 8.0
        for m_idx, (_, col, _, summary) in enumerate(methods):
            val = summary[j]
            bh = (val / ry_max) * rph
            bx = gx + m_idx * rbw
            by = ry + rph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw-2.0:.1f}" height="{bh:.1f}" fill="{col}" rx="1.8"/>')
            parts.append(f'<text x="{bx + (rbw-2.0)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.0" font-weight="700" fill="{col}">{val:.1f}</text>')
        cx = rx + (j + 0.5) * rgw
        for li, line in enumerate(mlbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ry+rph+19+li*14}" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="700" fill="#1e293b">{escape(line)}</text>')

    parts.append(f'<text x="{ox-44}" y="{oy + ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 {ox-44} {oy + ph/2})">Test Recall (%)</text>')
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), out_dir, scratch_dir, "fig_recall_25_cnn")


def main():
    parser = argparse.ArgumentParser(description="Xuất biểu đồ báo cáo Clustered FedAvg từ log thí nghiệm.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PROJECT_ROOT, help="Thư mục gốc chứa baseline/, fedavg_noniid/, sepherical_clustered/")
    parser.add_argument("--run-id", type=str, default=None, help="Dùng chung 1 run ID cho cả 3 phương pháp (vd: 27 hoặc run27)")
    parser.add_argument("--baseline-run", type=str, default=str(DEFAULT_BASELINE_RUN_ID), help="Run ID cho IID Baseline")
    parser.add_argument("--noniid-run", type=str, default=str(DEFAULT_NONIID_RUN_ID), help="Run ID cho Non-IID FedAvg")
    parser.add_argument("--clustered-run", type=str, default=str(DEFAULT_CLUSTERED_RUN_ID), help="Run ID cho Clustered FedAvg")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục lưu ảnh PNG đầu ra")
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/fl_chart_svg"), help="Thư mục tạm chứa file SVG trung gian")
    parser.add_argument("--only-results", action="store_true", help="Chỉ xuất 4 biểu đồ từ mục 2.2 trở đi (giữ nguyên biểu đồ dữ liệu ở mục 1 & 2.1)")
    args = parser.parse_args()

    b_id = args.run_id or args.baseline_run
    n_id = args.run_id or args.noniid_run
    c_id = args.run_id or args.clustered_run

    b_dir = run_dir_for(args.root / DEFAULT_BASELINE_SUBDIR, b_id)
    n_dir = run_dir_for(args.root / DEFAULT_NONIID_SUBDIR, n_id)
    c_dir = run_dir_for(args.root / DEFAULT_CLUSTERED_SUBDIR, c_id)

    c_cfg = load_json(c_dir / "config.json")
    client_counts = load_client_counts_from_cfg(c_cfg, args.root)

    if not args.only_results:
        build_global_dist(client_counts, args.out, args.scratch)
        build_noniid_dist(client_counts, float(c_cfg.get("dirichlet_alpha", 0.1)), args.out, args.scratch)

    clusters, grand_total, warmup_r = load_locked_clusters(c_dir, c_cfg, client_counts)
    rounds = int(c_cfg.get("rounds", 200))

    build_cluster_charts(clusters, client_counts, grand_total, args.out, args.scratch)
    build_learning_curves(b_dir, n_dir, c_dir, warmup_r, args.out, args.scratch)
    build_recall_chart(b_dir, n_dir, c_dir, rounds, args.out, args.scratch)
    print(f"\nHoàn tất! Run ID: baseline={b_id}, noniid={n_id}, clustered={c_id} | Rounds={rounds} | Warm-up={warmup_r} | K={len(clusters)}")


if __name__ == "__main__":
    main()
