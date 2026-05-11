#!/usr/bin/env python3
"""
CSSD 计算流程可视化脚本
========================
生成一系列图表，用于报告中讲解 CSSD 计算的逻辑和关键步骤。

输出图表：
  1. 流程总览图 (pipeline_overview.png)
  2. 时间同步问题 vs 实时插值解决方案 (time_sync_problem.png)
  3. KD-tree 空间预筛选示意图 (kdtree_prefilter.png)
  4. 实时插值原理图 (realtime_interpolation.png)
  5. CPA 会遇检测示意图 (cpa_encounter.png)
  6. 全部 CPA 散点图（极坐标，按方位角分布）(cpa_polar_scatter.png)
  7. CPA 距离分布直方图 (cpa_distance_histogram.png)
  8. 按船型分类的 CPA 散点图 (cpa_by_ship_type.png)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Arc
from pathlib import Path

# 设置中文字体
plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = Path("/home/jiujiu/ship_domain/ship_domain_final_version/output/figures")
CSSD_DATA = Path("/home/jiujiu/ship_domain/ship_domain_final_version/output/cssd_data/cssd_all.parquet")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 图 1: 流程总览图
# ==============================================================================

def plot_pipeline_overview():
    """绘制 CSSD 计算流程总览图，展示各阶段和数据流。"""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.set_axis_off()

    # 阶段方框定义
    boxes = [
        (1.5, 8.5, "Phase 0\nBuild Lookup Tables",
         "Input: interpolated_ships.pkl\n"
         "• Build time slices (30s aligned)\n"
         "  for KD-tree spatial search\n"
         "• Build interpolation lookup\n"
         "  {MMSI → sorted time series}\n"
         "Output: slices + interp_lookup",
         "#E3F2FD"),
        (1.5, 6.2, "Phase 1\nKD-tree Candidate Search",
         "For each time slice:\n"
         "• Convert lat/lon → NM coords\n"
         "• Build KD-tree, find pairs ≤ 2.5NM\n"
         "• Create bidirectional records\n"
         "  (A→B and B→A)\n"
         "⚡ Multiprocessing (12 workers)",
         "#E8F5E9"),
        (1.5, 3.9, "Phase 1.5\nReal-time Interpolation",
         "For each candidate pair:\n"
         "• Interpolate target to own's\n"
         "  exact timestamp (searchsorted)\n"
         "• Quality check: gap ≤ 600s\n"
         "• Haversine at SAME timestamp\n"
         "• Filter: distance ≤ 2.0 NM",
         "#FFF3E0"),
        (1.5, 1.6, "Phase 2\nEncounter Detection + CPA",
         "• Sort by (own, target, time)\n"
         "• Split encounters (gap > 30min)\n"
         "• Per encounter: min distance = CPA\n"
         "• Keep ALL CPA events",
         "#F3E5F5"),
        (9.5, 3.9, "Phase 3\nBearing Computation",
         "For each CPA event:\n"
         "• True bearing (great circle)\n"
         "• Relative bearing = true - COG\n"
         "• Assign to sector (0~23, 15° each)\n"
         "• Add ship type & length",
         "#E0F7FA"),
        (9.5, 1.6, "Phase 4\nOutput",
         "• cssd_all.parquet\n"
         "  (all CPA events → KDE modeling)\n"
         "• cssd_summary.parquet\n"
         "  (min per ship×sector → reference)",
         "#EFEBE9"),
    ]

    for (x, y, title, desc, color) in boxes:
        w, h = 6.5, 1.8
        rect = plt.Rectangle((x, y), w, h, facecolor=color,
                              edgecolor='#333', linewidth=1.5, zorder=2,
                              joinstyle='round')
        ax.add_patch(rect)
        ax.text(x + 0.15, y + h - 0.15, title, fontsize=11, fontweight='bold',
                va='top', ha='left', zorder=3)
        ax.text(x + 0.15, y + h - 0.55, desc, fontsize=8, va='top', ha='left',
                zorder=3, family='monospace', linespacing=1.3)

    # 箭头
    arrow_kw = dict(arrowstyle='->', color='#555', lw=2,
                    connectionstyle='arc3,rad=0')
    # Phase 0 → Phase 1
    ax.annotate('', xy=(4.75, 8.5), xytext=(4.75, 8.0),
                arrowprops=arrow_kw)
    # Phase 1 → Phase 1.5
    ax.annotate('', xy=(4.75, 6.2), xytext=(4.75, 5.7),
                arrowprops=arrow_kw)
    # Phase 1.5 → Phase 2
    ax.annotate('', xy=(4.75, 3.9), xytext=(4.75, 3.4),
                arrowprops=arrow_kw)
    # Phase 2 → Phase 3
    ax.annotate('', xy=(9.5, 2.5), xytext=(8.0, 2.5),
                arrowprops=arrow_kw)
    # Phase 3 → Phase 4
    ax.annotate('', xy=(12.75, 3.9), xytext=(12.75, 3.4),
                arrowprops=arrow_kw)

    # 数据量标注
    ax.text(5.0, 7.85, "28,800 slices\n242 ships/slice avg",
            fontsize=8, color='#1565C0', style='italic')
    ax.text(5.0, 5.55, "2,770,996\ncandidates",
            fontsize=8, color='#2E7D32', style='italic')
    ax.text(5.0, 3.25, "2,000,471\nprecise records",
            fontsize=8, color='#E65100', style='italic')
    ax.text(8.2, 2.7, "46,176\nCPA events",
            fontsize=8, color='#6A1B9A', style='italic')

    ax.set_title("CSSD Computation Pipeline Overview", fontsize=16,
                 fontweight='bold', pad=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pipeline_overview.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [1/8] pipeline_overview.png")


# ==============================================================================
# 图 2: 时间同步问题 vs 实时插值
# ==============================================================================

def plot_time_sync_problem():
    """展示旧版时间不同步问题和新版实时插值解决方案。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- 左图: 旧版问题 ---
    ax = axes[0]
    ax.set_title("Old Method: Time Misalignment", fontsize=13, fontweight='bold',
                 color='#C62828')

    # 本船轨迹 (原始时间戳)
    own_ts = np.array([1001, 1031, 1061, 1091, 1121])
    own_lat = np.array([55.0, 55.01, 55.02, 55.03, 55.04])
    own_aligned = (own_ts // 30) * 30  # [990, 1020, 1050, 1080, 1110]

    # 目标船轨迹 (不同的原始时间戳)
    tgt_ts = np.array([1015, 1045, 1075, 1105, 1135])
    tgt_lat = np.array([55.005, 55.015, 55.025, 55.035, 55.045])
    tgt_aligned = (tgt_ts // 30) * 30  # [990, 1020, 1050, 1080, 1110]

    # 绘制时间轴
    ax.plot(own_ts, [2]*len(own_ts), 'o-', color='#1565C0', markersize=10,
            linewidth=2, label='Own ship (original t)', zorder=5)
    ax.plot(tgt_ts, [1]*len(tgt_ts), 's-', color='#C62828', markersize=10,
            linewidth=2, label='Target ship (original t)', zorder=5)

    # 对齐时间戳
    ax.plot(own_aligned, [2]*len(own_aligned), 'o', color='#1565C0',
            markersize=14, fillstyle='none', linewidth=2, zorder=4)
    ax.plot(tgt_aligned, [1]*len(tgt_aligned), 's', color='#C62828',
            markersize=14, fillstyle='none', linewidth=2, zorder=4)

    # 标记对齐
    for i in range(len(own_ts)):
        ax.annotate('', xy=(own_aligned[i], 2), xytext=(own_ts[i], 2),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1,
                                   linestyle='--'))

    for i in range(len(tgt_ts)):
        ax.annotate('', xy=(tgt_aligned[i], 1), xytext=(tgt_ts[i], 1),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1,
                                   linestyle='--'))

    # 错误的距离计算连线
    for i in range(len(own_aligned)):
        ax.plot([own_aligned[i], tgt_aligned[i]], [2, 1],
                '--', color='#FF6F00', linewidth=1.5, alpha=0.7)
        dt = abs(own_ts[i] - tgt_ts[i])
        ax.text(own_aligned[i] + 2, 1.5, f"Δt={dt}s",
                fontsize=8, color='#FF6F00', ha='center', fontweight='bold')

    ax.set_xlabel("Timestamp (seconds)", fontsize=11)
    ax.set_yticks([1, 2])
    ax.set_yticklabels(["Target Ship", "Own Ship"], fontsize=11)
    ax.set_ylim(0.3, 2.7)
    ax.legend(loc='upper left', fontsize=9)
    ax.text(1060, 0.55, "⚠ Positions compared at DIFFERENT times!\n"
            "    Distance error up to ~0.12 NM at 15 knots",
            fontsize=9, color='#C62828', fontweight='bold',
            ha='center', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFEBEE', alpha=0.9))
    ax.grid(alpha=0.2)

    # --- 右图: 新版解决方案 ---
    ax = axes[1]
    ax.set_title("New Method: Real-time Interpolation", fontsize=13,
                 fontweight='bold', color='#2E7D32')

    # 本船轨迹 (精确时间戳)
    ax.plot(own_ts, [2]*len(own_ts), 'o-', color='#1565C0', markersize=10,
            linewidth=2, label='Own ship (exact t)', zorder=5)

    # 目标船原始轨迹
    ax.plot(tgt_ts, [1]*len(tgt_ts), 's-', color='#C62828', markersize=10,
            linewidth=2, label='Target (original points)', zorder=3, alpha=0.4)

    # 目标船插值到本船时间戳
    ax.plot(own_ts, [1]*len(own_ts), 's', color='#2E7D32', markersize=12,
            label='Target (interpolated to own t)', zorder=5,
            markeredgewidth=2, markeredgecolor='#2E7D32', markerfacecolor='#A5D6A7')

    # 正确的同时刻距离计算连线
    for i in range(len(own_ts)):
        ax.plot([own_ts[i], own_ts[i]], [2, 1],
                '-', color='#2E7D32', linewidth=2, alpha=0.7)
        ax.text(own_ts[i] + 2, 1.5, "Δt=0",
                fontsize=8, color='#2E7D32', ha='center', fontweight='bold')

    # 插值箭头
    for i in range(len(own_ts)):
        # 找到两侧的目标船原始点
        left_idx = np.searchsorted(tgt_ts, own_ts[i]) - 1
        right_idx = left_idx + 1
        if 0 <= left_idx < len(tgt_ts) and right_idx < len(tgt_ts):
            ax.annotate('', xy=(own_ts[i], 0.85),
                        xytext=(tgt_ts[left_idx], 0.85),
                        arrowprops=dict(arrowstyle='->', color='#FF8F00',
                                        lw=1, linestyle=':'))
            ax.annotate('', xy=(own_ts[i], 0.85),
                        xytext=(tgt_ts[right_idx], 0.85),
                        arrowprops=dict(arrowstyle='->', color='#FF8F00',
                                        lw=1, linestyle=':'))

    ax.set_xlabel("Timestamp (seconds)", fontsize=11)
    ax.set_yticks([1, 2])
    ax.set_yticklabels(["Target Ship", "Own Ship"], fontsize=11)
    ax.set_ylim(0.3, 2.7)
    ax.legend(loc='upper left', fontsize=9)
    ax.text(1060, 0.55, "✓ Target interpolated to own ship's exact time!\n"
            "    Distance computed at SAME timestamp",
            fontsize=9, color='#2E7D32', fontweight='bold',
            ha='center', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', alpha=0.9))
    ax.grid(alpha=0.2)

    fig.suptitle("Time Synchronization: Old vs New Approach", fontsize=15,
                 fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "time_sync_problem.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [2/8] time_sync_problem.png")


# ==============================================================================
# 图 3: KD-tree 空间预筛选示意图
# ==============================================================================

def plot_kdtree_prefilter():
    """展示 KD-tree 如何快速筛选出 2.5NM 内的候选船对。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    np.random.seed(42)

    # --- 左图: 暴力搜索 O(n²) ---
    ax = axes[0]
    ax.set_title("Brute Force: O(n²) pairwise comparison", fontsize=12,
                 fontweight='bold', color='#C62828')

    n_ships = 30
    x = np.random.uniform(0, 10, n_ships)
    y = np.random.uniform(0, 10, n_ships)

    # 画所有连线
    for i in range(n_ships):
        for j in range(i+1, n_ships):
            ax.plot([x[i], x[j]], [y[i], y[j]], '-', color='#FFCDD2',
                    linewidth=0.3, alpha=0.5)
    ax.scatter(x, y, s=80, c='#1565C0', zorder=5, edgecolor='white')

    ax.text(5, -0.8, f"n={n_ships} ships → {n_ships*(n_ships-1)//2} comparisons",
            fontsize=10, ha='center', color='#C62828', fontweight='bold')
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1.5, 11)
    ax.set_aspect('equal')
    ax.set_xlabel("Longitude (NM)", fontsize=10)
    ax.set_ylabel("Latitude (NM)", fontsize=10)
    ax.grid(alpha=0.2)

    # --- 右图: KD-tree 搜索 ---
    ax = axes[1]
    ax.set_title("KD-tree: O(n log n) spatial index", fontsize=12,
                 fontweight='bold', color='#2E7D32')

    own_idx = 0
    own_x, own_y = x[own_idx], y[own_idx]
    radius = 2.5

    ax.scatter(x, y, s=80, c='#90CAF9', zorder=3, edgecolor='white',
               label='All ships')
    ax.scatter([own_x], [own_y], s=200, c='#C62828', marker='*',
               zorder=6, edgecolor='white', linewidth=1.5, label='Own ship')

    # 2.5NM 搜索圆
    circle = plt.Circle((own_x, own_y), radius, fill=False, linestyle='--',
                         color='#FF6F00', linewidth=2, label=f'Query radius={radius} NM')
    ax.add_patch(circle)

    # 2.0NM 严格圆
    circle2 = plt.Circle((own_x, own_y), 2.0, fill=False, linestyle='-',
                          color='#2E7D32', linewidth=2, label='Strict threshold=2.0 NM')
    ax.add_patch(circle2)

    # 高亮候选
    for i in range(n_ships):
        if i == own_idx:
            continue
        d = np.sqrt((x[i]-own_x)**2 + (y[i]-own_y)**2)
        if d <= radius:
            ax.scatter([x[i]], [y[i]], s=120, c='#FF6F00', zorder=5,
                       edgecolor='white', linewidth=1.5)
            ax.plot([own_x, x[i]], [own_y, y[i]], '-', color='#FF6F00',
                    linewidth=1.5, alpha=0.7)
            ax.text(x[i]+0.15, y[i]+0.15, f"{d:.1f}NM", fontsize=7,
                    color='#E65100')

    ax.set_xlim(-1, 11)
    ax.set_ylim(-1.5, 11)
    ax.set_aspect('equal')
    ax.set_xlabel("Longitude (NM)", fontsize=10)
    ax.set_ylabel("Latitude (NM)", fontsize=10)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.2)
    ax.text(5, -0.8, "Only compare ships within query radius → much fewer pairs",
            fontsize=10, ha='center', color='#2E7D32', fontweight='bold')

    fig.suptitle("Phase 1: Spatial Pre-filtering with KD-tree",
                 fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "kdtree_prefilter.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [3/8] kdtree_prefilter.png")


# ==============================================================================
# 图 4: 实时插值原理图
# ==============================================================================

def plot_realtime_interpolation():
    """展示 searchsorted + 线性插值的具体计算过程。"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[1.2, 1])

    # --- 上图: 插值过程 ---
    ax = axes[0]
    ax.set_title("Real-time Interpolation: searchsorted + Linear Interpolation",
                 fontsize=13, fontweight='bold')

    # 目标船的已知数据点 (30s 间隔)
    tgt_ts = np.array([900, 930, 960, 990, 1020, 1050])
    tgt_lat = np.array([55.000, 55.008, 55.015, 55.020, 55.024, 55.026])

    # 本船的查询时间
    query_t = 975  # 在 960 和 990 之间

    # 绘制目标船数据点
    ax.plot(tgt_ts, tgt_lat, 'o-', color='#C62828', markersize=12, linewidth=2,
            label='Target ship known positions (30s interval)', zorder=5)

    # 标注时间戳
    for t, lat in zip(tgt_ts, tgt_lat):
        ax.text(t, lat - 0.0015, f"t={t}", fontsize=8, ha='center', color='#555')

    # searchsorted 指示
    left_idx = 2  # t=960
    right_idx = 3  # t=990
    ax.plot([tgt_ts[left_idx]], [tgt_lat[left_idx]], 'o', color='#FF6F00',
            markersize=18, fillstyle='none', linewidth=3, zorder=6)
    ax.plot([tgt_ts[right_idx]], [tgt_lat[right_idx]], 'o', color='#FF6F00',
            markersize=18, fillstyle='none', linewidth=3, zorder=6)

    # 插值线
    ax.plot([tgt_ts[left_idx], tgt_ts[right_idx]],
            [tgt_lat[left_idx], tgt_lat[right_idx]],
            '--', color='#FF6F00', linewidth=2, alpha=0.7)

    # 计算插值结果
    alpha = (query_t - tgt_ts[left_idx]) / (tgt_ts[right_idx] - tgt_ts[left_idx])
    interp_lat = tgt_lat[left_idx] + alpha * (tgt_lat[right_idx] - tgt_lat[left_idx])

    # 绘制插值点
    ax.plot([query_t], [interp_lat], '*', color='#2E7D32', markersize=20,
            zorder=7, label=f'Interpolated position at t={query_t}')

    # 垂直虚线
    ax.axvline(x=query_t, color='#2E7D32', linestyle=':', alpha=0.5)

    # 标注计算过程
    ax.annotate(
        f"searchsorted(t={query_t}) → index={right_idx}\n"
        f"t_left={tgt_ts[left_idx]}, t_right={tgt_ts[right_idx]}\n"
        f"gap = {tgt_ts[right_idx]-tgt_ts[left_idx]}s ≤ 600s ✓\n"
        f"α = ({query_t}-{tgt_ts[left_idx]}) / ({tgt_ts[right_idx]}-{tgt_ts[left_idx]}) = {alpha:.2f}\n"
        f"lat = {tgt_lat[left_idx]:.3f} + {alpha:.2f} × ({tgt_lat[right_idx]:.3f}-{tgt_lat[left_idx]:.3f})\n"
        f"    = {interp_lat:.4f}",
        xy=(query_t, interp_lat),
        xytext=(1030, 55.005),
        fontsize=9, family='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#E8F5E9', alpha=0.9),
        arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=2),
    )

    ax.set_xlabel("Timestamp (seconds)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(alpha=0.2)

    # --- 下图: 质量检查 ---
    ax = axes[1]
    ax.set_title("Interpolation Quality Check: Gap ≤ 600s", fontsize=13,
                 fontweight='bold')

    # 好的情况
    good_ts = np.array([900, 930, 960, 990, 1020])
    good_lat = np.array([55.0, 55.01, 55.02, 55.025, 55.03])
    ax.plot(good_ts, good_lat, 'o-', color='#2E7D32', markersize=10, linewidth=2,
            label='Good: gap=30s (✓ reliable)', zorder=5)
    ax.annotate("gap=30s ✓", xy=(945, 55.015), fontsize=10, color='#2E7D32',
                fontweight='bold')

    # 坏的情况 (大间隔)
    bad_ts = np.array([1200, 1830])  # 630s gap
    bad_lat = np.array([55.05, 55.08])
    ax.plot(bad_ts, bad_lat, 'o--', color='#C62828', markersize=10, linewidth=2,
            label='Bad: gap=630s (✗ unreliable)', zorder=5, alpha=0.6)
    ax.annotate("gap=630s > 600s ✗\nSkip this interpolation!\n(No AIS data in between)",
                xy=(1515, 55.065), fontsize=9, color='#C62828',
                fontweight='bold', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEBEE', alpha=0.9))

    # 填充间隔区域
    ax.axvspan(1200, 1830, alpha=0.1, color='#C62828')
    ax.annotate('', xy=(1830, 55.04), xytext=(1200, 55.04),
                arrowprops=dict(arrowstyle='<->', color='#C62828', lw=2))
    ax.text(1515, 55.042, "630s", fontsize=10, ha='center', color='#C62828',
            fontweight='bold')

    ax.set_xlabel("Timestamp (seconds)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "realtime_interpolation.png", dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("  [4/8] realtime_interpolation.png")


# ==============================================================================
# 图 5: CPA 会遇检测示意图
# ==============================================================================

def plot_cpa_encounter():
    """展示会遇检测和 CPA 提取的过程。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- 左图: 距离随时间变化 (两次会遇) ---
    ax = axes[0]
    ax.set_title("Encounter Detection & CPA Extraction",
                 fontsize=13, fontweight='bold')

    # 第一次会遇
    t1 = np.arange(0, 300, 30)
    d1 = np.array([2.2, 1.8, 1.4, 0.9, 0.6, 0.8, 1.3, 1.7, 2.1, 2.5])
    ax.plot(t1, d1, 'o-', color='#1565C0', linewidth=2, markersize=8,
            label='Distance between ship A and B')

    # 标记 CPA1
    cpa1_idx = np.argmin(d1)
    ax.plot(t1[cpa1_idx], d1[cpa1_idx], '*', color='#C62828', markersize=25,
            zorder=6, label='CPA (min distance)')
    ax.annotate(f"CPA₁ = {d1[cpa1_idx]} NM\nt = {t1[cpa1_idx]}s",
                xy=(t1[cpa1_idx], d1[cpa1_idx]),
                xytext=(t1[cpa1_idx]+30, d1[cpa1_idx]-0.3),
                fontsize=10, fontweight='bold', color='#C62828',
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=2))

    # 间隔 (> 30 min)
    gap_start = t1[-1]
    gap_end = 2200
    ax.axvspan(gap_start, gap_end, alpha=0.08, color='gray')
    ax.text((gap_start+gap_end)/2, 2.3, "Gap > 30 min\n→ New encounter",
            fontsize=10, ha='center', color='#555', style='italic',
            fontweight='bold')

    # 第二次会遇
    t2 = np.arange(gap_end, gap_end+300, 30)
    d2 = np.array([2.3, 1.9, 1.5, 1.1, 0.8, 1.0, 1.4, 1.8, 2.2, 2.6])
    ax.plot(t2, d2, 'o-', color='#1565C0', linewidth=2, markersize=8)

    # 标记 CPA2
    cpa2_idx = np.argmin(d2)
    ax.plot(t2[cpa2_idx], d2[cpa2_idx], '*', color='#C62828', markersize=25, zorder=6)
    ax.annotate(f"CPA₂ = {d2[cpa2_idx]} NM\nt = {t2[cpa2_idx]}s",
                xy=(t2[cpa2_idx], d2[cpa2_idx]),
                xytext=(t2[cpa2_idx]+30, d2[cpa2_idx]-0.3),
                fontsize=10, fontweight='bold', color='#C62828',
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=2))

    # 2NM 阈值线
    ax.axhline(y=2.0, color='#FF6F00', linestyle='--', linewidth=1.5,
               label='Distance threshold (2.0 NM)', alpha=0.7)

    # 区域着色
    in_range_1 = d1 <= 2.0
    ax.fill_between(t1[in_range_1], 0, d1[in_range_1], alpha=0.15, color='#1565C0')
    in_range_2 = d2 <= 2.0
    ax.fill_between(t2[in_range_2], 0, d2[in_range_2], alpha=0.15, color='#1565C0')

    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Distance (NM)", fontsize=11)
    ax.set_ylim(0, 3)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=0.2)

    # --- 右图: 多目标 CPA ---
    ax = axes[1]
    ax.set_title("Multiple Targets → Multiple CPAs", fontsize=13,
                 fontweight='bold')

    # 本船在中心
    ax.scatter([0], [0], marker='*', s=400, c='#C62828', zorder=10,
               edgecolor='white', linewidth=1.5, label='Own ship')

    # 画船的朝向
    ax.annotate('', xy=(0, 1.0), xytext=(0, 0.15),
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=3))
    ax.text(0.1, 0.7, 'Heading', fontsize=9, color='#C62828')

    # 多个 CPA 点在不同方位
    cpa_data = [
        (0.8, 45, 'B', '#1565C0'),
        (1.2, 135, 'C', '#2E7D32'),
        (0.5, 210, 'D', '#FF6F00'),
        (1.5, 310, 'E', '#6A1B9A'),
        (0.3, 90, 'F', '#00838F'),
    ]

    for dist, bearing, name, color in cpa_data:
        rad = np.radians(bearing)
        x = dist * np.sin(rad)
        y = dist * np.cos(rad)
        ax.scatter([x], [y], s=150, c=color, zorder=6, edgecolor='white',
                   linewidth=1.5)
        ax.plot([0, x], [0, y], '--', color=color, alpha=0.5, linewidth=1)
        ax.text(x + 0.08, y + 0.08, f"CPA→{name}\nd={dist}NM\n∠={bearing}°",
                fontsize=8, color=color, fontweight='bold')

    # 画同心圆
    for r in [0.5, 1.0, 1.5, 2.0]:
        circle = plt.Circle((0, 0), r, fill=False, linestyle='--',
                             color='gray', alpha=0.3, linewidth=0.8)
        ax.add_patch(circle)
        ax.text(0.05, r + 0.03, f"{r}NM", fontsize=7, color='gray')

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    ax.set_xlabel("Starboard ← → Port (NM)", fontsize=10)
    ax.set_ylabel("Stern ← → Bow (NM)", fontsize=10)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=0.15)

    fig.suptitle("Phase 2: CPA Detection from Distance Time Series",
                 fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cpa_encounter.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [5/8] cpa_encounter.png")


# ==============================================================================
# 图 6: 全部 CPA 极坐标散点图（真实数据）
# ==============================================================================

def plot_cpa_polar_scatter():
    """用真实 CPA 数据绘制极坐标散点图，展示船舶域雏形。"""
    df = pd.read_parquet(CSSD_DATA)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8),
                             subplot_kw=dict(projection='polar'))

    # --- 左图: 所有 CPA 散点 ---
    ax = axes[0]
    theta = np.radians(df["relative_bearing"].values)
    r = df["distance"].values

    scatter = ax.scatter(theta, r, s=3, alpha=0.3, c=r,
                         cmap='YlOrRd_r', rasterized=True)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 2.1)
    ax.set_rticks([0.5, 1.0, 1.5, 2.0])
    ax.set_title(f"All CPA Events (n={len(df):,})\nRelative Bearing from Bow",
                 fontsize=12, fontweight='bold', pad=20)
    plt.colorbar(scatter, ax=ax, label='Distance (NM)', shrink=0.8, pad=0.1)

    # --- 右图: 按扇区统计中位数距离 ---
    ax = axes[1]
    sector_stats = df.groupby("sector_id")["distance"].agg(["median", "count"])
    sector_angles = np.radians(sector_stats.index * 15 + 7.5)  # 扇区中心角度
    widths = np.radians(15)

    bars = ax.bar(sector_angles, sector_stats["median"], width=widths,
                  alpha=0.7, color='steelblue', edgecolor='white', linewidth=0.5)

    # 颜色映射
    norm = plt.Normalize(sector_stats["median"].min(), sector_stats["median"].max())
    for bar, val in zip(bars, sector_stats["median"]):
        bar.set_facecolor(plt.cm.YlOrRd_r(norm(val)))

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rlim(0, sector_stats["median"].max() * 1.3)
    ax.set_title("Median CPA Distance per Sector\n(15° sectors, 0°=Bow)",
                 fontsize=12, fontweight='bold', pad=20)

    fig.suptitle("CPA Distribution Around Ship (Real Data)",
                 fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cpa_polar_scatter.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [6/8] cpa_polar_scatter.png")


# ==============================================================================
# 图 7: CPA 距离分布直方图
# ==============================================================================

def plot_cpa_distance_histogram():
    """CPA 距离分布直方图。"""
    df = pd.read_parquet(CSSD_DATA)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- 左图: 整体分布 ---
    ax = axes[0]
    ax.hist(df["distance"], bins=100, color='steelblue', edgecolor='white',
            alpha=0.8)
    ax.axvline(df["distance"].median(), color='#C62828', linestyle='--',
               linewidth=2, label=f'Median = {df["distance"].median():.3f} NM')
    ax.axvline(df["distance"].mean(), color='#FF6F00', linestyle='--',
               linewidth=2, label=f'Mean = {df["distance"].mean():.3f} NM')
    ax.set_xlabel("CPA Distance (NM)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(f"CPA Distance Distribution (n={len(df):,})",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    # --- 右图: 按方向分组 (前/后/左/右) ---
    ax = axes[1]
    directions = {
        'Bow (315°-45°)':   df[(df["relative_bearing"] >= 315) |
                               (df["relative_bearing"] < 45)],
        'Starboard (45°-135°)': df[(df["relative_bearing"] >= 45) &
                                    (df["relative_bearing"] < 135)],
        'Stern (135°-225°)': df[(df["relative_bearing"] >= 135) &
                                 (df["relative_bearing"] < 225)],
        'Port (225°-315°)':  df[(df["relative_bearing"] >= 225) &
                                  (df["relative_bearing"] < 315)],
    }
    colors = ['#1565C0', '#2E7D32', '#C62828', '#FF6F00']
    for (name, sub), color in zip(directions.items(), colors):
        ax.hist(sub["distance"], bins=60, alpha=0.5, color=color,
                label=f'{name} (n={len(sub):,}, med={sub["distance"].median():.3f})',
                edgecolor='white')

    ax.set_xlabel("CPA Distance (NM)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("CPA Distance by Direction", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cpa_distance_histogram.png", dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("  [7/8] cpa_distance_histogram.png")


# ==============================================================================
# 图 8: 按船型分类的 CPA 散点图
# ==============================================================================

def plot_cpa_by_ship_type():
    """按主要船型分类展示 CPA 散点分布。"""
    df = pd.read_parquet(CSSD_DATA)

    top_types = ["CARGO", "TANKER", "PASSENGER"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, ship_type in zip(axes, top_types):
        sub = df[df["own_ship_type"] == ship_type]
        r = sub["distance"].values
        theta = np.radians(sub["relative_bearing"].values)
        x = r * np.sin(theta)
        y = r * np.cos(theta)

        ax.scatter(x, y, s=3, alpha=0.3, c='steelblue', rasterized=True)
        ax.scatter(0, 0, marker='*', s=200, c='red', zorder=5)

        # 同心圆
        for radius in [0.5, 1.0, 1.5, 2.0]:
            circle = plt.Circle((0, 0), radius, fill=False, linestyle='--',
                                color='gray', alpha=0.3, linewidth=0.8)
            ax.add_patch(circle)

        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect('equal')
        ax.set_xlabel("Starboard ← → Port (NM)", fontsize=10)
        ax.set_ylabel("Stern ← → Bow (NM)", fontsize=10)
        ax.set_title(f"{ship_type}\n(n={len(sub):,}, "
                     f"ships={sub['own_mmsi'].nunique():,})",
                     fontsize=12, fontweight='bold')
        ax.grid(alpha=0.15)

    fig.suptitle("CPA Distribution by Ship Type (Own Ship)",
                 fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cpa_by_ship_type.png", dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print("  [8/8] cpa_by_ship_type.png")


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("Generating CSSD pipeline visualization figures...")
    print(f"Output: {OUTPUT_DIR}\n")

    plot_pipeline_overview()
    plot_time_sync_problem()
    plot_kdtree_prefilter()
    plot_realtime_interpolation()
    plot_cpa_encounter()
    plot_cpa_polar_scatter()
    plot_cpa_distance_histogram()
    plot_cpa_by_ship_type()

    print(f"\nDone! {8} figures saved to {OUTPUT_DIR}")
