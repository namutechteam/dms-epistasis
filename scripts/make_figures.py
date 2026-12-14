"""Fig. 1–6 을 수치에서 다시 그린다 — **단일 출처**.

2026-11-18 투고 전 감사에서 두 가지가 드러났다.

1. Fig. 4D 와 `Additional_file_6` 의 `Fig4` 시트가 **1회 추출값**(0.2646,
   0.2813…)을 담고 있는데 본문은 **5회 반복 평균**(0.2475, 0.2830…)으로
   바뀌었다.
2. Fig. 5C 는 섞은 대조군 막대에 오차막대를 그려 놓고 범례에는 "폴드 단위
   표준편차를 보존하지 않았다"고 적었다.

2026-12-14 판에서 여섯 장을 모두 이 파일로 옮겼다 (Fig. 1·3 은 이전에 손으로
만든 이미지였다). 모든 그림은 두 단 폭 170 mm 로, 글자는 7 pt 기준,
패널 기호는 범례와 같은 소문자로, 600 dpi RGB PNG 로 저장한다.

**표준편차 기준**: 원고의 폴드 간 sd 는 **모집단 표준편차(ddof=0)** 다. 재실행
폴드값에서 기준선을 ddof=0 으로 계산하면 0.0100 이 나와 원고와 일치하고
ddof=1 로는 0.0112 가 되어 어긋난다. 여기서는 ddof=0 으로 통일한다.

**색**: Wong 색맹 안전 팔레트 (#0072b2 / #d55e00 / #009e73).

실행:
    python scripts/make_figures.py                 # 그림 여섯
    python scripts/make_figures.py --source-data   # 보조파일 시트까지
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Patch)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

BLUE, ORANGE, GREEN = "#0072b2", "#d55e00", "#009e73"
INK, MUTED = "#1a1a1a", "#5a5a5a"
GREY_DARK, GREY_MID, GREY_LIGHT = "#7a7a7a", "#9aa7b0", "#c9c9c9"
BOX_FILL, BOX_TINT = "#f1f1f0", "#e8f1f8"

#: 두 단 폭 (mm → inch)
WIDTH = 170 / 25.4
#: 글자 크기 (pt) — 본문 7, 막대 값 6, 패널 기호 9
BASE, SMALL, LETTER = 7.0, 6.0, 9.0
DPI = 600

#: 그림과 보조파일의 유일한 출처.
DATA = {
    "phenotypes": [
        # 이름, 색, corr(거리, 위치쌍 잔차 sd), 근/원 비, 잔차 R²
        ("GB1\nbinding", BLUE, -0.248, 1.574, 0.3457),
        ("GRB2-SH3\nbinding", ORANGE, -0.122, 1.313, 0.0314),
        ("GRB2-SH3\nabundance", GREEN, 0.085, 0.831, 0.0059),
    ],
    # 변이체 수, 위치쌍당, 반복 평균 R², 추출 간 sd, 폴드 간 sd
    # 2026-11-18 `subsample_repeats.py --repeats 5` (이전 그림은 1회 추출값)
    "subsample": [
        (32_336, 21.8, 0.2475, 0.0068, 0.0131),
        (62_040, 41.8, 0.2830, 0.0047, 0.0101),
        (124_861, 84.1, 0.3143, 0.0029, 0.0106),
        (250_128, 168.4, 0.3356, 0.0013, 0.0100),
        (494_487, 333.0, 0.3457, None, 0.0100),
    ],
    "grb2_points": [
        ("GRB2-SH3 binding", 32_258, 0.0314, ORANGE, "s"),
        ("GRB2-SH3 abundance", 62_189, 0.0059, GREEN, "^"),
    ],
    # 이름, R², 폴드 간 sd(ddof=0), 색
    "standalone": [
        ("Gradient-boosted\nbaseline", 0.3457, 0.0100, BLUE),
        ("Symmetric\nMLP head", 0.2507, 0.0593, GREY_MID),
        ("Distance-modulated\nbilinear head", 0.1939, 0.0180, GREY_DARK),
    ],
    # 2026-11-18 재실행에서 대조군의 폴드별 값이 복원됐다 — 범례의 "보존하지
    # 않았다"는 서술은 이제 사실이 아니다.
    "stacked": [
        ("Baseline", 0.3457, 0.0100, GREY_DARK),
        ("+ cross-fitted\nneural-network\nfeature", 0.3851, 0.0097, BLUE),
        ("+ position-pair-\nshuffled control", 0.3430, 0.0110, GREY_LIGHT),
    ],
    "net": 0.0421,
    # Fig. 3 — endtoend_mochi.json · verify.py 가 같은 값을 다시 계산한다
    "fig3": {
        "epistasis": [("No epistasis\n" r"($\hat{\varepsilon}=0$)", -0.0205,
                       GREY_LIGHT),
                      ("MoCHI\nreference", 0.8108, GREY_DARK),
                      ("MoCHI +\nresidual model", 0.8767, BLUE)],
        "phenotype": [("Additive\n$f_A+f_B$", 0.6930, GREY_LIGHT),
                      ("MoCHI\nreference", 0.9431, GREY_DARK),
                      ("MoCHI +\nresidual model", 0.9629, BLUE)],
        # 이름, 기준, 보정, 하한, 상한
        "gain": [("Epistasis, all variants", 0.8108, 0.8767, 0.0576, 0.0754),
                 ("Epistasis, held-out subset", 0.8101, 0.8744, 0.0561,
                  0.0742),
                 ("Phenotype, all variants", 0.9431, 0.9629, 0.0181, 0.0217),
                 ("Phenotype, held-out subset", 0.9432, 0.9624, 0.0174,
                  0.0211)],
    },
}


def load_ablation() -> dict:
    """그림 2 의 값은 측정 파일에서 직접 읽는다 — 손으로 옮기지 않는다.

    `ablation_frozen.py` 가 세 패널을 **동결 분할에서** 다시 계산해 둔
    것이다. 이전 판의 그림 2B·2C 는 동결 전 개발 실행값이었다.
    """
    import json  # noqa: PLC0415

    path = ROOT / "data" / "model_runs" / "ablation_frozen.json"
    if not path.exists():
        raise SystemExit("먼저 python scripts/ablation_frozen.py 를 "
                         "실행하십시오 (ablation_frozen.json 이 없습니다)")
    return json.loads(path.read_text(encoding="utf-8"))


DATA["fig2"] = load_ablation()


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BASE,
        "axes.labelsize": BASE, "xtick.labelsize": BASE,
        "ytick.labelsize": BASE, "legend.fontsize": SMALL + 0.5,
        "mathtext.fontset": "dejavusans",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7,
        "ytick.major.width": 0.7, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GREY_LIGHT, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "lines.linewidth": 1.1, "lines.markersize": 4,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig, path: Path) -> None:
    """흰 배경의 RGB PNG 로 저장한다 (투명 채널이 남으면 일부 투고 시스템이
    검게 렌더링한다)."""
    from PIL import Image  # noqa: PLC0415

    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI, format="png")
    plt.close(fig)
    buffer.seek(0)
    Image.open(buffer).convert("RGB").save(path, dpi=(DPI, DPI))
    print(f"저장: {path}")


def panel_letter(ax, letter: str, x: float = -0.20, y: float = 1.08) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=LETTER,
            fontweight="bold", va="bottom", ha="left")


def label_bars(ax, xs, values, fmt="{:.4f}", pad=0.012, below=None) -> None:
    for x, v in zip(xs, values):
        under = below(v) if below else v < 0
        ax.text(x, v - pad if under else v + pad, fmt.format(v),
                ha="center", va="top" if under else "bottom",
                color=MUTED, fontsize=SMALL)


def box_drawer(ax):
    def box(x, y, w, h, text, fill=BOX_FILL, edge=INK, size=BASE):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
            facecolor=fill, edgecolor=edge, linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, zorder=3, linespacing=1.3)
        return (x, y, w, h)

    def arrow(start, end, color=INK, zorder=1):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>,head_length=3.5,head_width=2.2",
            color=color, linewidth=0.8, shrinkA=1, shrinkB=1, zorder=zorder))

    return box, arrow


# ----------------------------------------------------------------- Fig. 1
def figure1(path: Path) -> None:
    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.40))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    box, arrow = box_drawer(ax)

    ref = box(2, 25, 22, 10, "Published three-state\nMoCHI reference fit\n"
              r"$m_{AB}$")
    feat = box(2, 3, 22, 17, "113 features\n\nstructure\namino-acid identity\n"
               "physicochemical change\nmeasured single-mutant effects\n"
               "MoCHI latent traits\nFoldX, EVE, MSA", fill="white",
               size=SMALL)
    gbt = box(33, 12, 20, 10, "Gradient-boosted\nresidual predictor\n"
              r"$\hat{r}_{AB}$", fill=BOX_TINT, edge=BLUE)
    corr = box(61, 12, 18, 10, "Corrected prediction\n"
               r"$\hat{f}_{AB} = m_{AB} + \hat{r}_{AB}$", fill=BOX_TINT,
               edge=BLUE)
    ev = box(86, 12, 12, 10, "Evaluation on\n"
             r"$\varepsilon_{AB}$ and $f_{AB}$", fill="white")
    split = box(33, 0.8, 46, 6.5, "Fivefold GroupKFold, group = unordered "
                "mutated position pair:\nall amino-acid combinations of a "
                "pair share one fold", size=SMALL)

    # 기준 예측은 두 곳으로 간다 — 잔차 목표(c) 와 보정 예측(d). 꺾은선으로
    # 그려 라벨·패널 기호와 겹치지 않게 한다.
    trunk = ref[1] + ref[3] / 2 + 1
    ax.plot([ref[0] + ref[2] + 0.6, 70], [trunk, trunk], color=INK,
            linewidth=0.8, solid_capstyle="butt")
    arrow((43, trunk), (43, gbt[1] + gbt[3]))
    arrow((70, trunk), (70, corr[1] + corr[3]))
    ax.text(44, trunk - 2.2, r"target  $r_{AB} = f_{AB} - m_{AB}$",
            ha="left", va="top", color=MUTED, fontsize=SMALL)
    arrow((feat[0] + feat[2], feat[1] + 11), (gbt[0], gbt[1] + 4))
    arrow((gbt[0] + gbt[2], gbt[1] + 5), (corr[0], corr[1] + 5))
    arrow((corr[0] + corr[2], corr[1] + 5), (ev[0], ev[1] + 5))
    arrow((43, split[1] + split[3]), (43, gbt[1]), color=MUTED)
    arrow((70, split[1] + split[3]), (70, corr[1]), color=MUTED)

    # 패널 기호는 상자 왼쪽 위 바깥에 둔다 (이전 판은 D 가 수식과 겹쳤다)
    for letter, (x, y, _w, h) in zip("abcde", (ref, feat, gbt, corr, split)):
        ax.text(x - 1.2, y + h + 1.0, letter, fontsize=LETTER,
                fontweight="bold", ha="left", va="bottom")
    save(fig, path)


# ----------------------------------------------------------------- Fig. 2
#: 패널 B·C 의 가로축 이름. 측정 파일의 label 을 줄바꿈만 넣어 쓴다.
WRAP = {
    "Measured single-mutant effects": "Measured\nsingle-\nmutant\neffects",
    "+ structural descriptors": "+ structural\ndescriptors",
    "+ amino-acid identity": "+ amino-acid\nidentity,\nremaining\ngroups",
    "Round 1": "Round 1",
    "Round 2": "Round 2",
    "Round 3": "Round 3\n+ FoldX, EVE,\nMSA",
}


def figure2(path: Path) -> None:
    block = DATA["fig2"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, WIDTH * 0.36))
    xs = range(3)

    # --- a. 분할별 최고 조회 기준선
    ax = axes[0]
    rows = block["panel_a"]
    values = [r["best"] for r in rows]
    colors = [GREY_DARK, BLUE, GREY_DARK]
    ax.bar(xs, values, color=colors, width=0.62)
    ax.axhline(0, color=INK, linewidth=0.7)
    label_bars(ax, xs, values, "{:.4f}", 0.005)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["Variant", "Position\npair", "Position"])
    ax.set_ylabel("Best lookup residual $R^2$")
    ax.set_xlabel("Cross-validation split")
    ax.set_ylim(0, 0.30)
    panel_letter(ax, "a", x=-0.32)

    # --- b, c. 특성 사다리 두 가지
    for index, (key, letter) in enumerate((("panel_b", "b"),
                                           ("panel_c", "c")), start=1):
        ax = axes[index]
        rows = block[key]
        values = [r["mean"] for r in rows]
        errors = [r["sd"] for r in rows]
        ax.bar(xs, values, color=[GREY_LIGHT, "#9ecae1", BLUE], width=0.62,
               yerr=errors, capsize=2,
               error_kw={"ecolor": MUTED, "elinewidth": 0.7, "capthick": 0.7})
        # 막대 위에 찍는 것은 **평균**이고, 높이는 오차막대 위다.
        for x, (value, error) in enumerate(zip(values, errors)):
            ax.text(x, value + error + 0.008, f"{value:.4f}", ha="center",
                    va="bottom", color=MUTED, fontsize=SMALL)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([WRAP[r["label"]] for r in rows], fontsize=SMALL)
        ax.set_ylabel("Residual $R^2$")
        ax.set_ylim(0, 0.46)
        panel_letter(ax, letter, x=-0.28)
        if letter == "c":
            # 2라운드와 3라운드의 차이를 괄호 하나로 보인다
            gain = values[2] - values[1]
            bridge = 0.415
            ax.plot([1, 1, 2, 2], [bridge - 0.012, bridge, bridge,
                                   bridge - 0.012],
                    color=GREY_DARK, linewidth=0.7, clip_on=False)
            ax.text(1.5, bridge + 0.004, f"+{gain:.3f}", ha="center",
                    va="bottom", color=MUTED, fontsize=SMALL)

    fig.tight_layout(w_pad=1.6, pad=0.6)
    save(fig, path)


# ----------------------------------------------------------------- Fig. 3
def figure3(path: Path) -> None:
    block = DATA["fig3"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.66))

    for ax, key, ylabel, letter, ylim in (
            (axes[0][0], "epistasis", "Epistasis variance explained ($R^2$)",
             "a", (-0.12, 1.08)),
            (axes[0][1], "phenotype", "Double-mutant phenotype $R^2$", "b",
             (0, 1.08))):
        rows = block[key]
        xs = range(len(rows))
        values = [r[1] for r in rows]
        ax.bar(xs, values, color=[r[2] for r in rows], width=0.62)
        ax.axhline(0, color=INK, linewidth=0.7)
        label_bars(ax, xs, values, "{:.4f}", 0.015)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([r[0] for r in rows])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        panel_letter(ax, letter, x=-0.18)

    # --- c. 개선량과 95% CI — 구간이 좁은 행도 읽히도록 값을 글자로 붙인다
    ax = axes[1][0]
    rows = block["gain"]
    ys = list(range(len(rows)))[::-1]
    for y, (name, before, after, lo, hi) in zip(ys, rows):
        gain = after - before
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2.2,
                solid_capstyle="butt")
        ax.plot([gain], [y], marker="o", color=BLUE, markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.6)
        ax.text(hi + 0.004, y, f"{gain:.4f}\n({lo:.4f}–{hi:.4f})",
                va="center", ha="left", color=MUTED, fontsize=SMALL)
    ax.axvline(0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-0.002, 0.105)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Improvement in $R^2$ (95% CI)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    panel_letter(ax, "c", x=-0.62)

    # --- d. 원 held-out 부분집합의 기준·보정 값
    ax = axes[1][1]
    held = [r for r in rows if "held-out" in r[0]]
    xs = [0, 1]
    width = 0.36
    before = [r[1] for r in held]
    after = [r[2] for r in held]
    ax.bar([x - width / 2 for x in xs], before, width=width, color=GREY_DARK,
           label="MoCHI reference")
    ax.bar([x + width / 2 for x in xs], after, width=width, color=BLUE,
           label="MoCHI + residual model")
    label_bars(ax, [x - width / 2 for x in xs], before, "{:.4f}", 0.015)
    label_bars(ax, [x + width / 2 for x in xs], after, "{:.4f}", 0.015)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Epistasis", "Double-mutant\nphenotype"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("$R^2$ (49,483 held-out variants)")
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper left", ncol=1, frameon=False,
              bbox_to_anchor=(0.0, 1.02), handlelength=1.2,
              labelspacing=0.3)
    panel_letter(ax, "d", x=-0.18)

    fig.tight_layout(pad=0.6, w_pad=2.0, h_pad=1.8)
    save(fig, path)


# ----------------------------------------------------------------- Fig. 4
def figure4(path: Path) -> None:
    names = [p[0] for p in DATA["phenotypes"]]
    colors = [p[1] for p in DATA["phenotypes"]]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.66))
    xs = range(3)

    ax = axes[0][0]
    corr = [p[2] for p in DATA["phenotypes"]]
    ax.bar(xs, corr, color=colors, width=0.62)
    ax.axhline(0, color=INK, linewidth=0.7)
    label_bars(ax, xs, corr, "{:+.3f}", 0.008)
    ax.set_ylabel("corr(Cα distance,\nposition-pair residual SD)")
    ax.set_ylim(-0.30, 0.13)
    panel_letter(ax, "a")

    ax = axes[0][1]
    ratio = [p[3] for p in DATA["phenotypes"]]
    ax.bar(xs, ratio, color=colors, width=0.62)
    ax.axhline(1.0, color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(2.45, 1.04, "equal proximal\nand distal residuals", ha="right",
            va="bottom", color=MUTED, fontsize=SMALL)
    label_bars(ax, xs, ratio, "{:.3f}", 0.03)
    ax.set_ylabel("Mean |residual| ratio,\nproximal / distal")
    ax.set_ylim(0, 1.85)
    panel_letter(ax, "b")

    ax = axes[1][0]
    r2 = [p[4] for p in DATA["phenotypes"]]
    ax.bar(xs, r2, color=colors, width=0.62)
    label_bars(ax, xs, r2, "{:.4f}", 0.008)
    ax.set_ylabel("Residual prediction $R^2$")
    ax.set_ylim(0, 0.42)
    panel_letter(ax, "c")

    for ax in (axes[0][0], axes[0][1], axes[1][0]):
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names)
        ax.tick_params(axis="x", length=0)

    # --- 패널 d: 반복 평균
    ax = axes[1][1]
    sizes = [row[0] for row in DATA["subsample"]]
    means = [row[2] for row in DATA["subsample"]]
    across = [row[3] if row[3] is not None else 0.0 for row in DATA["subsample"]]
    within = [row[4] for row in DATA["subsample"]]

    # 폴드 간 변동은 띠로 — 본문이 "추출보다 폴드가 더 크게 움직인다"고 적는데
    # 추출 간 막대만 그리면 그 서술이 그림에서 보이지 않는다.
    ax.fill_between(sizes, [m - s for m, s in zip(means, within)],
                    [m + s for m, s in zip(means, within)],
                    color=BLUE, alpha=0.20, linewidth=0, zorder=1)
    ax.errorbar(sizes, means, yerr=across, color=BLUE, marker="o",
                markersize=3.5, linewidth=1.1, capsize=2, capthick=0.8,
                elinewidth=0.8, zorder=3)
    for name, size, value, color, marker in DATA["grb2_points"]:
        ax.plot([size], [value], marker=marker, markersize=5, color=color,
                linestyle="none", zorder=3)

    ax.set_xscale("log")
    ax.set_xticks([30_000, 100_000, 500_000])
    ax.set_xticklabels(["30,000", "100,000", "500,000"])
    ax.minorticks_off()
    ax.set_xlim(25_000, 650_000)
    ax.set_xlabel("Double-mutant variants")
    ax.set_ylabel("Residual prediction $R^2$")
    ax.set_ylim(-0.02, 0.42)
    handles = [
        Line2D([], [], color=BLUE, marker="o", markersize=3.5, linewidth=1.1,
               label="GB1 binding, mean of five draws"),
        Line2D([], [], color=BLUE, alpha=0.35, linewidth=5,
               label="GB1 between-fold SD"),
        Line2D([], [], color=ORANGE, marker="s", linestyle="none",
               markersize=5, label="GRB2-SH3 binding"),
        Line2D([], [], color=GREEN, marker="^", linestyle="none",
               markersize=5, label="GRB2-SH3 abundance"),
    ]
    # 범례는 곡선(0.25–0.35)과 GRB2 점(0 부근) 사이의 빈 띠에 둔다
    ax.legend(handles=handles, loc="center right", frameon=False,
              bbox_to_anchor=(1.0, 0.40), handlelength=1.6,
              labelspacing=0.35)
    panel_letter(ax, "d")

    fig.tight_layout(pad=0.6, w_pad=2.4, h_pad=1.6)
    save(fig, path)


# ----------------------------------------------------------------- Fig. 5
def schematic(ax) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    box, arrow = box_drawer(ax)

    site_a = box(1, 27, 15, 8, "Site A\nfeatures $x_A$")
    site_b = box(1, 5, 15, 8, "Site B\nfeatures $x_B$")
    enc = box(22, 16, 14, 8, "Shared\nencoder Enc(·)", fill="white")
    mlp = box(44, 29, 30, 8,
              "Symmetric MLP head\n"
              r"[$h_A$+$h_B$, |$h_A$−$h_B$|, $h_A$⊙$h_B$, $h_p$]",
              fill="white")
    bil = box(44, 3, 30, 8,
              "Bilinear head\n" r"$h_A^{T}M_\mathrm{sym}(c)\,h_B + g(c)$",
              fill="white")
    # 쌍 특성은 두 머리로 들어간다 — MLP 에는 h_p 로, 쌍선형에는 M_sym(c)·g(c)
    # 로. 이전 판은 화살표가 출력 상자로 들어가 구조를 잘못 보였다.
    # 라벨 주의: 동결 표의 `d_ca` 열은 backbone N–N 거리다 (Methods).
    pair = box(44, 15.2, 30, 9.6,
               "Pair features $c$: backbone N–N distance,\n"
               "minimum heavy-atom distance, sequence\n"
               "separation, two MoCHI latent traits", size=SMALL)
    out = box(82, 16, 16, 8, "Predicted\nresidual $\\hat{r}_{AB}$",
              fill=BOX_TINT, edge=BLUE)

    arrow((site_a[0] + site_a[2], site_a[1] + 2), (enc[0], enc[1] + enc[3]))
    arrow((site_b[0] + site_b[2], site_b[1] + site_b[3] - 2), (enc[0], enc[1]))
    arrow((enc[0] + enc[2], enc[1] + enc[3]), (mlp[0], mlp[1] + 3))
    arrow((enc[0] + enc[2], enc[1]), (bil[0], bil[1] + bil[3] - 3))
    arrow((59, pair[1] + pair[3]), (59, mlp[1]), color=MUTED)
    arrow((59, pair[1]), (59, bil[1] + bil[3]), color=MUTED)
    ax.text(60, 26.6, "$h_p$", color=MUTED, fontsize=SMALL, va="center")
    ax.text(60, 13.0, "$c$", color=MUTED, fontsize=SMALL, va="center")
    arrow((mlp[0] + mlp[2], mlp[1] + 3), (out[0], out[1] + out[3]))
    arrow((bil[0] + bil[2], bil[1] + bil[3] - 3), (out[0], out[1]))
    ax.text(29, 25.0, "weights tied", ha="center", va="bottom", color=MUTED,
            fontsize=SMALL)


def figure5(path: Path) -> None:
    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.74))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.80, 1.20],
                            hspace=0.28, wspace=0.34,
                            left=0.09, right=0.98, top=0.97, bottom=0.13)

    ax = fig.add_subplot(grid[0, :])
    schematic(ax)
    panel_letter(ax, "a", x=0.0, y=0.98)

    ax = fig.add_subplot(grid[1, 0])
    rows = DATA["standalone"]
    xs = range(len(rows))
    ax.bar(xs, [r[1] for r in rows], yerr=[r[2] for r in rows],
           color=[r[3] for r in rows], width=0.62,
           error_kw=dict(ecolor=INK, capsize=2.5, capthick=0.8,
                         elinewidth=0.8))
    for x, r in zip(xs, rows):
        ax.text(x, r[1] + r[2] + 0.008, f"{r[1]:.4f}", ha="center",
                va="bottom", color=MUTED, fontsize=SMALL)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Residual $R^2$")
    ax.set_ylim(0, 0.46)
    panel_letter(ax, "b", x=-0.20)

    ax = fig.add_subplot(grid[1, 1])
    rows = DATA["stacked"]
    xs = range(len(rows))
    ax.bar(xs, [r[1] for r in rows], yerr=[r[2] for r in rows],
           color=[r[3] for r in rows], width=0.62,
           error_kw=dict(ecolor=INK, capsize=2.5, capthick=0.8,
                         elinewidth=0.8))
    for x, r in zip(xs, rows):
        ax.text(x, r[1] + r[2] + 0.008, f"{r[1]:.4f}", ha="center",
                va="bottom", color=MUTED, fontsize=SMALL)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Residual $R^2$")
    ax.set_ylim(0, 0.50)
    ax.annotate("", xy=(2, 0.452), xytext=(1, 0.452),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,"
                                "head_width=0.18", color=MUTED,
                                linewidth=0.8))
    ax.text(1.5, 0.458, f"+{DATA['net']:.4f}", ha="center", va="bottom",
            color=MUTED, fontsize=SMALL)
    panel_letter(ax, "c", x=-0.20)

    save(fig, path)


# ----------------------------------------------------------------- Fig. 6
def load_validation() -> dict:
    """Fig 6 의 값은 측정 JSON 에서 직접 읽는다 — 손으로 옮기지 않는다."""
    import json  # noqa: PLC0415

    runs = ROOT / "data" / "model_runs"
    need = ("gb1_pair_curve", "tsuboyama_measure2", "tsuboyama_measure3",
            "tsuboyama_strata", "tsuboyama_pair_curve", "derived_facts")
    out = {}
    for name in need:
        path = runs / f"{name}.json"
        if not path.exists():
            raise SystemExit(f"먼저 {name} 를 실행하십시오 ({path} 없음)")
        out[name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def figure6(path: Path) -> None:
    """a 쌍 개수 곡선 · b 상한과 거기서 회수한 몫 · c 층별 기준."""
    f = load_validation()
    curve = f["gb1_pair_curve"]["sizes"]
    two, three = f["tsuboyama_measure2"], f["tsuboyama_measure3"]
    strata = f["tsuboyama_strata"]
    arms = {a["label"]: a for a in three["arms"]}
    pair_r2 = arms["57개 / 위치쌍 분할"]["r2"]
    ceiling = two["ceiling"]
    lo, hi = two["ceiling_ci"]
    pairs = two["pairs"]

    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.38))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.30, 0.90, 0.95],
                            wspace=0.55, left=0.075, right=0.99,
                            top=0.90, bottom=0.25)

    # --- a: 두 자료의 잔차 R² 를 위치쌍 개수의 함수로. 곡선이 교차한다.
    ax = fig.add_subplot(grid[0, 0])
    xs = [row["pairs"] for row in curve]
    ys = [row["mean"] for row in curve]
    es = [row["sd"] for row in curve]
    ax.errorbar(xs, ys, yerr=es, color=BLUE, marker="o", markersize=3.5,
                linewidth=1.1, capsize=2, capthick=0.8, elinewidth=0.8,
                zorder=3, label="GB1 binding, pairs subsampled")

    # 마지막 점은 부분표본이 아니라 자료 그 자체다 — 네모 대신 마름모 하나로
    tcurve = f["tsuboyama_pair_curve"]["sizes"]
    tx = [row["pairs"] for row in tcurve]
    ty = [row["mean"] for row in tcurve]
    te = [row["sd"] if row["draws"] > 1 else 0.0 for row in tcurve]
    ax.plot(tx, ty, color=ORANGE, linewidth=1.1, zorder=2)
    ax.errorbar(tx[:-1], ty[:-1], yerr=te[:-1], color=ORANGE, marker="s",
                markersize=3.2, linestyle="none", capsize=2, capthick=0.8,
                elinewidth=0.8, zorder=3,
                label="Proteolysis, pairs subsampled")
    ax.plot([pairs], [pair_r2], marker="D", markersize=5, color=ORANGE,
            markeredgecolor=INK, markeredgewidth=0.6, linestyle="none",
            zorder=5, label="Proteolysis, full dataset")
    ax.annotate(f"{pair_r2:.4f}", xy=(pairs, pair_r2),
                xytext=(6, -3), textcoords="offset points",
                color=ORANGE, fontsize=SMALL, va="top")
    ax.annotate(f"{ys[-1]:.4f}", xy=(xs[-1], ys[-1]),
                xytext=(0, -11), textcoords="offset points",
                color=MUTED, fontsize=SMALL, ha="center")

    density = f["derived_facts"]
    gb1_density = density["phenotypes"][0]["density"]
    tsu_density = density["phenotypes"][1]["density"]
    # 밀도는 곡선이 없는 오른쪽 아래에 짧게 적는다
    ax.text(0.98, 0.15, "Pairs per mutated position", transform=ax.transAxes,
            color=MUTED, fontsize=SMALL, ha="right", va="bottom")
    ax.text(0.98, 0.08, f"GB1: {gb1_density:.0f} at 1,485 pairs",
            transform=ax.transAxes, color=BLUE, fontsize=SMALL, ha="right",
            va="bottom")
    ax.text(0.98, 0.01, f"Proteolysis: {tsu_density:.2f} at every size",
            transform=ax.transAxes, color=ORANGE, fontsize=SMALL, ha="right",
            va="bottom")
    ax.set_xlabel("Position pairs retained")
    ax.set_ylabel("Residual $R^2$")
    ax.set_xlim(0, 1600)
    ax.set_ylim(0, 0.52)
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.2,
              handletextpad=0.5, labelspacing=0.3)
    panel_letter(ax, "a", x=-0.19, y=1.04)

    # --- b: 상한은 같고, 거기서 회수한 몫은 다르다
    ax = fig.add_subplot(grid[0, 1])
    rows = [("GB1\nbinding", 0.809, (0.796, 0.821), 0.3457, BLUE),
            ("Proteolysis\n(250 domains)", ceiling, (lo, hi), pair_r2,
             ORANGE)]
    xs = range(len(rows))
    ax.bar(xs, [r[1] for r in rows], width=0.58, color=GREY_LIGHT,
           edgecolor=INK, linewidth=0.6, zorder=2)
    ax.errorbar(list(xs), [r[1] for r in rows],
                yerr=[[r[1] - r[2][0] for r in rows],
                      [r[2][1] - r[1] for r in rows]],
                fmt="none", ecolor=INK, capsize=2.5, capthick=0.8,
                elinewidth=0.8, zorder=4)
    ax.bar(xs, [r[3] for r in rows], width=0.58, color=[r[4] for r in rows],
           zorder=3)
    for x, r in zip(xs, rows):
        ax.text(x, r[2][1] + 0.02, f"{r[1]:.3f}", ha="center", va="bottom",
                color=MUTED, fontsize=SMALL)
        ax.text(x, r[3] + 0.015, f"{r[3]:.4f}\n({r[3] / r[1]:.1%})",
                ha="center", va="bottom", color=MUTED, fontsize=SMALL)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Residual $R^2$")
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # 회수 막대는 자료마다 색이 다르다 — 범례도 두 색을 함께 보인다
    handles = [Patch(facecolor=GREY_LIGHT, edgecolor=INK, linewidth=0.6),
               (Patch(facecolor=BLUE), Patch(facecolor=ORANGE))]
    ax.legend(handles, ["Reliability ceiling", "Recovered by the model"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
              loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.04),
              handlelength=1.8, labelspacing=0.3)
    panel_letter(ax, "b", x=-0.36, y=1.04)

    # --- c: 기준은 거리가 변하는 쌍 집합에서만 읽힌다
    ax = fig.add_subplot(grid[0, 2])
    rows = [("GB1\nbinding", -0.248, BLUE),
            (f"Named\npositions\n(n={strata['pairs']['dmutv']})",
             strata["criterion"]["dmutv"], ORANGE),
            (f"H-bond\nnetworks\n(n={strata['pairs']['hnet']})",
             strata["criterion"]["hnet"], GREY_MID)]
    xs = range(len(rows))
    values = [r[1] for r in rows]
    ax.bar(xs, values, width=0.58, color=[r[2] for r in rows])
    ax.axhline(0, color=INK, linewidth=0.7)
    pooled = two["criterion"]["d_ca"]
    ax.axhline(pooled, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)),
               zorder=4)
    ax.text(2.0, pooled - 0.006, f"pooled\nproteolysis\n{pooled:+.3f}",
            color=MUTED, fontsize=SMALL, ha="center", va="top")
    label_bars(ax, xs, values, "{:+.3f}", 0.008)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows], fontsize=SMALL)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("corr(Cα distance,\nposition-pair residual SD)")
    ax.set_ylim(-0.30, 0.06)
    panel_letter(ax, "c", x=-0.42, y=1.04)

    save(fig, path)


# ------------------------------------------------------------ 보조파일
def source_data(path: Path) -> None:
    """`Additional_file_6` 의 Fig2·Fig4·Fig5·Fig6 시트를 같은 값에서 다시 쓰고
    README·Fig3 시트를 손본다."""
    import openpyxl

    book = openpyxl.load_workbook(path)

    # README 시트: Fig6 행이 빠져 있었다. Fig3 개선량은 수식 대신 값으로 둔다
    # (수식 셀은 계산값이 저장되지 않아 Excel 이 아닌 도구에서 비어 보였다).
    readme = book["README"]
    if not any(c.value == "Fig6" for c in readme["A"]):
        for row in readme.iter_rows():
            if row[0].value == "Fig5":
                readme.insert_rows(row[0].row + 1)
                target = row[0].row + 1
                for col, value in enumerate(
                        ["Fig6", "Fig. 6", "a, b, c",
                         "Position-pair subsampling curves; reliability "
                         "ceilings and recovered share; pre-fit criterion "
                         "by pair provenance."], start=1):
                    readme.cell(target, col, value)
                break
    for row in readme.iter_rows():
        cell = row[0]
        if isinstance(cell.value, str) and "holds a formula" in cell.value:
            cell.value = cell.value.replace(
                "the cell holds a formula over the source values rather than "
                "a typed result",
                "the cell holds the difference of the source values shown "
                "beside it")
    fig3 = book["Fig3"]
    for row in fig3.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("=D"):
                r = cell.row
                cell.value = round(fig3.cell(r, 4).value
                                   - fig3.cell(r, 3).value, 4)
    for name in ("Fig2", "Fig4", "Fig5"):
        book.remove(book[name])

    sheet = book.create_sheet("Fig2", 2)
    rows = [
        ["Fig. 2 — Complementary contributions of experimental and "
         "structural information"],
        [],
        ["All values are five-fold means on the frozen position-pair split "
         "with population standard deviations (ddof = 0), recomputed on "
         "2026-11-26 by scripts/ablation_frozen.py. An earlier version of "
         "panels b and c reported development runs made before the "
         "evaluation folds were frozen."],
        [],
        ["Panel", "Cross-validation split", "Position-pair mean lookup R2",
         "Mutant amino-acid pair mean lookup R2", "Combined lookup R2",
         "Best lookup R2"],
    ]
    for row in DATA["fig2"]["panel_a"]:
        rows.append(["a", row["label"], row["pair"], row["mut_pair"],
                     row["combined"], row["best"]])
    rows += [
        ["Lookup predictors use the training-fold mean of a group and carry "
         "no structural or physicochemical input; unseen groups fall back to "
         "the training-fold grand mean. The combined rule adds the two means "
         "and subtracts that grand mean once."],
        [],
        ["Panel", "Feature set", "Features", "Residual R2",
         "Between-fold SD"],
    ]
    for key, panel in (("panel_b", "b"), ("panel_c", "c")):
        for row in DATA["fig2"][key]:
            rows.append([panel, row["label"], row["n_features"], row["mean"],
                         row["sd"]])
    rows.append([
        "The last rung of each ladder uses all 113 features and therefore "
        "matches the baseline of 0.3457 reported throughout the article "
        "to within 0.0004; the ladders were refitted separately, and the "
        "small differences (0.3460, 0.3461) are run-to-run variation of the "
        "tree ensemble."])
    for row in rows:
        sheet.append(row)

    sheet = book.create_sheet("Fig4", 4)
    rows = [
        ["Fig. 4 — Structural association and dataset-dependent residual "
         "predictability"],
        [],
        ["Panel", "Dataset", "corr(Cα distance, position-pair residual SD)",
         "Mean |residual| ratio, proximal / distal",
         "Residual prediction R2"],
    ]
    for label, _color, corr, ratio, r2 in DATA["phenotypes"]:
        rows.append(["a, b, c", label.replace("\n", " "), corr, ratio, r2])
    rows += [
        ["The GB1 ratio corresponds to a mean absolute residual of 0.384 "
         "below 6 A against 0.244 above 20 A; the two category means were "
         "not recorded separately for the GRB2 datasets. The Ca distance "
         "feature is computed as described in Methods."],
        [],
        ["Panel", "Series", "Double-mutant variants",
         "Mean double mutants per position pair",
         "Residual prediction R2 (mean of five draws)",
         "Between-draw SD", "Between-fold SD"],
    ]
    for size, per, mean, across, fold in DATA["subsample"]:
        rows.append(["d", "GB1 binding (full)" if across is None
                     else "GB1 binding (subsampled)",
                     size, per, mean, across if across is not None else "",
                     fold])
    for label, size, value, _c, _m in DATA["grb2_points"]:
        rows.append(["d", label, size, "", value, "", ""])
    rows.append([
        "Values are averaged over five independent subsamples at each size "
        "(2026-11-18). An earlier version of this figure reported a single "
        "draw per size. Standard deviations are population standard "
        "deviations (ddof = 0): between-draw across the five draws, "
        "between-fold across the five evaluation folds within a draw. "
        "Subsampling retained the full position-pair coverage of GB1 and "
        "reduced only the number of double mutants. The two GRB2 points are "
        "plotted at their own dataset sizes; no between-fold SD was recorded "
        "for them."])
    for row in rows:
        sheet.append(row)

    sheet = book.create_sheet("Fig5", 5)
    rows = [
        ["Fig. 5 — Standalone and stacked performance of symmetry-preserving "
         "neural networks"],
        [],
        ["Panel a is a schematic of the shared site encoder and the two "
         "prediction heads; it carries no plotted data."],
        [],
        ["Panel", "Model", "Residual R2", "Between-fold SD", "Parameters",
         "Search budget"],
        ["b", "Gradient-boosted baseline (113 features)", 0.3457, 0.0100, "",
         "Four configurations"],
        ["b", "Symmetric MLP head", 0.2507, 0.0593, 196417,
         "Four configurations"],
        ["b", "Distance-modulated symmetric bilinear head", 0.1939, 0.0180,
         274305, "Four configurations"],
        ["The two networks share the site encoder and differ only in the "
         "prediction head, and both received the same search budget as the "
         "baseline."],
        [],
        ["Panel", "Configuration", "Residual R2", "Between-fold SD",
         "Difference from baseline", "Difference from shuffled control"],
    ]
    base, nn, ctrl = DATA["stacked"]
    rows += [
        ["c", base[0], base[1], base[2], "", ""],
        ["c", nn[0].replace("\n", " "), nn[1], nn[2],
         round(nn[1] - base[1], 4), DATA["net"]],
        ["c", ctrl[0].replace("\n", " "), ctrl[1], ctrl[2], "", ""],
    ]
    rows += [
        ["The neural-network feature was generated by nested position-pair "
         "cross-validation, so no row received a feature value from a network "
         "that had seen it. The shuffled control breaks the correspondence "
         "between predictions and position pairs, isolating the contribution "
         "of the feature from the effect of adding one more column."],
        ["Fold-level values for the shuffled control were recovered in the "
         "2026-11-18 re-run and its between-fold SD is reported here; an "
         "earlier version of this legend stated that no such SD was "
         "retained. All between-fold standard deviations are population "
         "standard deviations (ddof = 0); the two permutation-null SDs in "
         "the next row use the sample correction (ddof = 1)."],
        ["Shuffling the feature within each evaluation split over 20 "
         "permutations placed the net contribution at +0.0402 against a null "
         "mean of 0.3449 (SD 0.00089), a standardized distance of 45 SD, "
         "with p = 0.048, the lowest value attainable with 20 permutations. "
         "Permuting position-pair labels instead gave +0.0400 against a null "
         "mean of 0.3451 (SD 0.00108), 37 SD."],
        ["These values are on the residual scale only and are not combined "
         "with the epistasis values of Fig. 3."],
    ]
    for row in rows:
        sheet.append(row)

    # ---------------------------------------------------------- Fig6 시트
    if "Fig6" in book.sheetnames:
        book.remove(book["Fig6"])
    f = load_validation()
    curve = f["gb1_pair_curve"]["sizes"]
    two, three = f["tsuboyama_measure2"], f["tsuboyama_measure3"]
    strata = f["tsuboyama_strata"]
    arms = {a["label"]: a for a in three["arms"]}
    sheet = book.create_sheet("Fig6", 6)
    rows = [
        ["Fig. 6 — Headroom, the pre-fit criterion and the effect of "
         "position-pair density in an independent proteolysis dataset"],
        [],
        #: 두 자료의 상한이 다르다 (0.809 대 0.8065) — 머리글을 중립으로 둔다.
        ["Panel", "Position pairs", "Variants", "Residual R2",
         "SD across draws", "Share of that dataset's reliability"],
    ]
    for row in curve:
        rows.append(["a (GB1)", row["pairs"], row["rows"], row["mean"],
                     "" if row["draws"] == 1 else row["sd"],
                     round(row["mean"] / 0.809, 4)])
    for row in f["tsuboyama_pair_curve"]["sizes"]:
        rows.append(["a (proteolysis)", row["pairs"], row["rows"],
                     row["mean"], "" if row["draws"] == 1 else row["sd"],
                     round(row["mean"] / three["ceiling"], 4)])
    rows += [
        ["a", f"{two['pairs']} (proteolysis dataset, not a subsample)",
         two["cells"], arms["57개 / 위치쌍 분할"]["r2"], "",
         round(arms["57개 / 위치쌍 분할"]["r2"] / three["ceiling"], 4)],
        ["Subsampling drew whole position pairs and left the variants within "
         "each pair intact, five draws at each size; the full set is a "
         "single exact value. The proteolysis row is the measured dataset at "
         "its own pair count, not a subsample, and its share is taken "
         "against its own reliability."],
        [],
        ["Panel", "Dataset", "Reliability ceiling", "95% CI lower",
         "95% CI upper", "Residual R2 recovered", "Share recovered"],
        ["b", "GB1 binding", 0.809, 0.796, 0.821, 0.3457,
         round(0.3457 / 0.809, 4)],
        ["b", "Proteolysis (Tsuboyama et al.)", two["ceiling"], two["ceiling_ci"][0],
         two["ceiling_ci"][1], arms["57개 / 위치쌍 분할"]["r2"],
         round(arms["57개 / 위치쌍 분할"]["r2"] / three["ceiling"], 4)],
        ["The GB1 interval is a position-pair bootstrap; the proteolysis "
         "interval is a domain-level cluster bootstrap over 2,000 draws. "
         "Both recovered values are under position-pair grouping."],
        [],
        ["Panel", "Pair set", "Pairs",
         "corr(Ca distance, position-pair residual SD)"],
        ["c", "GB1 binding", 1485, -0.248],
        ["c", "Proteolysis, designs naming their positions",
         strata["pairs"]["dmutv"], strata["criterion"]["dmutv"]],
        ["c", "Proteolysis, engineered hydrogen-bond networks",
         strata["pairs"]["hnet"], strata["criterion"]["hnet"]],
        ["The pooled value over all " + str(two["pairs"]) + " proteolysis "
         "pairs is " + f"{two['criterion']['d_ca']:.3f}" + " with a 95% CI of "
         + f"{two['criterion']['ci'][0]:.3f} to "
           f"{two['criterion']['ci'][1]:.3f}" + ". It is a mixture of the two "
         "strata shown and is plotted as a dashed line in panel c."],
    ]
    for row in rows:
        sheet.append(row)

    book.save(path)
    print(f"저장: {path}  (Fig2·Fig4·Fig5·Fig6 시트 재작성, README·Fig3 수정)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data", action="store_true",
                        help="Additional_file_6 의 그림 시트도 다시 쓴다")
    options = parser.parse_args()

    style()
    OUT.mkdir(parents=True, exist_ok=True)
    figure1(OUT / "Fig1.png")
    figure2(OUT / "Fig2.png")
    figure3(OUT / "Fig3.png")
    figure4(OUT / "Fig4.png")
    figure5(OUT / "Fig5.png")
    figure6(OUT / "Fig6.png")
    if options.source_data:
        source_data(ROOT / "additional_files"
                    / "Additional_file_6_figure_source_data.xlsx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
