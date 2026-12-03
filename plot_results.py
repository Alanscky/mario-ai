"""
Genera las gráficas del avance / reporte a partir de lo que ya está en el repo.

    python plot_results.py

Lee:
    models/<config>/episodes.csv          -> curvas de aprendizaje (entrenamiento)
    results/<config>_100/episodes.csv     -> evaluación de 100 intentos
Escribe en results/figuras/:
    1_aprendizaje.png      progreso y % de banderas durante el entrenamiento
    2_comparacion.png      finalización, puntos y tiempo de cada configuración
    3_muertes.png          dónde falla cada configuración (análisis de errores)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/figuras")
FLAG_X = 3161

# Un color fijo por configuración (C refinada es la misma entidad que C)
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "C+D": "#e87ba4"}
TEXT, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"

# nombre en la gráfica -> (carpetas de entrenamiento en models/, carpeta de evaluación en results/)
CONFIGS = {
    "A":              (["config_a"],                "config_a_100"),
    "B":              (["config_b"],                "config_b_100"),
    "C (2M)":         (["config_c"],                "config_c_100"),
    "C (4M)":          (["config_c", "config_c_4m"], "config_c_4m_100"),
    "D (4M)":          (["config_d"],                "config_d_100"),
    "C+D (6M)":        (["config_cd"],               "config_cd_100"),   # continúa desde C (4M)
}


def color(name: str) -> str:
    return COLORS["C+D"] if name.startswith("C+D") else COLORS[name[0]]


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def load_training(folders):
    parts = [pd.read_csv(f"models/{f}/episodes.csv") for f in folders if Path(f"models/{f}/episodes.csv").exists()]
    if not parts:
        return None
    return pd.concat(parts).sort_values("timesteps")


def plot_learning():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("A", "B", "C (4M)", "D (4M)", "C+D (6M)"):
        d = load_training(CONFIGS[name][0])
        if d is None:
            continue
        label = "C+D" if name.startswith("C+D") else name[0]
        roll = d.rolling(300, min_periods=50)
        x = d["timesteps"] / 1e6
        axes[0].plot(x, roll["x_pos"].mean() / FLAG_X * 100, color=color(name), lw=2, label=label)
        axes[1].plot(x, roll["flag_get"].mean() * 100, color=color(name), lw=2, label=label)
    for ax, t, y in ((axes[0], "Progreso promedio en el nivel", "% del nivel (media móvil de 300 episodios)"),
                     (axes[1], "Episodios que llegan a la bandera", "% de episodios (media móvil de 300)")):
        style(ax, t, "Pasos de entrenamiento (millones)", y)
        ax.set_ylim(0, 100)
        ax.axvline(2, color=MUTED, lw=1, ls=":")
        ax.legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.axvline(4, color=MUTED, lw=1, ls=":")
        ax.text(2.05, 3, "fin de A y B", color=MUTED, fontsize=8)
        ax.text(4.05, 3, "C+D parte de C", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "1_aprendizaje.png", dpi=160)
    plt.close(fig)


def eval_rows():
    rows = []
    for name, (_, ev) in CONFIGS.items():
        p = Path(f"results/{ev}/episodes.csv")
        if not p.exists():
            continue
        d = pd.read_csv(p)
        done = d[d["completed"] == 1]
        final = "final_score" if "final_score" in d else "score"
        has_fw = "fireworks" in d
        flag = done["flag_points"].mean() if "flag_points" in d else float("nan")
        fw = done["fireworks"].mean() if has_fw else 0.0
        if not has_fw:
            print(f"  Aviso: {ev} se evaluó antes de separar los fuegos; vuelve a evaluarlo "
                  f"para separar asta y fuegos.")
        rows.append({"name": name, "completion": d["completed"].mean() * 100,
                     "score": done[final].mean(), "flag": flag, "fireworks": fw, "split": has_fw,
                     "frames": done["frames"].median(), "data": d})
    return rows


def plot_comparison(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    axes = axes.ravel()
    metrics = (("completion", "Completan el nivel", "% de 100 intentos", "{:.0f}%"),
               ("score", "Puntaje final al completar", "promedio de los intentos completados", "{:,.0f}"),
               ("flag", "Asta + fuegos artificiales", "promedio (máximo 8,000)", "{:,.0f}"),
               ("frames", "Tiempo al completar", "fotogramas (mediana, menos es mejor)", "{:.0f}"))
    names = [r["name"] for r in rows]
    for ax, (key, title, ylab, fmt) in zip(axes, metrics):
        vals = [r[key] for r in rows]
        if key == "frames":
            # Diferencias de pocos fotogramas: puntos (no barras) para no exagerarlas con un eje recortado
            ax.scatter(names, vals, s=110, color=[color(n) for n in names], edgecolor="white",
                       linewidth=2, zorder=3)
            for n, v in zip(names, vals):
                ax.text(n, v + 1.5, f"{v:.0f}\n({v / 60:.2f} s)", ha="center", va="bottom",
                        fontsize=8, color=TEXT)
            ax.set_ylim(min(vals) - 10, max(vals) + 15)
        elif key == "flag":
            asta = [r["flag"] for r in rows]
            fw = [r["fireworks"] for r in rows]
            cols = [color(n) for n in names]
            ax.bar(names, asta, color=cols, width=0.6, edgecolor="white", linewidth=2, label="asta")
            ax.bar(names, fw, bottom=asta, color=cols, alpha=0.45, width=0.6, edgecolor="white",
                   linewidth=2, hatch="///", label="fuegos")
            for n, a, f in zip(names, asta, fw):
                ax.text(n, a + f, f"{a + f:,.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
            ax.set_ylim(0, 8000 * 1.12)
            ax.axhline(8000, color=MUTED, lw=1, ls=":")
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor="#9b9a94", label="asta"),
                               Patch(facecolor="#9b9a94", alpha=0.45, hatch="///", label="fuegos")],
                      frameon=False, fontsize=8, loc="center left")
        else:
            bars = ax.bar(names, vals, color=[color(n) for n in names], width=0.6,
                          edgecolor="white", linewidth=2)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                        ha="center", va="bottom", fontsize=9, color=TEXT)
            ax.set_ylim(0, max(vals) * 1.15)
        style(ax, title, ylabel=ylab)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "2_comparacion.png", dpi=160)
    plt.close(fig)


def plot_deaths(rows):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for i, r in enumerate(rows):
        dead = r["data"][r["data"]["completed"] == 0]
        jitter = (np.random.default_rng(i).random(len(dead)) - 0.5) * 0.35
        timeout = (dead["end_reason"] == "tiempo").to_numpy() if "end_reason" in dead else np.zeros(len(dead), bool)
        ax.scatter(dead["x_end"][~timeout], (i + jitter)[~timeout], s=60, color=color(r["name"]), alpha=0.7,
                   edgecolor="white", linewidth=2, zorder=3)
        ax.scatter(dead["x_end"][timeout], (i + jitter)[timeout], s=70, color=color(r["name"]), marker="X",
                   edgecolor="white", linewidth=1, zorder=3)
        ax.text(FLAG_X + 40, i, f"{len(dead)} fallas", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.set_xlim(0, FLAG_X + 300)
    ax.axvline(FLAG_X, color=MUTED, lw=1, ls=":")
    ax.text(FLAG_X, -0.55, "bandera", ha="center", va="bottom", fontsize=8, color=MUTED)
    style(ax, "Dónde falla Mario (cada punto es un intento fallido de 100; × = se acabó el tiempo)", "Posición en el nivel (x)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "3_muertes.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_learning()
    rows = eval_rows()
    if rows:
        plot_comparison(rows)
        plot_deaths(rows)
        print("\nResumen de la evaluación (100 intentos):")
        print(pd.DataFrame([{k: v for k, v in r.items() if k not in ("data", "split")} for r in rows])
              .round(1).to_string(index=False))
    print(f"\nGráficas guardadas en {OUT}/")


if __name__ == "__main__":
    main()
