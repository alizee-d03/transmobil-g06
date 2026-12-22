"""Figures du rapport qui ne viennent pas d'un module : segments Mondrian, rejeu avec et sans ACI,
et extraction des graphiques du notebook T06.

Utilisation (depuis la racine du dépôt, après make calibrate et deux rejeux) :
    python docs/rapport/figures_rapport.py <rejeu sans ACI.csv> <rejeu avec ACI.csv>
-> docs/rapport/figures/{mondrian_segments,rejeu_aci,eda_1..6}.png
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("docs/rapport/figures")


def eda_figures() -> None:
    nb = json.loads(Path("notebooks/T06_analyse_exploratoire.ipynb").read_text(encoding="utf-8"))
    images = [
        o["data"]["image/png"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in o.get("data", {})
    ]
    for i, img in enumerate(images, start=1):
        (OUT / f"eda_{i}.png").write_bytes(base64.b64decode(img))


def mondrian_figure() -> None:
    seg = json.loads(Path("metrics.json").read_text(encoding="utf-8"))["intervals"]["mondrian"][
        "coverage_by_segment"
    ]
    labels = list(seg)
    colors = {"brt": "#2a6fdb", "bus": "#e08a1e", "minibus": "#3a9e5f"}
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(labels)), list(seg.values()), color=[colors[k.split("|")[0]] for k in labels])
    ax.axhline(0.90, color="k", ls="--", lw=1, label="niveau visé 90 %")
    ax.axhline(0.85, color="tab:red", ls=":", lw=1, label="seuil de la grille 0,85")
    ax.set_xticks(range(len(labels)))
    ticks = [k.replace("|", "\n").replace("_", "\n").replace("legere", "légère") for k in labels]
    ax.set_xticklabels(ticks, fontsize=7)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("couverture en septembre")
    ax.set_title("CQR Mondrian : couverture par segment mode × pointe × météo")
    for mode, c in colors.items():
        ax.bar([0], [0], color=c, label=mode)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "mondrian_segments.png", dpi=120)
    plt.close(fig)


def replay_figure(without: Path, with_aci: Path) -> None:
    a, b = pd.read_csv(without, parse_dates=["date"]), pd.read_csv(with_aci, parse_dates=["date"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax.plot(a["date"], a["couverture_7j"], label="sans ACI (α fixe)", lw=1.8)
    ax.plot(b["date"], b["couverture_7j"], label="avec ACI (γ = 0,001)", lw=1.8)
    ax.plot(b["date"], b["couverture_brt"], label="avec ACI : BRT seul", lw=1, ls="-.")
    ax.axhline(0.90, color="k", ls="--", lw=1, label="niveau visé 90 %")
    ax.axhline(0.85, color="tab:red", ls=":", lw=1, label="seuil d'alerte 85 %")
    ax.set_ylabel("couverture glissante sur 7 jours")
    ax.set_title("Rejeu de septembre dans l'API")
    ax.legend(fontsize=8)
    ax2.plot(b["date"], b["alpha_t"], color="tab:orange")
    ax2.axhline(0.10, color="k", ls="--", lw=1)
    ax2.set_ylabel("α_t en fin de journée")
    ax2.set_title("Niveau de l'ACI")
    for x in (ax, ax2):
        x.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "rejeu_aci.png", dpi=120)
    plt.close(fig)
    late = b[b["date"] >= "2025-09-14"]
    print(
        "moyenne jour sans / avec :",
        round(a["couverture_jour"].mean(), 3),
        round(b["couverture_jour"].mean(), 3),
    )
    print("7 j avec ACI dès le 14/09 :", late["couverture_7j"].min(), late["couverture_7j"].max())
    print("BRT avec ACI :", b["couverture_brt"].min(), b["couverture_brt"].max())
    print("bus avec ACI dès le 14/09 :", late["couverture_bus"].min(), late["couverture_bus"].max())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    eda_figures()
    mondrian_figure()
    replay_figure(Path(sys.argv[1]), Path(sys.argv[2]))
