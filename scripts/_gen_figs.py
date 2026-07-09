# Regenera las figuras 01-10 desde los artefactos JSON actualizados (sin tiene_avicena).
# Las beeswarm 11/12 las produce _pipeline_sin_avicena.py (requieren SHAP en vivo).
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "bases"
F = "_doc/figs"
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 11})

BLUE, GREEN, RED, ORANGE, PURPLE, GRAY = "#4878a8", "#5aa85a", "#c44e52", "#dd8452", "#8172b3", "#9a9a9a"


def load(name):
    return json.load(open(f"{B}/{name}", encoding="utf-8"))


def pick(lst, name):
    for d in lst:
        if d["modelo"] == name:
            return d
    raise KeyError(name)


def save(fig, fname):
    fig.tight_layout()
    fig.savefig(f"{F}/{fname}", bbox_inches="tight")
    plt.close(fig)
    print("  ->", fname)


# ── 01 Embudo (mujeres >=18) ─────────────────────────────────────────────────
fn = load("funnel_ge18.json")["totales"]["train"]
vals = [fn["pob"], fn["cont"], fn["neg"], fn["pos"]]
labels = ["Pob. T\n(≥18, sin mama)", "Continuidad\nT→T+1", "Negativos\n(label=0)", "Positivos\n(label=1)"]
cols = [BLUE, GREEN, RED, ORANGE]
fig, ax = plt.subplots(figsize=(9, 5.2))
bars = ax.bar(labels, vals, color=cols, edgecolor="white")
ax.set_yscale("log")
ax.set_ylabel("Registros (escala log)")
ax.set_title("Embudo de construcción — conjunto de entrenamiento (2 pares)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}", ha="center", va="bottom", fontsize=10)
ax.set_ylim(top=max(vals) * 3)
ax.grid(axis="y", ls=":", alpha=0.4)
save(fig, "01_embudo_dataset.png")

# ── 02 / 03  comparativa de modelos ──────────────────────────────────────────
f4 = load("metricas_fase4.json")["validacion_2023_2024"]
f5 = load("tuning_fase5.json")
f5v = f5["validacion_fase5"]
spw1 = f"LGB-spw{f5['mejor_spw']}-native"
f5b = load("tuning_perdedores.json")["validacion_fase5b"]
rf = load("metricas_rf.json")["validacion"]

# spw "roto" de fase4 (neg/pos enteros)
neg = next(d for d in load("metricas_fase4.json")["validacion_2023_2024"] if d["modelo"] == "LightGBM-spw")
spw_roto = round(4284223 / 1857)

# (etiqueta, dict_metricas, color)
M02 = [
    (f"LightGBM-spw (roto, spw={spw_roto})", pick(f4, "LightGBM-spw"), GRAY),
    ("LR-balanced", pick(f4, "LR-balanced"), GRAY),
    ("LR-balanced (tuneado)", pick(f5b, "LR-balanced-tuned"), GRAY),
    ("LR-SMOTE", pick(f4, "LR-SMOTE"), GRAY),
    ("LR-SMOTE (tuneado)", pick(f5b, "LR-SMOTE-tuned"), GRAY),
    ("XGBoost-spw (sin tunear)", pick(f4, "XGBoost-spw"), BLUE),
    ("LGB-SMOTE (tuneado F5)", pick(f5v, "LGB-SMOTE-tuned"), BLUE),
    ("LightGBM-SMOTE (F4)", pick(f4, "LightGBM-SMOTE"), BLUE),
    ("Random Forest (tuneado)", rf, ORANGE),
    (f"LightGBM spw={f5['mejor_spw']} (F5, ex-ganador)", pick(f5v, spw1), GREEN),
    ("XGBoost tuneado (F5b, GANADOR)", pick(f5b, "XGBoost-tuned-native"), RED),
]
M02.sort(key=lambda t: t[1]["AUC_PR"])
base_rate = load("umbral_operativo.json")["tasa_base"] * 100
fig, ax = plt.subplots(figsize=(10, 6))
ypos = np.arange(len(M02))
ax.barh(ypos, [m[1]["AUC_PR"] for m in M02], color=[m[2] for m in M02], edgecolor="white")
ax.set_yticks(ypos)
ax.set_yticklabels([m[0] for m in M02])
for i, m in enumerate(M02):
    ax.text(m[1]["AUC_PR"] + 0.0004, i, f"{m[1]['AUC_PR']:.4f}", va="center", fontsize=9)
ax.set_xlabel("AUC-PR (validación temporal 2023→2024)")
ax.set_title(f"Comparación de modelos — AUC-PR (tasa base {base_rate:.3f}%)".replace(".", ",", 1))
ax.set_xlim(0, max(m[1]["AUC_PR"] for m in M02) * 1.12)
ax.grid(axis="x", ls=":", alpha=0.4)
save(fig, "02_comparacion_modelos.png")

# 03 recall@top-k
ks = [0.5, 1.0, 5.0, 10.0]
kkeys = ["recall@top0.5%", "recall@top1.0%", "recall@top5.0%", "recall@top10.0%"]
M03 = [
    ("XGBoost tuneado (F5b)", pick(f5b, "XGBoost-tuned-native")),
    (f"LightGBM spw={f5['mejor_spw']} (F5)", pick(f5v, spw1)),
    ("LightGBM-SMOTE (F4)", pick(f4, "LightGBM-SMOTE")),
    ("Random Forest (tuneado)", rf),
    ("XGBoost-spw (F4)", pick(f4, "XGBoost-spw")),
    ("LR-SMOTE (F4)", pick(f4, "LR-SMOTE")),
]
fig, ax = plt.subplots(figsize=(9, 5.6))
for name, d in M03:
    ax.plot(ks, [d[k] for k in kkeys], marker="o", label=name)
ax.set_xlabel("Top-k% de la población")
ax.set_ylabel("Recall (casos captados)")
ax.set_title("Recall@top-k% — validación 2023→2024")
ax.legend(fontsize=9)
ax.grid(ls=":", alpha=0.4)
save(fig, "03_recall_topk.png")

# ── 04 barrido spw ───────────────────────────────────────────────────────────
sw = f5["spw_sweep"]
xs = [s[0] for s in sw]
ys = [s[1] for s in sw]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(xs, ys, marker="s", color=RED)
ax.set_xscale("log")
ax.axhline(ys[0], ls="--", color="gray", lw=1)
for x, y in zip(xs, ys):
    ax.text(x, y + 0.0008, f"{y:.3f}", ha="center", fontsize=9)
ax.set_xlabel("scale_pos_weight (escala log)")
ax.set_ylabel("AUC-PR (CV)")
ax.set_title(f"LightGBM: el reponderado degrada el ranking (spw={f5['mejor_spw']} es óptimo)")
ax.grid(ls=":", alpha=0.4)
save(fig, "04_spw_sweep.png")

# ── 05 SHAP XGBoost (top 20) ─────────────────────────────────────────────────
sx = load("shap_xgboost.json")["mean_abs_shap"]
items = sorted(sx.items(), key=lambda kv: kv[1], reverse=True)[:20][::-1]
fig, ax = plt.subplots(figsize=(9, 8))
ax.barh([k for k, _ in items], [v for _, v in items], color=RED, edgecolor="white")
ax.set_xlabel("mean|SHAP|")
ax.set_title("SHAP — XGBoost ganador (top 20)")
ax.grid(axis="x", ls=":", alpha=0.4)
save(fig, "05_shap_xgboost.png")

# ── 06 SHAP LightGBM (top 20) ────────────────────────────────────────────────
sl = f5["shap_contribucion"]
itemsl = sorted(sl.items(), key=lambda kv: kv[1], reverse=True)[:20][::-1]
fig, ax = plt.subplots(figsize=(9, 8))
ax.barh([k for k, _ in itemsl], [v for _, v in itemsl], color=BLUE, edgecolor="white")
ax.set_xlabel("mean|SHAP|")
ax.set_title(f"SHAP — LightGBM spw={f5['mejor_spw']} (top 20)")
ax.grid(axis="x", ls=":", alpha=0.4)
save(fig, "06_shap_lightgbm.png")

# ── 07 features con contribucion ~0 (XGBoost) ────────────────────────────────
near = sorted(sx.items(), key=lambda kv: kv[1])[:14]  # 14 menores
near = sorted(near, key=lambda kv: kv[1], reverse=True)  # mayor arriba dentro del grupo
fig, ax = plt.subplots(figsize=(9.5, 6.5))
ax.barh([k for k, _ in near][::-1], [v for _, v in near][::-1], color=PURPLE, edgecolor="white")
ax.set_xlabel("mean|SHAP|")
ax.set_title("Características con contribución ~0 (XGBoost)")
ax.grid(axis="x", ls=":", alpha=0.4)
save(fig, "07_flags_cero.png")

# ── 08 curva de operacion (estratificado) ────────────────────────────────────
uo = load("umbral_operativo.json")["curva_estratificada"]
xk = [r["top_k%"] for r in uo]
rec = [r["recall"] for r in uo]
nns = [r["NNS"] for r in uo]
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.plot(xk, rec, marker="o", color=GREEN, label="Recall")
ax.set_xlabel("Top-k% (estratificado por regional)")
ax.set_ylabel("Recall", color=GREEN)
ax.tick_params(axis="y", labelcolor=GREEN)
ax2 = ax.twinx()
ax2.plot(xk, nns, marker="s", color=RED, label="NNS")
ax2.set_ylabel("NNS (a tamizar por caso)", color=RED)
ax2.tick_params(axis="y", labelcolor=RED)
ax.set_title("Curva de operación del programa de tamización")
ax.grid(ls=":", alpha=0.4)
save(fig, "08_curva_operacion.png")

# ── 09 estructura por edad ───────────────────────────────────────────────────
oe = load("operativo_edad.json")["estructura_edad"]
bandas = [r["banda"] for r in oe]
pcas = [r["%_casos"] for r in oe]
tasa = [r["tasa_banda%"] for r in oe]
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.bar(bandas, pcas, color=BLUE, edgecolor="white")
ax.set_xlabel("Banda de edad")
ax.set_ylabel("% de casos incidentes", color=BLUE)
ax.tick_params(axis="y", labelcolor=BLUE)
ax2 = ax.twinx()
ax2.plot(bandas, tasa, marker="o", color=RED)
ax2.set_ylabel("Tasa de incidencia banda (%)", color=RED)
ax2.tick_params(axis="y", labelcolor=RED)
ax.axvline(1.5, ls="--", color="gray", lw=1.2)
ax.text(1.55, max(pcas) * 0.9, "corte 45", fontsize=9)
ax.set_title("Estructura por edad de los casos incidentes")
save(fig, "09_estructura_edad.png")

# ── 10 dimensionamiento A/B ──────────────────────────────────────────────────
ab = load("diseno_abtest.json")["casos_requeridos"]
xeff = [f"{int(r['temprano_interv%'])}%" for r in ab]
ncasos = [r["casos_por_brazo"] for r in ab]
fig, ax = plt.subplots(figsize=(9, 5.2))
bars = ax.bar(xeff, ncasos, color=ORANGE, edgecolor="white")
ax.set_yscale("log")
for b, v in zip(bars, ncasos):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.04, f"{v}", ha="center", va="bottom", fontsize=9)
ax.set_xlabel("% estadio temprano en intervención (base control 54%)")
ax.set_ylabel("Casos requeridos por brazo")
ax.set_title("Dimensionamiento A/B (poder 80%, alpha 0,05)")
ax.grid(axis="y", ls=":", alpha=0.4)
save(fig, "10_poder_ab.png")

print("Figuras 01-10 regeneradas.")
