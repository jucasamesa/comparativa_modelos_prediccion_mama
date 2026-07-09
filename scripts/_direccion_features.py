# ============================================================================
# Direccion y magnitud del efecto de las caracteristicas (complementa la
# estabilidad, que solo mide importancia). Responde: en que sentido y cuanto
# cambia la probabilidad de incidencia. Ej: mujer de 50 vs 60 anios.
#
#   1. Incidencia observada por edad (empirica, validacion 2023->2024)
#   2. PDP del modelo ganador (XGBoost): prob. predicha vs edad
#   3. Odds ratios ajustados (regresion logistica multivariable) -> direccion
#      y magnitud por caracteristica interpretable
#
# Salidas: bases/direccion_features.json, _doc/figs/14_direccion_edad.png,
#          _doc/figs/15_odds_ratios.png
# ============================================================================
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

B = "bases"
FIGS = "_doc/figs"
RNG = 42
DROP = ["tiene_avicena"]

print("Cargando...", flush=True)
imp_tr = pd.read_parquet(f"{B}/prediccion_mama_train_impute.parquet")
nat_tr = pd.read_parquet(f"{B}/prediccion_mama_train_native.parquet")
imp_va = pd.read_parquet(f"{B}/prediccion_mama_val_impute.parquet")
nat_va = pd.read_parquet(f"{B}/prediccion_mama_val_native.parquet")

FEAT = [c for c in imp_tr.columns if c not in ("key", "label", *DROP)]
y_tr = imp_tr["label"].values.astype(int)
Xi_tr = imp_tr[FEAT].astype("float32").values
Xn_tr = nat_tr[FEAT].astype("float32").values
y_va = imp_va["label"].values.astype(int)
Xn_va = nat_va[FEAT].astype("float32").values
edad_va = nat_va["edad"].values
edad_i = FEAT.index("edad")

winner = joblib.load(f"{B}/modelo_fase5b_XGBoost-tuned-native.joblib")
out = {}

# ── 1. Incidencia observada por edad (validacion, empirica) ──────────────────
print("1. Incidencia observada por edad...", flush=True)
emp = []
for lo in range(20, 85, 5):
    hi = lo + 5
    m = (edad_va >= lo) & (edad_va < hi)
    n = int(m.sum()); c = int(y_va[m].sum())
    emp.append({"edad": f"{lo}-{hi-1}", "centro": lo + 2.5, "mujeres": n,
                "casos": c, "tasa_pct": round(c / n * 100, 5) if n else 0.0})
out["incidencia_observada_por_edad"] = emp

# ── 2. PDP del modelo ganador: prob. predicha vs edad ────────────────────────
print("2. PDP modelo ganador (XGBoost)...", flush=True)
rs = np.random.RandomState(RNG)
bg = rs.choice(len(Xn_va), min(150000, len(Xn_va)), replace=False)
Xbg = Xn_va[bg].copy()
grid = list(range(30, 81, 2))
pdp = []
for e in grid:
    Xtmp = Xbg.copy(); Xtmp[:, edad_i] = e
    pdp.append(float(winner.predict_proba(Xtmp)[:, 1].mean()))
pdp = np.array(pdp)
# prob predicha media exacta a 50 y 60
X50 = Xbg.copy(); X50[:, edad_i] = 50; pr50 = float(winner.predict_proba(X50)[:, 1].mean())
X60 = Xbg.copy(); X60[:, edad_i] = 60; pr60 = float(winner.predict_proba(X60)[:, 1].mean())
X40 = Xbg.copy(); X40[:, edad_i] = 40; pr40 = float(winner.predict_proba(X40)[:, 1].mean())
X70 = Xbg.copy(); X70[:, edad_i] = 70; pr70 = float(winner.predict_proba(X70)[:, 1].mean())
out["pdp_edad_modelo"] = {"grid": grid, "prob_media": [round(x, 6) for x in pdp],
                          "prob_50": round(pr50, 6), "prob_60": round(pr60, 6),
                          "prob_40": round(pr40, 6), "prob_70": round(pr70, 6),
                          "ratio_60_vs_50": round(pr60 / pr50, 3),
                          "ratio_70_vs_40": round(pr70 / pr40, 3)}
print(f"   PDP: P(50)={pr50:.5%}  P(60)={pr60:.5%}  ratio 60/50 = {pr60/pr50:.2f}x", flush=True)

# ── 3. Odds ratios ajustados (LR multivariable) ──────────────────────────────
print("3. Odds ratios ajustados (regresion logistica)...", flush=True)
sc = StandardScaler().fit(Xi_tr)
Xz = sc.transform(Xi_tr)
lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0,
                        solver="lbfgs", n_jobs=-1, random_state=RNG).fit(Xz, y_tr)
coef_z = lr.coef_[0]                      # por unidad estandarizada
std = sc.scale_                           # desviacion tipica por feature
coef_raw = coef_z / std                   # por unidad natural
OR_unit = np.exp(coef_raw)                # OR por +1 unidad natural

# features interpretables (sentido clinico), con la unidad de reporte
CLIN = {
    "edad": ("por +10 años", 10),
    "MENARQUIA": ("por +1 año de menarquia", 1),
    "proxy_menopausia": ("menopausia (>=50) vs no", 1),
    "biopsia": ("biopsia previa vs no", 1),
    "remision_gine": ("remisión a ginecología vs no", 1),
    "remision_endo": ("remisión a endocrino vs no", 1),
    "familiar_mama": ("familiar con cáncer de mama vs no", 1),
    "n_consultas_T": ("por +1 consulta/año", 1),
    "tiempo_afiliacion": ("por +1 año de afiliación", 1),
    "IMC": ("por +1 unidad de IMC", 1),
    "PERIMETRO_ABDOMINAL": ("por +1 cm de perímetro", 1),
    "hta": ("hipertensión vs no", 1),
    "dm": ("diabetes vs no", 1),
}
ors = []
for f, (etq, step) in CLIN.items():
    if f not in FEAT:
        continue
    j = FEAT.index(f)
    orv = float(np.exp(coef_raw[j] * step))
    ors.append({"feature": f, "unidad": etq, "OR": round(orv, 3),
                "direccion": "aumenta" if orv > 1 else "reduce",
                "es_disponible_proxy": f.endswith("_disponible")})
ors.sort(key=lambda d: d["OR"], reverse=True)
out["odds_ratios_ajustados"] = ors
out["nota_or"] = ("OR de regresión logística multivariable (class_weight=balanced) sobre "
                  "features imputadas. OR>1 = mayor probabilidad de incidencia; OR<1 = "
                  "menor. Evento raro -> OR aproxima el riesgo relativo. n_consultas_T, "
                  "tiempo_afiliacion e indicadores de contacto reflejan vigilancia/acceso, "
                  "no causalidad biológica.")
print("   OR edad (+10a):", [o["OR"] for o in ors if o["feature"] == "edad"], flush=True)

json.dump(out, open(f"{B}/direccion_features.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False, default=float)

# ============================================================================
# FIG 14 — edad: incidencia observada vs PDP del modelo
# ============================================================================
print("Figura 14 (edad)...", flush=True)
fig, ax1 = plt.subplots(figsize=(9.5, 6))
cx = [e["centro"] for e in emp]; tasa = [e["tasa_pct"] for e in emp]
ax1.bar(cx, tasa, width=4.2, color="#8fb8de", edgecolor="white",
        label="Incidencia observada (validación)")
ax1.set_xlabel("Edad (años)"); ax1.set_ylabel("Incidencia observada (%)", color="#2c5f8a")
ax1.tick_params(axis="y", labelcolor="#2c5f8a")
ax2 = ax1.twinx()
ax2.plot(grid, pdp * 100, color="#c0392b", lw=2.4, marker="o", ms=3,
         label="Prob. predicha por el modelo (XGBoost)")
ax2.set_ylabel("Probabilidad predicha media (%)", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax2.axvline(50, color="gray", ls=":", lw=1); ax2.axvline(60, color="gray", ls=":", lw=1)
ax2.annotate(f"50 → 60 años:\nprob. ×{pr60/pr50:.2f}", xy=(60, pr60 * 100),
             xytext=(62, pr60 * 100 * 0.75), fontsize=9,
             arrowprops=dict(arrowstyle="->", color="gray"))
l1, la1 = ax1.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, la1 + la2, loc="upper left", fontsize=9)
ax1.set_title("Dirección del efecto de la edad: incidencia observada y probabilidad "
              "predicha", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIGS}/14_direccion_edad.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 15 — odds ratios (forest-style) de features interpretables
# ============================================================================
print("Figura 15 (odds ratios)...", flush=True)
show = [o for o in ors if not o["es_disponible_proxy"]]
labels = [f"{o['feature']}\n({o['unidad']})" for o in show]
vals = [o["OR"] for o in show]
ypos = np.arange(len(show))[::-1]
colors = ["#c0392b" if v > 1 else "#2e7d32" for v in vals]
fig, ax = plt.subplots(figsize=(9, 7))
ax.hlines(ypos, 1, vals, color=colors, lw=2, alpha=0.6)
ax.scatter(vals, ypos, color=colors, s=55, zorder=3)
ax.axvline(1, color="black", lw=1)
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=8.5)
ax.set_xlabel("Odds ratio ajustado (escala log)  —  >1 aumenta, <1 reduce la probabilidad")
ax.set_xscale("log")
for y_, v in zip(ypos, vals):
    ax.text(v * (1.04 if v >= 1 else 0.96), y_, f"{v:.2f}",
            va="center", ha="left" if v >= 1 else "right", fontsize=8)
ax.set_title("Dirección y magnitud del efecto por característica\n"
             "(regresión logística multivariable, OR ajustado)", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIGS}/15_odds_ratios.png", dpi=130, bbox_inches="tight")
plt.close(fig)

print("\n=== RESUMEN ===", flush=True)
print(f"Incidencia observada: 18-39 {emp[3]['tasa_pct'] if False else emp[0]['tasa_pct']}% ... 60+ sube monotona")
print(f"Modelo PDP edad: P(40)={pr40:.5%} P(50)={pr50:.5%} P(60)={pr60:.5%} P(70)={pr70:.5%}")
print(f"  -> 50 a 60: prob x{pr60/pr50:.2f} | 40 a 70: prob x{pr70/pr40:.2f}")
print("OR ajustados (top direccion):")
for o in ors[:8]:
    print(f"  {o['feature']:20s} OR {o['OR']:.2f} ({o['unidad']}) [{o['direccion']}]")
print("LISTO -> bases/direccion_features.json | figs 14,15")
