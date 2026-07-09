# ============================================================================
# Estabilidad de las caracteristicas mas seleccionadas por las CUATRO familias
# de modelos (Regresion Logistica, Random Forest, XGBoost, LightGBM), sin
# tiene_avicena (58 feats). NO re-tunea: reusa los best_params ya guardados.
#
# Tres ejes:
#   1. Estabilidad temporal   -> importancia par 2021->2022 vs 2022->2023
#                                (Spearman entre rankings + Jaccard top-10)
#   2. Estabilidad entre folds -> GroupKFold(5) por `key`; rank medio + varianza
#                                y frecuencia de entrada al top-10
#   3. Consenso entre modelos  -> top-10 de cada familia (fit sobre el set de
#                                analisis completo); features en >=3 familias
#
# Indice compacto de estabilidad = fraccion de TODOS los ajustes (4 fam x
# (5 folds + 2 pares) = 28) en los que la feature entra al top-10.
#
# Salidas: bases/estabilidad_features.json, bases/estabilidad_features.csv,
#          _doc/figs/13_estabilidad_features.png
# ============================================================================
import json
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightgbm as lgb
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.model_selection import GroupKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

B = "bases"
FIGS = "_doc/figs"
RNG = 42
DROP = ["tiene_avicena"]
N_NEG = 800000       # subsample de negativos para el set de analisis (igual que tuning)
TOPK = 10
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:7.0f}s] {m}", flush=True)


# ── Datos ────────────────────────────────────────────────────────────────────
log("Cargando parquets...")
imp_tr = pd.read_parquet(f"{B}/prediccion_mama_train_impute.parquet")
nat_tr = pd.read_parquet(f"{B}/prediccion_mama_train_native.parquet")
anio = pd.read_parquet(f"{B}/prediccion_mama_train_procesado.parquet",
                       columns=["anio"])["anio"].values

FEAT = [c for c in imp_tr.columns if c not in ("key", "label", *DROP)]
y = imp_tr["label"].values.astype(int)
g = imp_tr["key"].values
Xi = imp_tr[FEAT].astype("float32").values   # imputado (LR, RF, LGB-SMOTE)
Xn = nat_tr[FEAT].astype("float32").values   # nativo con NaN (XGBoost)
assert len(anio) == len(y)
log(f"train {Xi.shape} | pos {y.sum()} | {len(FEAT)} feats | pos2021 "
    f"{y[anio==2021].sum()} pos2022 {y[anio==2022].sum()}")

# ── Set de analisis: todos los positivos + N_NEG negativos ───────────────────
rs = np.random.RandomState(RNG)
pos_idx = np.where(y == 1)[0]
neg_idx = rs.choice(np.where(y == 0)[0], min(N_NEG, int((y == 0).sum())), replace=False)
SUB = np.sort(np.concatenate([pos_idx, neg_idx]))
Xi_s, Xn_s, y_s, g_s, anio_s = Xi[SUB], Xn[SUB], y[SUB], g[SUB], anio[SUB]
log(f"set analisis {len(SUB):,} | pos {y_s.sum()} | neg {len(SUB)-y_s.sum():,}")

# ── best_params ya tuneados ──────────────────────────────────────────────────
tp = json.load(open(f"{B}/tuning_perdedores.json", encoding="utf-8"))
t5 = json.load(open(f"{B}/tuning_fase5.json", encoding="utf-8"))
rfj = json.load(open(f"{B}/metricas_rf.json", encoding="utf-8"))
XGB_P = dict(tp["xgboost"]["best_params"])
LRS_P = dict(tp["lr_smote"]["best_params"])
RF_P = dict(rfj["best_params"])
LGB_P = dict(t5["best_params_smote"])
LGB_UNDER = LGB_P.pop("under_ratio"); LGB_SMOTE = LGB_P.pop("smote_ratio")


def resampler(under, smote):
    return ImbPipeline([
        ("under", RandomUnderSampler(sampling_strategy=under, random_state=RNG)),
        ("smote", SMOTE(sampling_strategy=smote, random_state=RNG, k_neighbors=5)),
    ])


# ── Cada familia: fit(X, y) -> Serie de importancia indexada por FEAT ─────────
# La importancia se convierte a ranking (1 = mas importante) fuera de estas fns.
def fit_lr(Xii, Xnn, yy):
    under = LRS_P["under_ratio"]; smote = LRS_P["smote_ratio"]
    Xr, yr = resampler(under, smote).fit_resample(Xii, yy)
    pipe = SkPipeline([("sc", StandardScaler()),
                       ("lr", LogisticRegression(C=LRS_P["C"], penalty=LRS_P["penalty"],
                                                 solver="saga", max_iter=2000,
                                                 n_jobs=-1, random_state=RNG))])
    pipe.fit(Xr, yr)
    return pd.Series(np.abs(pipe.named_steps["lr"].coef_[0]), index=FEAT)


def fit_rf(Xii, Xnn, yy):
    m = RandomForestClassifier(**RF_P, n_jobs=-1, random_state=RNG,
                               bootstrap=True).fit(Xii, yy)
    return pd.Series(m.feature_importances_, index=FEAT)


def fit_xgb(Xii, Xnn, yy):
    m = xgb.XGBClassifier(**XGB_P, tree_method="hist", eval_metric="aucpr",
                          importance_type="gain", n_jobs=-1,
                          random_state=RNG).fit(Xnn, yy)
    return pd.Series(m.feature_importances_, index=FEAT)


def fit_lgb(Xii, Xnn, yy):
    Xr, yr = resampler(LGB_UNDER, LGB_SMOTE).fit_resample(Xii, yy)
    m = lgb.LGBMClassifier(**LGB_P, subsample_freq=1, importance_type="gain",
                           random_state=RNG, n_jobs=-1, verbose=-1).fit(Xr, yr)
    return pd.Series(m.feature_importances_, index=FEAT)


FAMILIES = {"LR-SMOTE": fit_lr, "RandomForest": fit_rf,
            "XGBoost": fit_xgb, "LightGBM-SMOTE": fit_lgb}


def to_rank(imp):
    # rank 1 = mas importante; empates -> rank promedio
    return imp.rank(ascending=False, method="average")


# ============================================================================
# EJE 1 — ESTABILIDAD TEMPORAL (par 2021->2022 vs 2022->2023)
# ============================================================================
log("EJE 1: estabilidad temporal (par vs par)...")
m1 = anio_s == 2021; m2 = anio_s == 2022
temporal = {}
rank_par = {fam: {} for fam in FAMILIES}
for fam, fit in FAMILIES.items():
    r1 = to_rank(fit(Xi_s[m1], Xn_s[m1], y_s[m1]))
    r2 = to_rank(fit(Xi_s[m2], Xn_s[m2], y_s[m2]))
    rho = float(spearmanr(r1.values, r2.values).correlation)
    t1 = set(r1.nsmallest(TOPK).index); t2 = set(r2.nsmallest(TOPK).index)
    jac = len(t1 & t2) / len(t1 | t2)
    temporal[fam] = {"spearman": round(rho, 4), "jaccard_top10": round(jac, 4),
                     "top10_par1": sorted(t1), "top10_par2": sorted(t2),
                     "estables_ambos_pares": sorted(t1 & t2)}
    rank_par[fam]["par1"] = r1; rank_par[fam]["par2"] = r2
    log(f"  {fam:16s} Spearman {rho:.3f} | Jaccard top10 {jac:.3f}")

# ============================================================================
# EJE 2 — ESTABILIDAD ENTRE FOLDS (GroupKFold 5 por key)
# ============================================================================
log("EJE 2: estabilidad entre folds (GroupKFold 5)...")
gkf = GroupKFold(n_splits=5)
fold_ranks = {fam: [] for fam in FAMILIES}   # lista de Series de rank por fold
for k, (tr, _) in enumerate(gkf.split(Xi_s, y_s, g_s)):
    for fam, fit in FAMILIES.items():
        r = to_rank(fit(Xi_s[tr], Xn_s[tr], y_s[tr]))
        fold_ranks[fam].append(r)
    log(f"  fold {k+1}/5 listo")

fold_stats = {}   # fam -> DataFrame(feature: mean_rank, std_rank, top10_freq)
for fam in FAMILIES:
    R = pd.concat(fold_ranks[fam], axis=1)               # feats x 5 folds
    top10 = (R <= TOPK).mean(axis=1)                     # frecuencia entrada top10
    fold_stats[fam] = pd.DataFrame({"mean_rank": R.mean(axis=1),
                                    "std_rank": R.std(axis=1),
                                    "top10_freq": top10})

# ============================================================================
# EJE 3 — CONSENSO ENTRE MODELOS (fit sobre set de analisis completo)
# ============================================================================
log("EJE 3: consenso entre modelos (fit set completo)...")
ref_rank = {}
for fam, fit in FAMILIES.items():
    ref_rank[fam] = to_rank(fit(Xi_s, Xn_s, y_s))
    log(f"  {fam} ref listo")
ref_df = pd.DataFrame(ref_rank)                          # feats x familias (rank)
consenso = (ref_df <= TOPK).sum(axis=1)                  # nº familias con feature en top10

# ============================================================================
# INDICE COMPACTO DE ESTABILIDAD
# Fraccion de TODOS los ajustes (4 fam x (5 folds + 2 pares) = 28) top-10
# ============================================================================
log("Indice compacto...")
all_fits = []
for fam in FAMILIES:
    all_fits.extend(fold_ranks[fam])                     # 5 por familia
    all_fits.append(rank_par[fam]["par1"])               # +1
    all_fits.append(rank_par[fam]["par2"])               # +1
ALL = pd.concat(all_fits, axis=1)                        # feats x 28
idx_estab = (ALL <= TOPK).mean(axis=1)                   # indice compacto [0,1]

# ── Tabla maestra ────────────────────────────────────────────────────────────
disp = pd.Series([c.endswith("_disponible") for c in FEAT], index=FEAT)
tabla = pd.DataFrame({
    "indice_estabilidad": idx_estab,
    "consenso_familias_top10": consenso,
    "rank_ref_LR": ref_df["LR-SMOTE"].round(1),
    "rank_ref_RF": ref_df["RandomForest"].round(1),
    "rank_ref_XGB": ref_df["XGBoost"].round(1),
    "rank_ref_LGB": ref_df["LightGBM-SMOTE"].round(1),
    "es_disponible_proxy": disp,
}).sort_values("indice_estabilidad", ascending=False)
tabla.index.name = "feature"
tabla.to_csv(f"{B}/estabilidad_features.csv")

# ── JSON ─────────────────────────────────────────────────────────────────────
out = {
    "config": {"n_features": len(FEAT), "familias": list(FAMILIES),
               "features_eliminadas": DROP, "n_set_analisis": int(len(SUB)),
               "top_k": TOPK, "n_ajustes_indice": ALL.shape[1]},
    "eje1_temporal": temporal,
    "eje1_spearman_promedio": round(float(np.mean([v["spearman"] for v in temporal.values()])), 4),
    "eje2_fold_top10_freq": {fam: fold_stats[fam]["top10_freq"][
        fold_stats[fam]["top10_freq"] > 0].round(3).sort_values(ascending=False).to_dict()
        for fam in FAMILIES},
    "eje3_consenso_top10": {
        "feature_por_n_familias": {int(n): sorted(consenso[consenso == n].index)
                                   for n in sorted(consenso.unique(), reverse=True) if n > 0},
        "ref_rank_top15": ref_df.loc[tabla.head(15).index].round(1).to_dict(orient="index"),
    },
    "indice_compacto_top20": tabla["indice_estabilidad"].head(20).round(3).to_dict(),
    "tabla_top20": tabla.head(20).round(3).reset_index().to_dict(orient="records"),
    "nota_cautela": ("Los indicadores *_disponible pueden ser estables por sesgo de "
                     "vigilancia (acceso a laboratorio/atencion), no por riesgo clinico. "
                     "Marcados en es_disponible_proxy."),
}
json.dump(out, open(f"{B}/estabilidad_features.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False, default=float)

# ============================================================================
# FIGURA — 2 paneles: (a) indice de estabilidad top-15, (b) heatmap rank x familia
# ============================================================================
log("Figura...")
top15 = tabla.head(15)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8),
                               gridspec_kw={"width_ratios": [1, 1.15]})

# (a) barras del indice de estabilidad, color segun proxy de vigilancia
colors = ["#c0392b" if p else "#2e7d32" for p in top15["es_disponible_proxy"]]
ypos = np.arange(len(top15))[::-1]
ax1.barh(ypos, top15["indice_estabilidad"], color=colors, edgecolor="white")
ax1.set_yticks(ypos); ax1.set_yticklabels(top15.index, fontsize=9)
ax1.set_xlabel("Indice de estabilidad\n(fraccion de 28 ajustes con feature en top-10)")
ax1.set_title("(a) Estabilidad global de las caracteristicas", fontsize=11)
ax1.set_xlim(0, 1.02)
for y_, v in zip(ypos, top15["indice_estabilidad"]):
    ax1.text(v + 0.01, y_, f"{v:.2f}", va="center", fontsize=8)
from matplotlib.patches import Patch
ax1.legend(handles=[Patch(color="#2e7d32", label="clinica/demografica"),
                    Patch(color="#c0392b", label="indicador _disponible (proxy vigilancia)")],
           fontsize=8, loc="lower right")

# (b) heatmap del ranking de referencia por familia (top-15)
H = ref_df.loc[top15.index, ["LR-SMOTE", "RandomForest", "XGBoost", "LightGBM-SMOTE"]]
im = ax2.imshow(H.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=30)
ax2.set_xticks(range(H.shape[1])); ax2.set_xticklabels(H.columns, rotation=20, ha="right", fontsize=9)
ax2.set_yticks(range(len(top15))); ax2.set_yticklabels(top15.index, fontsize=9)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        r = H.values[i, j]
        ax2.text(j, i, f"{r:.0f}", ha="center", va="center", fontsize=8,
                 color="white" if r > 20 or r <= 3 else "black")
ax2.set_title("(b) Ranking de importancia por familia (1 = mas importante)", fontsize=11)
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("rank (verde = alto)", fontsize=8)

fig.suptitle("Estabilidad de caracteristicas — 4 familias, 58 feats (sin tiene_avicena)",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(f"{FIGS}/13_estabilidad_features.png", dpi=130, bbox_inches="tight")
plt.close(fig)

log("LISTO -> bases/estabilidad_features.{json,csv} | _doc/figs/13_estabilidad_features.png")
print("\n=== TOP-15 por indice de estabilidad ===")
print(tabla.head(15).to_string(float_format="{:.3f}".format))
print(f"\nSpearman temporal promedio: {out['eje1_spearman_promedio']:.3f}")
print("Consenso (features top-10 en >=3 familias):",
      sorted(consenso[consenso >= 3].index))
