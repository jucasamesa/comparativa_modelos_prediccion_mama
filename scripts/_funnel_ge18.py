# Recompute construction funnel restricted to women >= 18 (final cohort decision).
# Replicates 05. base de entrenamiento.py logic in pandas over the local femenina base,
# adding the edad>=18 filter that lands later in feature engineering (nb 03).
import json
import numpy as np
import pandas as pd

B = "bases"
FEM = f"{B}/prediccion_mama_base acumulada femenina 2021 a 2024.parquet"
PAIRS = [("2021", "2022", "train"), ("2022", "2023", "train"), ("2023", "2024", "validacion")]

cols = ["key", "anio", "fec_nacim", "mama", "cancer_mama", "incidentes"]
base = pd.read_parquet(FEM, columns=cols)
base["anio"] = base["anio"].astype(int)
# birth year from dd/mm/yyyy
yr = pd.to_numeric(base["fec_nacim"].astype(str).str.slice(-4), errors="coerce")
base["anio_nacim"] = yr


def is_false(s):
    # treat null as not-True
    return ~(s == True)  # noqa: E712


pair_rows = []
totals = {"train": {"pob": 0, "cont": 0, "pos": 0, "neg": 0},
          "validacion": {"pob": 0, "cont": 0, "pos": 0, "neg": 0}}

for T, T1, split in PAIRS:
    Ti, T1i = int(T), int(T1)
    dfT = base[base["anio"] == Ti]
    dfT = dfT[is_false(dfT["cancer_mama"]) & is_false(dfT["mama"])]
    edad = Ti - dfT["anio_nacim"]
    dfT = dfT[edad >= 18]
    pobT = len(dfT)

    dfT1 = base[base["anio"] == T1i][["key", "cancer_mama", "incidentes"]].rename(
        columns={"cancer_mama": "cm_T1", "incidentes": "inc_T1"})
    dfj = dfT.merge(dfT1, on="key", how="inner")
    cont = len(dfj)
    label = ((dfj["cm_T1"] == True) & (dfj["inc_T1"] == True)).astype(int)  # noqa: E712
    npos = int(label.sum())
    nneg = cont - npos
    print(f"Par {T}->{T1} ({split}): PobT>=18 {pobT:,} | continuidad {cont:,} | "
          f"pos {npos} | neg {nneg:,} | event {npos/cont*100:.4f}%")
    pair_rows.append({"par": f"{T}→{T1}", "split": split, "pob_T_ge18": pobT,
                      "continuidad": cont, "positivos": npos, "negativos": nneg,
                      "event_rate_pct": round(npos / cont * 100, 4)})
    totals[split]["pob"] += pobT
    totals[split]["cont"] += cont
    totals[split]["pos"] += npos
    totals[split]["neg"] += nneg

out = {"detalle_por_par": pair_rows, "totales": totals}
with open(f"{B}/funnel_ge18.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print("\n=== TOTALES ===")
for split in ("train", "validacion"):
    t = totals[split]
    print(f"{split.upper()}: PobT>=18 {t['pob']:,} | continuidad {t['cont']:,} | "
          f"pos {t['pos']} | neg {t['neg']:,} | ratio {t['neg']/max(1,t['pos']):.0f}:1")
print("\nGuardado: bases/funnel_ge18.json")
