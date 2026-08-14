import os
import numpy as np
import pandas as pd
from ahp_model import load_criteria, load_alternatives, ahp, consistency, report

BASE = os.path.dirname(os.path.abspath(__file__))
CRITERIA_SHEET = "Criterios"
INPUT = os.path.join(BASE, "ejemplo.xlsx")
OUTPUT = os.path.join(BASE, "resultado.xlsx")
THRESHOLDS = os.path.join(BASE, "umbrales.xlsx")
DELTAS = np.arange(-0.20, 0.21, 0.01)


def build_workbook(criteria_names, alternative_names, result):
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as w:
        pd.DataFrame(
            {"Criterio": criteria_names,
             "Peso": result["w_criteria"],
             "CR": [result["cr_criteria"]["cr"]] + [np.nan] * (len(criteria_names) - 1)}
        ).to_excel(w, sheet_name="Pesos criterios", index=False)

        alt = pd.DataFrame(
            result["w_alternatives"],
            index=alternative_names,
            columns=criteria_names,
        )
        alt["Prioridad global"] = result["priorities"]
        alt.to_excel(w, sheet_name="Puntuacion por criterio")

        pd.DataFrame(
            {"Criterio": criteria_names,
             "CR": result["cr_alternatives"]}
        ).to_excel(w, sheet_name="CR alternativas", index=False)


def sensitivity_report(criteria_names, alternative_names, result):
    w0 = result["w_criteria"]
    base_best = alternative_names[int(np.argmax(result["priorities"]))]
    rows = []
    n = len(w0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for d in DELTAS:
                w_new = w0.copy()
                w_new[i] += d
                w_new[j] -= d
                if (w_new < 0).any():
                    continue
                w_new = w_new / w_new.sum()
                priorities = result["w_alternatives"] @ w_new
                best = alternative_names[int(np.argmax(priorities))]
                rows.append((criteria_names[i], criteria_names[j], round(d, 2),
                             round(w_new[i], 3), best))
    df = pd.DataFrame(rows, columns=["Sube", "Baja", "Delta", "Peso nuevo", "Mejor alternativa"])
    thresholds = (
        df[df["Mejor alternativa"] != base_best]
        .assign(Abs=lambda d: d["Delta"].abs())
        .sort_values("Abs")
        .groupby(["Sube", "Baja"], as_index=False)
        .first()[["Sube", "Baja", "Delta"]]
    )
    thresholds.to_excel(THRESHOLDS, index=False)
    return df, base_best, thresholds


def main():
    criteria, criteria_names = load_criteria(INPUT, CRITERIA_SHEET)
    alternatives, labels_by_criterion = load_alternatives(INPUT, exclude=CRITERIA_SHEET)
    alt_names = labels_by_criterion[0]
    if any(l != alt_names for l in labels_by_criterion[1:]):
        print("AVISO: las alternativas difieren entre criterios; se usan las de la primera hoja")

    result = ahp(criteria, alternatives)
    cc = consistency(criteria)
    print(f"Matriz de criterios cargada de '{INPUT}' (hoja '{CRITERIA_SHEET}')")
    print(f"  Criterios: {criteria_names}")
    print(f"  CR = {cc['cr']:.3f} -> {'consistente' if cc['cr'] <= 0.10 else 'INCONSISTENTE'}")
    report(criteria_names, alt_names, result)

    print("\nANALISIS DE SENSIBILIDAD (topes de cambio de alternativa ganadora)")
    sen, base_best, thresholds = sensitivity_report(criteria_names, alt_names, result)
    print(f"  Ganadora base: {base_best}")
    for _, r in thresholds.iterrows():
        print(f"  {r['Sube']} vs {r['Baja']}: el ganador cambia con delta = {r['Delta']:+.2f}")

    build_workbook(criteria_names, alt_names, result)
    print(f"\nExportado a '{OUTPUT}' (pesos, puntuaciones y CR). Umbrales en '{THRESHOLDS}'.")


if __name__ == "__main__":
    main()
