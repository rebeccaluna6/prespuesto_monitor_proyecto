"""Create the compact, deployable dataset from the official SHCP CSV."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


SOURCE_COLUMNS = [
    "entidad_federativa",
    "desc_ramo",
    "desc_gpo_funcional",
    "desc_funcion",
    "desc_capitulo",
    "desc_tipogasto",
    "tipo_gasto",
    "monto_aprobado",
    "monto_modificado",
    "monto_aprobado_mensual",
    "monto_modificado_mensual",
    "monto_pagado",
]
CATEGORICAL_FEATURES = [
    "entidad_federativa",
    "desc_ramo",
    "desc_gpo_funcional",
    "desc_funcion",
    "desc_capitulo",
    "desc_tipogasto",
    "tipo_gasto",
]
AMOUNT_COLUMNS = [
    "monto_aprobado",
    "monto_modificado",
    "monto_aprobado_mensual",
    "monto_modificado_mensual",
    "monto_pagado",
]


def prepare(source: Path, destination: Path) -> pd.DataFrame:
    df = pd.read_csv(source, usecols=SOURCE_COLUMNS, encoding="utf-8-sig", low_memory=False)
    for column in AMOUNT_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Keep all source rows for the dashboard. Rows with non-positive modified
    # budgets or negative payments have no meaningful execution ratio, so their
    # model label is left blank instead of silently forcing a category.
    denominator_ok = df["monto_modificado"] > 0
    payment_ok = df["monto_pagado"] >= 0
    valid = denominator_ok & payment_ok
    df["avance_pct"] = np.nan
    df.loc[valid, "avance_pct"] = (
        100 * df.loc[valid, "monto_pagado"] / df.loc[valid, "monto_modificado"]
    )

    # Project-defined interpretation for the published quarterly snapshot:
    # below 15% = lagging, 15–35% = near the expected pace, above 35% = ahead.
    # These are analytical bands for this project, not official SHCP categories.
    df["nivel_avance"] = pd.NA
    df.loc[valid & (df["avance_pct"] < 15), "nivel_avance"] = "Rezago"
    df.loc[valid & df["avance_pct"].between(15, 35, inclusive="both"), "nivel_avance"] = "En rango"
    df.loc[valid & (df["avance_pct"] > 35), "nivel_avance"] = "Avance alto"

    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False, compression="gzip", encoding="utf-8")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the original official CSV")
    parser.add_argument(
        "--output", type=Path, default=Path("data/presupuesto_limpio.csv.gz")
    )
    args = parser.parse_args()
    result = prepare(args.source, args.output)
    labeled = result["nivel_avance"].notna().sum()
    print(f"Filas procesadas: {len(result):,}")
    print(f"Filas con etiqueta utilizable: {labeled:,}")
    print(f"Archivo compacto: {args.output} ({args.output.stat().st_size / 1024**2:.2f} MiB)")
