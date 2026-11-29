"""Carregamento e higienização dos dados brutos do BDQueimadas (INPE)."""

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_RAW, TARGET_SATELLITES

DEFAULT_BDQUEIMADAS_FILE = DATA_RAW / "bdqueimadas_2024-07-20_2024-08-31.csv"

NUMERIC_COLS = (
    "DiaSemChuva",
    "Precipitacao",
    "RiscoFogo",
    "FRP",
    "Latitude",
    "Longitude",
)

SENTINEL_MISSING_COLS = ("DiaSemChuva", "Precipitacao")


def load_bdqueimadas(
    filepath: Path | str = DEFAULT_BDQUEIMADAS_FILE,
    *,
    bioma: str | None = "Pantanal",
    satellites: Iterable[str] | None = None,
    replace_sentinels: bool = True,
    drop_risco_fogo: bool = False,
) -> pd.DataFrame:
    """Lê CSV do BDQueimadas removendo BOMs internos, tipando colunas e tratando sentinelas (-999).

    Args:
        filepath: Caminho para o arquivo CSV do BDQueimadas.
        bioma: Se informado, filtra pela coluna ``Bioma`` (case-insensitive).
        satellites: Lista de satélites desejados (ex.: ``TARGET_SATELLITES``). Se ``None``, mantém todos.
        replace_sentinels: Se ``True``, converte valores sentinela ``-999`` do INPE em ``NaN``.

    Returns:
        DataFrame higienizado, ordenado por ``data_hora``.
    """
    df = pd.read_csv(filepath, encoding="utf-8-sig", low_memory=False)

    # Remove eventuais BOMs residuais nos nomes de coluna e na primeira coluna (arquivos concatenados)
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    if "DataHora" in df.columns:
        df["DataHora"] = df["DataHora"].astype(str).str.replace("\ufeff", "", regex=False).str.strip()
        df["data_hora"] = pd.to_datetime(df["DataHora"], format="mixed", errors="coerce")
        df["data"] = df["data_hora"].dt.normalize()

    for col in ("Satelite", "Pais", "Estado", "Municipio", "Bioma"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if replace_sentinels:
        for col in SENTINEL_MISSING_COLS:
            if col in df.columns:
                df.loc[df[col] <= -999, col] = np.nan

    if bioma is not None and "Bioma" in df.columns:
        df = df[df["Bioma"].str.lower() == bioma.lower()].copy()

    if satellites is not None and "Satelite" in df.columns:
        sat_set = set(satellites)
        df = df[df["Satelite"].isin(sat_set)].copy()

    if "data_hora" in df.columns:
        df = df.sort_values("data_hora").reset_index(drop=True)
    
    if "FRP" in df.columns:
        df = df[df["FRP"].notna() & (df["FRP"] > 0)].copy()
    
    if "RiscoFogo" in df.columns and  drop_risco_fogo:
        df = df.drop(columns=["RiscoFogo"], errors="ignore")
    

    return df


def summarize_satellites(df: pd.DataFrame) -> pd.DataFrame:
    """Resumo de contagem e FRP por satélite."""
    summary = (
        df.groupby("Satelite", dropna=False)
        .agg(
            focos=("Satelite", "size"),
            dias_ativos=("data", "nunique"),
            frp_mediana=("FRP", "median"),
            frp_p90=("FRP", lambda s: s.quantile(0.90)),
            frp_max=("FRP", "max"),
            frp_nulos_pct=("FRP", lambda s: s.isna().mean() * 100),
        )
        .sort_values("focos", ascending=False)
    )
    summary["no_target_satellites"] = summary.index.isin(TARGET_SATELLITES)
    return summary
