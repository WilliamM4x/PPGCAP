import os

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from src.config import CRS_WGS84,CRS_METRIC, DATA_PROCESSED, DATE_STUDY_END, DATE_STUDY_START, GRID_CELL_SIZE_M

from affine import Affine
from odc.geo.geobox import GeoBox
from odc.stac import load as stac_load
from pystac_client import Client

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")

def fetch_climate_features(grid_gdf):
    sample_pts = grid_gdf[
        (grid_gdf["idCol"] % 25 == 0) & (grid_gdf["idRow"] % 25 == 0)
    ].reset_index(drop=True)

    params = {
        "latitude": ",".join(sample_pts["y_center"].round(4).astype(str)),
        "longitude": ",".join(sample_pts["x_center"].round(4).astype(str)),
        "start_date": "2024-07-25",
        "end_date": DATE_STUDY_END,
        "daily": "temperature_2m_mean,temperature_2m_max,relative_humidity_2m_min,precipitation_sum,wind_speed_10m_max,wind_direction_10m_dominant",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=60)
    resp.raise_for_status()
    data_json = resp.json()

    dfs = []
    for pt_id, item in enumerate(data_json):
        d = item["daily"]
        dfs.append(pd.DataFrame({
            "pt_id": pt_id,
            "data": pd.to_datetime(d["time"]),
            "temp_mean": d["temperature_2m_mean"],
            "temp_max": d["temperature_2m_max"],
            "umidade_min": d["relative_humidity_2m_min"],
            "precip": d["precipitation_sum"],
            "vento_max": d["wind_speed_10m_max"],
            "vento_dir": d["wind_direction_10m_dominant"],
        }))

    pts_df = pd.concat(dfs, ignore_index=True).sort_values(["pt_id", "data"]).reset_index(drop=True)

    # Lags estritamente em t-1 
    g = pts_df.groupby("pt_id", sort=False)
    for col in ("temp_mean", "temp_max", "umidade_min", "precip", "vento_max", "vento_dir"):
        pts_df[f"{col}_t1"] = g[col].shift(1).astype("float32")

    pts_df["precip_sum_3d"] = (
        pts_df.groupby("pt_id", sort=False)["precip_t1"]
        .rolling(3, min_periods=1).sum()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    cols_keep = [
        "pt_id", "data",
        "temp_mean_t1", "temp_max_t1", "umidade_min_t1",
        "precip_t1", "precip_sum_3d", "vento_max_t1", "vento_dir_t1",
    ]
    pts_df = pts_df.loc[pts_df["data"] >= DATE_STUDY_START, cols_keep]

    tree = cKDTree(sample_pts[["x_center_m", "y_center_m"]].to_numpy())
    _, nearest_pt = tree.query(grid_gdf[["x_center_m", "y_center_m"]].to_numpy(), k=1)
    cell_to_pt = pd.DataFrame({"indx_box": grid_gdf["indx_box"].to_numpy(), "pt_id": nearest_pt})

    climate_df = cell_to_pt.merge(pts_df, on="pt_id", how="left").drop(columns=["pt_id"])
    return climate_df

def fetch_dem_features(grid_gdf, cellsize=GRID_CELL_SIZE_M):
    bbox = list(grid_gdf.to_crs(CRS_WGS84).total_bounds)
    client = Client.open("https://earth-search.aws.element84.com/v1")
    itens = list(client.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
    print(f"Tiles Copernicus DEM 30m encontrados: {len(itens)}")

    col_min, col_max = int(grid_gdf["idCol"].min()), int(grid_gdf["idCol"].max())
    row_min, row_max = int(grid_gdf["idRow"].min()), int(grid_gdf["idRow"].max())
    n_cols, n_rows = col_max - col_min + 1, row_max - row_min + 1

    transform = Affine(cellsize, 0, col_min * cellsize, 0, -cellsize, (row_max + 1) * cellsize)
    geobox = GeoBox((n_rows, n_cols), transform, CRS_METRIC)

    ds = stac_load(
        itens,
        bands=["data"],
        geobox=geobox,
        resampling="average",
        chunks={},
    ).compute()

    # Mosaico único (mediana/média sobre eventuais tiles sobrepostos)
    elev_2d = ds["data"].median(dim="time").values.astype("float32")

    # Declividade em graus: arctan(sqrt((dz/dx)^2 + (dz/dy)^2))
    dy, dx = np.gradient(elev_2d, cellsize, cellsize)
    slope_deg_2d = np.degrees(np.arctan(np.hypot(dx, dy))).astype("float32")

    r_img = (row_max - grid_gdf["idRow"]).to_numpy()
    c_img = (grid_gdf["idCol"] - col_min).to_numpy()

    return pd.DataFrame({
        "indx_box": grid_gdf["indx_box"].to_numpy(),
        "elevacao_m": elev_2d[r_img, c_img],
        "declividade_graus": slope_deg_2d[r_img, c_img],
    })    

def build_full_dataset():
    grd = gpd.read_parquet(DATA_PROCESSED / f"grid_Pantanal_{GRID_CELL_SIZE_M}m.parquet")
    dataset_stac = pd.read_parquet(DATA_PROCESSED / "dataset_stac.parquet")
    climate_df = fetch_climate_features(grd)
    dem_df = fetch_dem_features(grd)
    dataset_full = (
        dataset_stac
        .merge(climate_df, on=["indx_box", "data"], how="left")
        .merge(dem_df, on="indx_box", how="left")
    )
    dataset_full.to_parquet(DATA_PROCESSED / "dataset_full.parquet", index=False)
    print(f"Salvo dataset_full.parquet: {dataset_full.shape}")
    return dataset_full

if __name__ == "__main__":
    build_full_dataset()