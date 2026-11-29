from src.config import DATA_RAW, DATA_PROCESSED, CRS_METRIC, CRS_WGS84, GRID_CELL_SIZE_M, DATE_BUFFER_START, DATE_STUDY_END, DATE_STUDY_START
from shapely.geometry import box 
import pandas as pd
import geopandas as gpd
from src.data_loader import load_bdqueimadas
import numpy as np

from scipy.ndimage import convolve 
from scipy.spatial import cKDTree

def map_foco_to_grid(cellsize=GRID_CELL_SIZE_M):
    """
    Mapeia os focos de incêndio para a grade de células, gerando features.
    """
    # Ler focos e grades
    focos = load_bdqueimadas(bioma=None, drop_risco_fogo=True)
    pts_m = gpd.GeoSeries(
        gpd.points_from_xy(focos["Longitude"], focos["Latitude"]),
        crs=CRS_WGS84,
    ).to_crs(CRS_METRIC)
    focos["x_m"] = pts_m.x.values
    focos["y_m"] = pts_m.y.values

    focos["idCol"] = np.floor(focos["x_m"] / cellsize).astype("int64")
    focos["idRow"] = np.floor(focos["y_m"] / cellsize).astype("int64")

    focos["indx_box"] = focos["idCol"].astype(str) + "_" + focos["idRow"].astype(str)

    grd = gpd.read_parquet(DATA_PROCESSED / f"grid_Pantanal_{cellsize}m.parquet")
    total_inicial = len(focos)
    focos = focos[focos["indx_box"].isin(set(grd["indx_box"]))].copy()

    print(f"Focos dentro da grade: {len(focos):,} / {total_inicial:,} ({len(focos)/total_inicial:.1%})")
    
    return focos.reset_index(drop=True)


def build_daily_panel(focos, grid_gdf):
    """Gera as fetures diarias dos focos de cada box"""
    df_focos = focos.copy()

    daily_agg = (
        df_focos.groupby(["indx_box", "data"])
        .agg(
            focos_dia=("FRP", "size"),
            n_satelites_dia=("Satelite", "nunique"),
            frp_mean_dia=("FRP", "mean"),
            frp_max_dia=("FRP", "max"),
            frp_p90_dia=("FRP", lambda s: np.percentile(s, 90)),
        ).reset_index()
    )

    datas = pd.date_range(DATE_BUFFER_START, DATE_STUDY_END, freq="D")
    #Precisamos saber como estava cada box todos os dias então o produto cartesiano celulas e datas
    panel = pd.MultiIndex.from_product(
        [grid_gdf["indx_box"].to_numpy(), datas],
        names=["indx_box", "data"],
    ).to_frame(index=False) 

    panel = panel.merge(grid_gdf[["indx_box", "idCol", "idRow"]], on="indx_box", how="left")
    panel = panel.merge(daily_agg, on=["indx_box", "data"], how="left")

    for col in ("focos_dia", "n_satelites_dia"):
        panel[col] = panel[col].fillna(0).astype("int16")
    for col in ("frp_mean_dia", "frp_max_dia", "frp_p90_dia"):
        panel[col] = panel[col].fillna(0).astype("float32")

    panel["target"] = (panel["focos_dia"] >= 1).astype("int8")
    panel = panel.sort_values(["indx_box", "data"]).reset_index(drop=True)  

    return panel

def add_temporal_features(panel):
    """Adiciona features temporais ao painel de células"""

    panel = panel.copy()
    g = panel.groupby("indx_box", sort=False)
    panel["focos_t1"] = g["focos_dia"].shift(1)
    panel["n_satelites_t1"] = g["n_satelites_dia"].shift(1)
    panel["target_t1"] = g["target"].shift(1)
    panel["frp_mean_t1"] = g["frp_mean_dia"].shift(1)
    panel["frp_max_t1"] = g["frp_max_dia"].shift(1)
    panel["frp_p90_t1"] = g["frp_p90_dia"].shift(1)
    
    panel["focos_sum_3d"] = (
        panel.groupby("indx_box", sort=False)["focos_t1"]
        .rolling(3, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    panel["focos_sum_7d"] = (
        panel.groupby("indx_box", sort=False)["focos_t1"]
        .rolling(7, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    panel["frp_mean_3d"] = (
        panel.groupby("indx_box", sort=False)["frp_mean_t1"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    panel["frp_p90_3d"] = (
        panel.groupby("indx_box", sort=False)["frp_p90_t1"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    panel["dias_fogo_7d"] = (
        panel.groupby("indx_box", sort=False)["target_t1"]
        .rolling(7, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    return panel    

def add_spatial_features(panel, focos, grid_gdf):
    """Adiciona as fetures espaciais ao painel de células"""

    datas = pd.date_range(DATE_STUDY_START, DATE_STUDY_END, freq="D")
    r_min, c_min = grid_gdf["idRow"].min(), grid_gdf["idCol"].min()
    
    r_idx = (grid_gdf["idRow"] - r_min).to_numpy()  
    c_idx = (grid_gdf["idCol"] - c_min).to_numpy()
    
      
    n_rows, n_cols = r_idx.max() + 1, c_idx.max() + 1
    grid_coords = grid_gdf[["x_center_m", "y_center_m"]].to_numpy()
    
    kernel_3 = np.ones((3,3), dtype=np.float32)
    kernel_5 = np.ones((5,5), dtype=np.float32)
    kernel_9 = np.ones((9,9), dtype=np.float32)

    for size, kernel in zip([3, 5, 9], [kernel_3, kernel_5, kernel_9]):
        kernel[size // 2, size // 2]= 0 #Centro, não contar o box atual

    daily_spatial = []
    for dia in datas:
        ontem = dia - pd.Timedelta(days=1)

        painel_ontem = panel[panel["data"] == ontem]
        r_o = (painel_ontem["idRow"] - r_min).to_numpy()
        c_o = (painel_ontem["idCol"] - c_min).to_numpy()

        fogo_2d = np.zeros((n_rows, n_cols), dtype=np.float32)
        fogo_2d[r_o, c_o] = painel_ontem["target"].to_numpy()

        frp_2d = np.zeros((n_rows, n_cols), dtype=np.float32)
        frp_2d[r_o, c_o] = painel_ontem["frp_mean_dia"].to_numpy()

        viz3 = convolve(fogo_2d, kernel_3, mode="constant", cval=0.0)[r_idx, c_idx]
        viz5 = convolve(fogo_2d, kernel_5, mode="constant", cval=0.0)[r_idx, c_idx]
        viz9 = convolve(fogo_2d, kernel_9, mode="constant", cval=0.0)[r_idx, c_idx]
        
        frp_sum_3 = convolve(frp_2d, kernel_3, mode="constant", cval=0.0)[r_idx, c_idx]
        viz_frp_mean_3 = np.where(viz3 > 0, frp_sum_3 / np.maximum(viz3, 1), 0.0)

        df_ontem = focos[focos["data"] == ontem]
        if len(df_ontem) > 0:
            tree_ontem = cKDTree(df_ontem[["x_m", "y_m"]].to_numpy())
            dists, idx = tree_ontem.query(grid_coords, k=1)
            dist_km = dists / 1000.0
            dias_sem_chuva = df_ontem["DiaSemChuva"].to_numpy()[idx]
        else:
            dist_km = np.full(len(grid_gdf), np.nan)
            dias_sem_chuva = np.full(len(grid_gdf), np.nan)
        
        daily_spatial.append(pd.DataFrame({
            "indx_box": grid_gdf["indx_box"].to_numpy(),
            "data": dia,
            "viz_fogo_3x3_t1": viz3.astype("int16"), # Quantas células estavam em fogo ontem target==1
            "viz_fogo_5x5_t1": viz5.astype("int16"),
            "viz_fogo_9x9_t1": viz9.astype("int16"),
            "viz_frp_mean_3x3_t1": viz_frp_mean_3.astype("float32"),
            "dist_foco_t1_km": dist_km.astype("float32"),
            "dias_sem_chuva_t1": dias_sem_chuva.astype("float32"),
        }))

    spatial_df = pd.concat(daily_spatial, ignore_index=True)
    panel_aug = panel[panel["data"] >= DATE_STUDY_START].copy()
    panel_aug = panel_aug.merge(spatial_df, on=["indx_box", "data"], how="left")
    return panel_aug
                
        

def build_dataset(cellsize=GRID_CELL_SIZE_M):
    output_path = DATA_PROCESSED / "dataset.parquet"

    grd = gpd.read_parquet(DATA_PROCESSED / f"grid_Pantanal_{cellsize}m.parquet")
    focos = map_foco_to_grid(cellsize)
    panel = build_daily_panel(focos, grd)
    panel = add_temporal_features(panel)
    df_aug = add_spatial_features(panel, focos, grd)
    cols_dia_t = ["focos_dia", "n_satelites_dia", "frp_mean_dia", "frp_max_dia", "frp_p90_dia"]
    dataset = df_aug.drop(columns=cols_dia_t)
    dataset.to_parquet(output_path, index=False)
    return dataset, df_aug

if __name__ == "__main__":
    build_dataset()