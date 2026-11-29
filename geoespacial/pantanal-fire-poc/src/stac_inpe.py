import pystac_client
import rioxarray
import xarray as xr
import pandas as pd
import geopandas as gpd
from src.config import BDC_STAC_URL, DATE_STUDY_START,CRS_METRIC,GRID_CELL_SIZE_M, DATE_STUDY_END, BANDAS, DATA_PROCESSED, CRS_WGS84
from src.grid import load_bioma
from shapely.geometry import shape

import numpy as np
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.stac import load as stac_load

grid =gpd.read_parquet(DATA_PROCESSED / "grid_Pantanal_2000m.parquet")
BBOX = list(grid.to_crs(CRS_WGS84).total_bounds)


def search_sentinel2_itens(max_cloud=30, bbox=BBOX,URL=BDC_STAC_URL,start_date = '2024-07-01',end_date = DATE_STUDY_END):
    client = pystac_client.Client.open(URL)
    links_das_imagens = []

    lista = client.search(
    collections=["S2_L2A-1"],
    bbox=bbox,
    query={"eo:cloud_cover": {"lt": max_cloud}},
    datetime=f"{start_date}/{end_date}"
    )

    itens = list(lista.items())
    if len(itens) == 0:
        # Não há o que processar.
        raise ValueError("Busca no STAC retornou vazia.")

    pantanal_wgs84 = load_bioma("Pantanal").to_crs(CRS_WGS84).union_all()
    itens = [it for it in itens if shape(it.geometry).intersects(pantanal_wgs84)]
    
    print(f"Itens S2_L2A-1 encontrados: {len(itens)}")
    return itens

def load_sentinel2(itens,collection_bands, grid, cellsize=GRID_CELL_SIZE_M):
    col_min, col_max = int(grid["idCol"].min()), int(grid["idCol"].max())
    row_min, row_max = int(grid["idRow"].min()), int(grid["idRow"].max())
    n_cols = col_max - col_min + 1
    n_rows = row_max - row_min + 1
    # Em rasters, o eixo Y desce a partir do topo (row_max + 1) com passo negativo (-cellsize)
    transform = Affine(
        cellsize, 0, col_min * cellsize,
        0, -cellsize, (row_max + 1) * cellsize,
    )
    geobox = GeoBox((n_rows, n_cols), transform, CRS_METRIC)

    ds = stac_load(
    itens,
    bands=BANDAS,
    geobox=geobox,
    groupby="solar_day", # agrupa em cenas diárias
    resampling={"SCL": "nearest", "*": "average"},
    chunks={},   # carrega lazy com dask e executa em paralelo no .compute()
    )

    valid_scl = ds["SCL"].isin([4, 5, 6, 7])

    def _to_refl(band):
        b = band.where(band > 0).astype("float32")
        return ((b - 1000.0) / 10000.0).clip(min=0.0)

    red = _to_refl(ds["B04"]).where(valid_scl)
    nir = _to_refl(ds["B8A"]).where(valid_scl)
    swir2 = _to_refl(ds["B12"]).where(valid_scl)
    ndvi = ((nir - red) / (nir + red)).where((nir + red) > 0)
    nbr = ((nir - swir2) / (nir + swir2)).where((nir + swir2) > 0)

    cube = xr.Dataset({"ndvi": ndvi, "nbr": nbr}).compute()
    return cube, col_min, row_max

def extract_pre_fetures(cube, grid_gdf, col_min, row_max):
    r_img = (row_max - grid_gdf["idRow"]).to_numpy()
    c_img = (grid_gdf["idCol"] - col_min).to_numpy()
    indx_arr = grid_gdf["indx_box"].to_numpy()
    
    obs_list = []

    # Extraindo as fetures da cena
    for i, t in enumerate(cube["time"].values):
        ndvi_t = cube["ndvi"].isel(time=i).values[r_img, c_img]
        nbr_t = cube["nbr"].isel(time=i).values[r_img, c_img]
        valid = np.isfinite(ndvi_t) & np.isfinite(nbr_t)
        if valid.any():
            obs_list.append(pd.DataFrame({
                "indx_box": indx_arr[valid],
                "data_s2": pd.Timestamp(t).normalize(),
                "ndvi_pre": ndvi_t[valid].astype("float32"),
                "nbr_pre": nbr_t[valid].astype("float32"),
            }))
    obs_df = pd.concat(obs_list, ignore_index=True)

    obs_df = obs_df.sort_values(["indx_box", "data_s2"]).reset_index(drop=True)
    g = obs_df.groupby("indx_box", sort=False)
    obs_df["delta_ndvi_pre"] = g["ndvi_pre"].diff().astype("float32")
    obs_df["delta_nbr_pre"] = g["nbr_pre"].diff().astype("float32")

    #gerando a matriz para preencher
    datas_aug = pd.date_range(DATE_STUDY_START, DATE_STUDY_END, freq="D")
    aug_keys = pd.MultiIndex.from_product(
        [indx_arr, datas_aug],
        names=["indx_box", "data"],
    ).to_frame(index=False)

    stac_df = pd.merge_asof(
        aug_keys.sort_values("data"),
        obs_df.sort_values("data_s2"),
        left_on="data",
        right_on="data_s2",
        by="indx_box",
        direction="backward",
        allow_exact_matches=False,  # ANTI-LEAKAGE: estritamente data_s2 < data!
    )
    stac_df["dias_desde_s2"] = (stac_df["data"] - stac_df["data_s2"]).dt.days.astype("float32")
    stac_df = stac_df.drop(columns=["data_s2"])

    return stac_df



def build_stac_dataset():
    itens = search_sentinel2_itens()
    grid_gdf = gpd.read_parquet(DATA_PROCESSED / f"grid_Pantanal_{GRID_CELL_SIZE_M}m.parquet")
    cube, col_min, row_max = load_sentinel2(itens, BANDAS, grid_gdf, GRID_CELL_SIZE_M)
    dataset = pd.read_parquet(DATA_PROCESSED / "dataset.parquet")
    
    stac_df = extract_pre_fetures(cube, grid_gdf, col_min, row_max)
    stac_df.to_parquet(DATA_PROCESSED / "stac_s2_features.parquet", index=False)
    
    
    dataset_stac = dataset.merge(stac_df, on=["indx_box", "data"], how="left")
    dataset_stac.to_parquet(DATA_PROCESSED / "dataset_stac.parquet", index=False)
    return dataset_stac


if __name__ == "__main__":
    build_stac_dataset()