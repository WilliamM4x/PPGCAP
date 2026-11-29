from src.config import DATA_RAW, DATA_PROCESSED, CRS_METRIC, CRS_WGS84, GRID_CELL_SIZE_M
from shapely.geometry import box 
import pandas as pd
import geopandas as gpd

def load_bioma(bioma='Pantanal'):
    if not bioma in ["Amazônia", "Caatinga", "Cerrado", "Mata Atlântica", "Pampa", "Pantanal"]:
        raise ValueError(f"Bioma inválido: {bioma}. Use Amazônia", "Cerrado", "Caatinga", "Mata Atlântica", "Pampa", "Pantanal")
    path_bioma = DATA_RAW / "Biomas_250mil" / "lm_bioma_250.shp"
    bioma_gdf = gpd.read_file(path_bioma)
    bioma_gdf = bioma_gdf[bioma_gdf['Bioma'] == bioma]
    bioma_gdf = bioma_gdf.to_crs(CRS_METRIC) 
   
    return bioma_gdf

def grid(bioma_name="Pantanal", cellsize=GRID_CELL_SIZE_M):
    bioma = load_bioma(bioma_name)
    xmin, ymin, xmax, ymax = bioma.total_bounds  # xmin, ymin, xmax, ymax

    # Criação da malha usando apenas geopandas
    cols = list(range(int(xmin//cellsize), int(xmax//cellsize) + 1))
    rows = list(range(int(ymin//cellsize), int(ymax//cellsize) + 1))
    
    # Criação das geometrias usando compreensão de listas (mais rápido que loop)
    records = []
    for x in cols:
        for y in rows:
            records.append({
                "idCol": x,
                "idRow": y,
                "geometry": box(x * cellsize, y * cellsize, (x + 1) * cellsize, (y + 1) * cellsize),
            })
    # Criação do GeoDataFrame da malha
    grid_gdf = gpd.GeoDataFrame(records, crs=CRS_METRIC)
    #Cliper poligon
    grid_gdf = gpd.sjoin(grid_gdf, bioma[["geometry"]], predicate="intersects").drop(columns=["index_right"])
    
    #index box
    grid_gdf["indx_box"] = grid_gdf["idCol"].astype(str) + "_" + grid_gdf["idRow"].astype(str)
    
    #centro da célula Metrico
    grid_gdf["x_center_m"] = grid_gdf.geometry.centroid.x
    grid_gdf["y_center_m"] = grid_gdf.geometry.centroid.y
    
    #centro da célula em wgs84
    centroids_wgs84 = grid_gdf.geometry.centroid.to_crs(CRS_WGS84)
    grid_gdf["x_center"] = centroids_wgs84.x
    grid_gdf["y_center"] = centroids_wgs84.y

    grid_gdf = grid_gdf[['indx_box','idCol', 'idRow', 'x_center', 'y_center', 'x_center_m', 'y_center_m', 'geometry']].reset_index(drop=True)

    grid_gdf.to_file(DATA_PROCESSED / f"grid_{bioma_name}_{cellsize}m.gpkg")
    grid_gdf.to_parquet(DATA_PROCESSED / f"grid_{bioma_name}_{cellsize}m.parquet")
    return grid_gdf
    

    
    
