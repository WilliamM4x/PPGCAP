"""Configurações centrais da POC (caminhos, período, CRS, satélites e grade quadrada)."""

from pathlib import Path

# Diretórios do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
OUTPUTS_FIGURES = ROOT_DIR / "outputs" / "figures"
OUTPUTS_MODELS = ROOT_DIR / "outputs" / "models"

# Janela temporal do estudo
# Incluímos ~11 dias de julho para calcular lags (t-5, t-10) sem perder o início de agosto
DATE_BUFFER_START = "2024-07-20"
DATE_STUDY_START = "2024-08-01"
DATE_STUDY_END = "2024-08-31"

# Split temporal inicial (a ser confirmado na EDA considerando o pico de 20-25/08)
TRAIN_END = "2024-08-18"   # 01/08 a 18/08
VAL_END = "2024-08-22"     # 19/08 a 22/08 (início do pico - tuning / early stopping)
# Teste: 23/08 a 31/08 (auge do pico + continuidade - avaliação final intocada)

# Satélites esperados (MODIS ~1 km + VIIRS ~375 m)
TARGET_SATELLITES = (
    "AQUA_M-M",
    "AQUA_M-T",
    "TERRA_M-M",
    "TERRA_M-T",
    "NOAA-20",
    "NOAA-21",
    "NPP-375",
    "NPP-375D",
)

# Projeções espaciais
CRS_WGS84 = "EPSG:4326"
CRS_METRIC = "EPSG:5880"   # SIRGAS 2000 / Brazil Polyconic (distâncias em metros)

# Grade quadrada regular (mimetizando pixels MODIS 1 km / VIIRS 375 m)
# Pode ser ajustado para 1000 m após avaliar densidade e tempo de execução na EDA
GRID_CELL_SIZE_M = 2000

# STAC Brazil Data Cube (INPE)
BDC_STAC_URL = "https://data.inpe.br/bdc/stac/v1/"

BANDAS = ['B12', 'B08', 'B04', 'SCL']




#| Fonte | Resolução nativa | Operação para `2 km` | Justificativa física |
#| --- | :---: | :---: | --- |
#| Copernicus DEM | `30 m` | Upscaling (`average`) | Elevação/declividade média da célula de `4 km²` |
#| Sentinel-2 L2A | `10–20 m` | Upscaling (`average`) | Estado médio de biomassa/umidade da célula |
#| VIIRS / MODIS | `375 m / 1 km` | Agregação diária | Ocorrência e intensidade (FRP médio/P90/máx) na célula |
#| ERA5 (Open-Meteo) | `~11–25 km` | Downscaling (`cKDTree`) | Variáveis sinóticas (temperatura, umidade, frentes frias) variam suavemente em dezenas de km |