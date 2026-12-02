"""
Gera mapa de localização 100% georreferenciado (300 DPI) do Bioma Pantanal
no Brasil com os recortes exatos da Área 1 (Validação) e Área 2 (Treino).
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np

# Carrega biomas IBGE (EPSG:4674) e áreas de estudo exatas
biomas = gpd.read_file("Biomas_250mil/lm_bioma_250.shp").to_crs(epsg=4674)
area1 = gpd.read_file("bboxPanatanal.gpkg").to_crs(epsg=4674)  # Validação
area2 = gpd.read_file("bbox2.gpkg").to_crs(epsg=4674)          # Treino

pantanal = biomas[biomas["Bioma"] == "Pantanal"]
outros = biomas[biomas["Bioma"] != "Pantanal"]

# Configura figura limpa e de alta resolução
fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("#CFE5F5")  # Oceano azul claro suave

# Grade cartográfica
ax.set_xlim(-74.5, -34.0)
ax.set_ylim(-34.2, 6.0)
ax.set_xticks([-70, -60, -50, -40])
ax.set_yticks([0, -10, -20, -30])
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(int(x))}°O"))
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, _: "0°" if y == 0 else f"{abs(int(y))}°S")
)
ax.xaxis.tick_top()
ax.tick_params(axis="both", labelsize=8.5, length=3, width=0.8, colors="#1F2933")
for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_fontweight("bold")
ax.grid(True, linestyle="-", linewidth=0.5, color="#5C7A99", alpha=0.45, zorder=1)

# Outros biomas do Brasil
outros.plot(ax=ax, color="#BFC9BC", edgecolor="white", linewidth=0.7, zorder=2)

# Sombra suave no Pantanal para destaque visual
for dx, dy, alpha in [(0.35, -0.35, 0.14), (0.20, -0.20, 0.18)]:
    pantanal.translate(xoff=dx, yoff=dy).plot(
        ax=ax, color="#1F2933", edgecolor="none", alpha=alpha, zorder=3
    )

# Bioma Pantanal em destaque
pantanal.plot(ax=ax, color="#A8D066", edgecolor="#3E611E", linewidth=0.9, zorder=4)

# Áreas de estudo exatas (Área 1 = Laranja Validação, Área 2 = Azul Treino)
area1.plot(ax=ax, color="#E07A16", edgecolor="#8C2D04", linewidth=1.0, alpha=0.88, zorder=6)
area2.plot(ax=ax, color="#1B5E9E", edgecolor="#0B2E59", linewidth=1.0, alpha=0.88, zorder=6)

# Legenda limpa no canto inferior esquerdo (sem cobrir o Brasil)
leg_items = [
    mpatches.Patch(facecolor="#A8D066", edgecolor="#3E611E", linewidth=0.8, label="Bioma Pantanal"),
    mpatches.Patch(facecolor="#1B5E9E", edgecolor="#0B2E59", linewidth=0.8, label="Área 2 (Treino)"),
    mpatches.Patch(facecolor="#E07A16", edgecolor="#8C2D04", linewidth=0.8, label="Área 1 (Validação)"),
]
leg = ax.legend(
    handles=leg_items,
    loc="lower left",
    fontsize=7.6,
    frameon=True,
    facecolor="white",
    edgecolor="#0B2E59",
    framealpha=0.94,
    handlelength=1.2,
    borderpad=0.45,
    labelspacing=0.32,
)
for txt in leg.get_texts():
    txt.set_fontweight("bold")
    txt.set_color("#1F2933")

# Remove rótulos automáticos em inglês do GeoPandas
ax.set_xlabel("")
ax.set_ylabel("")

# Moldura limpa em azul escuro INPE
for spine in ax.spines.values():
    spine.set_edgecolor("#0B2E59")
    spine.set_linewidth(1.2)

ax.set_aspect("equal", adjustable="box")
plt.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.02)

# Desenha leve envoltória pontilhada em torno das duas áreas para ancorar o zoom
b1 = area1.total_bounds  # minx, miny, maxx, maxy
b2 = area2.total_bounds
minx = min(b1[0], b2[0]) - 0.15
miny = min(b1[1], b2[1]) - 0.15
maxx = max(b1[2], b2[2]) + 0.15
maxy = max(b1[3], b2[3]) + 0.15
env_rect = mpatches.Rectangle(
    (minx, miny), maxx - minx, maxy - miny,
    fill=False, edgecolor="#C44D1B", linewidth=0.95, linestyle="--", zorder=7
)
ax.add_patch(env_rect)

out_path = "apresentacao/mapa_localizacao_pantanal.png"
fig.savefig(out_path, dpi=300)

# Calcula coordenadas normalizadas exatas [0..1] da envoltória combinada na figura salva
fig.canvas.draw()
p_tr = fig.transFigure.inverted().transform(ax.transData.transform((maxx, maxy)))
p_br = fig.transFigure.inverted().transform(ax.transData.transform((maxx, miny)))
print(f"Salvo em: {out_path}")
print(f"Box combinado lon/lat: [{minx:.3f}, {miny:.3f}] -> [{maxx:.3f}, {maxy:.3f}]")
print(f"Coordenadas normalizadas na imagem (para TikZ):")
print(f"  top-right    = ({p_tr[0]:.4f}, {p_tr[1]:.4f})")
print(f"  bottom-right = ({p_br[0]:.4f}, {p_br[1]:.4f})")
plt.close(fig)
