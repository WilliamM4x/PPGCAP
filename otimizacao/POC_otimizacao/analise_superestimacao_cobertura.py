"""
Script para análise espacial quantitativa de:
1. Percentual de cobertura da máscara de referência (Recall / Sensibilidade).
2. Percentual de área supervalorada/majorada (Falso Positivo / Erro de Comissão).
3. Redução da superestimação obtida pelo raio otimizado em relação ao controle.
"""

import os
import geopandas as gpd
import pandas as pd

# =====================================================================
# CONFIGURAÇÃO DOS ARQUIVOS
# =====================================================================
PATH_MASK_TRAIN = "MaskPoligon/queimadas_com_foco_bbox2_20240803_20240904_TRAIN.geojson"
PATH_MASK_VAL   = "MaskPoligon/queimadas_com_foco_pantanal_gpkg_20240803_20240904_VALIDATE.geojson"

PATH_CTRL_TRAIN = "eventsResults/events_control_train.geojson"
PATH_OPT_TRAIN  = "eventsResults/events_optimized_train_1150.7m.geojson"
PATH_OPT_VAL    = "eventsResults/events_optimized_val_1150.7m.geojson"


def analisar_sobreposicao(nome_cenario, path_eventos, path_mascara):
    """
    Calcula as métricas exatas de interseção e superestimação entre
    uma camada de eventos e a máscara de cicatrizes de referência.
    """
    if not os.path.exists(path_eventos):
        raise FileNotFoundError(f"Arquivo de eventos não encontrado: {path_eventos}")
    if not os.path.exists(path_mascara):
        raise FileNotFoundError(f"Arquivo de máscara não encontrado: {path_mascara}")

    # Carrega e projeta para CRS métrico EPSG:5880
    gdf_mask = gpd.read_file(path_mascara).to_crs(epsg=5880)
    geom_mask = gdf_mask.union_all()
    area_mask = geom_mask.area / 1e6  # km²

    gdf_ev = gpd.read_file(path_eventos).to_crs(epsg=5880)
    geom_ev = gdf_ev.union_all()
    area_ev = geom_ev.area / 1e6  # km²

    # Interseção (Verdadeiro Positivo - TP)
    geom_inter = geom_ev.intersection(geom_mask)
    area_inter = geom_inter.area / 1e6  # km²

    # Área supervalorada/majorada (Falso Positivo - FP: dentro do evento, fora da máscara)
    area_supervalorada = max(0.0, area_ev - area_inter)

    # Métricas percentuais
    cobertura_mask_pct = (area_inter / area_mask) * 100.0 if area_mask > 0 else 0.0
    precisao_pct = (area_inter / area_ev) * 100.0 if area_ev > 0 else 0.0
    supervalorada_pct_evento = (area_supervalorada / area_ev) * 100.0 if area_ev > 0 else 0.0
    supervalorada_pct_mask = (area_supervalorada / area_mask) * 100.0 if area_mask > 0 else 0.0

    return {
        "cenario": nome_cenario,
        "n_eventos": len(gdf_ev),
        "area_mask_km2": area_mask,
        "area_evento_km2": area_ev,
        "area_intersecao_km2": area_inter,
        "cobertura_mask_pct": cobertura_mask_pct,
        "area_supervalorada_km2": area_supervalorada,
        "supervalorada_pct_evento": supervalorada_pct_evento,
        "supervalorada_pct_mask": supervalorada_pct_mask,
        "precisao_pct": precisao_pct
    }


def main():
    print("=" * 80)
    print("ANÁLISE DE COBERTURA E REDUÇÃO DE SUPERESTIMAÇÃO ESPACIAL")
    print("=" * 80)

    # 1. Análise do Conjunto de TREINO (BBox 2)
    res_ctrl_tr = analisar_sobreposicao(
        "Controle Treino (Raio 1300 m)",
        PATH_CTRL_TRAIN,
        PATH_MASK_TRAIN
    )
    res_opt_tr = analisar_sobreposicao(
        "Otimizado Treino (Raio 1150.7 m)",
        PATH_OPT_TRAIN,
        PATH_MASK_TRAIN
    )

    # Cálculo da redução de superestimação no Treino
    fp_ctrl = res_ctrl_tr["area_supervalorada_km2"]
    fp_opt = res_opt_tr["area_supervalorada_km2"]
    reducao_fp_km2 = fp_ctrl - fp_opt
    reducao_fp_pct = (reducao_fp_km2 / fp_ctrl) * 100.0 if fp_ctrl > 0 else 0.0

    # Redução da área total bruta
    reducao_area_total_km2 = res_ctrl_tr["area_evento_km2"] - res_opt_tr["area_evento_km2"]
    reducao_area_total_pct = (reducao_area_total_km2 / res_ctrl_tr["area_evento_km2"]) * 100.0

    # Diferença de cobertura real (Recall)
    dif_cobertura = res_opt_tr["cobertura_mask_pct"] - res_ctrl_tr["cobertura_mask_pct"]

    print("\n[1] CONJUNTO DE TREINO (Bbox2):")
    print("-" * 80)
    print(f"Área da Máscara de Referência (Ground Truth): {res_ctrl_tr['area_mask_km2']:.2f} km²")
    print(f"\n--- CONTROLE (Raio Padrão 1300 m) ---")
    print(f"  • Total de Eventos Gerados:          {res_ctrl_tr['n_eventos']}")
    print(f"  • Área Bruta dos Eventos:             {res_ctrl_tr['area_evento_km2']:.2f} km²")
    print(f"  • Área Intersectada com a Máscara:    {res_ctrl_tr['area_intersecao_km2']:.2f} km²")
    print(f"  • COBERTURA DA MÁSCARA (Recall):      {res_ctrl_tr['cobertura_mask_pct']:.2f}%")
    print(f"  • Área Supervalorada (Falso Positivo): {res_ctrl_tr['area_supervalorada_km2']:.2f} km²")
    print(f"  • % do Evento que era Supervalorado:  {res_ctrl_tr['supervalorada_pct_evento']:.2f}%")
    print(f"  • Precisão Espacial:                  {res_ctrl_tr['precisao_pct']:.2f}%")

    print(f"\n--- OTIMIZADO (Raio Otimizado 1150.7 m) ---")
    print(f"  • Total de Eventos Gerados:          {res_opt_tr['n_eventos']}")
    print(f"  • Área Bruta dos Eventos:             {res_opt_tr['area_evento_km2']:.2f} km²")
    print(f"  • Área Intersectada com a Máscara:    {res_opt_tr['area_intersecao_km2']:.2f} km²")
    print(f"  • COBERTURA DA MÁSCARA (Recall):      {res_opt_tr['cobertura_mask_pct']:.2f}%")
    print(f"  • Área Supervalorada (Falso Positivo): {res_opt_tr['area_supervalorada_km2']:.2f} km²")
    print(f"  • % do Evento que é Supervalorado:    {res_opt_tr['supervalorada_pct_evento']:.2f}%")
    print(f"  • Precisão Espacial:                  {res_opt_tr['precisao_pct']:.2f}%")

    print(f"\n--- GANHO DA OTIMIZAÇÃO (Controle 1300 m vs Otimizado 1150.7 m) ---")
    print(f"  >> Área Falsa/Supervalorada Eliminada:  {reducao_fp_km2:.2f} km²")
    print(f"  >> REDUÇÃO DA SUPERVALORIZAÇÃO:         {reducao_fp_pct:.2f}% a menos de falso positivo")
    print(f"  >> Redução da Área Bruta Total:         {reducao_area_total_km2:.2f} km² ({reducao_area_total_pct:.2f}%)")
    print(f"  >> Variação na Cobertura Real:          {dif_cobertura:+.2f}% (perde apenas {abs(dif_cobertura):.2f}% para enxugar {reducao_fp_km2:.2f} km² de ruído)")
    print(f"  >> Aumento na Precisão Espacial:        {res_opt_tr['precisao_pct'] - res_ctrl_tr['precisao_pct']:+.2f} pontos percentuais")

    # 2. Análise da Validação
    if os.path.exists(PATH_OPT_VAL) and os.path.exists(PATH_MASK_VAL):
        res_opt_vl = analisar_sobreposicao(
            "Otimizado Validação (Raio 1150.7 m)",
            PATH_OPT_VAL,
            PATH_MASK_VAL
        )
        print("\n\n" + "=" * 80)
        print("[2] CONJUNTO DE VALIDAÇÃO (Pantanal GPKG - Generalização Espacial):")
        print("-" * 80)
        print(f"Área da Máscara de Validação (Ground Truth): {res_opt_vl['area_mask_km2']:.2f} km²")
        print(f"  • Total de Eventos Gerados:          {res_opt_vl['n_eventos']}")
        print(f"  • Área Bruta dos Eventos:             {res_opt_vl['area_evento_km2']:.2f} km²")
        print(f"  • Área Intersectada com a Máscara:    {res_opt_vl['area_intersecao_km2']:.2f} km²")
        print(f"  • COBERTURA DA MÁSCARA (Recall):      {res_opt_vl['cobertura_mask_pct']:.2f}%")
        print(f"  • Área Supervalorada (Falso Positivo): {res_opt_vl['area_supervalorada_km2']:.2f} km²")
        print(f"  • % do Evento que é Supervalorado:    {res_opt_vl['supervalorada_pct_evento']:.2f}%")
        print(f"  • Precisão Espacial:                  {res_opt_vl['precisao_pct']:.2f}%")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

