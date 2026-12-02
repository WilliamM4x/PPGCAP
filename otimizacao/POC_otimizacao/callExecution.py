import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

import gerarEventos
import genetic_algorithm

# =====================================================================
# Configs
# =====================================================================
MARGIN_BOX = 50  # Margem de 50m ao redor do polígono para capturar focos de borda
DATA_INICIO = "2024-08-03"
DATA_FIM = "2024-09-04"

caminho_train = "MaskPoligon/queimadas_com_foco_bbox2_20240803_20240904_TRAIN.geojson"
caminho_val = "MaskPoligon/queimadas_com_foco_pantanal_gpkg_20240803_20240904_VALIDATE.geojson"
caminho_focos = "focosPantanal080320240904.geojson"

os.makedirs("eventsResults", exist_ok=True)

# =====================================================================
# 1. CARREGAR MÁSCARAS E RECORTAR FOCOS (TREINO E VALIDAÇÃO)
# =====================================================================
print("--- Carregando Geometrias de Treino e Validação ---", flush=True)

# Treino
gdf_train = gpd.read_file(caminho_train).to_crs(epsg=5880)
geom_train = gdf_train.union_all()
area_train = geom_train.area
print(f"Máscara TREINO: {area_train/1e6:.2f} km² ({len(gdf_train)} polígonos)", flush=True)

# Validação
gdf_val = gpd.read_file(caminho_val).to_crs(epsg=5880)
geom_val = gdf_val.union_all()
area_val = geom_val.area
print(f"Máscara VALIDAÇÃO: {area_val/1e6:.2f} km² ({len(gdf_val)} polígonos)", flush=True)

# Focos Totais
print(f"Carregando focos de {caminho_focos}...", flush=True)
gdf_focos_total = gpd.read_file(caminho_focos).to_crs(epsg=5880)

# Recorte espacial dos focos para cada região
envelope_train = geom_train.envelope.buffer(MARGIN_BOX)
focos_train = gdf_focos_total[gdf_focos_total.geometry.within(envelope_train)].copy()

envelope_val = geom_val.envelope.buffer(MARGIN_BOX)
focos_val = gdf_focos_total[gdf_focos_total.geometry.within(envelope_val)].copy()

print(f"Focos no Pantanal inteiro: {len(gdf_focos_total)}", flush=True)
print(f"Focos no Treino (bbox2): {len(focos_train)} | Focos na Validação (pantanal_gpkg): {len(focos_val)}", flush=True)

COUNT_ESPERADO_TREINO = 442  #os mais fragmentados retrorna algo em torono de 442 #max(len(focos_train), 1)
COUNT_ESPERADO_VAL = 312 #max(len(focos_val), 1)

# =====================================================================
# EVENTOS CONTROLE (Baseline raio padrão 1300m)
# =====================================================================
print("\nGerando eventos de controle (raio padrão 1300m)...", flush=True)
eventos_ctrl_train = gerarEventos.executarProcessamento(
    data_inicio=DATA_INICIO,
    data_fim=DATA_FIM,
    raio=1300,
    gdf_focos=focos_train,
    satelites_alvo=None,
    retornar_crs_4326=False
)
eventos_ctrl_train.to_file("eventsResults/events_control_train.geojson", driver="GeoJSON")
print("Controle de treino salvo em 'eventsResults/events_control_train.geojson'.", flush=True)

# =====================================================================
# FUNÇÃO OBJETIVO DE TREINO (fob) E VALIDAÇÃO
# =====================================================================
fob_cache_train = {}
fob_cache_val = {}

def calcular_metricas(eventos, geom_ref, area_ref, count_esperado):
    count_eventos = len(eventos)
    if count_eventos == 0:
        return 0.0, 0.0, 0.0, 0.0, 0, 0.0 #Caso patólogico que não houvesse eventos 

    # União da área acumulada de todos os eventos gerados
    geom_eventos = eventos.union_all()
    area_eventos = geom_eventos.area

    intersecao = geom_eventos.intersection(geom_ref).area

    precision = (intersecao / area_eventos) if area_eventos > 0 else 0.0
    recall = (intersecao / area_ref) if area_ref > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    penalidade_eventos = min(count_eventos / count_esperado, 1.0)

    # Combinação multiobjetivo: penalizar se houver muitos eventos
    w_area = 2.0
    w_eventos = 0.5
    score = (w_area * f1) - (w_eventos * penalidade_eventos)
    #f_linear = 1.0 - score

    f_ob = float(np.exp(6 * score))

    return f_ob, f1, precision, recall, count_eventos, score


def fob(x):
    """Função Objetivo"""
    raio_key = float(x)
    if raio_key in fob_cache_train:
        return fob_cache_train[raio_key]["cost"]

    eventos = gerarEventos.executarProcessamento(
        data_inicio=DATA_INICIO,
        data_fim=DATA_FIM,
        raio=raio_key,
        gdf_focos=focos_train,
        satelites_alvo=None,
        retornar_crs_4326=False
    )
    cost, f1, prec, rec, cnt, score = calcular_metricas(eventos, geom_train, area_train, COUNT_ESPERADO_TREINO)
    fob_cache_train[raio_key] = {"cost": cost, "f1": f1, "prec": prec, "rec": rec, "cnt": cnt, "score": score}
    
    #print(f"  -> [Treino] Raio = {raio_key:.2f} m | F1 = {f1:.4f} | Eventos = {cnt} | Score = {score:.4f} | Cost = {cost:.4f}", flush=True)
    return cost


def avaliar_validacao(x):
    raio_key = float(x)
    if raio_key in fob_cache_val:
        return fob_cache_val[raio_key]

    eventos = gerarEventos.executarProcessamento(
        data_inicio=DATA_INICIO,
        data_fim=DATA_FIM,
        raio=raio_key,
        gdf_focos=focos_val,
        satelites_alvo=None,
        retornar_crs_4326=False
    )
    cost, f1, prec, rec, cnt, score = calcular_metricas(eventos, geom_val, area_val, COUNT_ESPERADO_VAL)
    fob_cache_val[raio_key] = {"cost": cost, "f1": f1, "prec": prec, "rec": rec, "cnt": cnt, "score": score}
    return fob_cache_val[raio_key]


# =====================================================================
# EXECUTAR O ALGORITMO GENÉTICO COM MÚLTIPLAS REPETIÇÕES
# =====================================================================
minRatio = 800
maxRatio = 1500
pop_size = 100        # População adequada para espaço unidimensional
crom_size = 9         # 10 bits -> ~1.36 m de resolução
n_generations = 1000  # Épocas suficientes para convergência
pm = 0.001
n_runs = 10           # 10 repetições com sementes independentes
seeds = [42 + i * 13 for i in range(n_runs)]

resolucao = (maxRatio - minRatio) / ((2 ** crom_size) - 1)
print(f"\n============================================================", flush=True)
print(f"INICIANDO EXPERIMENTO COM {n_runs} REPETIÇÕES INDEPENDENTES", flush=True)
print(f"Intervalo: [{minRatio}, {maxRatio}] m | População: {pop_size} | Bits: {crom_size} (~{resolucao:.2f}m) | Gerações: {n_generations}", flush=True)
print(f"============================================================\n", flush=True)

all_runs_train_fob = []
all_runs_val_fob = []
all_runs_train_f1 = []
all_runs_val_f1 = []
all_runs_train_score = []
all_runs_val_score = []
all_runs_best_x = []
results_summary = []

global_best_r = None
global_best_cost = -float('inf')

for run_idx, seed in enumerate(seeds):
    np.random.seed(seed)
    print(f"\n>>> Rodada {run_idx + 1:02d}/{n_runs:02d} (Seed = {seed}) <<<", flush=True)

    population = genetic_algorithm.Population(
        pop_size, crom_size, minRatio, maxRatio, fob, genetic_algorithm.fitness
    )

    # Listas para rastreamento e gráficos
    history_train_fob = []
    history_val_fob = []
    history_train_f1 = []
    history_val_f1 = []
    history_train_score = []
    history_val_score = []
    history_best_x = []


    for generation in range(n_generations):
        # Melhor indivíduo da geração atual
        best = max(population.individuals, key=lambda ind: ind.fitness)
        best_raio = float(best.x_r)

        train_metrics = fob_cache_train.get(best_raio, {"cost": best.fob, "f1": 0.0, "score": 0.0})
        train_loss = train_metrics["cost"]
        train_f1 = train_metrics.get("f1", 0.0)
        train_score = train_metrics.get("score", 0.0)

        # Avalia o melhor indivíduo no conjunto de VALIDAÇÃO
        val_metrics = avaliar_validacao(best_raio)
        val_loss = val_metrics["cost"]
        val_f1 = val_metrics.get("f1", 0.0)
        val_score = val_metrics.get("score", 0.0)

        # Salva no histórico
        history_train_fob.append(train_loss)
        history_val_fob.append(val_loss)
        history_train_f1.append(train_f1)
        history_val_f1.append(val_f1)
        history_train_score.append(train_score)
        history_val_score.append(val_score)
        history_best_x.append(best_raio)

        # Exibe progresso da geração
        if generation % 10 == 0 or generation == n_generations - 1:
            print(
                f"  [Geração {generation + 1:02d}/{n_generations:02d}] "
                f"Raio = {best_raio:.2f} m | "
                f"Tr f_val = {train_loss:.4f} | Tr Score = {train_score:.4f} | "
                f"Val f_val = {val_loss:.4f} | Val Score = {val_score:.4f}",
                flush=True
            )

        # Seleção, cruzamento e mutação
        roulette = genetic_algorithm.Roulette(population)
    
        # Add elitismo
        # best_current = min(population.individuals, key=lambda ind: ind.fob)
        # new_individuals = [best_current]  # Preserva o melhor intacto
        new_individuals = [] #tirei a mutação

        while len(new_individuals) < pop_size:

            idx1 = roulette.spin()
            idx2 = roulette.spin()

            parent_1 = population.individuals[idx1]
            parent_2 = population.individuals[idx2]

            child_1, child_2 = genetic_algorithm.cross(parent_1, parent_2)

            child_1 = genetic_algorithm.mutation(child_1, pm)
            child_2 = genetic_algorithm.mutation(child_2, pm)

            new_individuals.append(child_1)

            if len(new_individuals) < pop_size:
                new_individuals.append(child_2)

        # Substituição populacional
        population.individuals = new_individuals

    final_best_r = history_best_x[-1]
    final_train_fob = history_train_fob[-1]
    final_val_fob = history_val_fob[-1]
    final_train_f1 = history_train_f1[-1]
    final_val_f1 = history_val_f1[-1]
    final_train_score = history_train_score[-1]
    final_val_score = history_val_score[-1]

    final_tr = fob_cache_train.get(final_best_r, {})
    final_vl = fob_cache_val.get(final_best_r, {})

    all_runs_train_fob.append(history_train_fob)
    all_runs_val_fob.append(history_val_fob)
    all_runs_train_f1.append(history_train_f1)
    all_runs_val_f1.append(history_val_f1)
    all_runs_train_score.append(history_train_score)
    all_runs_val_score.append(history_val_score)
    all_runs_best_x.append(history_best_x)

    results_summary.append({
        "run": run_idx + 1,
        "seed": seed,
        "raio": round(final_best_r, 2),
        "tr_loss": round(final_train_fob, 4),
        "tr_score": round(final_train_score, 4),
        "tr_prec": round(final_tr.get("prec", 0.0), 4),
        "tr_rec": round(final_tr.get("rec", 0.0), 4),
        "tr_f1": round(final_train_f1, 4),
        "tr_ev": final_tr.get("cnt", 0),
        "val_loss": round(final_val_fob, 4),
        "val_score": round(final_val_score, 4),
        "val_prec": round(final_vl.get("prec", 0.0), 4),
        "val_rec": round(final_vl.get("rec", 0.0), 4),
        "val_f1": round(final_val_f1, 4),
        "val_ev": final_vl.get("cnt", 0)
    })

    print(
        f"  Final Rodada {run_idx + 1:02d}: Raio = {final_best_r:.2f} m | "
        f"Tr f_val = {final_train_fob:.4f} (Score={final_train_score:.4f}, Ev={final_tr.get('cnt', 0)}) | "
        f"Val f_val = {final_val_fob:.4f} (Score={final_val_score:.4f}, Ev={final_vl.get('cnt', 0)})",
        flush=True
    )

    if final_train_fob > global_best_cost:
        global_best_cost = final_train_fob
        global_best_r = final_best_r

# =====================================================================
# ESTATÍSTICAS CONSOLIDADAS
# =====================================================================
df_results = pd.DataFrame(results_summary)
print("\n" + "=" * 95, flush=True)
print("TABELA RESUMO DAS 10 RODADAS INDEPENDENTES:", flush=True)
print("=" * 95, flush=True)
print(df_results.to_string(index=False), flush=True)

mean_r = df_results["raio"].mean()
std_r = df_results["raio"].std()
mean_tr_fval = df_results["tr_loss"].mean()
std_tr_fval = df_results["tr_loss"].std()
mean_tr_score = df_results["tr_score"].mean()
std_tr_score = df_results["tr_score"].std()

mean_val_fval = df_results["val_loss"].mean()
std_val_fval = df_results["val_loss"].std()
mean_val_score = df_results["val_score"].mean()
std_val_score = df_results["val_score"].std()

print("-" * 95, flush=True)
print(f"Raio Ótimo Médio:     {mean_r:.2f} ± {std_r:.2f} m", flush=True)
print(f"Treino Médio:         f_val = {mean_tr_fval:.4f} ± {std_tr_fval:.4f} | Score = {mean_tr_score:.4f} ± {std_tr_score:.4f} | Ev = {df_results['tr_ev'].mean():.1f}", flush=True)
print(f"Validação Médio:      f_val = {mean_val_fval:.4f} ± {std_val_fval:.4f} | Score = {mean_val_score:.4f} ± {std_val_score:.4f} | Ev = {df_results['val_ev'].mean():.1f}", flush=True)
print("=" * 95 + "\n", flush=True)

# Exporta eventos ótimos globais
eventos_opt_train = gerarEventos.executarProcessamento(
    data_inicio=DATA_INICIO,
    data_fim=DATA_FIM,
    raio=global_best_r,
    gdf_focos=focos_train,
    satelites_alvo=None,
    retornar_crs_4326=False
)
eventos_opt_train.to_file(f"eventsResults/events_optimized_train_{global_best_r:.1f}m.geojson", driver="GeoJSON")

# Exporta eventos otimizados de Validação
eventos_opt_val = gerarEventos.executarProcessamento(
    data_inicio=DATA_INICIO,
    data_fim=DATA_FIM,
    raio=global_best_r,
    gdf_focos=focos_val,
    satelites_alvo=None,
    retornar_crs_4326=False
)
eventos_opt_val.to_file(f"eventsResults/events_optimized_val_{global_best_r:.1f}m.geojson", driver="GeoJSON")

# =====================================================================
# Save
# =====================================================================
print("Gerando gráficos de convergência (f_ob vs Gerações e Score vs Gerações)...", flush=True)
generations = np.arange(1, n_generations + 1)

arr_train_fob = np.array(all_runs_train_fob)
arr_val_fob = np.array(all_runs_val_fob)
arr_train_score = np.array(all_runs_train_score)
arr_val_score = np.array(all_runs_val_score)
arr_best_x = np.array(all_runs_best_x)

# Salva o histórico de convergência para replotagem sem reprocessar o AG
np.savez(
    "eventsResults/history_convergence.npz",
    generations=generations,
    train_fob=arr_train_fob,
    val_fob=arr_val_fob,
    train_score=arr_train_score,
    val_score=arr_val_score,
    best_x=arr_best_x
)