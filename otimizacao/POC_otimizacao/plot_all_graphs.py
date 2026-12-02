import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# =====================================================================
# CARREGA OS DADOS SALVOS DO HISTÓRICO
# =====================================================================
data_path = "eventsResults/history_convergence.npz"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Arquivo {data_path} não encontrado.")

data = np.load(data_path)
generations = data["generations"]
arr_train_loss = data["train_fob"]
arr_val_loss = data["val_fob"]
arr_train_score = data["train_score"]
arr_val_score = data["val_score"]
arr_best_x = data["best_x"]

n_runs = arr_train_loss.shape[0]

# Tabela das 10 rodadas
raios_finais = arr_best_x[:, -1]
mean_r = float(np.mean(raios_finais))
std_r = float(np.std(raios_finais, ddof=1)) if n_runs > 1 else 0.0

# Como o AG maximiza fitness/fob, o melhor individual é o de MAIOR valor (np.argmax)
best_run_idx = int(np.argmax(arr_train_loss[:, -1]))
global_best_r = float(raios_finais[best_run_idx])

print(f"Dados carregados: {n_runs} rodadas x {len(generations)} gerações.")
print(f"Raio Médio Final: {mean_r:.2f} ± {std_r:.2f} m | Melhor: {global_best_r:.2f} m")

# Configuração de estilo geral
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# =====================================================================
# 1. GRÁFICO: CONVERGÊNCIA f_ob DETALHADO (TREINO E VALIDAÇÃO COM a) E b))
# =====================================================================
fig_loss, (ax_tl, ax_vl) = plt.subplots(1, 2, figsize=(16, 6.2))

# Treino f_ob
for r in range(n_runs):
    ax_tl.plot(generations, arr_train_loss[r], color='royalblue', alpha=0.3, linewidth=1)
ax_tl.plot(generations, np.mean(arr_train_loss, axis=0), color='blue', linewidth=2.5, label='Média (10 Runs)')
ax_tl.fill_between(
    generations,
    np.mean(arr_train_loss, axis=0) - np.std(arr_train_loss, axis=0),
    np.mean(arr_train_loss, axis=0) + np.std(arr_train_loss, axis=0),
    color='blue', alpha=0.15, label='± 1 Desvio Padrão'
)
ax_tl.set_title(r'a) Convergência: Treino  vs Gerações', fontsize=17, fontweight='bold', pad=12)
ax_tl.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_tl.set_ylabel(r'Função Aptidão', fontsize=16, fontweight='bold')
ax_tl.tick_params(axis='both', which='major', labelsize=14)
for t in ax_tl.get_xticklabels() + ax_tl.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_tl.grid(True, linestyle='--', alpha=0.5)
ax_tl.legend(fontsize=12, frameon=True)

# Validação f_ob
for r in range(n_runs):
    ax_vl.plot(generations, arr_val_loss[r], color='coral', alpha=0.3, linewidth=1)
ax_vl.plot(generations, np.mean(arr_val_loss, axis=0), color='red', linewidth=2.5, label='Média (10 Runs)')
ax_vl.fill_between(
    generations,
    np.mean(arr_val_loss, axis=0) - np.std(arr_val_loss, axis=0),
    np.mean(arr_val_loss, axis=0) + np.std(arr_val_loss, axis=0),
    color='red', alpha=0.15, label='± 1 Desvio Padrão'
)
ax_vl.set_title(r'b) Avaliação: Validação vs Gerações', fontsize=17, fontweight='bold', pad=12)
ax_vl.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_vl.set_ylabel(r'Função Aptidão', fontsize=16, fontweight='bold')
ax_vl.tick_params(axis='both', which='major', labelsize=14)
for t in ax_vl.get_xticklabels() + ax_vl.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_vl.grid(True, linestyle='--', alpha=0.5)
ax_vl.legend(fontsize=12, frameon=True)

plt.tight_layout()
plt.savefig("eventsResults/grafico_convergencia_fob_detalhado.png", dpi=300)
plt.close(fig_loss)
print("1/7 -> grafico_convergencia_fob_detalhado.png atualizado.")

# =====================================================================
# 2. GRÁFICO: CONVERGÊNCIA SCORE DETALHADO (COM a) E b))
# =====================================================================
fig_score, (ax_ts, ax_vs) = plt.subplots(1, 2, figsize=(16, 6.2))

# Treino Score
for r in range(n_runs):
    ax_ts.plot(generations, arr_train_score[r], color='mediumseagreen', alpha=0.35, linewidth=1)
ax_ts.plot(generations, np.mean(arr_train_score, axis=0), color='forestgreen', linewidth=2.5, label='Média (10 Runs)')
ax_ts.fill_between(
    generations,
    np.mean(arr_train_score, axis=0) - np.std(arr_train_score, axis=0),
    np.mean(arr_train_score, axis=0) + np.std(arr_train_score, axis=0),
    color='forestgreen', alpha=0.15, label='± 1 Desvio Padrão'
)
ax_ts.set_title(r'a) Evolução do Score Multiobjetivo (Treino)', fontsize=17, fontweight='bold', pad=12)
ax_ts.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_ts.set_ylabel('Score Multiobjetivo', fontsize=16, fontweight='bold')
ax_ts.tick_params(axis='both', which='major', labelsize=14)
for t in ax_ts.get_xticklabels() + ax_ts.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_ts.grid(True, linestyle='--', alpha=0.5)
ax_ts.legend(fontsize=12, frameon=True)

# Validação Score
for r in range(n_runs):
    ax_vs.plot(generations, arr_val_score[r], color='sandybrown', alpha=0.4, linewidth=1)
ax_vs.plot(generations, np.mean(arr_val_score, axis=0), color='chocolate', linewidth=2.5, label='Média (10 Runs)')
ax_vs.fill_between(
    generations,
    np.mean(arr_val_score, axis=0) - np.std(arr_val_score, axis=0),
    np.mean(arr_val_score, axis=0) + np.std(arr_val_score, axis=0),
    color='chocolate', alpha=0.15, label='± 1 Desvio Padrão'
)
ax_vs.set_title(r'b) Evolução do Score Multiobjetivo (Validação)', fontsize=17, fontweight='bold', pad=12)
ax_vs.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_vs.set_ylabel('Score Multiobjetivo', fontsize=16, fontweight='bold')
ax_vs.tick_params(axis='both', which='major', labelsize=14)
for t in ax_vs.get_xticklabels() + ax_vs.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_vs.grid(True, linestyle='--', alpha=0.5)
ax_vs.legend(fontsize=12, frameon=True)

plt.tight_layout()
plt.savefig("eventsResults/grafico_convergencia_score_detalhado.png", dpi=300)
plt.close(fig_score)
print("2/7 -> grafico_convergencia_score_detalhado.png atualizado.")

# =====================================================================
# 3. GRÁFICO: DISTRIBUIÇÃO DOS RAIOS (COM a) E b))
# =====================================================================
fig_rad, (ax_r1, ax_r2) = plt.subplots(1, 2, figsize=(16, 6.2))

# Trajetória dos raios
for r in range(n_runs):
    ax_r1.plot(generations, arr_best_x[r], color='mediumpurple', alpha=0.35, linewidth=1)
ax_r1.plot(generations, np.mean(arr_best_x, axis=0), color='indigo', linewidth=2.5, label=f'Raio Médio: {mean_r:.1f} m')
ax_r1.axhline(global_best_r, color='darkgreen', linestyle='--', linewidth=2, label=f'Melhor Global: {global_best_r:.1f} m')
ax_r1.set_title('a) Trajetória do Melhor Raio por Geração', fontsize=17, fontweight='bold', pad=12)
ax_r1.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_r1.set_ylabel('Raio (m)', fontsize=16, fontweight='bold')
ax_r1.tick_params(axis='both', which='major', labelsize=14)
for t in ax_r1.get_xticklabels() + ax_r1.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_r1.grid(True, linestyle='--', alpha=0.5)
ax_r1.legend(fontsize=12, frameon=True)

# Boxplot / Dispersão dos raios finais
ax_r2.boxplot(raios_finais, patch_artist=True, boxprops=dict(facecolor='lightblue', color='blue'))
ax_r2.scatter([1] * n_runs, raios_finais, color='darkred', s=50, zorder=5, label='Rodadas (Runs)')
ax_r2.set_title(f'b) Distribuição dos Raios Ótimos ({mean_r:.1f} ± {std_r:.1f} m)', fontsize=17, fontweight='bold', pad=12)
ax_r2.set_ylabel('Raio Final Encontrado (m)', fontsize=16, fontweight='bold')
ax_r2.set_xticks([1])
ax_r2.set_xticklabels([f'{n_runs} Rodadas'], fontsize=14, fontweight='bold')
ax_r2.tick_params(axis='both', which='major', labelsize=14)
for t in ax_r2.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
ax_r2.grid(True, linestyle='--', alpha=0.5)
ax_r2.legend(fontsize=12, frameon=True)

plt.tight_layout()
plt.savefig("eventsResults/grafico_distribuicao_raios_final.png", dpi=300)
plt.close(fig_rad)
print("3/7 -> grafico_distribuicao_raios_final.png atualizado.")

# =====================================================================
# 4. GRÁFICO: CONSOLIDADO 3 COLUNAS (COM a), b), c))
# =====================================================================
fig_all, (p1, p2, p3) = plt.subplots(1, 3, figsize=(20, 6.2))

# Painel 1: f_ob Treino vs Validação
p1.plot(generations, np.mean(arr_train_loss, axis=0), color='blue', linewidth=2.5, label=r'Treino $f_{ob}$')
p1.plot(generations, np.mean(arr_val_loss, axis=0), color='red', linestyle='--', linewidth=2.5, label=r'Validação $f_{ob}$')
p1.fill_between(generations, np.mean(arr_train_loss, axis=0) - np.std(arr_train_loss, axis=0), np.mean(arr_train_loss, axis=0) + np.std(arr_train_loss, axis=0), color='blue', alpha=0.1)
p1.fill_between(generations, np.mean(arr_val_loss, axis=0) - np.std(arr_val_loss, axis=0), np.mean(arr_val_loss, axis=0) + np.std(arr_val_loss, axis=0), color='red', alpha=0.1)
p1.set_title(r'a) Convergência: $f_{ob}$', fontsize=17, fontweight='bold', pad=12)
p1.set_xlabel('Geração', fontsize=16, fontweight='bold')
p1.set_ylabel(r'Função Objetivo $f_{ob}$', fontsize=16, fontweight='bold')
p1.tick_params(axis='both', which='major', labelsize=14)
for t in p1.get_xticklabels() + p1.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
p1.grid(True, linestyle='--', alpha=0.5)
p1.legend(fontsize=12, frameon=True)

# Painel 2: Score Multiobjetivo Treino vs Validação
p2.plot(generations, np.mean(arr_train_score, axis=0), color='forestgreen', linewidth=2.5, label='Treino Score')
p2.plot(generations, np.mean(arr_val_score, axis=0), color='chocolate', linestyle='--', linewidth=2.5, label='Validação Score')
p2.fill_between(generations, np.mean(arr_train_score, axis=0) - np.std(arr_train_score, axis=0), np.mean(arr_train_score, axis=0) + np.std(arr_train_score, axis=0), color='forestgreen', alpha=0.1)
p2.fill_between(generations, np.mean(arr_val_score, axis=0) - np.std(arr_val_score, axis=0), np.mean(arr_val_score, axis=0) + np.std(arr_val_score, axis=0), color='chocolate', alpha=0.1)
p2.set_title(r'b) Evolução: Score', fontsize=17, fontweight='bold', pad=12)
p2.set_xlabel('Geração', fontsize=16, fontweight='bold')
p2.set_ylabel('Score Multiobjetivo', fontsize=16, fontweight='bold')
p2.tick_params(axis='both', which='major', labelsize=14)
for t in p2.get_xticklabels() + p2.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
p2.grid(True, linestyle='--', alpha=0.5)
p2.legend(fontsize=12, frameon=True)

# Painel 3: Trajetória dos Raios
p3.plot(generations, np.mean(arr_best_x, axis=0), color='indigo', linewidth=2.5, label=f'Média: {mean_r:.1f} m')
p3.fill_between(generations, np.mean(arr_best_x, axis=0) - np.std(arr_best_x, axis=0), np.mean(arr_best_x, axis=0) + np.std(arr_best_x, axis=0), color='indigo', alpha=0.15, label='± 1 DP')
p3.axhline(global_best_r, color='darkgreen', linestyle=':', linewidth=2, label=f'Melhor: {global_best_r:.1f} m')
p3.set_title('c) Convergência: Raio Ótimo', fontsize=17, fontweight='bold', pad=12)
p3.set_xlabel('Geração', fontsize=16, fontweight='bold')
p3.set_ylabel('Raio (m)', fontsize=16, fontweight='bold')
p3.tick_params(axis='both', which='major', labelsize=14)
for t in p3.get_xticklabels() + p3.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')
p3.grid(True, linestyle='--', alpha=0.5)
p3.legend(fontsize=12, frameon=True)

plt.tight_layout()
plt.savefig("eventsResults/grafico_treino_validacao_ag.png", dpi=300)
plt.close(fig_all)
print("4/7 -> grafico_treino_validacao_ag.png atualizado.")

# =====================================================================
# 5. GRÁFICO: FOB VS GERAÇÕES COM TICKS DETALHADOS (SUBPLOTS VERTICAIS COM a) E b))
# =====================================================================
# Usamos a primeira rodada salva para gráficos de rodada única detalhada
tr_fob_single = arr_train_loss[0]
val_fob_single = arr_val_loss[0]
best_x_single = arr_best_x[0]
tr_score_single = arr_train_score[0]
val_score_single = arr_val_score[0]

opt_tr_idx = int(np.argmax(tr_score_single))
opt_val_idx = int(np.argmax(val_score_single))

fig_v_ticks, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9.5), sharex=True)

# Subplot 1: Treino fob
ax1.plot(generations, tr_fob_single, color='royalblue', linewidth=1.6, label=r'Treino $f_{ob}$')
ax1.axhline(tr_fob_single[opt_tr_idx], color='navy', linestyle='--', linewidth=1.4,
            label=f'Ótimo Treino: {tr_fob_single[opt_tr_idx]:.4f} (Geração {opt_tr_idx + 1}, Raio: {best_x_single[opt_tr_idx]:.1f} m)')
ax1.set_title(r'a) Convergência da Função Objetivo ($f_{ob}$) no Treino vs. Gerações', fontsize=17, fontweight='bold', pad=12)
ax1.set_ylabel(r'Função Objetivo $f_{ob}$', fontsize=16, fontweight='bold')
ax1.grid(True, which='major', linestyle='--', alpha=0.6)
ax1.grid(True, which='minor', linestyle=':', alpha=0.3)
ax1.legend(fontsize=12, frameon=True, loc='lower right')
ax1.tick_params(axis='y', which='major', labelsize=14)
for t in ax1.get_yticklabels():
    t.set_fontsize(14)
    t.set_fontweight('bold')

# Subplot 2: Validação fob
ax2.plot(generations, val_fob_single, color='crimson', linewidth=1.6, label=r'Validação $f_{ob}$')
ax2.axhline(val_fob_single[opt_val_idx], color='darkred', linestyle='--', linewidth=1.4,
            label=f'Ótimo Validação: {val_fob_single[opt_val_idx]:.4f} (Geração {opt_val_idx + 1}, Raio: {best_x_single[opt_val_idx]:.1f} m)')
ax2.set_title(r'b) Avaliação da Função Objetivo ($f_{ob}$) na Validação vs. Gerações', fontsize=17, fontweight='bold', pad=12)
ax2.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax2.set_ylabel(r'Função Objetivo $f_{ob}$', fontsize=16, fontweight='bold')
ax2.grid(True, which='major', linestyle='--', alpha=0.6)
ax2.grid(True, which='minor', linestyle=':', alpha=0.3)
ax2.legend(fontsize=12, frameon=True, loc='lower right')

ax2.xaxis.set_major_locator(ticker.MultipleLocator(50))
ax2.xaxis.set_minor_locator(ticker.MultipleLocator(10))
ax2.set_xlim(0, len(generations) + 5)
ax2.tick_params(axis='x', which='major', labelsize=13, rotation=45)
ax2.tick_params(axis='y', which='major', labelsize=14)
for t in ax2.get_xticklabels() + ax2.get_yticklabels():
    t.set_fontweight('bold')

plt.tight_layout()
plt.savefig('eventsResults/grafico_fob_vs_geracoes_ticks.png', dpi=300)
plt.close(fig_v_ticks)
print("5/7 -> grafico_fob_vs_geracoes_ticks.png atualizado.")

# =====================================================================
# 6. GRÁFICO: COMPARATIVO SOBREPOSTO COM TICKS
# =====================================================================
fig_comp, ax_cp = plt.subplots(figsize=(16, 6.2))

ax_cp.plot(generations, tr_fob_single, color='royalblue', linewidth=1.8, label=r'Treino $f_{ob}$')
ax_cp.plot(generations, val_fob_single, color='crimson', linestyle='--', linewidth=1.8, label=r'Validação $f_{ob}$')

ax_cp.set_title(r'Comparativo: Treino vs. Validação da Função Objetivo ($f_{ob}$) ao longo de 1000 Gerações', fontsize=17, fontweight='bold', pad=12)
ax_cp.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_cp.set_ylabel(r'Função Objetivo $f_{ob}$', fontsize=16, fontweight='bold')

ax_cp.xaxis.set_major_locator(ticker.MultipleLocator(50))
ax_cp.xaxis.set_minor_locator(ticker.MultipleLocator(10))
ax_cp.set_xlim(0, len(generations) + 5)
ax_cp.tick_params(axis='x', which='major', labelsize=13, rotation=45)
ax_cp.tick_params(axis='y', which='major', labelsize=14)
for t in ax_cp.get_xticklabels() + ax_cp.get_yticklabels():
    t.set_fontweight('bold')

ax_cp.grid(True, which='major', linestyle='--', alpha=0.6)
ax_cp.grid(True, which='minor', linestyle=':', alpha=0.3)
ax_cp.legend(fontsize=13, frameon=True, loc='lower right')

plt.tight_layout()
plt.savefig('eventsResults/grafico_fob_comparativo_ticks.png', dpi=300)
plt.close(fig_comp)
print("6/7 -> grafico_fob_comparativo_ticks.png atualizado.")

# =====================================================================
# 7. GRÁFICO: SCORE VS GERAÇÕES COM TICKS
# =====================================================================
fig_sc_ticks, ax_sc = plt.subplots(figsize=(16, 6.2))

ax_sc.plot(generations, tr_score_single, color='forestgreen', linewidth=1.8, label='Treino Score')
ax_sc.plot(generations, val_score_single, color='chocolate', linestyle='--', linewidth=1.8, label='Validação Score')

ax_sc.set_title(r'Evolução do Score Multiobjetivo ao longo de 1000 Gerações', fontsize=17, fontweight='bold', pad=12)
ax_sc.set_xlabel('Geração', fontsize=16, fontweight='bold')
ax_sc.set_ylabel('Score Multiobjetivo', fontsize=16, fontweight='bold')

ax_sc.xaxis.set_major_locator(ticker.MultipleLocator(50))
ax_sc.xaxis.set_minor_locator(ticker.MultipleLocator(10))
ax_sc.set_xlim(0, len(generations) + 5)
ax_sc.tick_params(axis='x', which='major', labelsize=13, rotation=45)
ax_sc.tick_params(axis='y', which='major', labelsize=14)
for t in ax_sc.get_xticklabels() + ax_sc.get_yticklabels():
    t.set_fontweight('bold')

ax_sc.grid(True, which='major', linestyle='--', alpha=0.6)
ax_sc.grid(True, which='minor', linestyle=':', alpha=0.3)
ax_sc.legend(fontsize=13, frameon=True, loc='lower right')

plt.tight_layout()
plt.savefig('eventsResults/grafico_score_vs_geracoes_ticks.png', dpi=300)
plt.close(fig_sc_ticks)
print("7/7 -> grafico_score_vs_geracoes_ticks.png atualizado.")

print("\nTodos os 7 gráficos foram regerados com sucesso a partir dos dados salvos!")

