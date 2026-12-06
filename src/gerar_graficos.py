import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, average_precision_score
from data_prep import carregar_treino_teste

# 1. Garantir pasta para salvar as figuras
os.makedirs("results/figuras", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

# 2. Carregar os CSVs de resultados já existentes
df_rl = pd.read_csv("results/regressao_logistica.csv")
df_rl_cv = pd.read_csv("results/regressao_logistica_cv.csv")
df_rl_coef = pd.read_csv("results/regressao_logistica_coeficientes.csv")

df_dt = pd.read_csv("results/arvore_decisao.csv")
df_dt_cv = pd.read_csv("results/arvore_decisao_cv.csv")

# 3. Calcular baseline da Classe Majoritária (2209 Graduate / 3630 válidos após remover Enrolled)
acc_maj = round(2209 / 3630, 4)

df_maj = pd.DataFrame([{
    "modelo": "classe_majoritaria",
    "semente": 42,
    "n_teste": 726,
    "acuracia": acc_maj,
    "precisao_evasao": 0.0,
    "revocacao_evasao": 0.0,
    "f1_evasao": 0.0,
    "ap_pr": round(1421 / 3630, 4),
    "cv5_f1_evasao_media": 0.0,
    "hiperparametros": "{'strategy': 'most_frequent'}"
}])

# Salvar CSV da Classe Majoritária e Tabela Consolidada
df_maj.to_csv("results/classe_majoritaria.csv", index=False)
df_consolidado = pd.concat([df_maj, df_rl, df_dt], ignore_index=True)
df_consolidado.to_csv("results/comparacao_modelos.csv", index=False)

# --- GRÁFICO 1: Validação Cruzada (Pesos de Classe e Hiperparâmetros) ---
df_rl_cv["class_weight_str"] = df_rl_cv["class_weight"].fillna("Padrão (None)").astype(str)
df_dt_cv["class_weight_str"] = df_dt_cv["class_weight"].fillna("Padrão (None)").astype(str)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

sns.barplot(
    data=df_rl_cv, x="C", y="F1 (média)", hue="class_weight_str",
    ax=axes[0], palette="Set2"
)
axes[0].set_title("Regressão Logística (Validação Cruzada 5-Fold)")
axes[0].set_xlabel("Regularização (C)")
axes[0].set_ylabel("F1-Score Médio (Classe Evasão)")
axes[0].legend(title="Peso de Classe")
axes[0].set_ylim(0, 0.8)

df_dt_cv["max_depth_str"] = df_dt_cv["max_depth"].fillna("Ilimitada").astype(str)
sns.barplot(
    data=df_dt_cv, x="max_depth_str", y="F1 (média)", hue="class_weight_str",
    ax=axes[1], palette="Set2"
)
axes[1].set_title("Árvore de Decisão (Validação Cruzada 5-Fold)")
axes[1].set_xlabel("Profundidade Máxima (max_depth)")
axes[1].set_ylabel("")
axes[1].legend(title="Peso de Classe")

plt.tight_layout()
plt.savefig("results/figuras/01_validacao_cruzada_pesos.png", dpi=300)
plt.close()

# --- GRÁFICO 2: Comparação Final no Conjunto de Teste (20%) ---
comparacao = pd.DataFrame([
    {"Modelo": "Classe Majoritária", "Acurácia": acc_maj, "Precisão (Evasão)": 0.0, "Revocação (Evasão)": 0.0, "F1 (Evasão)": 0.0},
    {"Modelo": "Regressão Logística", "Acurácia": df_rl["acuracia"].iloc[0], "Precisão (Evasão)": df_rl["precisao_evasao"].iloc[0], "Revocação (Evasão)": df_rl["revocacao_evasao"].iloc[0], "F1 (Evasão)": df_rl["f1_evasao"].iloc[0]},
    {"Modelo": "Árvore de Decisão", "Acurácia": df_dt["acuracia"].iloc[0], "Precisão (Evasão)": df_dt["precisao_evasao"].iloc[0], "Revocação (Evasão)": df_dt["revocacao_evasao"].iloc[0], "F1 (Evasão)": df_dt["f1_evasao"].iloc[0]},
])

df_melt = comparacao.melt(id_vars="Modelo", var_name="Métrica", value_name="Valor")

plt.figure(figsize=(10, 5.5))
ax = sns.barplot(data=df_melt, x="Métrica", y="Valor", hue="Modelo", palette="viridis")
plt.title("Desempenho Comparativo no Conjunto de Teste (n = 726)")
plt.ylabel("Pontuação (0 a 1)")
plt.xlabel("")
plt.ylim(0, 0.85)
plt.legend(title="Abordagem")

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig("results/figuras/02_comparacao_modelos_teste.png", dpi=300)
plt.close()

print("Show, mana! Tabelas CSV e Gráficos 01 e 02 gerados com sucesso.")
print(df_consolidado[["modelo", "acuracia", "precisao_evasao", "revocacao_evasao", "f1_evasao", "ap_pr"]].to_string(index=False))

# --- GRÁFICO 3: Matrizes de Confusão e Curva Precisão-Revocação (Divisão oficial 80/20 do data_prep.py) ---
_, X_test, _, y_test = carregar_treino_teste()

modelo_rl = joblib.load("models/regressao_logistica.joblib")
modelo_dt = joblib.load("models/arvore_decisao.joblib")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Matriz de Confusão - Regressão Logística
ConfusionMatrixDisplay.from_estimator(
    modelo_rl, X_test, y_test,
    display_labels=["Graduate (0)", "Dropout (1)"],
    cmap="Blues", colorbar=False, ax=axes[0]
)
axes[0].set_title("Matriz de Confusão: Regressão Logística")
axes[0].grid(False)

# Matriz de Confusão - Árvore de Decisão
ConfusionMatrixDisplay.from_estimator(
    modelo_dt, X_test, y_test,
    display_labels=["Graduate (0)", "Dropout (1)"],
    cmap="Greens", colorbar=False, ax=axes[1]
)
axes[1].set_title("Matriz de Confusão: Árvore de Decisão")
axes[1].grid(False)

# Curva Precisão-Revocação (PR Curve)
for nome, modelo, cor in [
    ("Regressão Logística", modelo_rl, "#1f77b4"),
    ("Árvore de Decisão", modelo_dt, "#2ca02c")
]:
    probs = modelo.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    axes[2].plot(rec, prec, label=f"{nome} (AP = {ap:.2f})", color=cor, lw=2)

baseline_pr = y_test.mean()
axes[2].axhline(baseline_pr, linestyle="--", color="gray", label=f"Baseline Aleatório ({baseline_pr:.2f})")
axes[2].set_title("Curva Precisão-Revocação (Classe Evasão)")
axes[2].set_xlabel("Revocação (Recall)")
axes[2].set_ylabel("Precisão (Precision)")
axes[2].legend(loc="lower left", fontsize=8.5)

plt.tight_layout()
plt.savefig("results/figuras/03_matrizes_confusao_e_curva_pr.png", dpi=300)
plt.close()

# --- GRÁFICO 4: Top 12 Fatores Associados ao Risco (Regressão Logística) ---
col_feat = df_rl_coef.columns[0]
col_coef = df_rl_coef.columns[1]

df_top = df_rl_coef.copy()
df_top["abs_coef"] = df_top[col_coef].abs()
df_top = df_top.sort_values("abs_coef", ascending=False).head(12).sort_values(col_coef)

cores = ["#d95f02" if v > 0 else "#1b9e77" for v in df_top[col_coef]]

plt.figure(figsize=(10, 6))
plt.barh(df_top[col_feat].astype(str), df_top[col_coef], color=cores)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Top 12 Atributos Associados ao Risco de Evasão (Coeficientes Logísticos)")
plt.xlabel("Peso do Coeficiente (Positivo = Maior Risco Associado | Negativo = Menor Risco)")
plt.ylabel("Atributo / Categoria")
plt.tight_layout()
plt.savefig("results/figuras/04_fatores_associados_rl.png", dpi=300)
plt.close()

print("Todos os 4 gráficos e 2 tabelas foram gerados com sucesso! Já pode marcar o churrasco")