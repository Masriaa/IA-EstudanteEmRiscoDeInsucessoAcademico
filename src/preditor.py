import os
import joblib
import numpy as np
import pandas as pd

COLUNAS_INGRESSO = [
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
]

COLUNAS_CATEGORICAS = [
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
]

COLUNAS_NUMERICAS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
]

MODELOS_DISPONIVEIS = {
    "Regressão Logística": "models/regressao_logistica.joblib",
    "Árvore de Decisão": "models/arvore_decisao.joblib",
}


def carregar_modelo(nome_modelo: str):
    """Carrega o pipeline treinado a partir da pasta models/."""
    caminho = MODELOS_DISPONIVEIS.get(nome_modelo)
    if not caminho or not os.path.exists(caminho):
        raise FileNotFoundError(f"Modelo '{nome_modelo}' não encontrado em {caminho}.")
    return joblib.load(caminho)


def validar_e_preparar_entrada(df_entrada: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Valida colunas obrigatórias, identifica campos ausentes e alerta sobre
    categorias desconhecidas sem interromper o pipeline (que usa SimpleImputer e handle_unknown='ignore').
    """
    avisos = []
    faltantes = [c for c in COLUNAS_INGRESSO if c not in df_entrada.columns]
    if faltantes:
        raise ValueError(f"Colunas obrigatórias ausentes no arquivo: {', '.join(faltantes)}")

    df = df_entrada[COLUNAS_INGRESSO].copy()

    # Verificar valores ausentes (NaN ou string vazia)
    for col in COLUNAS_INGRESSO:
        df[col] = df[col].replace("", np.nan)
        qtd_nulos = int(df[col].isna().sum())
        if qtd_nulos > 0:
            avisos.append(
                f"Campo ausente em '{col}' ({qtd_nulos} registro(s)): será imputado automaticamente pela mediana/moda do treino."
            )

    # Garantir tipos numéricos nas colunas numéricas
    for col in COLUNAS_NUMERICAS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df, avisos


def verificar_categorias_desconhecidas(pipeline, df: pd.DataFrame) -> list[str]:
    """Verifica se algum valor categórico não foi visto no treinamento."""
    avisos = []
    try:
        prep = pipeline.named_steps.get("prep") or pipeline.named_steps.get("preprocessor")
        if prep is None:
            return avisos

        for nome_transf, transf, cols in prep.transformers_:
            if hasattr(transf, "named_steps") and "ohe" in transf.named_steps:
                ohe = transf.named_steps["ohe"]
            elif hasattr(transf, "categories_"):
                ohe = transf
            else:
                continue

            for idx, col in enumerate(cols):
                categorias_conhecidas = set(ohe.categories_[idx])
                valores_validos = df[col].dropna().unique()
                desconhecidos = [v for v in valores_validos if v not in categorias_conhecidas]
                if desconhecidos:
                    avisos.append(
                        f"Categoria desconhecida em '{col}': {desconhecidos} (ignorada com segurança pela codificação One-Hot)."
                    )
    except Exception:
        pass
    return avisos


def classificar_faixa_risco(prob: float) -> str:
    if prob < 0.35:
        return "Baixo"
    elif prob < 0.65:
        return "Moderado"
    return "Alto"


def extrair_fatores_associados(pipeline, linha_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Calcula os principais fatores associados à estimativa daquele estudante.
    Nota: representa associação estatística no modelo, não relação causal.
    """
    try:
        # Pega o pré-processador (todos os passos antes do classificador) e o classificador final
        prep = pipeline[:-1]
        clf = pipeline[-1]

        nomes_features = prep.get_feature_names_out()
        x_transf = prep.transform(linha_df)
        if hasattr(x_transf, "toarray"):
            x_transf = x_transf.toarray()[0]
        else:
            x_transf = np.asarray(x_transf)[0]

        # Limpa prefixos técnicos do scikit-learn (ex: 'num__', 'cat__')
        nomes_limpos = [n.split("__")[-1] for n in nomes_features]

        if hasattr(clf, "coef_"):
            contrib = x_transf * clf.coef_[0]
            df_f = pd.DataFrame({"Atributo": nomes_limpos, "Impacto_Associado": np.round(contrib, 4)})
            df_f = df_f[df_f["Impacto_Associado"].abs() > 1e-6].copy()
            df_f["Abs"] = df_f["Impacto_Associado"].abs()
            df_f = df_f.sort_values("Abs", ascending=False).head(top_n)
            df_f["Direção"] = df_f["Impacto_Associado"].apply(
                lambda v: "Aumenta risco associado" if v > 0 else "Reduz risco associado"
            )
            return df_f[["Atributo", "Impacto_Associado", "Direção"]]

        elif hasattr(clf, "feature_importances_"):
            df_f = pd.DataFrame({
                "Atributo": nomes_limpos,
                "Importância_Global": np.round(clf.feature_importances_, 4)
            })
            df_f = df_f.sort_values("Importância_Global", ascending=False).head(top_n)
            return df_f
    except Exception as e:
        return pd.DataFrame([{"Aviso": f"Não foi possível extrair detalhes: {e}"}])

    return pd.DataFrame()


def prever_estudantes(df_entrada: pd.DataFrame, nome_modelo: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Função única utilizada tanto para previsão individual quanto para lote,
    garantindo correspondência exata entre os dois modos.
    """
    modelo = carregar_modelo(nome_modelo)
    df_valido, avisos = validar_e_preparar_entrada(df_entrada)
    avisos.extend(verificar_categorias_desconhecidas(modelo, df_valido))

    probs = modelo.predict_proba(df_valido)[:, 1]
    preds = modelo.predict(df_valido)

    resultado = df_valido.copy()
    resultado["modelo"] = nome_modelo
    resultado["probabilidade_evasao"] = np.round(probs, 4)
    resultado["classe_prevista"] = ["Risco de Evasão (Dropout)" if p == 1 else "Conclusão Provável (Graduate)" for p in preds]
    resultado["nivel_risco"] = [classificar_faixa_risco(p) for p in probs]

    return resultado, avisos