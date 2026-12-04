from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Protocolo experimental oficial da equipe
SEED = 42
TEST_SIZE = 0.20

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_DADOS_BRUTOS = RAIZ_PROJETO / "data" / "data.csv"
CAMINHO_DADOS_LIMPOS = RAIZ_PROJETO / "data" / "dataset_clean.csv"

# 8 atributos disponíveis exclusivamente no ingresso (Questão 8)
COLUNAS_NUMERICAS = [
    "Application order",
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

COLUNAS_INGRESSO = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS
COLUNA_ALVO = "Target"


def gerar_base_limpa(caminho_bruto: Path | str = CAMINHO_DADOS_BRUTOS):
    """Executa Q1-Q3: limpa cabeçalhos, remove Enrolled, binariza Target e filtra 8 colunas."""
    df_raw = pd.read_csv(caminho_bruto, sep=";")
    df_raw.columns = [col.strip() for col in df_raw.columns]

    resumo = {
        "total_original": len(df_raw),
        "duplicatas_base_completa": int(df_raw.duplicated().sum()),
        "removidos_enrolled": int((df_raw[COLUNA_ALVO] == "Enrolled").sum()),
    }

    df = df_raw[df_raw[COLUNA_ALVO] != "Enrolled"].copy()
    df[COLUNA_ALVO] = df[COLUNA_ALVO].map({"Graduate": 0, "Dropout": 1}).astype(int)

    df_limpo = df[COLUNAS_INGRESSO + [COLUNA_ALVO]].reset_index(drop=True)

    resumo["total_final"] = len(df_limpo)
    resumo["graduate_0"] = int((df_limpo[COLUNA_ALVO] == 0).sum())
    resumo["dropout_1"] = int((df_limpo[COLUNA_ALVO] == 1).sum())

    return df_limpo, resumo


def carregar_treino_teste(
    caminho_limpo: Path | str = CAMINHO_DADOS_LIMPOS,
    test_size: float = TEST_SIZE,
    random_state: int = SEED,
):
    """Carrega dataset_clean.csv e aplica a divisão oficial 80/20 estratificada."""
    df_limpo = pd.read_csv(caminho_limpo)
    X = df_limpo[COLUNAS_INGRESSO]
    y = df_limpo[COLUNA_ALVO]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


if __name__ == "__main__":
    df_limpo, resumo = gerar_base_limpa()
    df_limpo.to_csv(CAMINHO_DADOS_LIMPOS, index=False)

    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print("=== Resumo da Limpeza (Q1-Q3) ===")
    for chave, valor in resumo.items():
        print(f"- {chave}: {valor}")

    print(f"\nBase salva em: {CAMINHO_DADOS_LIMPOS}")
    print(f"Colunas ({len(df_limpo.columns)}): {list(df_limpo.columns)}")
    print(f"Treino/Validação (80%): {X_train.shape} | Taxa de Dropout: {y_train.mean():.2%}")
    print(f"Teste final (20%):      {X_test.shape} | Taxa de Dropout: {y_test.mean():.2%}")