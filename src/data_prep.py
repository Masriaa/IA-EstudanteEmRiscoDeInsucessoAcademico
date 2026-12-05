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

MAPA_CODIGOS = {
    "Course": {
        "33": "Biofuel Production Technologies",
        "171": "Animation and Multimedia Design",
        "8014": "Social Service (evening attendance)",
        "9003": "Agronomy",
        "9070": "Communication Design",
        "9085": "Veterinary Nursing",
        "9119": "Informatics Engineering",
        "9130": "Equinculture",
        "9147": "Management",
        "9238": "Social Service",
        "9254": "Tourism",
        "9500": "Nursing",
        "9556": "Oral Hygiene",
        "9670": "Advertising and Marketing Management",
        "9773": "Journalism and Communication",
        "9853": "Basic Education",
        "9991": "Management (evening attendance)",
    },
    "Application mode": {
        "1": "1st phase - general contingent",
        "2": "Ordinance No. 612/93",
        "5": "1st phase - special contingent (Azores Island)",
        "7": "Holders of other higher courses",
        "10": "Ordinance No. 854-B/99",
        "15": "International student (bachelor)",
        "16": "1st phase - special contingent (Madeira Island)",
        "17": "2nd phase - general contingent",
        "18": "3rd phase - general contingent",
        "26": "Ordinance No. 533-A/99, item b2 (Different Plan)",
        "27": "Ordinance No. 533-A/99, item b3 (Other Institution)",
        "39": "Over 23 years old",
        "42": "Transfer",
        "43": "Change of course",
        "44": "Technological specialization diploma holders",
        "51": "Change of institution/course",
        "53": "Short cycle diploma holders",
        "57": "Change of institution/course (International)",
    },
    "Previous qualification": {
        "1": "Secondary education",
        "2": "Higher education - bachelor's degree",
        "3": "Higher education - degree",
        "4": "Higher education - master's",
        "5": "Higher education - doctorate",
        "6": "Frequency of higher education",
        "9": "12th year of schooling - not completed",
        "10": "11th year of schooling - not completed",
        "12": "Other - 11th year of schooling",
        "14": "10th year of schooling",
        "15": "10th year of schooling - not completed",
        "19": "Basic education 3rd cycle (9th/10th/11th year) or equiv.",
        "38": "Basic education 2nd cycle (6th/7th/8th year) or equiv.",
        "39": "Technological specialization course",
        "40": "Higher education - degree (1st cycle)",
        "42": "Professional higher technical course",
        "43": "Higher education - master (2nd cycle)",
    },
    "Daytime/evening attendance": {
        "0": "Noturno (Evening)",
        "1": "Diurno (Daytime)",
    },
}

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