import os
from datetime import datetime
import pandas as pd

CAMINHO_HISTORICO = "results/historico_execucoes.csv"

COLUNAS_HISTORICO = [
    "data_hora",
    "tipo_consulta",
    "modelo",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "probabilidade_evasao",
    "classe_prevista",
    "nivel_risco",
]


def salvar_execucao(registros: list[dict], caminho: str = CAMINHO_HISTORICO) -> None:
    """
    Salva uma ou mais execuções (individual ou em lote) no histórico CSV.
    Cria o arquivo com cabeçalho caso ainda não exista.
    """
    if not registros:
        return

    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    linhas_formatadas = []
    for reg in registros:
        linha = {col: reg.get(col, "") for col in COLUNAS_HISTORICO}
        linha["data_hora"] = reg.get("data_hora", timestamp)
        linhas_formatadas.append(linha)

    df_novo = pd.DataFrame(linhas_formatadas, columns=COLUNAS_HISTORICO)

    if os.path.exists(caminho) and os.path.getsize(caminho) > 0:
        df_novo.to_csv(caminho, mode="a", header=False, index=False)
    else:
        df_novo.to_csv(caminho, mode="w", header=True, index=False)


def carregar_historico(caminho: str = CAMINHO_HISTORICO) -> pd.DataFrame:
    """
    Retorna o histórico salvo como DataFrame (mais recentes primeiro).
    Se o arquivo ainda não existir, retorna um DataFrame vazio com as colunas padrão.
    """
    if not os.path.exists(caminho) or os.path.getsize(caminho) == 0:
        return pd.DataFrame(columns=COLUNAS_HISTORICO)

    df = pd.read_csv(caminho)
    return df.iloc[::-1].reset_index(drop=True)


def limpar_historico(caminho: str = CAMINHO_HISTORICO) -> None:
    #Removendo o arquivo de histórico caso o usuário deseje reiniciar os registros. 
    if os.path.exists(caminho):
        os.remove(caminho)