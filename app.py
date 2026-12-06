import sys
import os
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append("src")
from preditor import (
    MODELOS_DISPONIVEIS,
    COLUNAS_INGRESSO,
    carregar_modelo,
    prever_estudantes,
    extrair_fatores_associados,
)
from persistencia import salvar_execucao, carregar_historico, limpar_historico

st.set_page_config(
    page_title="Protótipo de Apoio - Risco de Insucesso Acadêmico",
    page_icon="🎓",
    layout="wide",
)

# Dicionários legíveis para os códigos principais da base UCI
MAPA_TURNO = {1: "1 - Diurno", 0: "0 - Noturno"}

MAPA_MODALIDADE = {
    1: "1 - 1ª fase (contingente geral)",
    17: "17 - 2ª fase (contingente geral)",
    18: "18 - 3ª fase (contingente geral)",
    39: "39 - Maiores de 23 anos",
    42: "42 - Transferência",
    43: "43 - Mudança de curso",
    7: "7 - Titulares de outros cursos superiores",
    44: "44 - Diploma de especialização tecnológica",
    51: "51 - Mudança de instituição/curso",
    53: "53 - Diploma de técnico superior profissional",
}

MAPA_CURSO = {
    33: "33 - Tecnologias de Produção de Biocombustíveis",
    171: "171 - Animação e Design Multimídia",
    8014: "8014 - Serviço Social (noturno)",
    9003: "9003 - Agronomia",
    9070: "9070 - Design de Comunicação",
    9085: "9085 - Enfermagem Veterinária",
    9119: "9119 - Engenharia Informática",
    9130: "9130 - Equinicultura",
    9147: "9147 - Gestão",
    9238: "9238 - Serviço Social",
    9254: "9254 - Turismo",
    9500: "9500 - Enfermagem",
    9556: "9556 - Higiene Oral",
    9670: "9670 - Gestão de Publicidade e Marketing",
    9773: "9773 - Jornalismo e Comunicação",
    9853: "9853 - Educação Básica",
    9991: "9991 - Gestão (noturno)",
}

MAPA_QUALIFICACAO = {
    1: "1 - Ensino secundário (12º ano ou equivalente)",
    2: "2 - Ensino superior (bacharelado)",
    3: "3 - Ensino superior (licenciatura)",
    4: "4 - Ensino superior (mestrado)",
    6: "6 - Frequência de ensino superior",
    9: "9 - 12º ano não concluído",
    19: "19 - Ensino básico 3º ciclo (9º/10º/11º ano)",
    38: "38 - Ensino básico 2º ciclo (6º/7º/8º ano)",
    39: "39 - Curso de especialização tecnológica",
    40: "40 - Ensino superior (1º ciclo)",
    42: "42 - Curso técnico superior profissional",
}

# Cabeçalho e Aviso Ético Obrigatório
st.title("🎓 Protótipo de Apoio à Análise de Risco de Evasão no Ingresso")
st.warning(
    "**Aviso Importante (Contexto e Limitações):** Este sistema é um protótipo acadêmico treinado com dados "
    "externos anonimizados de uma instituição de ensino superior de Portugal (base UCI ID 697). "
    "Os resultados indicam apenas **associações estatísticas** no momento do ingresso (não relações de causa e efeito) "
    "e **não substituem o acompanhamento pedagógico nem estão validados para decidir intervenções na UFC**."
)

# Barra lateral para seleção do modelo
st.sidebar.header("⚙️ Configuração do Modelo")
modelo_escolhido = st.sidebar.selectbox(
    "Selecione o modelo treinado:",
    list(MODELOS_DISPONIVEIS.keys()),
)
st.sidebar.info(
    "**Regressão Logística:** Melhor equilíbrio geral (F1 = 0,631 no teste).\n\n"
    "**Árvore de Decisão:** Maior sensibilidade/revocação (0,732 no teste)."
)

aba_ind, aba_lote, aba_hist = st.tabs([
    "👤 Avaliação Individual",
    "📂 Avaliação em Lote (CSV)",
    "🗄️ Histórico de Execuções",
])

# ==================== ABA 1: AVALIAÇÃO INDIVIDUAL ====================
with aba_ind:
    st.subheader("Simulação Individual no Momento do Ingresso")
    st.caption("Preencha os 8 atributos disponíveis no ingresso. Nenhuma informação pessoal identificável é solicitada.")

    with st.form("form_individual"):
        col1, col2 = st.columns(2)

        with col1:
            curso_label = st.selectbox("Curso", list(MAPA_CURSO.values()), index=11)
            turno_label = st.selectbox("Turno", list(MAPA_TURNO.values()), index=0)
            modalidade_label = st.selectbox("Modalidade de Candidatura", list(MAPA_MODALIDADE.values()), index=0)
            ordem_cand = st.number_input("Ordem de Candidatura (1 = 1ª opção)", min_value=0, max_value=9, value=1, step=1)

        with col2:
            qualif_label = st.selectbox("Qualificação Anterior", list(MAPA_QUALIFICACAO.values()), index=0)
            nota_qualif = st.number_input("Nota da Qualificação Anterior (0 a 200)", min_value=0.0, max_value=200.0, value=135.0, step=0.5)
            nota_admissao = st.number_input("Nota de Admissão (0 a 200)", min_value=0.0, max_value=200.0, value=130.0, step=0.5)
            idade = st.number_input("Idade no Ingresso (anos)", min_value=16, max_value=80, value=19, step=1)

        submetido = st.form_submit_button("🔍 Calcular Estimativa de Risco", use_container_width=True)

    if submetido:
        entrada = {
            "Application mode": int(modalidade_label.split(" - ")[0]),
            "Application order": int(ordem_cand),
            "Course": int(curso_label.split(" - ")[0]),
            "Daytime/evening attendance": int(turno_label.split(" - ")[0]),
            "Previous qualification": int(qualif_label.split(" - ")[0]),
            "Previous qualification (grade)": float(nota_qualif),
            "Admission grade": float(nota_admissao),
            "Age at enrollment": int(idade),
        }
        df_ind = pd.DataFrame([entrada])

        try:
            res_df, avisos = prever_estudantes(df_ind, modelo_escolhido)
            for av in avisos:
                st.info(av)

            row = res_df.iloc[0]
            prob_pct = row["probabilidade_evasao"] * 100

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilidade Estimada de Evasão", f"{prob_pct:.1f}%")
            m2.metric("Classificação Binária", row["classe_prevista"])
            m3.metric("Faixa de Atenção", row["nivel_risco"])

            # Salvar automaticamente no histórico
            registro_hist = {**entrada, **row.to_dict(), "tipo_consulta": "Individual"}
            salvar_execucao([registro_hist])

            st.markdown("#### 📊 Principais Fatores Associados (Não Causais)")
            st.caption("Estes atributos tiveram maior peso estatístico nesta estimativa específica, mas não representam causas determinísticas.")
            pipeline_atual = carregar_modelo(modelo_escolhido)
            df_fatores = extrair_fatores_associados(pipeline_atual, df_ind, top_n=5)
            if not df_fatores.empty:
                st.dataframe(df_fatores, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Erro ao processar a entrada: {e}")

# ==================== ABA 2: AVALIAÇÃO EM LOTE ====================
with aba_lote:
    st.subheader("Avaliação em Lote via Arquivo CSV")
    st.write("Envie um arquivo CSV contendo as 8 colunas de ingresso. O sistema aceita separador `,` ou `;` e trata valores ausentes ou categorias desconhecidas.")

    # Exemplo de CSV para download rápido
    df_exemplo = pd.DataFrame([
        {"Application mode": 1, "Application order": 1, "Course": 9500, "Daytime/evening attendance": 1, "Previous qualification": 1, "Previous qualification (grade)": 140.0, "Admission grade": 135.0, "Age at enrollment": 19},
        {"Application mode": 39, "Application order": 2, "Course": 9991, "Daytime/evening attendance": 0, "Previous qualification": 19, "Previous qualification (grade)": 110.0, "Admission grade": 105.0, "Age at enrollment": 34},
        {"Application mode": 999, "Application order": 1, "Course": 9119, "Daytime/evening attendance": 1, "Previous qualification": 1, "Previous qualification (grade)": np.nan, "Admission grade": 125.0, "Age at enrollment": 22},
    ])
    st.download_button(
        "📥 Baixar CSV de Exemplo (inclui teste de categoria desconhecida e campo ausente)",
        data=df_exemplo.to_csv(index=False).encode("utf-8"),
        file_name="exemplo_lote_ingresso.csv",
        mime="text/csv",
    )

    arquivo_csv = st.file_uploader("Selecione o arquivo CSV", type=["csv"])

    if arquivo_csv is not None:
        try:
            df_upload = pd.read_csv(arquivo_csv, sep=None, engine="python")
            st.write(f"Arquivo carregado com **{len(df_upload)}** registro(s).")

            if st.button("Executar Previsão em Lote!", use_container_width=True):
                res_lote, avisos_lote = prever_estudantes(df_upload, modelo_escolhido)

                for av in avisos_lote:
                    st.warning(av)

                st.dataframe(res_lote, use_container_width=True)

                # Salvar lote no histórico
                registros_lote = [
                    {**r, "tipo_consulta": "Lote"} for r in res_lote.to_dict(orient="records")
                ]
                salvar_execucao(registros_lote)
                st.success(f"{len(res_lote)} predição(ões) registrada(s) no histórico!")

                st.download_button(
                    "💾 Exportar Resultados do Lote (CSV)",
                    data=res_lote.to_csv(index=False).encode("utf-8"),
                    file_name="resultados_risco_lote.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Não foi possível processar o CSV enviado: {e}")

# ==================== ABA 3: HISTÓRICO PERSISTENTE ====================
with aba_hist:
    st.subheader("Histórico de Execuções Salvas")
    df_hist = carregar_historico()

    if df_hist.empty:
        st.info("Nenhuma execução registrada ainda. Faça uma avaliação individual ou em lote para popular o histórico.")
    else:
        st.write(f"Total de registros salvos: **{len(df_hist)}**")
        st.dataframe(df_hist, use_container_width=True)

        c1, c2 = st.columns([3, 1])
        with c1:
            st.download_button(
                "📥 Exportar Histórico Completo (CSV)",
                data=df_hist.to_csv(index=False).encode("utf-8"),
                file_name="historico_execucoes_completo.csv",
                mime="text/csv",
            )
        with c2:
            if st.button("🗑️ Limpar Histórico"):
                limpar_historico()
                st.rerun()