# IA - Estudante Em Risco De Insucesso Academico

Repositório destinado ao trabalho final da disciplina de Inteligência Artificial 2026.2

---

## Integrantes da Equipe

* **Everton Ribeiro Rodrigues do Nascimento** (567457)
* **Francisca Maria Rodrigues Andrade** (564538)
* **Francisco William de Sousa Peres** (565167)
* **Gabriel Silva Nascimento** (571484)
* **Maria Fernanda Vasconcelos Nunes** (554599)
---

[Clique aqui para acessar a nossa interface](https://sucessacademico.streamlit.app/)

### Escopo e aviso de uso responsável: 
o sistema desenvolvido consiste estritamente em um protótipo acadêmico de apoio à análise de risco, treinado sobre uma base externa e anonimizada de outra realidade institucional (ensino superior em Portugal). Seus resultados expressam apenas associações estatísticas calculadas no momento do ingresso; não estabelecem relações de causa e efeito, não substituem o acompanhamento pedagógico humano e não estão validados para tomar decisões automatizadas ou definir intervenções na Universidade Federal do Ceará (UFC).

## Problema e Público-Alvo

* **Problema:** Estimar precocemente, no momento do ingresso na graduação, o risco de evasão acadêmica (`Dropout = 1` vs. `Graduate = 0`) utilizando exclusivamente 8 atributos disponíveis na matrícula, evitando vazamento de dados (*data leakage*) de semestres posteriores.
* **Público-Alvo:** Gestores educacionais, coordenações de curso e equipes de apoio psicopedagógico que buscam identificar perfis vulneráveis no início da trajetória acadêmica para ofertar ações preventivas de acolhimento e tutoria.

## Técnicas de IA e Arquitetura

* **Pré-processamento (`Pipeline` + `ColumnTransformer`):** Imputação pela moda e `OneHotEncoder(handle_unknown="ignore")` para as 4 variáveis categóricas; imputação pela mediana e padronização z-score (`StandardScaler`) para as 4 variáveis numéricas — ajustados estritamente nas divisões de treino.
* **Modelos Comparados (`SEED = 42`, divisão estratificada 80/20 e validação cruzada 5-fold):**
  * **Classe Majoritária (*Baseline*):** `DummyClassifier(strategy="most_frequent")` (Acurácia = `0,6085`, F1 Evasão = `0,0000`).
  * **Regressão Logística ($C = 0.1$, `class_weight="balanced"`):** Melhor equilíbrio geral no teste (Acurácia = `0,6928`, Precisão = `0,5950`, Revocação = `0,6725`, **F1 = `0,6314`**, AP = `0,6744`).
  * **Árvore de Decisão (`max_depth = 5`, `class_weight="balanced"`):** Maior sensibilidade de detecção no teste (Acurácia = `0,6281`, Precisão = `0,5174`, **Revocação = `0,7324`**, F1 = `0,6064`, AP = `0,5908`).

### Estrutura do Repositório
```text
├── app.py                  # Interface web interativa (Streamlit)
├── data/                   # Dados externos e base limpa preparada
├── models/                 # Modelos treinados e congelados (.joblib)
├── results/                # Tabelas comparativas (.csv), histórico e figuras (.png)
├── src/
│   ├── data_prep.py        # Limpeza, filtro de Enrolled e split estratificado
│   ├── gerar_graficos.py   # Geração reprodutível das tabelas e figuras do relatório
│   ├── persistencia.py     # Registro e exportação do histórico de execuções
│   └── preditor.py         # Núcleo de inferência, validação e fatores associados
├── relatorio.pdf           # Relatório técnico completo (8 páginas)
└── requirements.txt        # Dependências do projeto
```

## Fonte dos Dados

* **Base Utilizada:** *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository, ID 697).
* **URL Oficial:** [https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
* **Recorte Aplicado:** Dos **4.424 registros** originais, foram excluídos **794 registros** com status `Enrolled` (desfecho ainda em aberto), restando **3.630 registros válidos** (`2.209 Graduate` e `1.421 Dropout`) e **8 atributos de ingresso**. Detalhes completos em `dataset_for_lr.md`.

---
## Requisitos e Instalação

* **Requisitos:** Python 3.10+ e `pip`.
* **Bibliotecas principais:** `scikit-learn==1.9.1`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib` e `streamlit`.

### Passo a passo para rodar localmente

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/Masriaa/IA-EstudanteEmRiscoDeInsucessoAcademico.git
   cd IA-EstudanteEmRiscoDeInsucessoAcademico
   ```

2. **Crie e ative um ambiente virtual (opcional, mas recomendado):**
   ```bash
   python -m venv .venv
   # No Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # No Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

---
## Como Executar a Interface e Reproduzir os Resultados

### Iniciar a Interface Web (Streamlit)
Execute o comando abaixo na raiz do projeto:
```bash
streamlit run app.py
```
A interface abrirá em `http://localhost:8501` permitindo:
* **Avaliação Individual:** seleção de modelo, formulário com rótulos legíveis e exibição dos fatores associados (não causais).
* **Avaliação em Lote (CSV):** upload de arquivo CSV (com botão para baixar exemplo pronto que testa categoria desconhecida e campo ausente).
* **Histórico Persistente:** consulta e exportação das execuções gravadas em `results/historico_execucoes.csv`.

### Reproduzir Preparação, Tabelas e Gráficos
Caso deseje regenerar a base limpa ou as tabelas e figuras da pasta `results/`:
```bash
python src/data_prep.py
python src/gerar_graficos.py
```

---

## Verificações e Casos de Teste

Para validar a robustez do sistema antes da entrega, foram executados testes cobrindo os cenários principais, entradas inválidas e casos-limite:

| Cenário de Teste | Entrada Fornecida | Comportamento e Saída Esperada |
| :--- | :--- | :--- |
| **Caso Principal (Consistência Individual vs. Lote)** | Perfil completo (`Course = 9500`, `Admission grade = 135.0`, `Age = 19`) submetido tanto pelo formulário individual quanto via CSV em lote | Ambos utilizam `prever_estudantes()` e retornam exatamente a mesma estimativa: **15,48%** de probabilidade de evasão (`Graduate`, faixa **Baixo**). |
| **Entrada Inválida (Categoria Desconhecida)** | Registro em lote com código inédito (`Application mode = 999`) | O `OneHotEncoder(handle_unknown="ignore")` mapeia a categoria desconhecida para vetor nulo sem interromper a execução e gera estimativa válida (**21,34%**). |
| **Caso-Limite (Campo Ausente / `NaN`)** | Registro com nota anterior ausente (`Previous qualification (grade) = NaN`) | A interface exibe alerta informativo e o `SimpleImputer(strategy="median")` preenche o campo com a mediana aprendida no treino. |
| **Persistência e Exportação** | Consultas realizadas nas abas Individual e Lote | Entradas, modelos selecionados, data/hora e probabilidades são gravados em `results/historico_execucoes.csv` com opção de download. |
