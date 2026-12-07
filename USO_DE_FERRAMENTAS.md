# Declaração de Uso de Ferramentas e Recursos Externos

Este documento registra as bibliotecas, bases de dados externas e ferramentas de apoio utilizadas no desenvolvimento do sistema **Protótipo de Apoio à Análise de Risco de Evasão Acadêmica no Ingresso**.

---

## 1. Base de Dados Externa
* **Nome:** *Predict Students' Dropout and Academic Success* (ID 697)
* **Fornecedor:** UCI Machine Learning Repository (Realinho et al., 2022)
* **URL:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
* **Condições de Uso:** Dados públicos anonimizados disponibilizados sob licença Creative Commons Attribution 4.0 International (CC BY 4.0) para fins acadêmicos e de pesquisa.

---

## 2. Bibliotecas e Frameworks Utilizados
Todo o pipeline de preparação, treinamento, validação, geração de gráficos, persistência e interface web foi desenvolvido em **Python**, apoiado pelas seguintes bibliotecas de código aberto declaradas em `requirements.txt`:

* **Manipulação e Processamento de Dados:** `pandas`, `numpy`
* **Aprendizado de Máquina e Avaliação:** `scikit-learn` (versão `1.9.1` — `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `StratifiedKFold`, `train_test_split`, métricas de classificação e precisão-revocação) e `joblib` (serialização dos modelos)
* **Visualização Científica:** `matplotlib`, `seaborn`
* **Interface Web e Hospedagem:** `streamlit` (implantação pública em Streamlit Cloud)
* **Editoração do Relatório Técnico:** Overleaf / LaTeX (`pdfLaTeX`)

---

## 3. Uso de Ferramentas Generativas de IA
Ferramentas generativas de apoio (modelos de linguagem) foram utilizadas como suporte auxiliar durante o desenvolvimento nas seguintes tarefas:
- Refatoração de códigos longos e erros pontuais
- Revisão de escrita
- Revisão de tarefas exigidas pelo documento
  
