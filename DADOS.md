# Documentação dos Dados (`DADOS.md`)

Este documento descreve a base externa utilizada no projeto da **Questão 8 – Estudante em risco de insucesso acadêmico**, bem como o recorte adotado, o tratamento aplicado, o dicionário de atributos e os passos para reprodução.

---

## 1. Identificação da Base Externa

| Campo | Informação |
|---|---|
| **Nome da base** | *Predict Students' Dropout and Academic Success* (UCI ID 697) |
| **Responsáveis / Autores** | Valentim Realinho, Jorge Machado, Luís Baptista e Mónica V. Martins (Instituto Politécnico de Portalegre, Portugal) |
| **URL oficial** | https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success |
| **Data de acesso** | 03/12/2026 (registro inicial de `data/data.csv` no repositório no commit `e259fd3a4f624cce37bde002990bd3b5fc10b4ba`) |
| **Condições de uso** | Licença *Creative Commons Attribution 4.0 International* (**CC BY 4.0**). Dados públicos anonimizados, sem identificadores pessoais, permitidos para uso acadêmico e de pesquisa mediante citação dos autores. |

---

## 2. Arquivos Utilizados e Verificação de Integridade

Os dados originais foram obtidos pelo portal do UCI Machine Learning Repository (opção *Download*, extração do arquivo CSV separado por `;`). O tratamento oficial é executado pelo script `src/data_prep.py`, que gera a base limpa utilizada pelo treinamento e pela interface.

| Arquivo | Descrição | Formato | Hash SHA-256 |
|---|---|---|---|
| `data/data.csv` | Base bruta original da UCI (37 colunas, 4.424 registros) | CSV (`;`, UTF-8) | `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae` |
| `data/dataset_clean.csv` | Base tratada com o recorte de ingresso e alvo binário (9 colunas, 3.630 registros) | CSV (`,`, UTF-8) | `c28d54dd15f23b445742a0aec33360943b907df81323a036316488d656e252b3` |

---

## 3. Recorte Populacional, Limpeza e Contagem de Registros

Cada linha da base original representa um único estudante anonimizado (não há coluna de identificador pessoal nem múltiplos registros por aluno; foram observadas **0 duplicatas exatas** e **0 valores ausentes** no arquivo bruto). Para formular um problema de classificação binária livre de ambiguidade e de vazamento de dados (*data leakage*), aplicaram-se as seguintes regras:

1. **Saneamento de cabeçalhos:** remoção de espaços/tabulações extras nos nomes das colunas (em especial a tabulação `\t` presente ao final de `"Daytime/evening attendance\t"` no CSV original).
2. **Exclusão de desfecho em aberto (`Enrolled`):** foram removidos **794 registros** com `Target = Enrolled`, pois esses estudantes ainda estavam matriculados no momento da coleta e não possuíam desfecho acadêmico concluído. As conclusões do protótipo restringem-se à população com desfecho definido (`Graduate` ou `Dropout`).
3. **Binarização do alvo (`Target`):** o desfecho foi codificado como `Dropout = 1` (classe positiva — evasão) e `Graduate = 0` (classe negativa — conclusão).
4. **Fixação do momento da previsão (ingresso):** selecionaram-se exclusivamente os **8 atributos** disponíveis no ato da matrícula definidos para a Questão 8. As outras 28 colunas da base original (desempenho no 1º e 2º semestres, situação de inadimplência/bolsa posterior, indicadores macroeconômicos e variáveis fora do escopo) foram descartadas para evitar vazamento de informação futura.
5. **Divisão oficial (`SEED = 42`):** os **3.630 registros** válidos são divididos de forma estratificada em **80% para treino/validação (2.904 registros)** e **20% reservados para teste final (726 registros)**. Os imputadores (`SimpleImputer`), codificadores (`OneHotEncoder`) e padronizadores (`StandardScaler`) são ajustados apenas dentro das partições de treino.

| Etapa / Subconjunto | Registros | Colunas | `Graduate` (`0`) | `Dropout` (`1`) | `Enrolled` (removidos) |
|---|---:|---:|---:|---:|---:|
| **Antes do tratamento** (`data/data.csv`) | 4.424 | 37 | 2.209 (49,93%) | 1.421 (32,12%) | 794 (17,95%) |
| **Depois do tratamento** (`data/dataset_clean.csv`) | 3.630 | 9 | 2.209 (60,85%) | 1.421 (39,15%) | 0 (excluídos) |
| Treino / Validação Cruzada (80%) | 2.904 | 8 + alvo | 1.767 (60,85%) | 1.137 (39,15%) | — |
| Teste Final Reservado (20%) | 726 | 8 + alvo | 442 (60,88%) | 284 (39,12%) | — |

---

## 4. Dicionário de Atributos

Os códigos numéricos das variáveis categóricas são tratados explicitamente como categorias nominais (`OneHotEncoder(handle_unknown="ignore")`), e nunca como grandezas contínuas.

### 4.1 Variáveis Utilizadas (8 atributos de ingresso + alvo)

| Atributo (nome na base) | Descrição | Tipo / Tratamento no Pipeline | Valores / Faixa Observada (`dataset_clean.csv`) |
|---|---|---|---|
| `Application mode` | Modalidade de candidatura / via de acesso ao ensino superior | Categórica nominal (código inteiro) — imputação por moda + *One-Hot* | 18 códigos distintos (`1` a `57`) |
| `Application order` | Ordem de preferência do curso na candidatura (`0` = 1ª opção) | Numérica discreta — imputação por mediana + padronização *z-score* | `0` a `6` (escala nominal da base: `0` a `9`) |
| `Course` | Curso de graduação em que o estudante se matriculou | Categórica nominal (código inteiro) — imputação por moda + *One-Hot* | 17 códigos distintos (`33` a `9991`) |
| `Daytime/evening attendance` | Turno de frequência às aulas (`1` = diurno, `0` = noturno) | Categórica binária — imputação por moda + *One-Hot* | `{0, 1}` |
| `Previous qualification` | Nível de qualificação acadêmica prévia ao ingresso | Categórica nominal (código inteiro) — imputação por moda + *One-Hot* | 17 códigos distintos (`1` a `43`) |
| `Previous qualification (grade)` | Nota obtida na qualificação escolar anterior | Numérica contínua — imputação por mediana + padronização *z-score* | `95,0` a `190,0` (escala de `0` a `200`) |
| `Admission grade` | Nota de admissão calculada para ingresso no curso | Numérica contínua — imputação por mediana + padronização *z-score* | `95,0` a `190,0` (escala de `0` a `200`) |
| `Age at enrollment` | Idade do estudante no momento da matrícula (anos completos) | Numérica discreta — imputação por mediana + padronização *z-score* | `17` a `70` anos |
| `Target` | Desfecho acadêmico binário (variável alvo) | Binária (`0` / `1`) | `0` (`Graduate`), `1` (`Dropout`) |

### 4.2 Dicionário de Códigos das Variáveis Categóricas

Mapeamento utilizado na preparação (`MAPA_CODIGOS` em `src/data_prep.py`) e na interface (`app.py`), conforme documentação oficial da UCI:

**`Daytime/evening attendance` (Turno):**
`0` = Noturno (*Evening*) | `1` = Diurno (*Daytime*)

**`Course` (Curso — 17 códigos):**

| Código | Descrição (UCI) | Código | Descrição (UCI) |
|---:|---|---:|---|
| `33` | Biofuel Production Technologies | `9238` | Social Service |
| `171` | Animation and Multimedia Design | `9254` | Tourism |
| `8014` | Social Service (evening attendance) | `9500` | Nursing |
| `9003` | Agronomy | `9556` | Oral Hygiene |
| `9070` | Communication Design | `9670` | Advertising and Marketing Management |
| `9085` | Veterinary Nursing | `9773` | Journalism and Communication |
| `9119` | Informatics Engineering | `9853` | Basic Education |
| `9130` | Equinculture | `9991` | Management (evening attendance) |
| `9147` | Management | | |

**`Application mode` (Modalidade de candidatura — 18 códigos):**

| Código | Descrição (UCI) | Código | Descrição (UCI) |
|---:|---|---:|---|
| `1` | 1st phase - general contingent | `26` | Ordinance No. 533-A/99, item b2 (Different Plan) |
| `2` | Ordinance No. 612/93 | `27` | Ordinance No. 533-A/99, item b3 (Other Institution) |
| `5` | 1st phase - special contingent (Azores Island) | `39` | Over 23 years old |
| `7` | Holders of other higher courses | `42` | Transfer |
| `10` | Ordinance No. 854-B/99 | `43` | Change of course |
| `15` | International student (bachelor) | `44` | Technological specialization diploma holders |
| `16` | 1st phase - special contingent (Madeira Island) | `51` | Change of institution/course |
| `17` | 2nd phase - general contingent | `53` | Short cycle diploma holders |
| `18` | 3rd phase - general contingent | `57` | Change of institution/course (International) |

**`Previous qualification` (Qualificação anterior — 17 códigos):**

| Código | Descrição (UCI) | Código | Descrição (UCI) |
|---:|---|---:|---|
| `1` | Secondary education | `14` | 10th year of schooling |
| `2` | Higher education - bachelor's degree | `15` | 10th year of schooling - not completed |
| `3` | Higher education - degree | `19` | Basic education 3rd cycle (9th/10th/11th year) or equiv. |
| `4` | Higher education - master's | `38` | Basic education 2nd cycle (6th/7th/8th year) or equiv. |
| `5` | Higher education - doctorate | `39` | Technological specialization course |
| `6` | Frequency of higher education | `40` | Higher education - degree (1st cycle) |
| `9` | 12th year of schooling - not completed | `42` | Professional higher technical course |
| `10` | 11th year of schooling - not completed | `43` | Higher education - master (2nd cycle) |
| `12` | Other - 11th year of schooling | | |

---

## 5. Procedimento de Reprodução do Recorte

1. **Obtenção dos dados brutos:** acessar a página oficial da base na UCI, clicar em *Download*, extrair o arquivo `data.csv` e posicioná-lo em `data/data.csv` (já incluído no repositório com o hash SHA-256 registrado na Seção 2).
2. **Instalação das dependências:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Execução do script de preparação:** na raiz do repositório, executar:
   ```bash
   python src/data_prep.py
   ```
   O script lê `data/data.csv`, limpa o cabeçalho, remove os 794 registros `Enrolled`, converte `Target` (`Graduate = 0`, `Dropout = 1`), filtra as 8 colunas de ingresso, salva `data/dataset_clean.csv` e aplica a divisão estratificada oficial 80/20 com `SEED = 42`.

---

## Referência da Base

REALINHO, Valentim; MACHADO, Jorge; BAPTISTA, Luís; MARTINS, Mónica V. *Predicting Student Dropout and Academic Success*. **Data**, v. 7, n. 11, 146, 2022. Disponível em: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success. Acesso em: 03 dez. 2026.
