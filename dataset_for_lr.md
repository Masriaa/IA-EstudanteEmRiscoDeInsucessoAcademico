# Preparação do `dataset_for_lr.csv`

Este documento descreve o processamento aplicado ao dataset original (`data.csv`) para gerar `dataset_for_lr.csv`, utilizado na regressão logística.

O dataset original possui 4.424 linhas e 37 colunas. Após a remoção dos registros com `Target = 'Enrolled'`, restaram 3.630 linhas. O arquivo final possui 58 colunas e nenhum valor nulo. O alvo ficou binário: `Graduate = 0` (2.209 registros) e `Dropout = 1` (1.421 registros).

As queries abaixo assumem que o dataset original está carregado na tabela `data`. Elas reproduzem, em sequência, o processamento observado no arquivo final.

| Etapa | O que foi feito | Por quê | Query |
|---|---|---|---|
| 1. Seleção das colunas base | Mantidas as colunas de inscrição e o alvo; removidas 28 colunas não utilizadas; `Daytime/evening attendance` foi renomeada sem a tabulação do cabeçalho original; `Application order` foi mantida como variável ordinal. | Reduzir dimensionalidade e ruído, manter informações disponíveis no momento da inscrição e evitar vazamento de dados das unidades curriculares. | `Q1` |
| 2. Remoção de `Enrolled` | Removidas 794 linhas em que `Target = 'Enrolled'`. | Criar um problema de classificação binária entre evasão (`Dropout`) e conclusão (`Graduate`), descartando a classe intermediária. | `Q2` |
| 3. Binarização do alvo | `Target` passou de texto para `Graduate = 0` e `Dropout = 1`. | A regressão logística requer um alvo numérico binário. | `Q3` |
| 4. One-hot encoding de `Course` | Criadas 17 colunas indicadoras, uma para cada curso. | `Course` é uma variável nominal; códigos numéricos não representam ordem ou distância entre cursos. | `Q4` |
| 5. One-hot encoding de `Application mode` | Criadas 18 colunas indicadoras, uma para cada forma de ingresso. | `Application mode` também é nominal e não deve ser tratada como uma única variável numérica ordenada. | `Q5` |
| 6. One-hot encoding de `Previous qualification` | Criadas 17 colunas indicadoras, uma para cada qualificação anterior. | A qualificação anterior é categórica nominal; o one-hot evita impor uma ordem inexistente entre os níveis. | `Q6` |
| 7. Padronização de `Age at enrollment` | A idade foi transformada em z-score com média 0 e desvio padrão 1. | Colocar a idade na mesma escala das demais variáveis, evitando que sua magnitude domine o ajuste da regressão logística. | `Q7` |

## Queries

### Q1

```sql
CREATE TABLE base_selecionada AS
SELECT
  "Application order",
  "Daytime/evening attendance	" AS "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  "Age at enrollment",
  "Target",
  "Course",
  "Application mode",
  "Previous qualification"
FROM data;
```

O identificador `"Daytime/evening attendance	"` contém a tabulação presente no cabeçalho original antes da aspa de fechamento.

### Q2

```sql
CREATE TABLE base_sem_enrolled AS
SELECT *
FROM base_selecionada
WHERE "Target" <> 'Enrolled';
```

### Q3

```sql
CREATE TABLE base_target_binario AS
SELECT
  "Application order",
  "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  "Age at enrollment",
  CASE "Target"
    WHEN 'Graduate' THEN 0
    WHEN 'Dropout' THEN 1
  END AS "Target",
  "Course",
  "Application mode",
  "Previous qualification"
FROM base_sem_enrolled;
```

### Q4

```sql
CREATE TABLE base_course AS
SELECT
  "Application order",
  "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  "Age at enrollment",
  "Target",
  CASE WHEN "Course" = 33   THEN 1 ELSE 0 END AS "Course (Biofuel Production Technologies)",
  CASE WHEN "Course" = 171  THEN 1 ELSE 0 END AS "Course (Animation and Multimedia Design)",
  CASE WHEN "Course" = 8014 THEN 1 ELSE 0 END AS "Course (Social Service (evening attendance))",
  CASE WHEN "Course" = 9003 THEN 1 ELSE 0 END AS "Course (Agronomy)",
  CASE WHEN "Course" = 9070 THEN 1 ELSE 0 END AS "Course (Communication Design)",
  CASE WHEN "Course" = 9085 THEN 1 ELSE 0 END AS "Course (Veterinary Nursing)",
  CASE WHEN "Course" = 9119 THEN 1 ELSE 0 END AS "Course (Informatics Engineering)",
  CASE WHEN "Course" = 9130 THEN 1 ELSE 0 END AS "Course (Equinculture)",
  CASE WHEN "Course" = 9147 THEN 1 ELSE 0 END AS "Course (Management)",
  CASE WHEN "Course" = 9238 THEN 1 ELSE 0 END AS "Course (Social Service)",
  CASE WHEN "Course" = 9254 THEN 1 ELSE 0 END AS "Course (Tourism)",
  CASE WHEN "Course" = 9500 THEN 1 ELSE 0 END AS "Course (Nursing)",
  CASE WHEN "Course" = 9556 THEN 1 ELSE 0 END AS "Course (Oral Hygiene)",
  CASE WHEN "Course" = 9670 THEN 1 ELSE 0 END AS "Course (Advertising and Marketing Management)",
  CASE WHEN "Course" = 9773 THEN 1 ELSE 0 END AS "Course (Journalism and Communication)",
  CASE WHEN "Course" = 9853 THEN 1 ELSE 0 END AS "Course (Basic Education)",
  CASE WHEN "Course" = 9991 THEN 1 ELSE 0 END AS "Course (Management (evening attendance))",
  "Application mode",
  "Previous qualification"
FROM base_target_binario;
```

### Q5

```sql
CREATE TABLE base_application AS
SELECT
  "Application order",
  "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  "Age at enrollment",
  "Target",
  "Course (Biofuel Production Technologies)",
  "Course (Animation and Multimedia Design)",
  "Course (Social Service (evening attendance))",
  "Course (Agronomy)",
  "Course (Communication Design)",
  "Course (Veterinary Nursing)",
  "Course (Informatics Engineering)",
  "Course (Equinculture)",
  "Course (Management)",
  "Course (Social Service)",
  "Course (Tourism)",
  "Course (Nursing)",
  "Course (Oral Hygiene)",
  "Course (Advertising and Marketing Management)",
  "Course (Journalism and Communication)",
  "Course (Basic Education)",
  "Course (Management (evening attendance))",
  CASE WHEN "Application mode" = 1  THEN 1 ELSE 0 END AS "Application mode (1st phase - general contingent)",
  CASE WHEN "Application mode" = 2  THEN 1 ELSE 0 END AS "Application mode (Ordinance No. 612/93)",
  CASE WHEN "Application mode" = 5  THEN 1 ELSE 0 END AS "Application mode (1st phase - special contingent (Azores Island))",
  CASE WHEN "Application mode" = 7  THEN 1 ELSE 0 END AS "Application mode (Holders of other higher courses)",
  CASE WHEN "Application mode" = 10 THEN 1 ELSE 0 END AS "Application mode (Ordinance No. 854-B/99)",
  CASE WHEN "Application mode" = 15 THEN 1 ELSE 0 END AS "Application mode (International student (bachelor))",
  CASE WHEN "Application mode" = 16 THEN 1 ELSE 0 END AS "Application mode (1st phase - special contingent (Madeira Island))",
  CASE WHEN "Application mode" = 17 THEN 1 ELSE 0 END AS "Application mode (2nd phase - general contingent)",
  CASE WHEN "Application mode" = 18 THEN 1 ELSE 0 END AS "Application mode (3rd phase - general contingent)",
  CASE WHEN "Application mode" = 26 THEN 1 ELSE 0 END AS "Application mode (Ordinance No. 533-A/99, item b2) (Different Plan))",
  CASE WHEN "Application mode" = 27 THEN 1 ELSE 0 END AS "Application mode (Ordinance No. 533-A/99, item b3 (Other Institution))",
  CASE WHEN "Application mode" = 39 THEN 1 ELSE 0 END AS "Application mode (Over 23 years old)",
  CASE WHEN "Application mode" = 42 THEN 1 ELSE 0 END AS "Application mode (Transfer)",
  CASE WHEN "Application mode" = 43 THEN 1 ELSE 0 END AS "Application mode (Change of course)",
  CASE WHEN "Application mode" = 44 THEN 1 ELSE 0 END AS "Application mode (Technological specialization diploma holders)",
  CASE WHEN "Application mode" = 51 THEN 1 ELSE 0 END AS "Application mode (Change of institution/course)",
  CASE WHEN "Application mode" = 53 THEN 1 ELSE 0 END AS "Application mode (Short cycle diploma holders)",
  CASE WHEN "Application mode" = 57 THEN 1 ELSE 0 END AS "Application mode (Change of institution/course (International))",
  "Previous qualification"
FROM base_course;
```

### Q6

```sql
CREATE TABLE base_prev_qualification AS
SELECT
  "Application order",
  "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  "Age at enrollment",
  "Target",
  "Course (Biofuel Production Technologies)",
  "Course (Animation and Multimedia Design)",
  "Course (Social Service (evening attendance))",
  "Course (Agronomy)",
  "Course (Communication Design)",
  "Course (Veterinary Nursing)",
  "Course (Informatics Engineering)",
  "Course (Equinculture)",
  "Course (Management)",
  "Course (Social Service)",
  "Course (Tourism)",
  "Course (Nursing)",
  "Course (Oral Hygiene)",
  "Course (Advertising and Marketing Management)",
  "Course (Journalism and Communication)",
  "Course (Basic Education)",
  "Course (Management (evening attendance))",
  "Application mode (1st phase - general contingent)",
  "Application mode (Ordinance No. 612/93)",
  "Application mode (1st phase - special contingent (Azores Island))",
  "Application mode (Holders of other higher courses)",
  "Application mode (Ordinance No. 854-B/99)",
  "Application mode (International student (bachelor))",
  "Application mode (1st phase - special contingent (Madeira Island))",
  "Application mode (2nd phase - general contingent)",
  "Application mode (3rd phase - general contingent)",
  "Application mode (Ordinance No. 533-A/99, item b2) (Different Plan))",
  "Application mode (Ordinance No. 533-A/99, item b3 (Other Institution))",
  "Application mode (Over 23 years old)",
  "Application mode (Transfer)",
  "Application mode (Change of course)",
  "Application mode (Technological specialization diploma holders)",
  "Application mode (Change of institution/course)",
  "Application mode (Short cycle diploma holders)",
  "Application mode (Change of institution/course (International))",
  CASE WHEN "Previous qualification" = 1  THEN 1 ELSE 0 END AS "Previous qualification (Secondary education)",
  CASE WHEN "Previous qualification" = 2  THEN 1 ELSE 0 END AS "Previous qualification (Higher education - bachelor's degree)",
  CASE WHEN "Previous qualification" = 3  THEN 1 ELSE 0 END AS "Previous qualification (Higher education - degree)",
  CASE WHEN "Previous qualification" = 4  THEN 1 ELSE 0 END AS "Previous qualification (Higher education - master's)",
  CASE WHEN "Previous qualification" = 5  THEN 1 ELSE 0 END AS "Previous qualification (Higher education - doctorate)",
  CASE WHEN "Previous qualification" = 6  THEN 1 ELSE 0 END AS "Previous qualification (Frequency of higher education)",
  CASE WHEN "Previous qualification" = 9  THEN 1 ELSE 0 END AS "Previous qualification (12th year of schooling - not completed)",
  CASE WHEN "Previous qualification" = 10 THEN 1 ELSE 0 END AS "Previous qualification (11th year of schooling - not completed)",
  CASE WHEN "Previous qualification" = 12 THEN 1 ELSE 0 END AS "Previous qualification (Other - 11th year of schooling)",
  CASE WHEN "Previous qualification" = 14 THEN 1 ELSE 0 END AS "Previous qualification (10th year of schooling)",
  CASE WHEN "Previous qualification" = 15 THEN 1 ELSE 0 END AS "Previous qualification (10th year of schooling - not completed)",
  CASE WHEN "Previous qualification" = 19 THEN 1 ELSE 0 END AS "Previous qualification (Basic education 3rd cycle (9th/10th/11th year) or equiv.)",
  CASE WHEN "Previous qualification" = 38 THEN 1 ELSE 0 END AS "Previous qualification (Basic education 2nd cycle (6th/7th/8th year) or equiv.)",
  CASE WHEN "Previous qualification" = 39 THEN 1 ELSE 0 END AS "Previous qualification (Technological specialization course)",
  CASE WHEN "Previous qualification" = 40 THEN 1 ELSE 0 END AS "Previous qualification (Higher education - degree (1st cycle))",
  CASE WHEN "Previous qualification" = 42 THEN 1 ELSE 0 END AS "Previous qualification (Professional higher technical course)",
  CASE WHEN "Previous qualification" = 43 THEN 1 ELSE 0 END AS "Previous qualification (Higher education - master (2nd cycle))"
FROM base_application;
```

### Q7

```sql
WITH stats AS (
  SELECT
    AVG("Age at enrollment") AS mu,
    SQRT(
      AVG("Age at enrollment" * "Age at enrollment")
      - AVG("Age at enrollment") * AVG("Age at enrollment")
    ) AS sigma
  FROM base_prev_qualification
)
SELECT
  "Application order",
  "Daytime/evening attendance",
  "Previous qualification (grade)",
  "Admission grade",
  ("Age at enrollment" - mu) / sigma AS "Age at enrollment",
  "Target",
  "Course (Biofuel Production Technologies)",
  "Course (Animation and Multimedia Design)",
  "Course (Social Service (evening attendance))",
  "Course (Agronomy)",
  "Course (Communication Design)",
  "Course (Veterinary Nursing)",
  "Course (Informatics Engineering)",
  "Course (Equinculture)",
  "Course (Management)",
  "Course (Social Service)",
  "Course (Tourism)",
  "Course (Nursing)",
  "Course (Oral Hygiene)",
  "Course (Advertising and Marketing Management)",
  "Course (Journalism and Communication)",
  "Course (Basic Education)",
  "Course (Management (evening attendance))",
  "Application mode (1st phase - general contingent)",
  "Application mode (Ordinance No. 612/93)",
  "Application mode (1st phase - special contingent (Azores Island))",
  "Application mode (Holders of other higher courses)",
  "Application mode (Ordinance No. 854-B/99)",
  "Application mode (International student (bachelor))",
  "Application mode (1st phase - special contingent (Madeira Island))",
  "Application mode (2nd phase - general contingent)",
  "Application mode (3rd phase - general contingent)",
  "Application mode (Ordinance No. 533-A/99, item b2) (Different Plan))",
  "Application mode (Ordinance No. 533-A/99, item b3 (Other Institution))",
  "Application mode (Over 23 years old)",
  "Application mode (Transfer)",
  "Application mode (Change of course)",
  "Application mode (Technological specialization diploma holders)",
  "Application mode (Change of institution/course)",
  "Application mode (Short cycle diploma holders)",
  "Application mode (Change of institution/course (International))",
  "Previous qualification (Secondary education)",
  "Previous qualification (Higher education - bachelor's degree)",
  "Previous qualification (Higher education - degree)",
  "Previous qualification (Higher education - master's)",
  "Previous qualification (Higher education - doctorate)",
  "Previous qualification (Frequency of higher education)",
  "Previous qualification (12th year of schooling - not completed)",
  "Previous qualification (11th year of schooling - not completed)",
  "Previous qualification (Other - 11th year of schooling)",
  "Previous qualification (10th year of schooling)",
  "Previous qualification (10th year of schooling - not completed)",
  "Previous qualification (Basic education 3rd cycle (9th/10th/11th year) or equiv.)",
  "Previous qualification (Basic education 2nd cycle (6th/7th/8th year) or equiv.)",
  "Previous qualification (Technological specialization course)",
  "Previous qualification (Higher education - degree (1st cycle))",
  "Previous qualification (Professional higher technical course)",
  "Previous qualification (Higher education - master (2nd cycle))"
FROM base_prev_qualification
CROSS JOIN stats;
```

## Fórmulas

O z-score da idade foi calculado com a média e o desvio padrão populacional:

$$
z_i = \frac{x_i - \mu}{\sigma}, \qquad
\mu = \frac{1}{n}\sum_{i=1}^{n}x_i, \qquad
\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2}
$$

Nessa fórmula, `x_i` é a idade do estudante `i`, `μ` é a média das idades após a remoção de `Enrolled`, `σ` é o desvio padrão populacional e `z_i` é a idade padronizada. Neste dataset, `μ ≈ 23,46` e `σ ≈ 7,83`.

O one-hot encoding pode ser representado por:

$$
d_{i,k} =
\begin{cases}
1, & \text{se } c_i = k \\
0, & \text{caso contrário}
\end{cases}
$$

Aqui, `c_i` é a categoria original do estudante `i` e `d_{i,k}` indica se ele pertence à categoria `k`. Assim, cada grupo de colunas one-hot soma 1 em todas as linhas.
