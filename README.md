# Pipeline Preditivo de Churn — E-commerce_PROJETO FINAL SCTEC MODULO 1

Este projeto busca prever com antecedência quais clientes estão
prestes a abandonar a plataforma (`Churn = 1`), para poder verificar se é vantajoso oferecer cupons de desconto preventivos e reter esses clientes. Apresento um pipeline preditivo completo (EDA → limpeza → feature engineering → balanceamento → modelagem → veredito de negócio) para prever cancelamento de clientes em um aplicativo de
e-commerce, usando KNN e Árvore de Decisão.

## 1. Problema de negócio

Responderemos o seguinte problema central através do banco de dados utilizado:

> **O que custa mais caro para o negócio: dar um cupom para quem já ia
> continuar comprando (Falso Positivo), ou perder um cliente em definitivo sem
> tentar retê-lo (Falso Negativo)?**

## 2. Dataset e dicionário de dados

Dataset: **E Commerce Dataset.xlsx - E Comm.csv**, contém 5.630 linhas × 20 colunas. Esqueleto do Dataset:

| Coluna | Tipo | Descrição |
|---|---|---|
| `CustomerID` | int | Identificador único do cliente |
| `Churn` | int (0/1) | Variável-alvo: 1 = cliente cancelou/vai cancelar, 0 = cliente ativo |
| `Tenure` | float | Tempo (em meses) de relacionamento do cliente com a empresa |
| `PreferredLoginDevice` | categórica | Dispositivo mais usado para login (Phone, Computer) |
| `CityTier` | int (1–3) | Nível/categoria da cidade onde o cliente mora |
| `WarehouseToHome` | float | Distância entre o armazém e a casa do cliente |
| `PreferredPaymentMode` | categórica | Forma de pagamento preferida (Cartão, UPI, E-wallet, etc.) |
| `Gender` | categórica | Gênero do cliente |
| `HourSpendOnApp` | float | Horas gastas no app/site por mês |
| `NumberOfDeviceRegistered` | int | Número de dispositivos registrados pelo cliente |
| `PreferedOrderCat` | categórica | Categoria de produto mais comprada no último mês |
| `SatisfactionScore` | int (1–5) | Nota de satisfação do cliente com o serviço |
| `MaritalStatus` | categórica | Estado civil do cliente |
| `NumberOfAddress` | int | Número de endereços cadastrados |
| `Complain` | int (0/1) | Se houve reclamação registrada no último mês |
| `OrderAmountHikeFromlastYear` | float | % de aumento do valor de pedidos em relação ao ano anterior |
| `CouponUsed` | float | Total de cupons usados no último mês |
| `OrderCount` | float | Total de pedidos feitos no último mês |
| `DaySinceLastOrder` | float | Dias desde o último pedido |
| `CashbackAmount` | float | Valor médio de cashback recebido no último mês |
| `cashback_por_pedido` *(criada na Fase 3)* | float | `CashbackAmount / OrderCount` — cashback médio recebido por pedido |
| `OrderCount_Tenure` *(criada na Fase 3, também chamada de "Frequência Relativa")* | float | `OrderCount / Tenure` — pedidos por mês de casa. Normaliza o volume de pedidos pelo tempo de relacionamento para "quebrar o viés temporal" entre `OrderCount` e `DaySinceLastOrder`: separa clientes que só seguem seu ciclo natural de compra (baixa frequência) dos que eram frequentes e sumiram (candidatos reais a campanha de reativação). Outliers tratados via IQR (clipping) logo após o cálculo. |

## 3. Estrutura do repositório

```
.
├── churn_pipeline.py     # script único com todas as fases do projeto
├── README.md              # este arquivo
├── requirements.txt        # dependências do projeto
├── E_Commerce_Dataset_xlsx_-_E_Comm.csv   # dataset (adicionar manualmente)
└── outputs/                # gerado automaticamente ao rodar o script
    ├── *.png                             # todos os gráficos gerados (Fases 1, 1.5, 2, 5 e 6)
    └── dataset_preparado_com_features.csv  # dataset limpo + cashback_por_pedido + OrderCount_Tenure (Fase 3)
```

## 4. Instalação e execução

### 4.1 Pré-requisitos
- Python 3.9+
- O arquivo `E Commerce Dataset.xlsx - E Comm.csv` na mesma pasta do script
  (ou informe o caminho como argumento — ver abaixo).

### 4.2 Instalar as dependências

```bash
pip install -r requirements.txt
```

Conteúdo do `requirements.txt`:
```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
```

### 4.3 Rodar o pipeline

```bash
python churn_pipeline.py
```

Ou, se o CSV estiver em outro caminho:

```bash
python churn_pipeline.py "caminho/para/E Commerce Dataset.xlsx - E Comm.csv"
```

O script imprime no console os resultados de cada fase (1, 1.5, 2 a 6) e salva
todos os gráficos gerados dentro da pasta `outputs/`, além do dataset
enriquecido (`outputs/dataset_preparado_com_features.csv`).

## 5. As fases do pipeline

| Fase | O que faz |
|---|---|
| 1. EDA | Tamanho da base, tipos, `.describe()`, histograma, gráfico de barras do desbalanceamento, heatmap de correlação de Pearson |
| 1.5. Análise complementar | Roda após a Fase 3 (dados já limpos). Taxa de churn por Tenure/Recência, Dispositivo/Cidade/Gênero, Satisfação/Categoria de produto/Reclamação, ranking de categorias, CouponUsed x OrderCount, e o cruzamento `OrderCount_Tenure` x `DaySinceLastOrder` x Churn |
| 2. Limpeza | Remove duplicatas, normaliza categorias de texto duplicadas, imputa nulos (média ou mediana conforme assimetria/skew), trata outliers via IQR (clipping) |
| 3. Feature Engineering | Cria `cashback_por_pedido = CashbackAmount / OrderCount` e `OrderCount_Tenure = OrderCount / Tenure`, com tratamento prévio de nulos, proteção contra divisão por zero e exporta `outputs/dataset_preparado_com_features.csv` |
| 4. Split/Balanceamento/Escalonamento | One-Hot/Label Encoding, split estratificado 80/20, SMOTE apenas no treino, `StandardScaler` apenas para o KNN |
| 5. Modelagem | Testa KNN (K = 3, 5, 7, 9) e Árvore (max_depth = 3, 5, 7, ilimitada), compara treino x teste para diagnosticar overfitting |
| 6. Avaliação e negócio | Classification report e matriz de confusão dos dois melhores modelos, análise de custo de FP x FN e veredito final |

## 7. Resumo executivo

*(números conferidos a partir da execução real do `churn_pipeline.py` sobre os 5.630 clientes do dataset)*

- **Tamanho da base e desbalanceamento**: a base tem 5.630 clientes, com uma
  taxa de churn de 16,8% (≈ 946 clientes). Desbalanceamento severo confirmado,
  o que exige balanceamento (SMOTE) antes da modelagem.
- **Principais insights da EDA (heatmap de correlação):**
  - `CouponUsed` e `OrderCount` têm a correlação mais forte da base (**0,64**),
    pois quanto mais cupons o cliente usa, maior é o número de pedidos que ele
    faz — indício de que campanhas de cupom têm potencial real de aumentar
    vendas (embora nenhum dos dois, isoladamente, se correlacione com churn).
  - `OrderCount` e `DaySinceLastOrder` têm correlação moderada (**0,42**) —
    é justamente esse "viés temporal" que motivou a criação da coluna
    `OrderCount_Tenure` na Fase 3 (ver destaque abaixo).
  - `Tenure` e `CashbackAmount` têm correlação de **0,47**: quanto mais tempo
    de casa, maior tende a ser o cashback acumulado.
  - `Churn` e `Tenure` têm a correlação negativa mais forte (**-0,34**):
    quanto maior o tempo de casa, menor a chance de cancelar.
- **Achados da Fase 1.5 (análise complementar):**
  - **Tenure**: 0–3 meses = **41,9%** de churn; 13–24 meses = 6,5%; 25+ meses
    = 0%. Quase todo o churn está concentrado nos 3 primeiros meses — a ação
    de retenção deve mirar o cliente novo, não o antigo.
  - **Dispositivo de login**: quem usa Computer cancela mais (19,8%, n=1.634)
    do que quem usa Phone (15,6%, n=3.996) — diferença de ~4 p.p.
  - **Cidade (CityTier)**: tendência clara de aumento — Tier 1 = 14,5%,
    Tier 2 = 19,8% (n=242, amostra pequena), Tier 3 = 21,4%.
  - **Gênero**: diferença pequena — Female 15,5% vs. Male 17,7%.
  - **Satisfação, categoria de produto e reclamação**: quem reclamou cancela
    **31,7%** das vezes contra 10,9% de quem não reclamou (maior sinal
    isolado da base); contraintuitivamente, notas de satisfação mais altas
    também têm mais churn (nota 1 = 11,5%, nota 5 = 23,8%). Por categoria de
    produto, `Mobile Phone` puxa o churn para cima (27,4%) e `Grocery` para
    baixo (4,9%).
  - **Ranking de categorias de produto** (por volume de clientes): 1º Mobile
    Phone (2.080, 36,9%), 2º Laptop & Accessory (2.050, 36,4%), 3º Fashion
    (826, 14,7%), 4º Grocery (410, 7,3%), 5º Others (264, 4,7%).
  - **`OrderCount_Tenure` ("Frequência Relativa") — quebrando o viés
    temporal**: normalizar `OrderCount` pelo tempo de casa faz a correlação
    com Churn saltar de **-0,02** (OrderCount bruto, quase nula) para
    **+0,45** — um sinal de churn que estava escondido. Cruzando Frequência
    Relativa com `DaySinceLastOrder` (medianas como corte): clientes de
    **baixa frequência histórica e ausentes agora têm o MENOR churn (4,4%)**,
    confirmando que é apenas o ciclo natural deles; clientes de **alta
    frequência e ausentes agora (candidatos clássicos a reativação) têm churn
    moderado (19,6%)** — justifica campanha de cupom/e-mail, mas não é o
    grupo mais crítico; o grupo de **maior risco (44,2%) é "alta frequência +
    presente agora"**, porque a métrica é inflada para clientes de Tenure
    baixo — ou seja, esse grupo é dominado por clientes NOVOS, não por
    clientes "sumindo". Ver gráfico `outputs/12_frequencia_relativa_recencia_churn.png`.
- **Nulos e outliers:**
  Conforme resultado disponível na saída 2.3, nº total de valores nulos tratados:
  DaySinceLastOrder              307
  OrderAmountHikeFromlastYear    265
  Tenure                         264
  OrderCount                     258
  CouponUsed                     256
  HourSpendOnApp                 255
  WarehouseToHome                251
  foram imputados por mediana/média conforme a assimetria de cada coluna, seguem;
  Tenure: 4 outliers identificados e limitados ao intervalo [-15.00, 33.00]
  WarehouseToHome: 2 outliers identificados e limitados ao intervalo [-7.50, 36.50]
  OrderAmountHikeFromlastYear: 33 outliers identificados e limitados ao intervalo [5.50, 25.50]
  DaySinceLastOrder: 62 outliers identificados e limitados ao intervalo [-5.50, 14.50]
  CashbackAmount: 447 outliers identificados e limitados ao intervalo [71.00, 271.00]
  valores extremos foram limitados via IQR (clipping). `OrderCount_Tenure`
  (criada na Fase 3) recebe o mesmo tratamento de outliers logo após seu cálculo.
- **Combate ao overfitting:** o melhor K do KNN foi **K=7** (recall
  treino=0,987 | teste=0,858 | gap=0,130) e a melhor profundidade da Árvore
  foi **max_depth=Ilimitada** (recall treino=1,000 | teste=0,884 | gap=0,116),
  escolhidos por apresentarem o maior recall de teste dentro de um gap
  aceitável entre treino e teste (saídas 5.1/5.2/5.4).
- **Veredito do melhor modelo:** **Árvore de Decisão**, pois apresentou o
  menor custo total estimado no cenário ilustrativo (**R$ 11.800** contra
  **R$ 15.425** do KNN), com menos Falsos Negativos (22 vs. 27) apesar de o
  KNN ter menos Falsos Positivos (77 vs. 32 da árvore) — o Falso Negativo
  (perder um cliente sem tentar retê-lo) é estruturalmente mais caro que o
  Falso Positivo (dar um cupom para quem ficaria de qualquer forma) neste
  contexto de negócio.

---
