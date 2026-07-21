"""
==============================================================================
PROJETO FINAL - MODULO 1 - SCTEC
PIPELINE PREDITIVO DE CHURN - E-COMMERCE
==============================================================================
Autor: Meire Luiza Wirth
Dataset: E_Commerce_Dataset_xlsx_-_E_Comm.csv
Objetivo de negócio:
    Prever quais clientes estão prestes a abandonar a plataforma (Churn = 1)
    para que a equipe de retenção possa oferecer cupons de desconto
    preventivos ANTES que o cliente cancele.

Pergunta de negócio central:
    O que custa mais caro para a empresa?
    (a) Dar um cupom para quem já ia continuar comprando (Falso Positivo); ou
    (b) Perder um cliente em definitivo sem tentar retê-lo (Falso Negativo)?

Este script está dividido em::
    Fase 1   - Análise Exploratória de Dados (EDA)
    Fase 2   - Tratamento e Limpeza (Data Prep)
    Fase 3   - Feature Engineering (cashback_por_pedido e OrderCount_Tenure)
    Fase 4   - Separação, Balanceamento e Escalonamento Seguro
    Fase 5   - Modelagem e Validação (combate ao overfitting)
    Fase 6   - Avaliação e Veredito de Negócios
==============================================================================
"""

# ------------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------------
import os                       # criar a pasta de saída dos gráficos, se ela ainda não existir
import sys                      # passar o caminho do CSV via linha de comando (opcional)
import warnings                 # silenciar avisos não-críticos de bibliotecas (ex.: futuras depreciações)

import numpy as np              # para operações numéricas (médias, quantis, z-score, etc.)
import pandas as pd             # trabalhar com a estrutura de dados (DataFrame) usada em todo o projeto

import matplotlib
matplotlib.use("Agg")           # backend "Agg": renderiza os gráficos direto em arquivo PNG, sem precisar
                                 # de uma janela gráfica aberta -> o script roda sem travar em qualquer terminal/VS Code
import matplotlib.pyplot as plt # camada de plotagem usada para montar as figuras
import seaborn as sns           # camada estatística sobre o matplotlib (histogramas, boxplots, heatmap)

from sklearn.model_selection import train_test_split      # separação treino/teste estratificada
from sklearn.preprocessing import StandardScaler          # padronização (z-score) exclusiva para o KNN
from sklearn.neighbors import KNeighborsClassifier        # algoritmo baseado em distância (sensível a escala/outliers)
from sklearn.tree import DecisionTreeClassifier           # algoritmo baseado em cortes (robusto a escala/outliers)
from sklearn.metrics import (
    classification_report,      # relatório completo de precisão/recall/f1 por classe
    confusion_matrix,           # matriz de confusão bruta (números)
    ConfusionMatrixDisplay,     # utilitário para plotar a matriz de confusão
    recall_score,               # métrica prioritária do negócio (ver justificativa na Fase 6)
    precision_score,            # métrica de custo de Falso Positivo
    f1_score,                   # métrica de equilíbrio entre precisão e recall
    accuracy_score,             # métrica geral (usada com cautela por causa do desbalanceamento)
)
from imblearn.over_sampling import SMOTE  # técnica de sobreamostragem sintética da classe minoritária (Churn = 1)

warnings.filterwarnings("ignore")  # evita poluir o console com avisos que não afetam o resultado final


# ==============================================================================
# CONFIGURAÇÕES GLOBAIS
# ==============================================================================
# Centralizar essas constantes no topo do arquivo facilita manutenção: se o
# caminho do arquivo mudar, ou se quisermos outra proporção de teste, alteramos
# em um único lugar em vez de caçar números "mágicos" espalhados pelo código.
RANDOM_STATE = 42          # semente fixa -> garante que o resultado seja reprodutível para qualquer pessoa que rode o script
TEST_SIZE = 0.20           # 20% dos dados reservados para teste, conforme pedido no roteiro (test_size=0.20)
OUTPUT_DIR = "outputs"     # pasta onde todos os gráficos gerados serão salvos como PNG

# Caminho do dataset: por padrão procura o CSV na mesma pasta deste script.
# Como o arquivo pode ter sido salvo com nomes ligeiramente diferentes (espaços
# vs. underscores, dependendo de como foi exportado do Kaggle/Excel), listamos
# variações comuns e usamos a primeira que existir de fato no disco -- evita um
# FileNotFoundError bobo só por causa do nome do arquivo.
DEFAULT_DATA_PATH = "E Commerce Dataset.xlsx - E Comm.csv"
NOMES_ALTERNATIVOS_DATASET = [
    DEFAULT_DATA_PATH,
    "E_Commerce_Dataset_xlsx_-_E_Comm.csv",
    "E_Commerce_Dataset.xlsx_-_E_Comm.csv",
]


def _resolver_caminho_dataset(caminho_informado: str) -> str:
    """Se o caminho informado não existir, tenta nomes alternativos conhecidos do mesmo dataset."""
    if os.path.exists(caminho_informado):
        return caminho_informado
    for nome in NOMES_ALTERNATIVOS_DATASET:
        if os.path.exists(nome):
            return nome
    return caminho_informado  # nenhuma variação encontrada -> falha com mensagem clara no main()


DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_PATH
DATA_PATH = _resolver_caminho_dataset(DATA_PATH)

# Colunas categóricas nominais (sem ordem intrínseca) -> candidatas a One-Hot Encoding
NOMINAL_COLS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "PreferedOrderCat",
    "MaritalStatus",
]

# Colunas numéricas contínuas mais propensas a outliers -> alvo do tratamento na Fase 2
# (OrderCount_Tenure não entra aqui porque só é criada na Fase 3 -- ela recebe seu
# próprio tratamento de outliers logo após ser calculada, veja fase3_feature_engineering)
CONTINUOUS_COLS_FOR_OUTLIERS = [
    "Tenure",
    "WarehouseToHome",
    "OrderAmountHikeFromlastYear",
    "DaySinceLastOrder",
    "CashbackAmount",
]

# Colunas numéricas que costumam ter valores ausentes neste dataset
# (definidas de forma explícita para deixar claro, em vez de "adivinhar" via isnull() escondido)
NUMERIC_COLS_WITH_POSSIBLE_NULLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

TARGET_COL = "Churn"        # variável-alvo (1 = cliente cancelou / vai cancelar; 0 = cliente ativo)
ID_COL = "CustomerID"       # identificador único -> não carrega poder preditivo, será descartado antes da modelagem


def garantir_pasta_saida():
    """Cria a pasta de outputs (gráficos) caso ela ainda não exista."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)  # exist_ok=True evita erro se a pasta já tiver sido criada em uma execução anterior


def salvar_figura(figuras_projetoFinal):
    """
    Centraliza o salvamento de figuras: aplica layout ajustado (evita cortar
    rótulos), salva em alta resolução (dpi=120) e fecha a figura da memória
    (plt.close) para não acumular RAM ao gerar dezenas de gráficos em sequência.
    """
    plt.tight_layout()                                             # ajusta espaçamento para rótulos/títulos não serem cortados
    caminho = os.path.join(OUTPUT_DIR, figuras_projetoFinal)                # monta o caminho final dentro da pasta outputs/
    plt.savefig(caminho, dpi=120, bbox_inches="tight")              # salva a imagem em disco em boa resolução
    print(f"   [gráfico salvo em: {caminho}]")                      # feedback no console para o usuário saber onde olhar
    plt.close()                                                     # libera a figura da memória antes de plotar a próxima


# ==============================================================================
# FASE 1 - ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
# ==============================================================================
def fase1_eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("FASE 1 - ANÁLISE EXPLORATÓRIA DE DADOS (EDA)")
    print("=" * 78)

    # --- Descritiva e estatística -------------------------------------------
    print(f"\n[1.1] Tamanho da base: {df.shape[0]} linhas x {df.shape[1]} colunas")
    # .shape é mais barato que len(df) + len(df.columns) separados, e já entrega os dois números de uma vez

    print("\n[1.2] Tipos de dados de cada variável (dtype):")
    print(df.dtypes)  # revela se alguma coluna numérica veio como texto (object) por erro de importação, por exemplo

    print("\n[1.3] Sumário estatístico das variáveis numéricas (.describe()):")
    # .describe() traz média, desvio padrão, mínimo, máximo e quartis -> primeira "fotografia" da distribuição
    print(df.describe().T)  # .T (transposta) deixa a tabela mais legível quando há muitas colunas

    print("\n[1.4] Sumário das variáveis categóricas (contagem e valores únicos):")
    print(df.describe(include="object").T)  # equivalente ao describe(), mas para colunas de texto (categorias)

    # --- Gráficos---------------------------------------------------------------
    garantir_pasta_saida()  # garante que a pasta outputs/ existe antes de tentar salvar qualquer imagem

    # Gráfico 1: histograma de uma variável contínua de negócio (Tenure = tempo de casa do cliente)
    # Justificativa: entender a distribuição do "tempo de relacionamento" ajuda a saber se a base é
    # composta majoritariamente por clientes novos (o que mudaria a estratégia de retenção).
    plt.figure(figsize=(9, 5))
    sns.histplot(df["Tenure"].dropna(), bins=30, kde=True, color="#2E86AB")         # dropna() evita erro do histplot com NaN
    plt.title("Distribuição de Tenure (tempo de relacionamento do cliente, em meses)")
    plt.xlabel("Tenure (meses)")
    plt.ylabel("Frequência (nº de clientes)")
    salvar_figura("01_histograma_tenure.png")

    # Gráfico 2: gráfico de barras provando o desbalanceamento da variável-alvo (Churn)
    # Justificativa: este gráfico é a evidência visual que vai justificar, na Fase 4, a necessidade
    # de balanceamento de classes (SMOTE) antes de treinar os modelos.
    plt.figure(figsize=(6, 5))
    contagem_churn = df[TARGET_COL].value_counts().sort_index()                       # sort_index garante a ordem 0, 1 no eixo x
    ax = sns.barplot(
        x=contagem_churn.index.astype(str), y=contagem_churn.values, hue=contagem_churn.index.astype(str),
        palette=["#2E86AB", "#E63946"], legend=False,
    )
    for i, v in enumerate(contagem_churn.values):
        pct = 100 * v / len(df)                                                       # calcula o percentual de cada classe para anotar no gráfico
        ax.text(i, v, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    plt.title("Desbalanceamento da variável-alvo (Churn)")
    plt.xlabel("Churn (0 = ficou | 1 = cancelou)")
    plt.ylabel("Quantidade de clientes")
    salvar_figura("02_barras_desbalanceamento_churn.png")

    # Gráfico 3: mapa de calor de correlação de Pearson entre variáveis numéricas
    # Justificativa: identifica pares de variáveis redundantes (multicolinearidade) e dá uma
    # primeira pista de quais variáveis podem ter relação linear com o Churn.
    colunas_numericas = df.select_dtypes(include=[np.number]).columns                 # seleciona só colunas numéricas p/ a matriz de correlação
    matriz_corr = df[colunas_numericas].corr(method="pearson")                        # Pearson mede relação LINEAR entre pares de variáveis
    plt.figure(figsize=(12, 9))
    sns.heatmap(matriz_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Mapa de Calor - Correlação de Pearson entre variáveis numéricas")      # Define o título do gráfico
    salvar_figura("03_heatmap_correlacao.png")

    # --- Tomada de decisão (após avaliação dos gráficos ----------
    taxa_churn = df[TARGET_COL].mean() * 100  # média de uma coluna 0/1 é diretamente a proporção de 1's (taxa de churn)
    print("\n[1.5] Parágrafo analítico (Tomada de Decisão da EDA):")
    print(f"""
    A base contém {df.shape[0]} clientes e uma taxa de churn de aproximadamente
    {taxa_churn:.1f}%, confirmando um desbalanceamento entre as classes
    (a maioria dos clientes permanece ativa). Essa constatação, evidenciada no
    gráfico de barras, é o principal direcionador da estratégia de preparação
    dos dados: sem correção, qualquer modelo de Machine Learning treinado
    "cru" tenderá a prever sempre a classe majoritária (paradoxo da acurácia),
    o que motiva a aplicação de SMOTE exclusivamente no conjunto de treino
    (Fase 4). O histograma de Tenure revela uma distribuição assimétrica à
    direita (cauda longa de clientes antigos), o que sugere o uso da mediana
    -- e não da média -- na imputação de nulos dessa e de outras variáveis
    com formato semelhante (Fase 2), já que a mediana é resistente a esses
    valores extremos. O mapa de correlação não mostra nenhuma
    dupla de variáveis perfeitamente colineares (|r| > 0.9), então nenhuma
    coluna precisa ser descartada por redundância antes da modelagem. Uma
    análise complementar mais aprofundada -- explorando Churn x Tenure,
    Recência, Dispositivo de Login, Cidade, Gênero, Satisfação, Categoria de
    Produto, Reclamação e o cruzamento Cupom x Pedidos -- é feita na Fase Complementar,
    logo após a FASE 3 - FEATURE ENGINEERING (COLUNA CALCULADA), para já usar categorias
    normalizadas e sem valores ausentes.
    """)


# ==============================================================================
# FASE 2 - TRATAMENTO E LIMPEZA (DATA PREP)
# ==============================================================================
def fase2_limpeza(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("FASE 2 - TRATAMENTO E LIMPEZA (DATA PREP)")
    print("=" * 78)

    df = df.copy()  # trabalha em uma cópia para nunca alterar o DataFrame original por engano (evita efeitos colaterais)

    # --- 2.1 Linhas duplicadas -------------------------------------------------
    n_antes = len(df)                       # guarda o tamanho original para comparar depois
    n_duplicadas = df.duplicated().sum()    # conta quantas linhas são 100% idênticas a outra já existente
    df = df.drop_duplicates()               # remove as duplicatas, mantendo a primeira ocorrência
    print(f"\n[2.1] Linhas duplicadas encontradas e removidas: {n_duplicadas} "
          f"({n_antes} -> {len(df)} linhas)")

    # --- 2.2 Normalização de texto nas colunas categóricas ---------------------
    # Justificativa (baseada no material teórico): categorias como "CC" e "Credit Card"
    # representam o MESMO conceito escrito de formas diferentes. Sem unificação, o
    # One-Hot Encoding criaria colunas redundantes e "diluiria" o sinal estatístico
    # de cada categoria real, prejudicando o aprendizado do modelo.
    print("\n[2.2] Normalizando texto e unificando categorias duplicadas...")
    for col in NOMINAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()  # remove espaços e padroniza capitalização (Title Case)

    mapa_unificacao = {
        "PreferredLoginDevice": {"Mobile Phone": "Phone"},                       # "Mobile Phone" e "Phone" são o mesmo dispositivo
        "PreferredPaymentMode": {"Cc": "Credit Card", "Cod": "Cash On Delivery"},  # unifica siglas com o nome por extenso
        "PreferedOrderCat": {"Mobile": "Mobile Phone"},                          # unifica categoria de produto duplicada
    }
    for col, mapa in mapa_unificacao.items():
        if col in df.columns:
            antes = df[col].nunique()                    # nº de categorias distintas antes da unificação
            df[col] = df[col].replace(mapa)               # aplica o dicionário de correção
            depois = df[col].nunique()                    # nº de categorias distintas depois
            print(f"   - {col}: {antes} -> {depois} categorias únicas após unificação")

    # --- 2.3 Valores nulos -------------------------------------------------------
    print("\n[2.3] Valores ausentes por coluna (antes da imputação):")
    nulos = df.isnull().sum()
    print(nulos[nulos > 0].sort_values(ascending=False))  # mostra só as colunas que realmente têm nulos, da maior p/ menor

    print("\n   Estratégia de imputação (decisão orientada por assimetria/skew):")
    for col in NUMERIC_COLS_WITH_POSSIBLE_NULLS:
        if col not in df.columns or df[col].isnull().sum() == 0:
            continue  # pula colunas sem nenhum valor ausente -> não há nada a imputar
        assimetria = df[col].skew()                      # skew() mede o quão "torta" é a distribuição (0 = simétrica)
        # Regra de decisão: |skew| > 0.5 é considerado moderadamente/fortemente assimétrico
        # (convenção estatística usual) -> nesse caso a MEDIANA é mais indicada, pois ela
        # ignora a magnitude dos valores extremos (outliers), enquanto a MÉDIA seria puxada
        # por eles. Para distribuições aproximadamente simétricas, a média é uma medida
        # de tendência central igualmente válida e mais eficiente estatisticamente.
        if abs(assimetria) > 0.5:
            valor_imputado = df[col].median()
            metodo = "MEDIANA (distribuição assimétrica, protege contra outliers)"
        else:
            valor_imputado = df[col].mean()
            metodo = "MÉDIA (distribuição aproximadamente simétrica)"
        df[col] = df[col].fillna(valor_imputado)  # preenche os nulos da coluna com o valor decidido acima
        print(f"   - {col}: skew={assimetria:.2f} -> {metodo} = {valor_imputado:.2f}")

    # Qualquer coluna categórica que ainda tenha nulos recebe uma categoria própria
    # "Sem_Informacao" em vez de ser descartada ou imputada com a moda -- assim o
    # próprio algoritmo pode aprender se "ausência de informação" é preditiva.
    colunas_categoricas = df.select_dtypes(include="object").columns
    for col in colunas_categoricas:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna("Sem_Informacao")
            print(f"   - {col}: valores nulos tratados como categoria 'Sem_Informacao'")

    print(f"\n   Total de nulos restantes após tratamento: {df.isnull().sum().sum()}")

    # --- 2.4 Tratamento de Outliers --------------------------------------------------------------
    # Justificativa da técnica escolhida (clipping/winsorização em vez de remoção):
    # como o Churn já é uma classe minoritária rara (~15-20% da base), REMOVER linhas
    # arriscaria descartar exatamente os clientes atípicos que mais ajudam o modelo a
    # aprender o padrão de cancelamento. Por isso optou-se por truncar os valores
    # extremos nos limites do IQR, preservando 100% das linhas (e, portanto, 100% dos
    # casos de churn disponíveis para treino).
    print("\n[2.4] Tratamento de outliers (método IQR - clipping/winsorização):")
    
    #Explicação: O KNN calcula distâncias euclidianas entre pontos; um outlier não tratado
    # "puxaria" essas distâncias e distorceria os vizinhos mais próximos de um
    # cliente comum. O clipping é, portanto, ESSENCIAL para o KNN funcionar bem.
    # A Árvore de Decisão faz cortes (ex.: "Tenure > 12?") que dependem apenas da
    # ORDEM dos valores, não da magnitude exata -- por isso ela é naturalmente
    # robusta a outliers. Ainda assim, aplicamos o mesmo tratamento a ambos os
    # modelos por consistência metodológica, sem prejuízo para a árvore.

    # Filtra apenas as colunas da lista que realmente já existem no DataFrame neste momento
    cols_outliers_existentes = [col for col in CONTINUOUS_COLS_FOR_OUTLIERS if col in df.columns]

    # Boxplot ANTES do tratamento -> evidência visual dos outliers
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[cols_outliers_existentes], palette="Set2")  # <-- Corrigido aqui
    plt.title("Boxplot ANTES do tratamento de outliers")
    plt.xticks(rotation=20)
    salvar_figura("04_boxplot_outliers_antes.png")

    for col in cols_outliers_existentes:  # <-- Usando a lista de colunas existentes
        q1 = df[col].quantile(0.25)                 # primeiro quartil (25% dos dados abaixo desse valor)
        q3 = df[col].quantile(0.75)                 # terceiro quartil (75% dos dados abaixo desse valor)
        iqr = q3 - q1                               # amplitude interquartil: mede a dispersão do "miolo" dos dados
        limite_inferior = q1 - 1.5 * iqr             # limite inferior clássico de Tukey para outliers
        limite_superior = q3 + 1.5 * iqr             # limite superior clássico de Tukey para outliers
        n_outliers = ((df[col] < limite_inferior) | (df[col] > limite_superior)).sum()
        df[col] = df[col].clip(lower=limite_inferior, upper=limite_superior)  # "cap": valores fora do limite viram o próprio limite
        print(f"   - {col}: {n_outliers} outliers identificados e limitados ao intervalo "
              f"[{limite_inferior:.2f}, {limite_superior:.2f}]")

    # Boxplot DEPOIS do tratamento -> confirma visualmente a redução da dispersão extrema
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[cols_outliers_existentes], palette="Set2")  # <-- Corrigido aqui
    plt.title("Boxplot DEPOIS do tratamento de outliers (clipping via IQR)")
    plt.xticks(rotation=20)
    salvar_figura("05_boxplot_outliers_depois.png")

    return df


# ==============================================================================
# FASE 3 - FEATURE ENGINEERING (COLUNA CALCULADA)
# ==============================================================================
def fase3_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("FASE 3 - FEATURE ENGINEERING (cashback_por_pedido)")
    print("=" * 78)

    df = df.copy()

    # Antes de dividir, garantimos que NENHUMA das duas colunas originais tenha
    # nulo (já deveria estar garantido pela Fase 2, mas checamos de novo aqui
    # porque esta função pode, no futuro, ser chamada isoladamente/fora de ordem
    # -- essa é uma prática defensiva de engenharia de software).
    df["CashbackAmount"] = df["CashbackAmount"].fillna(df["CashbackAmount"].median())
    df["OrderCount"] = df["OrderCount"].fillna(df["OrderCount"].median())

    # Guarda contra divisão por zero: um OrderCount = 0 geraria um cashback_por_pedido
    # infinito (ou NaN), contaminando o restante do pipeline. Como "zero pedidos" não
    # tem cashback médio por pedido bem definido matematicamente, tratamos esse caso
    # como se fosse um dado ausente e imputamos pela mediana da própria coluna.
    n_zeros = (df["OrderCount"] == 0).sum()
    if n_zeros > 0:
        mediana_order_count = df.loc[df["OrderCount"] > 0, "OrderCount"].median()  # mediana calculada só sobre valores válidos (>0)
        df.loc[df["OrderCount"] == 0, "OrderCount"] = mediana_order_count
        print(f"[3.1] {n_zeros} clientes com OrderCount = 0 tiveram o valor substituído "
              f"pela mediana ({mediana_order_count:.1f}) para evitar divisão por zero.")

    # Cálculo da coluna de negócio: quanto de cashback, em média, o cliente recebe POR PEDIDO.
    # Essa métrica é mais informativa que CashbackAmount isolado, pois normaliza pelo
    # volume de compras -- um cliente com poucos pedidos e cashback alto por pedido pode
    # ser tão relevante quanto um cliente com muitos pedidos e cashback baixo por pedido.
    df["cashback_por_pedido"] = df["CashbackAmount"] / df["OrderCount"]

    # Sanidade final: garante que não sobrou nenhum infinito ou NaN residual na nova coluna
    n_infinitos = np.isinf(df["cashback_por_pedido"]).sum()
    if n_infinitos > 0:
        df["cashback_por_pedido"] = df["cashback_por_pedido"].replace([np.inf, -np.inf], np.nan)
        df["cashback_por_pedido"] = df["cashback_por_pedido"].fillna(df["cashback_por_pedido"].median())

    print(f"[3.2] Coluna 'cashback_por_pedido' criada com sucesso.")
    print(df["cashback_por_pedido"].describe().to_frame().T)

# Feature 2: OrderCount_Tenure (Frequência Relativa Média Mensal)
    # Previne divisão por zero assumindo 0.5 meses para clientes de Tenure = 0
    tenure_seguro = df["Tenure"].replace(0, 0.5)
    df["OrderCount_Tenure"] = df["OrderCount"] / tenure_seguro
    df["OrderCount_Tenure"] = df["OrderCount_Tenure"].replace([np.inf, -np.inf], np.nan)
    df["OrderCount_Tenure"] = df["OrderCount_Tenure"].fillna(df["OrderCount_Tenure"].median())
    
    # Tratando outliers da coluna recém criada com clipping para não contaminar modelos de ML
    q1 = df["OrderCount_Tenure"].quantile(0.25)
    q3 = df["OrderCount_Tenure"].quantile(0.75)
    iqr = q3 - q1
    df["OrderCount_Tenure"] = df["OrderCount_Tenure"].clip(lower=(q1 - 1.5 * iqr), upper=(q3 + 1.5 * iqr))

    print("[3.2] Coluna 'OrderCount_Tenure' criada e clipada com sucesso.")

# Salvando o dataset e preparado para visualização (antes do One-Hot e Split)
    caminho_dataset_export = os.path.join(OUTPUT_DIR, "dataset_preparado_com_features.csv")
    df.to_csv(caminho_dataset_export, index=False)
    print(f"\n[+] Sucesso: Dataset com todas colunas novas salvo em: '{caminho_dataset_export}'")

    return df

# ==============================================================================
# FASE ANÁLISE COMPLEMENTAR (aprofundamento opcional da EDA)
# ==============================================================================
# Nota de posicionamento: conceitualmente esta é uma extensão da Fase 1 (EDA),
# mas só é chamada DEPOIS das Fases 2 e 3 no main(), porque depende de duas
# coisas que só existem a partir delas: (a) categorias já normalizadas (ex.:
# "Mobile Phone" e "Phone" unificados na Fase 2) e sem nulos, e (b) a coluna
# calculada 'OrderCount_Tenure' criada na Fase 3. Rodar isso sobre dados ainda
# "sujos" geraria números inconsistentes com o resto do relatório.
def fase1_5_analise_complementar(df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("FASE ANÁLISE COMPLEMENTAR (aprofundamento da EDA)")
    print("=" * 78)

    garantir_pasta_saida()

    # ---1. Churn x Tenure e Recência --------------------------------------
    # Justificativa: mostra o comportamento de Churn em relação ao tempo de
    # relacionamento (Tenure) e à recência (dias desde o último pedido), para
    # identificar onde a estratégia de retenção deve agir.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(x="Churn", y="Tenure", data=df, ax=axes[0], hue="Churn", palette="Set2", legend=False)
    axes[0].set_title("Churn x Tenure (Meses)")
    sns.boxplot(x="Churn", y="DaySinceLastOrder", data=df, ax=axes[1], hue="Churn", palette="Set2", legend=False)
    axes[1].set_title("Churn x Recência (Dias Desde Último Pedido)")
    salvar_figura("08_churn_tenure_recencia.png")

    tab_tenure_churn = df.groupby("Churn")[["Tenure", "DaySinceLastOrder"]].median()
    print("\n[1.5.1] Mediana de Tenure e DaySinceLastOrder por Churn:")
    print(tab_tenure_churn.to_string())

    # --- 2. Dispositivo, Cidade e Gênero x Churn ---------------------------
    # Justificativa: o heatmap da Fase 1 só cobre variáveis NUMÉRICAS -- dispositivo,
    # cidade e gênero ficam de fora dele e precisam de um corte categórico (groupby)
    # próprio para revelar se há alguma preferência associada a maior risco de cancelamento.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.barplot(x="PreferredLoginDevice", y="Churn", data=df, ax=axes[0], hue="PreferredLoginDevice", palette="Set2", legend=False)
    axes[0].set_title("Taxa de Churn por Dispositivo de Login")
    axes[0].set_ylabel("Proporção de Churn")
    sns.barplot(x="CityTier", y="Churn", data=df, ax=axes[1], hue="CityTier", palette="Set2", legend=False)
    axes[1].set_title("Taxa de Churn por Nível de Cidade (CityTier)")
    sns.barplot(x="Gender", y="Churn", data=df, ax=axes[2], hue="Gender", palette="Set2", legend=False)
    axes[2].set_title("Taxa de Churn por Gênero")
    salvar_figura("09_dispositivo_cidade_genero_churn.png")

    for col in ["PreferredLoginDevice", "CityTier", "Gender"]:
        tab = df.groupby(col, observed=True)["Churn"].agg(taxa="mean", n="count")
        tab["taxa"] = (tab["taxa"] * 100).round(1)
        print(f"\n[1.5.2] Taxa de churn por {col}:")
        print(tab.to_string())

    # --- 3. Satisfação, Categoria de Produto e Reclamação x Churn ----------
    # Justificativa: analisa se a satisfação do cliente, a categoria de produto
    # preferida e a ocorrência de reclamação têm relação com o churn -- e também
    # gera o ranking de categorias de produto por volume de clientes (mais -> menos
    # "vendida", já que o dataset registra a categoria preferida por cliente, não SKUs).
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.barplot(x="SatisfactionScore", y="Churn", data=df, ax=axes[0], hue="SatisfactionScore", palette="Set2", legend=False)
    axes[0].set_title("Satisfação x Churn")
    ranking_cat = df["PreferedOrderCat"].value_counts().index  # ordena o eixo pela categoria mais frequente -> menos frequente
    sns.barplot(x="PreferedOrderCat", y="Churn", data=df, ax=axes[1], order=ranking_cat,
                hue="PreferedOrderCat", palette="Set2", legend=False)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_title("Categoria do Produto x Churn (ordenado por volume)")
    sns.barplot(x="Complain", y="Churn", data=df, ax=axes[2], hue="Complain", palette="Set2", legend=False)
    axes[2].set_title("Reclamação (1=Sim) x Churn")
    salvar_figura("10_satisfacao_produto_reclamacao.png")

    print("\n[1.5.3] Ranking de categorias de produto por volume de clientes (mais -> menos vendida):")
    ranking = df["PreferedOrderCat"].value_counts()
    print(ranking.to_string())
    tab_cat = df.groupby("PreferedOrderCat", observed=True)["Churn"].agg(taxa="mean", n="count").loc[ranking.index]
    tab_cat["taxa"] = (tab_cat["taxa"] * 100).round(1)
    print("\n   Taxa de churn por categoria:")
    print(tab_cat.to_string())

    tab_sat = df.groupby("SatisfactionScore")["Churn"].agg(taxa="mean", n="count")
    tab_sat["taxa"] = (tab_sat["taxa"] * 100).round(1)
    print("\n   Taxa de churn por nota de satisfação:")
    print(tab_sat.to_string())

    tab_complain = df.groupby("Complain")["Churn"].agg(taxa="mean", n="count")
    tab_complain["taxa"] = (tab_complain["taxa"] * 100).round(1)
    print("\n   Taxa de churn por reclamação registrada:")
    print(tab_complain.to_string())

    # --- 4. CouponUsed x OrderCount x Churn --------------------------------
    # Justificativa: analisa se o uso de cupons tem relação com o volume de
    # pedidos (para justificar campanhas de cupom) e se algum dos dois, isoladamente,
    # já indica risco de churn.
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="OrderCount", y="CouponUsed", hue="Churn", data=df, alpha=0.6, palette="coolwarm")
    plt.title("Cupons Usados x Volume de Pedidos por Churn")
    salvar_figura("11_coupon_order_churn.png")

    print(f"\n[1.5.4] Correlação CouponUsed x OrderCount: {df['CouponUsed'].corr(df['OrderCount']):.3f}")
    print(f"        Correlação CouponUsed x Churn      : {df['CouponUsed'].corr(df['Churn']):.3f}")
    print(f"        Correlação OrderCount x Churn      : {df['OrderCount'].corr(df['Churn']):.3f}")

    # --- 5. OrderCount_Tenure ("Frequência Relativa") x DaySinceLastOrder x Churn --
    # Pergunta de negócio: um cliente com OrderCount alto E DaySinceLastOrder alto
    # está apenas seguindo o SEU ciclo natural (compra pouco, mas volumoso, de vez
    # em quando) ou é um cliente que ERA frequente e sumiu (candidato real a campanha
    # de reativação, com cupom ou e-mail marketing)? OrderCount bruto sozinho não
    # distingue os dois casos, porque não sabe se aquele volume foi feito em 2 meses
    # ou em 20 meses de casa. 'OrderCount_Tenure' (aqui tratada como "Frequência
    # Relativa": pedidos por mês de Tenure) resolve isso ao normalizar pelo tempo.
    print("\n[1.5.5] OrderCount_Tenure ('Frequência Relativa') -- quebrando o viés temporal:")
    corr_bruto = df["OrderCount"].corr(df["Churn"])
    corr_normalizado = df["OrderCount_Tenure"].corr(df["Churn"])
    print(f"   Correlação OrderCount (bruto) x Churn             : {corr_bruto:.3f}")
    print(f"   Correlação OrderCount_Tenure (Frequência Rel.) x Churn: {corr_normalizado:.3f}")
    print("   -> Normalizar pelo tempo de casa revela um sinal de churn que o OrderCount bruto escondia.")

    mediana_freq = df["OrderCount_Tenure"].median()
    mediana_dsli = df["DaySinceLastOrder"].median()

    def rotular_quadrante(row):
        freq_alta = row["OrderCount_Tenure"] >= mediana_freq
        ausente = row["DaySinceLastOrder"] >= mediana_dsli
        if freq_alta and ausente:
            return "Alta freq. + Ausente agora\n(candidato à reativação)"
        elif freq_alta and not ausente:
            return "Alta freq. + Presente agora\n(engajado ou cliente novo?)"
        elif not freq_alta and ausente:
            return "Baixa freq. + Ausente agora\n(ciclo natural, baixo risco)"
        else:
            return "Baixa freq. + Presente agora\n(comprador leve ativo)"

    df_quad = df.copy()
    df_quad["quadrante"] = df_quad.apply(rotular_quadrante, axis=1)
    tab_quad = df_quad.groupby("quadrante")["Churn"].agg(taxa="mean", n="count").sort_values("taxa", ascending=False)
    tab_quad["taxa"] = (tab_quad["taxa"] * 100).round(1)
    print("\n   Taxa de churn por quadrante (mediana de Frequência Relativa vs. mediana de DaySinceLastOrder):")
    print(tab_quad.to_string())

    # Gráfico relacionando as 3 variáveis pedidas: um scatter (mostra
    # a relação bruta, ponto a ponto) ao lado de um heatmap 2D de taxa de churn por bin
    # (mostra a relação agregada, sem o ruído visual de milhares de pontos sobrepostos).
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.scatterplot(
        data=df_quad.sample(min(2000, len(df_quad)), random_state=RANDOM_STATE),
        x="DaySinceLastOrder", y="OrderCount_Tenure", hue="Churn",
        alpha=0.55, palette=["#2E86AB", "#E63946"], ax=axes[0],
    )
    axes[0].axhline(mediana_freq, color="gray", linestyle="--", linewidth=1)
    axes[0].axvline(mediana_dsli, color="gray", linestyle="--", linewidth=1)
    axes[0].set_ylabel("OrderCount_Tenure (Frequência Relativa -- pedidos/mês)")
    axes[0].set_title("Dispersão: Frequência Relativa x Recência (linhas = mediana)")

    # Heatmap 2D: divide as duas variáveis contínuas em faixas (bins) e calcula a taxa
    # de churn (%) dentro de cada combinação de faixas -- agrega o ruído do scatter em
    # uma leitura direta de "onde" o risco de churn está concentrado.
    df_quad["faixa_freq"] = pd.qcut(df_quad["OrderCount_Tenure"], 4, duplicates="drop")
    df_quad["faixa_dsli"] = pd.qcut(df_quad["DaySinceLastOrder"], 4, duplicates="drop")
    pivot_churn = df_quad.pivot_table(values="Churn", index="faixa_freq", columns="faixa_dsli", aggfunc="mean") * 100
    sns.heatmap(pivot_churn, annot=True, fmt=".1f", cmap="Reds", ax=axes[1], cbar_kws={"label": "Taxa de Churn (%)"})
    axes[1].set_title("Taxa de Churn (%) por faixa de Frequência Relativa x Recência")
    axes[1].set_xlabel("Faixa de DaySinceLastOrder (dias)")
    axes[1].set_ylabel("Faixa de OrderCount_Tenure (pedidos/mês)")

    plt.suptitle("OrderCount_Tenure ('Frequência Relativa') x DaySinceLastOrder x Churn", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    salvar_figura("12_frequencia_relativa_recencia_churn.png")

    print("""
   Interpretação:
   - Clientes de BAIXA frequência relativa que estão AUSENTES agora têm a MENOR
     taxa de churn -> confirma a hipótese do "ciclo natural": cliente que sempre
     comprou pouco e está sumido não é, por si só, um sinal de alarme.
   - Clientes de ALTA frequência relativa que estão AUSENTES agora (candidato
     clássico a campanha de reativação) têm churn moderadamente mais alto que a
     média geral -> ainda justifica ação de reativação (cupom, e-mail), mas não
     é o grupo de maior risco.
   - Contra a intuição inicial, ALTA frequência relativa + PRESENTE agora é o
     grupo de MAIOR risco. Isso acontece porque OrderCount_Tenure é inflado
     matematicamente para clientes de Tenure baixo (poucos meses no
     denominador) -- esse grupo é dominado por clientes NOVOS que já fizeram
     alguns pedidos rápido, e cliente novo já é, isoladamente, o segmento de
     maior risco de churn. Conclusão prática: "frequência
     relativa alta" sozinha não deve ser lida como "cliente engajado e seguro"
     -- também pode ser sinônimo de "cliente novo ainda testando a plataforma",
     que é justamente quem mais cancela.
   - Conclusão geral: Direcionar o orçamento de retenção principalmente para 
     onboarding dos primeiros 60-90 dias (onde está o maior risco real), e reservar
     uma campanha secundária, mais barata, para o quadrante "alta frequência + ausente" 
     com Tenure > 3 meses
    """)


# ==============================================================================
# FASE 4 - SEPARAÇÃO, BALANCEAMENTO E ESCALONAMENTO SEGURO
# ==============================================================================
def fase4_prep_modelagem(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("FASE 4 - SEPARAÇÃO, BALANCEAMENTO E ESCALONAMENTO SEGURO")
    print("=" * 78)

    df = df.copy()

    # --- 4.1 Encoding --------------------------------------------------------------
    # One-Hot Encoding para as colunas nominais (sem ordem): cria uma coluna binária
    # por categoria, evitando que o modelo interprete uma ordem inexistente entre
    # categorias (ex.: "Fashion" não é "maior" nem "menor" que "Grocery").
    print(f"\n[4.1] Aplicando One-Hot Encoding em: {NOMINAL_COLS}")
    df = pd.get_dummies(df, columns=[c for c in NOMINAL_COLS if c in df.columns], drop_first=False)

    # Gender é binária (Male/Female) -> Label Encoding simples (0/1) é suficiente e
    # evita criar uma coluna redundante que o One-Hot geraria para apenas 2 categorias.
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
        print("[4.1] Gender convertida via Label Encoding (Male=0, Female=1)")

    # Remove o identificador único: CustomerID não tem poder preditivo (é só um
    # rótulo sequencial) e, se mantido, poderia até prejudicar o modelo ao ser
    # tratado erroneamente como uma variável numérica contínua relevante.
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
        print(f"[4.1] Coluna de identificação '{ID_COL}' removida (não preditiva)")

    # --- 4.2 Split treino/teste -----------------------------------------------------
    X = df.drop(columns=[TARGET_COL])   # todas as colunas exceto o alvo formam a matriz de variáveis preditoras
    y = df[TARGET_COL]                  # a coluna Churn isolada é o vetor-alvo

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,          # stratify=y preserva a MESMA proporção de churners em treino e teste,
                              # essencial em datasets desbalanceados para o teste continuar representativo
    )
    print(f"\n[4.2] Split treino/teste (stratify=y, test_size={TEST_SIZE}):")
    print(f"   Treino: {X_train.shape[0]} linhas | Taxa de churn: {y_train.mean()*100:.2f}%")
    print(f"   Teste : {X_test.shape[0]} linhas | Taxa de churn: {y_test.mean()*100:.2f}%")

    # --- 4.3 Balanceamento de classes (SMOTE) -----------------------------------------
    # REGRA DE OURO: o balanceamento é aplicado SOMENTE no conjunto de treino.
    # Se aplicássemos SMOTE antes do split (ou no conjunto de teste), estaríamos
    # criando exemplos sintéticos derivados de informações que "vazariam" para o
    # teste, inflando artificialmente as métricas de avaliação (Data Leakage).
    # O conjunto de teste PRECISA continuar representando a realidade desbalanceada
    # do mundo real, senão a avaliação do modelo perde todo o sentido prático.
    print("\n[4.3] Balanceamento de classes com SMOTE (aplicado apenas no TREINO):")
    print(f"   Distribuição original do treino: {dict(y_train.value_counts())}")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)  # gera exemplos sintéticos só da classe minoritária
    print(f"   Distribuição após SMOTE (treino): {dict(y_train_bal.value_counts())}")

    # --- 4.4 Escalonamento seguro (StandardScaler exclusivo para o KNN) --------------
    # O KNN mede distância euclidiana entre pontos: se "Tenure" varia de 0-60 e
    # "SatisfactionScore" varia de 1-5, a distância seria dominada quase inteiramente
    # pela primeira variável, mascarando o efeito da segunda. O StandardScaler resolve
    # isso colocando todas as variáveis na mesma escala (média 0, desvio padrão 1).
    print("\n[4.4] Escalonamento (StandardScaler) -- aplicado SOMENTE para o pipeline do KNN:")
    scaler = StandardScaler()
    # fit_transform no treino BALANCEADO: aprendemos média/desvio a partir do treino (nunca do teste,
    # para não vazar informação estatística do teste para o processo de treinamento).
    X_train_knn = pd.DataFrame(
        scaler.fit_transform(X_train_bal), columns=X_train_bal.columns, index=X_train_bal.index
    )
    # transform (sem fit) no teste: usamos a mesma régua (média/desvio) aprendida no treino,
    # garantindo que treino e teste fiquem na mesma escala sem "espiar" o teste.
    X_test_knn = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    print("   X_train/X_test escalonados criados para uso exclusivo do KNN.")

    # A Árvore de Decisão NÃO recebe escalonamento -- ela realiza cortes monotônicos
    # (ex.: "CashbackAmount <= 150?") cuja ORDEM dos valores não muda ao multiplicar/
    # subtrair uma constante da variável. Escalonar não ajudaria em nada e só
    # adicionaria uma etapa desnecessária ao pipeline.
    print("   X_train_bal/X_test (SEM escalonamento) mantidos para uso exclusivo da Árvore de Decisão.")

    return {
        "X_train_tree": X_train_bal,   # dados balanceados, escala original -> Árvore
        "X_test_tree": X_test,         # teste em escala original -> Árvore
        "X_train_knn": X_train_knn,    # dados balanceados e escalonados -> KNN
        "X_test_knn": X_test_knn,      # teste escalonado (com a régua do treino) -> KNN
        "y_train": y_train_bal,        # alvo balanceado (igual para as duas pipelines)
        "y_test": y_test,              # alvo de teste original (desbalanceado, como a realidade)
        "feature_names": list(X.columns),
    }


# ==============================================================================
# FASE 5 - MODELAGEM E VALIDAÇÃO (O DESAFIO DO OVERFITTING)
# ==============================================================================
def _avaliar(modelo, X_train, y_train, X_test, y_test):
    """Calcula métricas de treino e teste para diagnosticar overfitting."""
    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)
    return {
        "acc_train": accuracy_score(y_train, pred_train),
        "acc_test": accuracy_score(y_test, pred_test),
        "recall_train": recall_score(y_train, pred_train, pos_label=1),  # foco na classe 1 (Churn) -- é a que importa para o negócio
        "recall_test": recall_score(y_test, pred_test, pos_label=1),
        "f1_train": f1_score(y_train, pred_train, pos_label=1),
        "f1_test": f1_score(y_test, pred_test, pos_label=1),
    }


def fase5_modelagem(dados: dict) -> dict:
    print("\n" + "=" * 78)
    print("FASE 5 - MODELAGEM E VALIDAÇÃO (COMBATE AO OVERFITTING)")
    print("=" * 78)

    # --- 5.1 Otimização do KNN --------------------------------------------------------
    print("\n[5.1] Testando KNN com diferentes valores de K (n_neighbors):")
    valores_k = [3, 5, 7, 9]                      # exigência mínima do roteiro: pelo menos 4 valores distintos
    resultados_knn = []
    modelos_knn = {}
    for k in valores_k:
        knn = KNeighborsClassifier(n_neighbors=k)  # k pequeno -> modelo mais "sensível"/complexo (tende a overfitting)
        knn.fit(dados["X_train_knn"], dados["y_train"])
        metricas = _avaliar(knn, dados["X_train_knn"], dados["y_train"], dados["X_test_knn"], dados["y_test"])
        metricas["k"] = k
        resultados_knn.append(metricas)
        modelos_knn[k] = knn
        gap = metricas["recall_train"] - metricas["recall_test"]  # "gap" grande entre treino e teste é sinal de overfitting
        print(f"   K={k:>2} | Recall treino={metricas['recall_train']:.3f} | "
              f"Recall teste={metricas['recall_test']:.3f} | gap={gap:.3f}")
    df_knn = pd.DataFrame(resultados_knn).set_index("k")

    # --- 5.2 Otimização da Árvore de Decisão ------------------------------------------
    print("\n[5.2] Testando Árvore de Decisão com diferentes valores de max_depth:")
    valores_depth = [3, 5, 7, None]                # None = profundidade ilimitada -> caso extremo de overfitting esperado
    resultados_tree = []
    modelos_tree = {}
    for depth in valores_depth:
        arvore = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)  # profundidade maior -> árvore mais complexa
        arvore.fit(dados["X_train_tree"], dados["y_train"])
        metricas = _avaliar(arvore, dados["X_train_tree"], dados["y_train"], dados["X_test_tree"], dados["y_test"])
        metricas["max_depth"] = depth if depth is not None else "Ilimitada"
        resultados_tree.append(metricas)
        modelos_tree[depth] = arvore
        gap = metricas["recall_train"] - metricas["recall_test"]
        print(f"   max_depth={str(metricas['max_depth']):>10} | Recall treino={metricas['recall_train']:.3f} | "
              f"Recall teste={metricas['recall_test']:.3f} | gap={gap:.3f}")
    df_tree = pd.DataFrame(resultados_tree).set_index("max_depth")

    # --- 5.3 Diagnóstico visual de overfitting -----------------------------------------
    # Justificativa: plotar treino x teste lado a lado é a forma mais direta de "ver" o
    # overfitting -- quando a linha de treino sobe (ou se mantém alta) enquanto a de
    # teste cai/estagna, o modelo está decorando o treino em vez de aprender um padrão
    # generalizável.
    garantir_pasta_saida()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(df_knn.index, df_knn["recall_train"], marker="o", label="Recall - Treino", color="#E63946")
    axes[0].plot(df_knn.index, df_knn["recall_test"], marker="o", label="Recall - Teste", color="#2E86AB")
    axes[0].set_title("KNN: Recall (classe Churn) vs. K")
    axes[0].set_xlabel("K (n_neighbors)")
    axes[0].set_ylabel("Recall (classe 1 = Churn)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    eixo_x_tree = [str(d) for d in df_tree.index]
    axes[1].plot(eixo_x_tree, df_tree["recall_train"], marker="o", label="Recall - Treino", color="#E63946")
    axes[1].plot(eixo_x_tree, df_tree["recall_test"], marker="o", label="Recall - Teste", color="#2E86AB")
    axes[1].set_title("Árvore de Decisão: Recall (classe Churn) vs. max_depth")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("Recall (classe 1 = Churn)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    salvar_figura("06_diagnostico_overfitting.png")

    # --- 5.4 Escolha das melhores configurações -----------------------------------------
    # Critério de seleção: entre as configurações cujo GAP treino-teste de recall é
    # razoável (< 0.15, ou seja, o modelo não está claramente "decorando" o treino),
    # escolhe-se aquela com o MAIOR recall de teste -- pois recall na classe Churn é a
    # métrica que mais importa para o negócio (ver justificativa completa na Fase 6).
    LIMIAR_GAP_ACEITAVEL = 0.15

    candidatos_knn = df_knn[(df_knn["recall_train"] - df_knn["recall_test"]) < LIMIAR_GAP_ACEITAVEL]
    if candidatos_knn.empty:
        candidatos_knn = df_knn  # fallback: se nenhum ficar abaixo do limiar, considera todos
    melhor_k = candidatos_knn["recall_test"].idxmax()  # entre os candidatos "saudáveis", pega o de maior recall de teste

    candidatos_tree = df_tree[(df_tree["recall_train"] - df_tree["recall_test"]) < LIMIAR_GAP_ACEITAVEL]
    if candidatos_tree.empty:
        candidatos_tree = df_tree
    melhor_depth_str = candidatos_tree["recall_test"].idxmax()
    # converte de volta "Ilimitada" -> None para conseguir buscar o modelo já treinado no dicionário
    melhor_depth = None if melhor_depth_str == "Ilimitada" else melhor_depth_str

    print(f"\n[5.4] Melhor configuração de KNN selecionada: K={melhor_k}")
    print(f"[5.4] Melhor configuração de Árvore selecionada: max_depth={melhor_depth_str}")
    print("""
   Interpretação do combate ao overfitting:
   - No KNN, valores muito baixos de K (ex.: K=3) tornam o modelo extremamente
     sensível a ruído local (cada vizinho pesa muito na decisão), favorecendo
     overfitting. Valores maiores de K suavizam a fronteira de decisão e tendem
     a generalizar melhor -- até um ponto em que K "grande demais" começa a
     perder capacidade de distinguir os grupos (underfitting).
   - Na Árvore, profundidade ilimitada (None) tende a criar uma regra para
     cada exemplo do treino (decorar o treino = recall de treino próximo de
     100%, mas recall de teste ruim). Limitar max_depth funciona como uma
     "poda" que força o modelo a aprender padrões mais gerais.
    """)

    return {
        "df_knn": df_knn,
        "df_tree": df_tree,
        "modelos_knn": modelos_knn,
        "modelos_tree": modelos_tree,
        "melhor_k": melhor_k,
        "melhor_depth": melhor_depth,
        "melhor_knn": modelos_knn[melhor_k],
        "melhor_tree": modelos_tree[melhor_depth],
    }


# ==============================================================================
# FASE 6 - AVALIAÇÃO E VEREDITO DE NEGÓCIOS
# ==============================================================================
def fase6_avaliacao_negocio(dados: dict, resultado_modelagem: dict) -> None:
    print("\n" + "=" * 78)
    print("FASE 6 - AVALIAÇÃO E VEREDITO DE NEGÓCIOS")
    print("=" * 78)

    melhor_knn = resultado_modelagem["melhor_knn"]
    melhor_tree = resultado_modelagem["melhor_tree"]
    y_test = dados["y_test"]

    pred_knn = melhor_knn.predict(dados["X_test_knn"])
    pred_tree = melhor_tree.predict(dados["X_test_tree"])

    print(f"\n[6.1] Classification Report - KNN (K={resultado_modelagem['melhor_k']})")
    print(classification_report(y_test, pred_knn, target_names=["Ficou (0)", "Churn (1)"]))

    print(f"\n[6.1] Classification Report - Árvore de Decisão (max_depth={resultado_modelagem['melhor_depth']})")
    print(classification_report(y_test, pred_tree, target_names=["Ficou (0)", "Churn (1)"]))

    # --- Matrizes de confusão lado a lado ------------------------------------------
    garantir_pasta_saida()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cm_knn = confusion_matrix(y_test, pred_knn)
    ConfusionMatrixDisplay(cm_knn, display_labels=["Ficou (0)", "Churn (1)"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title(f"KNN (K={resultado_modelagem['melhor_k']})")

    cm_tree = confusion_matrix(y_test, pred_tree)
    ConfusionMatrixDisplay(cm_tree, display_labels=["Ficou (0)", "Churn (1)"]).plot(
        ax=axes[1], cmap="Greens", colorbar=False
    )
    axes[1].set_title(f"Árvore de Decisão (max_depth={resultado_modelagem['melhor_depth']})")

    salvar_figura("07_matrizes_confusao.png")

    # --- Análise de negócio ----------------------------------------------------------
    # Extrai os 4 quadrantes da matriz de confusão para os dois modelos.
    tn_knn, fp_knn, fn_knn, tp_knn = cm_knn.ravel()
    tn_tree, fp_tree, fn_tree, tp_tree = cm_tree.ravel()

    # Custos ILUSTRATIVOS usados apenas para orientar o raciocínio de negócio
    # (o valor exato deve ser calibrado com dados financeiros reais da empresa).
    CUSTO_FALSO_POSITIVO = 25     # custo de dar um cupom de desconto para quem já ia ficar (ex.: R$ 25 de desconto "desperdiçado")
    CUSTO_FALSO_NEGATIVO = 500    # custo estimado de perder um cliente sem tentar reter (LTV perdido, ex.: R$ 500)

    custo_knn = fp_knn * CUSTO_FALSO_POSITIVO + fn_knn * CUSTO_FALSO_NEGATIVO
    custo_tree = fp_tree * CUSTO_FALSO_POSITIVO + fn_tree * CUSTO_FALSO_NEGATIVO

    print("\n[6.2] Análise de Negócio (Falsos Positivos x Falsos Negativos):")
    print(f"""
    KNN (K={resultado_modelagem['melhor_k']}):
       Verdadeiros Positivos (churners corretamente identificados): {tp_knn}
       Falsos Positivos (cupom dado à toa)....................... : {fp_knn}
       Falsos Negativos (cliente perdido sem tentativa de retenção): {fn_knn}
       Custo estimado (cenário ilustrativo)....................... : R$ {custo_knn:,.2f}

    Árvore de Decisão (max_depth={resultado_modelagem['melhor_depth']}):
       Verdadeiros Positivos (churners corretamente identificados): {tp_tree}
       Falsos Positivos (cupom dado à toa)....................... : {fp_tree}
       Falsos Negativos (cliente perdido sem tentativa de retenção): {fn_tree}
       Custo estimado (cenário ilustrativo)....................... : R$ {custo_tree:,.2f}

    RACIOCÍNIO DE NEGÓCIO:
    Um Falso Positivo custa apenas o valor de um cupom de desconto que talvez
    nem fosse necessário -- um custo baixo, previsível e limitado. Já um Falso
    Negativo significa que o modelo disse "esse cliente vai ficar" para alguém
    que, na realidade, estava de saída: a empresa perde esse cliente em
    definitivo, sem qualquer tentativa de retenção, e ainda perde todo o valor
    futuro (LTV) que ele traria. Por isso, no contexto deste app de e-commerce,
    o Falso Negativo é estruturalmente mais caro que o Falso Positivo, o que
    torna o RECALL da classe Churn a métrica prioritária na escolha do modelo
    -- mesmo que isso signifique aceitar uma precisão um pouco menor (mais
    cupons "desperdiçados" em clientes que ficariam de qualquer forma).
    """)

    modelo_recomendado = "KNN" if custo_knn < custo_tree else "Árvore de Decisão"
    print(f"[6.3] VEREDITO FINAL: recomenda-se colocar em produção o modelo "
          f"'{modelo_recomendado}', por apresentar o menor custo total estimado "
          f"combinando Falsos Positivos e Falsos Negativos neste cenário ilustrativo.\n"
          f"      -> Antes de produtizar, os custos de FP/FN devem ser recalibrados "
          f"com números financeiros reais da empresa (ticket médio, custo do cupom, "
          f"margem, LTV do cliente) para validar se a conclusão se mantém.")


# ==============================================================================
# MAIN - executa as 6 fases em sequência
# ==============================================================================
def main():
    print("Iniciando pipeline preditivo de Churn...")
    print(f"Lendo dataset de: {DATA_PATH}")

    if not os.path.exists(DATA_PATH):
        # Falha rápida e com mensagem clara em vez de um traceback genérico do pandas,
        # caso o CSV não esteja na pasta esperada.
        raise FileNotFoundError(
            f"Arquivo '{DATA_PATH}' não encontrado. Coloque o CSV na mesma pasta do "
            f"script ou rode: python churn_pipeline.py caminho/para/o/arquivo.csv"
        )

    df = pd.read_csv(DATA_PATH)  # carrega o dataset bruto em um DataFrame do pandas

    df = fase1_eda(df) or df          # Fase 1 é só leitura/diagnóstico -- não transforma df, mas o padrão "or df" protege
                                       # o pipeline caso a função um dia passe a retornar algo
    df = fase2_limpeza(df)            # Fase 2 retorna o df limpo (duplicatas, nulos e outliers tratados)
    df = fase3_feature_engineering(df)  # Fase 3 retorna o df com cashback_por_pedido e OrderCount_Tenure

    fase1_5_analise_complementar(df)  # só lê/plota (não transforma df) -- roda aqui pois depende dos dados já limpos

    dados = fase4_prep_modelagem(df)                   # Fase 4 retorna um dicionário com os conjuntos prontos p/ modelagem
    resultado_modelagem = fase5_modelagem(dados)        # Fase 5 retorna os modelos treinados e as métricas de cada configuração
    fase6_avaliacao_negocio(dados, resultado_modelagem)  # Fase 6 imprime o relatório final e o veredito de negócio

    print("\n" + "=" * 78)
    print("PIPELINE CONCLUÍDO COM SUCESSO. Confira os gráficos na pasta 'outputs/'.")
    print("=" * 78)


if __name__ == "__main__":
    # Este bloco só executa quando o arquivo é rodado diretamente (python churn_pipeline.py),
    # e não quando ele é importado como módulo em outro script -- boa prática padrão em Python.
    main()
