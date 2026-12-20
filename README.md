# ClassifyLab: Classificação Multiclasse e Decomposição Estruturada

![ClassifyLab: Classificação Multiclasse e Decomposição Estruturada](docs/thumbnail.webp)

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Dry_Bean_(UCI)-blue)](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
[![License](https://img.shields.io/badge/Licença-MIT-green)](LICENSE)

Repositório experimental para investigação empírica de classificação multiclasse supervisionada e comparação estruturada entre estratégias de decomposição binária (**One-vs-Rest / OVA** e **One-vs-One / OVO**) com árvores e ensembles.

> Contexto: trabalho acadêmico de Aprendizado de Máquina (classificação multiclasse supervisionada), desenvolvido em 2026.

## Sobre

Problemas com muitas classes podem ser resolvidos de duas formas: com algoritmos que tratam todas as classes de uma vez (como árvores de decisão e seus ensembles) ou decompondo o problema em vários classificadores binários. Este projeto compara as duas abordagens em um mesmo conjunto de dados real, com protocolo de avaliação fixo e reprodutível.

O pipeline em `main.py` faz, em sequência: carregamento e divisão estratificada 80/20, treino e comparação de quatro modelos (Árvore de Decisão, Bagging, AdaBoost e Random Forest), ajuste de hiperparâmetros do melhor modelo com `GridSearchCV` e, por fim, a comparação entre a árvore nativa multiclasse e as decomposições One-vs-Rest e One-vs-One. O critério principal é o **F1-Score macro**, que pesa igualmente todas as classes.

Todas as aleatoriedades usam `random_state=42`, e as tabelas finais são salvas em `results/` para consulta sem precisar reexecutar.

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3 |
| Modelagem | scikit-learn (DecisionTree, Bagging, AdaBoost, RandomForest, OneVsRest, OneVsOne, GridSearchCV) |
| Dados | pandas, NumPy |
| Dataset | Dry Bean Dataset (UCI) — `data/dataset.csv` |

---

## 📌 1. Visão Geral e Dataset

O estudo utiliza o **Dry Bean Dataset** (UCI Machine Learning Repository), contendo medidas geométricas e de forma extraídas de imagens de 7 variedades de sementes registradas em alta resolução.

- **Total de Amostras:** 13.611 registros (sem valores nulos).
- **Atributos Preditivos:** 16 características morfométricas (Área, Perímetro, Comp. Maior/Menor, Razão de Aspecto, Excentricidade, Área Convexa, Extensão, Solidez, Redondeza, Compacidade, Fatores de Forma 1 a 4).
- **Variedades / Classes (7):** `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`.
- **Estratégia de Validação:** Holdout estratificado 80/20 (10.888 treino / 2.723 teste independente).

---

## ⚙️ 2. Como Executar e Reproduzir

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/EduardoLazaroo/classifylab-multiclass-classification.git
   cd classifylab-multiclass-classification
   ```

2. **Crie um ambiente virtual e instale as dependências:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Execute o pipeline completo:**
   ```bash
   python main.py
   ```
   *O script gera os relatórios tabulares em `results/` e imprime a evolução em tempo real. A execução completa leva cerca de 2 minutos em um notebook comum (o `GridSearchCV` é a etapa mais demorada).*

   > Versões diferentes do scikit-learn podem alterar a terceira ou quarta casa decimal das métricas (por exemplo, F1 macro do Random Forest 0,9341 com scikit-learn 1.9.1 e 0,9325 com 1.10.0). As conclusões não mudam.

   Os gráficos em `evidencias/` são materiais de apoio gerados a partir desses resultados; o `main.py` produz apenas as tabelas CSV e o log no terminal.

---

## 📊 3. Resultados Experimentais Comprovados

> *Validação realizada em 12/10/2026 em ambiente Python 3.13 com Scikit-Learn 1.9.1.*

### 3.1. Comparação dos Modelos Base

Avaliação no conjunto de teste independente (2.723 amostras). O **F1-Score Macro** foi adotado como critério de desempate para penalizar desbalanceamentos entre variedades.

| Modelo Avaliado | Acurácia | F1-Score (Macro) | Diagnóstico |
| :--- | :---: | :---: | :--- |
| Árvore de Decisão | 89,17% | 0,9085 | Modelo base; rápido e interpretável, suscetível a variância |
| Bagging (Árvore) | 91,59% | 0,9286 | Redução expressiva de variância por agregação bootstrap |
| AdaBoost | 84,32% | 0,8305 | Sensível a sobreposição morfológica entre classes |
| **Random Forest** | **92,18%** | **0,9341** | **Melhor generalização global e robustez** |

![Comparativo Modelos Base](evidencias/comparativo_modelos_base.png)

---

### 3.2. Otimização de Hiperparâmetros (Random Forest)

Aplicou-se `GridSearchCV` com 5-fold cross-validation sobre o conjunto de treino variando `max_depth` [None, 15, 25], `min_samples_split` [2, 5] e `n_estimators` [100, 150] (grade definida em `main.py`).

- **Melhor configuração encontrada:** `{'max_depth': 25, 'min_samples_split': 5, 'n_estimators': 150}`
- **F1 Macro no Cross-Validation:** 0,9367
- **F1 Macro no Teste:** 0,9323 (Acurácia 91,99%)
- **Conclusão:** O ganho prático em relação aos hiperparâmetros padrão do Scikit-Learn (0,9341) foi nulo, comprovando que o Random Forest padrão já atinge o teto empírico do conjunto.

---

### 3.3. Decomposição Multiclasse: OVO vs OVA

Fixando a Árvore de Decisão (`DecisionTreeClassifier`) como estimador base para isolar o impacto da estratégia de particionamento de classes:

| Estratégia de Decomposição | Acurácia | F1-Score (Macro) | Subproblemas Treinados |
| :--- | :---: | :---: | :--- |
| Árvore (Nativo Multiclasse) | 89,17% | 0,9085 | 1 modelo (cortes multiclasse em cada nó) |
| OVA / OvR (One-vs-Rest) | 86,78% | 0,8807 | 7 classificadores (1 classe vs 6 agrupadas) |
| **OVO / OvO (One-vs-One)** | **89,61%** | **0,9139** | **21 classificadores par a par (votação)** |

![Comparativo Decomposição](evidencias/comparativo_decomposicao.png)

**Por que o OVO supera o OVA?**  
No OVA, o agrupamento das 6 classes restantes cria um problema binário fortemente desbalanceado (proporção ~1:6), enviesando os limiares de corte da árvore. O OVO divide o espaço em pares balanceados (K*(K-1)/2 = 21 modelos), gerando fronteiras locais mais limpas e superando até mesmo a árvore nativa.

---

### 3.4. Matriz de Confusão

![Matriz de Confusão](evidencias/matriz_confusao_random_forest.png)

A análise detalhada da matriz de confusão demonstra discriminação praticamente perfeita na classe `BOMBAY` (alta separabilidade dimensional), enquanto a sobreposição residual ocorre entre `DERMASON` e `SIRA` devido à similaridade de excentricidade e compacidade.

---

## 📁 4. Estrutura do Repositório

```text
classifylab-multiclass-classification/
├── data/
│   └── dataset.csv                               # Base de dados original Dry Bean
├── evidencias/                                   # Evidências geradas pela execução real
│   ├── comparativo_modelos_base.png
│   ├── comparativo_decomposicao.png
│   ├── matriz_confusao_random_forest.png
│   └── log_execucao_real.txt                     # Log completo dos experimentos
├── results/
│   ├── modelos_base.csv                          # Métricas dos 4 algoritmos
│   ├── ajuste_hiperparametros.csv                # Comparativo padrão vs otimizado
│   └── ova_vs_ovo.csv                            # Resultados de decomposição
├── ClassifyLab_Relatorio_Publicacao.docx         # Relatório executivo editorial em Word
├── APRESENTACAO.md                               # Pitch de portfólio e proposta editorial
├── main.py                                       # Pipeline executável de ponta a ponta
├── requirements.txt                              # Manifesto de dependências
└── README.md                                     # Documentação técnica completa
```

---

## 📄 5. Material de Publicação e Portfólio

O documento editorial completo com diagramas, tabelas formatadas e guia de publicação para redes e artigos está disponível no arquivo [`ClassifyLab_Relatorio_Publicacao.docx`](ClassifyLab_Relatorio_Publicacao.docx) na raiz deste repositório. O texto de apresentação para portfólio está em [`APRESENTACAO.md`](APRESENTACAO.md).

---

## Autor

**Eduardo Lázaro** — [GitHub](https://github.com/EduardoLazaroo) · [LinkedIn](https://www.linkedin.com/in/eduardo-lazaroo/)

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
