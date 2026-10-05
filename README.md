# Trabalho: Classificação Multiclasse

Repositório da atividade de classificação multiclasse e comparação de estratégias de decomposição binária (OVA e OVO).

## Dataset
- **Base utilizada:** Dry Bean Dataset
- **Instâncias:** 13.611
- **Atributos:** 16 características morfológicas
- **Classes (7):** BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA

## Como Executar
1. Instalar dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Executar o script principal:
   ```bash
   python main.py
   ```

## Etapas e Resultados

### 1. Comparação dos Modelos Base
Divisão dos dados em 80% treino e 20% teste com estratificação. Foram avaliados 4 algoritmos:
- Árvore de Decisão
- Bagging (com Árvore de Decisão)
- AdaBoost (Boosting)
- Random Forest

**Métricas no conjunto de teste:**

| Modelo | Acurácia | F1-Score (Macro) |
|---|:---:|:---:|
| Árvore de Decisão | 0.8917 | 0.9085 |
| Bagging | 0.9159 | 0.9286 |
| AdaBoost | 0.8432 | 0.8305 |
| **Random Forest** | **0.9218** | **0.9341** |

*Melhor modelo:* **Random Forest**, com o maior F1-Score (0.9341).

---

### 2. Ajuste de Hiperparâmetros
Foi aplicado `GridSearchCV` com 5-fold cross-validation no conjunto de treino sobre o Random Forest:
- `n_estimators`: [100, 150]
- `max_depth`: [None, 15, 25]
- `min_samples_split`: [2, 5]

**Comparação no teste (Padrão vs Otimizado):**

| Versão | Acurácia | F1-Score (Macro) |
|---|:---:|:---:|
| Random Forest (Padrão) | 0.9218 | 0.9341 |
| Random Forest (Otimizado) | 0.9199 | 0.9323 |

*Conclusão:* O desempenho no conjunto de teste praticamente se manteve o mesmo (diferença desprezível de 0.001 no F1). A configuração padrão do Random Forest no scikit-learn já alcança um desempenho muito próximo do ideal para essa base.

---

### 3. Decomposição Multiclasse: OVA vs OVO
Utilizando a **Árvore de Decisão** (`DecisionTreeClassifier`) como estimador base:
- **OVA (One-vs-Rest):** Cria 7 classificadores binários (1 classe contra todas as demais).
- **OVO (One-vs-One):** Cria 21 classificadores binários (pares de classes).

**Resultados no teste:**

| Estratégia | Acurácia | F1-Score (Macro) |
|---|:---:|:---:|
| Árvore (Nativo) | 0.8917 | 0.9085 |
| OVA (One-vs-Rest) | 0.8678 | 0.8807 |
| **OVO (One-vs-One)** | **0.8961** | **0.9139** |

*Conclusão:* A abordagem **OVO** se saiu melhor que a OVA (F1-Score de 0.9139 contra 0.8807). No OVA, cada árvore lida com classes muito desbalanceadas (1 variedade contra 6 agrupadas), o que prejudica os cortes da árvore. O OVO divide em pares equilibrados e decide por votação, obtendo resultado superior inclusive ao da árvore multiclasse nativa.

## Estrutura do Projeto
```text
classifylab-multiclass-classification/
├── data/
│   └── dataset.csv
├── results/
│   ├── modelos_base.csv
│   ├── ajuste_hiperparametros.csv
│   └── ova_vs_ovo.csv
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```
