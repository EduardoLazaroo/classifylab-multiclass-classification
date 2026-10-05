"""
Trabalho de Classificação Multiclasse

Atividade:
1. Selecionar 1 conjunto de dados com pelo menos 4 classes (Dry Bean Dataset - 7 classes).
2. Pré-processamento e divisão treino/teste (Holdout 80/20 estratificado).
3. Aplicar: Árvore de Decisão, Bagging, Boosting (AdaBoost) e Random Forest.
4. Avaliar qual gera o melhor modelo (usando F1-Score macro e Acurácia).
5. Otimização de hiperparâmetros no melhor modelo para verificar melhora.
6. Decomposição multiclasse em binários (OVA e OVO) usando Árvore de Decisão e comparar.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.metrics import accuracy_score, f1_score


def main():
    # -------------------------------------------------------------
    # 1. Carregamento e Pré-processamento dos Dados
    # -------------------------------------------------------------
    print("=" * 60)
    print("1. CARREGAMENTO E PRE-PROCESSAMENTO")
    print("=" * 60)

    dataset_path = os.path.join("data", "dataset.csv")
    df = pd.read_csv(dataset_path)

    print(f"Total de amostras: {df.shape[0]}")
    print(f"Total de atributos: {df.shape[1] - 1}")
    print(f"Valores nulos: {df.isnull().sum().sum()}")
    print(f"Classes ({df['Class'].nunique()}): {sorted(df['Class'].unique())}")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Codificação dos rótulos
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Divisão holdout 80% treino / 20% teste com estratificação
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Amostras de treino: {X_train.shape[0]}")
    print(f"Amostras de teste:  {X_test.shape[0]}")

    # -------------------------------------------------------------
    # 2. Treinamento e Avaliação dos Modelos Base
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("2. COMPARACAO DOS MODELOS BASE")
    print("=" * 60)

    modelos = {
        "Arvore de Decisao": DecisionTreeClassifier(random_state=42),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }

    resultados_base = []
    for nome, modelo in modelos.items():
        print(f"Treinando {nome}...")
        modelo.fit(X_train, y_train)
        preds = modelo.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        resultados_base.append({
            "Modelo": nome,
            "Acuracia": acc,
            "F1-Score (Macro)": f1
        })

    df_base = pd.DataFrame(resultados_base).set_index("Modelo")
    print("\nResultados no conjunto de teste:")
    print(df_base.round(4))

    melhor_modelo_nome = df_base["F1-Score (Macro)"].idxmax()
    melhor_f1 = df_base.loc[melhor_modelo_nome, "F1-Score (Macro)"]
    print(f"\nMelhor modelo selecionado: {melhor_modelo_nome} (F1 Macro = {melhor_f1:.4f})")

    # -------------------------------------------------------------
    # 3. Otimização de Hiperparâmetros no Melhor Modelo
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"3. AJUSTE DE HIPERPARAMETROS ({melhor_modelo_nome})")
    print("=" * 60)

    # Grid de hiperparametros para o Random Forest
    param_grid = {
        "n_estimators": [100, 150],
        "max_depth": [None, 15, 25],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(
        estimator=modelos[melhor_modelo_nome],
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1
    )
    print("Executando GridSearchCV (5-fold CV no conjunto de treino)...")
    grid.fit(X_train, y_train)

    print(f"Melhores hiperparametros encontrados: {grid.best_params_}")
    print(f"Melhor F1 Macro na validacao cruzada: {grid.best_score_:.4f}")

    # Avaliação do modelo otimizado no conjunto de teste
    melhor_estimador = grid.best_estimator_
    preds_otimizado = melhor_estimador.predict(X_test)

    acc_otimizado = accuracy_score(y_test, preds_otimizado)
    f1_otimizado = f1_score(y_test, preds_otimizado, average="macro")

    df_tuning = pd.DataFrame([
        {
            "Versao": f"{melhor_modelo_nome} (Padrao)",
            "Acuracia": df_base.loc[melhor_modelo_nome, "Acuracia"],
            "F1-Score (Macro)": df_base.loc[melhor_modelo_nome, "F1-Score (Macro)"]
        },
        {
            "Versao": f"{melhor_modelo_nome} (Otimizado)",
            "Acuracia": acc_otimizado,
            "F1-Score (Macro)": f1_otimizado
        }
    ]).set_index("Versao")

    print("\nComparativo Modelo Padrao vs Otimizado (Teste):")
    print(df_tuning.round(4))

    delta_f1 = f1_otimizado - df_base.loc[melhor_modelo_nome, "F1-Score (Macro)"]
    if abs(delta_f1) < 0.005:
        print("\nConclusao do ajuste: O desempenho se manteve praticamente o mesmo.")
        print("Os parametros padrao do Random Forest ja eram suficientes para atingir o teto de desempenho.")
    elif delta_f1 > 0:
        print(f"\nConclusao do ajuste: O modelo otimizado obteve melhora de +{delta_f1:.4f} no F1-Score.")
    else:
        print(f"\nConclusao do ajuste: O modelo padrao foi ligeiramente superior no teste (diferenca de {delta_f1:.4f}).")

    # -------------------------------------------------------------
    # 4. Decomposição Multiclasse em Binários: OVA vs OVO
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("4. DECOMPOSICAO MULTICLASSE (OVA vs OVO com Arvore de Decisao)")
    print("=" * 60)

    arvore_base = DecisionTreeClassifier(random_state=42)

    modelos_binarios = {
        "Arvore (Nativo)": arvore_base,
        "OVA (One-vs-Rest)": OneVsRestClassifier(arvore_base),
        "OVO (One-vs-One)": OneVsOneClassifier(arvore_base)
    }

    resultados_binarios = []
    for nome, modelo in modelos_binarios.items():
        print(f"Treinando {nome}...")
        modelo.fit(X_train, y_train)
        preds = modelo.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        resultados_binarios.append({
            "Estrategia": nome,
            "Acuracia": acc,
            "F1-Score (Macro)": f1
        })

    df_binarios = pd.DataFrame(resultados_binarios).set_index("Estrategia")
    print("\nResultados OVA vs OVO:")
    print(df_binarios.round(4))

    f1_ova = df_binarios.loc["OVA (One-vs-Rest)", "F1-Score (Macro)"]
    f1_ovo = df_binarios.loc["OVO (One-vs-One)", "F1-Score (Macro)"]

    print("\nConclusao da decomposicao:")
    if f1_ovo > f1_ova:
        print(f"A abordagem OVO se saiu melhor que OVA (F1 Macro: {f1_ovo:.4f} vs {f1_ova:.4f}).")
        print("Isso acontece porque o OVO treina classificadores par a par equilibrados, enquanto o OVA")
        print("cria problemas binarios muito desbalanceados (1 classe contra todas as outras juntas).")
    else:
        print(f"A abordagem OVA se saiu melhor que OVO (F1 Macro: {f1_ova:.4f} vs {f1_ovo:.4f}).")

    # -------------------------------------------------------------
    # 5. Salvar Tabelas de Resultados
    # -------------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    df_base.to_csv(os.path.join("results", "modelos_base.csv"))
    df_tuning.to_csv(os.path.join("results", "ajuste_hiperparametros.csv"))
    df_binarios.to_csv(os.path.join("results", "ova_vs_ovo.csv"))

    print("\n" + "=" * 60)
    print("Processamento concluido! Tabelas salvas na pasta 'results/'.")
    print("=" * 60)


if __name__ == "__main__":
    main()
