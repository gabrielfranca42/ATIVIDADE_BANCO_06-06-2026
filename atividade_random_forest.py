import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, f1_score

def main():
    print("Iniciando Atividade Prática: Machine Learning com Random Forest - Previsão de Doença Cardíaca")
    print("-" * 80)
    
    # -------------------------------------------------------------------------
    # Parte 1: Importação e Exploração de Dados
    # -------------------------------------------------------------------------
    print("\nParte 1: Carregando e Limpando os Dados...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    df = pd.read_csv(url, names=columns, na_values='?')
    
    df = df.dropna()
    df['target'] = (df['target'] > 0).astype(int) # Binarizando o target (0 = saudável, 1 = doente)
    
    print("Primeiras linhas do dataset:")
    print(df.head())
    
    # Gráficos (serão exibidos e irão pausar a execução até serem fechados)
    print("\nGerando gráficos de exploração (feche cada janela para continuar o script)...")
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='age', hue='target', kde=True, multiple='stack')
    plt.title('Distribuição de Idade por Diagnóstico de Doença Cardíaca')
    plt.xlabel('Idade')
    plt.ylabel('Contagem')
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='target', y='chol')
    plt.title('Níveis de Colesterol por Diagnóstico')
    plt.xlabel('Doença Cardíaca (0 = Não, 1 = Sim)')
    plt.ylabel('Colesterol')
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.countplot(data=df, x='sex', hue='target')
    plt.title('Incidência por Gênero')
    plt.xlabel('Gênero (0 = Feminino, 1 = Masculino)')
    plt.ylabel('Contagem')
    plt.show()
    
    # -------------------------------------------------------------------------
    # Parte 2: Pré-processamento
    # -------------------------------------------------------------------------
    print("\nParte 2: Pré-processamento dos Dados...")
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Stratify é usado para manter a proporção da classe
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Divisão e normalização concluídas.")
    
    # -------------------------------------------------------------------------
    # Parte 3: Modelagem e Avaliação
    # -------------------------------------------------------------------------
    print("\nParte 3: Treinando o Modelo Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    rf_scaled = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_scaled.fit(X_train_scaled, y_train)
    y_pred_scaled = rf_scaled.predict(X_test_scaled)
    
    print(f"Acurácia sem normalização: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Acurácia com normalização: {accuracy_score(y_test, y_pred_scaled):.4f}")
    
    print("\nTestando diferentes n_estimators (feche o gráfico para continuar)...")
    n_est_list = [10, 50, 100, 200, 500]
    f1_scores = []
    for n in n_est_list:
        modelo_teste = RandomForestClassifier(n_estimators=n, random_state=42)
        modelo_teste.fit(X_train, y_train)
        f1_scores.append(f1_score(y_test, modelo_teste.predict(X_test)))
        
    plt.figure(figsize=(8, 6))
    plt.plot(n_est_list, f1_scores, marker='o')
    plt.xlabel('n_estimators')
    plt.ylabel('F1-Score')
    plt.title('Impacto do n_estimators no F1-Score')
    plt.grid(True)
    plt.show()
    
    y_proba = rf.predict_proba(X_test)[:, 1]
    print("\nRelatório de Classificação (Modelo base):")
    print(classification_report(y_test, y_pred))
    print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.4f}")
    
    print("\nExibindo Matriz de Confusão...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Matriz de Confusão')
    plt.xlabel('Previsto')
    plt.ylabel('Real')
    plt.show()

    # -------------------------------------------------------------------------
    # Parte 4: Interpretação e Otimização
    # -------------------------------------------------------------------------
    print("\nParte 4: Importância das Features e Grid Search...")
    importancias = pd.DataFrame({
        'feature': X.columns,
        'importancia': rf.feature_importances_
    }).sort_values('importancia', ascending=False)
    
    print("Top 5 Features Mais Importantes:")
    print(importancias.head(5))
    
    plt.figure(figsize=(10,6))
    sns.barplot(x='importancia', y='feature', data=importancias)
    plt.title('Importância das Features')
    plt.show()
    
    print("\nExecutando GridSearchCV para otimização de hiperparâmetros (pode demorar alguns segundos)...")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': [2, 5, 10]
    }
    
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    print("Melhores parâmetros encontrados:", grid.best_params_)
    best_rf = grid.best_estimator_
    print(f"F1-Score (Teste) do modelo otimizado: {f1_score(y_test, best_rf.predict(X_test)):.4f}")

    # -------------------------------------------------------------------------
    # Parte 5: Aplicação Prática
    # -------------------------------------------------------------------------
    print("\nParte 5: Predição para Novos Pacientes...")
    novos_dados = pd.DataFrame({
        'age': [58, 42, 67],
        'sex': [1, 0, 1],
        'cp': [3, 2, 4],
        'trestbps': [140, 120, 160],
        'chol': [250, 190, 280],
        'fbs': [0, 0, 1],
        'restecg': [0, 1, 2],
        'thalach': [145, 175, 110],
        'exang': [1, 0, 1],
        'oldpeak': [2.5, 0.0, 3.5],
        'slope': [2, 1, 3],
        'ca': [2, 0, 3],
        'thal': [7, 3, 7]
    }, index=['João', 'Maria', 'Carlos'])
    
    probs = best_rf.predict_proba(novos_dados)[:, 1]
    novos_dados['Probabilidade_Doenca(%)'] = np.round(probs * 100, 2)
    
    print("\nResultados para novos pacientes:")
    print(novos_dados[['Probabilidade_Doenca(%)']])
    print("\nProcessamento finalizado com sucesso!")

if __name__ == "__main__":
    main()
