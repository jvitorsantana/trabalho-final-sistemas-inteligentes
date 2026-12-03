import os

import pandas as pd
from dataset import usar_selecao
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

validacao = StratifiedKFold(n_splits=10, shuffle=True, random_state=8122026)

metricas = ['accuracy', 'precision', 'recall', 'f1']

if usar_selecao:
  pasta_resultados = 'resultados/com_selecao'
else:
  pasta_resultados = 'resultados'

def avaliar_modelo(modelo, X, Y, mostrar=True):
  resultados = cross_validate(modelo, X, Y, cv=validacao, scoring=metricas)

  if mostrar:
    for metrica in metricas:
      valores = resultados['test_' + metrica]
      print(f'{metrica}: {valores.mean():.4f} (+/- {valores.std():.4f})')

  return resultados

def testar_modelo(modelo, X_treino, Y_treino, X_teste, Y_teste):
  modelo.fit(X_treino, Y_treino)
  Y_previsto = modelo.predict(X_teste)

  resultados = {
    'accuracy': accuracy_score(Y_teste, Y_previsto),
    'precision': precision_score(Y_teste, Y_previsto),
    'recall': recall_score(Y_teste, Y_previsto),
    'f1': f1_score(Y_teste, Y_previsto)
    }

  for metrica in metricas:
    print(f'{metrica}: {resultados[metrica]:.4f}')

  print()
  print('matriz de confusão (linhas = real, colunas = previsto)')
  print(confusion_matrix(Y_teste, Y_previsto))

  return resultados

def salvar_metricas(nome_modelo, resultados_validacao, resultados_teste):
  linhas = []

  for metrica in metricas:
    valores = resultados_validacao['test_' + metrica]
    linhas.append({
      'metrica': metrica,
      'validacao_media': valores.mean(),
      'validacao_desvio': valores.std(),
      'teste': resultados_teste[metrica]
    })

    os.makedirs(pasta_resultados, exist_ok=True)
    caminho = f'{pasta_resultados}/{nome_modelo}_metricas.csv'
    pd.DataFrame(linhas).round(4).to_csv(caminho, index=False)

def salvar_busca(nome_modelo, busca):
  os.makedirs(pasta_resultados, exist_ok=True)
  caminho = f'{pasta_resultados}/{nome_modelo}_busca.csv'
  pd.DataFrame(busca).round(4).to_csv(caminho, index=False)
  