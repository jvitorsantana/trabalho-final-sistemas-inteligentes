from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

validacao = StratifiedKFold(n_splits=10, shuffle=True, random_state=8122026)

metricas = ['accuracy', 'precision', 'recall', 'f1']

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

  print(f'accuracy: {accuracy_score(Y_teste, Y_previsto):.4f}')
  print(f'precision: {precision_score(Y_teste, Y_previsto):.4f}')
  print(f'recall: {recall_score(Y_teste, Y_previsto):.4f}')
  print(f'f1: {f1_score(Y_teste, Y_previsto):.4f}')
  print()
  print('matriz de confusão (linhas = real, colunas = previsto)')
  print(confusion_matrix(Y_teste, Y_previsto))

  return Y_previsto