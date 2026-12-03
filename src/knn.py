from sklearn.neighbors import KNeighborsClassifier

from dataset import X_treino, Y_treino, X_teste, Y_teste
from avaliacao import avaliar_modelo, testar_modelo

valores_k = [1, 3, 5, 7, 9, 11, 15]
distancias = ['euclidean', 'manhattan']

melhor_f1 = 0
melhor_k = None
melhor_distancia = None

print('KNN [testando valores de k e distâncias]')

for distancia in distancias:
  for k in valores_k:
    modelo = KNeighborsClassifier(n_neighbors=k, metric=distancia)
    resultados = avaliar_modelo(modelo, X_treino, Y_treino, mostrar=False)
    f1 = resultados['test_f1'].mean()
    print(f'{distancia} | k = {k} | f1: {f1:.4f}')

    if f1 > melhor_f1:
      melhor_f1 = f1
      melhor_k = k
      melhor_distancia = distancia

print()
print(f'KNN -> melhor config: k = {melhor_k}, distância = {melhor_distancia}')
modelo = KNeighborsClassifier(n_neighbors=melhor_k, metric=melhor_distancia)

print()
print('KNN [validação cruzada no treino]')
avaliar_modelo(modelo, X_treino, Y_treino)

print()
print('KNN [no conjunto de testes]')
testar_modelo(modelo, X_treino, Y_treino, X_teste, Y_teste)