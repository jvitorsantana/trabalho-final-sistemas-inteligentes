from sklearn.naive_bayes import CategoricalNB

from dataset import X_treino, Y_treino, X_teste, Y_teste
from avaliacao import avaliar_modelo, testar_modelo

X_treino_nb = X_treino + 1
X_teste_nb = X_teste + 1

modelo = CategoricalNB()

print('Naive Bayes [treino]')
avaliar_modelo(modelo, X_treino_nb, Y_treino)

print()
print('Naive Bayes [teste]')
testar_modelo(modelo, X_treino_nb, Y_treino, X_teste_nb, Y_teste)