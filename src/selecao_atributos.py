import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from dataset import X_treino, Y_treino, usar_selecao
from avaliacao import avaliar_modelo, salvar_busca, pasta_resultados

if usar_selecao:
  print('Defina usar_selecao = False no dataset.py antes de rodar a seleção de atributos.')
  exit()

informacao_mutua = mutual_info_classif(X_treino, Y_treino, discrete_features=True, random_state=8122026)
pontuacao_filtro = pd.Series(informacao_mutua, index=X_treino.columns)
ranking_filtro = list(pontuacao_filtro.sort_values(ascending=False).index)

arvore = DecisionTreeClassifier(random_state=8122026)
arvore.fit(X_treino, Y_treino)
pontuacao_embutido = pd.Series(arvore.feature_importances_, index=X_treino.columns)
ranking_embutido = list(pontuacao_embutido.sort_values(ascending=False).index)

print('Wrapper [seleção progressiva com Naive Bayes, leva cerca de 1 minuto]')
ranking_wrapper = []
atributos_restantes = list(X_treino.columns)

while len(atributos_restantes) > 0:
  melhor_f1 = 0
  melhor_atributo = None

  for atributo in atributos_restantes:
    colunas = ranking_wrapper + [atributo]
    resultados = avaliar_modelo(CategoricalNB(), X_treino[colunas] + 1, Y_treino, mostrar=False)
    f1 = resultados['test_f1'].mean()

    if f1 > melhor_f1:
      melhor_f1 = f1
      melhor_atributo = atributo

  ranking_wrapper.append(melhor_atributo)
  atributos_restantes.remove(melhor_atributo)

rankings = {
  'filtro': ranking_filtro,
  'wrapper': ranking_wrapper,
  'embutido': ranking_embutido
}

modelos = {
  'naive_bayes': CategoricalNB(),
  'knn': KNeighborsClassifier(n_neighbors=5, metric='manhattan'),
  'mlp': MLPClassifier(hidden_layer_sizes=(50,), learning_rate_init=0.01, max_iter=1000, random_state=8122026)
}

def avaliar_atributos(colunas):
  f1_modelos = {}

  for nome_modelo, modelo in modelos.items():
    X_avaliacao = X_treino[colunas]
    if nome_modelo == 'naive_bayes':
      X_avaliacao = X_avaliacao + 1

    resultados = avaliar_modelo(modelo, X_avaliacao, Y_treino, mostrar=False)
    f1_modelos[nome_modelo] = resultados['test_f1'].mean()

  return f1_modelos

def criar_linha(metodo, quantidade, f1_modelos):
  return {
    'metodo': metodo,
    'quantidade': quantidade,
    'f1_naive_bayes': f1_modelos['naive_bayes'],
    'f1_knn': f1_modelos['knn'],
    'f1_mlp': f1_modelos['mlp'],
    'f1_media': sum(f1_modelos.values()) / len(f1_modelos)
  }

busca = []

print()
print('Referência [todos os 30 atributos]')
f1_modelos = avaliar_atributos(list(X_treino.columns))
linha = criar_linha('todos', 30, f1_modelos)
busca.append(linha)
print(f"todos | 30 atributos | f1 médio: {linha['f1_media']:.4f}")

quantidades = [5, 10, 15, 20]

melhor_f1 = 0
melhor_metodo = None
melhor_quantidade = None

print()
print('Seleção [testando métodos e quantidades de atributos]')
for metodo, ranking in rankings.items():
  for quantidade in quantidades:
    f1_modelos = avaliar_atributos(ranking[:quantidade])
    linha = criar_linha(metodo, quantidade, f1_modelos)
    busca.append(linha)
    print(f"{metodo} | {quantidade} atributos | f1 médio: {linha['f1_media']:.4f}")

    if linha['f1_media'] > melhor_f1:
      melhor_f1 = linha['f1_media']
      melhor_metodo = metodo
      melhor_quantidade = quantidade

atributos_selecionados = rankings[melhor_metodo][:melhor_quantidade]

print()
print(f'Seleção -> melhor: {melhor_metodo} com {melhor_quantidade} atributos (f1 médio: {melhor_f1:.4f})')
print(atributos_selecionados)

print()
salvar_busca('selecao', busca)

caminho = f'{pasta_resultados}/selecao_rankings.csv'
pd.DataFrame(rankings, index=range(1, 31)).to_csv(caminho, index_label='posicao')
print(f'rankings salvos em {caminho}')

caminho = f'{pasta_resultados}/atributos_selecionados.csv'
pd.DataFrame({'atributo': atributos_selecionados}).to_csv(caminho, index=False)
print(f'atributos selecionados salvos em {caminho}')