from sklearn.neural_network import MLPClassifier

from dataset import X_treino, X_teste, Y_treino, Y_teste
from avaliacao import avaliar_modelo, testar_modelo, salvar_metricas, salvar_busca

camadas_ocultas = [(10,), (50,), (100,), (50, 25)]
taxas_aprendizado = [0.001, 0.01, 0.05, 0.5]

melhor_f1 = 0
melhor_camadas = None
melhor_taxa = None
busca = []

print('MLP [testa camadas ocultas e taxas de aprendizado]')
for camadas in camadas_ocultas:
  for taxa in taxas_aprendizado:
    modelo = MLPClassifier(
      hidden_layer_sizes=camadas,
      learning_rate_init=taxa,
      max_iter=1000,
      random_state=8122026
    )

    resultados = avaliar_modelo(modelo, X_treino, Y_treino, mostrar=False)
    f1 = resultados['test_f1'].mean()
    print(f'camadas= {camadas} | taxa= {taxa} | f1: {f1:.4f}')

    busca.append({
      'camadas': str(camadas),
      'taxa': taxa,
      'f1_media': f1,
      'f1_desvio': resultados['test_f1'].std()
    })

    if f1 > melhor_f1:
      melhor_f1 = f1
      melhor_camadas = camadas
      melhor_taxa = taxa

print()
print(f'MLP -> melhor config: camadas = {melhor_camadas}, taxa = {melhor_taxa}')

modelo = MLPClassifier(
  hidden_layer_sizes=melhor_camadas,
  learning_rate_init=melhor_taxa,
  max_iter=1000,
  random_state=8122026
)

print()
print('MLP [validação cruzada no treino]')
resultados_validacao = avaliar_modelo(modelo, X_treino, Y_treino)

print()
print('MLP [teste]')
resultados_teste = testar_modelo(modelo, X_treino, Y_treino, X_teste, Y_teste)

salvar_busca('mlp', busca)
salvar_metricas('mlp', resultados_validacao, resultados_teste)