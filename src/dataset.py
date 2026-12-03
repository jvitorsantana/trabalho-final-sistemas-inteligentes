import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

pishing_websites = fetch_ucirepo(id=327)
X = pishing_websites.data.features
Y = pishing_websites.data.targets

dados = pd.concat([X, Y], axis=1)
total_original = len(dados)
dados = dados.drop_duplicates()
total_sem_duplicatas = len(dados)

X = dados.drop(columns=['result'])
Y = dados['result']

Y = (Y == -1).astype(int)

X_treino, X_teste, Y_treino, Y_teste = train_test_split(
  X, Y, test_size=0.2, stratify=Y, random_state=8122026
)