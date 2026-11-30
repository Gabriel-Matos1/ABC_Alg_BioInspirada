import numpy as np
import pandas as pd
import time

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score


# =========================================================
# CONFIGURACAO
# =========================================================

K = 3
EXECUCOES = 30

# K-Means
MAX_ITER_KMEANS = 300

# ABC
NUM_ABELHAS = 20
MAX_ITER_ABC = 300
LIMIT = 100


# =========================================================
# DATASET
# =========================================================

iris = load_iris()

X = iris.data

scaler = StandardScaler()
X = scaler.fit_transform(X)


# =========================================================
# K-MEANS
# =========================================================

def kmeans(X, k, max_iter=300):

    n_samples, n_features = X.shape

    indices = np.random.choice(n_samples, k, replace=False)
    centroides = X[indices].copy()

    for _ in range(max_iter):

        distancias = np.linalg.norm(
            X[:, np.newaxis, :] - centroides[np.newaxis, :, :],
            axis=2
        )

        labels = np.argmin(distancias, axis=1)

        novos_centroides = centroides.copy()

        for cluster in range(k):

            pontos = X[labels == cluster]

            if len(pontos) > 0:
                novos_centroides[cluster] = np.mean(pontos, axis=0)

        if np.allclose(centroides, novos_centroides):
            break

        centroides = novos_centroides

    distancias = np.linalg.norm(
        X[:, np.newaxis, :] - centroides[np.newaxis, :, :],
        axis=2
    )

    labels = np.argmin(distancias, axis=1)

    return labels, centroides


# =========================================================
# ARTIFICIAL BEE COLONY (ABC)
# =========================================================

def abc(X, k, num_abelhas=20, max_iter=300, limit=100):

    n_samples, n_features = X.shape

    dimensao = k * n_features

    limites_min = np.min(X, axis=0)
    limites_max = np.max(X, axis=0)

    limites_min = np.tile(limites_min, k)
    limites_max = np.tile(limites_max, k)

    # Cada fonte de alimento representa K centroides

    fontes = np.random.uniform(
        limites_min,
        limites_max,
        size=(num_abelhas, dimensao)
    )

    tentativas = np.zeros(num_abelhas)

    def avaliar(solucao):

        centroides = solucao.reshape(k, n_features)

        distancias = np.linalg.norm(
            X[:, np.newaxis, :] -
            centroides[np.newaxis, :, :],
            axis=2
        )

        distancias_minimas = np.min(distancias, axis=1)

        inercia = np.sum(distancias_minimas ** 2)

        fitness = 1.0 / (1.0 + inercia)

        return fitness, inercia

    fitness = np.array([
        avaliar(solucao)[0]
        for solucao in fontes
    ])

    melhor_indice = np.argmax(fitness)

    melhor_solucao = fontes[melhor_indice].copy()
    melhor_fitness = fitness[melhor_indice]

    # Ciclo principal

    for _ in range(max_iter):

        # ---------------------------------------------
        # FASE DAS ABELHAS EMPREGADAS
        # ---------------------------------------------

        for i in range(num_abelhas):

            parceiro = np.random.choice(
                [j for j in range(num_abelhas) if j != i]
            )

            j = np.random.randint(dimensao)

            nova_solucao = fontes[i].copy()

            phi = np.random.uniform(-1, 1)

            nova_solucao[j] = (
                fontes[i][j] +
                phi * (fontes[i][j] - fontes[parceiro][j])
            )

            nova_solucao = np.clip(
                nova_solucao,
                limites_min,
                limites_max
            )

            novo_fitness, _ = avaliar(nova_solucao)

            if novo_fitness > fitness[i]:

                fontes[i] = nova_solucao
                fitness[i] = novo_fitness
                tentativas[i] = 0

            else:

                tentativas[i] += 1

        # ---------------------------------------------
        # FASE DAS ABELHAS OBSERVADORAS
        # ---------------------------------------------

        probabilidades = fitness / np.sum(fitness)

        for _ in range(num_abelhas):

            i = np.random.choice(
                num_abelhas,
                p=probabilidades
            )

            parceiro = np.random.choice(
                [j for j in range(num_abelhas) if j != i]
            )

            j = np.random.randint(dimensao)

            nova_solucao = fontes[i].copy()

            phi = np.random.uniform(-1, 1)

            nova_solucao[j] = (
                fontes[i][j] +
                phi * (fontes[i][j] - fontes[parceiro][j])
            )

            nova_solucao = np.clip(
                nova_solucao,
                limites_min,
                limites_max
            )

            novo_fitness, _ = avaliar(nova_solucao)

            if novo_fitness > fitness[i]:

                fontes[i] = nova_solucao
                fitness[i] = novo_fitness
                tentativas[i] = 0

            else:

                tentativas[i] += 1

        # ---------------------------------------------
        # FASE DAS ABELHAS ESCOTEIRAS
        # ---------------------------------------------

        for i in range(num_abelhas):

            if tentativas[i] >= limit:

                fontes[i] = np.random.uniform(
                    limites_min,
                    limites_max
                )

                fitness[i] = avaliar(fontes[i])[0]

                tentativas[i] = 0

        # ---------------------------------------------
        # ATUALIZAR MELHOR SOLUCAO
        # ---------------------------------------------

        indice = np.argmax(fitness)

        if fitness[indice] > melhor_fitness:

            melhor_fitness = fitness[indice]
            melhor_solucao = fontes[indice].copy()

    centroides = melhor_solucao.reshape(k, n_features)

    distancias = np.linalg.norm(
        X[:, np.newaxis, :] -
        centroides[np.newaxis, :, :],
        axis=2
    )

    labels = np.argmin(distancias, axis=1)

    return labels, centroides


# =========================================================
# EXPERIMENTO
# =========================================================

resultados = []

for execucao in range(EXECUCOES):

    # ---------------------------------------------
    # K-MEANS
    # ---------------------------------------------

    inicio = time.perf_counter()

    labels_kmeans, centroides_kmeans = kmeans(
        X,
        K,
        MAX_ITER_KMEANS
    )

    tempo_kmeans = time.perf_counter() - inicio

    silhouette_kmeans = silhouette_score(
        X,
        labels_kmeans
    )

    db_kmeans = davies_bouldin_score(
        X,
        labels_kmeans
    )

    resultados.append({
        "Execucao": execucao + 1,
        "Algoritmo": "K-Means",
        "Silhouette": silhouette_kmeans,
        "DBI": db_kmeans,
        "Tempo": tempo_kmeans
    })

    # ---------------------------------------------
    # ABC
    # ---------------------------------------------

    inicio = time.perf_counter()

    labels_abc, centroides_abc = abc(
        X,
        K,
        NUM_ABELHAS,
        MAX_ITER_ABC,
        LIMIT
    )

    tempo_abc = time.perf_counter() - inicio

    silhouette_abc = silhouette_score(
        X,
        labels_abc
    )

    db_abc = davies_bouldin_score(
        X,
        labels_abc
    )

    resultados.append({
        "Execucao": execucao + 1,
        "Algoritmo": "ABC",
        "Silhouette": silhouette_abc,
        "DBI": db_abc,
        "Tempo": tempo_abc
    })

    print(f"Execucao {execucao + 1}/{EXECUCOES} concluida")


# =========================================================
# RESULTADOS
# =========================================================

df = pd.DataFrame(resultados)

print("\nRESULTADOS DAS EXECUCOES")
print(df.to_string(index=False))


# =========================================================
# MEDIA E DESVIO PADRAO
# =========================================================

resumo = df.groupby("Algoritmo").agg(
    Silhouette_media=("Silhouette", "mean"),
    Silhouette_desvio=("Silhouette", "std"),
    DBI_media=("DBI", "mean"),
    DBI_desvio=("DBI", "std"),
    Tempo_medio=("Tempo", "mean"),
    Tempo_desvio=("Tempo", "std")
)

print("\nRESUMO")
print(resumo)


# =========================================================
# SALVAR RESULTADOS
# =========================================================

df.to_csv("resultados_execucoes.csv", index=False)

resumo.to_csv("resumo_resultados.csv")

print("\nArquivos salvos:")
print(" - resultados_execucoes.csv")
print(" - resumo_resultados.csv")

import matplotlib.pyplot as plt

metricas = [
    ("Silhouette", "Silhouette Score (maior é melhor)"),
    ("DBI", "Davies-Bouldin Index (menor é melhor)"),
    ("Tempo", "Tempo de execução (menor é melhor)")
]

for metrica, titulo in metricas:
    plt.figure(figsize=(10, 5))

    for algoritmo in ["K-Means", "ABC"]:
        dados = df[df["Algoritmo"] == algoritmo]

        plt.plot(
            dados["Execucao"],
            dados[metrica],
            marker="o",
            linestyle="-",
            label=algoritmo
        )

    plt.title(titulo)
    plt.xlabel("Execução")
    plt.ylabel(metrica)
    plt.xticks(range(1, EXECUCOES + 1))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{metrica}_linhas.png", dpi=300)
    plt.show()