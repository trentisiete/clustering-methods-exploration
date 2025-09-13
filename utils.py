# =============================================================================
# Imports
# =============================================================================
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.neighbors import KernelDensity
from sklearn.metrics import (silhouette_score, silhouette_samples,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import KernelPCA
from sklearn.ensemble import RandomForestClassifier

from fcmeans import FCM
from fcmeans import FCM as fcm_predict
from scipy.spatial.distance import euclidean
from scipy.optimize import linear_sum_assignment
from permetrics import ClusteringMetric

from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, make_scorer)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import Normalizer, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# =============================================================================
# Funciones definidas en el Notebook
# =============================================================================

def clustering_evaluation(X_blobs, X_circles, X_moons):
    """
    Entrena tres modelos de clustering (FCM, GMM y Spectral Clustering) en tres
    datasets (blobs, circles, moons) para números de clusters de 2 a 8. Calcula
    las métricas (Silhouette, Davies-Bouldin y Dunn) y genera gráficas comparativas.
    
    Retorna:
      - df_metrics: DataFrame con las métricas calculadas.
      - predictions: diccionario con las etiquetas predichas para cada dataset, 
        modelo y número de clusters.
    """
    predictions = {
        'blobs': {'fuzzy_k_means': {}, 'gmm': {}, 'spectral_clustering': {}},
        'circles': {'fuzzy_k_means': {}, 'gmm': {}, 'spectral_clustering': {}},
        'moons': {'fuzzy_k_means': {}, 'gmm': {}, 'spectral_clustering': {}}
    }
    datasets = {'blobs': X_blobs, 'circles': X_circles, 'moons': X_moons}

    for n_clusters in range(2, 9):
        for dataset_name, X in datasets.items():
            # Fuzzy C-Means
            fcm_model = FCM(n_clusters=n_clusters)
            fcm_model.fit(X)
            predictions[dataset_name]['fuzzy_k_means'][n_clusters] = fcm_model.predict(X)

            # Gaussian Mixture Model
            gmm_model = GaussianMixture(n_components=n_clusters, random_state=42)
            gmm_model.fit(X)
            predictions[dataset_name]['gmm'][n_clusters] = gmm_model.predict(X)

            # Spectral Clustering
            if dataset_name == 'blobs':
                sc = SpectralClustering(n_clusters=n_clusters, affinity='rbf', random_state=123)
            else:
                sc = SpectralClustering(n_clusters=n_clusters, eigen_solver="arpack",
                                        affinity="nearest_neighbors", random_state=123)
            predictions[dataset_name]['spectral_clustering'][n_clusters] = sc.fit_predict(X)

    metrics_data = []
    for dataset_name, models in predictions.items():
        X = datasets[dataset_name]
        for model_name, clusters_dict in models.items():
            for n_clusters, labels in clusters_dict.items():
                sil = silhouette_score(X, labels)
                db = davies_bouldin_score(X, labels)
                dunn = ClusteringMetric(X=X, y_pred=labels).dunn_index()
                metrics_data.append({
                    'dataset': dataset_name,
                    'model': model_name,
                    'n_clusters': n_clusters,
                    'silhouette': sil,
                    'davies_bouldin': db,
                    'dunn': dunn
                })

    df_metrics = pd.DataFrame(metrics_data)

    # Configuración y graficación de las métricas
    sns.set(style="whitegrid")
    metrics_list = ['silhouette', 'davies_bouldin', 'dunn']
    dataset_names = ['blobs', 'circles', 'moons']

    def get_best_point(df, metric):
        if metric in ['silhouette', 'dunn']:
            best_row = df.loc[df[metric].idxmax()]
        elif metric == 'davies_bouldin':
            best_row = df.loc[df[metric].idxmin()]
        return best_row['n_clusters'], best_row[metric]

    for dataset_name in dataset_names:
        df_dataset = df_metrics[df_metrics['dataset'] == dataset_name]
        fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True)
        fig.suptitle(f"Métricas de calidad para: {dataset_name.capitalize()}", fontsize=18, y=1.05)
        for i, metric in enumerate(metrics_list):
            ax = axes[i]
            for model in df_dataset['model'].unique():
                df_model = df_dataset[df_dataset['model'] == model]
                ax.plot(df_model['n_clusters'], df_model[metric], marker='o',
                        label=model, linewidth=2)
                best_n, best_val = get_best_point(df_model, metric)
                ax.plot(best_n, best_val, marker='*', markersize=15, color='black')
            ax.set_title(metric.capitalize(), fontsize=14)
            ax.set_xlabel("Número de Clústeres", fontsize=12)
            ax.set_ylabel(metric.capitalize(), fontsize=12)
            ax.tick_params(labelsize=10)
            ax.legend(fontsize=10, loc='best')
            ax.grid(True)
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.show()

    return df_metrics, predictions


def evaluate_clustering_results(X_blobs, X_circles, X_moons,
                                clusters_blobs=3, clusters_circles=2, clusters_moons=2):
    """
    Evalúa el clustering en tres datasets usando FCM, GMM y Spectral Clustering con
    números de clusters especificados. Calcula métricas de calidad y retorna un
    DataFrame con las mismas, además de las etiquetas predichas.
    
    Retorna:
      - df_metrics: DataFrame con las métricas.
      - predictions_blobs, predictions_circles, predictions_moons: etiquetas para cada dataset.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import SpectralClustering

    # Fuzzy C-Means para cada dataset
    fcm_blobs = FCM(n_clusters=clusters_blobs)
    fcm_blobs.fit(X_blobs)
    labels_fcm = fcm_blobs.predict(X_blobs)

    fcm_circles = FCM(n_clusters=clusters_circles)
    fcm_circles.fit(X_circles)
    labels_fcm_circles = fcm_circles.predict(X_circles)

    fcm_moons = FCM(n_clusters=clusters_moons)
    fcm_moons.fit(X_moons)
    labels_fcm_moons = fcm_moons.predict(X_moons)

    # Gaussian Mixture Models
    gm_blobs = GaussianMixture(n_components=clusters_blobs, random_state=42)
    gm_blobs.fit(X_blobs)
    labels_gmm = gm_blobs.predict(X_blobs)

    gm_circles = GaussianMixture(n_components=clusters_circles, random_state=42)
    gm_circles.fit(X_circles)
    labels_gmm_circles = gm_circles.predict(X_circles)

    gm_moons = GaussianMixture(n_components=clusters_moons, random_state=42)
    gm_moons.fit(X_moons)
    labels_gmm_moons = gm_moons.predict(X_moons)

    # Spectral Clustering
    sc_blobs = SpectralClustering(n_clusters=clusters_blobs, affinity='rbf', random_state=123)
    labels_sc = sc_blobs.fit_predict(X_blobs)

    sc_circles = SpectralClustering(n_clusters=clusters_circles, eigen_solver="arpack",
                                    affinity="nearest_neighbors", random_state=123)
    labels_sc_circles = sc_circles.fit_predict(X_circles)

    sc_moons = SpectralClustering(n_clusters=clusters_moons, eigen_solver="arpack",
                                  affinity="nearest_neighbors", random_state=123)
    labels_sc_moons = sc_moons.fit_predict(X_moons)

    predictions_blobs = {
        'fuzzy_k_means': labels_fcm,
        'gmm': labels_gmm,
        'spectral_clustering': labels_sc
    }
    predictions_circles = {
        'fuzzy_k_means': labels_fcm_circles,
        'gmm': labels_gmm_circles,
        'spectral_clustering': labels_sc_circles
    }
    predictions_moons = {
        'fuzzy_k_means': labels_fcm_moons,
        'gmm': labels_gmm_moons,
        'spectral_clustering': labels_sc_moons
    }

    metrics_data = []
    for model_name, labels in predictions_blobs.items():
        sil = silhouette_score(X_blobs, labels)
        db = davies_bouldin_score(X_blobs, labels)
        dunn = ClusteringMetric(X=X_blobs, y_pred=labels).dunn_index()
        metrics_data.append({
            'dataset': 'blobs',
            'model': model_name,
            'n_clusters': clusters_blobs,
            'silhouette': sil,
            'davies_bouldin': db,
            'dunn': dunn
        })
    for model_name, labels in predictions_circles.items():
        sil = silhouette_score(X_circles, labels)
        db = davies_bouldin_score(X_circles, labels)
        dunn = ClusteringMetric(X=X_circles, y_pred=labels).dunn_index()
        metrics_data.append({
            'dataset': 'circles',
            'model': model_name,
            'n_clusters': clusters_circles,
            'silhouette': sil,
            'davies_bouldin': db,
            'dunn': dunn
        })
    for model_name, labels in predictions_moons.items():
        sil = silhouette_score(X_moons, labels)
        db = davies_bouldin_score(X_moons, labels)
        dunn = ClusteringMetric(X=X_moons, y_pred=labels).dunn_index()
        metrics_data.append({
            'dataset': 'moons',
            'model': model_name,
            'n_clusters': clusters_moons,
            'silhouette': sil,
            'davies_bouldin': db,
            'dunn': dunn
        })
    df_metrics = pd.DataFrame(metrics_data)
    return df_metrics, predictions_blobs, predictions_circles, predictions_moons


def clustering_classification_error(y_true, y_pred):
    """
    Calcula el error de clasificación de un modelo de clustering usando el algoritmo húngaro.
    
    Retorna la proporción de etiquetas incorrectas tras la asignación óptima.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    D = max(y_pred.max(), y_true.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=np.int64)
    for i in range(len(y_true)):
        cost_matrix[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(cost_matrix.max() - cost_matrix)
    total_correct = cost_matrix[row_ind, col_ind].sum()
    return 1 - total_correct / len(y_true)


def compute_classification_errors(predictions, y_blobs, y_circles, y_moons):
    """
    Calcula el error de clasificación para cada modelo en los datasets (blobs, circles, moons)
    para un número específico de clusters:
      - blobs: 3 clusters, circles y moons: 2 clusters.
    
    Retorna un DataFrame con las columnas: 'dataset', 'model', 'n_clusters',
    'classification_error'.
    """
    true_labels = {'blobs': y_blobs, 'circles': y_circles, 'moons': y_moons}
    required_nclusters = {'blobs': 3, 'circles': 2, 'moons': 2}
    error_data = []
    for dataset_name, models in predictions.items():
        y_true = true_labels[dataset_name]
        req_n = required_nclusters[dataset_name]
        for model_name, clusters_dict in models.items():
            if req_n in clusters_dict:
                y_pred = clusters_dict[req_n]
                err = clustering_classification_error(y_true, y_pred)
                error_data.append({
                    'dataset': dataset_name,
                    'model': model_name,
                    'n_clusters': req_n,
                    'classification_error': err
                })
            else:
                print(f"Advertencia: No se encontró n_clusters = {req_n} en {dataset_name} para {model_name}.")
    return pd.DataFrame(error_data)


def transform_and_cluster_moons(X_moons, y_moons):
    """
    Transforma el dataset 'make_moons' mediante Kernel PCA y aplica GMM para clustering.
    
    Genera una figura con 4 subplots:
      1. Dataset original (etiquetas verdaderas).
      2. Dataset transformado (Kernel PCA) con etiquetas verdaderas.
      3. Dataset original coloreado según GMM (mostrando el error de clasificación).
      4. Dataset transformado con las etiquetas de clustering.
    
    Retorna el error de clasificación del modelo GMM sobre el dataset transformado.
    """
    kpca = KernelPCA(n_components=2, kernel='rbf', gamma=15, random_state=42)
    X_kpca = kpca.fit_transform(X_moons)
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(X_kpca)
    labels_gmm = gmm.predict(X_kpca)
    error = clustering_classification_error(y_moons, labels_gmm)
    
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    axes[0].scatter(X_moons[:, 0], X_moons[:, 1], c=y_moons, cmap='viridis', s=30)
    axes[0].set_title("Dataset make_moons (original)")
    axes[0].set_xlabel("X1")
    axes[0].set_ylabel("X2")
    axes[0].axis('equal')
    
    axes[1].scatter(X_kpca[:, 0], X_kpca[:, 1], c=y_moons, cmap='viridis', s=30)
    axes[1].set_title("Después de Kernel PCA")
    axes[1].set_xlabel("Componente 1")
    axes[1].set_ylabel("Componente 2")
    axes[1].axis('equal')
    
    axes[2].scatter(X_moons[:, 0], X_moons[:, 1], c=labels_gmm, cmap='viridis', s=30)
    axes[2].set_title(f"Clusters GMM en original\nError: {error:.3f}")
    axes[2].set_xlabel("X1")
    axes[2].set_ylabel("X2")
    axes[2].axis('equal')
    
    axes[3].scatter(X_kpca[:, 0], X_kpca[:, 1], c=labels_gmm, cmap='viridis', s=30)
    axes[3].set_title("Clusters GMM en transformado")
    axes[3].set_xlabel("Componente 1")
    axes[3].set_ylabel("Componente 2")
    axes[3].axis('equal')
    
    plt.tight_layout()
    plt.show()
    return error


def transform_and_cluster_circles(X_circles, y_circles):
    """
    Transforma el dataset de círculos a coordenadas radiales y aplica GMM para clustering.
    
    Muestra dos subplots:
      - Espacio original (x, y) coloreado según las etiquetas.
      - Espacio radial (r).
    
    Retorna el error de clasificación del modelo GMM.
    """
    r = np.sqrt(X_circles[:, 0]**2 + X_circles[:, 1]**2).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(r)
    labels_gmm = gmm.predict(r)
    error = clustering_classification_error(y_circles, labels_gmm)
    
    plt.figure(figsize=(6, 5))
    plt.suptitle(f"Clustering de círculos con GMM - Error: {error:.3f}")
    plt.subplot(1, 2, 1)
    plt.scatter(X_circles[:, 0], X_circles[:, 1], c=labels_gmm, cmap='viridis', s=30)
    plt.title("Clusters en espacio original")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.subplot(1, 2, 2)
    plt.scatter(r, np.zeros_like(r), c=labels_gmm, cmap='viridis', s=30)
    plt.title("Clusters en espacio radial")
    plt.xlabel("r")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
    return error


def plot_clusters_for_datasets(X_blobs, X_circles, X_moons,
                               predictions_blobs, predictions_circles, predictions_moons):
    """
    Visualiza las asignaciones de clusters de tres modelos (FCM, GMM, Spectral Clustering)
    en tres datasets (Blobs, Circles, Moons) en una figura 3x3.
    """
    model_names = ['fuzzy_k_means', 'gmm', 'spectral_clustering']
    fig, axs = plt.subplots(3, 3, figsize=(6, 6))
    for j, model in enumerate(model_names):
        axs[0, j].scatter(X_blobs[:, 0], X_blobs[:, 1],
                          c=predictions_blobs[model],
                          cmap='viridis', s=30)
        axs[0, j].set_title(f"Blobs - {model}")
        axs[0, j].set_xlabel("X")
        axs[0, j].set_ylabel("Y")
    for j, model in enumerate(model_names):
        axs[1, j].scatter(X_circles[:, 0], X_circles[:, 1],
                          c=predictions_circles[model],
                          cmap='viridis', s=30)
        axs[1, j].set_title(f"Circles - {model}")
        axs[1, j].set_xlabel("X")
        axs[1, j].set_ylabel("Y")
    for j, model in enumerate(model_names):
        axs[2, j].scatter(X_moons[:, 0], X_moons[:, 1],
                          c=predictions_moons[model],
                          cmap='viridis', s=30)
        axs[2, j].set_title(f"Moons - {model}")
        axs[2, j].set_xlabel("X")
        axs[2, j].set_ylabel("Y")
    plt.tight_layout()
    plt.show()


# =============================================================================
# Funciones adicionales del módulo original
# =============================================================================

def setup_warnings():
    """Configura el filtro de warnings para ignorarlos."""
    warnings.simplefilter('ignore')


def generate_and_plot_datasets(n_samples=900):
    """
    Genera tres datasets (Blobs, Circles y Moons) y los grafica.
    
    Retorna:
      - X_blobs, X_circles, X_moons: arrays de características.
      - y_blobs, y_circles, y_moons: etiquetas verdaderas.
    """
    X_blobs, y_blobs = make_blobs(n_samples=n_samples, centers=3,
                                  cluster_std=(2.0, 1.0, 1.5), random_state=1999)
    X_circles, y_circles = make_circles(n_samples=n_samples, factor=0.5, noise=0.1)
    X_moons, y_moons = make_moons(n_samples=n_samples, noise=0.1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, X, y, title in zip(axes, [X_blobs, X_circles, X_moons],
                                [y_blobs, y_circles, y_moons], ['Blobs', 'Circles', 'Moons']):
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
        ax.set_title(title)
    plt.show()
    return X_blobs, X_circles, X_moons, y_blobs, y_circles, y_moons


def initialize_centers_kmeanspp(X, K):
    """
    Inicializa los centros usando la estrategia K-means++.
    
    Parámetros:
      - X: array de datos (n_samples x n_features).
      - K: número de clusters.
    
    Retorna:
      - centers: array (K x n_features) con los centros iniciales.
    """
    n_samples, n_features = X.shape
    centers = np.empty((K, n_features))
    idx = np.random.randint(n_samples)
    centers[0] = X[idx]
    for k in range(1, K):
        dist_sq = np.min(np.sum((X[:, np.newaxis, :] - centers[np.newaxis, :k])**2, axis=2), axis=1)
        probabilities = dist_sq / np.sum(dist_sq)
        cumulative_prob = np.cumsum(probabilities)
        r = np.random.rand()
        idx = np.searchsorted(cumulative_prob, r)
        centers[k] = X[idx]
    return centers


def fuzzy_K_means(X, K, tol=1e-4, max_iter=1000, m=2):
    """
    Implementa el algoritmo vectorizado de fuzzy K-means (fuzzy c-means).
    
    Parámetros:
      - X: array de datos (n_samples x n_features).
      - K: número de clusters.
      - tol: tolerancia para convergencia.
      - max_iter: número máximo de iteraciones.
      - m: parámetro de fuzzificación.
    
    Retorna:
      - u: matriz de membresía (n_samples x K).
      - centers: centros de los clusters (K x n_features).
    """
    n_samples, n_features = X.shape
    centers = initialize_centers_kmeanspp(X, K)
    for iteration in range(max_iter):
        centers_old = centers.copy()
        eps = 1e-8  # para evitar divisiones por cero
        distances = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2) + eps
        inv_distances = 1.0 / distances**(2/(m-1))
        u = inv_distances / np.sum(inv_distances, axis=1, keepdims=True)
        um = u ** m
        centers = (um.T @ X) / np.sum(um, axis=0)[:, np.newaxis]
        if np.linalg.norm(centers - centers_old) < tol:
            break
    return u, centers

# def fuzzy_K_means(X, K, learning_rate=0.01, tol=0.01, max_iter=1000):
#     """
#     Implementa el algoritmo fuzzy K-means.
#     Retorna la matriz de membresía y los centros de los clusters.
#     """
#     filas, columnas = X.shape
#     centros = np.random.rand(K, columnas)
#     num_epocas = 0
#     while True:
#         num_epocas += 1
#         centros_anteriores = centros.copy()
#         distancias = np.zeros((filas, K))
#         grado_membresia_u = np.zeros((filas, K))
#         for x in range(filas):
#             for k in range(K):
#                 distancias[x][k] = np.linalg.norm(X[x] - centros[k])
#             denominador_membresia = sum([distancias[x][j]**(-2) for j in range(K)])
#             for k in range(K):
#                 grado_membresia_u[x][k] = (distancias[x][k]**(-2)) / denominador_membresia
#             for k in range(K):
#                 centros[k] += learning_rate * (grado_membresia_u[x][k])**2 * (X[x] - centros[k])
#         cambio = np.linalg.norm(centros - centros_anteriores)
#         if cambio < tol or num_epocas > max_iter:
#             break
#     return grado_membresia_u, centros

def comparar_fuzzy_k_means_simple(X, K, fuzzyficacion=2, tol=0.01, max_iter=1000):
    """
    Compara la implementación personalizada de fuzzy_K_means con la clase FCM del paquete fcmeans.
    
    Retorna:
      - diferencia_centros: diferencia en centros.
      - diferencia_membership: diferencia en la matriz de membresía.
    """
    custom_u, custom_centers = fuzzy_K_means(X, K, tol, max_iter, fuzzyficacion)
    fcm = FCM(n_clusters=K)
    fcm.fit(X)
    diferencia_centros = round(np.linalg.norm(custom_centers - fcm.centers), 4)
    diferencia_membership = round(np.mean(np.abs(custom_u - fcm.u)), 4)
    return diferencia_centros, diferencia_membership


def gausiana_multivariada(x, mu, matriz_cov):
    """
    Calcula la densidad de la gaussiana multivariante N(x | mu, Sigma) para un punto x.
    """
    D = len(x)
    diff = x - mu
    inv_cov = np.linalg.inv(matriz_cov)
    expo = -0.5 * diff @ inv_cov @ diff
    denom = np.sqrt((2 * np.pi)**D * np.linalg.det(matriz_cov))
    return np.exp(expo) / denom


def log_likelihood_gmm(X, priori_k, mus, Sigmas):
    """
    Calcula la log-verosimilitud total de los datos X bajo un modelo GMM.
    """
    filas, _ = X.shape
    K = len(priori_k)
    log_likelihood = 0.0
    for n in range(filas):
        x_n = X[n]
        mixture_sum = 0.0
        for k in range(K):
            mixture_sum += priori_k[k] * gausiana_multivariada(x_n, mus[k], Sigmas[k])
        log_likelihood += np.log(mixture_sum) if mixture_sum > 1e-300 else -1e10
    return log_likelihood


def expectation_maximization_GMM(X, K, tol=1e-5, max_iter=1000):
    """
    Implementa el algoritmo EM para un modelo GMM usando operaciones vectorizadas.
    
    Retorna:
      - responsabilidades: matriz de responsabilidades.
      - media_k: medias de cada componente.
    """
    filas, columnas = X.shape
    priori_k = np.ones(K) / K
    media_k = np.random.rand(K, columnas)
    covarianza_k = np.array([np.eye(columnas) for _ in range(K)])
    log_likelihood = log_likelihood_gmm(X, priori_k, media_k, covarianza_k)
    
    for _ in range(max_iter):
        log_likelihood_antiguo = log_likelihood
        responsabilidades = np.column_stack([
            priori_k[k] * np.array([gausiana_multivariada(x, media_k[k], covarianza_k[k]) for x in X])
            for k in range(K)
        ])
        suma_resp = np.sum(responsabilidades, axis=1, keepdims=True)
        suma_resp[suma_resp == 0] = 1e-8
        responsabilidades /= suma_resp
        N_k = np.sum(responsabilidades, axis=0)
        for k in range(K):
            if N_k[k] > 1e-8:
                media_k[k] = np.sum(responsabilidades[:, k, np.newaxis] * X, axis=0) / N_k[k]
                diff = X - media_k[k]
                covarianza_k[k] = (diff * responsabilidades[:, k, np.newaxis]).T @ diff / N_k[k] + np.eye(columnas)*1e-6
            else:
                covarianza_k[k] = np.eye(columnas)*1e-6
            priori_k[k] = N_k[k] / filas
        log_likelihood = log_likelihood_gmm(X, priori_k, media_k, covarianza_k)
        if np.abs(log_likelihood - log_likelihood_antiguo) < tol:
            break
    return responsabilidades, media_k

# def expectation_maximization_GMM(X, K, tol=1e-5, max_iter=1000):
#     """
#     Implementa el algoritmo EM para un GMM.
#     Retorna las responsabilidades y las medias de cada componente.
#     """
#     filas, columnas = X.shape
#     priori_k = np.ones(K) / K
#     media_k = np.random.rand(K, columnas)
#     covarianza_k = np.array([np.eye(columnas) for _ in range(K)])
#     log_likelihood = log_likelihood_gmm(X, priori_k, media_k, covarianza_k)
#     while max_iter > 0:
#         max_iter -= 1
#         log_likelihood_antiguo = log_likelihood
#         responsabilidades = np.zeros((filas, K))
#         for k in range(K):
#             for n in range(filas):
#                 responsabilidades[n, k] = priori_k[k] * gausiana_multivariada(X[n], media_k[k], covarianza_k[k])
#         suma_resp = np.sum(responsabilidades, axis=1, keepdims=True)
#         suma_resp[suma_resp == 0] = 1e-8
#         responsabilidades /= suma_resp
#         N_k = np.sum(responsabilidades, axis=0)
#         for k in range(K):
#             if N_k[k] > 1e-8:
#                 media_k[k] = np.sum((responsabilidades[:, k, np.newaxis]) * X, axis=0) / N_k[k]
#                 Sigma_k = np.zeros((columnas, columnas))
#                 for n in range(filas):
#                     diff = X[n] - media_k[k]
#                     Sigma_k += responsabilidades[n, k] * np.outer(diff, diff)
#                 covarianza_k[k] = Sigma_k / N_k[k] + np.eye(columnas) * 1e-6
#             else:
#                 covarianza_k[k] = np.eye(columnas) * 1e-6
#             priori_k[k] = N_k[k] / filas
#         log_likelihood = log_likelihood_gmm(X, priori_k, media_k, covarianza_k)
#         if np.abs(log_likelihood - log_likelihood_antiguo) < tol:
#             break
#     return responsabilidades, media_k

def comparar_GMM_simple(X, K, tol=1e-5, max_iter=1000):
    """
    Compara la implementación personalizada de EM para GMM con sklearn.mixture.GaussianMixture.
    
    Retorna:
      - diferencia_centros: diferencia en centros.
      - diferencia_responsabilidades: diferencia en la matriz de responsabilidades.
    """
    custom_resp, custom_means = expectation_maximization_GMM(X, K, tol, max_iter)
    gm = GaussianMixture(n_components=K, tol=tol, max_iter=max_iter, random_state=42)
    gm.fit(X)
    gm_resp = gm.predict_proba(X)
    diferencia_centros = round(np.linalg.norm(custom_means - gm.means_), 4)
    diferencia_responsabilidades = round(np.mean(np.abs(custom_resp - gm_resp)), 4)
    return diferencia_centros, diferencia_responsabilidades


def compute_centers_from_labels(X, labels, k):
    """
    Calcula los centros de cada cluster como la media de los puntos asignados.
    """
    centers = []
    for i in range(k):
        cluster_points = X[labels == i]
        centers.append(np.mean(cluster_points, axis=0) if cluster_points.size else np.zeros(X.shape[1]))
    return np.vstack(centers)


def compute_inertia(X, labels, centers):
    """
    Calcula la inercia: suma de las distancias cuadráticas de cada punto a su centro asignado.
    """
    inertia = 0.0
    for i, center in enumerate(centers):
        cluster_points = X[labels == i]
        if cluster_points.shape[0] > 0:
            inertia += np.sum((cluster_points - center)**2)
    return inertia


def compute_gap_statistic(X, inertia, run_model_func, k, B=10):
    """
    Calcula el Gap Statistic para un valor de k.
    """
    log_wk = np.log(inertia)
    ref_log_inertias = []
    mins = np.min(X, axis=0)
    maxs = np.max(X, axis=0)
    for _ in range(B):
        X_ref = np.random.uniform(mins, maxs, size=X.shape)
        _, _, inertia_ref = run_model_func(X_ref, k)
        ref_log_inertias.append(np.log(inertia_ref))
    gap = np.mean(ref_log_inertias) - log_wk
    return gap


def run_spectral(X, k):
    """
    Ejecuta Spectral Clustering para k clusters y calcula etiquetas, centros e inercia.
    """
    spec = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', random_state=42)
    labels = spec.fit_predict(X)
    centers = compute_centers_from_labels(X, labels, k)
    inertia = compute_inertia(X, labels, centers)
    return labels, centers, inertia


def evaluate_spectral_metrics(X, k_range, B=10):
    """
    Evalúa Spectral Clustering para un rango de k, calculando inercia, Silhouette Score y Gap Statistic.
    
    Retorna tres diccionarios con las métricas.
    """
    inertias, silhouettes, gaps = {}, {}, {}
    for k in k_range:
        labels, _, inertia = run_spectral(X, k)
        inertias[k] = inertia
        silhouettes[k] = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else -1
        gaps[k] = compute_gap_statistic(X, inertia, run_spectral, k, B)
    return inertias, silhouettes, gaps


def plot_spectral_metrics(metrics, k_range, dataset_name):
    """
    Grafica Inercia, Silhouette Score y Gap Statistic en función de k para un dataset.
    """
    inertias, silhouettes, gaps = metrics
    ks = list(k_range)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].plot(ks, [inertias[k] for k in ks], marker='o')
    axs[0].set_title(f"Inercia (Elbow) - {dataset_name}")
    axs[0].set_xlabel("Número de clusters (k)")
    axs[0].set_ylabel("Inercia")
    
    axs[1].plot(ks, [silhouettes[k] for k in ks], marker='o', color='green')
    best_k_sil = max(silhouettes, key=silhouettes.get)
    axs[1].set_title(f"Silhouette - {dataset_name} (máx en k={best_k_sil})")
    axs[1].set_xlabel("Número de clusters (k)")
    axs[1].set_ylabel("Silhouette Score")
    
    axs[2].plot(ks, [gaps[k] for k in ks], marker='o', color='red')
    best_k_gap = max(gaps, key=gaps.get)
    axs[2].set_title(f"Gap Statistic - {dataset_name} (máx en k={best_k_gap})")
    axs[2].set_xlabel("Número de clusters (k)")
    axs[2].set_ylabel("Gap")
    plt.tight_layout()
    plt.show()


def run_spectral_clustering_evaluation(datasets, k_range=range(2, 11), B=10):
    """
    Ejecuta la evaluación de Spectral Clustering para cada dataset y grafica las métricas.
    """
    for dataset_name, X in datasets.items():
        print(f"\n===== Evaluación de Spectral Clustering - {dataset_name} =====")
        inertias, silhouettes, gaps = evaluate_spectral_metrics(X, k_range, B)
        best_k_sil = max(silhouettes, key=silhouettes.get)
        best_k_gap = max(gaps, key=gaps.get)
        plot_spectral_metrics((inertias, silhouettes, gaps), k_range, dataset_name)


def cluster_spectral(X, n_clusters):
    """
    Aplica Spectral Clustering a X y retorna etiquetas y centros (media de puntos por cluster).
    """
    spec = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42)
    labels = spec.fit_predict(X)
    centers = np.array([X[labels == i].mean(axis=0) for i in range(n_clusters)])
    return labels, centers


def run_spectral_clustering_visualization(datasets, best_k_for_dataset):
    """
    Aplica Spectral Clustering en cada dataset usando el número óptimo de clusters y genera
    visualizaciones con silhouette plots y asignación de clusters.
    """
    n_datasets = len(datasets)
    fig, axs = plt.subplots(nrows=1, ncols=n_datasets * 2, figsize=(n_datasets * 5, 5))
    for idx, (dataset_name, X) in enumerate(datasets.items()):
        k = best_k_for_dataset[dataset_name]
        labels, centers = cluster_spectral(X, k)
        silhouette_avg = silhouette_score(X, labels)
        sample_silhouette_values = silhouette_samples(X, labels)
        ax1 = axs[idx * 2]
        ax2 = axs[idx * 2 + 1]
        ax1.set_xlim([-0.1, 1])
        ax1.set_ylim([0, len(X) + (k + 1) * 10])
        y_lower = 10
        for i in range(k):
            ith_sil_values = np.sort(sample_silhouette_values[labels == i])
            size_cluster = ith_sil_values.shape[0]
            y_upper = y_lower + size_cluster
            color = cm.nipy_spectral(float(i) / k)
            ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_sil_values,
                              facecolor=color, edgecolor=color, alpha=0.7)
            ax1.text(-0.05, y_lower + 0.5 * size_cluster, str(i))
            y_lower = y_upper + 10
        ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
        ax1.set_title(f"Silhouette plot ({dataset_name}, k={k})\nSilhouette Avg = {silhouette_avg:.3f}")
        ax1.set_xlabel("Silhouette coefficient")
        ax1.set_ylabel("Cluster label")
        ax1.set_yticks([])
        ax1.set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])
        colors = cm.nipy_spectral(labels.astype(float) / k)
        ax2.scatter(X[:, 0], X[:, 1], marker=".", s=30, lw=0, alpha=0.7,
                    c=colors, edgecolor="k")
        ax2.scatter(centers[:, 0], centers[:, 1], marker="o", c="white", alpha=1,
                    s=200, edgecolor="k")
        for i, c in enumerate(centers):
            ax2.scatter(c[0], c[1], marker=f"${i}$", alpha=1, s=50, edgecolor="k")
        ax2.set_title(f"Clusters ({dataset_name}, k={k})\nSilhouette Avg = {silhouette_avg:.3f}")
        ax2.set_xlabel("Feature 1")
        ax2.set_ylabel("Feature 2")
    fig.suptitle("Spectral Clustering en diferentes datasets", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def load_german_credit_data(file_path='./data/german_credit_data_numeric.csv', sep=';'):
    """
    Carga el dataset German Credit, escala las variables numéricas (excepto 'Class')
    y retorna el DataFrame original, la matriz escalada, las etiquetas y la versión normalizada.
    """
    data = pd.read_csv(file_path, sep=sep)
    X = StandardScaler().fit_transform(data.drop(columns=['Class']))
    y = data['Class']
    data.drop(columns=['Class'], inplace=True)
    X_norm = normalize(data)
    return data, X, y, X_norm


def clustering_fcm(X, k):
    """
    Aplica Fuzzy C-Means a X para formar k clusters.
    
    Retorna:
      - labels: etiquetas (partición "dura").
      - centers: centros de cada cluster.
    """
    fcm_model = FCM(n_clusters=k, random_state=42)
    fcm_model.fit(X)
    labels = np.argmax(fcm_model.u, axis=1)
    centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, centers


def clustering_gmm(X, k):
    """
    Aplica Gaussian Mixture Models a X para formar k clusters.
    
    Retorna:
      - labels: etiquetas.
      - centers: centros (media de los puntos asignados a cada componente).
    """
    gm = GaussianMixture(n_components=k, random_state=42)
    gm.fit(X)
    labels = gm.predict(X)
    centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, centers


def clustering_spectral(X, k):
    """
    Aplica Spectral Clustering a X para formar k clusters.
    
    Retorna:
      - labels: etiquetas.
      - centers: centros (media de los puntos de cada cluster).
    """
    spec = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', random_state=42)
    labels = spec.fit_predict(X)
    centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, centers


def evaluate_clustering(model_func, X, k_range):
    """
    Evalúa un modelo de clustering (definido por model_func) para cada k en k_range,
    calculando el Silhouette Score.
    
    Retorna un diccionario {k: Silhouette Score}.
    """
    scores = {}
    for k in k_range:
        try:
            labels, _ = model_func(X, k)
            score = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else -1
            scores[k] = score
        except Exception as e:
            print(f"Error para k = {k}: {e}")
            scores[k] = -1
    return scores


def plot_silhouette_scores(scores_fcm, scores_gmm, scores_spec):
    """
    Grafica la evolución del Silhouette Score vs. k para FCM, GMM y Spectral Clustering.
    """
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plt.plot(list(scores_fcm.keys()), list(scores_fcm.values()), marker='o')
    plt.title("Fuzzy C-Means")
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(list(scores_gmm.keys()), list(scores_gmm.values()), marker='o', color='green')
    plt.title("Gaussian Mixture")
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(list(scores_spec.keys()), list(scores_spec.values()), marker='o', color='red')
    plt.title("Spectral Clustering")
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    
    plt.suptitle("Evolución del Silhouette Score vs. k", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def run_clustering_evaluation(X, y, k_range=range(2, 11)):
    """
    Evalúa FCM, GMM y Spectral Clustering sobre los datos X, calcula el Silhouette Score
    en un rango de k, grafica la métrica y aplica los modelos con el k óptimo.
    
    Retorna un diccionario con los resultados finales.
    """
    scores_fcm = evaluate_clustering(clustering_fcm, X, k_range)
    optimal_k_fcm = max(scores_fcm, key=scores_fcm.get)
    scores_gmm = evaluate_clustering(clustering_gmm, X, k_range)
    optimal_k_gmm = max(scores_gmm, key=scores_gmm.get)
    scores_spec = evaluate_clustering(clustering_spectral, X, k_range)
    optimal_k_spec = max(scores_spec, key=scores_spec.get)
    plot_silhouette_scores(scores_fcm, scores_gmm, scores_spec)
    
    labels_fcm, centers_fcm = clustering_fcm(X, optimal_k_fcm)
    labels_gmm, centers_gmm = clustering_gmm(X, optimal_k_gmm)
    labels_spec, centers_spec = clustering_spectral(X, optimal_k_spec)
    
    sil_fcm = silhouette_score(X, labels_fcm)
    sil_gmm = silhouette_score(X, labels_gmm)
    sil_spec = silhouette_score(X, labels_spec)
    
    print("\nResultados finales:")
    print(f"Fuzzy C-Means: k = {optimal_k_fcm}, Silhouette Score = {sil_fcm:.3f}")
    print(f"Gaussian Mixture: k = {optimal_k_gmm}, Silhouette Score = {sil_gmm:.3f}")
    print(f"Spectral Clustering: k = {optimal_k_spec}, Silhouette Score = {sil_spec:.3f}")
    
    results = {
        'fuzzy_c_means': {'k': optimal_k_fcm, 'silhouette_score': sil_fcm,
                          'labels': labels_fcm, 'centers': centers_fcm},
        'gmm': {'k': optimal_k_gmm, 'silhouette_score': sil_gmm,
                'labels': labels_gmm, 'centers': centers_gmm},
        'spectral_clustering': {'k': optimal_k_spec, 'silhouette_score': sil_spec,
                                'labels': labels_spec, 'centers': centers_spec}
    }
    return results, optimal_k_fcm, optimal_k_gmm, optimal_k_spec


# =============================================================================
# Funciones principales solicitadas
# =============================================================================

def compute_classification_errors_single(predictions, y_true, required_nclusters):
    """
    Calcula el error de clasificación para un solo dataset.
    
    Parámetros:
      - predictions: dict con estructura:
            {'fuzzy_k_means': {n_clusters: etiquetas, ...},
             'gmm': {n_clusters: etiquetas, ...},
             'spectral_clustering': {n_clusters: etiquetas, ...}}
      - y_true: etiquetas verdaderas.
      - required_nclusters: número esperado de clusters.
    
    Retorna un DataFrame comparando las predicciones con y_true.
    """
    data = []
    for model_name, cluster_dict in predictions.items():
        labels = cluster_dict[required_nclusters]
        mismatches = (labels != y_true).sum()
        rate = mismatches / len(y_true)
        data.append({'Model': model_name,
                     'n_clusters': required_nclusters,
                     'Error_rate': rate})
    return pd.DataFrame(data)


def FCM_wrapper(n_clusters=2, m=2.0, max_iter=150, error=1e-5, random_state=None):
    """
    Envoltorio para Fuzzy C-Means utilizando la clase FCM del paquete fcmeans.
    
    Provee la interfaz 'fit' y 'predict'.
    """
    class FCMWrapper:
        def __init__(self, n_clusters, m, max_iter, error, random_state):
            self.n_clusters = n_clusters
            self.m = m
            self.max_iter = max_iter
            self.error = error
            self.random_state = random_state
            self.model = fcm_predict()
            self.u = None
            self.centers = None

        def fit(self, X):
            if self.random_state is not None:
                np.random.seed(self.random_state)
            self.model.n_clusters = self.n_clusters
            self.model.m = self.m
            self.model.max_iter = self.max_iter
            self.model.error = self.error
            self.model.random_state = self.random_state
            self.model.fit(X)
            self.u = self.model.u
            self.centers = self.model.centers

        def predict(self, X):
            return self.model.predict(X)

    return FCMWrapper(n_clusters, m, max_iter, error, random_state)


def run_cluster_composition_evaluation(X_norm, y, k_fcm=2, k_gmm=7, k_spec=2):
    """
    Evalúa la composición de clusters según la variable de clase (y) usando tres métodos:
      - Fuzzy C-Means
      - Gaussian Mixture Models
      - Spectral Clustering
    """
    # Fuzzy C-Means
    fcm_model = FCM_wrapper(n_clusters=k_fcm, random_state=42)
    fcm_model.fit(X_norm)
    labels_fcm = np.argmax(fcm_model.u, axis=1)

    # Gaussian Mixture Models
    gm = GaussianMixture(n_components=k_gmm, random_state=42)
    gm.fit(X_norm)
    labels_gmm = gm.predict(X_norm)

    # Spectral Clustering
    spectral = SpectralClustering(n_clusters=k_spec, affinity='nearest_neighbors',
                                  random_state=42, eigen_solver="arpack")
    labels_spec = spectral.fit_predict(X_norm)

    # (Aquí se podrían agregar análisis adicionales sobre la composición de clusters)
    return labels_fcm, labels_gmm, labels_spec


def run_kernel_pca_visualization(X_norm, k_fcm=2, k_gmm=2, k_spec=2, gamma=2):
    """
    Aplica tres modelos de clustering sobre los datos normalizados X_norm,
    reduce dimensionalidad con Kernel PCA y visualiza los resultados en 3 subplots.
    
    Retorna las etiquetas obtenidas por cada método.
    """
    # Fuzzy C-Means
    fcm_model = FCM_wrapper(n_clusters=k_fcm, random_state=42)
    fcm_model.fit(X_norm)
    labels_fcm = np.argmax(fcm_model.u, axis=1)

    # Gaussian Mixture Models
    gm = GaussianMixture(n_components=k_gmm, random_state=42)
    gm.fit(X_norm)
    labels_gmm = gm.predict(X_norm)

    # Spectral Clustering
    spectral = SpectralClustering(n_clusters=k_spec, affinity='nearest_neighbors',
                                  random_state=42, eigen_solver="arpack")
    labels_spec = spectral.fit_predict(X_norm)

    sil_fcm = silhouette_score(X_norm, labels_fcm)
    sil_gmm = silhouette_score(X_norm, labels_gmm)
    sil_spec = silhouette_score(X_norm, labels_spec)

    X_PCA = KernelPCA(n_components=10, kernel='rbf', gamma=gamma).fit_transform(X_norm)
    methods = ["Fuzzy C-Means", "Gaussian Mixture", "Spectral Clustering"]
    labels_all = [labels_fcm, labels_gmm, labels_spec]
    ks = [k_fcm, k_gmm, k_spec]
    sil_scores = [sil_fcm, sil_gmm, sil_spec]

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for i, method in enumerate(methods):
        axs[i].scatter(X_PCA[:, 0], X_PCA[:, 1], c=labels_all[i],
                       cmap='viridis', s=30, edgecolor='k')
        axs[i].set_title(f"{method}: {ks[i]} clusters, Silhouette = {sil_scores[i]:.2f}", fontsize=14)
        axs[i].set_xlabel("1st principal component", fontsize=12)
        axs[i].set_ylabel("2nd principal component", fontsize=12)
    plt.suptitle("Evaluación de Clustering (Kernel PCA)", fontsize=18, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    return labels_fcm, labels_gmm, labels_spec


def run_classification_error_evaluation(predictions, y, required_nclusters):
    """
    Ejecuta la evaluación del error de clasificación para un único dataset utilizando
    compute_classification_errors_single.
    """
    df_error = compute_classification_errors_single(predictions, y, required_nclusters)
    print("-------------------------------------------------")
    print("Error de Cluster mediante Algoritmo Húngaro")
    print(df_error)
    return df_error


def cost_sensitive_scorer(y_true, y_pred):
    """
    Calcula una métrica de error ponderada donde los falsos positivos tienen un coste de 5.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return -(fp * 5 + fn)


def train_and_compare_random_forest(X, y, predictions_single, test_size=0.2, random_state=42):
    """
    Entrena y compara un clasificador Random Forest con y sin la variable de clustering.
    
    Retorna:
      - resultados_sin_cluster: métricas sin incluir la etiqueta de cluster.
      - resultados_con_cluster: métricas incluyendo la etiqueta de cluster.
    """
    X_without_cluster = pd.DataFrame(X.copy())
    X_without_cluster.columns = X_without_cluster.columns.astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X_without_cluster, y,
                                                        test_size=test_size, random_state=random_state)

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    clf = RandomForestClassifier(random_state=random_state)
    grid_search = GridSearchCV(clf, param_grid,
                               scoring=make_scorer(cost_sensitive_scorer),
                               cv=3, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_clf = grid_search.best_estimator_
    y_pred = best_clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    error_rate = 1 - accuracy
    resultados_sin_cluster = {
        'accuracy': accuracy,
        'error_rate': error_rate,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred),
        'best_params': grid_search.best_params_
    }

    cluster_labels = predictions_single['gmm'][2]
    if len(cluster_labels) != len(X_without_cluster):
        raise ValueError(f"El tamaño de las etiquetas de cluster ({len(cluster_labels)}) "
                         f"no coincide con el número de muestras ({len(X_without_cluster)})")
    X_with_cluster = X_without_cluster.copy()
    X_with_cluster['cluster_label'] = cluster_labels

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_with_cluster, y,
                                                                test_size=test_size,
                                                                random_state=random_state)
    grid_search.fit(X_train_c, y_train_c)
    best_clf = grid_search.best_estimator_
    y_pred_c = best_clf.predict(X_test_c)
    accuracy_c = accuracy_score(y_test_c, y_pred_c)
    resultados_con_cluster = {
        'accuracy': accuracy_c,
        'error_rate': 1 - accuracy_c,
        'confusion_matrix': confusion_matrix(y_test_c, y_pred_c),
        'classification_report': classification_report(y_test_c, y_pred_c),
        'best_params': grid_search.best_params_
    }
    return resultados_sin_cluster, resultados_con_cluster


# =============================================================================
# Preprocesado específico para German Credit
# =============================================================================

def preprocesar_german_data(df):
    """
    - Separa la columna 'default?' como y (transformándola a 0/1).
    - Aplica:
        * SimpleImputer(strategy='median') + Normalizer en columnas numéricas.
        * SimpleImputer(strategy='most_frequent') + OneHotEncoder en columnas nominales.
        * SimpleImputer(strategy='most_frequent') + OrdinalEncoder en columnas ordinales.
    
    Retorna:
      - X_final: DataFrame con todas las variables numéricas.
      - y: Series con la variable objetivo.
    """
    numeric_cols = [
        'duration_in_month ',
        'credit_amount ',
        'installment_as_income_perc ',
        'present_res_since ',
        'age ',
        'credits_this_bank ',
        'people_under_maintenance '
    ]
    ordinal_columns = {
        'account_check_status ': [
            'no checking account',
            '0 <= ... < 200 DM',
            '< 0 DM',
            '>= 200 DM / salary assignments for at least 1 year'
        ],
        'present_emp_since ': [
            'unemployed',
            '... < 1 year ',
            '1 <= ... < 4 years',
            '4 <= ... < 7 years',
            '.. >= 7 years'
        ],
        'savings ': [
            'unknown/ no savings account ',
            '... < 100 DM ',
            '100 <= ... < 500 DM ',
            '500 <= ... < 1000 DM  ',
            '.. >= 1000 DM  '
        ]
    }
    all_cols = df.columns.tolist()
    all_cols.remove('default?')
    nominal_cols = list(set(all_cols) - set(numeric_cols) - set(ordinal_columns.keys()))

    y = df['default?'].apply(lambda val: 1 if val.strip().lower() == 'default' else 0)
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('normalize', Normalizer())
    ])
    nominal_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    ordinal_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(categories=[ordinal_columns[col] for col in ordinal_columns.keys()]))
    ])

    transformers = []
    if numeric_cols:
        transformers.append(('num', numeric_transformer, numeric_cols))
    if nominal_cols:
        transformers.append(('nom', nominal_transformer, nominal_cols))
    if ordinal_columns:
        transformers.append(('ord', ordinal_transformer, list(ordinal_columns.keys())))

    preprocessor = ColumnTransformer(transformers=transformers)
    X_pre = df.drop(columns=['default?']).copy()
    X_arr = preprocessor.fit_transform(X_pre)

    final_cols = []
    if numeric_cols:
        final_cols.extend(numeric_cols)
    if nominal_cols:
        ohe = preprocessor.named_transformers_['nom'].named_steps['onehot']
        onehot_names = ohe.get_feature_names_out(nominal_cols)
        final_cols.extend(onehot_names)
    if ordinal_columns:
        final_cols.extend(ordinal_columns.keys())

    X_final = pd.DataFrame(X_arr, columns=final_cols)
    return X_final, y


# =============================================================================
# Función principal que ejecuta todo el pipeline para German Credit
# =============================================================================

def run_full_german_credit_pipeline(csv_path):
    """
    Ejecuta el pipeline completo para el German Credit Dataset:
      1. Lee el CSV.
      2. Preprocesa los datos.
      3. Ejecuta clustering y análisis de composición.
      4. Visualiza con Kernel PCA.
      5. Calcula errores de clasificación.
      6. Entrena y compara Random Forest con/sin la variable de cluster.
    
    Retorna:
      - resultados_sin_cluster, resultados_con_cluster: métricas finales.
    """
    df = pd.read_csv(csv_path, sep=';')
    X_norm, y = preprocesar_german_data(df)
    print('Tamaño de X_norm:', X_norm.shape, '- Tamaño de y:', y.shape)

    k_fcm, k_gmm, k_spec = 2, 2, 2
    run_cluster_composition_evaluation(X_norm.values, y, k_fcm=k_fcm, k_gmm=k_gmm, k_spec=k_spec)

    labels_fcm, labels_gmm, labels_spec = run_kernel_pca_visualization(
        X_norm.values, k_fcm=k_fcm, k_gmm=k_gmm, k_spec=k_spec, gamma=2
    )

    predictions_single = {
        'fuzzy_k_means': {k_fcm: labels_fcm},
        'gmm': {k_gmm: labels_gmm},
        'spectral_clustering': {k_spec: labels_spec}
    }

    run_classification_error_evaluation(predictions_single, y, required_nclusters=2)

    resultados_sin, resultados_con = train_and_compare_random_forest(
        X_norm, y, predictions_single, test_size=0.2, random_state=42
    )

    return resultados_sin, resultados_con

def run_feature_importance_analysis(X, data_df, y, labels_fcm, labels_gmm, labels_spec,
                                    k_fcm, k_gmm, k_spec, n_repeats=5):
    """
    Evalúa la importancia de características mediante 3 técnicas:
      1. Varianza Intra-cluster.
      2. Importancia Basada en Perturbaciones.
      3. Importancia con Modelos Supervisados (Random Forest).
    Retorna un DataFrame pivot que resume las 10 características más importantes para cada método y modelo.
    """
    cluster_results = {
        'Fuzzy C-Means': labels_fcm,
        'GMM': labels_gmm,
        'Spectral': labels_spec
    }
    
    def feature_variance_by_cluster(X, labels, data_df):
        if X.shape[1] == len(data_df.columns):
            df = pd.DataFrame(X, columns=data_df.columns)
        else:
            df = pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
        df["Cluster"] = labels
        return df.groupby("Cluster").var().mean()
    
    def permutation_feature_importance(X, labels, clustering_fn_local, n_repeats=5):
        base_labels = labels
        feature_importance = np.zeros(X.shape[1])
        for i in range(X.shape[1]):
            scores = []
            for _ in range(n_repeats):
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, i])
                new_labels = clustering_fn_local(X_permuted)
                changed_points = np.sum(new_labels != base_labels)
                scores.append(changed_points)
            feature_importance[i] = np.mean(scores)
        return feature_importance

    def clustering_fn(method, X):
        if method == 'Fuzzy C-Means':
            fcm = FCM(n_clusters=k_fcm, random_state=42)
            fcm.fit(X)
            return fcm.predict(X)
        elif method == 'GMM':
            return GaussianMixture(n_components=k_gmm, random_state=42).fit_predict(X)
        elif method == 'Spectral':
            return SpectralClustering(n_clusters=k_spec, affinity='nearest_neighbors', random_state=42).fit_predict(X)
    
    def get_top_features(feature_importance_df, selection_method, model):
        top_features = feature_importance_df.sort_values(by="Importance", ascending=False).head(10)
        top_features["SelectionMethod"] = selection_method
        top_features["Model"] = model
        return top_features

    results_df = pd.DataFrame()
    for method, labels in cluster_results.items():
        variance = feature_variance_by_cluster(X, labels, data_df)
        variance_df = pd.DataFrame({
            'Feature': variance.index,
            'Importance': variance.values
        })
        results_df = pd.concat([results_df, get_top_features(variance_df, "Varianza Intra-cluster", method)], ignore_index=True)
        perm_importance = permutation_feature_importance(X, labels, lambda X_perm: clustering_fn(method, X_perm), n_repeats)
        perm_df = pd.DataFrame({
            'Feature': [f"X{i}" for i in range(X.shape[1])],
            'Importance': perm_importance
        })
        results_df = pd.concat([results_df, get_top_features(perm_df, "Perturbaciones", method)], ignore_index=True)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, labels)
        rf_importance = clf.feature_importances_
        rf_df = pd.DataFrame({
            'Feature': [f"X{i}" for i in range(X.shape[1])],
            'Importance': rf_importance
        })
        results_df = pd.concat([results_df, get_top_features(rf_df, "Modelos Supervisados", method)], ignore_index=True)
    
    pivot_table = results_df.groupby(["SelectionMethod", "Model"])["Feature"] \
                          .apply(lambda features: ", ".join(features)) \
                          .unstack()
    print("\n### Tabla Resumen de Top 10 Características ###")
    print(pivot_table)
    return pivot_table



def cost_sensitive_scorer(y_true, y_pred):
    """
    Calcula una métrica de error ponderada donde los falsos positivos (FP) tienen un coste de 5.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return -(fp * 5 + fn)  # Penalizamos más los FP



###############################################################################
## Ejercicio 8
###############################################################################

def compute_classification_errors_single(predictions, y_true, required_nclusters):
    """
    Ejemplo mínimo de cómputo de errores de clasificación para un solo dataset.
    'predictions' es un diccionario:
        {
         'fuzzy_k_means': {2: etiquetas_fcm},
         'gmm': {2: etiquetas_gmm},
         'spectral_clustering': {2: etiquetas_spec}
        }
    'y_true' son las etiquetas reales.
    Retorna un DataFrame con la comparación de predicciones vs. y_true.
    """
    data = []
    for model_name, cluster_dict in predictions.items():
        labels = cluster_dict[required_nclusters]
        mismatch = (labels != y_true).sum()
        mismatch_rate = mismatch / len(y_true)
        data.append({
            'Model': model_name,
            'n_clusters': required_nclusters,
            'Error_rate': mismatch_rate
        })
    return pd.DataFrame(data)

def FCM(n_clusters=2, m=2.0, max_iter=150, error=1e-5, random_state=None):
    """
    Envoltorio sencillo para el Fuzzy C-Means utilizando la clase FCM del paquete fcmeans.
    Se instancia sin parámetros y luego se asignan los atributos.
    Provee la interfaz 'fit' y 'predict'.
    """
    class FCMWrapper:
        def __init__(self, n_clusters, m, max_iter, error, random_state):
            self.n_clusters = n_clusters
            self.m = m
            self.max_iter = max_iter
            self.error = error
            self.random_state = random_state
            # Instanciar sin argumentos para evitar errores en __init__
            self.model = fcm_predict()
            self.u = None
            self.centers = None

        def fit(self, X):
            if self.random_state is not None:
                np.random.seed(self.random_state)
            # Asignar parámetros al modelo
            self.model.n_clusters = self.n_clusters
            self.model.m = self.m
            self.model.max_iter = self.max_iter
            self.model.error = self.error
            self.model.random_state = self.random_state
            # Ajustar el modelo con los datos
            self.model.fit(X)
            self.u = self.model.u  # Matriz de membresía
            self.centers = self.model.centers

        def predict(self, X):
            return self.model.predict(X)

    return FCMWrapper(n_clusters, m, max_iter, error, random_state)

