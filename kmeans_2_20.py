from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from kneed import KneeLocator
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from umap import UMAP
import pandas as pd
import numpy as np
import pickle
import umap
from tqdm import tqdm
random_seed = 42

def kmeans_all(embedding, cluster_n):
    kmeans = KMeans(n_clusters=cluster_n, random_state = random_seed, n_init="auto")
    kmeans.fit(embedding)
    pred_labels = kmeans.labels_
    point_distances = kmeans.transform(embedding).min(axis=1)
    sil_score = silhouette_score(embedding, pred_labels, metric='euclidean')
    wss = kmeans.inertia_
    return kmeans, pred_labels, point_distances, wss, sil_score

def best_cluster(wss_list, sil_score_list):
    K = [i for i in range(2,len(wss_list)+2)]
    kl = KneeLocator(K, wss_list, curve="convex", direction="decreasing" )
    wss_k = kl.elbow
    sil_k = sil_score_list.index(max(sil_score_list))+2
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    # WSS
    ax1.scatter(K, wss_list, color="blue", label="WSS")
    ax1.plot(K, wss_list, color="blue", alpha=0.5)
    ax1.set_ylabel("WSS", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")
    # Silhouette Score
    ax2.scatter(K, sil_score_list, color="orange",
                label="Silhouette Score")
    ax2.plot(K, sil_score_list, color="orange", alpha=0.5)
    ax2.set_ylabel("Silhouette Score", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")
    # WSS best K
    if wss_k is not None:
        ax1.axvline(
            wss_k, color="blue", linestyle="--",
            label=f"WSS Best K = {wss_k}"
        )
    # Silhouette best K
    ax2.axvline(
        sil_k, color="orange", linestyle="--",
        label=f"Silhouette Best K = {sil_k}"
    )
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_xticks(K)
    ax1.grid(alpha=0.2)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best")
    plt.title("KMeans Cluster Evaluation")
    fig.tight_layout()
    fig.savefig("./data/kmeans_cluster/wss_sil_best_k.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return wss_k, sil_k

def cluster_all(index, embedding, max_k = 20):
    label_df = pd.DataFrame()
    cluster_result = {}
    wss_list = []
    sil_score_list = []
    for i in tqdm(range (2, max_k+1)):
        kmeans, pred_labels, point_distances, wss, sil_score = kmeans_all(embedding, i)
        wss_list.append(wss)
        sil_score_list.append(sil_score)
        cluster_result[str(i)] = {
            "kmeans": kmeans,
            "K": i,
            "pred_labels": pred_labels,
            "point_distances": point_distances,
            "wss": wss,
            "sil_score": sil_score
        }
    wss_k, sil_k = best_cluster(wss_list, sil_score_list)
    wss_clu = cluster_result[str(wss_k)]
    sil_clu = cluster_result[str(sil_k)]
    label_df["Id"] = index
    label_df[fr"wss_{wss_k}_labels"] = wss_clu['pred_labels']
    label_df[fr"wss_{wss_k}_point_distances"] = wss_clu['point_distances']
    label_df[fr"sli_{sil_k}_labels"] = sil_clu['pred_labels']
    label_df[fr"sli_{sil_k}_point_distances"] = sil_clu['point_distances']
    return label_df, wss_k, sil_k

def plot_umap(
    embedding,
    sarcastic_labels,
    cluster_labels,
    save_path="umap.png",
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    figsize=(12, 8),
    show=True
):
    X = np.stack(embedding)
    sarcastic_labels = np.asarray(sarcastic_labels)
    cluster_labels = np.asarray(cluster_labels)
    if not len(X) == len(sarcastic_labels) == len(cluster_labels):
        raise ValueError("Embedding and labels must have the same length.")
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_seed
    )
    X_2d = reducer.fit_transform(X)
    marker_map = {
        0: "o",
        1: "^"
    }
    sarcastic_name_map = {
        0: "no_sarcastic",
        1: "sarcastic"
    }
    unique_clusters = np.unique(cluster_labels)
    cmap = plt.get_cmap("tab20")
    if len(unique_clusters) > 20:
        raise ValueError("Maximum number of clusters is 20.")
    if not np.all(np.isin(sarcastic_labels, [0, 1])):
        raise ValueError("Sarcastic labels must be 0 or 1.")
    if np.all((unique_clusters >= 0) & (unique_clusters < 20)):
        color_map = {
            label: cmap.colors[int(label)]
            for label in unique_clusters
        }
    else:
        color_map = {
            label: cmap.colors[i]
            for i, label in enumerate(unique_clusters)
        }
    fig, ax = plt.subplots(figsize=figsize)
    for cluster in unique_clusters:
        for sarcastic in [0, 1]:
            mask = (
                (cluster_labels == cluster) &
                (sarcastic_labels == sarcastic)
            )
            if not np.any(mask):
                continue
            ax.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                color=color_map[cluster],
                marker=marker_map[sarcastic],
                s=30,
                alpha=0.65,
                edgecolors="none"
            )
    sarcastic_handles = [
        Line2D(
            [0], [0],
            marker=marker_map[label],
            linestyle="none",
            markerfacecolor="gray",
            markeredgecolor="none",
            markersize=8,
            label=sarcastic_name_map[label]
        )
        for label in [0, 1]
    ]
    sarcastic_legend = ax.legend(
        handles=sarcastic_handles,
        title="Sarcastic",
        loc="upper left",
        bbox_to_anchor=(1.02, 1)
    )
    ax.add_artist(sarcastic_legend)
    cluster_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markerfacecolor=color_map[label],
            markeredgecolor="none",
            markersize=8,
            label=f"cluster_{label}"
        )
        for label in unique_clusters
    ]
    ax.legend(
        handles=cluster_handles,
        title="Cluster",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.82),
        ncol=2 if len(unique_clusters) > 10 else 1
    )
    ax.set_title("UMAP Embedding Visualization")
    ax.set_xlabel("UMAP Dimension 1")
    ax.set_ylabel("UMAP Dimension 2")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )
    if show:
        plt.show()
    plt.close(fig)
    return X_2d

if __name__ == "__main__":
    train_df = pd.read_csv("./data/train.En_after_preprocess.csv", index_col= 0)
    with open("./data/features/embedding/train.En_embedding.pickle", "rb") as f:
        embedding_df = pickle.load(f)
    embedding_df["Embedding"] = embedding_df["Embedding"].apply(np.array)
    embedding = np.stack(embedding_df["Embedding"].to_numpy())
    reducer = UMAP(
        n_components=128,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=random_seed
    )
    down_size_embedding = reducer.fit_transform(embedding)
    label_df, wss_k, sil_k = cluster_all(embedding_df['Id'], down_size_embedding)
    train_df = pd.merge(train_df, label_df , on='Id')
    plot_umap(embedding,list(train_df['sarcastic']),list(train_df[fr'wss_{wss_k}_labels']),save_path=fr"./data/kmeans_cluster/cluster_{wss_k}.png")
    plot_umap(embedding,list(train_df['sarcastic']),list(train_df[fr'sli_{sil_k}_labels']),save_path=fr"./data/kmeans_cluster/cluster_{sil_k}.png")
    train_df.to_csv(fr"./data/train.En_after_preprocess_with_cluster.csv")
    train_df.to_excel(fr"./data/train.En_after_preprocess_with_cluster.xlsx")