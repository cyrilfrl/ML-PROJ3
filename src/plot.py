import pandas as pd
import plotly.express as px
from matplotlib.colors import to_hex
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import label_colors


def plot_3D_decomp(X_flat: pd.DataFrame, y: pd.Series):
    label_colors_hex = {k: to_hex(v) for k, v in label_colors.items()}

    # track_id is only used for hovering, never as a PCA feature
    features = X_flat.drop(columns=["track_id", "pc1", "pc2", "pc3"], errors="ignore")
    X = StandardScaler().fit_transform(features)

    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X)

    pcs = pd.DataFrame(X_pca, columns=["pc1", "pc2", "pc3"], index=X_flat.index)
    plot_df = pd.concat([X_flat["track_id"], y.rename("label"), pcs], axis=1)

    fig = px.scatter_3d(
        plot_df, x="pc1", y="pc2", z="pc3",
        color="label", color_discrete_map=label_colors_hex,
        opacity=0.5, hover_data=["track_id"],
        title=f"PCA 3D (explained variance: {pca.explained_variance_ratio_.sum():.1%})",
    )
    fig.update_traces(marker_size=2)
    fig.update_layout(height=700)
    fig.show()


def plot_3D_UMAP(
    X_flat: pd.DataFrame,
    y: pd.Series,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
):
    from umap import UMAP

    label_colors_hex = {k: to_hex(v) for k, v in label_colors.items()}

    features = X_flat.drop(
        columns=["track_id"],
        errors="ignore",
    )
    X = StandardScaler().fit_transform(features)

    reducer = UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    X_umap = reducer.fit_transform(X)

    components = pd.DataFrame(
        X_umap, columns=["umap1", "umap2", "umap3"], index=X_flat.index
    )
    plot_df = pd.concat([X_flat["track_id"], y.rename("label"), components], axis=1)

    fig = px.scatter_3d(
        plot_df, x="umap1", y="umap2", z="umap3",
        color="label", color_discrete_map=label_colors_hex,
        opacity=0.5, hover_data=["track_id"],
        title=f"UMAP 3D (n_neighbors={n_neighbors}, min_dist={min_dist})",
    )
    fig.update_traces(marker_size=2)
    fig.update_layout(height=700)
    fig.show()