from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
BDG2_DIR = (
    REPO_DIR
    / "4_edifici_inteligent"
    / "datasets_edificios"
    / "BDG2"
    / "building-data-genome-project-2"
)

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"
GRAPHS_DIR = PROJECT_DIR / "data" / "processed" / "graphs"
WEATHER_PATH = BDG2_DIR / "data" / "weather" / "weather.csv"


GRAPH_FEATURES = {
    "g_use": {
        "categorical": ["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry"],
        "numeric": [],
    },
    "g_site": {
        "categorical": ["site_id", "timezone"],
        "numeric": ["lat", "lng"],
    },
    "g_size": {
        "categorical": [],
        "numeric": ["log_sqm", "yearbuilt", "numberoffloors"],
    },
    "g_semantic": {
        "categorical": ["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry"],
        "numeric": ["log_sqm", "yearbuilt", "numberoffloors"],
    },
    "g_climate": {
        "categorical": [],
        "numeric": [
            "climate_airTemperature_mean",
            "climate_airTemperature_std",
            "climate_dewTemperature_mean",
            "climate_windSpeed_mean",
            "climate_seaLvlPressure_mean",
        ],
    },
    "g_all": {
        "categorical": ["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry", "site_id", "timezone"],
        "numeric": [
            "log_sqm",
            "lat",
            "lng",
            "yearbuilt",
            "numberoffloors",
            "climate_airTemperature_mean",
            "climate_airTemperature_std",
            "climate_dewTemperature_mean",
            "climate_windSpeed_mean",
            "climate_seaLvlPressure_mean",
        ],
    },
    "g_all_nosite": {
        "categorical": ["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry"],
        "numeric": [
            "log_sqm",
            "lat",
            "lng",
            "yearbuilt",
            "numberoffloors",
            "climate_airTemperature_mean",
            "climate_airTemperature_std",
            "climate_dewTemperature_mean",
            "climate_windSpeed_mean",
            "climate_seaLvlPressure_mean",
        ],
    },
}


def read_splits() -> pd.DataFrame:
    frames = []
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(SPLITS_DIR / f"p1_{split}_buildings.csv")
        df["split"] = split
        frames.append(df[["building_id", "split"]])
    return pd.concat(frames, ignore_index=True)


def load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(PROCESSED_DIR / "d_clean_buildings.csv")
    splits = read_splits()
    metadata = metadata.merge(splits, on="building_id", how="inner")
    metadata["log_sqm"] = np.log1p(metadata["sqm"])
    for col in ["lat", "lng", "yearbuilt", "numberoffloors"]:
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")
    weather = pd.read_csv(WEATHER_PATH, parse_dates=["timestamp"])
    climate_cols = ["airTemperature", "dewTemperature", "windSpeed", "seaLvlPressure"]
    climate = weather.groupby("site_id")[climate_cols].agg(["mean", "std"])
    climate.columns = [f"climate_{col}_{stat}" for col, stat in climate.columns]
    climate = climate.reset_index()
    metadata = metadata.merge(climate, on="site_id", how="left")
    return metadata.sort_values("building_id").reset_index(drop=True)


def mixed_distance_matrix(df: pd.DataFrame, categorical: list[str], numeric: list[str]) -> np.ndarray:
    n = len(df)
    parts = []
    for col in categorical:
        values = df[col].fillna("__missing__").astype(str).to_numpy()
        parts.append((values[:, None] != values[None, :]).astype("float32"))
    for col in numeric:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
        finite = np.isfinite(values)
        if finite.sum() < 2:
            continue
        col_min = np.nanmin(values)
        col_max = np.nanmax(values)
        scale = col_max - col_min
        if not np.isfinite(scale) or scale <= 0:
            continue
        filled = values.copy()
        median = np.nanmedian(filled)
        filled[~finite] = median
        dist = np.abs(filled[:, None] - filled[None, :]) / scale
        missing_penalty = np.logical_xor(finite[:, None], finite[None, :]).astype("float64") * 0.5
        both_missing = np.logical_not(finite[:, None]) & np.logical_not(finite[None, :])
        dist = np.where(both_missing, 0.0, dist + missing_penalty)
        parts.append(np.clip(dist, 0.0, 1.0).astype("float32"))
    if not parts:
        matrix = np.ones((n, n), dtype="float32")
        np.fill_diagonal(matrix, 0.0)
        return matrix
    matrix = np.mean(parts, axis=0).astype("float32")
    np.fill_diagonal(matrix, 0.0)
    return matrix


def knn_edges(distances: np.ndarray, building_ids: np.ndarray, k: int, farthest: bool = False) -> pd.DataFrame:
    rows = []
    n = len(building_ids)
    for i in range(n):
        order = np.argsort(distances[i])
        if farthest:
            order = order[::-1]
            neighbors = [j for j in order if j != i][:k]
        else:
            neighbors = [j for j in order if j != i][:k]
        for j in neighbors:
            source, target = sorted((building_ids[i], building_ids[j]))
            rows.append((source, target, float(distances[i, j])))
    edges = pd.DataFrame(rows, columns=["source", "target", "distance"])
    edges = edges.drop_duplicates(["source", "target"]).reset_index(drop=True)
    return edges


def random_edges(building_ids: np.ndarray, n_edges: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seen = set()
    rows = []
    n = len(building_ids)
    while len(rows) < n_edges:
        i, j = rng.choice(n, size=2, replace=False)
        source, target = sorted((building_ids[i], building_ids[j]))
        key = (source, target)
        if key in seen:
            continue
        seen.add(key)
        rows.append((source, target, np.nan))
    return pd.DataFrame(rows, columns=["source", "target", "distance"])


def permuted_metadata(df: pd.DataFrame, categorical: list[str], numeric: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in categorical + numeric:
        values = out[col].to_numpy(copy=True)
        rng.shuffle(values)
        out[col] = values
    return out


def graph_metrics(edges: pd.DataFrame, metadata: pd.DataFrame, graph_name: str, k: int) -> dict:
    graph = nx.Graph()
    graph.add_nodes_from(metadata["building_id"])
    graph.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    node_meta = metadata.set_index("building_id")
    edge_count = graph.number_of_edges()
    possible_edges = graph.number_of_nodes() * (graph.number_of_nodes() - 1) / 2
    same_use = []
    same_site = []
    same_split = []
    for source, target in graph.edges():
        same_use.append(node_meta.loc[source, "primaryspaceusage"] == node_meta.loc[target, "primaryspaceusage"])
        same_site.append(node_meta.loc[source, "site_id"] == node_meta.loc[target, "site_id"])
        same_split.append(node_meta.loc[source, "split"] == node_meta.loc[target, "split"])
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
    return {
        "graph": graph_name,
        "k": k,
        "nodes": graph.number_of_nodes(),
        "edges": edge_count,
        "density": edge_count / possible_edges if possible_edges else np.nan,
        "mean_degree": float(degrees.mean()) if len(degrees) else np.nan,
        "median_degree": float(np.median(degrees)) if len(degrees) else np.nan,
        "components": nx.number_connected_components(graph),
        "largest_component_ratio": len(max(nx.connected_components(graph), key=len)) / graph.number_of_nodes(),
        "avg_clustering": nx.average_clustering(graph),
        "homophily_primary_use": float(np.mean(same_use)) if same_use else np.nan,
        "homophily_site": float(np.mean(same_site)) if same_site else np.nan,
        "same_split_edge_ratio": float(np.mean(same_split)) if same_split else np.nan,
    }


def split_edge_metrics(edges: pd.DataFrame, metadata: pd.DataFrame, graph_name: str, k: int) -> pd.DataFrame:
    node_split = metadata.set_index("building_id")["split"]
    rows = []
    for source_split in ["train", "valid", "test"]:
        nodes = set(node_split[node_split == source_split].index)
        incident = edges[edges["source"].isin(nodes) | edges["target"].isin(nodes)].copy()
        if incident.empty:
            rows.append({"graph": graph_name, "k": k, "split": source_split, "incident_edges": 0, "edges_to_train_ratio": np.nan})
            continue
        other = []
        for row in incident.itertuples(index=False):
            if row.source in nodes:
                other.append(node_split.loc[row.target])
            if row.target in nodes:
                other.append(node_split.loc[row.source])
        rows.append(
            {
                "graph": graph_name,
                "k": k,
                "split": source_split,
                "incident_edges": len(incident),
                "edges_to_train_ratio": float(np.mean([item == "train" for item in other])) if other else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_edges(edges: pd.DataFrame, graph_name: str, k: int) -> None:
    path = GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv"
    edges.to_csv(path, index=False)


def build_graphs(args: argparse.Namespace) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    metadata.to_csv(PROCESSED_DIR / "graph_metadata_features.csv", index=False)
    building_ids = metadata["building_id"].to_numpy()
    metrics = []
    split_metrics = []
    config_rows = []

    distance_cache = {}
    for graph_name, spec in GRAPH_FEATURES.items():
        distances = mixed_distance_matrix(metadata, spec["categorical"], spec["numeric"])
        distance_cache[graph_name] = distances
        for k in args.k:
            edges = knn_edges(distances, building_ids, k)
            write_edges(edges, graph_name, k)
            metrics.append(graph_metrics(edges, metadata, graph_name, k))
            split_metrics.append(split_edge_metrics(edges, metadata, graph_name, k))
            config_rows.append({"graph": graph_name, "k": k, "categorical": spec["categorical"], "numeric": spec["numeric"]})

    all_spec = GRAPH_FEATURES["g_all"]
    permuted = permuted_metadata(metadata, all_spec["categorical"], all_spec["numeric"], args.seed)
    permuted_distances = mixed_distance_matrix(permuted, all_spec["categorical"], all_spec["numeric"])
    all_distances = distance_cache["g_all"]
    for k in args.k:
        base_edges = pd.read_csv(GRAPHS_DIR / f"g_all_k{k}_edges.csv")
        controls = {
            "g_random": random_edges(building_ids, len(base_edges), args.seed + k),
            "g_permuted": knn_edges(permuted_distances, building_ids, k),
            "g_anti": knn_edges(all_distances, building_ids, k, farthest=True),
        }
        for graph_name, edges in controls.items():
            write_edges(edges, graph_name, k)
            metrics.append(graph_metrics(edges, metadata, graph_name, k))
            split_metrics.append(split_edge_metrics(edges, metadata, graph_name, k))

    pd.DataFrame(metrics).sort_values(["k", "graph"]).to_csv(TABLES_DIR / "metadata_graph_summary.csv", index=False)
    pd.concat(split_metrics, ignore_index=True).sort_values(["k", "graph", "split"]).to_csv(
        TABLES_DIR / "metadata_graph_split_edges.csv",
        index=False,
    )
    (TABLES_DIR / "metadata_graph_config.json").write_text(
        json.dumps({"k": args.k, "features": GRAPH_FEATURES, "seed": args.seed}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build metadata-induced graphs and topology/homophily diagnostics.")
    parser.add_argument("--k", type=int, nargs="+", default=[3, 5, 10, 20])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_graphs(args)
    print(f"Wrote graph edge lists to {GRAPHS_DIR}")
    print(f"Wrote graph summaries to {TABLES_DIR}")


if __name__ == "__main__":
    main()
