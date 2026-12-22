"""Unsupervised job-role clustering using TF-IDF, SVD, and K-Means.

Evaluates multiple `k` values using Silhouette Score, Calinski-Harabasz, and
Davies-Bouldin metrics, projects postings onto 2D PCA coordinates for Plotly
visualization, and auto-describes every cluster from actual titles and skills.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from src.models.model_evaluation import compute_clustering_metrics
from src.models.model_preprocessing import prepare_clustering_corpus, save_artifact

logger = logging.getLogger(__name__)


def _build_cluster_label(cluster_id: int, top_titles: List[str], top_skills: List[str]) -> str:
    """Create a transparent, data-derived label from actual top skills/titles."""
    lead_skills = ", ".join(top_skills[:2]) if top_skills else ""
    lead_title = top_titles[0] if top_titles else "General Roles"
    if lead_skills:
        return f"C{cluster_id}: {lead_skills} ({lead_title[:28]})"
    return f"C{cluster_id}: {lead_title[:36]}"


def train_job_clusters(
    jobs_df: pd.DataFrame,
    *,
    source_key: Optional[str] = "multi_ats_job_postings",
    k_candidates: Sequence[int] = (6, 8, 10, 12),
    svd_components: int = 30,
    max_rows: Optional[int] = 40_000,
    random_state: int = 42,
    save_model: bool = True,
    artifact_name: str = "job_role_clustering.joblib",
) -> Dict[str, object]:
    """Fit TF-IDF + SVD + K-Means, pick optimal `k` by silhouette, and profile clusters."""
    corpus = prepare_clustering_corpus(
        jobs_df,
        source_key=source_key,
        require_skills=True,
        max_rows=max_rows,
        random_state=random_state,
    )
    if len(corpus) < max(k_candidates) * 10:
        return {
            "status": "insufficient_data",
            "records_clustered": int(len(corpus)),
            "k_evaluation": pd.DataFrame(),
            "best_k": None,
            "best_metrics": None,
            "cluster_profiles": pd.DataFrame(),
            "cluster_skill_matrix": pd.DataFrame(),
            "projected_points": pd.DataFrame(),
            "saved_path": None,
        }

    text_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=4000,
                    min_df=5,
                    max_df=0.7,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=random_state)),
            ("norm", Normalizer(copy=False)),
        ]
    )
    features = text_pipeline.fit_transform(corpus["combined_text"])
    logger.info("Clustering feature matrix: %s", features.shape)

    k_rows: List[Dict[str, object]] = []
    fitted_models: Dict[int, MiniBatchKMeans] = {}
    for k in k_candidates:
        km = MiniBatchKMeans(
            n_clusters=int(k),
            batch_size=2048,
            n_init=10,
            random_state=random_state,
        )
        labels = km.fit_predict(features)
        metrics = compute_clustering_metrics(features, labels, random_state=random_state)
        logger.info(
            "  K=%d -> silhouette=%.4f | CH=%.2f | DB=%.4f | inertia=%.2f",
            k,
            metrics["silhouette_score"],
            metrics["calinski_harabasz"],
            metrics["davies_bouldin"],
            km.inertia_,
        )
        k_rows.append(
            {
                "k": int(k),
                **metrics,
                "inertia": round(float(km.inertia_), 2),
            }
        )
        fitted_models[int(k)] = km

    k_eval_df = pd.DataFrame(k_rows).sort_values("silhouette_score", ascending=False).reset_index(drop=True)
    best_k = int(k_eval_df.iloc[0]["k"])
    best_km = fitted_models[best_k]
    best_labels = best_km.labels_
    best_metrics = k_eval_df.iloc[0].to_dict()

    corpus["cluster_id"] = best_labels

    # Profile each cluster using actual titles and skills
    profile_rows: List[Dict[str, object]] = []
    cluster_label_map: Dict[int, str] = {}
    global_skill_counter: Counter[str] = Counter()
    cluster_skill_counters: Dict[int, Counter[str]] = {}

    for cid, grp in corpus.groupby("cluster_id"):
        title_counts = grp["normalized_title"].value_counts().head(5)
        top_titles = [str(t) for t in title_counts.index]

        sc: Counter[str] = Counter()
        for sl in grp["skills_list"]:
            sc.update(sl)
        cluster_skill_counters[int(cid)] = sc
        global_skill_counter.update(sc)
        top_skills = [s for s, _ in sc.most_common(8)]

        label = _build_cluster_label(int(cid), top_titles, top_skills)
        cluster_label_map[int(cid)] = label
        profile_rows.append(
            {
                "cluster_id": int(cid),
                "cluster_label": label,
                "job_count": int(len(grp)),
                "share_pct": round(float(len(grp) / len(corpus) * 100), 2),
                "top_roles": ", ".join(top_titles[:4]),
                "top_skills": ", ".join(top_skills[:6]),
            }
        )

    profiles_df = pd.DataFrame(profile_rows).sort_values("job_count", ascending=False).reset_index(drop=True)

    # Cluster x top-skill prevalence matrix (% of postings in cluster mentioning skill)
    top_global_skills = [s for s, _ in global_skill_counter.most_common(15)]
    mat_rows: Dict[str, List[float]] = {}
    row_labels: List[str] = []
    for row in profiles_df.itertuples(index=False):
        cid = int(row.cluster_id)
        row_labels.append(str(row.cluster_label))
        sc = cluster_skill_counters[cid]
        denom = max(int(row.job_count), 1)
        for sk in top_global_skills:
            mat_rows.setdefault(sk, []).append(round((sc.get(sk, 0) / denom) * 100, 1))
    cluster_skill_matrix = pd.DataFrame(mat_rows, index=row_labels)

    # 2D PCA projection for interactive visualization
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(features)
    projected_df = pd.DataFrame(
        {
            "job_id": corpus["job_id"].values if "job_id" in corpus.columns else range(len(corpus)),
            "normalized_title": corpus["normalized_title"].values,
            "cluster_id": best_labels,
            "cluster_label": [cluster_label_map[int(c)] for c in best_labels],
            "pc1": np.round(coords[:, 0], 4),
            "pc2": np.round(coords[:, 1], 4),
        }
    )

    saved_path = None
    if save_model:
        bundle = {
            "text_pipeline": text_pipeline,
            "kmeans": best_km,
            "pca": pca,
            "best_k": best_k,
            "cluster_labels": cluster_label_map,
            "metrics": best_metrics,
            "k_evaluation": k_rows,
            "source_key": source_key,
            "records_clustered": int(len(corpus)),
        }
        saved_path = save_artifact(bundle, artifact_name)

    return {
        "status": "trained",
        "records_clustered": int(len(corpus)),
        "k_evaluation": k_eval_df.sort_values("k").reset_index(drop=True),
        "best_k": best_k,
        "best_metrics": best_metrics,
        "cluster_profiles": profiles_df,
        "cluster_skill_matrix": cluster_skill_matrix,
        "projected_points": projected_df,
        "pca_explained_variance_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
        "saved_path": str(saved_path) if saved_path else None,
    }
