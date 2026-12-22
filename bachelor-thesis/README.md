# Modeling Roommate Compatibility through Psychological and Personality Data Analysis

**Bachelor's Thesis in Computer Engineering**  

[English Research Summary](./Research-Summary-English.pdf) ·
[Implementation](#7-implementation) ·
[Subsequent Research](#9-subsequent-research)

## 1. Overview

My experience living in a university dormitory motivated a practical
research question: could patterns in personality and behavioural data
help identify potentially compatible roommates?

To investigate this question, I developed an unsupervised machine
learning pipeline that processed 100,000 survey responses, compared
five families of clustering algorithms, and incorporated the resulting
cluster structure into a pairwise recommendation system.

The project connected exploratory data analysis, feature engineering,
comparative algorithm evaluation, hierarchical pattern discovery,
and recommendation system design within a single computational
pipeline.

The thesis was defended before my supervisor and a second faculty
member and received the highest possible grade of **20/20**.

## 2. Research Objectives

- Investigate whether meaningful cluster structures emerge from
  high-dimensional personality survey data.
- Examine how different feature representations influence clustering
  performance.
- Compare clustering algorithms based on different mathematical
  assumptions.
- Explore whether finer behavioural patterns can be identified
  within broader population groups.
- Develop an interpretable scoring mechanism for ranking potential
  roommates by profile similarity.

## 3. Dataset and Feature Engineering

The original dataset was obtained from the
[Roommate Pairing ML repository](https://github.com/Pradyumna-yes/Roommate-Pairing-ML-Model).

| Property | Description |
|---|---|
| Survey records | 100,000 |
| Original features | 50 |
| Custom composite features | 7 |
| Learning paradigm | Unsupervised learning |
| Application | Exploratory roommate recommendation |

The preprocessing pipeline included exploratory data analysis,
missing-value handling, outlier inspection, feature aggregation,
and standardisation.

To investigate the influence of feature representation on clustering,
I experimented with four representations:

- The original 50-dimensional feature space.
- A subset of ten selected features.
- Principal components obtained through PCA.
- Seven composite features calculated using group means.

The seven composite features were designed using the feature labels
available in the original dataset.

| Composite feature | Number of items |
|---|---:|
| Lifestyle | 8 |
| Interests and Activities | 8 |
| Communication and Interaction | 8 |
| Responsibility and Organisation | 5 |
| Social Engagement and Behaviour | 9 |
| Emotional Regulation and Stability | 6 |
| Openness and Core Beliefs | 6 |
| **Total** | **50** |

## 4. Methodology

### Comparative Clustering

Five clustering families were investigated to examine the data
under different assumptions about cluster geometry, density, and
structure.

| Algorithm | Research purpose |
|---|---|
| K-Means | Establish a centroid-based baseline |
| Spectral Clustering | Investigate graph-based cluster structure |
| DBSCAN | Explore density-based groups and noise |
| Hierarchical Clustering | Identify nested groups and subgroups |
| Kernel K-Means | Investigate non-linear cluster structure |

Clustering performance was assessed using three complementary
internal validation metrics:

- **Silhouette Score:** cohesion and separation of clusters.
- **Davies–Bouldin Index:** similarity between clusters relative
  to their internal dispersion.
- **Calinski–Harabasz Index:** between-cluster dispersion relative
  to within-cluster dispersion.

### Multi-Level Clustering

Following the comparative experiments, I investigated the internal
structure of the major clusters through hierarchical analysis.

Kernel K-Means was subsequently applied within individual branches
to explore whether non-linear clustering would reveal additional
substructure.

The resulting groups were examined through their feature profiles
to interpret differences in response patterns across the dataset.

## 5. Selected Results

| Method | Feature representation | Silhouette Score |
|---|---|---:|
| Spectral Clustering | Three composite features (3,000 records) | ~0.71 |
| DBSCAN | Original 50 features | ~0.69 |

The experiments revealed two principal groups alongside finer
subgroups identified through hierarchical analysis.

Kernel K-Means largely reproduced the groupings obtained through
the hierarchical pipeline, providing preliminary evidence of
structural agreement across different clustering approaches.

The experiments also demonstrated that feature representation
influenced the apparent separation of clusters. Internal validation
scores should therefore be interpreted within their corresponding
feature spaces.

## 6. Compatibility Scoring and Recommendation

A central contribution of the thesis was the development of a
hybrid scoring mechanism that combined two sources of information:

- **Individual-level similarity:** cosine similarity between
  individual feature vectors.
- **Cluster-level similarity:** similarity derived from the
  clusters associated with each individual.

I experimented with alternative weighting schemes and examined
their effects on the distribution and discriminative capacity
of the resulting scores.

The selected weighting scheme was:

| Component | Weight |
|---|---:|
| Individual-level similarity | 70% |
| Cluster-level similarity | 30% |

The combined score was mapped to a scale of 0–4 to facilitate
interpretation and candidate ranking.

Approximately **500,000 candidate pairs** were evaluated, producing
ranked roommate recommendations based on the similarity of their
profiles.

## 7. Implementation

The implementation is organised across three Jupyter notebooks.
The notebooks are listed in their intended execution order.

| Notebook | Description |
|---|---|
| [01 — K-Means Clustering](../notebooks/thesis_kmeans_clustering.ipynb) | Exploratory analysis, feature engineering, and baseline clustering |
| [02 — Comparative Clustering](../notebooks/thesis_comparative_clustering.ipynb) | Comparison of clustering algorithms and feature representations |
| [03 — Clustering and Compatibility Scoring](../notebooks/thesis_clustering_and_compatibility_scoring.ipynb) | Multi-level clustering, hybrid scoring, and candidate ranking |

The datasets and generated outputs are available in the
[dataset directory](../dataset/). Project dependencies are listed
in [requirements.txt](../requirements.txt).

## 8. Limitations and Research Implications

The absence of observed roommate satisfaction outcomes limits
the conclusions that can be drawn about real-world compatibility.
The recommendation score quantifies profile similarity, and its
predictive validity remains an open empirical question.

The custom feature groupings and the dependence of internal
clustering metrics on feature representation also motivated
further investigation into the reliability and interpretation
of the discovered clusters.

These questions became the starting point for my subsequent
research.

## 9. Subsequent Research

After graduation, I continued developing this project to investigate
a broader methodological question: how reliably can unsupervised
learning recover structure from large-scale personality survey data?

The research has since expanded to include:

- Deep Embedded Clustering (DEC) and Improved Deep Embedded
  Clustering (IDEC).
- Autoencoder training and representation learning.
- Hyperparameter sensitivity and clustering stability across
  random initialisations.
- Evaluation across original and learned feature spaces.
- Preservation of local neighbourhoods and global data geometry.
- Dataset provenance verification and analysis of the full
  IPIP-FFM dataset containing over one million survey records.

This ongoing research is being developed into a manuscript for
submission to a peer-reviewed journal.

[Explore the ongoing research and implementation](../README.md)