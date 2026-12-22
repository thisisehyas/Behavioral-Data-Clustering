# How Reliable Are Clusters in Personality Survey Data?

This project began with a practical question about roommate matching and grew into a study of how feature representation, random initialization, and evaluation choices affect clustering results. This ongoing research is being developed into a manuscript for submission to a peer-reviewed journal.

The clearest finding so far is that **the ranking of clustering methods changed with the evaluation space**. On the original 100,000-record sample, K-Means outperformed all three deep clustering variants on all three internal metrics when evaluated in the same seven-dimensional space.

## 1. Dataset and research scope

The thesis and initial deep clustering experiments used 100,000 records from the [Roommate Pairing ML repository](https://github.com/Pradyumna-yes/Roommate-Pairing-ML-Model). The [provenance audit](reports/ipip/provenance_verification.csv) confirmed that all 50 response columns match the first 100,000 rows of the [OpenPsychometrics IPIP-FFM release](https://openpsychometrics.org/_rawdata/) in the same order, despite different column names. All 5,000,000 entries matched.

The current extension uses the full November 2018 release. Because the samples overlap, this extends the original analysis and does not constitute an independent replication.

| Stage | Records | Representation |
| --- | ---: | --- |
| Bachelor's thesis | 100,000 | 50 response columns, selected features, PCA components, and seven custom group means |
| Deep clustering experiments | 100,000 | Seven standardized group means |
| IPIP extension | 602,261 retained from 1,015,341 | 50 raw responses, 50 scored items, and five Big Five scale totals |

The seven group means were features designed for the initial experiments. The extension uses the [IPIP scoring key](https://ipip.ori.org/new_ipip-50-item-scale.htm) to calculate the five personality scales.

## 2. Research stages

### Part I — Bachelor's thesis

The thesis compared K-Means, Spectral Clustering, DBSCAN, hierarchical clustering, and Kernel K-Means across several feature representations. It also explored whether cluster membership could contribute to a roommate matching score.

- Spectral Clustering on three composite features achieved a silhouette score of approximately 0.71 on a sample of 3,000 records. DBSCAN on the 50 response columns achieved approximately 0.69. These scores describe separation within their respective representations.
- The [matching experiment](notebooks/thesis_clustering_and_compatibility_scoring.ipynb) evaluated approximately 500,000 pairs using 70% cosine similarity and 30% cluster-membership similarity. The resulting 0–4 score measures similarity.

The thesis was defended and received **20/20**.

[Thesis overview and methodology](./bachelor-thesis/) · [English research summary (PDF)](./bachelor-thesis/Research-Summary-English.pdf)

### Part II — Deep clustering and evaluation

The experiments compared K-Means with Deep Embedded Clustering (DEC) using either a frozen or a fine-tuned encoder, and with Improved Deep Embedded Clustering (IDEC), which adds a reconstruction loss.

- **Evaluation space.** The deep models appeared stronger in their own learned spaces. In the shared input space, K-Means ranked first on the Silhouette, Davies–Bouldin, and Calinski–Harabasz indices.
- **Stability.** Pairwise Adjusted Rand Index comparisons showed similar partitions for four of five DEC runs. The fifth seed produced a substantially different partition.
- **Structure preservation.** Unrestricted encoder fine-tuning preserved as little as 1.8% of the original nearest-neighbor relationships. IDEC reduced this distortion, especially in local neighborhoods. The distance analysis covered all 4,999,950,000 unique pairs.

These results informed the selection of IDEC for further analysis. The [experiment documentation](docs/experiments/) covers hyperparameter sensitivity, cluster counts, and encoder training.

### Part III — Full IPIP data extension · In progress

Do clusters emerge more clearly from 50 scored items or from five personality scale totals? The next experiments will test each representation against simulated data without distinct groups, then compare classical and deep clustering methods for stability across random seeds and preservation of local neighborhoods.

The [preprocessing notebook](notebooks/ipip/01_dataset_provenance_and_quality_audit.ipynb) checks response quality and prepares the three representations listed above.

- **Response quality.** The [cleaning summary](reports/ipip/cleaning_summary.csv) tracks complete responses, the single-submission IP filter (`IPC = 1`), and exclusions for constant answers or completion times below 50 seconds.
- **Scale reliability.** After reverse scoring, [Cronbach's alpha](reports/ipip/reliability_summary.csv) ranged from 0.80 to 0.90 across the five scales.



## 3. Repository guide

| Location | Contents |
| --- | --- |
| [bachelor-thesis/](./bachelor-thesis/) | Undergraduate thesis overview, and English research summary |
| [notebooks/](notebooks/) | Thesis, deep clustering, and IPIP analyses |
| [src/dec/](src/dec/) | Autoencoder, clustering layer, and training code |
| [experiments/](experiments/), [analysis/](analysis/), [docs/](docs/) | Experiment scripts, evaluation, and documentation |
| [final_dec_results/](final_dec_results/), [final_idec_results/](final_idec_results/) | Saved metrics and visualizations |
| [configs/ipip/](configs/ipip/), [reports/ipip/](reports/ipip/), [figures/ipip/](figures/ipip/) | Preprocessing settings, summary tables, and plots |

## 4. Setup and reproducibility

Create a Python 3.12 virtual environment, activate it, and install the [pinned dependencies](requirements.txt) from the repository root. Select the same environment as your notebook kernel.

```bash
python -m pip install -r requirements.txt
```

### Part I — Classical clustering and matching

Start with `dataset/primary_dataset.xlsx`. Use the [K-Means notebook](notebooks/thesis_kmeans_clustering.ipynb) and [comparative clustering notebook](notebooks/thesis_comparative_clustering.ipynb) to explore the feature representations and algorithms. Run the [compatibility scoring notebook](notebooks/thesis_clustering_and_compatibility_scoring.ipynb) to compute pairwise scores.

### Part II — Deep clustering experiments

Use the seven standardized features in `dataset/X_scaled.csv` with the [DEC](notebooks/research_final_dec.ipynb) and [IDEC](notebooks/research_final_idec.ipynb) notebooks. For the five-seed comparisons, follow the configurations in [experiments/](experiments/) and use the corresponding [analysis scripts](analysis/) to aggregate results. The [experiment notes](docs/experiments/) describe the evaluation protocols.

### Part III — IPIP preprocessing

Place `IPIP-FFM-data-8Nov2018.zip` in `dataset/raw/` or let [Notebook 01](notebooks/ipip/01_dataset_provenance_and_quality_audit.ipynb) download it. Run all cells to regenerate the figures, configuration, and quality and reliability summaries. The notebook verifies three Parquet files in `dataset/processed/ipip/`. Raw and processed records stay local. The [provenance audit](reports/ipip/provenance_verification.csv) was completed separately.
