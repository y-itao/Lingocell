# Reference tables of the tutorials

Small tables accompanying the tutorials. They provide published competitor benchmark values from the
manuscript (supplementary tables) for side-by-side comparison next to live LingoCell computations,
prototype display metadata for Fig. 2d, and the annotated niches and cohort indices of CRC section P5
used to reproduce the exact Fig. 6 cohorts while computing all embeddings, donor influences, and
perturbation edits live.

| File | Content | Tutorial |
| :--- | :--- | :---: |
| `clustering_published.csv` | Leiden ARI / NMI of the eight representation methods on PBMC10K and Pancreas (Supplementary Table S2) | 01 |
| `pancreas_scib_metrics_published.csv` | Raw scIB metrics of the eleven compared methods on Pancreas; their min–max-scaled means are the scores of Supplementary Table S3 | 01 |
| `prototype_landscape.csv` | The 206 cell types of the prototype landscape (Fig. 2d): display class and number of pretraining cells | 02 |
| `prototype_similarity_nodes.csv` | The 29 representative prototypes of the similarity diagram (Fig. 2d) and their families | 02 |
| `zeroshot_published.csv` | Zero-shot annotation on Pancreas: Top-1, Top-5 and macro-F1 (Supplementary Table S4a) | 02 |
| `crc_p5_cell_annotation.csv.gz` | Section P5, one row per cell: cell class used for the perturbation experiment, functional niche (Fig. 6e) and anchor T cells of the two reference environments (Fig. 6f) | 06 |
| `crc_p5_perturbation_observers.csv` | Pole cells and observers of the T-cell, macrophage and tumor-cell perspectives (Fig. 6f–i) | 06 |
| `crc_p5_perturbation_donors.csv.gz` | The fibroblast donors (Fig. 6g–i) with their published influence | 06 |
