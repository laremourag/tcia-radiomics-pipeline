# 🧬 Translational Radiomics & Unsupervised Phenotyping on Thoracic CT Scans
**Author:** Larissa Gonçalves  
**Affiliation:** Nuclear Engineering Program – COPPE/UFRJ  
**Field:** Medical Physics / Biomedical Data Science / Computer Vision / Image Analysis 

---

## Project Overview
This repository hosts a complete, end-to-end **Translational Radiomics and Machine Learning pipeline** designed to extract 3D texture biomarkers from Computed Tomography (CT) scans. Using the public **NSCLC-Radiomics (TCIA)** dataset, the architecture processes volumetric medical images, isolates lung tumor regions of interest (ROIs), extracts multi-dimensional Haralick texture features, and applies unsupervised learning to map data-driven phenotypes directly to real-world clinical survival outcomes.

---

## Repository Architecture & Pipeline Stages

The workflow is engineered across 5 modular Python scripts to ensure data reproducibility, memory efficiency, and mathematical rigor:

### 1. Data Cleaning & Alignment (`01_data_scraping.py` & `02_patch_alignment.py`)
* **The Challenge:** Raw hospital CT data is highly anisotropic (non-uniform voxel spacing across X, Y, and Z axes). Geometric anomalies and voxel spacing instabilities were flagged on the terminal, with uniformity deviations reaching up to `2.44` in subjects like `LUNG1-014` and `LUNG1-021`.
* **The Solution:** Implemented **3D Isotropic Resampling** using `SimpleITK`. Volumes were standardized via trilinear interpolation onto a uniform $1 \times 1 \times 1 \text{ mm}^3$ grid, while radiotherapy segmentation masks were coregistered using Nearest-Neighbor interpolation.

### 2. Surgical Signal Extraction & Textural Profiling (`03_radiomics_extraction.py`)
* **HU Windowing:** Intensity values were clipped between $-1000 \text{ HU}$ and $+400 \text{ HU}$ to isolate soft tissues and lung parenchyma, eliminating confounding signals from dense bone structures or external air.
* **3D Bounding Box:** Automated cubic subarray cropping around the volumetric ROI coordinates (`np.where`) to optimize CPU execution and drastically reduce RAM usage.
* **Surgical GLCM Trimming:** Continuous voxel values were compressed into 64 gray levels. To eliminate background voxel-pair combinations within the bounding box, background voxels were forced to a dummy value of 64. The matrix was built on 65 levels, and cropped at `[:64, :64]` before probabilistic normalization, preventing empty spaces from corrupting the Haralick calculations.

### 3. Dimensionality Reduction & Outlier Mitigation (`04_statistical_analysis_refined.py`)
* **Outlier Auditing:** Initial exploratory runs isolated patient `LUNG1-027` into a standalone partition due to an extreme GLCM Contrast value of `82.31` (versus the cohort median of `10.51`). Retaining this outlier skewed the `StandardScaler` variance, flattening variations among the other patients.
* **Refinement & PCA:** Surgical removal of patient 27 allowed proper Z-score normalization. Principal Component Analysis (PCA) achieved outstanding dimensionality reduction, with **Principal Component 1 (PC1) capturing 74.65%** and **PC2 capturing 14.66%**, retaining **89.31% of the total variance in a 2D space**.
* **K-Means Phenotyping:** The remaining 34 typical patients were stratified into two balanced subgroups: **Cluster 1 (n=21)** and **Cluster 2 (n=13)**.

### 4. Translational Medical Analysis (`05_clinical_survival_real.py`)
* **Clinical Data Merge:** Aligned data-driven texture clusters with verified hospital medical records (`NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv`) via an inner join on patient IDs.
* **Survival Modeling:** Modeled overall survival time in days (`Survival.time`) and death events (`deadstatus.event`) utilizing the `lifelines` engine to generate Kaplan-Meier survival curves and calculate the Log-Rank hypothesis test.

---

## Key Results & Visualizations

### 1. Refined Texture Phenotyping Vector Space (PCA & K-Means)
The horizontal axis (PC1) mathematically serves as a continuous spectrum of tumor structural heterogeneity. 

![Refined Texture Space](./processed_data/radiomics_clusters_refined_plot.png)

* **Anchor Profiles:** * `LUNG1-035` (Far Left): Minimum Contrast (1.29) / Maximum Homogeneity (0.67) ➔ *Highly uniform tumor tissue*.
  * `LUNG1-015` (Far Right): Maximum Contrast (25.56) / Minimum Homogeneity (0.34) ➔ *Highly chaotic, heterogeneous mass suggesting structural necrosis or mixed stroma*.

### 2. Kaplan-Meier Survival Stratification (Real Hospital Data)
The pipeline integrated radiomic partitions with actual survival timelines to test the biological impact of the clusters.

![Kaplan-Meier Curve](./processed_data/survival_kaplan_meier_real_plot.png)

* **Statistical Summary:** Log-Rank $\chi^2 = 1.8185$, **P-Value = 0.1775**.
* **Scientific Insights:** Although not globally significant under the traditional $\alpha = 0.05$ threshold due to the constrained pilot sample size ($N=34$), the curve displays a sharp, accelerated drop in survival probability for the heterogeneous phenotype (**Cluster 2 - Red**) up to approximately 200 days post-diagnosis, reinforcing the clinical hypothesis of early textural aggression.

---

## Technical Discussion & Future Milestones

The p-value of `0.1775` represents a classic challenge in clinical data science, heavily driven by three known methodological factors:
1. **Pilot Sample Size Limitation:** Small sample partitions expand statistical confidence bands (visible as wide shaded intervals on the plot), decreasing Log-Rank mathematical sensitivity.
2. **Clinical Confounders:** Survival curves do not account for major independent variables like TNM clinical staging or surgical and chemoradiotherapy interventions.
3. **Histological Mixture:** The baseline dataset merges distinct cell lines (Adenocarcinomas vs. Squamous Cell Carcinomas), which possess fundamentally different necrotic behaviors and survival dynamics.

### Future Roadmap:
* [ ] Expand the automated pipeline execution loop across the entire master database (>400 patients) to shrink confidence intervals.
* [ ] Implement a multivariate Cox Proportional Hazards model to adjust for TNM stage, age, and gender.
* [ ] Run stratified Log-Rank evaluations strictly isolated within a single histological cell type line.

---
*Developed as part of academic research in Medical Physics, Data Science and Image Analysis inside the Nuclear Engineering Program at COPPE/UFRJ.*