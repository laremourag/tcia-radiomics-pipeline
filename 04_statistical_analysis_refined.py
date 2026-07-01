import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


PROCESSED_DIR = "./processed_data"
INPUT_CSV = os.path.join(PROCESSED_DIR, "dataset_radiomics_final.csv")
OUTPUT_PLOT = os.path.join(PROCESSED_DIR, "radiomics_clusters_refined_plot.png")
OUTPUT_CSV = os.path.join(PROCESSED_DIR, "dataset_radiomics_refined_clustered.csv")

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"Master feature sheet not found at {INPUT_CSV}")

# 1. Load the computed radiomics dataset
print("Loading master radiomics spreadsheet...")
df_raw = pd.read_csv(INPUT_CSV)

# CRITICAL REFINEMENT: Removing the extreme textural outlier (LUNG1-027)
print("-> Applying cohort refinement: Removing extreme outlier LUNG1-027...")
df = df_raw[df_raw["Patient_ID"] != "LUNG1-027"].reset_index(drop=True)

# Extract features names (excluding the Patient ID column)
feature_cols = [col for col in df.columns if col != "Patient_ID" and col != "Cluster_Assignment"]
X = df[feature_cols].values
patient_ids = df["Patient_ID"].values

print(f"-> Successfully loaded refined cohort: {len(patient_ids)} patients across {len(feature_cols)} dimensions.")

# 2. Data Standardization (Z-Score Scaling)
# Now the mean and standard deviation are calculated without the outlier's distortion!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("-> Recalculated Z-score standardization applied successfully.")

# 3. Dimensionality Reduction via PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_
print(f"-> PCA applied. Variance explained: PC1 = {explained_variance[0]*100:.2f}%, PC2 = {explained_variance[1]*100:.2f}%")
print(f"   Total variance captured by refined 2D representation: {np.sum(explained_variance)*100:.2f}%")

# 4. Unsupervised Machine Learning: K-Means Clustering (Balanced Groups)
n_clusters = 2
kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
kmeans.fit(X_scaled)
df['Cluster_Assignment'] = kmeans.labels_

print("\n=== REFINED PATIENT CLUSTERING SUMMARY ===")
for c in range(n_clusters):
    cohort_size = np.sum(kmeans.labels_ == c)
    print(f" Cluster {c} (Phenotype {c+1}): {cohort_size} patients mapped.")

# Save updated refined dataset
df.to_csv(OUTPUT_CSV, index=False)
print(f"-> Refined cohort profile exported to: {OUTPUT_CSV}")

# 5. Advanced Scientific Visualization (Matplotlib Export)
plt.figure(figsize=(10, 7), dpi=300)
colors = ['#1f77b4', '#d62728']  # Clean academic contrast palette (Blue and Red)
markers = ['o', 'D']             # Circles and Diamonds

for c in range(n_clusters):
    cluster_mask = (kmeans.labels_ == c)
    plt.scatter(
        X_pca[cluster_mask, 0], 
        X_pca[cluster_mask, 1],
        color=colors[c],
        marker=markers[c],
        s=100,
        edgecolor='k',
        alpha=0.85,
        label=f'Cluster {c+1} (Phenotypic Subgroup)'
    )

# Annotate representative patients in the new expanded space
# Let's label the most extreme points of each side to understand the new layout
for i, txt in enumerate(patient_ids):
    if txt in ["LUNG1-035", "LUNG1-001", "LUNG1-015", "LUNG1-005"]:
        plt.annotate(
            txt, 
            (X_pca[i, 0], X_pca[i, 1]), 
            textcoords="offset points", 
            xytext=(0,10), 
            ha='center', 
            fontsize=9, 
            weight='bold'
        )

plt.title("Refined Texture Phenotyping Vector Space (Outlier Removed)", fontsize=14, weight='bold', pad=15)
plt.xlabel(f"Principal Component 1 ({explained_variance[0]*100:.1f}% Variance Explained)", fontsize=11)
plt.ylabel(f"Principal Component 2 ({explained_variance[1]*100:.1f}% Variance Explained)", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='best', frameon=True, facecolor='white', edgecolor='none')
plt.tight_layout()

# Save the scientific plot to disk
plt.savefig(OUTPUT_PLOT)
plt.close()
print(f"\n[+] High-resolution refined plot successfully exported to: {OUTPUT_PLOT}")
print("=========================================================")