import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test


PROCESSED_DIR = "./processed_data"
IA_CLUSTERED_CSV = os.path.join(PROCESSED_DIR, "dataset_radiomics_refined_clustered.csv")
CLINICAL_CSV = "./NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv"
OUTPUT_PLOT = os.path.join(PROCESSED_DIR, "survival_kaplan_meier_real_plot.png")

# Verification
if not os.path.exists(IA_CLUSTERED_CSV):
    raise FileNotFoundError(f"Missing IA cluster data at {IA_CLUSTERED_CSV}. Please run script 04 refined.")
if not os.path.exists(CLINICAL_CSV):
    raise FileNotFoundError(f"Missing real clinical file at {CLINICAL_CSV}.")

# Load Datasets
print("Loading IA Phenotypic clusters...")
df_ia = pd.read_csv(IA_CLUSTERED_CSV)

print("Loading real hospital clinical data...")
df_clinical = pd.read_csv(CLINICAL_CSV)

# Data Alignment (Merge)
# Standardization of column names to ensure perfect key alignment
df_clinical = df_clinical.rename(columns={'PatientID': 'Patient_ID'})

print("Merging IA radiomic phenotypes with real clinical outcomes...")
df_final = pd.merge(df_ia, df_clinical, on="Patient_ID", how="inner")
print(f"-> Successfully aligned {len(df_final)} patients with complete clinical data.")

# Extracting Real Variables for Survival Analysis
# Modifying variable names based on official TCIA schema
time_col = 'Survival.time'
event_col = 'deadstatus.event'

# Clean data: drop rows where survival data could be missing (NaN)
df_final = df_final.dropna(subset=[time_col, event_col])

# Setting up Kaplan-Meier Model
kmf_cluster1 = KaplanMeierFitter()
kmf_cluster2 = KaplanMeierFitter()

mask_cluster1 = (df_final['Cluster_Assignment'] == 0)
mask_cluster2 = (df_final['Cluster_Assignment'] == 1)

# Statistical Log-Rank Test (Real Data)
results_logrank = logrank_test(
    df_final.loc[mask_cluster1, time_col],
    df_final.loc[mask_cluster2, time_col],
    event_observed_A=df_final.loc[mask_cluster1, event_col],
    event_observed_B=df_final.loc[mask_cluster2, event_col]
)

p_value = results_logrank.p_value
print(f"\n=== REAL SURVIVAL ANALYSIS STATISTICAL SUMMARY ===")
print(f"-> Log-Rank Test executed on real dataset.")
print(f"   Chi-squared statistic: {results_logrank.test_statistic:.4f}")
print(f"   P-Value: {p_value:.6e}")
if p_value < 0.05:
    print("   [STATISTICALLY SIGNIFICANT] The radiomic textures extracted by your AI partition patients into distinct clinical risk profiles!")
else:
    print("   [NOT SIGNIFICANT] No statistical survival discrepancy found between texture groups.")

# Scientific Plotting
plt.figure(figsize=(9, 6), dpi=300)

# Plot Curve for Cluster 1 (Homogeneous - Blue)
kmf_cluster1.fit(
    df_final.loc[mask_cluster1, time_col], 
    event_observed=df_final.loc[mask_cluster1, event_col], 
    label=f"Cluster 1: Homogeneous Profile (n={np.sum(mask_cluster1)})"
)
kmf_cluster1.plot_survival_function(color='#1f77b4', linewidth=2.5, ci_show=True)

# Plot Curve for Cluster 2 (Heterogeneous - Red)
kmf_cluster2.fit(
    df_final.loc[mask_cluster2, time_col], 
    event_observed=df_final.loc[mask_cluster2, event_col], 
    label=f"Cluster 2: Heterogeneous Profile (n={np.sum(mask_cluster2)})"
)
kmf_cluster2.plot_survival_function(color='#d62728', linewidth=2.5, ci_show=True)


plt.title("Translational Radiomics: Real Kaplan-Meier Survival Stratification", fontsize=13, weight='bold', pad=15)
plt.xlabel("Timeline (Days)", fontsize=11)
plt.ylabel("Overall Survival Probability", fontsize=11)
plt.ylim(0, 1.05)
plt.grid(True, linestyle='--', alpha=0.3)

# Add p-value into plot area
plt.text(
    x=df_final[time_col].max() * 0.05, y=0.15, 
    s=f"Log-Rank Test\nReal p-value: {p_value:.4f}", 
    fontsize=10, weight='bold', 
    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
)

plt.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none', fontsize=9.5)
plt.tight_layout()

plt.savefig(OUTPUT_PLOT)
plt.close()

print(f"\n[+] High-resolution REAL Kaplan-Meier curve exported to: {OUTPUT_PLOT}")
print("=========================================================")