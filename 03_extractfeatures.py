import os
import SimpleITK as sitk
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features_refined(ct_path, mask_path):
    # Load isotropic NIfTI images
    ct_image = sitk.ReadImage(ct_path)
    mask_image = sitk.ReadImage(mask_path)
    
    # Convert to NumPy arrays (Z, Y, X order)
    ct_array = sitk.GetArrayFromImage(ct_image)
    mask_array = sitk.GetArrayFromImage(mask_image)
    
    # Find the 3D bounding box of the tumor (where mask equals 255)
    z_indices, y_indices, x_indices = np.where(mask_array == 255)
    
    z_min, z_max = z_indices.min(), z_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()
    
    print(f"-> Bounding Box encontrada:")
    print(f"   Eixo Z (Fatias): {z_min} até {z_max} ({z_max - z_min + 1} fatias)")
    print(f"   Eixo Y (Linhas): {y_min} até {y_max}")
    print(f"   Eixo X (Colunas): {x_min} até {x_max}")
    
    # Crop the volume tightly around the tumor to conserve memory and focus on the ROI
    ct_crop = ct_array[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    mask_crop = mask_array[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    
    
    min_hu, max_hu = -1000, 400
    ct_windowed = np.clip(ct_crop, min_hu, max_hu)
    ct_normalized = ((ct_windowed - min_hu) / (max_hu - min_hu) * 63).astype(np.uint8)
    
    # Store features per slice
    all_contrast = []
    all_dissimilarity = []
    all_homogeneity = []
    all_energy = []
    all_correlation = []
    
    
    for slice_idx in range(ct_normalized.shape[0]):
        ct_slice = ct_normalized[slice_idx]
        mask_slice = mask_crop[slice_idx]
        
        # Ensure the current slice actually contains tumor pixels
        if not np.any(mask_slice == 255):
            continue
            
        # Isolate the tumor in the slice. Force the background to a value outside our range (64)
        # to perfectly ignore it in the GLCM matrix later.
        tumor_slice = np.where(mask_slice == 255, ct_slice, 64)
        
        # Compute the GLCM including level 64 (matrix size: 65x65)
        glcm = graycomatrix(tumor_slice, distances=[1], angles=[0, np.pi/2], 
                            levels=65, symmetric=True, normed=True)
        
        # Remove row 64 and column 64 (representing the background) from the GLCM.
        # Then, re-normalize the matrix so that the sum of all probabilities equals 1.
        glcm_clean = glcm[:64, :64, :, :]
        
        # Prevent division by zero if the matrix is empty
        glcm_sum = np.sum(glcm_clean, axis=(0, 1), keepdims=True)
        if np.all(glcm_sum > 0):
            glcm_clean = glcm_clean / glcm_sum
        
        # Extract pure Haralick properties from the tumor (averaging across angles)
        all_contrast.append(np.mean(graycoprops(glcm_clean, 'contrast')))
        all_dissimilarity.append(np.mean(graycoprops(glcm_clean, 'dissimilarity')))
        all_homogeneity.append(np.mean(graycoprops(glcm_clean, 'homogeneity')))
        all_energy.append(np.mean(graycoprops(glcm_clean, 'energy')))
        all_correlation.append(np.mean(graycoprops(glcm_clean, 'correlation')))
        
    # Consolidate the refined biomarkers
    radiomic_features = {
        "Patient_ID": "LUNG1-001",
        "GLCM_Contrast_Refined": np.mean(all_contrast),
        "GLCM_Dissimilarity_Refined": np.mean(all_dissimilarity),
        "GLCM_Homogeneity_Refined": np.mean(all_homogeneity),
        "GLCM_Energy_Refined": np.mean(all_energy),
        "GLCM_Correlation_Refined": np.mean(all_correlation)
    }
    
    return radiomic_features

if __name__ == "__main__":
    processed_dir = "./processed_data"
    ct_clean_file = os.path.join(processed_dir, "LUNG1-001_ct_clean.nii.gz")
    mask_clean_file = os.path.join(processed_dir, "LUNG1-001_mask_clean.nii.gz")
    
    print("Iniciando Extração REFINADA de Radiômica (Ignorando o Fundo)...")
    features = extract_glcm_features_refined(ct_clean_file, mask_clean_file)
    
    df = pd.DataFrame([features])
    print("\n=== BIOMARCADORES DE TEXTURA REFINADOS ===")
    print(df.to_string(index=False))
    
    output_csv = os.path.join(processed_dir, "LUNG1-001_radiomics_refined.csv")
    df.to_csv(output_csv, index=False)
    print(f"\nDados salvos com sucesso em: {output_csv}")