import os
import glob
import SimpleITK as sitk
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops


BASE_DATASET_PATH = r"C:\Users\Larissa M\OneDrive\Área de Trabalho\Projects\masters\TCIA RADIOMICS\manifest-1782414034349\NSCLC-Radiomics"
OUTPUT_DIR = "./processed_data"
MIN_HU, MAX_HU = -1000, 400  # Lung tissue windowing parameters

os.makedirs(OUTPUT_DIR, exist_ok=True)


def find_patient_folders(patient_path):
    """
    Dynamically scans the TCIA directory tree for a specific patient 
    to robustly isolate the CT scan series and the Segmentation file.
    """
    all_dirs = [d for d in glob.glob(os.path.join(patient_path, "**"), recursive=True) if os.path.isdir(d)]
    
    ct_dir = None
    seg_dir = None
    
    for d in all_dirs:
        dcm_count = len([f for f in os.listdir(d) if f.endswith('.dcm')])
        
        # Clinical CT series usually contain a large stack of slices (e.g., > 50)
        if dcm_count > 50:
            ct_dir = d
        # Segmentation folders in the TCIA dataset typically explicitly include "Segmentation"
        elif "Segmentation" in d or (dcm_count == 1 and "Segmentation" in os.path.basename(os.path.dirname(d))):
            seg_dir = d
            
    # Fallback logic: If names are completely randomized, I map by slice volume count
    if not ct_dir or not seg_dir:
        valid_dirs = [(d, len([f for f in os.listdir(d) if f.endswith('.dcm')])) for d in all_dirs]
        valid_dirs = [x for x in valid_dirs if x[1] > 0]
        valid_dirs.sort(key=lambda x: x[1], reverse=True)
        if len(valid_dirs) >= 2:
            ct_dir = valid_dirs[0][0]
            seg_dir = valid_dirs[-1][0]
            
    return ct_dir, seg_dir

def process_ct_and_mask(ct_dir, seg_dir):
    """
    Loads the raw CT series and the 4D segmentation mask, applies 3D isotropic 
    resampling (1x1x1 mm), and forces perfect geometric spatial alignment.
    """
    # Load and resample the raw CT volume
    reader = sitk.ImageSeriesReader()
    ct_names = reader.GetGDCMSeriesFileNames(ct_dir)
    reader.SetFileNames(ct_names)
    ct_raw = reader.Execute()
    
    new_spacing = [1.0, 1.0, 1.0]
    old_size = ct_raw.GetSize()
    old_spacing = ct_raw.GetSpacing()
    new_size = [
        int(round(old_size[0] * old_spacing[0] / new_spacing[0])),
        int(round(old_size[1] * old_spacing[1] / new_spacing[1])),
        int(round(old_size[2] * old_spacing[2] / new_spacing[2]))
    ]
    
    resample_ct = sitk.ResampleImageFilter()
    resample_ct.SetInterpolator(sitk.sitkLinear)  # physically accurate for HU intensities
    resample_ct.SetOutputSpacing(new_spacing)
    resample_ct.SetSize(new_size)
    resample_ct.SetOutputDirection(ct_raw.GetDirection())
    resample_ct.SetOutputOrigin(ct_raw.GetOrigin())
    ct_clean = resample_ct.Execute(ct_raw)
    
    # Load the Segmentation Mask (handling empty 4th dimensions if present)
    seg_names = reader.GetGDCMSeriesFileNames(seg_dir)
    reader.SetFileNames(seg_names)
    mask_raw = reader.Execute()
    
    if mask_raw.GetDimension() == 4:
        extract_filter = sitk.ExtractImageFilter()
        extract_size = list(mask_raw.GetSize()[:3]) + [0]
        extract_filter.SetSize(extract_size)
        extract_filter.SetIndex([0, 0, 0, 0])
        mask_raw = extract_filter.Execute(mask_raw)
        
    # Resample the Mask using the clean CT grid as a geometric template
    resample_mask = sitk.ResampleImageFilter()
    resample_mask.SetInterpolator(sitk.sitkNearestNeighbor)  # Enforces a strictly binary mask
    resample_mask.SetReferenceImage(ct_clean)
    mask_clean = resample_mask.Execute(mask_raw)
    mask_clean = sitk.Cast(mask_clean, sitk.sitkUInt8)
    
    return ct_clean, mask_clean

def extract_features_refined(ct_image, mask_image, patient_id):
    """
    Computes a 3D bounding box to crop the ROI, normalizes intensities, 
    and extracts pure Haralick GLCM features while ignoring background artifacts.
    """
    ct_array = sitk.GetArrayFromImage(ct_image)
    mask_array = sitk.GetArrayFromImage(mask_image)
    
    # Detect if the tumor pixels are encoded as 255 or 1
    tumor_value = 255 if 255 in mask_array else 1
    z_indices, y_indices, x_indices = np.where(mask_array == tumor_value)
    
    if len(z_indices) == 0:
        print(f"   [!] Warning: No tumor voxels detected for {patient_id}")
        return None
        
    # Apply a tight 3D Bounding Box Crop to isolate the ROI
    ct_crop = ct_array[z_indices.min():z_indices.max()+1, y_indices.min():y_indices.max()+1, x_indices.min():x_indices.max()+1]
    mask_crop = mask_array[z_indices.min():z_indices.max()+1, y_indices.min():y_indices.max()+1, x_indices.min():x_indices.max()+1]
    
    # Windowing and bit-depth reduction to 64 discrete grey levels for GLCM stability
    ct_windowed = np.clip(ct_crop, MIN_HU, MAX_HU)
    ct_normalized = ((ct_windowed - MIN_HU) / (MAX_HU - MIN_HU) * 63).astype(np.uint8)
    
    all_contrast, all_dissimilarity, all_homogeneity, all_energy, all_correlation = [], [], [], [], []
    
    # Process slice-by-slice across the cropped volume
    for slice_idx in range(ct_normalized.shape[0]):
        ct_slice = ct_normalized[slice_idx]
        mask_slice = mask_crop[slice_idx]
        
        if not np.any(mask_slice == tumor_value):
            continue
            
        # Isolate the tumor. I force background voxels to a temporary gray level (64) 
        # so I can surgically strip them from the co-occurrence counts later.
        tumor_slice = np.where(mask_slice == tumor_value, ct_slice, 64)
        
        # Compute GLCM (Distance: 1 voxel | Angles: 0 and pi/2 rad)
        glcm = graycomatrix(tumor_slice, distances=[1], angles=[0, np.pi/2], levels=65, symmetric=True, normed=True)
        
        # Surgical strip: drop row 64 and column 64 to eliminate background contamination
        glcm_clean = glcm[:64, :64, :, :]
        glcm_sum = np.sum(glcm_clean, axis=(0, 1), keepdims=True)
        if np.all(glcm_sum > 0):
            glcm_clean = glcm_clean / glcm_sum  # Re-normalize the matrix probabilities
            
        # Extract classical Haralick texture properties (averaged over angles)
        all_contrast.append(np.mean(graycoprops(glcm_clean, 'contrast')))
        all_dissimilarity.append(np.mean(graycoprops(glcm_clean, 'dissimilarity')))
        all_homogeneity.append(np.mean(graycoprops(glcm_clean, 'homogeneity')))
        all_energy.append(np.mean(graycoprops(glcm_clean, 'energy')))
        all_correlation.append(np.mean(graycoprops(glcm_clean, 'correlation')))
        
    return {
        "Patient_ID": patient_id,
        "GLCM_Contrast": np.mean(all_contrast),
        "GLCM_Dissimilarity": np.mean(all_dissimilarity),
        "GLCM_Homogeneity": np.mean(all_homogeneity),
        "GLCM_Energy": np.mean(all_energy),
        "GLCM_Correlation": np.mean(all_correlation)
    }


if __name__ == "__main__":
    print("=========================================================")
    print("   LAUNCHING BATCH RADIOMICS EXTRACTION PIPELINE")
    print("=========================================================\n")
    
    # Fetch all target patient cohorts
    patient_folders = sorted([f for f in glob.glob(os.path.join(BASE_DATASET_PATH, "LUNG1-*")) if os.path.isdir(f)])
    print(f"-> Found {len(patient_folders)} patient folders in source directory.")
    
    patient_folders_to_process = patient_folders  
    
    dataset_features = []
    
    for idx, p_folder in enumerate(patient_folders_to_process):
        p_id = os.path.basename(p_folder)
        print(f"\n[{idx+1}/{len(patient_folders_to_process)}] Processing Patient Cohort: {p_id}")
        
        # Resolve clinical series paths dynamically
        ct_dir, seg_dir = find_patient_folders(p_folder)
        if not ct_dir or not seg_dir:
            print(f"   [!] Error: Unable to locate valid CT/Seg directories for {p_id}. Skipping.")
            continue
            
        try:
            # Execute spatial resampling and coregistration
            print("   -> Coregistering and resampling 3D matrices...")
            ct_clean, mask_clean = process_ct_and_mask(ct_dir, seg_dir)
            
            # Persist processed NIfTI volumes for future QA visualization checks
            sitk.WriteImage(ct_clean, os.path.join(OUTPUT_DIR, f"{p_id}_ct_clean.nii.gz"))
            sitk.WriteImage(mask_clean, os.path.join(OUTPUT_DIR, f"{p_id}_mask_clean.nii.gz"))
            
            # Extract refined GLCM texturing signature
            print("   -> Cropping ROI and computing quantitative Haralick biomarkers...")
            p_features = extract_features_refined(ct_clean, mask_clean, p_id)
            
            if p_features:
                dataset_features.append(p_features)
                print(f"   [+] Success! Homogeneity metric computed: {p_features['GLCM_Homogeneity']:.4f}")
                
        except Exception as e:
            print(f"   [!] Critical error processing patient {p_id}: {e}")
            continue

    # Consolidate biomarkers into the final master sheet
    if dataset_features:
        df_final = pd.DataFrame(dataset_features)
        output_csv = os.path.join(OUTPUT_DIR, "dataset_radiomics_final.csv")
        df_final.to_csv(output_csv, index=False)
        print("\n=========================================================")
        print("   PIPELINE AUTOMATION EXECUTED SUCCESSFULLY!")
        print("=========================================================")
        print(df_final.to_string(index=False))
        print(f"\nMaster radiomics sheet exported to: {output_csv}")
    else:
        print("\n[!] Execution failed: Feature space is empty.")