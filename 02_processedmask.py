import os
import SimpleITK as sitk

def load_mask_series(directory_path):
    """
    Reads a directory containing the segmentation DICOM files and returns 
    a single 3D SimpleITK Image.
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(directory_path)
    
    if not dicom_names:
        raise FileNotFoundError(f"No DICOM files found in directory: {directory_path}")
        
    reader.SetFileNames(dicom_names)
    mask_image = reader.Execute()
    
    # FIX: If the image is 4D (Size: [X, Y, Z, 1]), convert it to a 3D volume [X, Y, Z]
    if mask_image.GetDimension() == 4:
        print(f"-> Detected 4D Mask {mask_image.GetSize()}. Extracting 3D spatial volume...")
        extract_filter = sitk.ExtractImageFilter()
        # Set size for 3D extraction: Keep X, Y, Z sizes, collapse the 4th dimension (index 3) to 0
        extract_size = list(mask_image.GetSize()[:3]) + [0]
        extract_index = [0, 0, 0, 0]
        
        extract_filter.SetSize(extract_size)
        extract_filter.SetIndex(extract_index)
        mask_image = extract_filter.Execute(mask_image)
        
    return mask_image

def resample_mask_3d(mask_image, reference_ct_resampled):
    """
    Resamples the binary mask to perfectly match the grid size and spacing 
    of the preprocessed isotropic CT volume using NEAREST NEIGHBOR interpolation.
    """
    resample = sitk.ResampleImageFilter()
    # CRITICAL: Nearest Neighbor keeps the mask strictly binary (0 or 1)
    resample.SetInterpolator(sitk.sitkNearestNeighbor)
    resample.SetReferenceImage(reference_ct_resampled)
    
    return resample.Execute(mask_image)


if __name__ == "__main__":
    # Base paths
    base_patient_path = r"C:\Users\Larissa M\OneDrive\Área de Trabalho\Projects\masters\TCIA RADIOMICS\manifest-1782400630073\NSCLC-Radiomics\LUNG1-001\09-18-2008-StudyID-NA-69331"
    
    # Folder containing the single segmentation file
    seg_folder = os.path.join(base_patient_path, "300.000000-Segmentation-9.554")
    
    # Path to the resampled CT volume we created in Script 01
    processed_ct_path = "./processed_data/LUNG1-001_ct_clean.nii.gz"
    
    if not os.path.exists(processed_ct_path):
        print(f"Error: You need to run Script 01 first! Missing: {processed_ct_path}")
    else:
        print("Loading 3D Mask using SimpleITK...")
        try:
            original_mask = load_mask_series(seg_folder)
            print(f"Processed Mask Size: {original_mask.GetSize()} | Spacing: {original_mask.GetSpacing()}")
            
            print("\nLoading the preprocessed clean CT as geometry reference...")
            ct_clean = sitk.ReadImage(processed_ct_path)
            
            print("\nResampling Mask using Nearest Neighbor to align with the clean CT...")
            mask_resampled = resample_mask_3d(original_mask, ct_clean)
            print(f"Resampled Mask Size: {mask_resampled.GetSize()} (Must be equal to {ct_clean.GetSize()})")
            
            # Ensure mask is typed correctly as integer mask
            mask_resampled = sitk.Cast(mask_resampled, sitk.sitkUInt8)
            
            # Save the clean mask in the output directory
            output_dir = "./processed_data"
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, "LUNG1-001_mask_clean.nii.gz")
            sitk.WriteImage(mask_resampled, output_file)
            print(f"\nSuccessfully saved preprocessed Mask to {output_file}!")
            
        except Exception as e:
            print(f"\nAn error occurred during mask processing: {e}")