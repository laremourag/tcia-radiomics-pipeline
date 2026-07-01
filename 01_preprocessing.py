import os
import SimpleITK as sitk
import numpy as np

def load_dicom_series(directory_path):
    """
    Reads a directory containing a 3D DICOM series and returns a single 3D SimpleITK Image.
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(directory_path)
    reader.SetFileNames(dicom_names)
    image_3d = reader.Execute()
    return image_3d

def resample_image_3d(image, new_spacing=[1.0, 1.0, 1.0]):
    """
    Resamples a 3D image to a target isotropic voxel spacing (default: 1x1x1 mm).
    Ensures texture analysis metrics (like GLCM) are standardized across patients.
    """
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    
    if original_spacing == tuple(new_spacing):
        return image
        
    # Calculate new matrix size to preserve anatomical proportions
    new_size = [
        int(round(original_size[i] * original_spacing[i] / new_spacing[i]))
        for i in range(3)
    ]
    
    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(sitk.sitkLinear)
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    
    return resample.Execute(image)


if __name__ == "__main__":
    base_patient_path = r"C:\Users\Larissa M\OneDrive\Área de Trabalho\Projects\masters\TCIA RADIOMICS\manifest-1782400630073\NSCLC-Radiomics\LUNG1-001\09-18-2008-StudyID-NA-69331"
    
    ct_folder = os.path.join(base_patient_path, "0.000000-NA-82046") 
    
    if not os.path.exists(ct_folder):
        print(f"Error: Could not find the folder {ct_folder}. Please check the path.")
    else:
        print("Loading 3D CT Scan Series...")
        ct_volume = load_dicom_series(ct_folder)
        print(f"Original CT Shape: {ct_volume.GetSize()} | Original Spacing: {ct_volume.GetSpacing()}")
        
        print("\nResampling CT volume to 1x1x1 mm isotropic voxels...")
        ct_resampled = resample_image_3d(ct_volume, new_spacing=[1.0, 1.0, 1.0])
        print(f"Resampled CT Shape: {ct_resampled.GetSize()} | New Spacing: {ct_resampled.GetSpacing()}")
        

        output_dir = "./processed_data"
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "LUNG1-001_ct_clean.nii.gz")
        sitk.WriteImage(ct_resampled, output_file)
        print(f"\nSuccessfully saved preprocessed CT volume to {output_file}!")