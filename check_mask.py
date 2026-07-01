import os
import SimpleITK as sitk
import numpy as np

processed_dir = "./processed_data"
mask_path = os.path.join(processed_dir, "LUNG1-001_mask_clean.nii.gz")

if not os.path.exists(mask_path):
    print("Arquivo de máscara não encontrado!")
else:
    mask_image = sitk.ReadImage(mask_path)
    mask_array = sitk.GetArrayFromImage(mask_image)
    
    # Descobre quais valores numéricos existem dentro da máscara
    unique_values = np.unique(mask_array)
    total_pixels = mask_array.size
    non_zero_pixels = np.count_nonzero(mask_array)
    
    print("=== DIAGNÓSTICO DA MÁSCARA ===")
    print(f"Valores únicos encontrados na matriz: {unique_values}")
    print(f"Total de pixels na imagem: {total_pixels}")
    print(f"Pixels diferentes de zero (ligados): {non_zero_pixels}")
    
    if non_zero_pixels > 0:
        # Se houver pixels ligados, mostra em quais fatias eles estão
        slices_with_data = np.unique(np.where(mask_array > 0)[0])
        print(f"Os dados estão presentes em {len(slices_with_data)} fatias.")
        print(f"Primeiras fatias com dados: {slices_with_data[:10]}")