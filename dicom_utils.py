import os
import pydicom
import numpy as np
import cv2

def is_dicom_file(file_path: str) -> bool:
    """Check if file has valid DICOM header/magic bytes."""
    if not os.path.exists(file_path):
        return False
    try:
        pydicom.dcmread(file_path, stop_before_pixels=True)
        return True
    except Exception:
        return False

def extract_dicom_metadata(file_path: str) -> dict:
    """Extract safe metadata dictionary from a DICOM file."""
    try:
        ds = pydicom.dcmread(file_path, stop_before_pixels=True)
        return {
            "modality": getattr(ds, "Modality", "UNKNOWN").upper(),
            "patient_id": getattr(ds, "PatientID", "ANONYMOUS"),
            "series_description": getattr(ds, "SeriesDescription", "N/A"),
            "study_description": getattr(ds, "StudyDescription", "N/A"),
            "rows": getattr(ds, "Rows", 0),
            "columns": getattr(ds, "Columns", 0),
            "slice_thickness": float(getattr(ds, "SliceThickness", 1.0))
        }
    except Exception as e:
        return {"error": str(e)}

def apply_ct_window(pixel_array: np.ndarray, ds: pydicom.Dataset, window_center: float = 40.0, window_width: float = 80.0) -> np.ndarray:
    """Apply Hounsfield Unit rescale slope/intercept and Brain windowing (Center=40, Width=80)."""
    slope = getattr(ds, "RescaleSlope", 1)
    intercept = getattr(ds, "RescaleIntercept", 0)
    hu = pixel_array.astype(np.float32) * float(slope) + float(intercept)
    
    # Use DICOM header window if available
    wc = getattr(ds, "WindowCenter", window_center)
    ww = getattr(ds, "WindowWidth", window_width)
    if isinstance(wc, (pydicom.multival.MultiValue, list)):
        wc = float(wc[0])
    else:
        wc = float(wc)
    if isinstance(ww, (pydicom.multival.MultiValue, list)):
        ww = float(ww[0])
    else:
        ww = float(ww)

    min_val = wc - (ww / 2.0)
    max_val = wc + (ww / 2.0)
    
    clipped = np.clip(hu, min_val, max_val)
    normalized = ((clipped - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    return normalized

def read_dicom_slice(file_path: str) -> dict:
    """
    Read a single DICOM file and return pixel array, modality, and safe metadata.
    """
    ds = pydicom.dcmread(file_path)
    modality = getattr(ds, "Modality", "UNKNOWN").upper()
    pixel_array = ds.pixel_array.astype(np.float32)
    
    if modality == "CT":
        display_img = apply_ct_window(pixel_array, ds)
    else:
        # Standard normalization
        p_min, p_max = pixel_array.min(), pixel_array.max()
        if p_max > p_min:
            display_img = ((pixel_array - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
        else:
            display_img = np.zeros(pixel_array.shape, dtype=np.uint8)

    # Safe anonymized metadata
    metadata = {
        "modality": modality,
        "series_description": getattr(ds, "SeriesDescription", "N/A"),
        "study_description": getattr(ds, "StudyDescription", "N/A"),
        "rows": getattr(ds, "Rows", pixel_array.shape[0]),
        "columns": getattr(ds, "Columns", pixel_array.shape[1]),
        "slice_thickness": float(getattr(ds, "SliceThickness", 1.0)),
        "instance_number": int(getattr(ds, "InstanceNumber", 1)),
        "slice_location": float(getattr(ds, "SliceLocation", 0.0)) if hasattr(ds, "SliceLocation") else None
    }
    
    return {
        "pixel_array": pixel_array,
        "display_img": display_img,
        "modality": modality,
        "metadata": metadata
    }

def process_dicom_series(file_paths: list[str]) -> dict:
    """
    Load, validate, sort, and reconstruct a 3D DICOM volume from a list of DICOM files.
    Returns:
    - volume_3d: (D, H, W) numpy array
    - display_slices: list of 2D uint8 RGB images for web viewer
    - metadata: aggregated series information
    """
    valid_datasets = []
    
    for f in file_paths:
        try:
            ds = pydicom.dcmread(f)
            if hasattr(ds, "pixel_array"):
                valid_datasets.append(ds)
        except Exception:
            continue
            
    if not valid_datasets:
        raise ValueError("No valid DICOM imaging slices could be read.")
        
    # Check modality consistency
    modalities = {getattr(ds, "Modality", "UNKNOWN").upper() for ds in valid_datasets}
    dominant_modality = max(modalities, key=lambda m: sum(getattr(ds, "Modality", "").upper() == m for ds in valid_datasets))

    # Sort slices by spatial position (ImagePositionPatient Z or SliceLocation or InstanceNumber)
    def get_slice_key(ds):
        if hasattr(ds, "ImagePositionPatient"):
            return float(ds.ImagePositionPatient[2])
        elif hasattr(ds, "SliceLocation"):
            return float(ds.SliceLocation)
        elif hasattr(ds, "InstanceNumber"):
            return float(ds.InstanceNumber)
        return 0.0

    valid_datasets.sort(key=get_slice_key)

    # Reconstruct 3D volume
    slices = []
    display_slices = []
    
    for ds in valid_datasets:
        pix = ds.pixel_array.astype(np.float32)
        slices.append(pix)
        
        if dominant_modality == "CT":
            disp = apply_ct_window(pix, ds)
        else:
            p_min, p_max = pix.min(), pix.max()
            if p_max > p_min:
                disp = ((pix - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
            else:
                disp = np.zeros(pix.shape, dtype=np.uint8)
                
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB) if len(disp.shape) == 2 else disp
        display_slices.append(disp_rgb)
        
    volume_3d = np.stack(slices, axis=0)  # Shape: (D, H, W)
    
    first_ds = valid_datasets[0]
    metadata = {
        "modality": dominant_modality,
        "slice_count": len(valid_datasets),
        "dimensions": {
            "depth": volume_3d.shape[0],
            "height": volume_3d.shape[1],
            "width": volume_3d.shape[2]
        },
        "slice_thickness": float(getattr(first_ds, "SliceThickness", 3.0)),
        "pixel_spacing": [float(x) for x in getattr(first_ds, "PixelSpacing", [1.0, 1.0])],
        "series_description": getattr(first_ds, "SeriesDescription", "PET DICOM Volume")
    }
    
    return {
        "volume_3d": volume_3d,
        "display_slices": display_slices,
        "metadata": metadata
    }
