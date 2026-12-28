import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import cv2

# Standard ImageNet Normalization used across MRI and CT models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def preprocess_mri_image(image_input, target_size=(224, 224)) -> tuple[np.ndarray, np.ndarray]:
    """
    Preprocess MRI image for Keras EfficientNet-B0:
    1. Accept PIL Image, file path, or numpy array.
    2. Convert to RGB.
    3. Resize to 224x224.
    4. Return (float32 batch of shape (1, 224, 224, 3), original_resized_rgb_np).
       Note: The model includes built-in Rescaling(1/255.0) and Normalization layers.
    """
    if isinstance(image_input, str):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 1:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(image_input)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    pil_resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    img_np = np.array(pil_resized, dtype=np.uint8)

    batch_np = np.expand_dims(img_np.astype(np.float32), axis=0)
    return batch_np, img_np

def preprocess_mri_segmentation(image_input, target_size=(256, 256)) -> tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess MRI image for 4-Class ResNet-34 U-Net Segmentation:
    1. Convert to RGB.
    2. Resize to 256x256.
    3. Normalize with ImageNet stats matching training:
       mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225).
    4. Return (PyTorch tensor of shape (1, 3, 256, 256), original_rgb_np).
    """
    if isinstance(image_input, str):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 1:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(image_input)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported MRI segmentation input type: {type(image_input)}")

    original_np = np.array(pil_img)
    pil_resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    tensor = transform(pil_resized).unsqueeze(0)  # Shape: (1, 3, 256, 256)
    return tensor, original_np

def preprocess_ct_image(image_input, target_size=(224, 224)) -> tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess CT image for EfficientNet-B0:
    1. Convert to RGB.
    2. Resize to 224x224.
    3. Normalize with ImageNet stats.
    4. Return (tensor, original_resized_np).
    """
    if isinstance(image_input, str):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 1:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(image_input)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported CT input type: {type(image_input)}")

    pil_resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    img_np = np.array(pil_resized)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    tensor = transform(pil_resized).unsqueeze(0)  # Shape: (1, 3, 224, 224)
    return tensor, img_np

def preprocess_pet_volume(volume_3d: np.ndarray, target_shape: tuple = None) -> np.ndarray:
    """
    Preprocess 3D PET volume:
    1. Intensity normalization (percentile clipping & zero-mean unit-variance / min-max).
    2. Spatial reshaping if required.
    """
    vol = volume_3d.astype(np.float32)
    p1, p99 = np.percentile(vol, (1, 99))
    vol_clipped = np.clip(vol, p1, p99)
    
    std = np.std(vol_clipped)
    if std > 1e-6:
        vol_norm = (vol_clipped - np.mean(vol_clipped)) / std
    else:
        vol_norm = vol_clipped - np.mean(vol_clipped)
        
    return vol_norm
