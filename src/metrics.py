"""Метрики качества изображений"""
import numpy as np
from skimage.metrics import structural_similarity

def calculate_metrics(reference: np.ndarray, result: np.ndarray) -> dict[str, float]:
    """Вычисляет MSE, PSNR и SSIM относительно эталона"""
    a = reference.astype(np.float64)
    b = result.astype(np.float64)
    mse = float(np.mean((a-b)**2))
    psnr = float("inf") if mse == 0 else float(10*np.log10(255.0**2/mse))
    ssim = float(structural_similarity(reference, result, data_range=255))
    return {"MSE": mse, "PSNR": psnr, "SSIM": ssim}
