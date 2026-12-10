"""Алгоритмы подавления шума, повышения контраста и спектральной фильтрации"""
import cv2
import numpy as np

def denoise(image: np.ndarray, strength: int = 3) -> np.ndarray:
    """Подавляет шум медианным фильтром с нечётным размером окна"""
    if strength < 3 or strength % 2 == 0:
        raise ValueError("Размер медианного окна должен быть нечётным и не меньше 3")
    return cv2.medianBlur(image, strength)

def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0,
                     tile_size: int = 8) -> np.ndarray:
    """Повышает локальный контраст методом CLAHE"""
    if clip_limit <= 0 or tile_size < 2:
        raise ValueError("clip_limit должен быть > 0, tile_size >= 2")
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                            tileGridSize=(tile_size, tile_size))
    return clahe.apply(image)

def notch_filter(image: np.ndarray, radius: int = 5,
                 peak_threshold: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Подавляет симметричные спектральные пики периодической помехи"""
    if radius < 1 or peak_threshold <= 0:
        raise ValueError("radius должен быть >= 1, peak_threshold > 0")
    src = image.astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(src))
    magnitude = np.log1p(np.abs(spectrum))
    h, w = image.shape
    cy, cx = h // 2, w // 2

    # Исключаем центральную область: она содержит низкие частоты изображения
    yy, xx = np.ogrid[:h, :w]
    dist_center = np.sqrt((yy-cy)**2 + (xx-cx)**2)
    search = magnitude.copy()
    search[dist_center < max(12, min(h, w) * 0.045)] = 0

    # Находим выраженные локальные максимумы, затем выбираем симметричные пары
    local = cv2.dilate(search.astype(np.float32), np.ones((9, 9), np.uint8))
    candidates = np.argwhere((search == local) &
                             (search > np.median(search) + peak_threshold))
    candidates = sorted(candidates, key=lambda p: search[p[0], p[1]], reverse=True)
    mask = np.ones((h, w), np.float32)
    chosen = []
    min_sep = max(10, radius * 2 + 2)
    for y, x in candidates:
        if len(chosen) >= 12:
            break
        if any((y-a)**2 + (x-b)**2 < min_sep**2 for a, b in chosen):
            continue
        py, px = 2*cy-y, 2*cx-x
        if not (0 <= py < h and 0 <= px < w):
            continue
        # Гауссовы провалы обеспечивают мягкое подавление без резкого обрезания спектра
        for fy, fx in [(y, x), (py, px)]:
            mask *= (1.0 - np.exp(-((yy-fy)**2 + (xx-fx)**2) /
                                  (2.0 * radius**2)))
        chosen.append((int(y), int(x)))
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    result = np.clip(filtered, 0, 255).astype(np.uint8)
    return result, mask

def process_pipeline(image: np.ndarray, median_size: int = 3,
                     clahe_limit: float = 2.0, notch_radius: int = 5
                     ) -> dict[str, np.ndarray]:
    """Выполняет последовательную обработку и возвращает все этапы"""
    smooth = denoise(image, median_size)
    contrast = enhance_contrast(smooth, clahe_limit)
    spectral, mask = notch_filter(contrast, notch_radius)
    return {"denoised": smooth, "contrast": contrast,
            "notch_filtered": spectral, "notch_mask": (mask*255).astype(np.uint8)}
