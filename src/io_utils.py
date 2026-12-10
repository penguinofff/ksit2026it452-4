"""Функции ввода-вывода изображений"""
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

SUPPORTED = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def read_gray(path: Path) -> np.ndarray:
    """Читает изображение в оттенках серого и проверяет результат"""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image

def write_image(path: Path, image: np.ndarray) -> None:
    """Сохраняет изображение, создавая родительский каталог"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось сохранить изображение: {path}")

def list_images(source: Path) -> list[Path]:
    """Возвращает изображения из файла или каталога."""
    if not source.exists():
        raise FileNotFoundError(f"Входной путь не существует: {source}")
    if source.is_file():
        if source.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Неподдерживаемый формат: {source.suffix}")
        return [source]
    paths = sorted(p for p in source.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not paths:
        raise ValueError(f"В каталоге нет поддерживаемых изображений: {source}")
    return paths
