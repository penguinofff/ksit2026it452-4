"""Создаёт воспроизводимый синтетический космический кадр для демонстрации"""
from pathlib import Path
import cv2
import numpy as np

def create_scene(size: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает чистый космический кадр и кадр с шумом и периодической помехой"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    cx, cy = size*0.52, size*0.48
    r = np.sqrt((x-cx)**2 + (y-cy)**2)
    background = 13 + 9*np.exp(-r/(size*.38))
    stars = np.zeros((size, size), np.float32)
    for _ in range(500):
        sx, sy = rng.integers(0, size, 2)
        amp = rng.uniform(45, 230)
        stars[sy, sx] = amp
        if amp > 150:
            cv2.circle(stars, (int(sx), int(sy)), 2, float(amp*.25), -1)
    nebula = 22*np.exp(-(((x-size*.30)/(size*.16))**2 +
                          ((y-size*.34)/(size*.11))**2))
    planet = np.zeros((size, size), np.float32)
    cv2.circle(planet, (int(size*.72), int(size*.66)), int(size*.105), 115, -1)
    cv2.circle(planet, (int(size*.69), int(size*.63)), int(size*.105), 165, -1)
    ring = np.zeros_like(planet)
    cv2.ellipse(ring, (int(size*.72), int(size*.66)), (int(size*.18), int(size*.045)),
                -18, 0, 360, 65, 3)
    clean = np.clip(background + nebula + stars + planet + ring, 0, 255).astype(np.uint8)
    noisy = clean.astype(np.float32) + rng.normal(0, 13, clean.shape)
    # Синусоидальная периодическая помеха с частотами, заметными в спектре.
    interference = 18*np.sin(2*np.pi*(x/32 + y/47)) + 12*np.cos(2*np.pi*x/19)
    corrupted = np.clip(noisy + interference, 0, 255).astype(np.uint8)
    return clean, corrupted

if __name__ == "__main__":
    out = Path("images")
    out.mkdir(exist_ok=True)
    clean, damaged = create_scene()
    cv2.imwrite(str(out/"space_reference.png"), clean)
    cv2.imwrite(str(out/"space_noisy.png"), damaged)
    print("Созданы images/space_reference.png и images/space_noisy.png")
