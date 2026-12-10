import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.io_utils import read_gray, write_image, list_images
from src.processing import denoise, enhance_contrast, notch_filter, process_pipeline
from src.metrics import calculate_metrics

def save_comparison_plot(rows: list[dict], path: Path) -> None:
    """Строит графики метрик по экспериментальным конфигурациям"""
    labels = [r["configuration"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["MSE", "PSNR", "SSIM"]):
        values = [float(r[metric]) for r in rows]
        ax.plot(labels, values, marker="o")
        ax.set_title(metric)
        ax.set_xlabel("Конфигурация")
        ax.grid(True, alpha=.3)
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)

def run(input_path: Path, output: Path, method: str, reference_path: Path | None = None) -> None:
    """Обрабатывает одно изображение или все изображения каталога"""
    paths = list_images(input_path)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        image = read_gray(path)
        reference = read_gray(reference_path) if reference_path else image
        if reference.shape != image.shape:
            raise ValueError("Размер эталонного изображения должен совпадать с входным")
        # Входное имя с суффиксом используется для всех артефактов.
        stem = path.stem
        write_image(output / f"{stem}_original.png", image)
        if method in ("all", "denoise"):
            for k in (3, 5, 7):
                t0 = time.perf_counter()
                result = denoise(image, k)
                elapsed = time.perf_counter() - t0
                write_image(output / f"{stem}_median_{k}.png", result)
                rows.append({"file": path.name, "method": "median",
                             "configuration": f"median_{k}", "parameter": k,
                             **calculate_metrics(reference, result), "time_sec": elapsed})
        if method in ("all", "clahe"):
            for limit in (1.5, 2.0, 3.0):
                t0 = time.perf_counter()
                result = enhance_contrast(image, limit)
                elapsed = time.perf_counter() - t0
                write_image(output / f"{stem}_clahe_{str(limit).replace('.','_')}.png", result)
                rows.append({"file": path.name, "method": "CLAHE",
                             "configuration": f"clahe_{limit}", "parameter": limit,
                             **calculate_metrics(reference, result), "time_sec": elapsed})
        if method in ("all", "notch"):
            for radius in (3, 5, 7):
                t0 = time.perf_counter()
                result, mask = notch_filter(image, radius)
                elapsed = time.perf_counter() - t0
                write_image(output / f"{stem}_notch_{radius}.png", result)
                write_image(output / f"{stem}_mask_{radius}.png", mask*255)
                rows.append({"file": path.name, "method": "notch",
                             "configuration": f"notch_{radius}", "parameter": radius,
                             **calculate_metrics(reference, result), "time_sec": elapsed})
        if method == "all":
            stages = process_pipeline(image)
            for name, result in stages.items():
                write_image(output / f"{stem}_{name}.png", result)
            # Спектр исходного кадра для визуального анализа.
            spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))
            plt.figure(figsize=(6, 5))
            plt.imshow(spec, cmap="gray")
            plt.title("Логарифмический спектр Фурье")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(output / f"{stem}_spectrum.png", dpi=160)
            plt.close()
    if not rows:
        raise ValueError("Для выбранного метода эксперименты не сформированы")
    csv_path = output / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_comparison_plot(rows, output / "metrics_plot.png")
    print(f"Обработано изображений: {len(paths)}")
    print(f"Результаты: {output.resolve()}")
    print(f"Таблица метрик: {csv_path.resolve()}")

def main() -> None:
    """Разбирает аргументы командной строки"""
    parser = argparse.ArgumentParser(description="ЛР18, вариант 7: космический снимок")
    parser.add_argument("--input", required=True, help="Файл или каталог изображений")
    parser.add_argument("--output", required=True, help="Каталог результатов")
    parser.add_argument("--method", choices=["all", "denoise", "clahe", "notch"],
                        default="all", help="Метод или полный конвейер")
    parser.add_argument("--reference", default=None, help="Эталонное изображение для метрик (необязательно)")
    parser.add_argument("--sigma", type=float, default=2.0,
                        help="Зарезервированный параметр для расширения эксперимента")
    args = parser.parse_args()
    if args.sigma <= 0:
        parser.error("--sigma должен быть положительным")
    run(Path(args.input), Path(args.output), args.method, Path(args.reference) if args.reference else None)

if __name__ == "__main__":
    main()
