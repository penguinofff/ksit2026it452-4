# ksit2026it452-4
lab4
# Лабораторная работа №4, 7 вариант
Тема: обработка космического снимка — подавление шума, повышение контраста и спектральная фильтрация периодической помехи.

## Состав
`main.py` — CLI; `src/io_utils.py` — ввод-вывод; `src/processing.py` — алгоритмы; `src/metrics.py` — MSE/PSNR/SSIM; `generate_sample.py` — генерация воспроизводимых данных; `images/` — тестовые изображения; `results/` — результаты.

## Установка
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
## Запуск
```bash
python generate_sample.py
python main.py --input images/space_noisy.png --reference images/space_reference.png --output results --method all
```
Режимы: `all`, `denoise`, `clahe`, `notch`. Для пользовательского снимка укажите файл или каталог в `--input`. `--reference` необязателен; для метрик восстановления желательно предоставить чистый эталон того же размера. Результаты записываются в PNG и `metrics.csv`, график — `metrics_plot.png`. Случайные данные генерируются с seed=42.
