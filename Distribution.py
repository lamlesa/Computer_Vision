#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distribution.py

Использование:
    python Distribution.py Apple
    python Distribution.py Grape --images-root ./images --out ./reports
    python Distribution.py Apple --check-only
    # 1. План удаления (ничего не трогает)
    py -3.11 .\Distribution.py Apple --dedup

    # 2. Реальное удаление + графики
    py -3.11 .\Distribution.py Apple --dedup --yes

    # 3. Удаление в корзину (восстановимо)
    py -3.11 -m pip install send2trash
    py -3.11 .\Distribution.py Apple --dedup --yes --trash

    # 4. Только проверка, без графиков
    py -3.11 .\Distribution.py Apple --check-only

Что делает:
    1) Обходит images/<Plant>/<Class>/ и считает изображения в каждом классе.
    2) Проверяет датасет:
        - число изображений в каждом классе;
        - дубликаты (по MD5);
        - повреждённые файлы (PIL не может открыть/проверить);
        - разрешения и форматы изображений.
    3) Строит круговую (pie) и столбчатую (bar) диаграммы распределения
       изображений по классам для указанного растения.
"""

import argparse
import hashlib
import os
import re
import sys
import shutil
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")  # без GUI
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError


try:
    from send2trash import send2trash
    _HAS_SEND2TRASH = True
except ImportError:
    _HAS_SEND2TRASH = False

# Расширения, которые считаем изображениями
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------------------
# 1. Сбор данных
# ---------------------------------------------------------------------------
def is_image_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in IMG_EXTS


def collect_images(plant_dir: str):
    """
    Возвращает:
        class_to_files: dict[str, list[str]]  — класс -> список путей к файлам
    Классом считается непосредственный подкаталог plant_dir.
    """
    if not os.path.isdir(plant_dir):
        raise FileNotFoundError(f"Каталог не найден: {plant_dir}")

    class_to_files = {}
    for entry in sorted(os.listdir(plant_dir)):
        sub = os.path.join(plant_dir, entry)
        if not os.path.isdir(sub):
            continue
        files = [
            os.path.join(sub, f)
            for f in sorted(os.listdir(sub))
            if is_image_file(os.path.join(sub, f))
        ]
        class_to_files[entry] = files
    return class_to_files


# ---------------------------------------------------------------------------
# 2. Проверка датасета
# ---------------------------------------------------------------------------
def md5sum(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(class_to_files):
    """
    Возвращает отчёт (dict) с:
        - counts: {class: n}
        - duplicates: {hash: [paths]}
        - corrupted: [paths]
        - resolutions: Counter[(w,h)]
        - formats: Counter[format]
    """
    counts = {cls: len(files) for cls, files in class_to_files.items()}

    hashes = defaultdict(list)
    corrupted = []
    resolutions = Counter()
    formats = Counter()

    for cls, files in class_to_files.items():
        for path in files:
            # хеш (для поиска дубликатов)
            try:
                hashes[md5sum(path)].append(path)
            except OSError:
                corrupted.append(path)
                continue

            # проверка целостности и метаданных
            try:
                with Image.open(path) as im:
                    im.verify()  # проверка целостности
                # после verify() нужно открыть заново
                with Image.open(path) as im:
                    resolutions[im.size] += 1
                    formats[im.format] += 1
            except (UnidentifiedImageError, OSError, SyntaxError):
                corrupted.append(path)

    duplicates = {h: paths for h, paths in hashes.items() if len(paths) > 1}

    return {
        "counts": counts,
        "duplicates": duplicates,
        "corrupted": corrupted,
        "resolutions": resolutions,
        "formats": formats,
    }


def print_report(plant: str, report: dict):
    print("=" * 70)
    print(f"ОТЧЁТ ПО ДАТАСЕТУ: {plant}")
    print("=" * 70)

    print("\n[1] Число изображений по классам:")
    total = 0
    for cls, n in sorted(report["counts"].items()):
        print(f"    {cls:<30} {n:>6}")
        total += n
    print(f"    {'ИТОГО':<30} {total:>6}")

    print("\n[2] Дубликаты (одинаковый MD5):")
    dups = report["duplicates"]
    if not dups:
        print("    не найдено")
    else:
        print(f"    найдено {len(dups)} групп дубликатов:")
        for h, paths in list(dups.items())[:10]:
            print(f"    - {h[:12]}… ({len(paths)} шт.):")
            for p in paths[:3]:
                print(f"        {p}")
            if len(paths) > 3:
                print(f"        ... и ещё {len(paths) - 3}")

    print("\n[3] Повреждённые файлы:")
    corrupted = report["corrupted"]
    if not corrupted:
        print("    не найдено")
    else:
        for p in corrupted:
            print(f"    - {p}")

    print("\n[4] Разрешения (ТОП-10):")
    for (w, h), n in report["resolutions"].most_common(10):
        print(f"    {w}x{h:<8} {n:>6}")

    print("\n[5] Форматы:")
    for fmt, n in report["formats"].most_common():
        print(f"    {fmt:<10} {n:>6}")
    print()


def _natural_key(path: str):
    """
    Ключ для «натуральной» сортировки: числа внутри имени сравниваются как числа.
    'image (54).JPG' < 'image (163).JPG' < 'image (1120).JPG'
    """
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", path)]


def deduplicate(report: dict, apply: bool = False, use_trash: bool = False) -> int:
    """
    Удаляет дубликаты, оставляя по одному файлу из каждой группы.

    Параметры:
        report    — результат validate_dataset(); используем report["duplicates"]
        apply     — если False, только показать план (dry-run)
        use_trash — если True и доступен send2trash, отправлять в корзину

    Возвращает количество удалённых (или «к удалению» в dry-run) файлов.
    """
    duplicates = report.get("duplicates", {})
    if not duplicates:
        print("Дубликатов нет — очищать нечего.")
        return 0

    print("=" * 70)
    print("УДАЛЕНИЕ ДУБЛИКАТОВ" + ("" if apply else "  (dry-run — ничего не удаляется)"))
    print("=" * 70)

    # Собираем пары (оставляем, удаляем)
    to_remove = []
    for h, paths in duplicates.items():
        paths_sorted = sorted(paths, key=_natural_key)
        kept = paths_sorted[0]
        for dup in paths_sorted[1:]:
            to_remove.append((kept, dup))

    for kept, dup in to_remove:
        print(f"\n  оставляем : {kept}")
        print(f"  удаляем   : {dup}")

    print(f"\nВсего к удалению: {len(to_remove)} файл(ов).")

    if not apply:
        return len(to_remove)

    # Реальное удаление
    removed_ok = 0
    errors = []
    for kept, dup in to_remove:
        try:
            if use_trash and _HAS_SEND2TRASH:
                send2trash(dup)
            else:
                os.remove(dup)
            removed_ok += 1
        except OSError as e:
            errors.append((dup, e))

    print(f"\nУдалено: {removed_ok}")
    if use_trash and not _HAS_SEND2TRASH:
        print("  ! send2trash не установлен — удаление выполнено через os.remove")
    if errors:
        print(f"Ошибок при удалении: {len(errors)}")
        for p, e in errors:
            print(f"  - {p}: {e}")

    return removed_ok


# ---------------------------------------------------------------------------
# 3. Построение диаграмм
# ---------------------------------------------------------------------------
def make_plots(plant: str, counts: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    labels = list(counts.keys())
    values = [counts[l] for l in labels]

    if not values or sum(values) == 0:
        print("Нет изображений — графики не строятся.")
        return

    # --- круговая диаграмма ---
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.tab20.colors[: len(labels)] if len(labels) <= 20 else None
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * sum(values) / 100))})",
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax.set_title(f"Распределение классов изображений — {plant}", fontsize=13)
    ax.axis("equal")
    fig.tight_layout()
    pie_path = os.path.join(out_dir, f"{plant}_distribution_pie.png")
    fig.savefig(pie_path, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {pie_path}")

    # --- столбчатая диаграмма ---
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 6))
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(f"Количество изображений по классам — {plant}", fontsize=13)
    ax.set_xlabel("Класс")
    ax.set_ylabel("Количество изображений")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for b, v in zip(bars, values):
        ax.annotate(
            str(v),
            xy=(b.get_x() + b.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    bar_path = os.path.join(out_dir, f"{plant}_distribution_bar.png")
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {bar_path}")


# ---------------------------------------------------------------------------
# 4. main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Анализ датасета изображений растений и построение диаграмм распределения."
    )
    parser.add_argument(
        "plant",
        help="Имя каталога растения внутри images/ (например, Apple или Grape).",
    )
    parser.add_argument(
        "--images-root",
        default="images",
        help="Корневой каталог с изображениями (по умолчанию: images).",
    )
    parser.add_argument(
        "--out",
        default="reports",
        help="Каталог для сохранения диаграмм (по умолчанию: reports).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Только проверить датасет, без построения графиков.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Найти дубликаты и показать план удаления (dry-run).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Подтвердить удаление дубликатов (используется вместе с --dedup).",
    )
    parser.add_argument(
        "--trash",
        action="store_true",
        help="Отправлять удаляемые файлы в корзину (нужен пакет send2trash).",
    )
    args = parser.parse_args()

    plant_dir = os.path.join(args.images_root, args.plant)
    if not os.path.isdir(plant_dir):
        print(f"Ошибка: каталог не найден: {plant_dir}", file=sys.stderr)
        sys.exit(1)

    class_to_files = collect_images(plant_dir)
    if not class_to_files:
        print(f"В {plant_dir} не найдено подкаталогов с классами.", file=sys.stderr)
        sys.exit(1)

    report = validate_dataset(class_to_files)
    print_report(args.plant, report)

    # --- обработка дубликатов ---
    if args.dedup:
        if args.yes:
            # Реальное удаление
            deduplicate(report, apply=True, use_trash=args.trash)
            # Пересчитываем отчёт, чтобы графики строились по очищенным данным
            class_to_files = collect_images(plant_dir)
            report = validate_dataset(class_to_files)
            print_report(args.plant, report)
        else:
            # Dry-run: показать план и выйти
            deduplicate(report, apply=False)
            print("\nЧтобы удалить по-настоящему, добавь --yes.")
            return
    else:
        # --dedup не указан: если дубликаты есть — подсказать
        if report["duplicates"]:
            n = sum(len(v) - 1 for v in report["duplicates"].values())
            print(f"[i] Найдено {n} лишних дубликатов. "
                  f"Запусти с --dedup, чтобы увидеть план, "
                  f"и --dedup --yes, чтобы удалить.\n")

    if args.check_only:
        return

    make_plots(args.plant, report["counts"], args.out)


if __name__ == "__main__":
    main()