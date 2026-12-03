#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Augmentation.py  

Правильный pipeline: СНАЧАЛА split (train/val/test), ПОТОМ аугментация только train.

Использование:
    # 1. Только разбиение + аугментация train (балансировка до максимума классов)
    py -3.11 Augmentation.py Apple

    # 2. Явно указать доли и корни
    py -3.11 Augmentation.py Apple --images-root ./images --out ./dataset \
        --train 0.7 --val 0.15 --test 0.15

    # 3. Балансировка train до фиксированного числа на класс
    py -3.11 Augmentation.py Apple --target 800

    # 4. Только превью 6 аугментаций одного изображения (без split)
    py -3.11 Augmentation.py Apple --preview ./images/Apple/apple_scab/apple_scab_001.jpg

    # 5. Только split, без аугментации
    py -3.11 Augmentation.py Apple --no-augment

Что делает:
    1) Обходит images/<Plant>/<Class>/.
    2) Делает стратифицированный split (по классам) на train/val/test.
    3) Для train-изображений генерирует 6 аугментаций:
         flip, rotate, skew, shear, crop, distortion
       и сохраняет с суффиксом: <name>_flip.jpg, <name>_rotate.jpg, ...
    4) Опционально балансирует train до --target (или до максимума классов),
       генерируя аугментации с суффиксом _augN.
    5) Строит превью-сетку 2x3 с примерами всех 6 преобразований (--preview).

Структура результата:
    dataset/
      train/<class>/<name>.jpg
      train/<class>/<name>_flip.jpg
      ...
      val/<class>/<name>.jpg
      test/<class>/<name>.jpg

"""

import argparse
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# [JPEG] только JPEG
IMG_EXTS = {".jpg", ".jpeg"}
JPEG_EXTS = {".jpg", ".jpeg"}
JPEG_QUALITY = 95
JPEG_SUBSAMPLING = 0  # 4:4:4 — без потери цветовой информации

AUG_TYPES = ["flip", "rotate", "skew", "shear", "crop", "distortion"]


# ---------------------------------------------------------------------------
# 0. Утилиты
# ---------------------------------------------------------------------------
def is_image_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in IMG_EXTS


def collect_images(plant_dir: str):
    """class -> [paths]. Не-JPEG файлы игнорируются с предупреждением."""
    if not os.path.isdir(plant_dir):
        raise FileNotFoundError(f"Каталог не найден: {plant_dir}")

    class_to_files = {}
    skipped = []
    for entry in sorted(os.listdir(plant_dir)):
        sub = os.path.join(plant_dir, entry)
        if not os.path.isdir(sub):
            continue
        files = []
        for f in sorted(os.listdir(sub)):
            p = os.path.join(sub, f)
            if not os.path.isfile(p):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in IMG_EXTS:
                files.append(p)
            else:
                skipped.append(p)
        if files:
            class_to_files[entry] = files

    if skipped:
        print(f"[!] Пропущено не-JPEG файлов: {len(skipped)}")
        for p in skipped[:10]:
            print(f"    - {p}")
        if len(skipped) > 10:
            print(f"    ... и ещё {len(skipped) - 10}")

    return class_to_files


def open_rgb(path: str) -> Image.Image:
    """Открывает и приводит к RGB (JPEG не поддерживает альфу/палитру)."""
    with Image.open(path) as im:
        return im.convert("RGB")


def save_jpeg(im: Image.Image, path: str):
    """Сохраняет как JPEG с высоким качеством, принудительно в RGB."""
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.save(path, format="JPEG", quality=JPEG_QUALITY,
            subsampling=JPEG_SUBSAMPLING, optimize=True)


# ---------------------------------------------------------------------------
# 1. Шесть аугментаций
# ---------------------------------------------------------------------------
def aug_flip(im, rng):      return im.transpose(Image.FLIP_LEFT_RIGHT)


def aug_rotate(im, rng):
    return im.rotate(rng.uniform(-25, 25), resample=Image.BICUBIC, expand=False)


def aug_skew(im, rng):
    w, h = im.size
    k = rng.uniform(-0.25, 0.25)
    return im.transform((w, h), Image.AFFINE,
                        (1.0, k, 0.0, 0.0, 1.0, 0.0),
                        resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def aug_shear(im, rng):
    w, h = im.size
    shx = rng.uniform(-0.2, 0.2)
    shy = rng.uniform(-0.2, 0.2)
    return im.transform((w, h), Image.AFFINE,
                        (1.0, shx, 0.0, shy, 1.0, 0.0),
                        resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def aug_crop(im, rng):
    w, h = im.size
    scale = rng.uniform(0.75, 0.9)
    cw, ch = int(w * scale), int(h * scale)
    x = rng.randint(0, w - cw)
    y = rng.randint(0, h - ch)
    return im.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)


def aug_distortion(im, rng):
    """Локальная деформация через MESH-сетку 6x6."""
    w, h = im.size
    mesh_w, mesh_h = 6, 6
    amp = max(4, int(min(w, h) * 0.06))

    xs = np.linspace(0, w, mesh_w + 1)
    ys = np.linspace(0, h, mesh_h + 1)
    dx = np.random.uniform(-amp, amp, size=(mesh_h + 1, mesh_w + 1))
    dy = np.random.uniform(-amp, amp, size=(mesh_h + 1, mesh_w + 1))

    mesh = []
    for j in range(mesh_h):
        for i in range(mesh_w):
            # исходный прямоугольник — int
            sx0, sy0 = int(xs[i]),     int(ys[j])
            sx1, sy1 = int(xs[i + 1]), int(ys[j + 1])

            # искажённые углы — тоже int (PIL.MESH требует int!)
            x00 = int(sx0 + dx[j, i]);         y00 = int(sy0 + dy[j, i])
            x10 = int(sx1 + dx[j, i + 1]);     y10 = int(sy0 + dy[j, i + 1])
            x11 = int(sx1 + dx[j + 1, i + 1]); y11 = int(sy1 + dy[j + 1, i + 1])
            x01 = int(sx0 + dx[j + 1, i]);     y01 = int(sy1 + dy[j + 1, i])

            mesh.append((
                (sx0, sy0, sx1, sy1),
                (x00, y00, x10, y10, x11, y11, x01, y01),
            ))
    return im.transform((w, h), Image.MESH, mesh, resample=Image.BICUBIC)

AUG_FUNCS = {
    "flip": aug_flip, "rotate": aug_rotate, "skew": aug_skew,
    "shear": aug_shear, "crop": aug_crop, "distortion": aug_distortion,
}


def apply_aug(im, kind, rng):
    return AUG_FUNCS[kind](im, rng)


# ---------------------------------------------------------------------------
# 2. Превью 6 аугментаций
# ---------------------------------------------------------------------------
def preview_augmentations(image_path: str, out_path: str = "augmentation_preview.png"):
    if not is_image_file(image_path):
        raise FileNotFoundError(f"Не JPEG-изображение: {image_path}")

    rng = random.Random(42)
    im = open_rgb(image_path)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    for ax, kind in zip(axes, AUG_TYPES):
        ax.imshow(apply_aug(im, kind, rng))
        ax.set_title(kind, fontsize=12)
        ax.axis("off")
    fig.suptitle(f"Аугментации: {os.path.basename(image_path)}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Превью сохранено: {out_path}")


# ---------------------------------------------------------------------------
# 3. Стратифицированный split (с дедупликацией по MD5)
# ---------------------------------------------------------------------------
def stratified_split(class_to_files, train_ratio, val_ratio, test_ratio, seed=42):
    import hashlib

    def md5(p):
        h = hashlib.md5()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train+val+test должны давать 1.0")

    rng = random.Random(seed)
    splits = {"train": {}, "val": {}, "test": {}}

    for cls, files in class_to_files.items():
        seen, unique = set(), []
        for p in files:
            h = md5(p)
            if h in seen:
                continue
            seen.add(h)
            unique.append(p)

        rng.shuffle(unique)
        n = len(unique)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_train = max(0, n - n_val)
            n_test = n - n_train - n_val

        splits["train"][cls] = unique[:n_train]
        splits["val"][cls] = unique[n_train:n_train + n_val]
        splits["test"][cls] = unique[n_train + n_val:]
    return splits


# ---------------------------------------------------------------------------
# 4. Сохранение split (всё в JPEG)
# ---------------------------------------------------------------------------
def save_split(splits, out_root: str):
    """Копирует оригиналы, при необходимости пересохраняя в JPEG (RGB)."""
    for split_name, cls_map in splits.items():
        for cls, files in cls_map.items():
            dst_dir = os.path.join(out_root, split_name, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for src in files:
                stem = os.path.splitext(os.path.basename(src))[0]
                # [JPEG] всегда .jpg на выходе
                dst = os.path.join(dst_dir, f"{stem}.jpg")
                if os.path.exists(dst):
                    continue
                ext = os.path.splitext(src)[1].lower()
                if ext in JPEG_EXTS and src.endswith(".jpg"):
                    # быстрый путь: побитовая копия
                    shutil.copy2(src, dst)
                else:
                    # пересохраняем как JPEG (для .jpeg -> .jpg и на всякий случай)
                    save_jpeg(open_rgb(src), dst)
    print(f"[i] Split сохранён в: {out_root}")


# ---------------------------------------------------------------------------
# 5. Аугментация train (6 типов, суффикс в имени, всё в JPEG)
# ---------------------------------------------------------------------------
def augment_train(out_root: str, seed=42):
    train_root = os.path.join(out_root, "train")
    if not os.path.isdir(train_root):
        print("train/ не найден — нечего аугментировать.")
        return

    rng = random.Random(seed)
    total = 0
    for cls in sorted(os.listdir(train_root)):
        cls_dir = os.path.join(train_root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            src = os.path.join(cls_dir, fname)
            if not is_image_file(src):
                continue
            stem = os.path.splitext(fname)[0]
            # не аугментируем уже аугментированные (защита от повторного запуска)
            if any(stem.endswith(f"_{k}") or "_aug" in stem for k in AUG_TYPES):
                continue
            try:
                im = open_rgb(src)
            except Exception as e:
                print(f"  ! пропуск {src}: {e}")
                continue
            for kind in AUG_TYPES:
                dst = os.path.join(cls_dir, f"{stem}_{kind}.jpg")  # [JPEG]
                save_jpeg(apply_aug(im, kind, rng), dst)
                total += 1
    print(f"[i] Сгенерировано аугментаций (6 на изображение): {total}")


# ---------------------------------------------------------------------------
# 6. Балансировка train
# ---------------------------------------------------------------------------
def balance_train(out_root: str, target: int = None, seed=42):
    train_root = os.path.join(out_root, "train")
    if not os.path.isdir(train_root):
        return

    rng = random.Random(seed)

    def class_files(cls):
        d = os.path.join(train_root, cls)
        return [os.path.join(d, f) for f in os.listdir(d) if is_image_file(os.path.join(d, f))]

    classes = [d for d in sorted(os.listdir(train_root))
               if os.path.isdir(os.path.join(train_root, d))]
    counts = {c: len(class_files(c)) for c in classes}
    if not counts:
        return

    goal = target if target is not None else max(counts.values())
    print(f"[i] Балансировка train: цель = {goal} на класс")

    for cls in classes:
        current = counts[cls]
        if current >= goal:
            print(f"    {cls}: {current} — уже >= цели")
            continue
        need = goal - current
        originals = [p for p in class_files(cls)
                     if not any(os.path.splitext(os.path.basename(p))[0].endswith(f"_{k}")
                                for k in AUG_TYPES)]
        if not originals:
            originals = class_files(cls)
        if not originals:
            continue

        i = made = 0
        while made < need:
            src = originals[i % len(originals)]
            kind = AUG_TYPES[i % len(AUG_TYPES)]
            try:
                im = open_rgb(src)
                stem = os.path.splitext(os.path.basename(src))[0]
                dst = os.path.join(train_root, cls, f"{stem}_aug{made}.jpg")  # [JPEG]
                save_jpeg(apply_aug(im, kind, rng), dst)
                made += 1
            except Exception as e:
                print(f"  ! ошибка аугментации {src}: {e}")
            i += 1
        print(f"    {cls}: +{made} (итого {current + made})")


# ---------------------------------------------------------------------------
# 7. main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Split → аугментация train (6 типов). Формат: JPEG only."
    )
    parser.add_argument("plant", help="Имя каталога растения внутри images/.")
    parser.add_argument("--images-root", default="images")
    parser.add_argument("--out", default="dataset")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", metavar="IMG",
                        help="Показать 6 аугментаций одного изображения и выйти.")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--target", type=int, default=None)
    parser.add_argument("--no-balance", action="store_true")
    args = parser.parse_args()

    if args.preview:
        preview_augmentations(args.preview, "augmentation_preview.png")
        return

    plant_dir = os.path.join(args.images_root, args.plant)
    if not os.path.isdir(plant_dir):
        print(f"Ошибка: каталог не найден: {plant_dir}", file=sys.stderr)
        sys.exit(1)

    class_to_files = collect_images(plant_dir)
    if not class_to_files:
        print(f"В {plant_dir} не найдено JPEG-классов.", file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print(f"ИСХОДНОЕ РАСПРЕДЕЛЕНИЕ: {args.plant} (только JPEG)")
    print("=" * 70)
    for cls, files in class_to_files.items():
        print(f"  {cls:<30} {len(files):>6}")

    splits = stratified_split(
        class_to_files, args.train, args.val, args.test, seed=args.seed
    )
    print("\nРазбиение:")
    for s in ("train", "val", "test"):
        n = sum(len(v) for v in splits[s].values())
        print(f"  {s:<6} {n:>6}")

    save_split(splits, args.out)

    if args.no_augment:
        print("\n[i] --no-augment: аугментация пропущена.")
        return

    print("\nАугментация train (6 типов, JPEG)...")
    augment_train(args.out, seed=args.seed)

    if not args.no_balance:
        balance_train(args.out, target=args.target, seed=args.seed)

    print("\nГотово.")
    print(f"Структура: {args.out}/{{train,val,test}}/<class>/  (только .jpg)")


if __name__ == "__main__":
    main()