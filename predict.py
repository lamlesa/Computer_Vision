#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict.py — предсказание болезни листа по изображению.

Работает с моделью, обученной train.py (ансамбль на ручных признаках:
Random Forest + ExtraTrees + Kernel SVM, все написаны вручную на numpy).

Поддерживаются два формата (тип определяется по расширению файла):
  * leaf_model.pkl  — сама модель (joblib/pickle);
  * leaf_model.zip  — архив из train.py (внутри берётся leaf_model.pkl);
  * leaf_model.zip  также содержит classes.json, metrics.json и augmented_images/.

Если --model не указан, ищется leaf_model.pkl -> leaf_model.zip
(сначала в текущей папке, затем рядом со скриптом).

ВАЖНО: рядом с predict.py должен лежать train.py — из него берётся
extract_features, чтобы признаки при обучении и предсказании были идентичны.

Примеры:
    python predict.py "Apple/healthy/image (1).JPG"          # одно изображение
    python predict.py img.jpg --save result.png              # + сохранить картинку
    python predict.py images/Apple/rust/                     # все файлы папки
    python predict.py --eval test_split                      # accuracy на test-выборке
    python predict.py img.jpg --model leaf_model.zip         # модель из архива

Загружайте только доверенные .pkl/.zip — pickle может исполнять код.
"""

import argparse
import os
import sys
import tempfile
import zipfile

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
MODEL_NAMES = ("leaf_model.pkl", "leaf_model.zip")
INNER_NAMES = ("leaf_model.pkl",)

try:  # кириллица в консоли Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
class LeafPredictor:
    """Ансамбль из train.py на ручных признаках."""

    kind = "Ансамбль (RF + ExtraTrees + Kernel SVM, ручные признаки)"

    def __init__(self, path):
        import joblib

        try:
            from train import extract_features
        except ImportError as e:
            raise SystemExit("Положите train.py рядом с predict.py "
                             f"(нужна функция extract_features): {e}")
        self._extract = extract_features

        obj = joblib.load(path)
        if isinstance(obj, dict) and "model" in obj:      # формат train.py
            self.model = obj["model"]
            self.classes = [str(c) for c in obj["classes"]]
        else:                                             # старый формат (голый классификатор)
            self.model = obj
            self.classes = [str(c) for c in self.model.classes_]

    def predict_proba(self, paths):
        import cv2

        out = []
        for p in paths:
            try:
                feats = self._extract(cv2.imread(p))      # extract_features принимает массив BGR
            except Exception:
                feats = None
            out.append(None if feats is None else self.model.predict_proba([feats])[0])
        return out


def find_default_model():
    for name in MODEL_NAMES:
        for base in (os.getcwd(), SCRIPT_DIR):
            p = os.path.join(base, name)
            if os.path.isfile(p):
                return p
    return None


def load_predictor(path):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"Модель не найдена: {path!r}. Сначала запустите train.py либо укажите --model.")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".zip":
        tmp = tempfile.mkdtemp(prefix="leaf_model_")
        with zipfile.ZipFile(path) as zf:
            member = next((n for n in zf.namelist() if os.path.basename(n) in INNER_NAMES), None)
            if member is None:
                raise SystemExit(f"В архиве нет {INNER_NAMES}")
            path = os.path.join(tmp, os.path.basename(member))
            with open(path, "wb") as f:
                f.write(zf.read(member))
        ext = os.path.splitext(path)[1].lower()
    if ext == ".pkl":
        return LeafPredictor(path)
    raise SystemExit(f"Неизвестный тип модели: {ext}")


# ---------------------------------------------------------------------------
# Визуализация (как в задании: оригинал + лист без фона + предсказанный класс)
# ---------------------------------------------------------------------------
def remove_background(bgr):
    """Белый фон, остаётся самый крупный зелёный объект (маска как в Transformation.py)."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([20, 20, 20]), np.array([100, 255, 255]))
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    out = np.full_like(bgr, 255)
    out[solid > 0] = bgr[solid > 0]
    return out


def show_result(path, label, conf, top, save, show):
    import cv2
    import matplotlib
    headless = sys.platform.startswith("linux") and not os.environ.get("DISPLAY") \
        and "ipykernel" not in sys.modules
    if headless or not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bgr = cv2.imread(path)
    if bgr is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.2), facecolor="#1c1c1e")
    for ax, im, t in zip(axes, (bgr, remove_background(bgr)), ("Original", "Leaf (background removed)")):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t, color="white", fontsize=10)
        ax.axis("off")
    fig.text(0.5, 0.14, "=== Leaf disease prediction ===", color="white", ha="center", fontsize=13)
    fig.text(0.5, 0.08, "Class predicted : ", color="white", ha="right", fontsize=15)
    fig.text(0.5, 0.08, f"{label} ({conf * 100:.1f}%)", color="#5fd16f", ha="left", fontsize=15)
    fig.text(0.5, 0.02, "   |   ".join(f"{n}: {p * 100:.1f}%" for n, p in top),
             color="#b0b0b0", ha="center", fontsize=8)
    fig.subplots_adjust(bottom=0.22, top=0.92, wspace=0.05)
    if save:
        fig.savefig(save, dpi=150, facecolor=fig.get_facecolor())
        print(f"Картинка сохранена: {save}")
    if show and not headless:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Режимы работы
# ---------------------------------------------------------------------------
def list_images(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith(IMG_EXTS)]


def top_k(pred, probs, k):
    order = np.argsort(probs)[::-1][:k]
    return [(pred.classes[i], float(probs[i])) for i in order]


def predict_one(pred, path, k, save, show):
    probs = pred.predict_proba([path])[0]
    if probs is None:
        print(f"Не удалось обработать {path}: файл не читается или на нём не найден лист "
              "(пустая маска).", file=sys.stderr)
        return 2
    top = top_k(pred, probs, k)
    label, conf = top[0]
    print(f"Файл   : {path}")
    print(f"Модель : {pred.kind}")
    print(f"Класс  : {label}  (уверенность {conf * 100:.1f}%)")
    for n, p in top[1:]:
        print(f"         {n:<28} {p * 100:5.1f}%")
    headless = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    if save is None and (not show or headless) and "ipykernel" not in sys.modules:
        save = "prediction.png"
    show_result(path, label, conf, top, save, show)
    return 0


def predict_folder(pred, folder, k):
    files = list_images(folder)
    if not files:
        print(f"В {folder} нет изображений.")
        return 1
    for p, pr in zip(files, pred.predict_proba(files)):
        if pr is None:
            print(f"{os.path.basename(p):<40} -> ОШИБКА (лист не найден / файл не читается)")
        else:
            n, c = top_k(pred, pr, 1)[0]
            print(f"{os.path.basename(p):<40} -> {n:<28} {c * 100:5.1f}%")
    return 0


def collect_eval_files(root):
    """Файлы по классам с ЛЮБОЙ глубиной вложенности.
    Имя класса = путь папки от root с разделителем '__' (так же, как в train.py):
    dataset/val/Apple/Black_rot/x.jpg -> класс 'Apple__Black_rot'."""
    import re

    by_class = {}
    for r, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(IMG_EXTS):
                rel = os.path.relpath(os.path.join(r, f), root)
                cls = re.sub(r"[\\/]+", "__", os.path.dirname(rel))
                if cls:
                    by_class.setdefault(cls, []).append(os.path.join(r, f))
    return by_class


def _norm_class(name):
    r"""Apple_Black_rot, apple__black_rot, Apple\Black_rot -> apple__black_rot."""
    import re

    return re.sub(r"_+", "__", name.lower())


def evaluate(pred, root, cm_out):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    by_class = collect_eval_files(root)
    lookup = {}
    for c in pred.classes:
        lookup.setdefault(_norm_class(c), c)
    y_true, y_pred, failed = [], [], 0
    for cls in sorted(by_class):
        real = lookup.get(_norm_class(cls))
        if real is None:
            print(f"[!] Класс папки '{cls}' неизвестен модели — пропущен.")
            continue
        files = by_class[cls]
        print(f"  {cls:<30} {len(files):>5} файлов")
        for pr in pred.predict_proba(files):
            y_true.append(real)
            if pr is None:
                failed += 1
                y_pred.append("__failed__")
            else:
                y_pred.append(pred.classes[int(np.argmax(pr))])
    if not y_true:
        raise SystemExit(f"В {root} не найдено размеченных подпапок.")
    labels = [c for c in pred.classes if c in set(y_true)]
    acc = accuracy_score(y_true, y_pred)
    print(f"\nМодель: {pred.kind}")
    print(f"Accuracy: {acc * 100:.2f}%  ({sum(a == b for a, b in zip(y_true, y_pred))}/{len(y_true)}), "
          f"не удалось обработать: {failed}")
    print("\n" + classification_report(y_true, y_pred, labels=labels, zero_division=0, digits=3))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("Confusion matrix (строки — истина, столбцы — предсказание):")
    print(cm)
    print("\n" + ("✓ Цель проекта (>90%) достигнута." if acc > 0.9 else "✗ Точность ниже 90%."))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(labels), 1.2 + 1.1 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истина")
    ax.set_title(f"Confusion matrix, accuracy = {acc * 100:.1f}%")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(cm_out, dpi=150)
    plt.close(fig)
    print(f"Матрица ошибок сохранена: {cm_out}")


def main():
    ap = argparse.ArgumentParser(description="Предсказание болезни листа по изображению.")
    ap.add_argument("image", nargs="?", help="Путь к изображению (или к папке с изображениями).")
    ap.add_argument("--model", help="leaf_model.pkl | leaf_model.zip (по умолчанию — автопоиск).")
    ap.add_argument("--eval", metavar="DIR",
                    help="Оценить точность на папке вида DIR/<класс>/*.jpg (вложенность любая: "
                         "DIR/Apple/Black_rot/*.jpg тоже работает).")
    ap.add_argument("--topk", type=int, default=3, help="Сколько лучших классов показывать.")
    ap.add_argument("--save", help="Сохранить итоговую картинку в файл.")
    ap.add_argument("--no-show", action="store_true", help="Не открывать окно с картинкой.")
    ap.add_argument("--cm-out", default="confusion_matrix.png", help="Куда сохранить матрицу ошибок (--eval).")
    args = ap.parse_args()

    if not args.image and not args.eval:
        ap.error("укажите изображение или --eval DIR")

    pred = load_predictor(args.model or find_default_model())

    if args.eval:
        if not os.path.isdir(args.eval):
            raise SystemExit(f"Каталог не найден: {args.eval}")
        evaluate(pred, args.eval, args.cm_out)
        return
    if os.path.isdir(args.image):
        sys.exit(predict_folder(pred, args.image, args.topk))
    if not os.path.isfile(args.image):
        raise SystemExit(f"Файл не найден: {args.image}")
    sys.exit(predict_one(pred, args.image, args.topk, args.save, not args.no_show))


if __name__ == "__main__":
    main()