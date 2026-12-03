#!/usr/bin/env python3
"""
модель — ансамбль из трёх классификаторов:
    1) Random Forest  — бэггинг решающих деревьев (best-сплиты по Джини);
    2) ExtraTrees     — деревья со случайными порогами, без бэггинга;
    3) Kernel SVM     — one-vs-rest LS-SVM с RBF-ядром;
    финальное решение — усреднение вероятностей трёх моделей (soft voting).

Как это работает:
  1) файлы делятся 80/20 на train/test ДО аугментации (честный split);
  2) из каждого изображения извлекаются ручные признаки (цвет, форма, текстура);
  3) для train дополнительно делаются аугментированные копии (в памяти, на диск
     ничего не пишется и данные не изменяются);
  4) ансамбль обучается, точность проверяется на test.

Результат (по заданию, часть 4): знания сохраняются в архив leaf_model.zip,
внутри — обученная модель (leaf_model.pkl), classes.json, metrics.json
(точность на test) и папка augmented_images/ с аугментированными изображениями train.

Запуск:
    python train.py images --max-per-class 1000
    python train.py images --export-test test_split   # потом: predict.py --eval test_split
"""

import argparse
import json
import os
import random
import shutil
import time
import zipfile

import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

IMG_EXTS = (".jpg", ".jpeg", ".png")

# Настройки модели (можно менять, если обучение долгое — уменьшите N_TREES)
N_TREES = 60        # деревьев в Random Forest и в ExtraTrees
MAX_DEPTH = 12      # максимальная глубина дерева
MAX_FEATURES = 32   # сколько признаков-кандидатов рассматривается в одном узле
LANDMARKS = 256     # опорных точек в kernel-SVM

# МОДЕЛИ (реализованы с нуля)
class _Node:
    """Узел дерева: либо вопрос (feature <= threshold), либо готовый ответ (proba)."""

    __slots__ = ("feature", "threshold", "left", "right", "proba")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.proba = None


class DecisionTree:
    """Решающее дерево с критерием Джини.

    splitter="best"   — перебираем все пороги и берём лучший (обычное дерево, для RF);
    splitter="random" — берём один случайный порог на признак (так работают ExtraTrees).
    """

    def __init__(self, max_depth, min_samples_leaf, max_features, splitter, random_state):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.splitter = splitter
        self.random_state = random_state

    def fit(self, X, y, sample_weight):
        self.classes_ = np.unique(y)
        self._C = len(self.classes_)
        y = np.searchsorted(self.classes_, y)          # имена классов -> номера 0..C-1
        rng = np.random.default_rng(self.random_state)
        self._root = self._grow(X, y, sample_weight, np.arange(len(y)), 0, rng)
        return self

    @staticmethod
    def _gini(counts):
        """Джини = 1 - sum(p_k^2): 0 — все объекты одного класса, ~1 — вперемешку."""
        p = counts / (counts.sum() + 1e-12)
        return 1.0 - float((p * p).sum())

    def _grow(self, X, y, w, idx, depth, rng):
        node = _Node()
        counts = np.bincount(y[idx], weights=w[idx], minlength=self._C)
        node.proba = counts / (counts.sum() + 1e-12)   # доли классов в узле

        # Останавливаемся: max_depth, мало объектов или узел уже «чистый»
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf or (counts > 0).sum() <= 1:
            return node

        # Случайная подвыборка признаков-кандидатов (сила Random Forest)
        feats = rng.choice(X.shape[1], size=min(self.max_features, X.shape[1]), replace=False)

        best_score, best_f, best_thr = np.inf, None, None
        for f in feats:
            res = self._split_score(X, y, w, idx, f, rng)
            if res is not None and res[0] < best_score:
                best_score, best_f, best_thr = res[0], f, res[1]
        if best_f is None:
            return node

        mask = X[idx, best_f] <= best_thr
        node.feature, node.threshold = int(best_f), float(best_thr)
        node.left = self._grow(X, y, w, idx[mask], depth + 1, rng)
        node.right = self._grow(X, y, w, idx[~mask], depth + 1, rng)
        return node

    def _split_score(self, X, y, w, idx, f, rng):
        """Возвращает (Джини после сплита, порог) или None, если сплит невозможен."""
        vals = X[idx, f]
        n = len(idx)

        if self.splitter == "random":
            # ExtraTrees: один случайный порог между min и max значения признака
            lo, hi = float(vals.min()), float(vals.max())
            if hi <= lo:
                return None
            thr = rng.uniform(lo, hi)
            mask = vals <= thr
            if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
                return None
            cl = np.bincount(y[idx[mask]], weights=w[idx[mask]], minlength=self._C)
            cr = np.bincount(y[idx[~mask]], weights=w[idx[~mask]], minlength=self._C)
            score = (cl.sum() * self._gini(cl) + cr.sum() * self._gini(cr)) / (cl.sum() + cr.sum())
            return score, thr

        # Обычное дерево: перебор всех порогов. Векторизованно:
        # сортируем объекты по признаку и идём по кумулятивным весам классов.
        order = np.argsort(vals, kind="stable")
        ys, ws, svals = y[idx][order], w[idx][order], vals[order]
        Wt = ws.sum()
        cs = np.cumsum((ys[:, None] == np.arange(self._C)) * ws[:, None], axis=0)
        Wl_all = np.cumsum(ws)

        pos = np.arange(1, n)                          # объектов в левой части
        ok = (pos >= self.min_samples_leaf) & (pos <= n - self.min_samples_leaf) \
            & (svals[pos - 1] < svals[pos])            # порог только между разными значениями
        if not ok.any():
            return None
        Wl = Wl_all[pos - 1]
        Wr = Wt - Wl
        cl = cs[pos - 1]
        cr = cs[-1][None, :] - cl
        gl = 1.0 - ((cl / Wl[:, None]) ** 2).sum(axis=1)
        gr = 1.0 - ((cr / Wr[:, None]) ** 2).sum(axis=1)
        score = (Wl * gl + Wr * gr) / Wt
        score[~ok] = np.inf
        i = int(np.argmin(score))
        if not np.isfinite(score[i]):
            return None
        thr = 0.5 * (svals[pos[i] - 1] + svals[pos[i]])
        return float(score[i]), thr

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.zeros((len(X), self._C))
        self._route(X, self._root, np.arange(len(X)), out)
        return out

    def _route(self, X, node, rows, out):
        """Спускаем объекты по дереву, пока не дойдут до листьев."""
        if node.feature is None:
            out[rows] = node.proba
            return
        m = X[rows, node.feature] <= node.threshold
        if m.any():
            self._route(X, node.left, rows[m], out)
        if (~m).any():
            self._route(X, node.right, rows[~m], out)


class RandomForest:
    """Ансамбль деревьев. bootstrap=True + best-сплиты  = Random Forest,
    bootstrap=False + случайные пороги = ExtraTrees."""

    def __init__(self, n_estimators, max_depth, max_features, bootstrap, splitter, random_state):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.splitter = splitter
        self.random_state = random_state
        self.min_samples_leaf = 3

    def fit(self, X, y, sample_weight):
        self.classes_ = np.unique(y)
        ym = np.searchsorted(self.classes_, y)
        n = len(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for t in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n, n)            # бэггинг: выборка с возвращением
            else:
                idx = np.arange(n)
            tree = DecisionTree(self.max_depth, self.min_samples_leaf, self.max_features,
                                self.splitter, rng.integers(1 << 31))
            tree.fit(X[idx], ym[idx], sample_weight[idx])
            self.trees_.append(tree)
            if (t + 1) % 20 == 0:
                print(f"    деревьев обучено: {t + 1}/{self.n_estimators}")
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KernelSVM:
    """One-vs-rest LS-SVM с RBF-ядром.

    Вместо полного SMO решается линейная система (Phi^T W Phi + lambda I) A = Phi^T W y,
    где Phi — RBF-ядро объектов к опорным точкам-«лендмаркам» (подмножество train).
    Вероятности — softmax над решающими функциями каждого класса.
    """

    def __init__(self, C, n_landmarks, random_state):
        self.C = C
        self.n_landmarks = n_landmarks
        self.random_state = random_state

    @staticmethod
    def _rbf(A, B, gamma):
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
        return np.exp(-gamma * np.maximum(d2, 0))

    def fit(self, X, y, sample_weight):
        self.classes_ = np.unique(y)
        ym = np.searchsorted(self.classes_, y)
        n, d = X.shape

        # Нормировка признаков (z-score): у RBF-ядра все признаки должны быть
        # в одном масштабе, иначе доминируют самые большие по значению
        X = np.asarray(X, dtype=np.float64)
        self.mu_ = X.mean(axis=0)
        self.sigma_ = X.std(axis=0)
        self.sigma_[self.sigma_ < 1e-8] = 1.0
        X = (X - self.mu_) / self.sigma_

        self.gamma_ = 1.0 / (d * max(float(X.var()), 1e-8))   # как gamma='scale'
        rng = np.random.default_rng(self.random_state)
        m = min(self.n_landmarks, n)
        self.landmarks_ = X[rng.choice(n, size=m, replace=False)].astype(np.float64)

        # Веса классов: редким классам больше веса (несбалансированная выборка)
        cnt = np.bincount(ym, minlength=len(self.classes_))
        w = sample_weight * (n / (len(self.classes_) * np.maximum(cnt, 1)))[ym]

        Phi = self._rbf(X, self.landmarks_, self.gamma_)
        Phi = np.hstack([Phi, np.ones((n, 1))])               # столбец смещения
        lam = 1.0 / self.C
        Y = -np.ones((n, len(self.classes_)))                 # метки ±1 для каждого класса
        Y[np.arange(n), ym] = 1.0
        WPhiT = Phi * w[:, None]
        self.coef_ = np.linalg.solve(Phi.T @ WPhiT + lam * np.eye(m + 1), WPhiT.T @ Y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32).astype(np.float64)
        X = (X - self.mu_) / self.sigma_                      # та же нормировка, что в fit
        K = self._rbf(X, self.landmarks_, self.gamma_)
        K = np.hstack([K, np.ones((len(X), 1))])
        z = K @ self.coef_
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

class VotingEnsemble:
    """Итоговая модель: усредняет вероятности всех участников (soft voting)."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y, sample_weight):
        self.classes_ = np.unique(y)
        for name, m in self.models:
            t0 = time.time()
            print(f"  обучение {name}...")
            m.fit(X, y, sample_weight)
            print(f"  {name}: готово за {time.time() - t0:.0f}с")
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.mean([m.predict_proba(X) for _, m in self.models], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ===========================================================================
# ПРИЗНАКИ
# ===========================================================================
def leaf_mask(hsv):
    """Маска листа: зелёные пиксели + закрытие мелких дыр."""
    mask = cv2.inRange(hsv, (20, 20, 20), (100, 255, 255))
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def color_hist(channel, bins, rng, mask):
    """Нормированная гистограмма канала внутри маски листа."""
    h, _ = np.histogram(channel[mask > 0], bins=bins, range=rng)
    return (h / (h.sum() + 1e-5)).tolist()


def glcm_props(gray, mask, bbox):
    """Текстурные признаки GLCM: контраст, однородность, энергия и др."""
    x, y, w, h = bbox
    crop = gray[y:y + h, x:x + w].copy()
    crop[mask[y:y + h, x:x + w] == 0] = 0
    q = (crop >> 5).astype(np.uint8)                     # 256 -> 8 уровней
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=8, symmetric=True, normed=True)
    return [float(graycoprops(glcm, p).mean())
            for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")]


def extract_features(img_bgr):
    """Все признаки одного изображения -> вектор из чисел (или None, если листа нет)."""
    if img_bgr is None or img_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = leaf_mask(hsv)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)             # самый крупный контур = лист
    area = cv2.contourArea(cnt)
    if area < 100:
        return None

    # Форма: круг, плотность заполнения, вытянутость
    perimeter = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-5)
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-5
    solidity = area / hull_area
    x, y, w, h = cv2.boundingRect(cnt)
    extent = area / (w * h + 1e-5)
    aspect = min(w, h) / (max(w, h) + 1e-5)

    # Цвет листа: среднее и разброс в HSV и Lab
    mean_hsv, std_hsv = cv2.meanStdDev(hsv, mask=mask)
    mean_lab, std_lab = cv2.meanStdDev(lab, mask=mask)

    # Повреждения: всё внутри контура листа, но не попавшее в зелёную маску
    mask_solid = np.zeros_like(mask)
    cv2.drawContours(mask_solid, [cnt], -1, 255, -1)
    damaged_mask = cv2.bitwise_and(mask_solid, cv2.bitwise_not(mask))
    damaged_area = cv2.countNonZero(damaged_mask)
    damage_ratio = damaged_area / (area + 1)
    if damaged_area > 0:
        damaged_lab_mean = cv2.meanStdDev(lab, mask=damaged_mask)[0].ravel().tolist()
    else:
        damaged_lab_mean = [0.0, 0.0, 0.0]
    spot_contours, _ = cv2.findContours(damaged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_spots = sum(1 for c in spot_contours if cv2.contourArea(c) > 5)

    # Текстура: LBP в двух масштабах (гладкий лист vs пятнистый)
    lbp1 = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp2 = local_binary_pattern(gray, P=16, R=2, method="uniform")
    h1, _ = np.histogram(lbp1[mask > 0], bins=10, range=(0, 10))
    h2, _ = np.histogram(lbp2[mask > 0], bins=18, range=(0, 18))
    lbp_hist = np.concatenate([h1, h2]).astype(float)
    lbp_hist /= lbp_hist.sum() + 1e-5

    # Края: плотность линий (жилки, рваные края)
    edges = cv2.Canny(gray, 60, 180)
    edge_density = cv2.countNonZero(cv2.bitwise_and(edges, edges, mask=mask)) / (area + 1e-5)

    # HOG: градиенты по всему листу (общий «рисунок»)
    crop = cv2.resize(cv2.cvtColor(img_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY), (96, 96))
    hog_feat = hog(crop, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    feats = [
        area / 1e4, perimeter / 1e3, circularity, solidity, extent, aspect,
        *mean_hsv.ravel(), *std_hsv.ravel(),
        *mean_lab.ravel(), *std_lab.ravel(),
        *color_hist(hsv[:, :, 0], 16, (0, 180), mask),
        *color_hist(hsv[:, :, 1], 12, (0, 256), mask),
        *color_hist(hsv[:, :, 2], 12, (0, 256), mask),
        damage_ratio, float(num_spots), *damaged_lab_mean,
        *lbp_hist.tolist(),
        edge_density,
        *glcm_props(gray, mask, (x, y, w, h)),
        *hog_feat.tolist(),
    ]
    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def augment(img):
    """Аугментации в памяти: оригинал, отражение и 4 поворота."""
    yield img
    yield cv2.flip(img, 1)
    rows, cols = img.shape[:2]
    for ang in (12, -12, 25, -25):
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), ang, 1.0)
        yield cv2.warpAffine(img, M, (cols, rows))


# ===========================================================================
# ДАННЫЕ И ОБУЧЕНИЕ
# ===========================================================================
def collect_files(data_dir, max_per_class, seed):
    """-> {класс: [пути к файлам]}.

    Работает с любой глубиной вложенности: и leaves/<класс>/*.jpg, и
    leaves/<растение>/<класс>/*.jpg. Классом считается любая папка, в которой
    лежат изображения; имя класса — путь от data_dir через «__».
    """
    by_class = {}
    for root, _, files in os.walk(data_dir):
        imgs = [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(IMG_EXTS)]
        if not imgs:
            continue
        cls = os.path.relpath(root, data_dir).replace(os.sep, "__")
        rng = random.Random(seed)
        rng.shuffle(imgs)
        if max_per_class:
            imgs = imgs[:max_per_class]
        by_class[cls] = imgs
    return by_class


def featurize(paths, labels, do_augment, desc, save_dir=None):
    """Извлечение признаков из списка файлов (с аугментацией или без).

    Если save_dir задан (для train), аугментированные копии дополнительно
    сохраняются на диск в save_dir/<класс>/ — они пойдут в итоговый zip.
    """
    X, y = [], []
    t0 = time.time()
    for i, (p, lbl) in enumerate(zip(paths, labels)):
        img = cv2.imread(p)
        if img is None:
            continue
        variants = augment(img) if do_augment else [img]
        for k, v in enumerate(variants):
            f = extract_features(v)
            if f is None:
                continue
            X.append(f)
            y.append(lbl)
            if save_dir is not None and k > 0:      # k>0 — только аугментированные копии
                d = os.path.join(save_dir, lbl)
                os.makedirs(d, exist_ok=True)
                stem = os.path.splitext(os.path.basename(p))[0]
                cv2.imwrite(os.path.join(d, f"{stem}_aug{k}.jpg"), v)
        if (i + 1) % 200 == 0:
            print(f"  {desc}: {i + 1}/{len(paths)} файла, {len(X)} объектов за {time.time() - t0:.0f}с")
    return np.array(X), np.array(y)


def make_zip(zip_path, files, images_root=None):
    """Архив по заданию: модель + метрики + аугментированные изображения train."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if os.path.isfile(f):
                zf.write(f, os.path.basename(f))
        n = 0
        if images_root and os.path.isdir(images_root):
            for root, _, fs in os.walk(images_root):
                for f in fs:
                    full = os.path.join(root, f)
                    zf.write(full, os.path.join("augmented_images", os.path.relpath(full, images_root)),
                             compress_type=zipfile.ZIP_STORED)
                    n += 1
            print(f"В архив добавлено аугментированных изображений: {n}")


def main():
    ap = argparse.ArgumentParser(description="Обучение ансамбля (RF + ExtraTrees + KernelSVM, с нуля).")
    ap.add_argument("data_dir", help="папка вида images/<растение>/<класс>/*.jpg")
    ap.add_argument("--max-per-class", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="leaf_model.pkl")
    ap.add_argument("--export-test", metavar="DIR", default=None,
                    help="скопировать тестовые файлы в DIR/<класс>/ (для predict.py --eval DIR)")
    ap.add_argument("--no-zip", action="store_true", help="не создавать leaf_model.zip")
    ap.add_argument("--no-images", action="store_true", help="не сохранять аугментированные изображения")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    # 1. Файлы и честный split ДО аугментации
    by_class = collect_files(args.data_dir, args.max_per_class, args.seed)
    classes = sorted(by_class)
    print(f"Классы ({len(classes)}): {classes}")
    paths = [p for c in classes for p in by_class[c]]
    labels = [c for c in classes for _ in by_class[c]]
    if not paths:
        raise SystemExit("Не найдено изображений. Проверьте путь к данным.")

    tr_p, te_p, tr_l, te_l = train_test_split(paths, labels, test_size=0.2,
                                              stratify=labels, random_state=args.seed)
    print(f"Файлов: train={len(tr_p)}, test={len(te_p)}. Аугментация будет только для train.")

    if args.export_test:
        if os.path.isdir(args.export_test):
            shutil.rmtree(args.export_test)
        for p, lbl in zip(te_p, te_l):
            d = os.path.join(args.export_test, lbl)
            os.makedirs(d, exist_ok=True)
            shutil.copy2(p, d)
        print(f"Тестовые файлы скопированы в '{args.export_test}' — теперь можно запустить "
              f"predict.py --eval {args.export_test} --model {args.out}.")

    # 2. Признаки (+ сохранение аугментированных изображений для архива)
    aug_dir = None
    if not args.no_images:
        aug_dir = "augmented_train"
        if os.path.isdir(aug_dir):
            shutil.rmtree(aug_dir)
    print("Извлечение признаков (train, с аугментацией)...")
    X_train, y_train = featurize(tr_p, tr_l, do_augment=True, desc="train", save_dir=aug_dir)
    print("Извлечение признаков (test, без аугментации)...")
    X_test, y_test = featurize(te_p, te_l, do_augment=False, desc="test")
    print(f"Объектов: {X_train.shape[0]} train / {X_test.shape[0]} test, признаков {X_train.shape[1]}")
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise SystemExit("Пустые выборки: не удалось извлечь признаки.")

    # 3. Веса классов: редким классам больше веса
    classes_arr = np.array(classes)
    ym = np.searchsorted(classes_arr, y_train)
    cnt = np.bincount(ym, minlength=len(classes))
    sample_weight = (len(y_train) / (len(classes) * np.maximum(cnt, 1)))[ym]

    # 4. Модель: import себя, чтобы pickle сохранял классы как train.*, а не __main__
    import train as _m
    rf = _m.RandomForest(N_TREES, MAX_DEPTH, MAX_FEATURES, bootstrap=True, splitter="best",
                         random_state=args.seed)
    et = _m.RandomForest(N_TREES, MAX_DEPTH, MAX_FEATURES, bootstrap=False, splitter="random",
                         random_state=args.seed + 1)
    svm = _m.KernelSVM(C=10.0, n_landmarks=LANDMARKS, random_state=args.seed)
    model = _m.VotingEnsemble([("Random Forest", rf), ("ExtraTrees", et), ("Kernel SVM", svm)])

    print("\nОбучение ансамбля (все модели написаны в этом файле)...")
    model.fit(X_train, y_train, sample_weight)

    # 5. Оценка на test
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nАнсамбль: accuracy = {acc * 100:.2f}%")
    for name, m in model.models:
        print(f"  {name}: {accuracy_score(y_test, m.predict(X_test)) * 100:.2f}%")
    print("\nДетальный отчет по классам:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 6. Сохранение: модель + метрики + zip с аугментированными изображениями
    joblib.dump({"model": model, "classes": classes}, args.out)
    json.dump(classes, open("classes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"accuracy_test": acc, "n_train": len(X_train), "n_test": len(X_test),
               "classes": classes}, open("metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"Модель сохранена в '{args.out}'.")

    if not args.no_zip:
        zip_path = "leaf_model.zip"
        make_zip(zip_path, [args.out, "classes.json", "metrics.json"], aug_dir)
        print(f"Архив: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} МБ)")
    print(f"Время работы: {time.time() - t0:.1f} сек.")


if __name__ == "__main__":
    main()