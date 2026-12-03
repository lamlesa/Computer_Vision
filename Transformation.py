import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def process_image(image_path, output_dir="outputs"):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return
    
    # Переводим из BGR (как читает OpenCV) в RGB (как понимает Matplotlib)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # Размытие
    blurred = cv2.GaussianBlur(img_rgb, (15, 15), 0)

    # Маска
    # Переводим в HSV 
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Задаем границы зеленого цвета
    lower_green = np.array([20, 20, 20])
    upper_green = np.array([90, 255, 255])
    # Создаем маску: белое где зеленый, черное где фон
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Закрываем дырки внутри листа и сглаживаем края
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Roi objects (Выделение объекта)
    # Накладываем маску на оригинал (фон становится черным)
    roi = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

    # Анализ
    # Ищем контуры на маске
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    analyzed_img = img_rgb.copy()
    if contours:
        # Берем самый большой контур (наш лист)
        largest_contour = max(contours, key=cv2.contourArea)
        # Рисуем прямоугольник вокруг листа
        x, y, w, h = cv2.boundingRect(largest_contour)
        cv2.rectangle(analyzed_img, (x, y), (x+w, y+h), (255, 0, 0), 2) # Синий прямоугольник
        # Рисуем контур листа
        cv2.drawContours(analyzed_img, [largest_contour], -1, (0, 255, 0), 2) # Зеленый контур

    # Pseudolandmarks (Псевдоконтрольные точки)
    landmarks_img = img_rgb.copy()
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        # Проходимся по контуру с шагом и ставим точки
        for i in range(0, len(largest_contour), max(1, len(largest_contour)//20)):
            pt = largest_contour[i][0]
            cv2.circle(landmarks_img, (pt[0], pt[1]), 4, (255, 0, 255), -1) # Розовые точки

    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    titles = ["Original", "Gaussian Blur", "Mask", "Roi objects", "Analyze object", "Pseudolandmarks"]
    images = [img_rgb, blurred, mask, roi, analyzed_img, landmarks_img]
    cmaps = [None, None, 'gray', None, None, None] # Для маски используем серую шкалу

    for ax, title, image, cmap in zip(axes, titles, images, cmaps):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f"{base_name}_transformations.png")
    plt.savefig(save_path, dpi=150)
    print(f"Сохранено: {save_path}")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обработка изображений листьев")
    parser.add_argument("image_path", help="Путь к изображению листа")
    parser.add_argument("--out", default="outputs", help="Папка для сохранения результата")
    args = parser.parse_args()

    process_image(args.image_path, args.out)