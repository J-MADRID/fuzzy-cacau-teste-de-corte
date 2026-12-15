import cv2
import numpy as np

def segment_bean(image_bgr):
    """
    Recibe una imagen BGR y devuelve una máscara binaria (0 o 255) 
    que aísla la amêndoa eliminando el fondo verde usando Otsu.
    """
    # 1. Convertir a escala de grises
    # El fondo verde brillante se verá casi blanco, la amêndoa oscura.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Umbralización de Otsu
    # THRESH_BINARY_INV: Lo oscuro (amêndoa) se vuelve blanco (255), lo claro (fondo) se vuelve negro (0).
    # Otsu calcula el umbral perfecto automáticamente.
    _, mask_bean = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Limpieza morfológica (igual que antes)
    kernel = np.ones((5, 5), np.uint8)
    mask_bean = cv2.morphologyEx(mask_bean, cv2.MORPH_OPEN, kernel)
    mask_bean = cv2.morphologyEx(mask_bean, cv2.MORPH_CLOSE, kernel)

    # 4. Encontrar el contorno más grande (garantiza que solo tomamos la amêndoa principal)
    contours, _ = cv2.findContours(mask_bean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return np.zeros_like(mask_bean)

    # Crear una máscara limpia solo con la amêndoa más grande
    largest_contour = max(contours, key=cv2.contourArea)
    mask_clean = np.zeros_like(mask_bean)
    cv2.drawContours(mask_clean, [largest_contour], -1, 255, thickness=cv2.FILLED)

    return mask_clean