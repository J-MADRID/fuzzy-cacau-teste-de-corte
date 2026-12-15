import cv2
import numpy as np

# Âncoras do artigo: médias de (L*, a*, b*) nas imagens de DESENVOLVIMENTO
# de L-Ardósia (45 imagens) e C-Marrom (50 imagens). Ver scripts/recalcular_ancoras.py.
CENTROIDE_SLATY = np.array([25.4396, 1.4437, 5.8542])
CENTROIDE_BROWN = np.array([24.5885, 2.7072, 11.1343])

def extract_ic(image_bgr, mask):
    """
    Calculamos el Índice de Color (IC) de 0 a 10 usando la proyección 
    en el espacio CIELAB entre el centroide Slaty (0) y Brown (10).
    """
    # 1. Obtener CIELAB
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    
    # Extraer canales y filtrar por la máscara
    L_vals = lab[:, :, 0][mask == 255] * (100.0 / 255.0)
    a_vals = lab[:, :, 1][mask == 255] - 128.0
    b_vals = lab[:, :, 2][mask == 255] - 128.0
    
    if len(L_vals) == 0:
        return None
        
    # 2. Calcular el punto promedio de esta amêndoa específica
    punto_amendoa = np.array([np.mean(L_vals), np.mean(a_vals), np.mean(b_vals)])
    
    # 3. Matemáticas de proyección sobre la línea Slaty -> Brown
    vector_director = CENTROIDE_BROWN - CENTROIDE_SLATY
    longitud_total = np.linalg.norm(vector_director)
    
    # Vector desde el origen (Slaty) hasta nuestra amêndoa
    vector_amendoa = punto_amendoa - CENTROIDE_SLATY
    
    # Producto punto (proyección escalar)
    proyeccion_escalar = np.dot(vector_amendoa, vector_director)
    
    # Normalizar entre 0 y 1
    proporcion = proyeccion_escalar / (longitud_total ** 2)
    
    # Limitar entre 0 y 1 por si hay outliers
    proporcion = max(0.0, min(1.0, proporcion))
    
    # 4. Escalar a [0, 10] (Nuestro IC)
    IC = proporcion * 10.0
    
    return float(IC)