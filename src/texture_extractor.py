import numpy as np
import cv2
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import reconstruction
from skimage.measure import label

def _ellipse(r):
    r = max(int(r), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

def _masked_gaussian(img, w, sigma):
    num = cv2.GaussianBlur(img * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)

def extract_gc(image_bgr, mask,
               sigma_rel=(0.010, 0.015, 0.022),
               bg_sigma_rel=0.12,
               tau_hi=0.20, tau_lo=0.10,
               tau_dark=0.26,           
               min_width_rel=0.006,     
               min_area_rel=0.0008,
               roi_erode_rel=0.025,
               groove_band=0.25,
               groove_angle_deg=25.0,
               return_debug=False):
    
    
   # Redimensionar la imagen para acelerar la Hessiana
    h, w = image_bgr.shape[:2]
    max_dim = 512  # 512px es suficiente para textura y vuela en cálculo
    scale = min(max_dim / max(h, w), 1.0)
    
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    m = mask > 0
    A = int(m.sum())
    if A == 0:
        raise ValueError("Máscara vacía")
    D = np.sqrt(4.0 * A / np.pi)

    # 1) ROI
    roi = cv2.erode(m.astype(np.uint8), _ellipse(roi_erode_rel * D)).astype(bool)

    # 2) Normalización de iluminación (modelo multiplicativo -> log)
    L = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) + 1.0
    L = np.minimum(L, np.percentile(L[roi], 99))
    logL = np.log(L)
    w_mask = roi.astype(np.float32)
    bg = _masked_gaussian(logL, w_mask, bg_sigma_rel * D)
    r = np.where(roi, logL - bg, 0.0).astype(np.float32)

    # 3) Valles multiescala (Hessiana)
    R = np.zeros_like(r)
    Hrr, Hrc, Hcc = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
    for s in sigma_rel:
        sig = max(s * D, 1.0)
        H = hessian_matrix(r, sigma=sig, order='rc', use_gaussian_derivatives=True)
        l1 = hessian_matrix_eigvals(H)[0]
        resp = (sig ** 2) * np.maximum(l1, 0.0)
        upd = resp > R
        R = np.where(upd, resp, R)
        for dst, src in zip((Hrr, Hrc, Hcc), H):
            dst[upd] = src[upd]
    R[~roi] = 0

    # 4) Histéresis
    ridge = apply_hysteresis_threshold(R, tau_lo, tau_hi) & roi

    # 5) Reconstrucción geodésica
    dark = (r < -tau_dark) & roi
    seed = ridge & dark
    F = reconstruction(seed.astype(np.uint8), dark.astype(np.uint8), method='dilation').astype(bool)

    # 6) Apertura
    rho = max(1, int(round(min_width_rel * D)))
    F = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(rho)).astype(bool)

    # 7) Surco central
    ys, xs = np.nonzero(m)
    P = np.column_stack([xs, ys]).astype(np.float64)
    c = P.mean(0)
    _, evecs = np.linalg.eigh(np.cov((P - c).T))
    e1, e2 = evecs[:, 1], evecs[:, 0]
    u, v = (P - c) @ e1, (P - c) @ e2
    coef = np.polyfit(u, v, 2)
    edges = np.linspace(u.min(), u.max(), 41)
    idx = np.clip(np.digitize(u, edges) - 1, 0, 39)
    uc, hw = [], []
    for k in range(40):
        sel = idx == k
        if sel.sum() > 20:
            uc.append(u[sel].mean())
            hw.append(0.5 * (np.percentile(v[sel], 98) - np.percentile(v[sel], 2)))
    uc, hw = np.array(uc), np.array(hw)

    groove = np.zeros_like(F)
    fy, fx = np.nonzero(F)
    if fy.size:
        Q = np.column_stack([fx, fy]).astype(np.float64) - c
        uq, vq = Q @ e1, Q @ e2
        in_band = np.abs(vq - np.polyval(coef, uq)) < groove_band * np.interp(uq, uc, hw)
        slope = np.polyval(np.polyder(coef), uq)
        tx = e1[0] + slope * e2[0]
        ty = e1[1] + slope * e2[1]
        n = np.hypot(tx, ty); tx, ty = tx / n, ty / n
        phi = 0.5 * np.arctan2(2 * Hrc[fy, fx], Hrr[fy, fx] - Hcc[fy, fx])
        along_r, along_c = -np.sin(phi), np.cos(phi)
        cos_ang = np.abs(along_r * ty + along_c * tx)
        aligned = cos_ang > np.cos(np.deg2rad(groove_angle_deg))
        sel = in_band & aligned
        groove[fy[sel], fx[sel]] = True
        groove = cv2.dilate(groove.astype(np.uint8), _ellipse(rho + 1)).astype(bool) & F

    F2 = F & ~groove
    F2 = cv2.morphologyEx(F2.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(rho)).astype(bool)

    # 8) Filtro de área y GC
    lab = label(F2, connectivity=2)
    if lab.max() > 0:
        areas = np.bincount(lab.ravel())
        keep = areas >= min_area_rel * A
        keep[0] = False
        F2 = keep[lab]
    denom = max(int(roi.sum()) - int(groove.sum()), 1)
    gc = 100.0 * F2.sum() / denom

    if not return_debug:
        return float(gc)
        
    blocks = label(roi & ~cv2.dilate(F2.astype(np.uint8), _ellipse(1)).astype(bool))
    n_blocks = int((np.bincount(blocks.ravel())[1:] >= min_area_rel * A).sum())
    
    return float(gc), dict(fissures=F2, groove=groove, ridge=ridge, R=R, r=r, n_blocks=n_blocks)