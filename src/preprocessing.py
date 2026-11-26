import cv2
import numpy as np

IMG_SIZE = 128

def preprocess_rgb(rgb, size=IMG_SIZE, return_steps=False):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an RGB image")
    resized = cv2.resize(rgb, (size,size), interpolation=cv2.INTER_AREA if max(rgb.shape[:2])>size else cv2.INTER_LINEAR)
    denoised = cv2.medianBlur(resized, 3)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2RGB)
    if return_steps:
        return enhanced, {"Original":rgb,"Resized":resized,"Median denoised":denoised,"CLAHE":enhanced,"Normalized [0,1]":enhanced.astype(np.float32)/255.0}
    return enhanced
