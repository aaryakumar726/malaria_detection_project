"""Run from the repository root: python -m tests.smoke_test"""
import numpy as np
from src.inference import ROOT, load_metadata, load_model, read_image, classify
from src.gradcam import gradcam

def main():
    meta = load_metadata()
    model = load_model()
    for name in ('healthy','infected'):
        rgb = read_image(ROOT / 'assets' / f'demo_{name}.png')
        score, label, processed, _ = classify(model, rgb, meta['threshold'])
        heat, overlay = gradcam(model, processed, label)
        assert processed.shape == overlay.shape == (128,128,3)
        assert heat.shape == (128,128) and np.isfinite(heat).all()
        print(f'{name}: infection score={score:.6f}, predicted={label}, heatmap valid')
    print('Inference and Grad-CAM smoke test passed. Correct predictions are not required for this test.')

if __name__ == '__main__':
    main()
