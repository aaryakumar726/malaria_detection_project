"""MalariaScan AI: Streamlit interface for the trained cell classifier."""
from io import BytesIO
from pathlib import Path
import os
import threading

# CPU inference is sufficient; keep resource use moderate on free hosting.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')

import numpy as np
import pandas as pd
import streamlit as st
from src.inference import ROOT, load_metadata, load_model, read_image, classify

st.set_page_config(page_title='MalariaScan AI', page_icon='🔬', layout='wide')
ASSETS = ROOT / 'assets'

@st.cache_data
def metadata():
    return load_metadata()

@st.cache_resource(show_spinner='Loading trained MobileNetV2 model...')
def model_resource():
    return load_model(), threading.RLock()


def show_asset(name, caption=None):
    path = ASSETS / name
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f'Missing exported asset: {name}')


def pct(x):
    return f'{float(x):.2%}'

st.sidebar.title('MalariaScan AI')
st.sidebar.caption('Explainable AI · Academic prototype')
page = st.sidebar.radio('Navigation', ['Malaria Detection', 'Model Performance', 'About Project'])
st.sidebar.divider()
st.sidebar.info('For educational use only. Not a medical diagnosis or a substitute for a doctor.')

try:
    meta = metadata()
except Exception as exc:
    st.error(f'Could not load exported metadata: {exc}')
    st.stop()

if page == 'Malaria Detection':
    st.title('🔬 MalariaScan AI')
    st.write('Analyze a single cropped red blood cell using a trained CNN and inspect the regions influencing its prediction.')
    st.caption('Biocon Ltd. academic case study — independent student project')
    st.warning('Use only de-identified, cropped cell images. This prototype cannot diagnose malaria in a patient or analyze a whole blood smear. Non-cell images are not reliably rejected.')
    mode = st.radio('Choose input', ['Upload image', 'Demo: healthy cell', 'Demo: infected cell'], horizontal=True)
    source = None
    if mode == 'Upload image':
        uploaded = st.file_uploader('Upload one cropped cell image (PNG/JPEG, up to 10 MB)', type=['png','jpg','jpeg'])
        if uploaded is not None:
            source = BytesIO(uploaded.getvalue())
    else:
        source = ASSETS / ('demo_healthy.png' if mode == 'Demo: healthy cell' else 'demo_infected.png')
        st.caption('Demo labels come from the held-out dataset; the model may still make mistakes.')
    if source is None:
        st.info('Upload an image or select a demo sample to get started.')
    else:
        try:
            rgb = read_image(source)
        except Exception as exc:
            st.error(f'Image could not be opened: {exc}')
            st.stop()
        st.image(rgb, caption='Original image', width=240)
        if st.button('Analyze cell', type='primary', use_container_width=True):
            try:
                with st.spinner('Running inference and Grad-CAM...'):
                    model, lock = model_resource()
                    threshold = float(meta['threshold'])
                    with lock:
                        score, label, processed, steps = classify(model, rgb, threshold)
                        # A Grad-CAM failure must not silently invalidate an otherwise valid prediction.
                        try:
                            from src.gradcam import gradcam
                            heat, overlay = gradcam(model, processed, label)
                            cam_error = None
                        except Exception as exc:
                            heat, overlay, cam_error = None, None, str(exc)
                st.subheader('Analysis result')
                if label == 1:
                    st.error('Model prediction: Malaria-infected (Parasitized)', icon='🔬')
                else:
                    st.success('Model prediction: Healthy (Uninfected)', icon='🔬')
                cols = st.columns(3)
                cols[0].metric('Infection score', pct(score))
                cols[1].metric('Healthy score', pct(1-score))
                cols[2].metric('Infection threshold', f'{threshold:.4f}')
                st.progress(score, text='Raw infection score (0 to 1)')
                st.caption('Scores are uncalibrated sigmoid outputs (not clinical confidence). A score at or above the stored threshold is labeled infected, even if below 50%.')
                a,b,c = st.columns(3)
                a.image(rgb, caption='Original RGB', use_container_width=True)
                b.image(processed, caption='Median filter + CLAHE', use_container_width=True)
                if cam_error:
                    c.warning('Grad-CAM unavailable: ' + cam_error)
                elif overlay is not None:
                    c.image(overlay, caption='Grad-CAM overlay (processed coordinates)', use_container_width=True)
                    if float(np.max(heat)) <= 1e-8:
                        st.warning('No positive Grad-CAM activation for this prediction. The overlay is unchanged.')
                    else:
                        st.caption('Warmer colours mark regions with stronger positive influence on the predicted class. They do not prove parasite location.')
                with st.expander('View preprocessing stages and normalization'):
                    cols = st.columns(4)
                    for col,key in zip(cols, ['Original','Resized','Median denoised','CLAHE']):
                        col.image(steps[key],caption=key,use_container_width=True)
                    st.write('The processed RGB values remain in [0, 255] when passed to the model. MobileNetV2 normalization to [-1, 1] is embedded in the saved model.')
                st.info('A medical expert would review the original cell, the AI output and the heatmap together. Do not use this result for treatment decisions.')
            except Exception as exc:
                st.error(f'Inference failed: {exc}')
                st.caption('Verify the trained model file and install the dependencies from requirements.txt.')

elif page == 'Model Performance':
    st.title('Model performance')
    m = meta['test_metrics']
    st.caption(f"Held-out test set: {meta['test_count']:,} cells | Selected model: {meta['selected_model']} | Threshold: {meta['threshold']:.4f}")
    metrics = [('Accuracy','accuracy'),('Precision','precision'),('Recall / Sensitivity','recall'),('Specificity','specificity'),('F1-score','f1'),('ROC-AUC','roc_auc')]
    for row in [metrics[:3],metrics[3:]]:
        for col,(title,key) in zip(st.columns(3),row):
            col.metric(title, f"{m[key]:.4f}" if key=='roc_auc' else pct(m[key]))
    st.warning(f"The model missed {m['fn']} of {m['fn']+m['tp']:,} infected test cells. Cell-level results do not establish clinical safety.")
    a,b = st.columns(2)
    with a: show_asset('confusion_matrix.png','Selected model confusion matrix')
    with b: show_asset('roc_curve.png','ROC curves for all three experiments')
    st.subheader('Experiment comparison')
    names = {'E1_baseline_handled':'Baseline CNN + handling','E2_mobile_unhandled':'MobileNetV2 without extra handling','E3_mobile_handled':'MobileNetV2 + handling'}
    choice = st.radio('Operating point', ['Validation-selected thresholds','Common threshold (0.5)'], horizontal=True)
    rows = meta['comparison'] if choice.startswith('Validation') else meta['comparison_default_threshold']
    df = pd.DataFrame(rows)
    df['experiment'] = df['experiment'].map(names)
    df = df[['experiment','threshold','accuracy','precision','recall','specificity','f1','roc_auc','fn']].copy()
    for key in ['accuracy','precision','recall','specificity','f1']:
        df[key] = df[key].map(pct)
    df['threshold'] = df['threshold'].map(lambda v:f'{v:.6f}')
    df['roc_auc'] = df['roc_auc'].map(lambda v:f'{v:.4f}')
    df.columns = ['Experiment','Threshold','Accuracy','Precision','Recall','Specificity','F1','ROC-AUC','False negatives']
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption('Extra imbalance handling did not improve the advanced model in this short run. E2 and E3 compare class weights and extra minority augmentation as a combined intervention.')
    show_asset('training_curves.png','Training and validation curves')
    show_asset('confusion_matrices.png','Confusion matrices for the experiments')
    st.subheader('Grad-CAM examples')
    show_asset('gradcam_examples.png','Exported explanations for correct and incorrect predictions, where available')

else:
    st.title('About MalariaScan AI')
    st.write('An academic project inspired by the Biocon Ltd. automated blood sample diagnosis scenario. It compares a custom CNN and MobileNetV2 for binary classification of cropped red blood cells.')
    st.subheader('Dataset and methodology')
    st.markdown('[NIH Cell Images for Detecting Malaria — Kaggle](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria)')
    st.write('Explore and deduplicate → group-aware train/validation/test split → resize → median filtering → CLAHE → training-only augmentation and imbalance experiment → baseline CNN and transfer learning → evaluation → Grad-CAM → expert review.')
    st.write('The fast-mode run used 4,000 training images (80% healthy, 20% infected) and the full validation and test partitions. Patient groups are inferred from filenames, not independently confirmed with official patient metadata.')
    show_asset('class_distribution.png','Dataset class distribution')
    show_asset('preprocessing.png','Preprocessing visualization from training')
    show_asset('augmentation.png','Training augmentations')
    st.subheader('Team')
    st.write('Arnav Mediratta — AI/ML | Bharat Ghai — Website and deployment | Tanishq Shahi — Research and presentation')
    st.subheader('Limitations')
    st.write('Research dataset only; no external or clinical validation, no patient-level diagnosis, no out-of-distribution rejection and no probability calibration. Grad-CAM is an attribution aid, not parasite segmentation.')
