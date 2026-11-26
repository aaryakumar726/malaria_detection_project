import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

def gradcam(model, rgb_preprocessed, predicted_class):
    grad_model=keras.Model(model.inputs,[model.get_layer("cam_features").output,model.get_layer("infection_logit").output])
    batch=tf.convert_to_tensor(np.asarray(rgb_preprocessed,dtype=np.float32)[None,...])
    with tf.GradientTape() as tape:
        tape.watch(batch)
        features,logit=grad_model(batch,training=False)
        target=logit[:,0] if int(predicted_class)==1 else -logit[:,0]
    grads=tape.gradient(target,features)
    if grads is None: raise RuntimeError("Grad-CAM gradient unavailable")
    weights=tf.reduce_mean(grads,axis=(1,2),keepdims=True)
    heat=tf.nn.relu(tf.reduce_sum(features*weights,axis=-1))[0]
    heat=tf.math.divide_no_nan(heat,tf.reduce_max(heat)).numpy()
    heat=cv2.resize(heat,(rgb_preprocessed.shape[1],rgb_preprocessed.shape[0]))
    if float(heat.max())<=1e-8:
        return heat, np.asarray(rgb_preprocessed,dtype=np.uint8).copy()
    color=cv2.cvtColor(cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    overlay=cv2.addWeighted(np.asarray(rgb_preprocessed,dtype=np.uint8),.60,color,.40,0)
    return heat,overlay
