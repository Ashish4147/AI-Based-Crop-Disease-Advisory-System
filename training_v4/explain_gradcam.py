
import numpy as np, tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.saving import register_keras_serializable

@register_keras_serializable(package="Custom")
class ContrastEnhance(Layer):
    def __init__(self, contrast_factor=1.15, **kwargs):
        super().__init__(**kwargs); self.contrast_factor = contrast_factor
    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        return (inputs - mean) * self.contrast_factor + mean
    def get_config(self):
        c = super().get_config(); c.update({"contrast_factor": self.contrast_factor}); return c

def _parts(model):
    bb = [l for l in model.layers if isinstance(l, tf.keras.Model)][0]
    return model.get_layer("contrast"), bb, model.get_layer("gap"), model.get_layer("cls")

def gradcam(model, img, class_idx=None):
    """img: float32 (H,W,3) raw 0-255, already resized. Returns (cam[h,w] in 0..1, class_idx, probs)."""
    ce, bb, gap, cls = _parts(model)
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        fmap = bb(ce(x), training=False)
        tape.watch(fmap)
        logits = tf.matmul(gap(fmap), cls.kernel) + cls.bias       # pre-softmax score (no saturation)
        probs = tf.nn.softmax(logits)
        idx = int(tf.argmax(probs[0])) if class_idx is None else int(class_idx)
        score = logits[0, idx]
    g = tape.gradient(score, fmap)
    w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8), idx, probs[0].numpy()

def cam_up(cam, size):
    return tf.image.resize(cam[None, :, :, None], size, method="bilinear")[0, :, :, 0].numpy()

def overlay(img, cam, alpha=0.45):
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam_up(cam, img.shape[:2]))[..., :3] * 255
    return np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype("uint8")

def explain_image(model, class_names, image_path, T=1.0, overlay_path=None):
    """Explainability object for one leaf photo (same preprocessing as image_classifier.load_image)."""
    size = tuple(model.input_shape[1:3])
    raw = tf.io.read_file(image_path)
    img = tf.image.resize(tf.image.decode_image(raw, channels=3, expand_animations=False), size).numpy()
    cam, idx, p = gradcam(model, img)
    lp = np.log(np.clip(p, 1e-8, 1)) / T; q = np.exp(lp - lp.max()); q /= q.sum()
    up = cam_up(cam, size); ys, xs = np.mgrid[0:size[0], 0:size[1]]; s = up.sum() + 1e-8
    top = np.argsort(q)[::-1][:3]
    if overlay_path:
        from PIL import Image
        Image.fromarray(overlay(img, cam)).save(overlay_path)
    return {"method": "Grad-CAM (last conv feature map, MobileNetV3)",
            "predicted_label": class_names[idx], "confidence_raw": float(p[idx]),
            "confidence_calibrated": float(q[idx]),
            "top3": [(class_names[i], float(q[i])) for i in top],
            "focus": {"center_x": float((up * xs).sum() / s / size[1]), "center_y": float((up * ys).sum() / s / size[0]),
                      "area_fraction": float((up >= 0.5).mean())},
            "heatmap_png": overlay_path}