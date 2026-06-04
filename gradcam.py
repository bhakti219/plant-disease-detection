"""
gradcam.py — Gradient-weighted Class Activation Mapping (Grad-CAM)

What is Grad-CAM?
  Grad-CAM highlights the regions of an image that the model "looked at"
  when making its prediction. It's a way to interpret WHY the model said
  what it said — very useful for plant disease diagnosis.

How it works (simple version):
  1. Pick the last convolutional layer of the network.
  2. Do a forward pass → get predicted class.
  3. Compute gradients of the class score w.r.t. that layer's feature maps.
  4. Weight the feature maps by their gradient magnitudes.
  5. Average and ReLU → a heatmap showing important regions.
  6. Overlay the heatmap on the original image.
"""

import numpy as np
import cv2
import tensorflow as tf
from PIL import Image


# ─────────────────────────────────────────────
# CORE GRAD-CAM
# ─────────────────────────────────────────────
def compute_gradcam(model, img_array, class_idx=None, layer_name=None):
    """
    Parameters
    ----------
    model      : loaded Keras model
    img_array  : numpy array, shape (1, H, W, 3), values in [0, 1]
    class_idx  : which class to visualise (None → uses predicted class)
    layer_name : name of the last conv layer (None → auto-detected)

    Returns
    -------
    heatmap    : numpy array (H, W) with values in [0, 1]
    class_idx  : the class that was visualised
    """

    # ── Auto-detect last conv layer if not supplied ──
    if layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_name = layer.name
                break
        if layer_name is None:
            raise ValueError("Could not find a Conv2D layer. Supply layer_name manually.")

    # ── Build a sub-model that outputs (conv features, predictions) ──
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    # ── Forward pass with gradient tape ──
    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)
        if class_idx is None:
            class_idx = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_idx]

    # ── Compute gradients ──
    grads = tape.gradient(loss, conv_outputs)            # shape: (1, h, w, C)

    # ── Pool gradients over spatial dims (global average pooling) ──
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # shape: (C,)

    # ── Weight feature maps by pooled gradients ──
    conv_outputs = conv_outputs[0]                        # (h, w, C)
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]  # (h, w, 1)
    heatmap = tf.squeeze(heatmap)                         # (h, w)

    # ── ReLU + normalise to [0, 1] ──
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), class_idx


# ─────────────────────────────────────────────
# OVERLAY HEATMAP ON IMAGE
# ─────────────────────────────────────────────
def overlay_heatmap(original_pil_img, heatmap, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Blend a Grad-CAM heatmap onto the original PIL image.

    Parameters
    ----------
    original_pil_img : PIL.Image  (any size, RGB)
    heatmap          : numpy array (H, W), values in [0, 1]
    alpha            : heatmap opacity  (0 = invisible, 1 = opaque)
    colormap         : OpenCV colormap constant

    Returns
    -------
    result_pil : PIL.Image with heatmap overlaid
    """
    # Resize heatmap to match original image
    h, w = np.array(original_pil_img).shape[:2]
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap_uint8, (w, h))

    # Apply colour map
    colored_heatmap = cv2.applyColorMap(heatmap_resized, colormap)   # BGR
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    original_np = np.array(original_pil_img.convert("RGB"))
    blended = cv2.addWeighted(original_np, 1 - alpha, colored_heatmap, alpha, 0)
    return Image.fromarray(blended)


# ─────────────────────────────────────────────
# CONVENIENCE WRAPPER (used in app.py)
# ─────────────────────────────────────────────
def generate_gradcam_overlay(model, pil_image, img_size=(224, 224), class_idx=None):
    """
    Full pipeline: PIL image → Grad-CAM overlay PIL image.

    Parameters
    ----------
    model     : loaded Keras model
    pil_image : PIL.Image (the original uploaded image)
    img_size  : (H, W) — must match training input size
    class_idx : class to highlight (None → predicted class)

    Returns
    -------
    overlay   : PIL.Image with heatmap
    heatmap   : raw heatmap numpy array
    class_idx : class that was visualised
    """
    # Pre-process
    resized = pil_image.resize(img_size).convert("RGB")
    img_array = np.expand_dims(np.array(resized) / 255.0, axis=0)   # (1, H, W, 3)

    # Compute Grad-CAM
    heatmap, class_idx = compute_gradcam(model, img_array, class_idx=class_idx)

    # Overlay on the *original* (un-resized) image for best visual quality
    overlay = overlay_heatmap(pil_image.convert("RGB"), heatmap)
    return overlay, heatmap, class_idx
