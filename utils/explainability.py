"""Genuine Grad-CAM and CNN intermediate feature map extraction."""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def get_conv_layer_names(model: Any) -> List[str]:
    """Return names of all Conv2D layers in the model."""
    return [
        layer.name
        for layer in model.layers
        if layer.__class__.__name__ == "Conv2D"
    ]


def compute_gradcam(
    model: Any,
    img_tensor: np.ndarray,
    class_idx: Optional[int] = None,
    layer_name: str = "conv2d_3",
) -> Tuple[np.ndarray, np.ndarray, int, str]:
    """Compute genuine Grad-CAM heatmap and overlay for a (1, 28, 28, 1) input.

    Returns (heatmap_28x28_float, overlay_rgb_uint8, target_class_idx, layer_name).
    """
    import tensorflow as tf

    conv_layers = get_conv_layer_names(model)
    if layer_name not in conv_layers:
        layer_name = conv_layers[-1]

    tensor_tf = tf.cast(img_tensor, tf.float32)
    with tf.GradientTape() as tape:
        x = tensor_tf
        conv_outputs = None
        for layer in model.layers:
            x = layer(x, training=False)
            if layer.name == layer_name:
                conv_outputs = x
                tape.watch(conv_outputs)
        predictions = x
        if class_idx is None:
            class_idx = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    heatmap_np = cv2.resize(heatmap.numpy(), (28, 28), interpolation=cv2.INTER_LINEAR)

    # Create RGB heatmap overlay
    heatmap_uint8 = np.uint8(255 * heatmap_np)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    base_gray = np.uint8(np.clip(img_tensor[0, :, :, 0] * 255, 0, 255))
    base_rgb = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base_rgb, 0.55, heatmap_color, 0.45, 0)

    return heatmap_np, overlay, int(class_idx), layer_name


def extract_feature_maps(
    model: Any,
    img_tensor: np.ndarray,
    layer_name: str,
    max_filters: int = 16,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Extract intermediate activation maps from a Conv2D layer."""
    import tensorflow as tf

    target_layer = model.get_layer(layer_name)
    x = tf.cast(img_tensor, tf.float32)
    for layer in model.layers:
        x = layer(x, training=False)
        if layer.name == layer_name:
            break
    activations = x.numpy()[0]

    num_filters = activations.shape[-1]
    shown = min(max_filters, num_filters)
    maps = []
    for i in range(shown):
        fmap = activations[:, :, i]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin > 1e-6:
            fmap_norm = ((fmap - fmin) / (fmax - fmin) * 255).astype(np.uint8)
        else:
            fmap_norm = np.zeros_like(fmap, dtype=np.uint8)
        maps.append(fmap_norm)

    meta = {
        "layer_name": layer_name,
        "output_shape": str(activations.shape),
        "total_filters": int(num_filters),
        "displayed_filters": int(shown),
        "parameters": int(target_layer.count_params()),
    }
    return maps, meta
