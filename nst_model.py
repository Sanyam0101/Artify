"""
Neural Style Transfer Engine
Uses VGG19 pretrained on ImageNet to extract content and style features.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import vgg19
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import time
import os


# ─── Layer Configuration ────────────────────────────────────────────────────

CONTENT_LAYERS = ['block5_conv2']

STYLE_LAYERS = [
    'block1_conv1',
    'block2_conv1',
    'block3_conv1',
    'block4_conv1',
    'block5_conv1',
]

NUM_CONTENT_LAYERS = len(CONTENT_LAYERS)
NUM_STYLE_LAYERS   = len(STYLE_LAYERS)


# ─── Image Utilities ─────────────────────────────────────────────────────────

def load_and_process_image(path_or_pil, max_dim=512):
    """Load an image, resize to max_dim on the longest side, and VGG-preprocess."""
    if isinstance(path_or_pil, str):
        img = Image.open(path_or_pil).convert('RGB')
    else:
        img = path_or_pil.convert('RGB')

    w, h = img.size
    scale = max_dim / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    arr = img_to_array(img)                    # (H, W, 3)  float32
    arr = np.expand_dims(arr, axis=0)          # (1, H, W, 3)
    arr = vgg19.preprocess_input(arr)          # BGR, mean-subtracted
    return tf.constant(arr, dtype=tf.float32)


def deprocess_image(processed_tensor):
    """Reverse VGG preprocessing and return a uint8 PIL Image."""
    arr = processed_tensor.numpy().copy()
    if arr.ndim == 4:
        arr = arr[0]

    # Reverse mean subtraction (BGR)
    arr[:, :, 0] += 103.939
    arr[:, :, 1] += 116.779
    arr[:, :, 2] += 123.68

    arr = arr[:, :, ::-1]           # BGR → RGB
    arr = np.clip(arr, 0, 255).astype('uint8')
    return Image.fromarray(arr)


# ─── VGG Feature Extractor ───────────────────────────────────────────────────

def build_vgg_model(layer_names):
    """Return a Keras Model that outputs activations for the requested layers."""
    vgg = vgg19.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in layer_names]
    return tf.keras.Model(inputs=vgg.input, outputs=outputs)


class StyleContentModel(tf.keras.models.Model):
    """Wraps VGG19 to return style + content feature maps."""

    def __init__(self, style_layers, content_layers):
        super().__init__()
        self.vgg = build_vgg_model(style_layers + content_layers)
        self.style_layers   = style_layers
        self.content_layers = content_layers
        self.num_style      = len(style_layers)
        self.vgg.trainable  = False

    def call(self, inputs):
        # inputs expected in [0, 255]
        preprocessed = vgg19.preprocess_input(inputs * 255.0)
        outputs = self.vgg(preprocessed)
        style_outputs   = outputs[:self.num_style]
        content_outputs = outputs[self.num_style:]

        style_dict   = {name: gram_matrix(out)
                        for name, out in zip(self.style_layers, style_outputs)}
        content_dict = {name: out
                        for name, out in zip(self.content_layers, content_outputs)}
        return {'style': style_dict, 'content': content_dict}


# ─── Loss Functions ──────────────────────────────────────────────────────────

def gram_matrix(tensor):
    """Compute Gram matrix (style representation)."""
    result = tf.linalg.einsum('bijc,bijd->bcd', tensor, tensor)
    shape  = tf.shape(tensor)
    n      = tf.cast(shape[1] * shape[2], tf.float32)
    return result / n


def style_content_loss(outputs, style_targets, content_targets,
                       style_weight, content_weight):
    style_outputs   = outputs['style']
    content_outputs = outputs['content']

    style_loss = tf.add_n([
        tf.reduce_mean((style_outputs[name] - style_targets[name]) ** 2)
        for name in style_outputs
    ]) / NUM_STYLE_LAYERS

    content_loss = tf.add_n([
        tf.reduce_mean((content_outputs[name] - content_targets[name]) ** 2)
        for name in content_outputs
    ]) / NUM_CONTENT_LAYERS

    return style_weight * style_loss + content_weight * content_loss


def total_variation_loss(image):
    """Encourage spatial smoothness."""
    return tf.image.total_variation(image)


# ─── Pixel Clipping ──────────────────────────────────────────────────────────

def clip_0_1(image):
    return tf.clip_by_value(image, 0.0, 1.0)


# ─── Main Transfer Function ──────────────────────────────────────────────────

def run_style_transfer(
    content_pil: Image.Image,
    style_pil:   Image.Image,
    *,
    max_dim:         int   = 512,
    epochs:          int   = 10,
    steps_per_epoch: int   = 100,
    style_weight:    float = 1e-2,
    content_weight:  float = 1e4,
    total_variation_weight: float = 30.0,
    learning_rate:   float = 0.02,
    progress_cb=None,          # optional callable(epoch, total, loss)
):
    """
    Run Neural Style Transfer.

    Returns
    -------
    PIL.Image  – stylized result
    list[float] – loss history (one value per epoch)
    """

    # ── Load images ──────────────────────────────────────────────
    content_image = load_and_process_image(content_pil, max_dim)
    style_image   = load_and_process_image(style_pil,   max_dim)

    # Normalise to [0,1] for the StyleContentModel path
    def to_01(t):
        t = t.numpy().copy()
        t[:, :, :, 0] += 103.939
        t[:, :, :, 1] += 116.779
        t[:, :, :, 2] += 123.68
        t = t[:, :, :, ::-1]
        return tf.constant(t / 255.0, dtype=tf.float32)

    content_01 = to_01(content_image)
    style_01   = to_01(style_image)

    # ── Build model & targets ─────────────────────────────────────
    extractor = StyleContentModel(STYLE_LAYERS, CONTENT_LAYERS)

    style_targets   = extractor(style_01)['style']
    content_targets = extractor(content_01)['content']

    # ── Optimisable variable (start from content image) ───────────
    image = tf.Variable(content_01)

    opt = tf.keras.optimizers.Adam(
        learning_rate=learning_rate, beta_1=0.99, epsilon=1e-1)

    @tf.function
    def train_step(img):
        with tf.GradientTape() as tape:
            outputs = extractor(img)
            loss    = style_content_loss(
                outputs, style_targets, content_targets,
                style_weight, content_weight)
            loss   += total_variation_weight * total_variation_loss(img)
        grads = tape.gradient(loss, img)
        opt.apply_gradients([(grads, img)])
        img.assign(clip_0_1(img))
        return loss

    # ── Training loop ─────────────────────────────────────────────
    loss_history = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        for step in range(steps_per_epoch):
            loss_val  = train_step(image)
            epoch_loss = float(loss_val)

        loss_history.append(epoch_loss)
        if progress_cb:
            progress_cb(epoch + 1, epochs, epoch_loss)

    # ── Decode result ─────────────────────────────────────────────
    result_arr = (image.numpy()[0] * 255).astype('uint8')
    result_pil = Image.fromarray(result_arr)

    return result_pil, loss_history
