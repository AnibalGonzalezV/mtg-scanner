"""Generates contract-exact INT8 LiteRT (.tflite) smoke models for Phase 4 physical Android testing.

Matches:
  - docs/architecture/detector-contract.md:
      input:  [1, 512, 512, 3] NHWC RGB [0, 1]
      output: obj_scores [1, 5376, 1] + box_quads [1, 5376, 12]
  - docs/architecture/embedder-contract.md:
      input:  [1, 224, 160, 3] NHWC RGB [0, 1] (ImageNet mean/std baked in-graph)
      output: embedding [1, 128] L2-normalized

Once Colab/Kaggle training finishes, replace these two files on-device with zero C++ changes.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf


def build_and_export_detector(out_path: Path) -> None:
    inp = tf.keras.Input(shape=(512, 512, 3), batch_size=1, name="images")
    # Compact multi-scale convnet matching real YOLOX-Quad stride layout (8, 16, 32 -> 4096+1024+256=5376)
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inp)  # 256
    x = tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu")(x)    # 128
    p3 = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)   # 64 (4096)
    p4 = tf.keras.layers.Conv2D(48, 3, strides=2, padding="same", activation="relu")(p3)  # 32 (1024)
    p5 = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(p4)  # 16 (256)

    objs = []
    bqs = []
    for feat, n in [(p3, 4096), (p4, 1024), (p5, 256)]:
        o = tf.keras.layers.Conv2D(1, 1, padding="same", activation="sigmoid")(feat)
        o = tf.keras.layers.Reshape((n, 1))(o)
        bq = tf.keras.layers.Conv2D(12, 1, padding="same")(feat)
        bq = tf.keras.layers.Reshape((n, 12))(bq)
        objs.append(o)
        bqs.append(bq)

    obj_scores = tf.keras.layers.Concatenate(axis=1, name="obj_scores")(objs)
    box_quads = tf.keras.layers.Concatenate(axis=1, name="box_quads")(bqs)
    model = tf.keras.Model(inputs=inp, outputs=[obj_scores, box_quads])

    def rep_ds():
        rng = np.random.default_rng(0)
        for _ in range(12):
            yield [rng.uniform(0.0, 1.0, size=(1, 512, 512, 3)).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_ds
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    print(f"[smoke_tflite] detector -> {out_path} ({len(tflite_bytes)/(1024*1024):.2f} MB)")


def build_and_export_embedder(out_path: Path) -> None:
    inp = tf.keras.Input(shape=(224, 160, 3), batch_size=1, name="card_images")
    # Baked-in ImageNet normalization
    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    x = tf.keras.layers.Lambda(lambda t: (t - mean) / std, name="in_graph_norm")(inp)
    x = tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.SeparableConv2D(48, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.SeparableConv2D(96, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.SeparableConv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, use_bias=False)(x)
    out = tf.keras.layers.Lambda(
        lambda t: tf.math.l2_normalize(t, axis=-1, epsilon=1e-12), name="embedding"
    )(x)
    model = tf.keras.Model(inputs=inp, outputs=out)

    def rep_ds():
        rng = np.random.default_rng(1)
        for _ in range(16):
            yield [rng.uniform(0.0, 1.0, size=(1, 224, 160, 3)).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_ds
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    print(f"[smoke_tflite] embedder -> {out_path} ({len(tflite_bytes)/(1024*1024):.2f} MB)")


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    build_and_export_detector(out_dir / "detector_yolox_quad_int8.tflite")
    build_and_export_embedder(out_dir / "embedder_mobilenetv3_int8.tflite")


if __name__ == "__main__":
    main()
