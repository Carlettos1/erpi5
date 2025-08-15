#!/usr/bin/env python3
import argparse, os, time
from common.timers import timer

# Intenta importar TensorFlow
try:
    import tensorflow as tf
except Exception as e:
    print("[WARN] TensorFlow no disponible:", e)
    tf = None

def get_data(use_synthetic=False):
    if tf is None:
        use_synthetic = True
    if not use_synthetic:
        try:
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train = x_train[..., None] / 255.0
            x_test = x_test[..., None] / 255.0
            return (x_train, y_train), (x_test, y_test)
        except Exception as e:
            print("[WARN] No se pudo descargar MNIST, usaré datos sintéticos:", e)
    # Sintético: 10 clases, imágenes 28x28 ruido
    import numpy as np
    x_train = np.random.rand(20000, 28, 28, 1).astype("float32")
    y_train = np.random.randint(0, 10, size=(20000,)).astype("int32")
    x_test = np.random.rand(2000, 28, 28, 1).astype("float32")
    y_test = np.random.randint(0, 10, size=(2000,)).astype("int32")
    return (x_train, y_train), (x_test, y_test)

def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(16, 3, activation='relu', input_shape=(28,28,1)),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def run_train(epochs=3, batch=256, use_synthetic=False, num_parallel_calls=4):
    (x_train, y_train), (x_test, y_test) = get_data(use_synthetic=use_synthetic)
    autotune = tf.data.AUTOTUNE if tf is not None else None
    if tf is None:
        print("[ERROR] TensorFlow no disponible — no se puede entrenar.")
        return

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10000)
    train_ds = train_ds.batch(batch).prefetch(autotune).with_options(
        tf.data.Options())

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch).prefetch(autotune)

    model = build_model()
    with timer(f"tf_cnn_train epochs={epochs} batch={batch}"):
        model.fit(train_ds, epochs=epochs, validation_data=test_ds, verbose=2)

    eval_res = model.evaluate(test_ds, verbose=0)
    print(f"[RESULT] test_loss={eval_res[0]:.4f} test_acc={eval_res[1]:.4f}")

def main():
    ap = argparse.ArgumentParser(description="CNN imágenes (MNIST o sintético) — benchmark")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--synthetic", action="store_true", help="usa datos sintéticos")
    args = ap.parse_args()
    run_train(epochs=args.epochs, batch=args.batch, use_synthetic=args.synthetic)

if __name__ == "__main__":
    main()