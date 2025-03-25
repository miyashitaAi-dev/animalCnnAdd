TF_ENABLE_AUTO_MIXED_PRECISION=1
import tensorflow as tf

# 元のモデルを読み込み
model = tf.keras.models.load_model('animal_cnn_aug.h5')

# 量子化の設定
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

# モデルを変換
tflite_model = converter.convert()

# 新しいモデルを保存
with open('animal_cnn_aug_quantized.tflite', 'wb') as f:
    f.write(tflite_model)