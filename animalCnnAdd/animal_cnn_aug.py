import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = 'True'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 使用するGPUを指定

# 畳み込みCNN用トレーニング実行コード
import numpy as np
import tensorflow as tf
from tensorflow import keras

# GPUの設定と確認
print("TensorFlow version:", tf.__version__)
print("使用可能なGPU:", tf.config.list_physical_devices('GPU'))
print("CUDAがビルドされているか:", tf.test.is_built_with_cuda())

# GPUの設定
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    for device in physical_devices:
        tf.config.experimental.set_memory_growth(device, True)
        print(f"  {device.device_type}: {device.name}")
    print('GPUが利用可能です')
else:
    print('GPUが見つかりません。CPUで実行します')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Activation, Dropout, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# from keras.utils import np_utils
from tensorflow.python.keras.utils import np_utils

#TensorFlowがNumPy 1.xで構築されているのに対し、システムにインストールされているNumPyのバージョンが2.2.3であるため、問題が発生
#コマンドを実行してNumPyをダウングレード
#pip uninstall numpy
#pip install "numpy<2.0"

#TensorFlowを再インストール
#pip uninstall tensorflow
#pip install tensorflow
#vscode、anacondaも管理者で実行すること

#from tensorflow.keras.utils import to_categorical as np_utils_to_categorical

classes = ["monkey", "cat", "crow"]
num_classes = len(classes)
image_size = 50

# メインの関数を定義する
# データの正規化：最大値で割ることで、RGBの各値が0~1の中に収まるようになる
def main():
    try:
        data = np.load("./animal_aug.npy", allow_pickle=True).item()
        X_train = data["X_train"]
        X_test = data['X_test']
        Y_train = data['Y_train']
        Y_test = data['Y_test']
        #X_train, X_test, Y_train, Y_test = np.load("./animal.npy",allow_pickle=True)
    except Exception as e:
        print(f"データの読み込みに失敗しました: {e}")
        return
    # データの正規化
    X_train = X_train.astype("float") / 256
    X_test = X_test.astype("float") / 256

    # one-hot-vector(正解1不正解は0)に変換
    Y_train = to_categorical(Y_train, num_classes)
    Y_test = to_categorical(Y_test, num_classes)

    # モデルのトレーニング
    model = model_train(X_train, Y_train)
    
    # 辞書型にして保存
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'Y_train': Y_train,
        'Y_test': Y_test,
    }
    np.save('./animal_data_aug.npy', data)
    
    # モデルの評価
    model_eval(model, X_test, Y_test)

# main関数
def model_train(X, y):
    model = Sequential()
    # 1層目 pedding='same'でゼロパディングを行い、入力画像と出力画像のサイズを同じにする
    model.add(Conv2D(32, (3,3), padding='same', input_shape=X.shape[1:]))
    # 正1は通す、負は通さない
    model.add(Activation('relu'))
    model.add(Conv2D(32,(3,3)))
    model.add(Activation('relu'))
    # MaxPooling2Dで2x2の領域で最大値を取り出す
    model.add(MaxPooling2D(pool_size=(2, 2)))
    #25%密度を落とす
    model.add(Dropout(0.25))
    # 2層目
    model.add(Conv2D(64,(3,3),padding='same'))
    model.add(Activation('relu'))
    model.add(Conv2D(64,(3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    #画像の数を調整
    model.add(Dense(num_classes))
    # 最後の出力層はsoftmax関数を使って確率に変換
    model.add(Activation('softmax'))
    
    #Keras 3の互換性エラーの解決方法
    # kerasはtensorflowに統合されているため decay=学習率の減衰率
    #opt = tf.keras.optimizers.RMSprop(lr=0.0001, decay=1e-6) 
    #TensorFlow 2.xでの、optimizerの設定方法
    #opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.0001)
    # 新しい書き方
    opt = tf.keras.optimizers.RMSprop(learning_rate=0.0001)
    #categorical_crossentropy 多クラスの分類、正解と推定値の誤差を計算
    model.compile(loss='categorical_crossentropy',
                optimizer=opt,
                metrics=['accuracy'])

    #tensorbordコールバックの定義。histogram_freqは書き込み頻度。
    #少ないほど細かくなるが、重くなる
    # GPUメモリ使用状況のログ
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir='./logs',
        histogram_freq=1,
        profile_batch='500,520'
    )
    # fitメソッドで学習を行う　batch_size=枚数 epochs=トレーニング回数
    model.fit(X, y, batch_size=32, epochs=40,callbacks=[tensorboard_callback])

    # モデルの保存
    model.save('./animal_cnn_aug.h5')

    return model

    # モデルの評価
def model_eval(model, x, y):
    # verbose=1で進捗状況を表示
    scores = model.evaluate(x, y, verbose=1)
    #損失関数
    print('Test Loss: ', scores[0])
    #精度、正解率
    print('Test Accuracy:', scores[1])

if __name__ == "__main__":
    main()

#精度向上について
#1.データを増やす（画像の回転,反転,純粋な増加などで）
#2.ハイパーパラメータとアルゴリズムの見直し
#3.モデルの見直し（何層も増やしたりセル数を増量する）

#過学習しないようlossを0.01(1%)くらいに抑える、それ以下は汎化能力が落ちる。
#※汎化について
#学習させすぎてその画像に特化されてしまうため別の画像を読ませると間違えてしまう
#イメージとしては生物の輪郭や特定のパーツ配置で判定させるくらいが丁度よい？
#それ以上は同じ生物であっても色が違う微妙に位置が違うで判定してしまい間違えてしまう様なイメージ