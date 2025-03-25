import os
from dotenv import load_dotenv

import secrets
from flask import Flask, request, redirect, url_for, flash, send_from_directory, render_template
from werkzeug.utils import secure_filename

import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from PIL import Image

model = None

def load_model_once():
    global model
    if model is None:
        interpreter = tf.lite.Interpreter(model_path='./animal_cnn_aug_quantized.tflite')
        interpreter.allocate_tensors()
        model = interpreter
    return model

classes = ["monkey", "cat", "crow"]
num_classes = len(classes)
image_size = 50

UPLOAD_FOLDER = './uploads'
ALLOWED_EXTENSIONS = set(['png', 'jpg', 'gif'])

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

load_dotenv()

app.secret_key = os.environ.get('SECRET_KEY', secrets.token_hex(32))

# デバッグモードの設定
app.config['DEBUG'] = False

# ファイルアップロードの制限
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

# モデル予測部分を修正
def predict_with_tflite(image_data):
    interpreter = load_model_once()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 入力データの形状を調整
    input_shape = input_details[0]['shape']
    interpreter.set_tensor(input_details[0]['index'], image_data.reshape(input_shape))
    
    # 推論実行
    interpreter.invoke()
    
    # 結果取得
    return interpreter.get_tensor(output_details[0]['index'])[0]

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    result_html = ''
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('ファイルがありません')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('ファイルがありません')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

                # 画像の前処理
                image = Image.open(filepath)
                image = image.convert('RGB')
                image = image.resize((image_size, image_size))
                data = np.asarray(image) / 255.0
                X = np.array([data], dtype=np.float32)

                # TFLiteモデルで予測
                result = predict_with_tflite(X)
                predicted = np.argmax(result)
                percentage = int(result[predicted] * 100)

                result_html = f'''
                    <div class="result">
                        <h2>判定結果</h2>
                        <p>判定: {classes[predicted]}</p>
                        <p>確率: {percentage}%</p>
                    </div>
                '''
            except Exception as e:
                flash('エラーが発生しました')
                print(e)
                return redirect(request.url)
    
    # GETリクエストの場合もここでレスポンスを返す
    return render_template('index.html', result_html=result_html)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
    
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# エラーハンドリング
@app.errorhandler(500)
def internal_error(error):
    return render_template('index.html', result_html='<div class="error">サーバーエラーが発生しました</div>'), 500

@app.errorhandler(404)
def not_found_error(error):
    return render_template('index.html', result_html='<div class="error">ページが見つかりません</div>'), 404


def predict_with_tflite(image_data):
    try:
        interpreter = load_model_once()
        if interpreter is None:
            raise ValueError("モデルの読み込みに失敗しました")
            
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        interpreter.set_tensor(input_details[0]['index'], image_data)
        interpreter.invoke()
        
        return interpreter.get_tensor(output_details[0]['index'])[0]
    except Exception as e:
        print(f"予測エラー: {str(e)}")
        raise