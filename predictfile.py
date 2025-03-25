import os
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
        model = load_model('./animal_cnn_aug.h5')
    return model

classes = ["monkey", "cat", "crow"]
num_classes = len(classes)
image_size = 50

UPLOAD_FOLDER = './uploads'
ALLOWED_EXTENSIONS = set(['png', 'jpg', 'gif'])

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# シークレットキーの設定を追加

# app.secret_key = secrets.token_hex(32) # アプリケーションを再起動するたびに
# 新しいシークレットが作成されCookie署名も異なるため、セッションは有効になりません。
app.secret_key = 'your-secret-key-here'  # 実際の運用では上記安全な値に変更


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

model = None

def load_model_once():
    global.model
    if model is None:
        model = load_model('./animal_cnn_aug.h5')
    return model

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    result_html = ''  # 結果表示用の変数を初期化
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
                model = load_model_once()
                filename = secure_filename(file.filename)
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

                model = load_model('./animal_cnn_aug.h5')

                image = Image.open(filepath)
                image = image.convert('RGB')
                image = image.resize((image_size, image_size))
                data = np.asarray(image) / 255.0
                X = []
                X.append(data)
                X = np.array(X)
                result = model.predict([X])[0]
                predicted = result.argmax()
                percentage = int(result[predicted] * 100)

                # 結果表示用HTMLを生成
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
        
            return render_template('index.html', result_html=result_html)

if __name__ == '__main__':
    port = int(os.environ.get("POST", 5000))
    app.run(hos="0.0.0.0", port=port)
    
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


