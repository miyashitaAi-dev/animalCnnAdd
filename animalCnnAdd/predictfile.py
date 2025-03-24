import os
import secrets
from flask import Flask, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename

import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from PIL import Image

#Flaskの起動　確認環境：Python(3.8.20).Flask(3.0.3),keras(2.13.1),numpy(1.23.5),pillow(10.4.0),Werkzeug(3.0.3),tensorflow(2.13.0)
#set FASK_APP=predictfile.py
#$env:FLASK_APP = "predictfile.py"
#python -m flask run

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
            #return "label: " + classes[predicted] + ", probability:"+ str(percentage) + " %"
            #return redirect(url_for('uploaded_file', filename=filename))
    # メインページのHTML（結果表示を含む）
    return f'''
    <!doctype html>
    <html>
    <meta charset="UTF-8">
    <head>
        <title>ファイルをアップロードして判定</title>
        <style>
            body {{
                font-family: Verdana, "ＭＳ Ｐゴシック", sans-serif;
                margin: 2rem;
                text-align: center;
            }}
            .upload-form {{
                background: #f8f9fa;
                padding: 2rem;
                border-radius: 8px;
                margin: 2rem auto;
                max-width: 600px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .result {{
                background: #e9ecef;
                padding: 1rem;
                border-radius: 8px;
                margin: 2rem auto;
                max-width: 600px;
            }}
            input[type="submit"] {{
                background: #4CAF50;
                color: white;
                padding: 0.8rem 2rem;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                font-size: 1rem;
            }}
            input[type="submit"]:hover {{
                background: #45a049;
            }}
        </style>
    </head>
    <body>
        <div class="upload-form">
            <h1>ファイルをアップロードして判定</h1>
            <form method="post" enctype="multipart/form-data">
                <p><input type="file" name="file">
                <input type="submit" value="判定する">
            </form>
        </div>
        {result_html}
    </body>
    </html>
    '''
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


