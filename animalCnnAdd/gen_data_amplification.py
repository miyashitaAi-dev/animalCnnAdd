from PIL import Image
import os, glob
import numpy as np
from sklearn import model_selection


classes = ["monkey","crow","cat"]
num_classes = len(classes)
image_size = 50
num_testdata = 100

#画像の読み込み

X_train = []
X_test = []
Y_train = []
Y_test = []

for index, classlabel in enumerate(classes):
    photos_dir = "./" + classlabel
    files =  glob.glob(photos_dir + "/*.jpg")
    for i, file in enumerate(files):
        if i >= 200: break
        image = Image.open(file)
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        data = np.asarray(image)
        # index = np.asarray(image)
        #X.append(data)
        #Y.append(index)

        if i < num_testdata:
            X_test.append(data)
            Y_test.append(index)
        else:
            #X_train.append(data)
            #Y_train.append(index)
            for angle in range(-20, 21, 5):
                #回転
                img_r = image.rotate(angle)
                data = np.asarray(img_r)
                X_train.append(data)
                Y_train.append(index)
                
                #反転
                img_trans = image.transpose(Image.FLIP_LEFT_RIGHT)
                data = np.array(img_trans)
                X_train.append(data)
                Y_train.append(index)
                
                #上下反転
                img_top_trans = image.transpose(Image.FLIP_TOP_BOTTOM)
                data = np.array(img_top_trans)
                X_train.append(data)
                Y_train.append(index)

# TensorFlow用にデータ型に入れなおす
#X = np.array(X, dtype=object)
#Y = np.array(Y, dtype=object)
X_train = np.array(X_train, dtype=object)
X_test = np.array(X_test, dtype=object)
Y_train = np.array(Y_train, dtype=object)
Y_test = np.array(Y_test, dtype=object) 

print(X_train.ndim + X_test.ndim)
print(Y_train.ndim + Y_test.ndim)
print(X_train.shape + X_test.shape)
print(Y_train.shape + Y_test.shape)
#X_train, X_test, y_train, y_test = model_selection.train_test_split(X, Y, test_size=0.3,random_state=0)
#辞書型へ変換
dataset = {
    "X_train": X_train,
    "X_test": X_test,
    "Y_train": Y_train,
    "Y_test": Y_test
}
# xy = (X_train, X_test, y_train, y_test)
xy = (dataset)
np.save("./animal_aug.npy", xy)
