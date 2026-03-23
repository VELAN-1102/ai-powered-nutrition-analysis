from unittest import result
from urllib import response

from flask import Flask,render_template,request, jsonify

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


app = Flask(__name__,template_folder="../templates", 
            static_folder='../static')

model = load_model('nutrition.h5')
print("Loaded model from disk")

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/image')
def image1():
    return render_template("image.html")

@app.route('/imageprediction')
def imageprediction():
    return render_template("imageprediction.html")


@app.route('/predict',methods=['POST'])
def launch():
    if request.method=='POST':
        f=request.files['file']
        
        basepath = os.path.dirname(__file__)
        filepath = os.path.join(basepath, f.filename)
        f.save(filepath)
        
        img=image.load_img(filepath,target_size=(64,64))
        img = img.convert("RGB")
        x=image.img_to_array(img)

# normalize image
        x=x/255.0

        x=np.expand_dims(x,axis=0)
        
        predictions = []

        for i in range(5):
         prediction = model.predict(x)
         predictions.append(prediction)

        prediction = np.mean(predictions, axis=0)

        sorted_pred = np.sort(prediction[0])

        confidence = sorted_pred[-1]
        second_best = sorted_pred[-2]
        pred = np.argmax(prediction, axis=1)

        index=['APPLES','BANANA','ORANGE','PINEAPPLE','WATERMELON']

        if confidence < 0.90 or (confidence - second_best) < 0.20:
          result = "UNKNOWN FRUIT"
          apiResult = []
        else:
          result = str(index[pred[0]])
          apiResult = nutrition(result)
          
        
        final_result = {
                "result" : result, 
                "apiResult" : apiResult
            }
        print(final_result)
        return final_result
    
def nutrition(food):

    data = {
        "APPLES":{
            "calories":52,
            "carbohydrates_total_g":14,
            "fat_total_g":0.2,
            "fiber_g":2.4,
            "sugar_g":10,
            "potassium_mg":107,
            "sodium_mg":1
        },

        "BANANA":{
            "calories":89,
            "carbohydrates_total_g":23,
            "fat_total_g":0.3,
            "fiber_g":2.6,
            "sugar_g":12,
            "potassium_mg":358,
            "sodium_mg":1
        },

        "ORANGE":{
            "calories":47,
            "carbohydrates_total_g":12,
            "fat_total_g":0.1,
            "fiber_g":2.4,
            "sugar_g":9,
            "potassium_mg":181,
            "sodium_mg":0
        },

        "PINEAPPLE":{
            "calories":50,
            "carbohydrates_total_g":13,
            "fat_total_g":0.1,
            "fiber_g":1.4,
            "sugar_g":10,
            "potassium_mg":109,
            "sodium_mg":1
        },

        "WATERMELON":{
            "calories":30,
            "carbohydrates_total_g":8,
            "fat_total_g":0.2,
            "fiber_g":0.4,
            "sugar_g":6,
            "potassium_mg":112,
            "sodium_mg":1
        }
    }

    return [data.get(food)]

if __name__== "__main__":
    app.run(debug=False)
    
        
        
        