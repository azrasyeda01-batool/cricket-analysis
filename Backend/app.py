from flask import Flask,request,jsonify
from flask_cors import CORS

from tensorflow.keras.models import load_model

import joblib
import pandas as pd

app=Flask(__name__)

CORS(app)

model=load_model(
"cricket_ann_model.keras"
)

scaler=joblib.load(
"scaler.pkl"
)

encoders=joblib.load(
"encoders.pkl"
)

@app.route(
"/predict",
methods=['POST']
)

def predict():

    data=request.json

    match_condition=encoders[
        "Match_Conditions"
    ].transform([
        data["Match_Conditions"]
    ])[0]

    player=pd.DataFrame([{

        "Player_Runs":
        float(
        data["Player_Runs"]
        ),

        "Wickets":
        float(
        data["Wickets"]
        ),

        "Strike_Rate":
        float(
        data["Strike_Rate"]
        ),

        "Economy":
        float(
        data["Economy"]
        ),

        "Team_Performance":
        float(
        data[
        "Team_Performance"
        ]
        ),

        "Match_Conditions":
        match_condition

    }])

    scaled=scaler.transform(
    player
    )

    pred=model.predict(
    scaled
    )

    return jsonify({

        "Performance_Index":

        float(
        pred[0][0]
        )

    })


app.run(
debug=True
)