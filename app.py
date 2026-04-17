from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("points_prediction_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/result', methods=['POST'])
def result():
    try:
        # Get form values (MATCH DATASET COLUMNS)
        height = float(request.form['Height_cm'])
        rebounds = float(request.form['Rebounds'])
        assists = float(request.form['Assists'])
        steals = float(request.form['Steals'])
        blocks = float(request.form['Blocks'])
        seasons = float(request.form['Seasons'])

        # Create input array (same order as training)
        features = np.array([[height, rebounds, assists, steals, blocks, seasons]])

        # Prediction
        prediction = model.predict(features)[0]

        return render_template('predict.html', result=round(prediction, 2))

    except Exception as e:
        return render_template('predict.html', result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)