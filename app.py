from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model (make sure file is in same folder)
model = joblib.load("total_points_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/result', methods=['POST'])
def result():
    try:
        # Get form values
        field_goal = float(request.form['Field_Goal_Percent'])
        three_point = float(request.form['Three_Point_Percent'])
        free_throw = float(request.form['Free_Throw_Percent'])
        assists = float(request.form['Assists'])
        rebounds = float(request.form['Rebounds'])
        steals = float(request.form['Steals'])
        blocks = float(request.form['Blocks'])

        # Create input array
        features = np.array([[field_goal, three_point, free_throw,
                              assists, rebounds, steals, blocks]])

        # Prediction
        prediction = model.predict(features)[0]

        return render_template('predict.html', result=round(prediction, 2))

    except Exception as e:
        return render_template('predict.html', result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)