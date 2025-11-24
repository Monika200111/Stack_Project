from flask import Flask, jsonify, request
from flask_cors import CORS
from model import load_and_predict

app = Flask(__name__)
CORS(app)

@app.route('/predict', methods=['GET'])
def predict():
    stock = request.args.get('stock', 'AMZN')  # default to AMZN
    result = load_and_predict(stock)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
