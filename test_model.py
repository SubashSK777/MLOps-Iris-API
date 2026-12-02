import joblib
from sklearn.metrics import accuracy_score


def test_model_accuracy():
    model = joblib.load("model.joblib")
    X_test, y_test = joblib.load("test_data.joblib")

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    assert acc >= 0.85, f"Quality Gate Failed: Accuracy {acc:.2f} is below 0.85"


def test_prediction_output_shape():
    model = joblib.load("model.joblib")
    sample_input = [[5.1, 3.5, 1.4, 0.2]]
    pred = model.predict(sample_input)

    assert len(pred) == 1
    assert int(pred[0]) in [0, 1, 2]