import numpy as np
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error
from preprocessing import denormalize_y 

def train_svr(
    X_train, y_train, X_test, y_test,
    C=1.0, epsilon=0.1, gamma=0.1,
    scaler_y=None
):
    # Training SVR dengan RBF kernel
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)

    # Model SVR
    model = SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma, max_iter=1000)
    model.fit(X_train, y_train)
    pred_scaled = model.predict(X_test)

    # Evaluasi di skala normalisasi
    rmse_scaled = np.sqrt(mean_squared_error(y_test, pred_scaled))
    mae_scaled = mean_absolute_error(y_test, pred_scaled)
    mape_scaled = np.mean(
        np.abs((y_test - pred_scaled) / np.where(y_test == 0, 1e-8, y_test))
    ) * 100

    metrics_scaled = {
        "RMSE": rmse_scaled,
        "MAE": mae_scaled,
        "MAPE": mape_scaled
    }

    # Evaluasi di skala asli (denormalisasi)
    metrics_real = None
    if scaler_y is not None:
        y_test_real = denormalize_y(y_test.reshape(-1, 1), scaler_y).flatten()
        pred_real = denormalize_y(pred_scaled.reshape(-1, 1), scaler_y).flatten()

        rmse_real = np.sqrt(mean_squared_error(y_test_real, pred_real))
        mae_real = mean_absolute_error(y_test_real, pred_real)
        mape_real = np.mean(np.abs((y_test_real - pred_real) / np.where(y_test_real == 0, 1e-8, y_test_real))) * 100

        metrics_real = {
            "RMSE": rmse_real,
            "MAE": mae_real,
            "MAPE": mape_real
        }

    return model, pred_scaled, metrics_scaled, metrics_real, {
        "C": C, "epsilon": epsilon, "gamma": gamma
    }
