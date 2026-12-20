"""Các chỉ số hồi quy (tính trên thang gốc của y)."""
import numpy as np


def regression_metrics(y, yhat):
    y, yhat = np.asarray(y).ravel(), np.asarray(yhat).ravel()
    e = yhat - y
    mse = float(np.mean(e**2))
    ss_tot = float(np.sum((y - y.mean())**2))
    return dict(mse=mse, mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(mse)),
                r2=float(1 - np.sum(e**2) / ss_tot))
