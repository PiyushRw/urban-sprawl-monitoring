import numpy as np


def forecast_risk_from_trend(masks: np.ndarray, horizon_steps: int = 2) -> np.ndarray:
    """Estimate future urbanization risk from recent expansion frequency.

    This baseline can be replaced by LSTM, Temporal CNN, ConvLSTM, or transformer
    temporal forecasting once training data is available.
    """
    if masks.shape[0] < 2:
        return masks[-1].astype(float)

    recent_growth = np.logical_and(~masks[:-1], masks[1:]).mean(axis=0)
    current_urban = masks[-1].astype(float)
    risk = np.clip(current_urban + recent_growth * horizon_steps, 0, 1)
    return risk


def high_risk_zones(risk_map: np.ndarray, threshold: float = 0.55) -> np.ndarray:
    return risk_map >= threshold

