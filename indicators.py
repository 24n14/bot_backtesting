import talib

def calculate_ema(data, period=14):
    """Расчет экспоненциальной скользящей средней (EMA)."""
    return talib.EMA(data, timeperiod=period)

def calculate_ma(data, period=14):
    """Расчет простой скользящей средней (SMA)."""
    return talib.SMA(data, timeperiod=period)

def calculate_macd(data, slow=26, fast=12, signal=9):
    """
    Расчет MACD.
    Возвращает MACD линию, сигнальную линию и гистограмму.
    """
    macd_line, signal_line, histogram = talib.MACD(data, fastperiod=fast, slowperiod=slow, signalperiod=signal)
    return macd_line, signal_line, histogram

def calculate_stochastic(high, low, close, k_period=14, d_period=3):
    """
    Расчет Stochastic Oscillator.
    Возвращает %K и %D линии.
    """
    # TA-Lib требует fastk_period, slowk_period, slowd_period
    # Обычно slowk_period = d_period, slowd_period = d_period
    stoch_k, stoch_d = talib.STOCH(high, low, close,
                                    fastk_period=k_period,
                                    slowk_period=d_period,
                                    slowk_matype=0,
                                    slowd_period=d_period,
                                    slowd_matype=0)
    return stoch_k, stoch_d