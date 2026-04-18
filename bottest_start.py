import pandas as pd
import numpy as np
import requests
import logging
import config
import indicators
from find_obv_divergence import find_obv_divergence  # Импортируем ваш модуль

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler("backtest.log", encoding='utf-8')
    ]
)


def fetch_klines(symbol, interval, limit, category="linear"):
    """Загрузка исторических данных с Bybit API v5."""
    url = "https://api.bybit.com/v5/market/kline"
    params = {
        "category": category,
        "symbol": symbol,
        "interval": interval,
        "limit": limit
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        if data['retCode'] == 0:
            klines = data['result']['list']
            df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
            df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)
            df = df.sort_values('timestamp')
            return df
        else:
            logging.error(f"Ошибка API: {data}")
            return None
    except Exception as e:
        logging.error(f"Ошибка запроса: {e}")
        return None


def get_indicator_signals(row, params, obv_divergence_info=None):
    """Получение сигналов только активных индикаторов."""
    signals = {}

    # EMA
    if params.get('use_ema', True):
        signals['EMA'] = 'LONG' if row['close'] > row['ema'] else 'SHORT'

    # MA
    if params.get('use_ma', True):
        signals['MA'] = 'LONG' if row['close'] > row['ma'] else 'SHORT'

    # MACD
    if params.get('use_macd', True):
        signals['MACD'] = 'LONG' if row['macd'] > row['macd_signal'] else 'SHORT'

    # STOCH
    if params.get('use_stoch', True):
        signals['STOCH'] = 'LONG' if row['stoch_k'] > row['stoch_d'] else 'SHORT'

    # OBV_DIVERGENCE
    if params.get('use_obv_divergence', True) and obv_divergence_info is not None:
        obv_signal = obv_divergence_info.get('signal')
        obv_confidence = obv_divergence_info.get('confidence', 0)
        threshold = params.get('obv_confidence_threshold', 0.6)

        if obv_signal == 'bullish' and obv_confidence >= threshold:
            signals['OBV_DIVERGENCE'] = 'LONG'
        elif obv_signal == 'bearish' and obv_confidence >= threshold:
            signals['OBV_DIVERGENCE'] = 'SHORT'
        else:
            signals['OBV_DIVERGENCE'] = 'NEUTRAL'

    return signals


def generate_consensus_signal(row, params, obv_divergence_info=None):
    """Генерация сигнала на основе активных индикаторов."""
    signals = get_indicator_signals(row, params, obv_divergence_info)

    # Подсчитываем только те индикаторы, которые активны и дали сигнал
    active_indicators = [s for s in signals.values() if s in ('LONG', 'SHORT')]

    long_votes = sum(1 for s in signals.values() if s == 'LONG')
    short_votes = sum(1 for s in signals.values() if s == 'SHORT')

    min_votes = params.get('min_votes', 3)

    if long_votes >= min_votes:
        return 1, signals
    elif short_votes >= min_votes:
        return -1, signals
    else:
        return 0, signals


def format_indicators_string(signals, direction, params):
    """Форматирование строки с индикаторами и параметрами."""
    indicators = []

    if signals.get('EMA') == direction:
        indicators.append(f"EMA({params['ema_period']})")
    if signals.get('MA') == direction:
        indicators.append(f"MA({params['ma_period']})")
    if signals.get('MACD') == direction:
        indicators.append(f"MACD({params['macd_fast']},{params['macd_slow']},{params['macd_signal']})")
    if signals.get('STOCH') == direction:
        indicators.append(f"STOCH({params['stoch_k']},{params['stoch_d']})")
    if signals.get('OBV_DIVERGENCE') == direction:
        indicators.append(f"OBV_DIV")

    return ", ".join(indicators)


def simulate_trades(df_signals, params, tp_percent, sl_percent, position_size_btc, initial_capital):
    """Симуляция сделок с TP/SL."""
    trades = []
    current_position = 0
    entry_price = 0
    entry_signals = None
    capital = initial_capital

    for idx, row in df_signals.iterrows():
        # Проверка TP/SL для открытой позиции
        if current_position != 0:
            exit_price = None

            if current_position == 1:  # LONG
                tp_price = entry_price * (1 + tp_percent / 100)
                sl_price = entry_price * (1 - sl_percent / 100)

                if row['high'] >= tp_price:
                    exit_price = tp_price
                elif row['low'] <= sl_price:
                    exit_price = sl_price

            else:  # SHORT
                tp_price = entry_price * (1 - tp_percent / 100)
                sl_price = entry_price * (1 + sl_percent / 100)

                if row['low'] <= tp_price:
                    exit_price = tp_price
                elif row['high'] >= sl_price:
                    exit_price = sl_price

            if exit_price is not None:
                # Расчет PnL
                if current_position == 1:
                    pnl_pct = (exit_price - entry_price) / entry_price
                else:
                    pnl_pct = (entry_price - exit_price) / entry_price

                # Расчет PnL в USDT с учетом размера позиции в BTC
                position_value_usdt = position_size_btc * entry_price
                pnl_usdt = position_value_usdt * pnl_pct
                capital += pnl_usdt

                trades.append({
                    'direction': 'LONG' if current_position == 1 else 'SHORT',
                    'entry_signals': entry_signals,
                    'pnl_usdt': pnl_usdt
                })

                current_position = 0

        # Открытие новой позиции
        if current_position == 0 and row['signal'] != 0:
            current_position = row['signal']
            entry_price = row['close']
            entry_signals = row['signals']

    # Закрытие последней позиции по рынку
    if current_position != 0:
        exit_price = df_signals.iloc[-1]['close']

        if current_position == 1:
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price

        position_value_usdt = position_size_btc * entry_price
        pnl_usdt = position_value_usdt * pnl_pct
        capital += pnl_usdt

        trades.append({
            'direction': 'LONG' if current_position == 1 else 'SHORT',
            'entry_signals': entry_signals,
            'pnl_usdt': pnl_usdt
        })

    return trades, capital


def calculate_indicators(df, params):
    """Расчет всех индикаторов (базовых)."""
    df['ema'] = indicators.calculate_ema(df['close'], period=params['ema_period'])
    df['ma'] = indicators.calculate_ma(df['close'], period=params['ma_period'])
    df['macd'], df['macd_signal'], _ = indicators.calculate_macd(
        df['close'],
        slow=params['macd_slow'],
        fast=params['macd_fast'],
        signal=params['macd_signal']
    )
    df['stoch_k'], df['stoch_d'] = indicators.calculate_stochastic(
        df['high'], df['low'], df['close'],
        k_period=params['stoch_k'],
        d_period=params['stoch_d']
    )
    return df


def calculate_obv_divergence_for_df(df, lookback=50):
    """
    Рассчитывает OBV дивергенцию для каждой свечи в DataFrame.
    Возвращает DataFrame с колонками 'obv_signal', 'obv_confidence', 'obv_details'
    """
    # Преобразуем в numpy массивы
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    volume = df['volume'].values

    # Инициализируем массивы результатов
    n = len(df)
    obv_signals = [None] * n
    obv_confidences = [0.0] * n
    obv_details_list = [{}] * n

    # Для каждой точки, начиная с lookback, рассчитываем дивергенцию
    for i in range(lookback, n):
        # Берём срез данных до текущей точки
        high_slice = high[:i + 1]
        low_slice = low[:i + 1]
        close_slice = close[:i + 1]
        volume_slice = volume[:i + 1]

        # Вызываем вашу функцию
        signal, confidence, details = find_obv_divergence(
            high_slice, low_slice, close_slice, volume_slice, lookback=lookback
        )

        obv_signals[i] = signal
        obv_confidences[i] = confidence
        obv_details_list[i] = details

    df['obv_signal'] = obv_signals
    df['obv_confidence'] = obv_confidences
    df['obv_details'] = obv_details_list

    return df


def backtest_strategy(df, params, tp_percent, sl_percent, position_size_btc, initial_capital):
    """Проведение бэктестинга с учётом OBV дивергенции."""
    # Расчет базовых индикаторов
    df = calculate_indicators(df, params)

    if params.get('use_obv_divergence', True):
        lookback = params.get('obv_lookback', 50)
        df = calculate_obv_divergence_for_df(df, lookback=lookback)

        # Диагностика: сколько сигналов нашлось?
        signals_count = df['obv_signal'].notna().sum()
        logging.info(f"OBV: найдено {signals_count} сигналов дивергенции")

    '''
    # Расчет OBV дивергенции (если включена в параметрах)
    if params.get('use_obv_divergence', True):
        lookback = params.get('obv_lookback', 50)
        df = calculate_obv_divergence_for_df(df, lookback=lookback)
    '''
    # Удаляем строки с NaN
    df_clean = df.dropna().copy()

    if df_clean.empty:
        logging.warning("Нет данных после удаления NaN")
        return {'total_pnl': 0, 'num_trades': 0, 'win_rate': 0, 'final_capital': initial_capital}

    # Генерация сигналов для каждой строки
    signal_data = []
    for idx, row in df_clean.iterrows():
        obv_info = None
        if params.get('use_obv_divergence', True):
            obv_info = {
                'signal': row.get('obv_signal'),
                'confidence': row.get('obv_confidence', 0)
            }

        signal, signals_dict = generate_consensus_signal(row, params, obv_info)
        signal_data.append((signal, signals_dict))

    df_clean['signal'] = [x[0] for x in signal_data]
    df_clean['signals'] = [x[1] for x in signal_data]

    # Симуляция сделок
    trades, final_capital = simulate_trades(
        df_clean, params, tp_percent, sl_percent,
        position_size_btc, initial_capital
    )

    # Логирование каждой сделки с деталями OBV
    for i, trade in enumerate(trades, 1):
        direction_emoji = "🟢" if trade['direction'] == "LONG" else "🔴"
        indicators_str = format_indicators_string(trade['entry_signals'], trade['direction'], params)

        # Добавляем информацию об OBV уверенности, если была
        obv_conf = trade['entry_signals'].get('obv_confidence', 0)
        obv_conf_str = f" | OBV_conf={obv_conf:.2f}" if obv_conf > 0 else ""

        log_message = f"#{i} {direction_emoji} {trade['direction']}: {indicators_str}{obv_conf_str} | pnl={trade['pnl_usdt']:.0f}usdt"
        logging.info(log_message)

    # Расчет статистики
    if trades:
        total_pnl = sum(t['pnl_usdt'] for t in trades)
        successful = sum(1 for t in trades if t['pnl_usdt'] > 0)

        stats = {
            'total_pnl': total_pnl,
            'num_trades': len(trades),
            'win_rate': successful / len(trades) * 100 if trades else 0,
            'final_capital': final_capital
        }
    else:
        stats = {'total_pnl': 0, 'num_trades': 0, 'win_rate': 0, 'final_capital': initial_capital}

    return stats


def optimize_parameters(df, tp_percent, sl_percent, position_size_btc, initial_capital):
    """Поиск наилучших параметров с учётом OBV дивергенции."""
    grid = config.OPTIMIZATION_GRID

    # Добавляем параметры OBV в сетку оптимизации
    obv_lookbacks = grid.get('obv_lookback', [30, 50, 70])
    obv_thresholds = grid.get('obv_confidence_threshold', [0.5, 0.6, 0.7])

    best_pnl = -np.inf
    best_params = None
    best_stats = None

    logging.info(f"=== НАЧАЛО ОПТИМИЗАЦИИ ===")
    logging.info(f"Символ: {config.SYMBOL} | TF: {config.TIMEFRAME}M")
    logging.info(f"TP: {tp_percent}% | SL: {sl_percent}% | Размер: {position_size_btc}BTC")

    total_combos = (len(grid['ema_period']) * len(grid['ma_period']) *
                    len(grid['macd_fast']) * len(grid['macd_slow']) *
                    len(obv_lookbacks) * len(obv_thresholds))
    combo_num = 0

    for ema in grid['ema_period']:
        for ma in grid['ma_period']:
            for macd_fast in grid['macd_fast']:
                for macd_slow in grid['macd_slow']:
                    for obv_lookback in obv_lookbacks:
                        for obv_threshold in obv_thresholds:
                            combo_num += 1
                            params = {
                                'ema_period': ema,
                                'ma_period': ma,
                                'macd_fast': macd_fast,
                                'macd_slow': macd_slow,
                                'macd_signal': grid['macd_signal'][0],
                                'stoch_k': grid['stoch_k'][0],
                                'stoch_d': grid['stoch_d'][0],
                                'use_obv_divergence': True,
                                'obv_lookback': obv_lookback,
                                'obv_confidence_threshold': obv_threshold
                            }

                            stats = backtest_strategy(
                                df.copy(), params, tp_percent, sl_percent,
                                position_size_btc, initial_capital
                            )

                            logging.info(f"--- Комбинация {combo_num}/{total_combos} ---")
                            logging.info(
                                f"Параметры: EMA={ema}, MA={ma}, MACD({macd_fast},{macd_slow},9), OBV_lookback={obv_lookback}, OBV_threshold={obv_threshold}")
                            logging.info(
                                f"Результат: PnL={stats['total_pnl']:.0f}usdt, Сделок={stats['num_trades']}, WinRate={stats['win_rate']:.1f}%")

                            if stats['total_pnl'] > best_pnl:
                                best_pnl = stats['total_pnl']
                                best_params = params.copy()
                                best_stats = stats
                                logging.info(f">>> НОВЫЙ ЛУЧШИЙ РЕЗУЛЬТАТ! <<<")

    return best_params, best_stats


def print_final_report(params, stats, tp_percent, sl_percent, position_size_btc, initial_capital):
    """Вывод финального отчета."""
    logging.info(f"\n{'=' * 60}")
    logging.info(f"ФИНАЛЬНЫЙ ОТЧЕТ")
    logging.info(f"{'=' * 60}")
    logging.info(f"Символ: {config.SYMBOL} | Таймфрейм: {config.TIMEFRAME}M")
    logging.info(f"Режим: {'РУЧНОЙ' if config.MANUAL_MODE else 'ОПТИМИЗАЦИЯ'}")
    logging.info(f"TP: {tp_percent}% | SL: {sl_percent}%")
    logging.info(f"Размер сделки: {position_size_btc} BTC")
    logging.info(f"Начальный капитал: {initial_capital:.0f} USDT")
    logging.info(f"Конечный капитал: {stats['final_capital']:.0f} USDT")
    logging.info(f"Общий PnL: {stats['total_pnl']:+.0f} USDT ({(stats['total_pnl'] / initial_capital * 100):+.2f}%)")
    logging.info(f"Всего сделок: {stats['num_trades']}")
    logging.info(f"Win Rate: {stats['win_rate']:.1f}%")
    logging.info(f"{'=' * 60}")
    logging.info(f"ПАРАМЕТРЫ ИНДИКАТОРОВ:")
    logging.info(f"EMA({params['ema_period']}), MA({params['ma_period']}), "
                 f"MACD({params['macd_fast']},{params['macd_slow']},{params['macd_signal']}), "
                 f"STOCH({params['stoch_k']},{params['stoch_d']})")
    if params.get('use_obv_divergence'):
        logging.info(
            f"OBV_DIVERGENCE(lookback={params.get('obv_lookback', 50)}, threshold={params.get('obv_confidence_threshold', 0.6)})")
    logging.info(f"{'=' * 60}\n")


if __name__ == "__main__":
    # Загрузка данных
    logging.info(f"Загрузка данных для {config.SYMBOL} {config.TIMEFRAME}M...")

    df = fetch_klines(
        symbol=config.SYMBOL,
        interval=config.TIMEFRAME,
        limit=config.CANDLE_LIMIT,
        category=config.CATEGORY
    )

    if df is not None and not df.empty:
        logging.info(f"Загружено {len(df)} свечей")

        if config.MANUAL_MODE:
            # РУЧНОЙ РЕЖИМ - используем параметры из конфига
            logging.info(f"=== РУЧНОЙ РЕЖИМ ===")
            params = config.MANUAL_PARAMS.copy()
            # Добавляем параметры OBV, если их нет в конфиге
            if 'use_obv_divergence' not in params:
                params['use_obv_divergence'] = getattr(config, 'USE_OBV_DIVERGENCE', True)
                params['obv_lookback'] = getattr(config, 'OBV_LOOKBACK', 50)
                params['obv_confidence_threshold'] = getattr(config, 'OBV_CONFIDENCE_THRESHOLD', 0.6)

            stats = backtest_strategy(
                df.copy(),
                params,
                config.TAKE_PROFIT_PERCENT,
                config.STOP_LOSS_PERCENT,
                config.POSITION_SIZE_BTC,
                config.INITIAL_CAPITAL_USDT
            )
            print_final_report(
                params, stats,
                config.TAKE_PROFIT_PERCENT,
                config.STOP_LOSS_PERCENT,
                config.POSITION_SIZE_BTC,
                config.INITIAL_CAPITAL_USDT
            )
        else:
            # РЕЖИМ ОПТИМИЗАЦИИ - перебираем параметры
            logging.info(f"=== РЕЖИМ ОПТИМИЗАЦИИ ===")
            best_params, best_stats = optimize_parameters(
                df,
                config.TAKE_PROFIT_PERCENT,
                config.STOP_LOSS_PERCENT,
                config.POSITION_SIZE_BTC,
                config.INITIAL_CAPITAL_USDT
            )

            if best_params and best_stats:
                logging.info(f"\n=== ПРИМЕНЕНИЕ ЛУЧШИХ ПАРАМЕТРОВ ===")
                final_stats = backtest_strategy(
                    df.copy(),
                    best_params,
                    config.TAKE_PROFIT_PERCENT,
                    config.STOP_LOSS_PERCENT,
                    config.POSITION_SIZE_BTC,
                    config.INITIAL_CAPITAL_USDT
                )
                print_final_report(
                    best_params, final_stats,
                    config.TAKE_PROFIT_PERCENT,
                    config.STOP_LOSS_PERCENT,
                    config.POSITION_SIZE_BTC,
                    config.INITIAL_CAPITAL_USDT
                )
    else:
        logging.error("Не удалось загрузить данные")