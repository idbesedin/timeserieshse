"""Построение и прогнозирование иерархии недельных продаж."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'hw2'))
from ts_tools import boosting_forecast

COUNTRIES = ('United Kingdom', 'France', 'Germany')
PRODUCT = '84692'
LEAVES = [f'{country} / {kind}' for country in COUNTRIES for kind in ('84692', 'Другие товары')]
NODES = ['Всего'] + list(COUNTRIES) + LEAVES
LEVELS = {'Всего': 'Всего', **{x: 'Страна' for x in COUNTRIES}, **{x: 'Товарная группа' for x in LEAVES}}


def summing_matrix():
    """Строки — все узлы, столбцы — конечные ряды."""
    s = pd.DataFrame(0.0, index=NODES, columns=LEAVES)
    s.loc['Всего'] = 1
    for country in COUNTRIES:
        s.loc[country, [x for x in LEAVES if x.startswith(country + ' / ')]] = 1
    for leaf in LEAVES:
        s.loc[leaf, leaf] = 1
    return s


def prepare_series(path):
    """Суммирует положительные продажи за полные календарные недели."""
    df = pd.read_excel(path, usecols=['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice', 'Country'])
    start, end = df.InvoiceDate.min().normalize(), df.InvoiceDate.max().normalize()
    valid = (~df.InvoiceNo.astype(str).str.startswith('C') & (df.Quantity > 0) & (df.UnitPrice > 0) & df.Country.isin(COUNTRIES))
    df = df.loc[valid].copy()
    df['group'] = np.where(df.StockCode.astype(str) == PRODUCT, PRODUCT, 'Другие товары')
    df['leaf'] = df.Country + ' / ' + df['group']
    weekly = df.groupby([pd.Grouper(key='InvoiceDate', freq='W-SUN'), 'leaf']).Quantity.sum().unstack(fill_value=0)
    weeks = pd.date_range(start, end, freq='W-SUN')
    weeks = weeks[(weeks - pd.Timedelta(days=6) >= start) & (weeks <= end)]
    bottom = weekly.reindex(index=weeks, columns=LEAVES, fill_value=0).fillna(0).astype(float)
    bottom.index.name = 'date'
    s = summing_matrix()
    return pd.DataFrame(bottom.to_numpy() @ s.to_numpy().T, index=bottom.index, columns=NODES), s


def reconcile_ols(base, s):
    """OLS-проекция прогнозов на пространство согласованных иерархий."""
    a = s.to_numpy()
    values = np.asarray(base, dtype=float)
    bottom = np.linalg.lstsq(a, values.T, rcond=None)[0]
    return (a @ bottom).T


def run_backtest(series, s, horizon=4, origins=8):
    """Одинаковые скользящие окна для всех узлов и обоих вариантов прогноза."""
    records = []
    for cut in range(len(series) - horizon - origins + 1, len(series) - horizon + 1):
        train, actual = series.iloc[:cut], series.iloc[cut:cut + horizon]
        base = np.column_stack([boosting_forecast(train[node], train[node], actual.index, 'Неделя') for node in NODES])
        adjusted = reconcile_ols(base, s)
        for step, date in enumerate(actual.index):
            for j, node in enumerate(NODES):
                records.append({'origin': train.index[-1], 'date': date, 'step': step + 1, 'node': node,
                                'level': LEVELS[node], 'actual': actual.iloc[step, j],
                                'base': base[step, j], 'ols': adjusted[step, j]})
    return pd.DataFrame(records)


def coherence_errors(values, s):
    """Абсолютное отклонение каждого узла от суммы его конечных потомков."""
    return values[NODES].to_numpy() - values[LEAVES].to_numpy() @ s.to_numpy().T


def scores(forecasts, by):
    rows = []
    for keys, frame in forecasts.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for method in ('base', 'ols'):
            error = frame[method] - frame.actual
            volume = frame.actual.abs().sum()
            rows.append({**dict(zip(by, keys)), 'method': method, 'n': len(frame),
                         'MAE': error.abs().mean(), 'RMSE': np.sqrt((error ** 2).mean()),
                         'WAPE, %': 100 * error.abs().sum() / volume if volume else np.nan})
    return pd.DataFrame(rows)
