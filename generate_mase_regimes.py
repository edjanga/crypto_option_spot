import argparse
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm
from generate_mase_best_models import select_best_models
from model.lab import market_rv, volatility_regimes as lab_volatility_regimes

DAYS = {'1D': 1, '1W': 7, '1M': 30}
HORIZON_LABELS = {'1D': r'\textit{1d}', '1W': r'\textit{1w}', '1M': r'\textit{1m}'}
VOL_REGIMES = ['Low', 'Normal', 'High']
REGIME_LABELS = {'All': '', 'Low': r'\textit{low}', 'Normal': r'\textit{normal}', 'High': r'\textit{high}'}
MARKET_LABELS = {0: r'$X^S$', 1: r'$X^{(S,O)}$'}
PAIR_ORDER = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']      # the pairs of the paper: any other pair is left out
PAIR_LABELS = {'BTCUSDT': 'BTC/USDT', 'ETHUSDT': 'ETH/USDT', 'SOLUSDT': 'SOL/USDT', 'BNBUSDT': 'BNB/USDT'}
REGRESSION_LABELS = {'lightgbm': 'LightGBM', 'mlp': 'MLP', 'softs': 'SOFTS'}
TARGET_PANELS = [('returns', 'Panel A: MASE for returns', 'Returns'), ('RV', 'Panel B: MASE for RV', 'RV')]
FREQS = ['15min', '30min', '1h']
KEYS = ['underlying_name', 'target', 'regression', 'freq', 'D']
BENCHMARK_LABELS = {'zero': 'Zero', 'har': 'HAR', 'loghar': 'log-HAR', 'ewma': 'EWMA'}
BOOTSTRAP_DRAWS = 999


def scored_rows(fc: pl.LazyFrame) -> pl.LazyFrame:
    """Absolute errors of X^S (e_0), X^(S,O) (e_1) and of the naive forecast (e_naive), on the timestamps where both
    markets have a forecast."""
    naive = (fc.select(['underlying_name', 'target', 'freq', 'D', 'timestamp', 'y'])
             .unique(subset=['underlying_name', 'target', 'freq', 'D', 'timestamp'])
             .with_columns((pl.col('timestamp')
                            + pl.duration(days=pl.col('D').replace_strict(DAYS, return_dtype=pl.Int64)))
                           .alias('timestamp'))
             .rename({'y': 'y_naive'}))
    return (fc.filter(pl.col('market') == 0).select(KEYS + ['timestamp', 'y', pl.col('y_hat').alias('y_hat_0')])
            .join(fc.filter(pl.col('market') == 1).select(KEYS + ['timestamp', pl.col('y_hat').alias('y_hat_1')]),
                  on=KEYS + ['timestamp'], how='inner')
            .join(naive, on=['underlying_name', 'target', 'freq', 'D', 'timestamp'], how='inner')
            .drop_nulls(['y', 'y_naive', 'y_hat_0', 'y_hat_1'])
            .select(KEYS + ['timestamp', (pl.col('y') - pl.col('y_hat_0')).abs().alias('e_0'),
                            (pl.col('y') - pl.col('y_hat_1')).abs().alias('e_1'),
                            (pl.col('y') - pl.col('y_naive')).abs().alias('e_naive')]))


def common_window(scan: pl.LazyFrame, mode: str) -> pl.DataFrame:
    """Q_1, Q_5: first and last timestamps at which X^S and X^(S,O) forecasts with a realized target exist, per
    (target, pair, D); the common window is the latest start and the earliest end over the horizons of a pair
    (mode 'horizons') or over every pair and horizon of a target (mode 'pairs')."""
    both = (scan.filter(pl.col('y').is_not_null() & pl.col('y_hat').is_not_null())
            .group_by(['target', 'underlying_name', 'D', 'market'])
            .agg(pl.col('timestamp').min().alias('first'), pl.col('timestamp').max().alias('last'))
            .group_by(['target', 'underlying_name', 'D'])
            .agg(pl.col('first').max(), pl.col('last').min(), pl.len().alias('markets'))
            .filter(pl.col('markets') == 2).collect())
    keys = ['target', 'underlying_name'] if mode == 'horizons' else ['target']
    window = both.group_by(keys).agg(pl.col('first').max().alias('common_first'),
                                     pl.col('last').min().alias('common_last')).sort(keys)
    empty = window.filter(pl.col('common_first') > pl.col('common_last'))
    if empty.height:
        raise ValueError(f'no common evaluation period for {empty.to_dicts()}')
    return window


def restrict_to_window(frame: pl.LazyFrame, window: pl.DataFrame) -> pl.LazyFrame:
    """Keeps the rows of frame inside the common window of their (target[, pair])."""
    keys = [c for c in ['target', 'underlying_name'] if c in window.columns]
    window = window.lazy()
    if frame.collect_schema()['timestamp'] != window.collect_schema()['common_first']:
        dtype = frame.collect_schema()['timestamp']
        window = window.with_columns(pl.col('common_first').cast(dtype), pl.col('common_last').cast(dtype))
    return (frame.join(window, on=keys, how='inner')
            .filter(pl.col('timestamp').is_between(pl.col('common_first'), pl.col('common_last')))
            .drop(['common_first', 'common_last']))


def chunks(scan: pl.LazyFrame):
    """The forecasts one (target, regression, freq) at a time, to bound memory."""
    for target, regression, freq in sorted(scan.select(['target', 'regression', 'freq']).unique().collect().rows()):
        yield (target, regression, freq), scan.filter((pl.col('target') == target)
                                                      & (pl.col('regression') == regression)
                                                      & (pl.col('freq') == freq))


def volatility_regimes(spot_features_path: str, method: str = 'full', measure: str = 'raw') -> pl.DataFrame:
    """Regime of every bar, per frequency, as in generate_results.py (model/lab.py): method full (the paper, ex post
    terciles of the bar's market RV) or trailing (previous-day RV, expanding thresholds; Q_28); measure raw (mean RV
    of the pairs of the paper), logz or btc (Q_29)."""
    market = market_rv(spot_features_path, PAIR_ORDER, measure)
    market.index = pd.to_datetime(market.index, utc=True)
    regimes = lab_volatility_regimes(market, FREQS, method, labels=VOL_REGIMES)
    regimes = pl.from_pandas(regimes.rename(columns={'volatility_regime': 'regime'}))
    return regimes.with_columns(pl.col('timestamp').cast(pl.Datetime('us', 'UTC')))


def horizon_bars(D: str, freq: str) -> int:
    """Number of forecasts of frequency freq within the horizon D: consecutive forecasts overlap over that many."""
    return max(1, int(pd.Timedelta(days=DAYS[D]) / pd.Timedelta(freq)))


def newey_west_t(d: np.ndarray, lags: int) -> tuple:
    """Mean of d, its Newey-West (Bartlett) standard error with `lags` lags, t-statistic and two-sided p-value."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return np.nan, np.nan, np.nan, np.nan
    u = d - d.mean()
    lags = min(lags, n - 1)
    variance = u @ u / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    se = np.sqrt(max(variance, 0) / n)
    t = d.mean() / se if se > 0 else np.nan
    return d.mean(), se, t, 2 * (1 - norm.cdf(abs(t))) if np.isfinite(t) else np.nan


def block_bootstrap_ci(d: np.ndarray, block: int, draws: int = BOOTSTRAP_DRAWS, seed: int = 123) -> tuple:
    """95% moving-block bootstrap interval of the mean of d (blocks of `block` consecutive observations, which covers
    the overlap of the horizon targets)."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2 * block or n < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    means = d[index].mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def model_errors(fc: pl.LazyFrame, best: pl.DataFrame) -> pd.DataFrame:
    """y, X^S and X^(S,O) forecasts of the selected (regression, freq) of every (target, pair, D), the benchmarks at
    the same frequency and the naive forecast y(t - D), on the timestamps where all exist (one row per forecast)."""
    naive = (fc.select(['underlying_name', 'target', 'freq', 'D', 'timestamp', 'y'])
             .unique(subset=['underlying_name', 'target', 'freq', 'D', 'timestamp'])
             .with_columns((pl.col('timestamp') + pl.duration(days=pl.col('D').replace_strict(DAYS, return_dtype=pl.Int64)))
                           .alias('timestamp')).rename({'y': 'y_naive'}))
    keys = ['underlying_name', 'target', 'freq', 'D', 'timestamp']
    out = []
    for row in best.iter_rows(named=True):
        cell = fc.filter((pl.col('target') == row['target']) & (pl.col('underlying_name') == row['underlying_name'])
                         & (pl.col('D') == row['D']) & (pl.col('freq') == row['freq']))
        models = (cell.filter((pl.col('regression') == row['regression']) & (pl.col('market') == 0))
                  .select(keys + ['y', pl.col('y_hat').alias('X^S')])
                  .join(cell.filter((pl.col('regression') == row['regression']) & (pl.col('market') == 1))
                        .select(keys + [pl.col('y_hat').alias('X^(S,O)')]), on=keys, how='inner'))
        for benchmark in BENCHMARK_LABELS:
            bench = cell.filter((pl.col('regression') == benchmark) & (pl.col('market') == 0)).select(
                keys + [pl.col('y_hat').alias(benchmark)])
            if bench.select(pl.len()).collect().item():
                models = models.join(bench, on=keys, how='inner')
        models = models.join(naive, on=keys, how='inner').drop_nulls().collect().to_pandas()
        if row['target'] == 'returns':
            models['zero'] = 0. if 'zero' not in models else models['zero']
        out.append(models)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def forecast_metrics(errors: pd.DataFrame) -> pd.DataFrame:
    """Q_25, Q_61: MAE, MASE (naive y(t - D) denominator), and for returns the out-of-sample R^2 against the zero
    forecast, the directional accuracy and the forecast-return correlation; for RV the QLIKE loss (positive forecasts
    only) and the correlation. One row per (target, pair, D, model)."""
    records = []
    for (target, pair, D), g in errors.groupby(['target', 'underlying_name', 'D']):
        naive_mae = (g['y'] - g['y_naive']).abs().mean()
        for model in ['X^S', 'X^(S,O)'] + [b for b in BENCHMARK_LABELS if b in g and g[b].notna().any()]:
            y, f = g['y'].to_numpy(), g[model].to_numpy(dtype=float)
            record = dict(target=target, underlying_name=pair, D=D, model=model, n=len(g),
                          MAE=np.mean(np.abs(y - f)), MASE=np.mean(np.abs(y - f)) / naive_mae,
                          corr=np.corrcoef(y, f)[0, 1] if np.std(f) > 0 else np.nan)
            if target == 'returns':
                record['R2_oos'] = 1 - np.sum((y - f) ** 2) / np.sum(y ** 2)
                record['directional_accuracy'] = np.mean(np.sign(f) == np.sign(y)) if np.any(f != 0) else np.nan
            else:
                ok = (f > 0) & (y > 0)
                record['QLIKE'] = np.mean(y[ok] / f[ok] - np.log(y[ok] / f[ok]) - 1) if ok.any() else np.nan
                record['share_positive'] = ok.mean()
            records.append(record)
    return pd.DataFrame(records)


def paired_tests(errors: pd.DataFrame) -> pd.DataFrame:
    """Q_27, Q_62: paired test of the absolute-error difference d = |y - X^S| - |y - X^(S,O)| (positive: the option
    features help), per (target, pair, D) and pooled over the pairs (mean of d across pairs at each timestamp, which
    accounts for cross-asset dependence): Diebold-Mariano t-statistic with a Newey-West variance whose lag covers the
    overlap of the horizon targets, and a 95% moving-block bootstrap interval with blocks of the same length."""
    errors = errors.assign(d=(errors['y'] - errors['X^S']).abs() - (errors['y'] - errors['X^(S,O)']).abs())
    records = []
    # pooled: the pairs' selected models may use different sampling frequencies, so d (and |y - X^S|, for the
    # relative gain) is first averaged within each pair over every hour, the coarsest frequency, then across the
    # pairs available in that hour: one series of hourly cross-sectional means per (target, D)
    errors['abs_e_S'] = (errors['y'] - errors['X^S']).abs()
    errors['hour'] = pd.to_datetime(errors['timestamp'], utc=True).dt.floor('1h')
    pooled = (errors.groupby(['target', 'D', 'underlying_name', 'hour'])[['d', 'abs_e_S']].mean()
              .groupby(['target', 'D', 'hour']).mean().reset_index().rename(columns={'hour': 'timestamp'}))
    pooled['underlying_name'], pooled['freq'] = 'pooled', '1h'
    for (target, pair, D), g in pd.concat([errors, pooled]).groupby(['target', 'underlying_name', 'D']):
        g = g.sort_values('timestamp')
        overlap = horizon_bars(D, g['freq'].mode().iloc[0])
        d = g['d'].to_numpy(dtype=float)
        mean, se, t, p = newey_west_t(d, overlap)
        low, high = block_bootstrap_ci(d, overlap)
        scale = g['abs_e_S'].mean()
        records.append(dict(target=target, underlying_name=pair, D=D, n=len(d), mean_d=mean, se=se, dm_t=t, p_value=p,
                            ci_low=low, ci_high=high, relative_gain=mean / scale if scale else np.nan))
    out = pd.DataFrame(records)
    # multiple comparisons (Q_27, Q_62): Holm adjustment of the p-values over the pair-horizon tests of each target
    # (the pooled tests are adjusted separately, over the horizons)
    out['p_holm'] = np.nan
    for (target, is_pooled), g in out.groupby(['target', out['underlying_name'] == 'pooled']):
        out.loc[g.index, 'p_holm'] = holm(g['p_value'].to_numpy(dtype=float))
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (missing p-values stay missing)."""
    adjusted = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    running = 0.
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        running = max(running, min(1., (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def metrics_latex(metrics: pd.DataFrame, target: str) -> str:
    columns = ['MAE', 'MASE', 'R2_oos', 'directional_accuracy', 'corr'] if target == 'returns' else \
        ['MAE', 'MASE', 'QLIKE', 'corr']
    names = {'MAE': 'MAE', 'MASE': 'MASE', 'R2_oos': r'$R^2_{oos}$', 'directional_accuracy': 'Hit rate',
             'corr': 'Corr.', 'QLIKE': 'QLIKE'}
    lines = [r'\begin{tabular}{lll' + 'r' * len(columns) + '}', r'\toprule',
             'Pair & Horizon & Model & ' + ' & '.join(names[c] for c in columns) + r' \\', r'\midrule']
    t = metrics[metrics['target'] == target]
    for pair in PAIR_ORDER:
        for D in DAYS:
            g = t[(t['underlying_name'] == pair) & (t['D'] == D)]
            for i, row in enumerate(g.itertuples()):
                label = {'X^S': r'$X^S$', 'X^(S,O)': r'$X^{(S,O)}$'}.get(row.model, BENCHMARK_LABELS.get(row.model))
                values = ['NaN' if pd.isna(getattr(row, c)) else
                          (f'{getattr(row, c):.3e}' if c == 'MAE' else f'{getattr(row, c):.4f}') for c in columns]
                lines.append(f"{PAIR_LABELS[pair] if i == 0 and D == '1D' else ''} & "
                             f"{HORIZON_LABELS[D] if i == 0 else ''} & {label} & " + ' & '.join(values) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    return '\n'.join(lines + [r'\end{tabular}']) + '\n'


def tests_latex(tests: pd.DataFrame, target: str) -> str:
    lines = [r'\begin{tabular}{llrrrrr}', r'\toprule',
             r'Pair & Horizon & Gain (\%) & DM $t$ & $p$-value & Holm $p$-value & 95\% block-bootstrap CI \\',
             r'\midrule']
    t = tests[tests['target'] == target]
    for pair in PAIR_ORDER + ['pooled']:
        for i, D in enumerate(DAYS):
            g = t[(t['underlying_name'] == pair) & (t['D'] == D)]
            if g.empty:
                continue
            r = g.iloc[0]
            gain = 'NaN' if pd.isna(r['relative_gain']) else f"{100 * r['relative_gain']:.2f}"
            lines.append(f"{(PAIR_LABELS.get(pair, 'Pooled')) if i == 0 else ''} & {HORIZON_LABELS[D]} & {gain} & "
                         f"{r['dm_t']:.2f} & {r['p_value']:.3f} & {r['p_holm']:.3f} & [{r['ci_low']:.2e}, {r['ci_high']:.2e}]"
                         + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def latex_table(table: pl.DataFrame) -> str:
    horizons = [D for D in DAYS if D in table['D'].unique().to_list()]
    regimes = ['All'] + VOL_REGIMES
    pairs = [p for p in PAIR_ORDER if p in table['underlying_name'].unique().to_list()]
    cell = {(r['underlying_name'], r['D'], r['regime']): r for r in table.iter_rows(named=True)}
    n = 2 * len(regimes)
    lines = [r'\begin{tabular}{ll' + 'rl' * len(regimes) + '}',
             rf' &  & \multicolumn{{{n}}}{{r}}{{MASE}} \\',
             ' &  & ' + ' & '.join(rf'\multicolumn{{2}}{{r}}{{{REGIME_LABELS[g]}}}' for g in regimes) + r' \\',
             ' &  & ' + ' & '.join(f'{MARKET_LABELS[0]} & {MARKET_LABELS[1]}' for _ in regimes) + r' \\']
    for pair in pairs:
        for i, D in enumerate(horizons):
            values = []
            for regime in regimes:
                row = cell.get((pair, D, regime))
                if row is None:
                    values += ['--', '--']
                    continue
                change = 100 * row['change']
                change = rf'$\mathbf{{{change:.2f}}}$\%' if change < 0 else rf'${change:.2f}$\%'
                values += [f"{row['MASE_0']:.4f}", change]
            label = pair.replace('_', r'\_') if i == 0 else ''
            lines.append(f'{label} & {HORIZON_LABELS[D]} & ' + ' & '.join(values) + r' \\')
    lines.append(r'\end{tabular}')
    return '\n'.join(lines) + '\n'


def paper_mase_table(table: pl.DataFrame) -> str:
    """Table mase_performance.tex of the paper: returns in Panel A, RV in Panel B; X^S as a MASE level, X^(S,O) as the
    change in % relative to X^S (bold when negative), unconditional then by volatility regime (needs booktabs)."""
    cell = {(r['target'], r['underlying_name'], r['D'], r['regime']): r for r in table.iter_rows(named=True)}
    regimes = ['All'] + VOL_REGIMES
    blocks = []
    for target, title, _ in TARGET_PANELS:
        lines = [r'    \begin{tabular}{ll|rr|rr|rr|rr}', r'\toprule', rf'\multicolumn{{10}}{{c}}{{{title}}} \\',
                 r'\midrule',
                 r' & & \multicolumn{2}{c|}{Unconditional} & \multicolumn{6}{c}{Conditional}\\',
                 r' &  & \multicolumn{2}{c|}{} & \multicolumn{2}{c|}{\textit{low}} & '
                 r'\multicolumn{2}{c|}{\textit{normal}} & \multicolumn{2}{c}{\textit{high}} \\',
                 r' &  & ' + ' & '.join([rf'{MARKET_LABELS[0]} & {MARKET_LABELS[1]}'] * len(regimes)) + r' \\',
                 r'\midrule']
        for i_pair, pair in enumerate(PAIR_ORDER):
            if i_pair:
                lines.append(r' \cmidrule{2-10}')
            for i_D, D in enumerate(DAYS):
                values = []
                for regime in regimes:
                    row = cell.get((target, pair, D, regime))
                    if row is None or row['MASE_0'] is None or row['change'] is None:
                        values += ['NaN', 'NaN']
                        continue
                    change = 100 * row['change']
                    values += [f"{row['MASE_0']:.4f}",
                               rf'$\mathbf{{{change:.2f}}}$\%' if change < 0 else rf'${change:.2f}$\%']
                label = PAIR_LABELS[pair] if i_D == 0 else ''
                lines.append(f'{label} & {HORIZON_LABELS[D]} & ' + ' & '.join(values) + r' \\')
        lines += [r' \bottomrule', r'\end{tabular}']
        blocks.append('\n'.join(lines))
    return '\n'.join([
        r'\begin{table}[!htbp]', r'    \centering', r'    \small',
        r'    \setlength{\tabcolsep}{4.3pt}\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}'
        r'\renewcommand{\arraystretch}{1.15}',
        ('\n' + r'    \vspace{1em}' + '\n\n').join(blocks),
        r'    \caption{Out-of-sample MASE for return (Panel A) and RV (Panel B) forecasting using the spot-derived '
        r'feature set $X^S$ and the augmented feature set $X^{(S,O)}$, which incorporates option-based information, '
        r'across cryptocurrency underlyings and forecast horizons. Each underlying--horizon pair is evaluated using its '
        r'selected regression model and sampling frequency (Table~\ref{tab:mase_per_regression_freq_returns}). The '
        r'$X^S$ columns report MASE levels, whereas the $X^{(S,O)}$ columns report percentage changes relative to the '
        r'$X^S$ benchmark. Negative changes indicate improved predictive accuracy from incorporating option-based '
        r'features and are highlighted in bold. The first column block reports unconditional results, while the '
        r'remaining blocks present results conditional on low-, normal-, and high-volatility regimes.}',
        r'    \label{tab:mase_perfomance_returns}\label{tab:mase_perfomance_rv}', r'\end{table}']) + '\n'


def paper_selected_models_table(best: pl.DataFrame) -> str:
    """Table selected_models.tex of the paper: the (regression, freq) of every (pair, target, horizon) (needs booktabs
    and adjustbox)."""
    cell = {(r['target'], r['underlying_name'], r['D']): r for r in best.iter_rows(named=True)}

    def name(target, pair, D):
        row = cell.get((target, pair, D))
        if row is None:
            return '--'
        return rf"{REGRESSION_LABELS.get(row['regression'], row['regression'])}$_{{\mathrm{{{row['freq']}}}}}$"
    lines = [r'\begin{table}[!htbp]', r'    \centering', r'    \small', r'    \setlength{\tabcolsep}{4pt}',
             r'    \begin{adjustbox}{max width=\textwidth}', r'    \begin{tabular}{l|ccc|ccc}', r'        \toprule',
             r'        & \multicolumn{3}{c|}{Returns} & \multicolumn{3}{c}{RV} \\',
             r'        & ' + ' & '.join([HORIZON_LABELS[D] for D in DAYS] * 2) + r' \\', r'        \midrule']
    for pair in PAIR_ORDER:
        lines.append(f'        {PAIR_LABELS[pair]} & '
                     + ' & '.join(name(target, pair, D) for target, _, _ in TARGET_PANELS for D in DAYS) + r' \\')
    lines += [r'        \bottomrule', r'    \end{tabular}', r'    \end{adjustbox}',
              r'    \caption{Selected forecasting models and sampling frequencies by target, cryptocurrency pair, and '
              r'forecast horizon. For each target, pair, and horizon, the (regression, sampling frequency) combination '
              r'is selected according to the criterion in Equation~\eqref{eqn:model_selection} of '
              r'Section~\ref{subsec:performance_evaluation}, that is, the lowest out-of-sample MASE averaged over $X^S$ '
              r'and $X^{(S,O)}$, computed over the full out-of-sample period. Model parameters are estimated on rolling '
              r'windows of past data only (Section~\ref{subsec:training_procedure}). Subscripts denote the sampling '
              r'frequency.}',
              r'    \label{tab:mase_per_regression_freq_returns}\label{tab:mase_per_regression_freq_rv}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MASE by pair, horizon and volatility regime, as LaTeX.')
    parser.add_argument('--target_path', type=str, default='./data_centre',
                        help='Directory where the database is located')
    parser.add_argument('--regime_method', type=str, default='full', choices=['full', 'trailing'],
                        help='full: ex post terciles (the paper); trailing: previous-day RV, expanding thresholds (Q_28).')
    parser.add_argument('--regime_measure', type=str, default='raw', choices=['raw', 'logz', 'btc'],
                        help='Market RV of the regimes (Q_29).')
    parser.add_argument('--run', type=str, default=None,
                        help='Robustness run of generate_results.py (crypto_option_spot/runs/<run>) to score instead '
                             'of the paper specification (its forecasts.parquet is built by csv_2_parquet.py --run).')
    parser.add_argument('--selection_end', type=str, default=None,
                        help='Q_26: select the (regression, freq) on the forecasts realized before this date and score '
                             'every table on the forecasts from this date on. Default: the whole sample (the paper).')
    parser.add_argument('--common_period', type=str, default=None, choices=['horizons', 'pairs'],
                        help='Q_1: score every horizon of a pair on the same evaluation period (the overlap of the '
                             'periods of its 1d, 1w and 1m forecasts); pairs (Q_5): one period common to every pair '
                             'and horizon. The lag set is already the same for every horizon. Default: no restriction '
                             '(the paper).')
    args = parser.parse_args()
    folder = f'{args.target_path}/crypto_option_spot' + (f'/runs/{args.run}' if args.run else '')
    suffix = '' if args.regime_method == 'full' and args.regime_measure == 'raw' else \
        f'_{args.regime_method}_{args.regime_measure}'
    scan = pl.scan_parquet(f'{folder}/forecasts.parquet').filter(pl.col('underlying_name').is_in(PAIR_ORDER))
    selection_end = None
    if args.selection_end:
        selection_end = pd.Timestamp(args.selection_end, tz='UTC')
        suffix += '_holdout'
    # the naive forecast y(t - D) needs the forecasts before selection_end; the scores keep t >= selection_end only
    scored = (lambda frame: frame.filter(pl.col('timestamp') >= pl.lit(selection_end.to_pydatetime()))) \
        if selection_end is not None else (lambda frame: frame)
    common = None
    if args.common_period:
        common = common_window(scan, args.common_period)
        suffix += f'_common_{args.common_period}'
        print(f'Common evaluation periods ({args.common_period}):')
        print(common.to_pandas().to_string(index=False))
        scored = (lambda base: (lambda frame: restrict_to_window(base(frame), common)))(scored)
    regimes = volatility_regimes(f'{args.target_path}/spot_features.parquet', args.regime_method, args.regime_measure)

    results, model_scores = [], []
    for (target, regression, freq), fc in chunks(scan):
        rows = scored(scored_rows(fc)).join(regimes.lazy(), on=['freq', 'timestamp'], how='left').collect()
        n_missing = rows['regime'].null_count()
        if n_missing:
            print(f'WARNING: {n_missing} forecasts of {target}/{regression}/{freq} have no regime; '
                  f'they count in the whole sample only.')
        whole = rows.with_columns(pl.lit('All').alias('regime'))
        by_regime = rows.drop_nulls('regime')
        results.append(pl.concat([whole, by_regime])
                       .group_by(KEYS + ['regime']).agg(pl.len().alias('n'), pl.col('e_0').mean(),
                                                        pl.col('e_1').mean(), pl.col('e_naive').mean()))
    scores = (pl.concat(results)
              .with_columns((pl.col('e_0') / pl.col('e_naive')).alias('MASE_0'),
                            (pl.col('e_1') / pl.col('e_naive')).alias('MASE_1'),
                            (pl.col('e_1') / pl.col('e_0') - 1).alias('change')))
    # best (regression, freq) of every (target, pair, D) on the whole sample: the selection of
    # generate_mase_best_models.py, also used by generate_pnl.py and the feature importance of generate_results.py
    # (lowest MASE averaged over the two markets; ties broken by name for reproducibility)
    best = (select_best_models(f'{folder}/forecasts.parquet', selection_end=selection_end)
            .filter(pl.col('underlying_name').is_in(PAIR_ORDER))
            .select(['target', 'underlying_name', 'D', 'regression', 'freq']))
    table = scores.join(best, on=['target', 'underlying_name', 'D', 'regression', 'freq'], how='inner')
    for target in sorted(table['target'].unique().to_list()):
        path = f'{folder}/mase_regimes_{target}{suffix}.tex'
        with open(path, 'w') as file:
            file.write(latex_table(table.filter(pl.col('target') == target)))
        print(f'{target}: {path}')
    # the two tables of the paper, ready to \input
    for name, text in [(f'mase_performance{suffix}.tex', paper_mase_table(table)),
                       (f'selected_models{suffix if selection_end is not None else ""}.tex',
                        paper_selected_models_table(best))]:
        with open(f'{folder}/{name}', 'w') as file:
            file.write(text)
        print(f'{name}: {folder}/{name}')
    # benchmarks and additional metrics (Q_23, Q_25, Q_61) and paired tests (Q_27, Q_62), on the selected models
    errors = model_errors(scan, best)
    if selection_end is not None and not errors.empty:
        errors = errors[pd.to_datetime(errors['timestamp'], utc=True) >= selection_end]
    if common is not None and not errors.empty:
        errors = restrict_to_window(pl.from_pandas(errors).lazy(), common).collect().to_pandas()
    if errors.empty:
        print('WARNING: no forecasts to score against the benchmarks.')
    else:
        metrics, tests = forecast_metrics(errors), paired_tests(errors)
        metrics.to_csv(f'{folder}/forecast_metrics{suffix}.csv', index=False)
        tests.to_csv(f'{folder}/paired_tests{suffix}.csv', index=False)
        for target in sorted(metrics['target'].unique()):
            for name, text in [(f'forecast_metrics_{target}{suffix}.tex', metrics_latex(metrics, target)),
                               (f'paired_tests_{target}{suffix}.tex', tests_latex(tests, target))]:
                with open(f'{folder}/{name}', 'w') as file:
                    file.write(text)
                print(f'{name}: {folder}/{name}')