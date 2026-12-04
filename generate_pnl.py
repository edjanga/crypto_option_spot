import pandas as pd
import numpy as np
import glob
import gc
import os
import optuna
from dateutil.relativedelta import relativedelta
from pandas.api.types import CategoricalDtype
from functools import partial
from optuna.samplers import RandomSampler
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
from tqdm.auto import tqdm
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import polars as pl
from scipy.stats import norm
from generate_mase_best_models import select_best_models
from constants import LOW_ATM_MONEYNESS, HIGH_ATM_MONEYNESS, N_TRIALS, N_JOBS, DAYS_CONVERTER, VOL_REGIMES, \
                       TITLE_FONT_SIZE, LABEL_AXIS_FONT_SIZE, WIDTH, HEIGHT, D_HORIZONS, BINANCE_TF, \
                       DERIBIT_OPTION_FEE_UNDERLYING, DERIBIT_OPTION_FEE_CAP, NEAR_ATM_LOG_MONEYNESS
# Fees are one-way: every trade, entry and exit alike, pays them once (Q_46, Q_47, Q_48).
#   spot: BINANCE_TF (0.1%) of the traded notional;
#   options: per leg, min(DERIBIT_OPTION_FEE_CAP x option price, DERIBIT_OPTION_FEE_UNDERLYING x underlying price)
#   (Deribit: 0.03% of the underlying, capped at 12.5% of the option price), in USD; the straddle's fee is the sum of
#   its two legs' fees divided by the straddle price.
# A chain whose median mid price is below this share of the underlying price is quoted in coin (inverse options):
# its prices are converted to USD(T) (mid x underlying price) before any return or fee is computed.
COIN_QUOTE_THRESHOLD = 1e-4
# --selection holdout (Q_26): the models are selected on the forecasts realized during the first SELECTION_MONTHS
# months of forecasts, and the backtest starts after them.
SELECTION_MONTHS = 6
# --capital margin (Q_54): a short straddle ties up its premium plus, per leg, the Deribit initial margin
# max(MARGIN_SHORT[0] - OTM amount / S, MARGIN_SHORT[1]) x S; a long straddle ties up its premium.
MARGIN_SHORT = (.15, .10)
# aggregated level of the contract-specific signal (--signal contract, Q_51, Q_52): each straddle compares its own
# implied volatility with the forecast volatility, instead of Crypto SVIX
CONTRACT_AGGREGATION = 2
# Share of the quoted bid-ask spread paid on each trade. P&L is measured mid to mid, so buying at the ask or selling at
# the bid costs half the spread; a round trip costs one full spread.
SPREAD_COST_SHARE = 0.5
# Days to expiry [min, max) of the straddles traded for each forecasting horizon D: the option maturity is matched to
# the horizon, and options in their last two days are never traded.
EXPIRY_WINDOWS = {'1D': (2, 7), '1W': (7, 21), '1M': (30, 60)}
# True: the position is set once per day from the first bar's signal, held until the day's last bar and closed there.
# False: the position can change at every bar (original behaviour).
HOLD_FULL_DAY = True
# Bar of the day (0 = first) whose signal sets the held position. Bar 0 cannot be used for the RV strategy: its filter
# needs the previous bar's realised value, which does not exist for the day's first bar.
HOLD_SIGNAL_BAR = 1
# Execution latency, in bars of the trading frequency: the order decided on a bar is filled at the price observed
# EXECUTION_LAG_BARS bars later (0 = filled at the price of the bar the signal is computed on).
EXECUTION_LAG_BARS = 1
# svix.parquet stores the Crypto SVIX as an annualised volatility (generate_svix.py takes the square root), while the
# RV forecasts are annualised variances. True: the signal is the SVIX-based volatility spread VS = svix - sqrt(annualised
# RV forecast) (an empirical signal related to, not an estimate of, the volatility risk premium; Q_60). False: the old
# behaviour (svix minus the variance forecast).
VRP_IN_VOLATILITY = True
# Every (target, pair, horizon D) trades the forecasts of its own best (regression, freq), chosen by
# generate_mase_best_models.select_best_models: lowest out-of-sample MASE averaged over X^S and X^(S,O), scored on the
# timestamps where both markets have a forecast (a (pair, D) without any is chosen on X^S alone).
# --selection whole (default): the MASE is measured over the whole forecast sample, backtest period included (the choice
# then uses data of the period it is tested on). --selection holdout: only forecasts whose outcome is realised in the
# first SELECTION_MONTHS months are scored, and the backtest starts after them (Q_26).
# The strategies run on this bar grid. A forecast of a coarser frequency, made at t, is carried forward over the bars
# of its own period (a 1h forecast made at 10:00 is used at 10:00, 10:15, 10:30 and 10:45). Every forecast made at t uses
# only information from before t: all features are on the 15-minute grid whatever the sampling frequency, the spot
# features are lags and the option features are shifted by one bar (generate_features.py), so a forecast is never
# used before it is available (Q_43). Signals are lagged by a further bar (lagged_signal) and filled one bar later.
TRADING_FREQ = '15min'
# Forecasts, realised values and Crypto SVIX are loaded from this many days before --start_date: the RV filter needs
# the realised value of D days earlier (up to 30) and its normalisation the average over the previous D-day period, so
# the first days of the backtest can trade. P&L is only counted from --start_date.
WARMUP_DAYS = 61
# True: every day a new position is opened per horizon D and held for HOLDING_DAYS[D] days (entry and exit at the same
# bar of the day). The portfolio of a horizon is the equal-weighted average of its open positions (overlapping
# tranches). False: positions are closed within the day (HOLD_FULL_DAY) or can change every bar.
HOLD_OVER_HORIZON = True
HOLDING_DAYS = {'1D': 1, '1W': 7, '1M': 30}
# An option is only bought into a tranche if it still has at least this many days to expiry when the tranche is closed.
MIN_DAYS_TO_EXPIRY_AT_EXIT = 1
# True: a held straddle's P&L is its price change divided by its entry price (a position that is bought or sold once
# and left alone). False: sum of bar-by-bar log returns, which overstates the gains and understates the losses of a
# short position, and does the opposite for a long one, once prices move a lot over the holding period.
HOLD_SIMPLE_RETURNS = True
# The realised value `y` stored at time t is measured over [t, t + D]: it is only known at t + D.
# When True, the realised series used by the RV filter and by mean_bar is delayed by D so that only
# fully observed realised variance enters the trading decision (removes the look-ahead).
LAG_REALISED_BY_HORIZON = True


def _reindex_cols(df, cols):
    out = df.reindex(columns=cols)
    out.columns.names = df.columns.names
    return out


non_expired = {'15m': pd.to_timedelta('15min') / pd.to_timedelta('360D'),
               '30m': pd.to_timedelta('30min') / pd.to_timedelta('360D'),
               '1h': pd.to_timedelta('1h') / pd.to_timedelta('360D')}


def callback(study, trial) -> None:
    if trial.state != optuna.trial.TrialState.COMPLETE:
        return
    if study.best_trial.number == trial.number:
        if trial.user_attrs['target'] == 'RV':
            study.set_user_attr(key='lower_bound_atm', value=trial.user_attrs['lower_bound_atm'])
            study.set_user_attr(key='upper_bound_atm', value=trial.user_attrs['upper_bound_atm'])
        study.set_user_attr(key='threshold_filter', value=trial.user_attrs['threshold_filter'])
        study.set_user_attr(key='sharpe', value=trial.user_attrs['sharpe'])


def objective_daily(trial: optuna.trial.Trial, **kwargs) -> float:
    param = dict([('threshold_filter', trial.suggest_float(name='threshold_filter', low=0, high=1, step=.1))])
    data = kwargs['data']
    sharpe = 0
    if kwargs['target'] == 'RV':
        param.update(
            dict([('lower_bound_atm', trial.suggest_float(name='lower_bound_atm', low=np.log(-.1+LOW_ATM_MONEYNESS),
                                                          high=np.log(.1+LOW_ATM_MONEYNESS))),
                  ('upper_bound_atm', trial.suggest_float(name='upper_bound_atm', low=np.log(-.1+HIGH_ATM_MONEYNESS),
                                                          high=np.log(.1+HIGH_ATM_MONEYNESS)))]))
        option_chain_data = kwargs['option_chain_data']
        filter_signal = kwargs['filter_signal']
        svix = kwargs['svix']
        forecast_flat = data[['forecast']].droplevel(axis=1, level=0)
        if not forecast_flat.index.is_unique:
            forecast_flat = forecast_flat[~forecast_flat.index.duplicated(keep='last')]
        svix_dedup = svix
        if not svix.index.get_level_values('timestamp').is_unique:
            print(f"[objective_daily] WARNING: duplicate timestamp(s) in svix data "
                  f"for target={kwargs['target']!r} -- dropping duplicates (keep last).")
            svix_dedup = svix[~svix.index.duplicated(keep='last')]
        forecast_broadcast = forecast_flat.reindex(svix_dedup.index.get_level_values('timestamp'))
        forecast_broadcast.index = svix_dedup.index
        vrp = svix_dedup.sub(vrp_forecast(forecast_broadcast))
        markets = vrp.columns.get_level_values('market').unique().tolist()
        signals = (-1*np.sign(vrp)).groupby('aggregated', group_keys=False).apply(
            lambda x, y: lagged_signal(x.mul(y)), y=filter_signal.abs().gt(param['threshold_filter']).astype(int))
        atm_filter = \
            pl.col('moneyness').is_between(lower_bound=param['lower_bound_atm'], upper_bound=param['upper_bound_atm'])
        option_chain_data = option_chain_data.filter(atm_filter)
        option_chain_data = option_chain_data.filter(pl.len().over(['symbol', 'timestamp']) == 2)
        try:
            number_of_unique_straddles = option_chain_data.select(pl.col('symbol').n_unique()).collect().item()
        except pl.exceptions.ComputeError:
            raise optuna.TrialPruned()
        if number_of_unique_straddles == 0:
            raise optuna.TrialPruned()
        if number_of_unique_straddles > 0:
            active_count = signals.ne(0).sum(axis=1)
            straddles_per_horizon = \
                eligible_straddle_counts(option_chain_data, signals.columns.get_level_values('D').unique().tolist())
            signals = signals.div(signals.columns.get_level_values('D').map(straddles_per_horizon).to_numpy(), axis=1)
            signals = signals.div(active_count.replace(0, np.nan), axis=0).fillna(0)
            delta_weights = signals.groupby('aggregated', group_keys=False).apply(weight_changes)
            signals = \
                pl.from_pandas(signals.stack('market').reset_index()).with_columns(
                    pl.col('timestamp').cast(pl.Datetime('ms')),
                    pl.col('aggregated').cast(pl.Int64), pl.col('market').cast(pl.Int64)
                ).lazy()
            available_ds = signals.collect_schema().names()[3:]
            delta_weights = \
                pl.from_pandas(delta_weights.stack('market').reset_index()).with_columns(
                    pl.col('timestamp').cast(pl.Datetime('ms')),
                    pl.col('aggregated').cast(pl.Int64), pl.col('market').cast(pl.Int64)
                ).lazy()
            option_chain_data = option_chain_data.join(signals, on='timestamp', how='left')
            option_chain_data = option_chain_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
            option_chain_data = \
                option_chain_data.group_by(['symbol', 'aggregated', 'market', 'timestamp'], maintain_order=True)
            # straddle prices in USD(T) (Q_48)
            option_chain_data = option_chain_data.agg([pl.col('mid_usd').sum().alias('mid_price'),
                                                       pl.col('spread_usd').sum().alias('spread'),
                                                       (pl.col('fee_usd').sum() / pl.col('mid_usd').sum())
                                                       .alias('transaction_fees')]+
                                                      [pl.col(d).last() for d in available_ds] +
                                                      [pl.col(f'eligible_{d}').last() for d in available_ds])
            option_chain_data = \
                option_chain_data.with_columns(
                    [(pl.col('mid_price').log().diff().over(['symbol', 'aggregated', 'market'])).alias('returns'),
                                                (SPREAD_COST_SHARE * pl.col('spread') / pl.col('mid_price')).alias('basc_fees')])
            option_chain_data = option_chain_data.join(delta_weights, on=['aggregated', 'market', 'timestamp'],
                                                       how='left', suffix='_delta_weights')
            exprs = []
            for D in filter_signal.columns.get_level_values('D').unique().tolist():
                eligible = pl.col(f'eligible_{D}')
                exprs += [pl.when(eligible).then((pl.col('returns') * pl.col(D) - (pl.col('transaction_fees') *
                          pl.col(f'{D}_delta_weights')).abs()).fill_null(0)).alias(f'returns_tc_{D}'),
                          pl.when(eligible).then((pl.col('returns') * pl.col(D) - (pl.col('basc_fees') *
                          pl.col(f'{D}_delta_weights')).abs()).fill_null(0)).alias(f'returns_basc_{D}'),
                          pl.when(eligible).then(pl.col('returns') * pl.col(D)).alias(f'returns_{D}')]
            option_chain_data = option_chain_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
            option_chain_data = option_chain_data.with_columns(exprs)
            option_chain_data = \
                option_chain_data.drop(['returns', 'spread', 'transaction_fees', 'mid_price'] +
                                       filter_signal.columns.get_level_values('D').unique().tolist() +
                                       ['basc_fees'] +
                                       [f'{d}_delta_weights' for d in
                                        filter_signal.columns.get_level_values('D').unique().tolist()])
            option_chain_data = option_chain_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
            returns_cols = \
                [f'{prefix}_{D}' for D in filter_signal.columns.get_level_values('D').unique().tolist() for prefix in
                 ['returns', 'returns_tc', 'returns_basc']]
            option_chain_data = option_chain_data.group_by(['aggregated', 'market', 'timestamp'])
            option_chain_data = option_chain_data.agg([pl.col(c).mean().fill_null(0).alias(c) for c in returns_cols])
            option_chain_data = \
                option_chain_data.collect().to_pandas().set_index(['aggregated', 'market', 'timestamp'])
            option_chain_data = option_chain_data.unstack('market')
            option_chain_data = option_chain_data.dropna(how='all', axis=1)
            returns_cols = \
                pd.MultiIndex.from_product(
                    [[f'returns_{D}' for D in filter_signal.columns.get_level_values('D').unique().tolist()],
                     markets])
            returns = _reindex_cols(option_chain_data, returns_cols)
            returns_tc_cols = \
                pd.MultiIndex.from_product(
                    [[f'returns_tc_{D}' for D in filter_signal.columns.get_level_values('D').unique().tolist()],
                     markets])
            returns_tc = _reindex_cols(option_chain_data, returns_tc_cols)
            returns_basc_cols = \
                pd.MultiIndex.from_product(
                    [[f'returns_basc_{D}' for D in filter_signal.columns.get_level_values('D').unique().tolist()],
                     markets])
            returns_basc = _reindex_cols(option_chain_data, returns_basc_cols)
            returns = returns_table(returns, fees=None, underlying_name=underlying_name)
            returns_tc = returns_table(returns_tc, fees='transaction_fees', underlying_name=underlying_name)
            returns_basc = returns_table(returns_basc, fees='basc_fees', underlying_name=underlying_name)
            pnl = pd.concat([returns, returns_tc, returns_basc]).groupby(['aggregated', 'transaction_fees', 'spread'])
            sharpe = pnl.apply(lambda x: x.mean().div(x.std())).mean().mean()
        trial.set_user_attr(key='lower_bound_atm', value=(param['lower_bound_atm']))
        trial.set_user_attr(key='upper_bound_atm', value=(param['upper_bound_atm']))
    elif kwargs['target'] == 'returns':
        spot_data = kwargs['spot_data']
        forecast = data
        signals = np.sign(forecast)
        quantiles = forecast.abs().quantile(param['threshold_filter'])
        signal_filter = (forecast.abs().gt(quantiles, axis=1)).astype(int)
        signals = lagged_signal(signals.mul(signal_filter)).fillna(0)
        active_count = signals.ne(0).sum(axis=1)
        signals = signals.div(active_count.replace(0, np.nan), axis=0).fillna(0)
        delta_weights = weight_changes(signals)
        signals = signals.stack('market').reset_index().assign(aggregated='')
        signals = pl.from_pandas(signals).with_columns(
            pl.col('timestamp').cast(pl.Datetime('ms')), pl.col('aggregated'),
            pl.col('market').cast(pl.Int64)).lazy()
        delta_weights = delta_weights.stack('market').reset_index().assign(aggregated='')
        delta_weights = pl.from_pandas(delta_weights).with_columns(
            pl.col('timestamp').cast(pl.Datetime('ms')), pl.col('aggregated'),
            pl.col('market').cast(pl.Int64)).lazy()
        spot_data = spot_data.join(signals, on='timestamp', how='left')
        spot_data = spot_data.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
        spot_data = spot_data.group_by(['underlying_name', 'aggregated', 'market', 'timestamp'], maintain_order=True)
        spot_data = spot_data.agg([pl.col('returns').sum(), pl.col('basc_fees').last(),
                                   pl.col('transaction_fees').last()]+
                                  [pl.col(d).last() for d in forecast.columns.get_level_values('D').unique().tolist()])
        spot_data = spot_data.join(delta_weights, on=['aggregated', 'market', 'timestamp'], how='left',
                                   suffix='_delta_weights')
        exprs = []
        for D in data.columns.get_level_values('D').unique().tolist():
            exprs += pnl_expressions(
                return_col='returns',
                weight_col=D,
                delta_weight_col=f'{D}_delta_weights',
                transaction_fee_col='transaction_fees',
                basc_fee_col='basc_fees',
                D=D,
            )
        spot_data = spot_data.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
        spot_data = spot_data.with_columns(exprs)
        spot_data = spot_data.drop(['returns', 'transaction_fees']+data.columns.get_level_values('D').tolist() +
                                   ['basc_fees'] +
                                   [f'{d}_delta_weights' for d in data.columns.get_level_values('D').tolist()])
        spot_data = spot_data.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
        returns_cols = \
            [f'{prefix}_{D}' for D in data.columns.get_level_values('D').unique().tolist() for prefix in
             ['returns', 'returns_tc', 'returns_basc']]
        spot_data = spot_data.group_by(['aggregated', 'market', 'timestamp'])
        spot_data = spot_data.agg([pl.col(c).mean().alias(c) for c in returns_cols])
        spot_data = spot_data.collect().to_pandas().set_index(['aggregated', 'market', 'timestamp'])
        spot_data = spot_data.unstack('market')
        spot_data = spot_data.dropna(how='all', axis=1)
        markets = spot_data.columns.get_level_values('market').unique().tolist()
        returns_cols = \
            pd.MultiIndex.from_product([[f'returns_{D}' for D in data.columns.get_level_values('D').unique().tolist()],
                                        markets])
        returns = _reindex_cols(spot_data, returns_cols)
        returns_tc_cols = \
            pd.MultiIndex.from_product([[f'returns_tc_{D}' for D in
                                         data.columns.get_level_values('D').unique().tolist()], markets])
        returns_tc = _reindex_cols(spot_data, returns_tc_cols)
        returns_basc_cols = \
            pd.MultiIndex.from_product([[f'returns_basc_{D}' for D in
                                         data.columns.get_level_values('D').unique().tolist()], markets])
        returns_basc = _reindex_cols(spot_data, returns_basc_cols)
        returns = returns_table(returns, fees=None, underlying_name=underlying_name)
        returns_tc = returns_table(returns_tc, fees='transaction_fees', underlying_name=underlying_name)
        returns_basc = returns_table(returns_basc, fees='basc_fees', underlying_name=underlying_name)
        pnl = pd.concat([returns, returns_tc, returns_basc]).groupby(['aggregated', 'transaction_fees', 'spread'])
        sharpe = pnl.apply(lambda x: x.mean().div(x.std())).mean().mean()
    if not np.isfinite(sharpe):
        raise optuna.TrialPruned()
    trial.set_user_attr(key='sharpe', value=sharpe)
    trial.set_user_attr(key='threshold_filter', value=param['threshold_filter'])
    trial.set_user_attr(key='target', value=kwargs['target'])
    return trial.user_attrs['sharpe']


def vrp_forecast(forecast: pd.DataFrame) -> pd.DataFrame:
    """The annualised RV forecast in the units of the Crypto SVIX (volatility when VRP_IN_VOLATILITY)."""
    return np.sqrt(forecast.clip(lower=0)) if VRP_IN_VOLATILITY else forecast


def lagged_signal(x: pd.DataFrame) -> pd.DataFrame:
    """Signal usable at each bar (one-bar lag). With HOLD_FULL_DAY or HOLD_OVER_HORIZON the position is set from the
    signal of bar HOLD_SIGNAL_BAR and carried unchanged to the day's last bar."""
    x = x.shift()
    entry = HOLD_SIGNAL_BAR + 1
    start = entry + EXECUTION_LAG_BARS                      # first bar on which the position earns a return
    if HOLD_FULL_DAY or HOLD_OVER_HORIZON:
        if len(x) > start:
            x.iloc[start:] = np.tile(x.iloc[[entry]].to_numpy(), (len(x) - start, 1))
            x.iloc[:start] = 0
        elif len(x) > entry:
            x.iloc[:] = 0                                   # the day is too short to be filled
    elif EXECUTION_LAG_BARS:
        x = x.shift(EXECUTION_LAG_BARS)
    return x


def weight_changes(x: pd.DataFrame) -> pd.DataFrame:
    """Traded amount at each bar. With HOLD_FULL_DAY (and no multi-day holding) the position is closed on the day's
    last bar, so both the entry and the exit are charged."""
    delta = x.diff()
    if HOLD_FULL_DAY and not HOLD_OVER_HORIZON and len(x) > 1:
        delta.iloc[-1] = -x.iloc[-1].to_numpy()
    return delta


def horizon_weights(day_signals: pd.DataFrame, sign_history: list) -> pd.DataFrame:
    """First-moment strategy with overlapping tranches. `day_signals` holds today's held signal (columns (D, market)).
    The weight of a horizon is the average of the signs of the last HOLDING_DAYS[D] days; it changes once per day, at
    the entry bar, so the entering and the expiring tranche are netted before costs are charged."""
    entry = HOLD_SIGNAL_BAR + 1 + EXECUTION_LAG_BARS
    today_sign = day_signals.iloc[entry] if len(day_signals) > entry else day_signals.iloc[-1] * 0
    holding = day_signals.columns.get_level_values('D').map(HOLDING_DAYS).to_numpy()
    def average(history):
        out = pd.Series(0., index=day_signals.columns)
        for position, column in enumerate(day_signals.columns):
            recent = [s.get(column, 0.) for s in history[-int(holding[position]):]]
            out.iloc[position] = np.nansum(recent) / holding[position]
        return out
    weight_before = average(sign_history)
    sign_history.append(today_sign.fillna(0))
    del sign_history[:-max(HOLDING_DAYS.values())]
    weight_after = average(sign_history)
    weights = pd.DataFrame(np.tile(weight_before.to_numpy(), (len(day_signals), 1)), index=day_signals.index,
                           columns=day_signals.columns)
    weights.iloc[entry:] = weight_after.to_numpy()
    return weights


def naive_utc(timestamps):
    """Timestamps as timezone-naive UTC with nanosecond resolution (the pandas default), whatever they came in as.
    Nanoseconds are used on purpose: older pandas versions mishandle other resolutions in resample / Grouper."""
    timestamps = pd.to_datetime(timestamps)
    if isinstance(timestamps, pd.Series):
        if timestamps.dt.tz is not None:
            timestamps = timestamps.dt.tz_convert('UTC').dt.tz_localize(None)
    elif timestamps.tz is not None:
        timestamps = timestamps.tz_convert('UTC').tz_localize(None)
    return timestamps.astype('datetime64[ns]')


def paired_straddles(straddle_data: pl.LazyFrame) -> pd.DataFrame:
    """Today's straddles (both legs quoted at the bar), one row per straddle and bar, before any moneyness filter."""
    horizons = list(EXPIRY_WINDOWS)
    out = straddle_data.filter(pl.len().over(['symbol', 'timestamp']) == 2).group_by(['symbol', 'timestamp'])
    out = out.agg([pl.col('mid_price').sum(), pl.col('spread').sum(), pl.col('mid_usd').sum(),
                   # the straddle's fee: both legs' fees over the straddle price (Q_47)
                   (pl.col('fee_usd').sum() / pl.col('mid_usd').sum()).alias('transaction_fees'),
                   pl.col('moneyness').first(), pl.col('tau').first(), pl.col('underlying_price').first()] +
                  [pl.col(f'eligible_{D}').all() for D in horizons])
    return out.sort(['symbol', 'timestamp']).collect().to_pandas()


def straddle_delta(mid_usd: pd.DataFrame, spot: pd.DataFrame, tau: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    """Black-Scholes delta (r = 0) of a straddle per unit of underlying, 2 N(d1) - 1, with the volatility implied by
    the straddle price through the near-ATM approximation price = sqrt(2 / pi) S sigma sqrt(tau)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        root_tau = np.sqrt(tau.where(tau > 0))
        sigma = (mid_usd / (np.sqrt(2 / np.pi) * spot * root_tau)).clip(.05, 5.)
        d1 = (-k + .5 * sigma ** 2 * tau) / (sigma * root_tau)
    return pd.DataFrame(2 * norm.cdf(d1) - 1, index=mid_usd.index, columns=mid_usd.columns)


def horizon_hold_pnl(straddles: pd.DataFrame, signals: pd.DataFrame, tranches: list, lower_bound: float,
                     upper_bound: float, target: str, contract: dict = None, delta_hedge: bool = False,
                     capital: str = 'premium', diagnostics: list = None) -> pd.DataFrame:
    """Second-moment strategy with positions held over the forecasting horizon.
    A tranche is opened every day for each horizon D: the straddles inside the calibrated moneyness band and inside
    the expiry window of D at bar HOLD_SIGNAL_BAR, equally weighted, long or short according to the day's signal. It
    is closed HOLDING_DAYS[D] days later at the same bar. Open tranches are marked on every bar, including the move
    from the previous day's last quote to today's first one. The P&L of a horizon is the sum of its open tranches,
    each with weight 1 / HOLDING_DAYS[D]; every tranche keeps its own entry prices and weights, so overlapping
    tranches of the same contract are tracked separately (Q_53). Entry and exit each pay the transaction fee / the
    bid-ask spread. Prices are in USD(T) (inverse options converted with the underlying price).
    contract (Q_51, Q_52): dict(forecast_vol, filter), both indexed by bar with columns (D, market); adds the
    aggregated level CONTRACT_AGGREGATION, where each straddle is sold (bought) when its own implied volatility is
    above (below) the forecast volatility.
    delta_hedge (Q_50, Q_64): the delta of every straddle is hedged with the underlying at every bar (Black-Scholes
    delta at the straddle's implied volatility); the hedge P&L and, with transaction fees, its spot fees are added.
    capital (Q_54): 'premium' (returns on the premium) or 'margin' (a short straddle's returns on its premium plus
    the initial margin of its two legs).
    diagnostics (Q_59): a list to which one record per new tranche is appended.
    `tranches` is the list of open tranches; it is updated in place.
    Returns the bar-level P&L in the layout the rest of the script expects."""
    horizons = signals.columns.get_level_values('D').unique().tolist()
    markets = signals.columns.get_level_values('market').unique().tolist()
    aggregations = signals.index.get_level_values('aggregated').unique().tolist()
    all_aggregations = aggregations + ([CONTRACT_AGGREGATION] if contract is not None else [])
    bars = pd.DatetimeIndex(naive_utc(signals.index.get_level_values('timestamp').unique().sort_values()))
    signal_bar = HOLD_SIGNAL_BAR                            # the bar the decision is taken on
    fill_bar = signal_bar + EXECUTION_LAG_BARS              # the bar whose price the order is filled at
    entry = fill_bar + 1                                    # the first bar on which the position earns a return
    straddles = straddles.assign(timestamp=naive_utc(straddles['timestamp']))

    def wide(column):
        return straddles.pivot(index='timestamp', columns='symbol', values=column).reindex(bars)
    empty = pd.DataFrame(index=bars)
    mid = wide('mid_usd').where(lambda x: x > 0) if len(straddles) else empty
    spot = wide('underlying_price') if len(straddles) else empty
    delta = straddle_delta(mid, spot, wide('tau'), wide('moneyness')) if len(straddles) and delta_hedge else empty
    fee = {'tc': wide('transaction_fees') if len(straddles) else empty,
           'basc': (SPREAD_COST_SHARE * wide('spread') / wide('mid_price')) if len(straddles) else empty}
    columns = pd.MultiIndex.from_product([[f'{prefix}_{D}' for D in horizons
                                           for prefix in ['returns', 'returns_tc', 'returns_basc']], markets],
                                         names=[None, 'market'])
    pnl_today = dict([(a, pd.DataFrame(0., index=bars, columns=columns)) for a in all_aggregations])
    # the held signal of each aggregation at the entry bar, looked up by time (not by row position)
    entry_signal = dict()
    for a in aggregations:
        day_signal = signals.xs(a, level='aggregated')
        day_signal = day_signal[~day_signal.index.duplicated(keep='last')]
        day_signal.index = pd.DatetimeIndex(naive_utc(day_signal.index))
        day_signal = day_signal.reindex(bars)
        entry_signal[a] = day_signal.iloc[entry] if len(bars) > entry else day_signal.iloc[-1] * 0
    # ---- today's new tranches
    if len(bars) > entry and len(straddles):
        at_signal_bar = straddles[straddles['timestamp'] == bars[signal_bar]].set_index('symbol')
        in_band = at_signal_bar['moneyness'].between(lower_bound, upper_bound) & (at_signal_bar['mid_price'] > 0)
        if contract is not None:
            def at_signal(frame):
                frame = frame[~frame.index.duplicated(keep='last')].copy()
                frame.index = pd.DatetimeIndex(naive_utc(frame.index))
                return frame.reindex(bars).iloc[signal_bar]
            forecast_vol, contract_filter = at_signal(contract['forecast_vol']), at_signal(contract['filter'])
            with np.errstate(invalid='ignore', divide='ignore'):
                own_iv = at_signal_bar['mid_usd'] / (np.sqrt(2 / np.pi) * at_signal_bar['underlying_price']
                                                     * np.sqrt(at_signal_bar['tau']))
        for D in horizons:
            symbols = at_signal_bar.index[in_band & at_signal_bar[f'eligible_{D}'].astype(bool)].tolist()
            fill_mid = mid.reindex(columns=symbols).iloc[fill_bar]
            symbols = fill_mid.index[fill_mid.notna()].tolist()   # no quote at the fill bar: not traded
            signs = dict([((a, m), float(entry_signal[a][(D, m)])) for a in aggregations for m in markets])
            signs = dict([(key, 0. if np.isnan(value) else value) for key, value in signs.items()])
            if contract is not None and symbols:
                for m in markets:
                    level, active = forecast_vol.get((D, m), np.nan), contract_filter.get((D, m), 0)
                    sign = -np.sign(own_iv.reindex(symbols) - level) * (0 if pd.isna(active) else active)
                    signs[(CONTRACT_AGGREGATION, m)] = sign.fillna(0.)
            if len(symbols) == 0 or not any(np.any(np.asarray(v) != 0) for v in signs.values()):
                continue
            entry_mid = mid.reindex(columns=symbols).iloc[fill_bar]
            k_fill = at_signal_bar['moneyness'].reindex(symbols)
            spot_fill = spot.reindex(columns=symbols).iloc[fill_bar]
            if capital == 'margin':
                otm_call, otm_put = np.maximum(np.exp(k_fill) - 1, 0), np.maximum(1 - np.exp(k_fill), 0)
                margin = spot_fill * (np.maximum(MARGIN_SHORT[0] - otm_call, MARGIN_SHORT[1]) +
                                      np.maximum(MARGIN_SHORT[0] - otm_put, MARGIN_SHORT[1]))
                short_scale = entry_mid / (entry_mid + margin)
            else:
                short_scale = pd.Series(1., index=symbols)
            tranches.append(dict(D=D, symbols=symbols, signs=signs, last_mid=None, new=True, entry_mid=entry_mid,
                                 short_scale=short_scale, last_spot=None, last_delta=None,
                                 exit_time=bars[fill_bar] + pd.Timedelta(days=HOLDING_DAYS[D]),
                                 entry_fee=dict([(name, fee[name].reindex(columns=symbols).iloc[entry])
                                                 for name in fee])))
            if diagnostics is not None:
                straddle_rows = at_signal_bar.loc[symbols]
                for (a, m), sign in signs.items():
                    sign = np.asarray(sign, dtype=float) * np.ones(len(symbols))
                    diagnostics.append(dict(
                        timestamp=bars[fill_bar], D=D, aggregated=a, market=m, n_straddles=len(symbols),
                        long_share=np.mean(sign > 0), short_share=np.mean(sign < 0),
                        premium_usd=float(straddle_rows['mid_usd'].mean()),
                        abs_moneyness=float(straddle_rows['moneyness'].abs().mean()),
                        days_to_expiry=float(straddle_rows['tau'].mean() * 360),
                        relative_spread=float((straddle_rows['spread'] / straddle_rows['mid_price']).mean()),
                        turnover=2 * np.mean(np.abs(sign)) / HOLDING_DAYS[D]))
    # ---- mark every open tranche on today's bars
    for tranche in list(tranches):
        D, symbols, weight = tranche['D'], tranche['symbols'], 1. / HOLDING_DAYS[tranche['D']]
        prices = mid.reindex(columns=symbols)
        cost = dict([(name, pd.DataFrame(0., index=bars, columns=symbols)) for name in fee])
        hedge = pd.DataFrame(0., index=bars, columns=symbols)
        hedge_cost = pd.DataFrame(0., index=bars, columns=symbols)
        closed = False
        if delta_hedge:
            spots = spot.reindex(columns=symbols).ffill()
            deltas = delta.reindex(columns=symbols).ffill()
        if tranche['new']:
            filled = prices.ffill()
            returns = filled.diff().div(tranche['entry_mid'], axis=1) if HOLD_SIMPLE_RETURNS \
                else np.log(filled).diff()
            returns.iloc[:entry] = np.nan                       # the position starts at the signal bar's price
            for name in fee:
                entry_fee = tranche['entry_fee'][name]
                cost[name].iloc[entry] = entry_fee.fillna(entry_fee.mean()).fillna(0.).to_numpy(dtype=float)
            if delta_hedge:
                hedge = (-deltas.shift() * spots.diff()).div(tranche['entry_mid'], axis=1)
                hedge.iloc[:entry] = 0.
                trades = deltas.diff().abs()
                trades.iloc[:entry] = 0.
                # the hedge is set at the fill bar and rebalanced at every bar from the entry bar on
                trades.iloc[entry] = deltas.iloc[fill_bar].abs() + (deltas.iloc[entry] - deltas.iloc[fill_bar]).abs()
                hedge_cost = (trades * spots * BINANCE_TF).div(tranche['entry_mid'], axis=1).fillna(0.)
            tranche['new'] = False
        else:
            previous = pd.DataFrame([tranche['last_mid'].reindex(symbols)],
                                    index=[bars[0] - pd.Timedelta(milliseconds=1)])
            filled = pd.concat([previous, prices]).ffill()
            returns = filled.diff().iloc[1:].div(tranche['entry_mid'], axis=1) if HOLD_SIMPLE_RETURNS \
                else np.log(filled).diff().iloc[1:]
            exit_position = int(bars.searchsorted(tranche['exit_time']))
            if delta_hedge:
                previous_spot = pd.DataFrame([tranche['last_spot']], index=previous.index)
                previous_delta = pd.DataFrame([tranche['last_delta']], index=previous.index)
                spots_all = pd.concat([previous_spot, spots]).ffill()
                deltas_all = pd.concat([previous_delta, deltas]).ffill()
                hedge = (-deltas_all.shift() * spots_all.diff()).iloc[1:].div(tranche['entry_mid'], axis=1)
                trades = deltas_all.diff().abs().iloc[1:]
            if exit_position < len(bars):                       # the tranche is closed today
                exit_position = max(exit_position, 0)
                returns.iloc[exit_position + 1:] = np.nan
                for name in fee:
                    fees_now = fee[name].reindex(columns=symbols).ffill().iloc[exit_position]
                    fees_now = fees_now.fillna(tranche['entry_fee'][name])
                    if HOLD_SIMPLE_RETURNS:                     # the exit cost in units of the entry price
                        fees_now = fees_now * (filled.iloc[exit_position + 1] / tranche['entry_mid'])
                    cost[name].iloc[exit_position] = fees_now.fillna(0.).to_numpy(dtype=float)
                if delta_hedge:
                    hedge.iloc[exit_position + 1:] = 0.
                    trades.iloc[exit_position + 1:] = 0.
                    trades.iloc[exit_position] = deltas_all.iloc[exit_position].abs()   # the hedge is unwound
                closed = True
            if delta_hedge:
                hedge_cost = (trades * spots * BINANCE_TF).div(tranche['entry_mid'], axis=1).fillna(0.)
        returns = returns.fillna(0.)
        hedge = hedge.fillna(0.)
        for (a, m), sign in tranche['signs'].items():
            sign = sign.reindex(symbols).fillna(0.) if isinstance(sign, pd.Series) else \
                pd.Series(float(sign), index=symbols)
            if not (sign != 0).any():
                continue
            # a short straddle's return on the capital it ties up (Q_54)
            scale = sign.where(sign >= 0, sign * tranche['short_scale'].reindex(symbols).fillna(1.))
            size = scale.abs()
            gross = weight * (returns + hedge).mul(scale, axis=1).mean(axis=1)
            pnl_today[a][(f'returns_{D}', m)] += gross
            pnl_today[a][(f'returns_tc_{D}', m)] += gross - weight * (cost['tc'] + hedge_cost).mul(size, axis=1).mean(axis=1)
            pnl_today[a][(f'returns_basc_{D}', m)] += gross - weight * cost['basc'].mul(size, axis=1).mean(axis=1)
        tranche['last_mid'] = filled.iloc[-1]
        if delta_hedge:
            tranche['last_spot'] = spots.iloc[-1]
            tranche['last_delta'] = deltas.iloc[-1]
        if closed:
            tranches.remove(tranche)
    out = pd.concat(pnl_today, names=['aggregated', 'timestamp'])
    out['target'] = target
    return out.set_index('target', append=True).reorder_levels(['aggregated', 'target', 'timestamp'])


def expiry_eligibility_expressions() -> list:
    """One boolean column per horizon D: True when the option's days to expiry fall in EXPIRY_WINDOWS[D]. When
    positions are held over the horizon, the option must also outlive the holding period."""
    days_to_expiry = pl.col('tau').mul(360).round(6)
    out = []
    for D, (low, high) in EXPIRY_WINDOWS.items():
        if HOLD_OVER_HORIZON:
            low = max(low, HOLDING_DAYS[D] + MIN_DAYS_TO_EXPIRY_AT_EXIT)
        out.append(days_to_expiry.is_between(lower_bound=low, upper_bound=high, closed='left').alias(f'eligible_{D}'))
    return out


def eligible_straddle_counts(straddles: pl.LazyFrame, horizons: list) -> dict:
    """Number of distinct straddles eligible for each horizon D (NaN when there is none)."""
    counts = straddles.group_by('symbol').agg([pl.col(f'eligible_{D}').any() for D in horizons])
    counts = counts.select([pl.col(f'eligible_{D}').sum() for D in horizons]).collect()
    if counts.height == 0:
        return dict([(D, np.nan) for D in horizons])
    counts = counts.row(0, named=True)
    return dict([(D, float(counts[f'eligible_{D}']) if counts[f'eligible_{D}'] else np.nan) for D in horizons])


def pnl_expressions(return_col: str, weight_col: str, delta_weight_col: str,
                    transaction_fee_col: str, basc_fee_col: str, D: str):
    gross = pl.col(return_col) * pl.col(weight_col)
    # a bar with no trade (or no fee quote) costs nothing; it must not blank the P&L of a position carried into it
    tf_cost = (pl.col(transaction_fee_col) * pl.col(delta_weight_col)).abs().fill_null(0)
    basc_cost = (pl.col(basc_fee_col) * pl.col(delta_weight_col)).abs().fill_null(0)
    return [(gross - tf_cost).fill_null(0).alias(f'returns_tc_{D}'),
            (gross - basc_cost).fill_null(0).alias(f'returns_basc_{D}'), gross.alias(f'returns_{D}')]


def return_straddle_table(data: pl.DataFrame, freq: str, underlying_price: pl.DataFrame, **kwargs) -> pl.DataFrame:
    non_expired_filter = pl.col('tau').ge(non_expired[freq])
    straddle_data = data.with_columns(pl.col('symbol').str.replace(r"-(C|P)$", "").alias('symbol'))
    straddle_data = straddle_data.sort(['symbol', 'type', 'timestamp'])
    straddle_data = \
        straddle_data.group_by_dynamic(index_column='timestamp', group_by=['symbol', 'type'], every=freq).last()
    straddle_data = straddle_data.sort(['symbol', 'type', 'timestamp'])
    straddle_data = (
        straddle_data.with_columns((((pl.col('spread').shift().add(pl.col('spread'))).mul(.5))
                                    .over(['symbol', 'type']))))
    straddle_data = straddle_data.filter(non_expired_filter)
    straddle_data = straddle_data.with_columns(expiry_eligibility_expressions())
    straddle_data = straddle_data.join(underlying_price.lazy(), on='timestamp', how='left')
    ratio = straddle_data.select((pl.col('mid_price') / pl.col('underlying_price')).median()).collect().item()
    coin = ratio is not None and ratio < COIN_QUOTE_THRESHOLD
    mid_usd = pl.col('mid_price') * (pl.col('underlying_price') if coin else 1.)
    fee_usd = pl.min_horizontal(pl.lit(DERIBIT_OPTION_FEE_CAP) * mid_usd,
                                pl.lit(DERIBIT_OPTION_FEE_UNDERLYING) * pl.col('underlying_price'))
    straddle_data = straddle_data.with_columns([
        mid_usd.alias('mid_usd'), fee_usd.alias('fee_usd'), (fee_usd / mid_usd).alias('transaction_fees'),
        (pl.col('spread') * mid_usd / pl.col('mid_price')).alias('spread_usd'),
        (.5*(pl.col('spread')+pl.col('spread').shift().over(['symbol', 'type'])) /
         pl.col('mid_price')).alias('basc_fees')])
    return straddle_data


def return_spot_table(data: pl.DataFrame) -> pl.DataFrame:
    spot_data = data
    spot_data = spot_data.with_columns(pl.col('timestamp').cast(pl.Datetime(time_unit='ms')))
    spot_data = spot_data.select([pl.col('symbol').alias('underlying_name'), pl.col('spreads[0]'), pl.col('timestamp'),
                                  pl.col('mid_price[0]')])
    spot_data = spot_data.with_columns(pl.col('spreads[0]').alias('spread'),
                                       pl.col('mid_price[0]').alias('mid_price'),
                                       pl.col('mid_price[0]').log().diff().alias('returns'))
    spot_data = spot_data.sort('timestamp')
    spot_data = \
        spot_data.group_by_dynamic(index_column='timestamp', every=TRADING_FREQ.replace('in', ''),
                                   group_by='underlying_name').agg(pl.col('spread').last(),
                                                                   pl.col('mid_price').last(),
                                                                   pl.col('returns').sum())
    spot_data = spot_data.sort('timestamp')
    spot_data = spot_data.with_columns([pl.lit(BINANCE_TF).alias('transaction_fees'),          # one-way (Q_46)
                                        (SPREAD_COST_SHARE * .5*(pl.col('spread')+pl.col('spread').shift()) /
                                         pl.col('mid_price')).alias('basc_fees')])
    return spot_data


def return_underlying_price_table(data: pl.DataFrame) -> pl.DataFrame:
    out = data.with_columns(pl.col('timestamp').cast(pl.Datetime(time_unit='ms')))
    out = out.select([pl.col('timestamp'), pl.col('mid_price[0]').alias('underlying_price')])
    return out.sort('timestamp')


def make_filter(data, **kwargs) -> pd.DataFrame:
    if target == 'RV':
        mean_bar = kwargs['mean_bar'].droplevel(level=0, axis=1)
        filter = data[['forecast']].subtract(data[['values']].rename(columns={'values': 'forecast'}, level=0).shift())
        filter = filter.droplevel(level=0, axis=1)
        filter = filter.div(mean_bar)
    return filter


def returns_table(data, fees, underlying_name):
    markets = data.columns.get_level_values('market').unique().tolist()
    D = data.columns.get_level_values(0).unique().str.split('_').str[-1].tolist()
    cols = pd.MultiIndex.from_product([[underlying_name], D, markets], names=['underlying_name', 'D', 'market'])
    data.columns = cols
    data = data.dropna()
    if fees == 'transaction_fees':
        data = data.assign(transaction_fees=1, spread=0).set_index(['transaction_fees', 'spread'], append=True)
    elif fees == 'basc_fees':
        data = data.assign(transaction_fees=0, spread=1).set_index(['transaction_fees', 'spread'], append=True)
    else:
        data = data.assign(transaction_fees=0, spread=0).set_index(['transaction_fees', 'spread'], append=True)
    return data


def pair_label(pair: str) -> str:
    """Display name of a pair in the tables: BTCUSDT -> BTC/USDT."""
    return pair[:-len('USDT')] + '/USDT' if pair.endswith('USDT') and '/' not in pair else pair


########################################################################################################################
## Tables of the paper
########################################################################################################################
PAPER_PAIRS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']
PAPER_HORIZONS = ['1D', '1W', '1M']
PAPER_REGIMES = ['all', 'low', 'normal', 'high']           # 'all': unconditional
# strategy -> (target, aggregated): first moment, second moment on aggregated and on non-aggregated Crypto SVIX
PAPER_STRATEGIES = {'first': ('returns', ''), 'second': ('RV', '1'), 'second_non_aggregated': ('RV', '0'),
                    'second_contract': ('RV', str(CONTRACT_AGGREGATION))}
# statistic -> (title in the panel, decimals, scale, X^(S,O) shown as the change relative to X^S)
PAPER_STATISTICS = {'mean_pnl': (r'Daily mean P\&L (\%)', 3, 100., True),
                    'sharpe': ('Sharpe ratio', 2, 1., True),
                    'proba_sharpe': ('Probabilistic Sharpe ratio', 2, 1., False)}
PAPER_TABLE_HEADER = (r'\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\renewcommand{\arraystretch}{1.15}'
                      r'\setlength{\tabcolsep}{4.8pt}')
PSR_BOLD = .95                                              # PSR above this (after rounding) in bold


def _aggregated_key(target: str, value) -> str:
    """The 'aggregated' level as a string: '' for returns, '0' or '1' for RV, whatever its dtype after reshaping."""
    if target == 'returns':
        return ''
    return str(int(float(value)))


def align_markets(frame: pd.DataFrame) -> pd.DataFrame:
    """Keeps, for every column group that differs only by market, the days on which both markets have a P&L."""
    levels = [i for i, name in enumerate(frame.columns.names) if name != 'market']
    present = frame.notna()
    common = present.T.groupby(level=levels).transform('all').T
    return frame.where(common)


def paper_pnl_statistics(pnl: dict, pnl_long: pd.DataFrame) -> pd.DataFrame:
    """Daily mean P&L, annualized Sharpe ratio and probabilistic Sharpe ratio of every (target, aggregated,
    transaction_fees, spread, underlying_name, D, market), unconditional (vol_regime 'all') and by volatility regime,
    computed exactly as the other tables of this script: the unconditional statistics from the daily P&L, the
    conditional ones from the daily P&L merged with the regime of its D-day window, the conditional Sharpe ratio
    annualized with regime_annualisation. Values are not rounded."""
    keys = ['target', 'aggregated', 'transaction_fees', 'spread', 'vol_regime', 'underlying_name', 'D', 'market']
    frames = []
    levels = ['aggregated', 'target', 'transaction_fees', 'spread']
    for target in ['returns', 'RV']:
        wide = pnl[target].droplevel(0, 1)
        group = wide.groupby(level=levels)
        mean, std = group.mean(), group.std()
        stats = pd.concat({'mean_pnl': mean, 'sharpe': mean.div(std).mul(360 ** .5),
                           'proba_sharpe': probabilistic_sharpe_ratio(pnl=pnl[target])}, names=['statistic'])
        stats = stats.stack(['underlying_name', 'D', 'market'], future_stack=True).rename('value').reset_index()
        frames.append(stats.assign(vol_regime='all'))
    group_keys = ['aggregated', 'target', 'transaction_fees', 'spread', 'vol_regime', 'D', 'underlying_name', 'market']
    for target in ['returns', 'RV']:
        long = pnl_long[pnl_long['target'] == target]
        group = long.groupby(group_keys, dropna=False)['returns']
        mean, std, count = group.mean(), group.std(), group.count()
        sharpe = mean.div(std).mul(regime_annualisation(count))
        proba = probabilistic_sharpe_ratio(long, vol_regime=True)
        proba = proba.stack(['underlying_name', 'market'], future_stack=True)
        proba = proba.reorder_levels(group_keys)
        stats = pd.concat({'mean_pnl': mean, 'sharpe': sharpe, 'proba_sharpe': proba}, names=['statistic'])
        frames.append(stats.rename('value').reset_index())
    stats = pd.concat(frames, ignore_index=True)
    stats['vol_regime'] = stats['vol_regime'].astype(str).str.replace(r'\\textit\{(.*)\}', r'\1', regex=True).str.lower()
    stats['aggregated'] = [_aggregated_key(t, a) for t, a in zip(stats['target'], stats['aggregated'])]
    stats['D'] = stats['D'].astype(str).str.upper()
    stats['market'] = stats['market'].astype(int)
    stats['transaction_fees'] = stats['transaction_fees'].astype(int)
    stats['spread'] = stats['spread'].astype(int)
    return stats.set_index(['statistic'] + keys)['value'].sort_index()


def _paper_value(value, decimals: int, bold: bool = False, math: bool = True, sign: bool = False) -> str:
    if value is None or pd.isna(value):
        return 'NaN'
    text = f'{value:+.{decimals}f}' if sign else f'{value:.{decimals}f}'
    if bold:
        return rf'$\mathbf{{{text}}}$'
    return f'${text}$' if math else text


def paper_pnl_panel(stats: pd.Series, statistic: str, target: str, aggregated, fees: tuple, title: str) -> str:
    """One panel of the P&L tables of the paper: a row per (pair, horizon); for the unconditional sample and each
    volatility regime, X^S and X^(S,O). X^(S,O) is the change relative to X^S (+ sign, bold when positive) for the mean
    P&L and the Sharpe ratio, the level (bold above PSR_BOLD) for the PSR. The change is computed before rounding, so
    X^S plus the change can differ from the rounded X^(S,O) by one unit of the last decimal."""
    _, decimals, scale, as_change = PAPER_STATISTICS[statistic]

    def get(pair, D, regime, market):
        try:
            value = stats.loc[(statistic, target, aggregated, *fees, regime, pair, D, market)]
        except KeyError:
            return np.nan
        return value * scale

    lines = [r'\begin{tabular}{ll|rr|rr|rr|rr}', r'\toprule', rf'\multicolumn{{10}}{{c}}{{{title}}} \\', r'\midrule',
             r' &  & \multicolumn{2}{c|}{Unconditional} & \multicolumn{6}{c}{Conditional} \\',
             r' &  & \multicolumn{2}{c|}{} & ' + ' & '.join(
                 rf'\multicolumn{{2}}{{c{"|" if regime != PAPER_REGIMES[-1] else ""}}}{{\textit{{{regime}}}}}'
                 for regime in PAPER_REGIMES[1:]) + r' \\',
             r' &  & ' + ' & '.join([r'$X^S$ & $X^{(S,O)}$'] * len(PAPER_REGIMES)) + r' \\', r'\midrule']
    for i_pair, pair in enumerate(PAPER_PAIRS):
        if i_pair:
            lines.append(r' \cmidrule{2-10}')
        for i_D, D in enumerate(PAPER_HORIZONS):
            cells = []
            for regime in PAPER_REGIMES:
                x_s, x_so = get(pair, D, regime, 0), get(pair, D, regime, 1)
                if as_change:
                    change = x_so - x_s
                    cells += [_paper_value(x_s, decimals),
                              _paper_value(change, decimals, bold=round(change, decimals) > 0,
                                           sign=round(change, decimals) > 0)]
                else:
                    cells += [_paper_value(x, decimals, bold=round(x, decimals) > PSR_BOLD if pd.notna(x) else False,
                                           math=False) for x in (x_s, x_so)]
            label = pair_label(pair) if i_D == 0 else ''
            lines.append(f'{label} & \\textit{{{D.lower()}}} & ' + ' & '.join(cells) + r' \\')
    lines += [r' \bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def write_paper_pnl_tables(pnl: dict, pnl_long: pd.DataFrame, folder: str, fee_variants: list) -> None:
    """The P&L tables of the paper, ready to \\input inside a table environment (the captions are in the paper):
    {statistic}_panels{fee}.tex: first-moment strategy in Panel A, second-moment strategy on aggregated Crypto SVIX in
                                 Panel B (mean_pnl_panels.tex, sharpe_panels.tex and proba_sharpe_panels.tex);
    {statistic}_second_moment_non_aggregated{fee}.tex: second-moment strategy on non-aggregated Crypto SVIX.
    fee is '' (no transaction cost, the tables of the paper), '_tf' (transaction fees) or '_basc' (bid-ask spread)."""
    stats = paper_pnl_statistics(pnl, pnl_long)
    first, second, non_aggregated = (PAPER_STRATEGIES[k] for k in ['first', 'second', 'second_non_aggregated'])
    for tf_flag, spread_flag, fee_suffix in fee_variants:
        fees = (tf_flag, spread_flag)
        for statistic, (title, _, _, _) in PAPER_STATISTICS.items():
            panels = [paper_pnl_panel(stats, statistic, *first, fees,
                                      f'Panel A: {title} of the first-moment strategy'),
                      paper_pnl_panel(stats, statistic, *second, fees,
                                      f'Panel B: {title} of the second-moment strategy')]
            outputs = [(f'{statistic}_panels{fee_suffix}.tex',
                        PAPER_TABLE_HEADER + '\n' + '\n\n\\vspace{1em}\n\n'.join(panels) + '\n'),
                       (f'{statistic}_second_moment_non_aggregated{fee_suffix}.tex',
                        PAPER_TABLE_HEADER + '\n' + paper_pnl_panel(stats, statistic, *non_aggregated, fees, title)
                        + '\n')]
            contract = PAPER_STRATEGIES['second_contract']
            if (stats.index.get_level_values('aggregated') == contract[1]).any():      # --signal contract
                outputs.append((f'{statistic}_second_moment_contract{fee_suffix}.tex',
                                PAPER_TABLE_HEADER + '\n' + paper_pnl_panel(stats, statistic, *contract, fees, title)
                                + '\n'))
            for name, text in outputs:
                with open(f'{folder}/{name}', 'w') as file:
                    file.write(text)
    print(f'Tables of the paper (mean P&L, Sharpe and probabilistic Sharpe ratios) written to {folder}', flush=True)


SHARPE_TARGET_LABELS = {'returns': 'First', 'RV': 'Second'}   # first column (Moment) of the Sharpe tables


def sharpe_table_latex(table: pd.DataFrame) -> str:
    """A Sharpe or probabilistic Sharpe table as a LaTeX tabular (booktabs and multirow packages).
    table: rows indexed by (target, D) or (target, vol_regime, D), labels already formatted (\\textit{1d}); columns
    indexed by (underlying_name, market); cells are LaTeX strings (already formatted, e.g. bold) or numbers (printed
    with two decimals; missing values as NaN). The header shows the pairs and the markets only, so the file compiles
    as is (no pandas index names, whose underscores are not valid LaTeX); the first column is headed Moment (on the
    row of the markets) and the targets are written First (returns) and Second (RV)."""
    def cell(value):
        if isinstance(value, str):
            return value
        return 'NaN' if pd.isna(value) else f'{value:.2f}'
    n_index = table.index.nlevels
    pairs = list(dict.fromkeys(table.columns.get_level_values('underlying_name')))
    n_columns = n_index + table.shape[1]
    lines = [r'\begin{tabular}{' + 'l' * n_index + 'r' * table.shape[1] + '}', r'\toprule']
    header, rules, position = [], [], n_index + 1
    for pair in pairs:
        width = int((table.columns.get_level_values('underlying_name') == pair).sum())
        header.append(rf'\multicolumn{{{width}}}{{c}}{{{pair_label(pair)}}}')
        rules.append(rf'\cmidrule(lr){{{position}-{position + width - 1}}}')
        position += width
    lines.append(' & ' * n_index + ' & '.join(header) + r' \\')
    lines.append(' '.join(rules))
    lines.append('Moment' + ' & ' * n_index + ' & '.join(table.columns.get_level_values('market')) + r' \\')
    lines.append(r'\midrule')
    rows = list(table.index)
    for i, (key, values) in enumerate(zip(rows, table.to_numpy(dtype=object))):
        labels = []
        for level in range(n_index):
            first_of_group = i == 0 or rows[i - 1][:level + 1] != key[:level + 1]
            if level < n_index - 1 and first_of_group:
                size = sum(1 for other in rows if other[:level + 1] == key[:level + 1])
                label = SHARPE_TARGET_LABELS.get(key[level], key[level]) if level == 0 else key[level]
                labels.append(rf'\multirow[t]{{{size}}}{{*}}{{{label}}}')
            elif level < n_index - 1:
                labels.append('')
            else:
                labels.append(str(key[level]))
        if i > 0:
            # rule above a new group: across the whole table for a new target, from the regime column otherwise
            changed = next((level for level in range(n_index - 1) if rows[i - 1][level] != key[level]), None)
            if changed is not None:
                lines.append(rf'\cline{{{changed + 1}-{n_columns}}}')
        lines.append(' & '.join(labels + [cell(value) for value in values]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def probabilistic_sharpe_ratio(pnl, benchmark=0.0, periods_per_year=360, vol_regime= False):
    if not vol_regime:
        pnl = pnl.droplevel(0, 1).groupby(['aggregated', 'target', 'transaction_fees', 'spread'])
    else:
        pnl = pnl.set_index(
            ['aggregated', 'target', 'transaction_fees', 'spread', 'vol_regime', 'timestamp', 'D', 'underlying_name',
             'market'])['returns'].unstack(['underlying_name', 'market']).droplevel(-2, 0)
        pnl = pnl.groupby(['aggregated', 'target', 'transaction_fees', 'spread', 'vol_regime', 'D'])
    sr = pnl.mean() / pnl.std(ddof=1)
    n = pnl.count()
    n = n.where(n >= 3, np.nan)
    benchmark_periodic = benchmark / np.sqrt(periods_per_year)
    skew = pnl.skew()
    kurt = pnl.agg(lambda x: x.kurtosis())
    denominator = np.sqrt(1 - skew * sr + ((kurt + 2) / 4) * sr ** 2)
    denominator = denominator.where((denominator > 0) & np.isfinite(denominator), np.nan)
    z = (sr - benchmark_periodic).mul(np.sqrt(n - 1)) / denominator
    return z.apply(norm.cdf)


def regime_annualisation(n_days: pd.DataFrame, periods_per_year: int = 360) -> pd.DataFrame:
    """Annualisation factor of a regime-conditional Sharpe ratio: sqrt(periods_per_year * p), where p is the share
    of the strategy's days that fall in the regime (days in the cell / days of that strategy over all regimes)."""
    other_levels = [name for name in n_days.index.names if name != 'vol_regime']
    share = n_days / n_days.groupby(level=other_levels, dropna=False).transform('sum')
    return (periods_per_year * share) ** .5


def add_combined_costs(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds the P&L net of both transaction fees and spread-crossing costs (transaction_fees = spread = 1, Q_49).
    Both costs are subtracted linearly from the same gross P&L, so net of both = net of fees + net of spread - gross."""
    levels = ['transaction_fees', 'spread']
    names = list(frame.index.names)
    keep = ~((frame.index.get_level_values('transaction_fees') == 1) & (frame.index.get_level_values('spread') == 1))
    frame = frame[keep]
    try:
        gross, fees, spread = (frame.xs(key, level=levels) for key in [(0, 0), (1, 0), (0, 1)])
    except KeyError:
        return frame
    both = pd.concat({(1, 1): fees + spread - gross}, names=levels).reorder_levels(names)
    return pd.concat([frame, both]).sort_index()


def block_bootstrap_index(n: int, block: int, draws: int, rng) -> np.ndarray:
    """Row indices of `draws` moving-block bootstrap samples of length n."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block, 0) + 1, size=(draws, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]


def newey_west_t(x: np.ndarray, lags: int) -> float:
    """t-statistic of the mean of x with a Newey-West (Bartlett) variance."""
    n = len(x)
    if n < 10:
        return np.nan
    u = x - x.mean()
    variance = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return x.mean() / np.sqrt(variance / n) if variance > 0 else np.nan


SHARPE_BOOTSTRAP_DRAWS = 999


def write_sharpe_inference(pnl: dict, folder: str, fee_variants: list, periods_per_year: int = 360) -> None:
    """Q_56, Q_58: for every strategy, pair and horizon, the annualized Sharpe ratios of X^S and X^(S,O), the
    Newey-West t-statistic of the mean daily P&L (lags: the holding period, which covers the overlap of the
    tranches), and the 95% moving-block bootstrap interval and two-sided p-value of the difference
    SR(X^(S,O)) - SR(X^S), both computed on the days where both trade, with the same blocks (paired; blocks of the
    holding period, at least 5 days)."""
    rng = np.random.default_rng(123)
    records = []
    for target, frame in pnl.items():
        wide = frame.droplevel(0, axis=1)
        for (aggregated, _, tf, sp), g in wide.groupby(level=['aggregated', 'target', 'transaction_fees', 'spread']):
            g = g.droplevel(['aggregated', 'target', 'transaction_fees', 'spread'])
            for pair in g.columns.get_level_values('underlying_name').unique():
                for D in g[pair].columns.get_level_values('D').unique():
                    if (D, 0) not in g[pair].columns or (D, 1) not in g[pair].columns:
                        continue
                    both = g[pair][[(D, 0), (D, 1)]].dropna()
                    if len(both) < 30:
                        continue
                    x0, x1 = both[(D, 0)].to_numpy(), both[(D, 1)].to_numpy()
                    sr = lambda x: np.mean(x, axis=-1) / np.std(x, axis=-1, ddof=1) * np.sqrt(periods_per_year)
                    block = max(5, HOLDING_DAYS.get(str(D).upper(), 1))
                    index = block_bootstrap_index(len(both), block, SHARPE_BOOTSTRAP_DRAWS, rng)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        difference = sr(x1[index]) - sr(x0[index])
                    difference = difference[np.isfinite(difference)]
                    records.append(dict(
                        target=target, aggregated=_aggregated_key(target, aggregated), transaction_fees=int(tf),
                        spread=int(sp), underlying_name=pair, D=str(D).upper(), n_days=len(both), SR_S=sr(x0),
                        SR_SO=sr(x1), t_S=newey_west_t(x0, block), t_SO=newey_west_t(x1, block),
                        SR_difference=sr(x1) - sr(x0),
                        ci_low=np.quantile(difference, .025) if len(difference) else np.nan,
                        ci_high=np.quantile(difference, .975) if len(difference) else np.nan,
                        p_value=min(1., 2 * min(np.mean(difference <= 0), np.mean(difference >= 0)))
                        if len(difference) else np.nan))
    table = pd.DataFrame(records)
    table.to_csv(f'{folder}/sharpe_inference.csv', index=False)
    if table.empty:
        return
    for tf_flag, spread_flag, fee_suffix in fee_variants:
        lines = [r'\begin{tabular}{lll' + 'r' * 7 + '}', r'\toprule',
                 r'Strategy & Pair & Horizon & $SR(X^S)$ & $t$ & $SR(X^{(S,O)})$ & $t$ & $\Delta SR$ & '
                 r'95\% CI & $p$ \\', r'\midrule']
        names = {'first': 'First moment', 'second': 'Second moment', 'second_non_aggregated': 'Second moment, pair SVIX',
                 'second_contract': 'Second moment, contract IV'}
        if PAPER_STRATEGIES['second'][1] == '0':                       # --primary_svix pair
            names.update(second='Second moment, pair SVIX', second_non_aggregated='Second moment, aggregated SVIX')
        for name, (target, aggregated) in PAPER_STRATEGIES.items():
            t = table[(table['target'] == target) & (table['aggregated'] == aggregated) &
                      (table['transaction_fees'] == tf_flag) & (table['spread'] == spread_flag)]
            for pair in PAPER_PAIRS:
                for i, D in enumerate(PAPER_HORIZONS):
                    r = t[(t['underlying_name'] == pair) & (t['D'] == D)]
                    if r.empty or not np.isfinite(r.iloc[0][['SR_S', 'SR_SO']].astype(float)).all():
                        continue
                    r = r.iloc[0]
                    lines.append(f"{names.get(name, name)} & {pair_label(pair)} & \\textit{{{D.lower()}}} & "
                                 f"{r['SR_S']:.2f} & {r['t_S']:.2f} & {r['SR_SO']:.2f} & {r['t_SO']:.2f} & "
                                 f"{r['SR_difference']:+.2f} & [{r['ci_low']:.2f}, {r['ci_high']:.2f}] & "
                                 f"{r['p_value']:.3f}" + r' \\')
            if lines[-1] != r'\midrule':
                lines.append(r'\midrule')
        lines[-1] = r'\bottomrule'
        with open(f'{folder}/sharpe_inference{fee_suffix}.tex', 'w') as file:
            file.write('\n'.join(lines + [r'\end{tabular}']) + '\n')
    print(f'Sharpe-ratio inference written to {folder}/sharpe_inference*.tex', flush=True)


def write_diagnostics(pnl: dict, diagnostics: list, folder: str) -> None:
    """Q_59: per strategy, pair, horizon and feature set: mean daily turnover (sum of |weight changes| for the
    first-moment strategy; traded straddle weight, entry plus exit, for the second-moment strategy), share of long
    and short positions, for straddles the mean premium (USD), |log-moneyness|, days to expiry and relative spread
    at entry, and from the gross daily P&L the mean holding-period return, the maximum drawdown of the cumulative
    P&L and the break-even cost (mean gross daily P&L / mean daily turnover: the proportional cost per unit traded
    that would bring the mean P&L to zero)."""
    gross_rows = []
    for target, frame in pnl.items():
        try:
            gross = frame.xs((0, 0), level=['transaction_fees', 'spread']).droplevel(0, axis=1)
        except KeyError:
            continue
        for (aggregated, _), g in gross.groupby(level=['aggregated', 'target']):
            g = g.droplevel(['aggregated', 'target'])
            for column in g.columns:
                x = g[column].dropna()
                if x.empty:
                    continue
                pair, D, market = column
                cumulative = x.cumsum()
                gross_rows.append(dict(target=target, aggregated=_aggregated_key(target, aggregated),
                                       underlying_name=pair, D=str(D).upper(), market=int(market), days=len(x),
                                       mean_daily_pnl=x.mean(),
                                       holding_period_return=x.mean() * HOLDING_DAYS.get(str(D).upper(), 1),
                                       max_drawdown=(cumulative - cumulative.cummax()).min()))
    table = pd.DataFrame(gross_rows)
    if diagnostics:
        diag = pd.DataFrame(diagnostics)
        diag['aggregated'] = [_aggregated_key(t, a) for t, a in zip(diag['target'], diag['aggregated'])]
        diag['D'] = diag['D'].astype(str).str.upper()
        diag['market'] = diag['market'].astype(int)
        diag['day'] = pd.to_datetime(diag['timestamp']).dt.normalize()
        keys = ['target', 'aggregated', 'underlying_name', 'D', 'market']
        daily = diag.groupby(keys + ['day']).agg('mean', numeric_only=True).reset_index()
        summary = daily.groupby(keys).mean(numeric_only=True).reset_index()
        summary['trading_days'] = daily.groupby(keys)['day'].nunique().to_numpy()
        table = table.merge(summary, on=keys, how='left') if not table.empty else summary
        if 'turnover' in table:
            table['break_even_cost'] = table['mean_daily_pnl'] / table['turnover']
    table.to_csv(f'{folder}/trading_diagnostics.csv', index=False)
    print(f'Trading diagnostics written to {folder}/trading_diagnostics.csv', flush=True)


def _trim_leading_nan(series: pd.Series) -> pd.Series:
    """Drop rows before the series' first non-NaN value, so a trace's x-axis
    starts at that series' own first valid date instead of the shared index start."""
    first_valid = series.first_valid_index()
    if first_valid is None:
        return series.iloc[0:0]
    return series.loc[first_valid:]


def backtest_target_pair(target_name: str, pair: str, args, data_per_target: dict, mean_bar: pd.DataFrame,
                         svix: pd.DataFrame, file_cutoff, progress_bar: bool = True) -> tuple:
    """Backtest of one (target, pair): the strategy run over every day of the pair. Returns (target, pair, list of
    bar-level P&L frames in day order). The (target, pair) backtests share no state, so they can run in separate
    processes (--cpu_count) with the same result as one after the other. progress_bar: the daily calibration's progress
    bar, switched off in parallel processes (several processes drawing bars on one log breaks tqdm)."""
    global target, underlying_name                      # read by make_filter and objective_daily
    target, underlying_name = target_name, pair
    forecast_underlying_name = pd.IndexSlice
    daily_pnl = list()
    diagnostics, n_diagnostics = list(), 0               # trading diagnostics (Q_59)
    underlying_name_mean_bar = mean_bar.loc[:, mean_bar.columns.get_level_values(0) == underlying_name]
    if target == 'RV':
        files = glob.glob(f'{args.target_path}/crypto_option_spot/option_helper_files/*/{underlying_name}/*')
        files.sort()
        underlying_name_dates = list(map(lambda x: x.split('/')[-1], files))
        underlying_name_dates = \
            [date for date in underlying_name_dates if
             (pd.to_datetime(date) + relativedelta(days=1) >= file_cutoff) &
             (pd.to_datetime(date) < pd.Timestamp(args.end_date))]
        open_tranches = list()
        # today's straddle table, kept for the next day, where it is "yesterday's" (the file is read and built once)
        straddle_cache = dict()
        for idx_file in range(1, len(underlying_name_dates)):
            yesterday_date = pd.to_datetime(underlying_name_dates[idx_file-1])
            cached = straddle_cache.pop(underlying_name_dates[idx_file-1], None)
            straddle_cache.clear()
            if cached is not None:
                yesterday_straddle_data = cached.lazy()
            else:
                yesterday_file = pl.scan_csv(f'{args.target_path}/crypto_option_spot/option_helper_files/'
                                             f'{underlying_name_dates[idx_file-1].split("-")[0]}/{underlying_name}/'
                                             f'{underlying_name_dates[idx_file-1]}',
                                             schema_overrides={'timestamp': pl.Datetime(time_unit='ms'),
                                                               'mid_price': pl.Float64,
                                                               'spread': pl.Float64, 'moneyness': pl.Float64,
                                                               'tau': pl.Float64})
                yesterday_file = (
                    yesterday_file.select(['symbol', 'timestamp', 'mid_price', 'spread', 'moneyness', 'tau', 'type'])
                    .with_columns(pl.col('moneyness').neg()))   # files store log(S/K); k = log(K/F) = log(K/S) (r = 0)
                yesterday_spot_underlying_file = \
                    pl.scan_parquet(f'{args.target_path}/{underlying_name}/*/spot/{underlying_name_dates[idx_file-1]}')
                yesterday_underlying_price = \
                    return_underlying_price_table(yesterday_spot_underlying_file).collect()
                yesterday_straddle_data = \
                    return_straddle_table(data=yesterday_file,
                                          freq=TRADING_FREQ.replace('in', ''),
                                          underlying_price=yesterday_underlying_price)
                try:
                    yesterday_straddle_data = yesterday_straddle_data.collect().lazy()
                except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
                    print(f"WARNING: RV {underlying_name} day {idx_file} "
                          f"({underlying_name_dates[idx_file]}) failed reading/parsing yesterday's option file "
                          f"({exc.__class__.__name__}: {exc}) -- skipping this day.", flush=True)
                    continue
            yesterday_mean_bar = \
                underlying_name_mean_bar[underlying_name_mean_bar.index.date == yesterday_date.date()]
            # the X^S columns decide whether the day can be traded (X^(S,O) may not have started yet)
            spot_mean_bar = yesterday_mean_bar.loc[:, yesterday_mean_bar.columns.get_level_values('market') == 0]
            if spot_mean_bar.dropna().empty:
                continue
            yesterday_data = data_per_target['RV'][data_per_target['RV'].index.date == yesterday_date.date()]
            # a pair is traded when its X^S forecasts are there for every horizon; X^(S,O) only trades on the
            # days it has forecasts too (before that its signal is empty, so it takes no position)
            spot_only = yesterday_data.loc[:, yesterday_data.columns.get_level_values('market') == 0]
            tradable_assets = spot_only.isnull().all().groupby('underlying_name').sum()
            tradable_assets = tradable_assets[tradable_assets == 0].index
            if underlying_name not in tradable_assets:
                continue
            yesterday_data = \
                yesterday_data.loc[:, forecast_underlying_name[:, underlying_name, target, :]]
            yesterday_data = yesterday_data.droplevel(level=[1, 2], axis=1)
            yesterday_filter = make_filter(data=yesterday_data, mean_bar=yesterday_mean_bar)
            yesterday_svix_underlying_name = \
                svix.loc[(svix.index.get_level_values(3).date == yesterday_date.date()) &
                          (svix.index.get_level_values(1) == underlying_name), ['svix']]
            yesterday_svix_underlying_name = yesterday_svix_underlying_name.unstack('D').droplevel(axis=0, level=1)
            yesterday_svix_underlying_name = yesterday_svix_underlying_name.droplevel(axis=1, level=0)
            yesterday_svix_underlying_name.columns = yesterday_svix_underlying_name.columns.str.upper()
            study = \
                optuna.create_study(direction='maximize',
                                    study_name=f'Parameter optimisation RV: Process '
                                               f'{underlying_name}_{underlying_name_dates[idx_file]} has started.',
                                    sampler=RandomSampler(123))
            objective = partial(objective_daily, option_chain_data=yesterday_straddle_data,
                                data=yesterday_data.loc[:, forecast_underlying_name['forecast', :, :]],
                                filter_signal=yesterday_filter, svix=yesterday_svix_underlying_name,
                                target=target, tradable_assets=tradable_assets)
            try:
                # parameters calibrated on the previous day's data: the objective marks positions opened and closed
                # within that day, so it only uses P&L realized at calibration time (Q_44); one parameter set is
                # shared by X^S and X^(S,O) (Q_45). --calibration fixed: no calibration (robustness).
                if args.calibration == 'fixed':
                    lower_bound_moneyness, upper_bound_moneyness, threshold_filter = \
                        np.log(LOW_ATM_MONEYNESS), np.log(HIGH_ATM_MONEYNESS), args.fixed_threshold
                else:
                    study.optimize(objective, n_trials=N_TRIALS // 20, callbacks=[callback],
                                   show_progress_bar=progress_bar, n_jobs=N_JOBS, gc_after_trial=True)
                    lower_bound_moneyness, upper_bound_moneyness, threshold_filter = \
                        study.user_attrs['lower_bound_atm'], \
                        study.user_attrs['upper_bound_atm'], study.user_attrs['threshold_filter']
                if args.atm_band == 'near':                     # genuinely near-ATM straddles only (Q_64)
                    lower_bound_moneyness, upper_bound_moneyness = -NEAR_ATM_LOG_MONEYNESS, NEAR_ATM_LOG_MONEYNESS
                file = pl.scan_csv(f'{args.target_path}/crypto_option_spot/option_helper_files/'
                                   f'{underlying_name_dates[idx_file].split("-")[0]}/{underlying_name}/'
                                   f'{underlying_name_dates[idx_file]}',
                                   schema_overrides={'timestamp': pl.Datetime(time_unit='ms'), 'mid_price': pl.Float64,
                                                     'spread': pl.Float64, 'moneyness': pl.Float64,
                                                     'tau': pl.Float64})
                file = file.select(['symbol', 'timestamp', 'mid_price', 'spread', 'moneyness', 'tau', 'type'])
                file = file.with_columns(pl.col('moneyness').neg())    # files store log(S/K); k = log(K/F) = log(K/S) (r = 0)
                today_spot_underlying_file = \
                    pl.scan_parquet(f'{args.target_path}/{underlying_name}/*/spot/{underlying_name_dates[idx_file]}')
                today_underlying_price = return_underlying_price_table(today_spot_underlying_file).collect()
                straddle_data = return_straddle_table(data=file, freq=TRADING_FREQ.replace('in', ''),
                                                      underlying_price=today_underlying_price).collect()
                straddle_cache[underlying_name_dates[idx_file]] = straddle_data      # tomorrow's "yesterday"
                straddle_data = straddle_data.lazy().sort(['symbol', 'type', 'timestamp'])
                if HOLD_OVER_HORIZON:
                    today_straddles = paired_straddles(straddle_data)
                straddle_data = straddle_data.filter(
                    pl.col('moneyness').is_between(lower_bound=lower_bound_moneyness,
                                                   upper_bound=upper_bound_moneyness))
                straddle_data = straddle_data.filter(pl.len().over(['symbol', pl.col('timestamp')]) == 2)
                today_date = pd.to_datetime(underlying_name_dates[idx_file])
                today_mean_bar = underlying_name_mean_bar[mean_bar.index.date == today_date.date()]
                today_data = \
                    data_per_target['RV'].loc[data_per_target['RV'].index.date == today_date.date()]
                today_data = today_data.loc[:, forecast_underlying_name[:, underlying_name, target, :]]
                today_data = today_data.droplevel(level=[1, 2], axis=1)
                today_filter = make_filter(data=today_data, mean_bar=today_mean_bar)
                today_filter = today_filter.abs().gt(threshold_filter).astype(int)
                markets = today_data.columns.get_level_values('market').unique().tolist()
                today_svix_underlying_name = \
                    svix.loc[(svix.index.get_level_values(3).date == today_date.date()) &
                            (svix.index.get_level_values(1) == underlying_name), ['svix']]
                today_svix_underlying_name = today_svix_underlying_name.unstack('D').droplevel(axis=0, level=1)
                today_svix_underlying_name = today_svix_underlying_name.droplevel(axis=1, level=0)
                today_svix_underlying_name.columns = today_svix_underlying_name.columns.str.upper()
                today_forecast_flat = today_data[['forecast']].droplevel(axis=1, level=0)
                if not today_forecast_flat.index.is_unique:
                    print(f"WARNING: duplicate timestamp(s) in today's forecast data "
                          f"for {underlying_name} -- dropping duplicates (keep last).")
                    today_forecast_flat = today_forecast_flat[~today_forecast_flat.index.duplicated(keep='last')]
                today_svix_dedup = today_svix_underlying_name
                if not today_svix_underlying_name.index.get_level_values('timestamp').is_unique:
                    print(f"WARNING: duplicate timestamp(s) in today's svix data "
                          f"for {underlying_name} -- dropping duplicates (keep last).")
                    today_svix_dedup = \
                        today_svix_underlying_name[~today_svix_underlying_name.index.duplicated(keep='last')]
                today_forecast_broadcast = \
                    today_forecast_flat.reindex(today_svix_dedup.index.get_level_values('timestamp'))
                today_forecast_broadcast.index = today_svix_dedup.index
                today_vrp_underlying_name = today_svix_dedup.sub(vrp_forecast(today_forecast_broadcast))
                today_vrp_underlying_name = -1*np.sign(today_vrp_underlying_name)
                today_vrp_underlying_name = today_vrp_underlying_name.mul(today_filter, level='timestamp')
                today_vrp_underlying_name = today_vrp_underlying_name.groupby('aggregated', group_keys=False)
                today_signals_underlying_name = today_vrp_underlying_name.apply(lagged_signal)
                if HOLD_OVER_HORIZON:
                    contract = dict(forecast_vol=vrp_forecast(today_forecast_flat), filter=today_filter) \
                        if args.signal == 'contract' else None
                    straddle_data = horizon_hold_pnl(
                        straddles=today_straddles, signals=today_signals_underlying_name,
                        tranches=open_tranches, lower_bound=lower_bound_moneyness,
                        upper_bound=upper_bound_moneyness, target=target, contract=contract,
                        delta_hedge=bool(args.delta_hedge), capital=args.capital, diagnostics=diagnostics)
                    for record in diagnostics[n_diagnostics:]:
                        record.update(target=target, underlying_name=underlying_name)
                    n_diagnostics = len(diagnostics)
                else:
                    today_number_of_unique_straddles = straddle_data.select(pl.col('symbol').n_unique()).collect().item()
                    if today_number_of_unique_straddles == 0:
                        print(f"WARNING: RV {underlying_name} day {idx_file} ({underlying_name_dates[idx_file]}) "
                              f"has no straddle inside the calibrated moneyness band -- skipping this day.",
                              flush=True)
                        continue
                    today_active_count = today_signals_underlying_name.ne(0).sum(axis=1)
                    today_straddles_per_horizon = eligible_straddle_counts(
                        straddle_data, today_signals_underlying_name.columns.get_level_values('D').unique().tolist())
                    today_signals_underlying_name = (
                        today_signals_underlying_name
                        .div(today_signals_underlying_name.columns.get_level_values('D').map(
                            today_straddles_per_horizon).to_numpy(), axis=1)
                        .div(today_active_count.replace(0, np.nan), axis=0)
                        .fillna(0)
                    )
                    today_delta_weights = \
                        today_signals_underlying_name.groupby('aggregated', group_keys=False).apply(weight_changes)
                    today_delta_weights = \
                        pl.from_pandas(today_delta_weights.stack('market').reset_index()).with_columns(
                            pl.col('timestamp').cast(pl.Datetime('ms')),
                            pl.col('aggregated').cast(pl.Int64), pl.col('market').cast(pl.Int64)
                        ).lazy()
                    today_signals_underlying_name = \
                        pl.from_pandas(today_signals_underlying_name.stack('market').reset_index()).with_columns(
                            pl.col('timestamp').cast(pl.Datetime('ms')),
                            pl.col('aggregated').cast(pl.Int64), pl.col('market').cast(pl.Int64)
                        ).lazy()
                    straddle_data = straddle_data.join(today_signals_underlying_name, on='timestamp', how='left')
                    straddle_data = straddle_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
                    straddle_data = \
                        straddle_data.group_by(['symbol', 'aggregated', 'market', 'timestamp'], maintain_order=True)
                    straddle_data = straddle_data.agg([pl.col('mid_usd').sum().alias('mid_price'),
                                                       pl.col('spread_usd').sum().alias('spread'),
                                                       (pl.col('fee_usd').sum() / pl.col('mid_usd').sum())
                                                       .alias('transaction_fees')] +
                                                      [pl.col(d).last() for d in
                                                       today_filter.columns.get_level_values('D').unique().tolist()] +
                                                      [pl.col(f'eligible_{d}').last() for d in
                                                       today_filter.columns.get_level_values('D').unique().tolist()])
                    straddle_data = \
                        straddle_data.with_columns([(pl.col('mid_price').log().diff().over(['symbol', 'aggregated',
                                                                                            'market'])).alias('returns'),
                                                    (SPREAD_COST_SHARE * pl.col('spread') / pl.col('mid_price')).alias('basc_fees')])
                    straddle_data = straddle_data.join(today_delta_weights, how='left', suffix='_delta_weights',
                                                       on=['aggregated', 'market', 'timestamp'])
                    exprs = []
                    for D in today_filter.columns.get_level_values('D').unique().tolist():
                        eligible = pl.col(f'eligible_{D}')
                        exprs += [pl.when(eligible).then((pl.col('returns') * pl.col(D) - (pl.col('transaction_fees') *
                                  pl.col(f'{D}_delta_weights')).abs()).fill_null(0)).alias(f'returns_tc_{D}'),
                                  pl.when(eligible).then((pl.col('returns') * pl.col(D) - (pl.col('basc_fees') *
                                  pl.col(f'{D}_delta_weights')).abs()).fill_null(0)).alias(f'returns_basc_{D}'),
                                  pl.when(eligible).then(pl.col('returns') * pl.col(D)).alias(f'returns_{D}')]
                    straddle_data = straddle_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
                    straddle_data = straddle_data.with_columns(exprs)
                    straddle_data = \
                        straddle_data.drop(['returns', 'spread', 'transaction_fees', 'mid_price'] +
                                           today_filter.columns.get_level_values('D').unique().tolist() +
                                           ['basc_fees'] +
                                           [f'{d}_delta_weights' for d in
                                            today_filter.columns.get_level_values('D').unique().tolist()])
                    straddle_data = straddle_data.sort(['symbol', 'aggregated', 'market', 'timestamp'])
                    returns_cols = \
                        [f'{prefix}_{D}' for D in today_filter.columns.get_level_values('D').unique().tolist()
                         for prefix in ['returns', 'returns_tc', 'returns_basc']]
                    straddle_data = straddle_data.group_by(['aggregated', 'market', 'timestamp'])
                    straddle_data = \
                        (straddle_data.agg([pl.col(c).mean().fill_null(0).alias(c) for c in returns_cols])
                         .with_columns(pl.lit(target).alias('target')))
                    straddle_data = \
                        straddle_data.collect().to_pandas().set_index(['aggregated', 'market', 'target', 'timestamp'])
                    straddle_data = straddle_data.unstack('market')
                    straddle_data = straddle_data.dropna(how='all', axis=1)
                returns_cols = pd.MultiIndex.from_product(
                    [[f'returns_{D}' for D in today_filter.columns.get_level_values('D').unique().tolist()], markets])
                returns = _reindex_cols(straddle_data, returns_cols)
                returns_tc_cols = pd.MultiIndex.from_product(
                    [[f'returns_tc_{D}' for D in today_filter.columns.get_level_values('D').unique().tolist()],
                     markets])
                returns_tc = _reindex_cols(straddle_data, returns_tc_cols)
                returns_basc_cols = \
                    pd.MultiIndex.from_product(
                        [[f'returns_basc_{D}' for D in today_filter.columns.get_level_values('D').unique().tolist()],
                         markets])
                returns_basc = _reindex_cols(straddle_data, returns_basc_cols)
                returns = returns_table(returns, fees=None, underlying_name=underlying_name)
                returns_tc = returns_table(returns_tc, fees='transaction_fees', underlying_name=underlying_name)
                returns_basc = returns_table(returns_basc, fees='basc_fees', underlying_name=underlying_name)
                returns_tmp = pd.concat([returns, returns_tc, returns_basc])
                daily_pnl.append(returns_tmp)
                del returns, returns_tc, returns_basc, straddle_data, study
                if idx_file % 20 == 0:
                    gc.collect()
            except (ValueError, KeyError, pl.exceptions.ColumnNotFoundError, pl.exceptions.ComputeError,
                   pl.exceptions.InvalidOperationError) as exc:
                print(f"WARNING: RV {underlying_name} day {idx_file} "
                      f"({underlying_name_dates[idx_file]}) optuna optimization produced no usable "
                      f"result ({exc.__class__.__name__}: {exc}) -- skipping this day.", flush=True)
                continue
    elif target == 'returns':
        files = glob.glob(f'{args.target_path}/{underlying_name}/*/spot/*')
        files.sort()
        underlying_name_dates = list(map(lambda x: x.split('/')[-1], files))
        underlying_name_dates = [f for f in underlying_name_dates if
                                 pd.to_datetime(f.split('/')[-1]) + relativedelta(days=1) >= file_cutoff][:-1]
        sign_history = list()
        for idx_file in range(1, len(underlying_name_dates)-1):
            yesterday_date = pd.to_datetime(underlying_name_dates[idx_file - 1])
            yesterday_file = pl.scan_parquet(f'{args.target_path}/{underlying_name}/*/spot/'
                                             f'{underlying_name_dates[idx_file - 1]}')
            yesterday_spot = return_spot_table(yesterday_file)
            try:
                yesterday_spot = yesterday_spot.collect().lazy()
            except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
                print(f"WARNING: returns {underlying_name} day {idx_file} "
                      f"({underlying_name_dates[idx_file]}) failed reading/parsing yesterday's spot file "
                      f"({exc.__class__.__name__}: {exc}) -- skipping this day.", flush=True)
                continue
            yesterday_data = \
                data_per_target['returns'][data_per_target['returns'].index.date == yesterday_date.date()]
            yesterday_data = yesterday_data.loc[:, forecast_underlying_name['forecast']].dropna(how='all', axis=1)
            tradable_assets = yesterday_data.columns.get_level_values('underlying_name').unique().shape[0]
            try:
                yesterday_data = \
                    yesterday_data.loc[:, forecast_underlying_name[underlying_name, target, :, :]]
            except KeyError:
                continue
            yesterday_data = yesterday_data.droplevel(level=[0, 1], axis=1)
            study = \
                optuna.create_study(direction='maximize',
                                    study_name=f'Parameter optimisation returns: Process '
                                               f'{underlying_name}_{underlying_name_dates[idx_file]} has started.',
                                    sampler=RandomSampler(123))
            objective = partial(objective_daily, spot_data=yesterday_spot, data=yesterday_data, target=target,
                                tradable_assets=tradable_assets)
            try:
                if args.calibration == 'fixed':
                    threshold_filter = args.fixed_threshold
                else:
                    study.optimize(objective, n_trials=N_TRIALS // 20, callbacks=[callback],
                                   show_progress_bar=progress_bar, n_jobs=N_JOBS, gc_after_trial=True)
                    threshold_filter = study.user_attrs['threshold_filter']
            except (ValueError, KeyError, pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
                print(f"WARNING: returns {underlying_name} day {idx_file} "
                      f"({underlying_name_dates[idx_file]}) optuna optimization produced no usable "
                      f"result ({exc.__class__.__name__}: {exc}) -- skipping this day.", flush=True)
                continue
            today_date = pd.to_datetime(underlying_name_dates[idx_file])
            today_file = \
                pl.scan_parquet(f'{args.target_path}/{underlying_name}/{today_date.year}/spot/'
                                f'{underlying_name_dates[idx_file]}')
            today_spot = return_spot_table(today_file)
            today_data = \
                data_per_target['returns'].loc[data_per_target['returns'].index.date == today_date.date(),
                forecast_underlying_name[:, :, target, :]]
            today_data = today_data.dropna(axis=1, how='all')
            tradable_assets = today_data.columns.get_level_values('underlying_name').unique().shape[0]
            try:
                today_forecast = \
                    today_data.loc[:, forecast_underlying_name['forecast', underlying_name, target, :]]
            except KeyError:
                continue
            today_forecast = today_forecast.droplevel(level=[0, 1, 2], axis=1)
            markets = today_forecast.columns.get_level_values('market').unique().tolist()
            signals = np.sign(today_forecast)
            quantiles = yesterday_data.abs().quantile(threshold_filter).reindex(today_forecast.columns)
            signal_filter = (today_forecast.abs().gt(quantiles, axis=1)).astype(int)
            signals = lagged_signal(signals.mul(signal_filter)).fillna(0)
            if HOLD_OVER_HORIZON:
                signals = horizon_weights(signals, sign_history)
            else:
                active_count = signals.ne(0).sum(axis=1)
                signals = signals.div(active_count.replace(0, np.nan), axis=0).fillna(0)
            today_delta_weights = weight_changes(signals)
            for (D, market), traded in today_delta_weights.abs().sum().items():
                diagnostics.append(dict(target=target, underlying_name=underlying_name, timestamp=today_date, D=D,
                                        aggregated='', market=market, turnover=float(traded),
                                        long_share=float((signals[(D, market)] > 0).mean()),
                                        short_share=float((signals[(D, market)] < 0).mean())))
            signals = signals.stack('market').reset_index().assign(aggregated='')
            today_delta_weights = today_delta_weights.stack('market').reset_index().assign(aggregated='')
            signals = pl.from_pandas(signals).with_columns(
                pl.col('timestamp').cast(pl.Datetime('ms')), pl.col('aggregated'),
                pl.col('market').cast(pl.Int64)).lazy()
            today_delta_weights = pl.from_pandas(today_delta_weights).with_columns(
                pl.col('timestamp').cast(pl.Datetime('ms')), pl.col('aggregated'),
                pl.col('market').cast(pl.Int64)).lazy()
            today_spot = today_spot.join(signals, on='timestamp', how='left')
            spot_data = today_spot.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
            today_spot = today_spot.group_by(['underlying_name', 'aggregated', 'market', 'timestamp'],
                                             maintain_order=True)
            today_spot = today_spot.agg([pl.col('returns').sum(), pl.col('basc_fees').last(),
                                         pl.col('transaction_fees').last()]+
                                        [pl.col(d).last() for d in
                                         today_forecast.columns.get_level_values('D').unique().tolist()])
            today_spot = today_spot.join(today_delta_weights, on=['aggregated', 'market', 'timestamp'],
                                         how='left', suffix='_delta_weights')
            exprs = []
            for D in today_forecast.columns.get_level_values('D').unique().tolist():
                exprs += pnl_expressions(return_col='returns', weight_col=D, delta_weight_col=f'{D}_delta_weights',
                                         transaction_fee_col='transaction_fees', basc_fee_col='basc_fees', D=D)
            today_spot = today_spot.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
            today_spot = today_spot.with_columns(exprs)
            today_spot = today_spot.drop(
                ['returns', 'transaction_fees']+
                today_forecast.columns.get_level_values('D').unique().tolist()+
                ['basc_fees']+
                [f'{d}_delta_weights' for d in today_forecast.columns.get_level_values('D').unique().tolist()])
            today_spot = today_spot.sort(['underlying_name', 'aggregated', 'market', 'timestamp'])
            returns_cols = \
                [f'{prefix}_{D}' for D in today_forecast.columns.get_level_values('D').unique().tolist() for prefix in
                 ['returns', 'returns_tc', 'returns_basc']]
            today_spot = today_spot.group_by(['aggregated', 'market', 'timestamp'])
            today_spot = \
                today_spot.agg([pl.col(c).mean().alias(c) for c in returns_cols]).with_columns(
                    pl.lit(target).alias('target'))
            today_spot = \
                today_spot.collect().to_pandas().set_index(['aggregated', 'target', 'market', 'timestamp'])
            today_spot = today_spot.unstack('market')
            returns_cols = \
                pd.MultiIndex.from_product(
                    [[f'returns_{D}' for D in today_forecast.columns.get_level_values('D').unique().tolist()],
                     markets])
            returns = _reindex_cols(today_spot, returns_cols)
            returns_tc_cols = pd.MultiIndex.from_product(
                [[f'returns_tc_{D}' for D in today_forecast.columns.get_level_values('D').unique().tolist()],
                 markets])
            returns_tc = _reindex_cols(today_spot, returns_tc_cols)
            returns_basc_cols = pd.MultiIndex.from_product(
                [[f'returns_basc_{D}' for D in today_forecast.columns.get_level_values('D').unique().tolist()],
                 markets])
            returns_basc = _reindex_cols(today_spot, returns_basc_cols)
            returns = returns_table(returns, fees=None, underlying_name=underlying_name)
            returns_tc = returns_table(returns_tc, fees='transaction_fees', underlying_name=underlying_name)
            returns_basc = returns_table(returns_basc, fees='basc_fees', underlying_name=underlying_name)
            daily_pnl.append(pd.concat([returns, returns_tc, returns_basc]))
            del returns, returns_tc, returns_basc, today_spot, study
            if idx_file % 20 == 0:
                gc.collect()
    return target_name, pair, daily_pnl, diagnostics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script generating all P&L tables.')
    parser.add_argument('--start_date', type=str, default=None,
                        help='First day of the backtest. Default: the first day of forecasts.parquet, so every pair is '
                             'backtested over all the data it has.')
    parser.add_argument('--end_date', type=str, default=None,
                        help='Day after the last day of the backtest. Default: the day after the last forecast.')
    parser.add_argument('--target_path', type=str, help='Directory where database is located',
                        default='./data_centre')
    parser.add_argument('--cpu_count', type=int, default=1,
                        help='Number of (target, pair) backtests run at the same time, one process each (at most 8).')
    parser.add_argument('--load_pnl', action='store_true',
                        help='Skip the backtest and rebuild the figures and tables from the daily P&L saved by the '
                             'previous run (crypto_option_spot/daily_pnl.pkl).')
    parser.add_argument('--selection', type=str, default='whole', choices=['whole', 'holdout'],
                        help='whole: models selected on the whole forecast sample (the paper); holdout: on the first '
                             f'{SELECTION_MONTHS} months of forecasts, the backtest starting after them (Q_26).')
    parser.add_argument('--calibration', type=str, default='daily', choices=['daily', 'fixed'],
                        help='daily: parameters calibrated every day on the previous day (the paper); fixed: '
                             '--fixed_threshold and the default moneyness band for both feature sets (Q_44, Q_45).')
    parser.add_argument('--fixed_threshold', type=float, default=.5,
                        help='Filter threshold of --calibration fixed (the middle of the calibration range).')
    parser.add_argument('--atm_band', type=str, default='calibrated', choices=['calibrated', 'near'],
                        help=f'near: straddles with |k| <= {NEAR_ATM_LOG_MONEYNESS} only (Q_64).')
    parser.add_argument('--delta_hedge', type=int, default=0, help='1: delta-hedge the straddles every bar (Q_50, Q_64).')
    parser.add_argument('--capital', type=str, default='premium', choices=['premium', 'margin'],
                        help='Return denominator of short straddles: premium (the paper) or premium plus initial '
                             'margin (Q_54).')
    parser.add_argument('--signal', type=str, default='svix', choices=['svix', 'contract'],
                        help='contract: also trade the contract-specific signal, each straddle\'s own implied '
                             'volatility against the forecast volatility (Q_51, Q_52).')
    parser.add_argument('--svix_run', type=str, default=None,
                        help='Q_40 - Q_42: read crypto_option_spot/svix_<svix_run>.parquet (a robustness run of '
                             'generate_svix.py, e.g. smile_smoothing-False) instead of svix.parquet.')
    parser.add_argument('--svix_fixed', type=int, default=0,
                        help='Q_38: 1: the aggregated signal is the fixed BTC/ETH aggregate (aggregated = 2 of '
                             'generate_svix.py) instead of the mean over the pairs available at each time.')
    parser.add_argument('--primary_svix', type=str, default='aggregated', choices=['aggregated', 'pair'],
                        help='pair: report pair-specific SVIX in the main tables and aggregated SVIX as robustness '
                             '(Q_63).')
    parser.add_argument('--regime_method', type=str, default='full', choices=['full', 'trailing'],
                        help='full: regime of the D-day window containing the day, whole-sample terciles (the '
                             'paper, ex post); trailing: market RV of the D days before the day, expanding terciles '
                             '(Q_28).')
    args = parser.parse_args()
    print(args)
    # a robustness run writes its tables, figures and daily P&L to its own folders
    defaults = dict(selection='whole', calibration='daily', atm_band='calibrated', delta_hedge=0, capital='premium',
                    signal='svix', primary_svix='aggregated', regime_method='full', svix_run=None, svix_fixed=0)
    run_tag = '_'.join(f'{k}-{getattr(args, k)}' for k, v in defaults.items() if getattr(args, k) != v)
    out_folder = f'{args.target_path}/crypto_option_spot' + (f'/pnl_runs/{run_tag}' if run_tag else '')
    figure_folder = './figures' + (f'/{run_tag}' if run_tag else '')
    os.makedirs(out_folder, exist_ok=True)
    os.makedirs(figure_folder, exist_ok=True)
    if args.primary_svix == 'pair':
        PAPER_STRATEGIES['second'], PAPER_STRATEGIES['second_non_aggregated'] = ('RV', '0'), ('RV', '1')
    ####################################################################################################################
    ## Order
    ####################################################################################################################
    pairs_order = CategoricalDtype(categories=['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT'], ordered=True)
    d_order = CategoricalDtype(categories=['1d', '1w', '1m'], ordered=True)
    volatility_order = CategoricalDtype(categories=['low', 'normal', 'high'], ordered=True)
    market_order = CategoricalDtype(categories=['$X^S$', '$X^{(S,O)}$'], ordered=True)
    forecasts_parquet = f'{args.target_path}/crypto_option_spot/forecasts.parquet'
    # Backtest period: by default all the data. Each pair and each market trades from its own first forecast (a day
    # without a forecast is not traded), so every pair is backtested over all the data it has.
    coverage = (pl.scan_parquet(forecasts_parquet)
                .filter(pl.col('underlying_name').is_in(list(pairs_order.categories)))
                .group_by(['underlying_name', 'market'])
                .agg(pl.col('timestamp').min().alias('first'), pl.col('timestamp').max().alias('last'))
                .sort(['underlying_name', 'market']).collect())
    if args.start_date is None:
        args.start_date = str(coverage['first'].min().date())
    selection_end = None
    if args.selection == 'holdout':
        selection_end = pd.Timestamp(coverage['first'].min()).tz_convert('UTC') + pd.DateOffset(months=SELECTION_MONTHS)
        args.start_date = str(max(pd.Timestamp(args.start_date), selection_end.tz_localize(None).normalize()).date())
    if args.end_date is None:
        args.end_date = str((pd.Timestamp(coverage['last'].max()) + pd.Timedelta(days=1)).date())
    # first day with a forecast of every (target, pair, D, market): no P&L is counted before it
    first_forecast_day = (pl.scan_parquet(forecasts_parquet).drop_nulls('y_hat')
                          .group_by(['target', 'underlying_name', 'D', 'market'])
                          .agg(pl.col('timestamp').min()).collect())
    first_forecast_day = dict([((r['target'], r['underlying_name'], r['D'], r['market']),
                                pd.Timestamp(r['timestamp']).tz_convert('UTC').tz_localize(None).normalize())
                               for r in first_forecast_day.iter_rows(named=True)])
    print(f'Backtest period: [{args.start_date}, {args.end_date}). Forecasts available per pair and market:', flush=True)
    for row in coverage.iter_rows(named=True):
        print(f"  {row['underlying_name']} {'X^(S,O)' if row['market'] == 1 else 'X^S    '}: "
              f"{row['first'].date()} to {row['last'].date()}", flush=True)
    start_ts = pd.Timestamp(args.start_date, tz='UTC')
    end_ts = pd.Timestamp(args.end_date, tz='UTC')
    load_start_ts = start_ts - pd.Timedelta(days=WARMUP_DAYS)
    # days whose forecasts, realised values and Crypto SVIX are loaded (warm-up included)
    load_range = pd.date_range(start=load_start_ts, end=end_ts, freq='D', inclusive='left', tz='UTC')
    best_models = select_best_models(forecasts_parquet, selection_end=selection_end)
    best_models = best_models.filter(pl.col('underlying_name').is_in(list(pairs_order.categories)))
    selection_period = 'the whole forecast sample, backtest period included' if selection_end is None \
        else f'forecasts realised before {selection_end.date()}, the backtest starting on {args.start_date}'
    print(f'Models used in the backtest (chosen on {selection_period}):', flush=True)
    for row in best_models.iter_rows(named=True):
        print(f"  {row['target']:>7} {row['underlying_name']} {row['D']}: {row['regression']} {row['freq']} "
              f"(MASE {row['MASE']:.3f}, {row['basis']}, {row['n']} forecasts)", flush=True)
    data_per_target = dict()
    for target in ['RV', 'returns']:
        pieces = list()
        for row in best_models.filter(pl.col('target') == target).iter_rows(named=True):
            freq = row['freq']
            selected = (pl.col('target') == target) & (pl.col('underlying_name') == row['underlying_name']) & \
                       (pl.col('D') == row['D']) & (pl.col('regression') == row['regression'])
            in_window = (pl.col('timestamp') >= pl.lit(load_start_ts)) & (pl.col('timestamp') < pl.lit(end_ts))
            lazy = pl.scan_parquet(forecasts_parquet).filter(selected & in_window)
            # realised values on the trading grid: the target is the same at every frequency, so the TRADING_FREQ
            # rows of the selected regression give it at every bar
            realised = lazy.filter(pl.col('freq') == TRADING_FREQ).select(
                ['underlying_name', 'target', 'D', 'market', 'timestamp', pl.col('y').alias('values')])
            forecast = lazy.filter(pl.col('freq') == freq).select(
                ['market', 'timestamp', pl.col('y_hat').alias('forecast')])
            realised = realised.collect().to_pandas().sort_values('timestamp')
            forecast = forecast.collect().to_pandas().sort_values('timestamp')
            # each forecast is used from its own bar until the next bar of its frequency (exact match when
            # freq == TRADING_FREQ)
            carry = pd.to_timedelta(freq) - pd.to_timedelta(TRADING_FREQ)
            piece = pd.merge_asof(realised, forecast, on='timestamp', by='market', direction='backward',
                                  tolerance=carry if carry > pd.Timedelta(0) else pd.Timedelta(0))
            pieces.append(piece)
        tmp = pd.concat(pieces, ignore_index=True)
        tmp = tmp.set_index('timestamp')
        tmp.index = pd.to_datetime(tmp.index, utc=True)
        tmp = pd.pivot_table(data=tmp, columns=['underlying_name', 'target', 'D', 'market'],
                             values=['values', 'forecast'], index='timestamp')
        data_per_target[target] = tmp
    d_values = data_per_target['RV'].columns.get_level_values('D').str.lower()
    annualisation = pd.Series(360 / d_values.map(D_HORIZONS), index=data_per_target['RV'].columns)
    data_per_target['RV'] = data_per_target['RV'].mul(annualisation, axis=1)
    if LAG_REALISED_BY_HORIZON:
        rv_data = data_per_target['RV']
        lagged = dict()
        for column in rv_data.columns:
            if column[0] != 'values':
                continue
            d_position = rv_data.columns.names.index('D')
            shifted = rv_data[column].dropna()
            shifted.index = shifted.index + pd.Timedelta(days=DAYS_CONVERTER[column[d_position]])
            lagged[column] = shifted.reindex(rv_data.index)
        lagged = pd.DataFrame(lagged, index=rv_data.index)
        lagged.columns.names = rv_data.columns.names
        data_per_target['RV'] = \
            pd.concat([rv_data.drop(columns='values', level=0), lagged], axis=1).sort_index(axis=1)
    svix_parquet = f'{args.target_path}/crypto_option_spot/svix' + (f'_{args.svix_run}' if args.svix_run else '') + \
        '.parquet'
    if not os.path.exists(svix_parquet):
        raise FileNotFoundError(f'{svix_parquet} does not exist: run generate_svix.py with the matching options first.')
    print(f'Crypto SVIX from {svix_parquet}' + (' (fixed BTC/ETH aggregate)' if args.svix_fixed else ''), flush=True)
    lazy = pl.scan_parquet(svix_parquet)
    lazy = lazy.filter((pl.col('timestamp') >= pl.lit(load_start_ts)) & (pl.col('timestamp') < pl.lit(end_ts)))
    svix = lazy.collect().to_pandas()
    svix = svix.set_index(['aggregated', 'underlying_name', 'D', 'timestamp'])
    if args.svix_fixed:                         # Q_38: the fixed BTC/ETH aggregate stands in for Crypto SVIX
        svix_agg = svix.xs(2, axis=0, level=0, drop_level=False).rename(index={2: 1}, level='aggregated')
    else:
        svix_agg = svix.xs(1, axis=0, level=0, drop_level=False)
    svix_non_agg = svix.xs(0, axis=0, level=0, drop_level=False)
    svix = pd.concat([svix_agg, svix_non_agg])
    svix = svix.loc[svix.index.get_level_values('timestamp').normalize().isin(load_range), :]
    svix = svix.groupby(
        ['aggregated', 'underlying_name', 'D',
         pd.Grouper(level='timestamp', freq=TRADING_FREQ)]).last()
    mean_bar = data_per_target['RV'].xs('RV', axis=1, level=2)['values'].apply(
        lambda x: x.resample(f'{DAYS_CONVERTER[x.name[1]]}D').mean().shift()).ffill()
    mean_bar = mean_bar.reindex(data_per_target['RV'].index).ffill()
    mean_bar = mean_bar.loc[mean_bar.index.normalize().isin(load_range), :]
    target_underlying_names = list(itertools.product(['RV', 'returns'], list(pairs_order.categories)))
    daily_pnl_path = f'{out_folder}/daily_pnl.pkl'
    if args.load_pnl:
        if not os.path.exists(daily_pnl_path):
            raise FileNotFoundError(f'--load_pnl was given but {daily_pnl_path} does not exist; run without it first.')
        target_underlying_names = list()                  # nothing to backtest: the saved daily P&L is used below
    file_cutoff = pd.Timestamp(args.start_date)
    pnl = \
        dict([(target, dict([(underlying_name, list()) for underlying_name in pairs_order.categories]))
              for target in ['RV', 'returns']])
    forecast_underlying_name = pd.IndexSlice
    jobs = [tuple(job) for job in target_underlying_names]
    try:
        available_cpus = len(os.sched_getaffinity(0))   # the CPUs given to this job (e.g. by SLURM)
    except AttributeError:
        available_cpus = os.cpu_count() or 1
    n_workers = max(1, min(int(args.cpu_count), len(jobs))) if jobs else 1
    print(f'{len(jobs)} (target, pair) backtests on {n_workers} process(es).', flush=True)
    if n_workers == 1:
        results = [backtest_target_pair(t, p, args, data_per_target, mean_bar, svix, file_cutoff)
                   for t, p in tqdm(jobs)]
    else:
        # each process gets its share of the CPUs for polars (read when the process starts)
        os.environ['POLARS_MAX_THREADS'] = str(max(1, available_cpus // n_workers))
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(backtest_target_pair, t, p, args, data_per_target, mean_bar, svix, file_cutoff,
                                   False) for t, p in jobs]
            results = [future.result() for future in tqdm(as_completed(futures), total=len(futures),
                                                          desc='(target, pair) backtests')]
    all_diagnostics = list()
    for job_target, job_pair, job_pnl, job_diagnostics in results:
        pnl[job_target][job_pair].extend(job_pnl)
        all_diagnostics.extend(job_diagnostics)
    daily_grouper_level = [pd.Grouper(level='aggregated'), pd.Grouper(level='target'),
                           pd.Grouper(level='transaction_fees'), pd.Grouper(level='spread'),
                           pd.Grouper(level='timestamp', freq='D')]
    if args.load_pnl:
        pnl = pd.read_pickle(daily_pnl_path)
    else:
        for underlying_name, target in list(itertools.product(list(pairs_order.categories), ['RV', 'returns'])):
            if len(pnl[target][underlying_name]) == 0:
                print(f'WARNING: no P&L was produced for {target} {underlying_name} -- it is left out.', flush=True)
                del pnl[target][underlying_name]
                continue
            index_names = pnl[target][underlying_name][0].index.names
            combined = pd.concat([df.reset_index() for df in pnl[target][underlying_name]], ignore_index=True)
            # one timestamp resolution for every piece before grouping by day
            combined['timestamp'] = naive_utc(combined['timestamp'])
            first_day, last_day = pd.Timestamp(args.start_date), pd.Timestamp(args.end_date) + pd.Timedelta(days=1)
            outside = ~combined['timestamp'].between(first_day, last_day)
            if outside.any():
                print(f'WARNING: {int(outside.sum())} P&L rows of {target} {underlying_name} have a timestamp outside '
                      f'[{args.start_date}, {args.end_date}] (e.g. {combined.loc[outside, "timestamp"].iloc[0]}) -- '
                      f'they are dropped.', flush=True)
                combined = combined.loc[~outside]
            combined = combined.set_index(index_names)
            daily = combined.groupby(daily_grouper_level).sum()
            # a (horizon, market) has no P&L before its first forecast: those days are empty, not zero, so the
            # Sharpe ratios of X^S and X^(S,O) only cover the days each one could trade
            days = daily.index.get_level_values('timestamp')
            for column in daily.columns:
                first = first_forecast_day.get((target, underlying_name, column[1], column[2]))
                daily.loc[(days < first) if first is not None else slice(None), column] = np.nan
            pnl[target][underlying_name] = daily
            gc.collect()
        for target in ['RV', 'returns']:
            pnl[target] = pd.concat(pnl[target], axis=1)
            pnl[target].index = pnl[target].index.remove_unused_levels()
        # checkpoint: the figures and tables below can be rebuilt with --load_pnl without repeating the backtest
        pd.to_pickle(pnl, daily_pnl_path)
        print(f'Daily P&L saved to {daily_pnl_path}', flush=True)
    # the pairs do not share the same days: joining them leaves the days in arrival order. Everything below
    # (cumulative P&L, figures) needs them in chronological order.
    for target in ['RV', 'returns']:
        pnl[target] = add_combined_costs(pnl[target].sort_index())
    grouper_level = [pd.Grouper(level='aggregated'), pd.Grouper(level='target'), pd.Grouper(level='transaction_fees'),
                     pd.Grouper(level='spread')]
    ####################################################################################################################
    ## Plot difference in cumulative P&L
    ####################################################################################################################
    title_dd = dict([(False, 'First Moment-based Strategy'), (True, 'Second Moment-based Strategy')])
    fee_keys = [(0, 0), (1, 0), (0, 1)]
    market_styles = [(0, 'solid', 'X<sup>S</sup>'), (1, 'dash', 'X<sup>(S,O)</sup>')]
    pnl_figures = [('RV', 1, '', 'pnl_second_moment.pdf'),
                   ('RV', 0, ' (non-aggregated Crypto SVIX)', 'pnl_second_moment_non_aggregated.pdf'),
                   ('returns', '', '', 'pnl_first_moment.pdf')]
    for target, aggregated_flag, title_suffix, file_name in pnl_figures:
        tmp_cum_pnl = pnl[target].groupby(grouper_level, group_keys=False).apply(lambda x: x.cumsum())
        tmp_cum_pnl = tmp_cum_pnl.droplevel('target')
        fig = make_subplots(rows=3, cols=len(d_order.categories), shared_xaxes=False,
                            vertical_spacing=0.14, horizontal_spacing=0.08,
                            row_titles=['P&L<sup><span>&#8212;</span>0</sup>',
                                        'P&L<sup><span>&#8212;</span>TF</sup>',
                                        'P&L<sup><span>&#8212;</span>BASC</sup>'],
                            column_titles=[f'<i>{D}</i>' for D in d_order.categories])
        pairs_with_pnl = tmp_cum_pnl.columns.get_level_values('underlying_name').unique()
        for idx, pair in enumerate(list(pairs_order.categories)):
            if pair not in pairs_with_pnl:                # a pair without data is left out of the figure
                continue
            pair_slice = tmp_cum_pnl.xs(pair, axis=1, level='underlying_name', drop_level=True)
            pair_slice = pair_slice.groupby(['aggregated', 'transaction_fees', 'spread']).transform('ffill')
            pair_slice = pair_slice.xs(aggregated_flag, axis=0, level='aggregated', drop_level=True)
            pair_slice = pair_slice.droplevel(0, 1)
            for row, fee_key in enumerate(fee_keys):
                fee_slice = pair_slice.xs(fee_key, axis=0, level=['transaction_fees', 'spread'])
                for col, D in enumerate(d_order.categories):
                    for market, dash, _ in market_styles:
                        if (D.upper(), market) not in fee_slice.columns:
                            continue
                        s = _trim_leading_nan(fee_slice[(D.upper(), market)])
                        fig.add_trace(trace=go.Scatter(x=s.index.astype(str), y=s.values, mode='lines',
                                                       line=dict(color=px.colors.qualitative.Plotly[idx], width=30,
                                                                 dash=dash),
                                                       name=f'{pair.replace("USDT", "/USDT")}', showlegend=False),
                                      col=col + 1, row=row + 1)
        # legend: first row = X^S (solid) for every pair, second row = X^(S,O) (dashed) under the same pair
        for _, dash, market_label in market_styles:
            for idx, pair in enumerate(list(pairs_order.categories)):
                if pair not in pairs_with_pnl:
                    continue
                fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines',
                                         line=dict(color=px.colors.qualitative.Plotly[idx], width=30, dash=dash),
                                         name=f'\u00a0{pair.replace("USDT", "/USDT")} - {market_label}\u00a0\u00a0\u00a0',
                                         showlegend=True), row=1, col=1)
        fig.update_layout(title=dict(text=f'<b>P&L Curves - {title_dd[target == "RV"]}{title_suffix}</b>',
                                     x=0.5, xanchor='center', y=0.98, yanchor='top', pad=dict(b=250),
                                     font=dict(size=10 * TITLE_FONT_SIZE), automargin=True,
                                     yref='container'), font=dict(size=5 * LABEL_AXIS_FONT_SIZE), width=WIDTH * 15,
                          height=5 * len(d_order.categories) * HEIGHT, paper_bgcolor='white', plot_bgcolor='white',
                          margin=dict(t=30 * TITLE_FONT_SIZE),
                          legend=dict(orientation='h', yanchor='top', y=-0.15, xanchor='center', x=0.5,
                                      entrywidth=0.25, entrywidthmode='fraction',
                                      font=dict(size=12 * LABEL_AXIS_FONT_SIZE), itemwidth=30 * LABEL_AXIS_FONT_SIZE))
        fig.update_annotations(font=dict(size=13 * LABEL_AXIS_FONT_SIZE))
        fig.update_xaxes(tickangle=45, showline=True, linewidth=2, linecolor='black', mirror=False, showgrid=False,
                         title='', nticks=6, tickfont=dict(size=10 * LABEL_AXIS_FONT_SIZE))
        fig.update_yaxes(showline=True, linewidth=2, linecolor='black', mirror=False, showgrid=False,
                         tickfont=dict(size=10 * LABEL_AXIS_FONT_SIZE))
        fig.write_image(f'{figure_folder}/{file_name}', format='pdf')
    proba_sharpe_rv = probabilistic_sharpe_ratio(pnl=pnl['RV'])
    proba_sharpe_returns = probabilistic_sharpe_ratio(pnl=pnl['returns'])
    proba_sharpe = pd.concat([proba_sharpe_returns, proba_sharpe_rv])
    proba_sharpe = proba_sharpe.rename(columns=str.lower, level='D')
    sharpe_mean = pd.concat([pnl['RV'].droplevel(0, 1).groupby(grouper_level).mean(),
                             pnl['returns'].droplevel(0, 1).groupby(grouper_level).mean()])
    sharpe_std = pd.concat([pnl['RV'].droplevel(0, 1).groupby(grouper_level).std(),
                            pnl['returns'].droplevel(0, 1).groupby(grouper_level).std()])
    no_fees = pd.IndexSlice
    sharpe = sharpe_mean.div(sharpe_std).mul(360 ** .5).round(2)
    sharpe = sharpe.rename(columns=str.lower, level='D')
    # no cost, transaction fees, spread-crossing costs, both (Q_49)
    fee_variants = [(0, 0, ''), (1, 0, '_tf'), (0, 1, '_basc'), (1, 1, '_tf_basc')]
    proba_sharpe = proba_sharpe.round(2)
    d_label_map = {d: rf'\textit{{{d}}}' for d in d_order.categories}
    market_label_map = {0: '$X^S$', 1: '$X^{(S,O)}$'}
    sharpe = sharpe.rename(columns=market_label_map, level='market')
    sharpe = sharpe.rename(columns=d_label_map, level='D')
    proba_sharpe = proba_sharpe.rename(columns=market_label_map, level='market')
    proba_sharpe = proba_sharpe.rename(columns=d_label_map, level='D')
    aggregated_label = lambda value: '' if value == '' else str(float(value))
    sharpe.index = sharpe.index.set_levels([aggregated_label(v) for v in sharpe.index.levels[0]], level='aggregated')
    proba_sharpe.index = proba_sharpe.index.set_levels([aggregated_label(v) for v in proba_sharpe.index.levels[0]],
                                                       level='aggregated')
    sharpe_columns_order = \
        pd.MultiIndex.from_product([[pair for pair in pairs_order.categories.tolist()
                                     if pair in sharpe.columns.get_level_values('underlying_name')],
                                    market_order.categories.tolist()], names=['underlying_name', 'market'])
    sharpe_index_order_aggregated = pd.MultiIndex.from_tuples(
        [(agg, target, rf'\textit{{{d}}}') for agg in ['', str(float(1))] for target in ['returns', 'RV']
         for d in d_order.categories.tolist()
         if not ((target == 'returns' and agg in [str(float(1))]) or (target == 'RV' and agg == ''))],
        names=['aggregated', 'target', 'D']
    )
    sharpe_index_order_non_aggregated = \
        pd.MultiIndex.from_tuples([(agg, target, rf'\textit{{{d}}}') for agg in [str(float(0))] for target in ['RV']
                                   for d in d_order.categories.tolist()], names=['aggregated', 'target', 'D'])
    for aggregated, (tf_flag, spread_flag, fee_suffix) in itertools.product([False, True], fee_variants):
        tmp_sharpe = sharpe.xs((tf_flag, spread_flag), axis=0, level=[-2, -1]).stack('D')
        tmp_proba_sharpe = \
            proba_sharpe.xs((tf_flag, spread_flag), axis=0, level=[-2, -1]).stack('D')
        tmp_proba_sharpe.index = tmp_proba_sharpe.index.set_levels(tmp_proba_sharpe.index.levels[0].astype(str),
                                                                   level='aggregated')
        if not aggregated:
            tmp_sharpe = tmp_sharpe.reindex(sharpe_index_order_non_aggregated).reindex(sharpe_columns_order, axis=1)
            tmp_proba_sharpe = \
                tmp_proba_sharpe.reindex(sharpe_index_order_non_aggregated).reindex(sharpe_columns_order, axis=1)
        else:
            tmp_sharpe = tmp_sharpe.reindex(sharpe_index_order_aggregated).reindex(sharpe_columns_order, axis=1)
            tmp_proba_sharpe = \
                tmp_proba_sharpe.reindex(sharpe_index_order_aggregated).reindex(sharpe_columns_order, axis=1)
        tmp_sharpe = tmp_sharpe.astype(object)
        sharpe_xs = tmp_sharpe.xs('$X^S$', level=1, axis=1, drop_level=False)
        sharpe_x_so = tmp_sharpe.xs('$X^{(S,O)}$', level=1, axis=1, drop_level=False)
        xs_wins = pd.DataFrame(sharpe_xs.droplevel('market', axis=1).to_numpy(dtype=float)
                               >= sharpe_x_so.droplevel('market', axis=1).to_numpy(dtype=float),
                               index=tmp_sharpe.index, columns=sharpe_xs.columns)
        tmp_proba_sharpe = tmp_proba_sharpe.map(lambda x: rf'$\mathbf{{{x:.2f}}}$' if x > .95 else x)
        tmp_proba_sharpe = tmp_proba_sharpe.astype(object)
        def _bold_if(value, is_winner):
            if pd.isna(value):
                return value
            return rf'$\mathbf{{{value:.2f}}}$' if is_winner else f'${value:.2f}$'
        tmp_sharpe.loc[:, pd.IndexSlice[:, '$X^S$']] = np.vectorize(_bold_if, otypes=[object])(
            sharpe_xs.to_numpy(), xs_wins.to_numpy())
        tmp_sharpe.loc[:, pd.IndexSlice[:, '$X^{(S,O)}$']] = np.vectorize(_bold_if, otypes=[object])(
            sharpe_x_so.to_numpy(), ~xs_wins.to_numpy())
        with open(f'{out_folder}/'
                  f'sharpe{dict([(False, "_non_aggregated"), (True, "_aggregated")])[aggregated]}{fee_suffix}.tex',
                  'w') as sharpe_file:
            sharpe_file.write(sharpe_table_latex(tmp_sharpe.droplevel('aggregated', axis=0)))
        with open(f'{out_folder}/'
                  f'proba_sharpe{dict([(False, "_non_aggregated"), (True, "_aggregated")])[aggregated]}{fee_suffix}.tex',
                  'w') as proba_sharpe_file:
            proba_sharpe_file.write(sharpe_table_latex(tmp_proba_sharpe.droplevel('aggregated', axis=0)))
    start = datetime.fromisoformat(str(args.start_date))
    end = datetime.fromisoformat(str(args.end_date))
    rv = pl.scan_parquet(f'{args.target_path}/*/*/spot/*').select(['symbol', 'timestamp', 'mid_price[0]'])
    rv = rv.rename({'symbol': 'underlying_name',
                    'mid_price[0]': 'mid_price'}).with_columns([pl.col('timestamp').cast(pl.Datetime(time_unit='ms'))])
    rv = rv.filter(pl.col('timestamp').is_between(pl.lit(start), pl.lit(end), closed='left'))
    rv = rv.filter(pl.col('underlying_name').is_in(list(pairs_order.categories)))   # market RV of the paper pairs only
    # 5-minute returns of the last mid price of every 5-minute bar, across bar boundaries (as generate_features.py)
    rv = rv.sort(['underlying_name', 'timestamp']).group_by_dynamic(index_column='timestamp', every='5m',
                                                                    group_by='underlying_name')
    rv = rv.agg(pl.col('mid_price').last()).sort(['underlying_name', 'timestamp'])
    rv = rv.with_columns(pl.col('mid_price').log().diff().pow(2).over('underlying_name').alias('RV'))
    rv = rv.sort('timestamp')
    rv = rv.group_by('timestamp', maintain_order=True).agg(pl.col('RV').mean().alias('RV'))
    if args.regime_method == 'trailing':
        # Q_28: the market RV of the D days before the day, cut at the terciles of its own past values (at least 30
        # days): known when the day's positions are opened
        daily_rv = rv.group_by_dynamic(index_column='timestamp', every='1d').agg(pl.col('RV').sum()).collect() \
            .to_pandas().set_index('timestamp')['RV']
        frames = []
        for D in ['1D', '1W', '1M']:
            trailing = daily_rv.rolling(DAYS_CONVERTER[D], min_periods=DAYS_CONVERTER[D]).sum().shift()
            history = trailing.shift().expanding(min_periods=30)
            frames.append(pd.DataFrame({'timestamp': trailing.index, 'D': D, 'RV': trailing.values,
                                        'q33': history.quantile(1 / 3).values, 'q66': history.quantile(2 / 3).values}))
        rv = pl.from_pandas(pd.concat(frames, ignore_index=True)).with_columns(
            pl.col('timestamp').cast(pl.Datetime(time_unit='ms'))).drop_nulls(['RV', 'q33']).lazy()
    else:
        rv = pl.concat([rv.group_by_dynamic(index_column='timestamp', every=f'{DAYS_CONVERTER[D]}d')
                       .agg(pl.col('RV').sum()).with_columns(pl.lit(D).alias('D')) for D in ['1D', '1W', '1M']])
        full_ts = (
            pl.DataFrame({'timestamp': pl.datetime_range(start=start, end=end, interval='1d', eager=True,
                                                         closed='left', time_unit='ms')}))
        rv = \
            full_ts.lazy().join(rv.select('D').unique(), how='cross').join(rv, on=['timestamp', 'D'],
                                                                           how='left').sort(['D', 'timestamp'])
        rv = rv.with_columns(pl.col('RV').cast(pl.Float64).fill_null(strategy='forward').over('D'))
        rv = rv.with_columns([pl.col('RV').quantile(q).over('D').alias(name)
                              for q, name in [(1 / 3, 'q33'), (2 / 3, 'q66')]])
    rv = rv.with_columns((pl.when(pl.col('RV') <= pl.col('q33'))
                         .then(pl.lit(rf'\textit{{{VOL_REGIMES[0].lower()}}}'))
                         .when(pl.col('RV') <= pl.col('q66'))
                         .then(pl.lit(rf'\textit{{{VOL_REGIMES[1].lower()}}}'))
                         .otherwise(pl.lit(rf'\textit{{{VOL_REGIMES[2].lower()}}}')).alias('vol_regime')))
    rv = rv.drop(['q33', 'q66', 'RV'])
    # X^S and X^(S,O) are compared on the same days: for SOL/USDT and BNB/USDT the X^S strategy also trades before the
    # first X^(S,O) forecast, which made the two Sharpe ratios of a cell cover different periods
    pnl = {target: align_markets(frame) for target, frame in pnl.items()}
    pnl_returns = \
        pnl['returns'].droplevel(0, 1).stack('D', future_stack=True).stack('market', future_stack=True).stack()
    pnl_returns = pd.DataFrame(pnl_returns).rename(columns={0: 'returns'}).reset_index()
    pnl_returns = pnl_returns.merge(rv.collect().to_pandas(), on=['D', 'timestamp'], how='inner')
    pnl_returns_proba_sharpe = probabilistic_sharpe_ratio(pnl_returns, vol_regime=True)
    pnl_rv = \
        pnl['RV'].droplevel(0, 1).stack('D', future_stack=True).stack('market', future_stack=True).stack()
    pnl_rv = pd.DataFrame(pnl_rv).rename(columns={0: 'returns'}).reset_index()
    pnl_rv = pnl_rv.merge(rv.collect().to_pandas(), on=['D', 'timestamp'], how='inner')
    pnl_rv_proba_sharpe = probabilistic_sharpe_ratio(pnl_rv, vol_regime=True)
    pnl_proba_sharpe_vol_regime = pd.concat([pnl_returns_proba_sharpe, pnl_rv_proba_sharpe])
    # the mean P&L, Sharpe and probabilistic Sharpe ratio tables of the paper (unconditional and by regime)
    write_paper_pnl_tables(pnl, pd.concat([pnl_returns, pnl_rv], ignore_index=True), out_folder, fee_variants)
    # Q_56, Q_58: Sharpe-ratio uncertainty and paired differences; Q_59: trading diagnostics
    write_sharpe_inference(pnl, out_folder, fee_variants)
    write_diagnostics(pnl, all_diagnostics if not args.load_pnl else [], out_folder)
    pnl_proba_sharpe_vol_regime = \
        pnl_proba_sharpe_vol_regime.rename(index=lambda x: rf'\textit{{{x.lower()}}}', level='D')
    pnl_proba_sharpe_vol_regime = pnl_proba_sharpe_vol_regime.rename(columns=market_label_map, level='market')
    pnl_returns = pnl_returns.groupby(
        ['aggregated', 'target', 'transaction_fees', 'spread', 'vol_regime', 'D', 'underlying_name', 'market'],
        dropna=False)[['returns']]
    pnl_returns_mean = pnl_returns.mean()
    pnl_returns_std = pnl_returns.std()
    sharpe_pnl_per_vol_regime_returns = \
        (pnl_returns_mean / pnl_returns_std).mul(regime_annualisation(pnl_returns.count()))
    pnl_rv = \
        pnl_rv.groupby(['aggregated', 'target', 'transaction_fees', 'spread', 'vol_regime', 'D', 'underlying_name',
                        'market'])[['returns']]
    pnl_rv_mean = pnl_rv.mean()
    pnl_rv_std = pnl_rv.std()
    sharpe_pnl_per_vol_regime_rv = (pnl_rv_mean / pnl_rv_std).mul(regime_annualisation(pnl_rv.count()))
    sharpe_pnl_per_vol_regime = pd.concat([sharpe_pnl_per_vol_regime_returns, sharpe_pnl_per_vol_regime_rv])
    sharpe_pnl_per_vol_regime = sharpe_pnl_per_vol_regime.rename(columns={'returns': 'sharpe'})
    sharpe_pnl_per_vol_regime.index = \
        sharpe_pnl_per_vol_regime.index.set_levels(sharpe_pnl_per_vol_regime.index.levels[0].fillna(''),
                                                   level='aggregated')
    sharpe_pnl_per_vol_regime = \
        pd.pivot(sharpe_pnl_per_vol_regime.reset_index(),
                 index=['aggregated', 'target', 'vol_regime', 'D', 'transaction_fees', 'spread'],
                 columns=['underlying_name', 'market'], values='sharpe').round(2)
    sharpe_pnl_per_vol_regime = sharpe_pnl_per_vol_regime.rename(columns=market_label_map, level='market')
    sharpe_pnl_per_vol_regime = \
        sharpe_pnl_per_vol_regime.rename(index=lambda x: rf'\textit{{{x.lower()}}}', level='D')
    sharpe_pnl_per_vol_regime_aggregated = pd.MultiIndex.from_tuples(
        [(agg, target, rf'\textit{{{vol_regime}}}', rf'\textit{{{d}}}') for agg in ['', 1]
         for target in ['returns', 'RV']
         for vol_regime in volatility_order.categories.tolist()
         for d in d_order.categories.tolist()
         if not ((target == 'returns' and agg in [1]) or (target == 'RV' and agg == ''))],
        names=['aggregated', 'target', 'vol_regime', 'D']
    )
    sharpe_pnl_per_vol_regime_non_aggregated = pd.MultiIndex.from_tuples(
        [(agg, target, rf'\textit{{{vol_regime}}}', rf'\textit{{{d}}}')
         for agg in [0]
         for target in ['RV']
         for vol_regime in volatility_order.categories.tolist()
         for d in d_order.categories.tolist()], names=['aggregated', 'target', 'vol_regime', 'D']
    )
    for aggregated, (tf_flag, spread_flag, fee_suffix) in itertools.product([False, True], fee_variants):
        fee_sharpe = sharpe_pnl_per_vol_regime.xs((tf_flag, spread_flag), axis=0, level=['transaction_fees', 'spread'])
        fee_proba_sharpe = pnl_proba_sharpe_vol_regime.xs((tf_flag, spread_flag), axis=0, level=['transaction_fees', 'spread'])
        if not aggregated:
            tmp_sharpe = fee_sharpe.reindex(sharpe_pnl_per_vol_regime_non_aggregated)
            tmp_sharpe = tmp_sharpe.reindex(sharpe_columns_order, axis=1)
            tmp_proba_sharpe = fee_proba_sharpe.reindex(sharpe_pnl_per_vol_regime_non_aggregated).round(2)
            tmp_proba_sharpe = tmp_proba_sharpe.reindex(sharpe_columns_order, axis=1)
        else:
            tmp_sharpe = fee_sharpe.reindex(sharpe_pnl_per_vol_regime_aggregated)
            tmp_sharpe = tmp_sharpe.reindex(sharpe_columns_order, axis=1)
            tmp_proba_sharpe = fee_proba_sharpe.reindex(sharpe_pnl_per_vol_regime_aggregated).round(2)
            tmp_proba_sharpe = tmp_proba_sharpe.reindex(sharpe_columns_order, axis=1)
        tmp_sharpe = tmp_sharpe.round(2)
        tmp_sharpe = tmp_sharpe.astype(object)
        sharpe_per_volatility_regime_xs = tmp_sharpe.xs('$X^S$', level=1, axis=1, drop_level=False)
        sharpe_per_volatility_regime_x_so = tmp_sharpe.xs('$X^{(S,O)}$', level=1, axis=1, drop_level=False)
        xs_wins = pd.DataFrame(
            sharpe_per_volatility_regime_xs.droplevel('market', axis=1).to_numpy(dtype=float)
            >= sharpe_per_volatility_regime_x_so.droplevel('market', axis=1).to_numpy(dtype=float),
            index=tmp_sharpe.index, columns=sharpe_per_volatility_regime_xs.columns,
        )
        tmp_proba_sharpe = tmp_proba_sharpe.map(lambda x: rf'$\mathbf{{{x:.2f}}}$' if x > .95 else x)
        tmp_proba_sharpe = tmp_proba_sharpe.astype(object)
        def _bold_if(value, is_winner):
            if pd.isna(value):
                return value
            return rf'$\mathbf{{{value:.2f}}}$' if is_winner else f'${value:.2f}$'
        tmp_sharpe.loc[:, pd.IndexSlice[:, '$X^S$']] = np.vectorize(_bold_if, otypes=[object])(
            sharpe_per_volatility_regime_xs.to_numpy(), xs_wins.to_numpy())
        tmp_sharpe.loc[:, pd.IndexSlice[:, '$X^{(S,O)}$']] = np.vectorize(_bold_if, otypes=[object])(
            sharpe_per_volatility_regime_x_so.to_numpy(), ~xs_wins.to_numpy())
        with open(f'{out_folder}/'
                  f'sharpe_per_volatility{dict([(False, "_non_aggregated"), (True, "_aggregated")])[aggregated]}{fee_suffix}.tex',
                  'w') as sharpe_file:
            sharpe_file.write(sharpe_table_latex(tmp_sharpe.droplevel('aggregated', axis=0)))
        with open(f'{out_folder}/'
                  f'proba_sharpe_per_volatility'
                  f'{dict([(False, "_non_aggregated"),(True, "_aggregated")])[aggregated]}{fee_suffix}.tex',
                  'w') as proba_sharpe_file:
            proba_sharpe_file.write(sharpe_table_latex(tmp_proba_sharpe.droplevel('aggregated', axis=0)))