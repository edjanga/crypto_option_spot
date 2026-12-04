from constants import *
from itertools import product
import numpy as np
import pandas as pd
import torch
from typing import List, Optional
import polars as pl
torch.set_float32_matmul_precision('high')

# days to maturity of the options entering the IV features and the near-ATM relative spreads (Q_3, Q_11)
IV_MIN_DAYS, IV_MAX_DAYS = 7, 60
# log-moneyness of the wings of the IV features: puts in [-0.15, -0.05], calls in [0.05, 0.15]
IV_WING = (.05, .15)


def pl_every(freq: str) -> str:
    """A pandas-style frequency ('15min', '1h', '1D') in polars' notation ('15m', '1h', '1d')."""
    return freq.replace('min', 'm').replace('D', 'd').replace('W', 'w')


def n_bars(span: str, freq: str) -> int:
    """Number of bars of length freq in span (0 when span is shorter than freq)."""
    return int(pd.to_timedelta(span) // pd.to_timedelta(freq))


COIN_QUOTE_THRESHOLD = 1e-4     # median mid / underlying below this: the option is quoted in coin (inverse option)
COIN_TICK = 1e-4                # Deribit tick of coin-quoted options (0.0001; 0.0005 above 0.005 is a multiple of it)
COIN_QUOTED = ('BTCUSDT', 'ETHUSDT')    # Deribit quotes BTC and ETH options in coin, SOL and BNB options in USDC
MIN_ON_GRID = .9                # share of last_price / underlying_price on the coin tick grid required for BTC and ETH
MAX_TRADE_SHARE = .25           # a larger share of snapshots with a new trade is implausible: the run is stopped


def last_price_in_quote_units(frame: pl.LazyFrame, label: str = '') -> tuple:
    """Trade detection on the chain snapshots (Q_13). Returns (frame, new_trade, previous_mid, mode): frame with the
    columns _last_q and _mid_q, the last traded price and the mid-quote in the option's quote currency; new_trade, true
    at the first snapshot where a contract's last traded price changes; previous_mid, the mid-quote of the previous
    snapshot in the same currency, against which the trade is classified (frame sorted by symbol and timestamp).
    BTC and ETH options are quoted in coin, but the chain files store their prices in USD, converted at the underlying
    price of each snapshot: a stored last price moves with the underlying at every snapshot although no trade happened.
    Their prices are converted back to coin (last price rounded to the tick, which removes the float noise of the
    conversion) before any comparison; the run stops if fewer than MIN_ON_GRID of the converted last prices lie on the
    tick grid, i.e., if the files are not stored as assumed. SOL and BNB options, quoted in USDC, are compared as
    stored."""
    S = pl.col('underlying_price').cast(pl.Float64)
    ticks = pl.col('last_price') / S / COIN_TICK
    stats = frame.select(
        pl.col('underlying_name').first().alias('name'),
        ((ticks - ticks.round()).abs() < 1e-3).filter(pl.col('last_price') > 0).mean().alias('on_grid')
    ).collect().row(0, named=True)
    on_grid = stats['on_grid'] if stats['on_grid'] is not None else 0.
    if stats['name'] in COIN_QUOTED:
        if on_grid < MIN_ON_GRID:
            raise ValueError(f'[{label}] only {100 * on_grid:.1f}% of last_price / underlying_price on the coin tick '
                             f'grid: the {stats["name"]} chain is not stored in USD at the underlying price as assumed')
        frame = frame.with_columns((ticks.round() * COIN_TICK).alias('_last_q'), (pl.col('mid_price') / S).alias('_mid_q'))
        mode = f'coin (prices / underlying_price, last price rounded to the tick; {100 * on_grid:.1f}% on the grid)'
    else:
        frame = frame.with_columns(pl.col('last_price').alias('_last_q'), pl.col('mid_price').alias('_mid_q'))
        mode = f'as stored ({100 * on_grid:.1f}% on the coin tick grid)'
    # previous non-null values of the contract: some files hold empty rows between snapshots
    last, previous_last = pl.col('_last_q'), pl.col('_last_q').forward_fill().shift().over('symbol')
    new_trade = (last.is_not_null() & previous_last.is_not_null() & (last != previous_last)).fill_null(False)
    previous_mid = pl.col('_mid_q').forward_fill().shift().over('symbol')
    if label:
        print(f'[{label}] trade detection: {mode}', flush=True)
    return frame, new_trade, previous_mid, mode


def check_trade_share(snapshots: pl.DataFrame, label: str) -> None:
    """Prints the share of snapshots with a new trade and stops the run if it is implausible (MAX_TRADE_SHARE)."""
    share = snapshots.filter(~pl.col('_carry'))['_new_trade'].mean() if snapshots.height else None
    print(f'[{label}] new trades: {100 * (share or 0):.3f}% of snapshots', flush=True)
    if share is not None and snapshots.height > 1_000 and share > MAX_TRADE_SHARE:
        raise ValueError(f'[{label}] {100 * share:.1f}% of snapshots with a new trade: last_price is not a traded price')


class FeatureBuilder:
    def __init__(self):
        pass

    ####################################################################################################################
    ## Underlying market
    ####################################################################################################################
    @staticmethod
    def base_returns(spot: pl.LazyFrame, base_freq: str = BASE_RETURN_FREQ,
                     max_gap: str = MAX_RETURN_GAP) -> pl.LazyFrame:
        """Log returns of the last mid price of every base_freq bar (columns underlying_name, timestamp, r).
        The returns are computed on the continuous series of every pair, so the return across the boundary of two
        sampling intervals is kept; a return spanning a gap in the prices longer than max_gap is discarded (Q_9)."""
        bars = (spot.filter(pl.col('mid') > 0).sort(['underlying_name', 'timestamp'])
                .group_by_dynamic(index_column='timestamp', every=pl_every(base_freq), group_by='underlying_name')
                .agg(pl.col('mid').last()))
        bars = bars.sort(['underlying_name', 'timestamp']).with_columns(
            pl.col('mid').log().diff().over('underlying_name').alias('r'),
            pl.col('timestamp').diff().over('underlying_name').alias('gap'))
        max_gap = pl.duration(seconds=int(pd.to_timedelta(max_gap).total_seconds()))
        bars = bars.with_columns(pl.when(pl.col('gap') <= max_gap).then(pl.col('r')).otherwise(None).alias('r'))
        return bars.select(['underlying_name', 'timestamp', 'mid', 'r'])

    @staticmethod
    def returns_moments(data: pl.DataFrame | pl.LazyFrame, freq: str, upperbound: int = 6) -> pl.DataFrame:
        """Return, RV and realized moments of every sampling interval of length freq, from the base_freq returns r
        inside the interval (Q_17): returns = sum r, RV = m2 = sum r^2 and, for p = 3..6, the standardized realized
        moment m_p = K^(p/2 - 1) sum r^p / (sum r^2)^(p/2), K the number of intervals per day. The moments are left
        missing when the interval has no price change (m2 = 0)."""
        if isinstance(data, pl.DataFrame):
            data = data.lazy()
        data = data.drop_nulls('r').sort(['underlying_name', 'timestamp'])
        K = n_bars('1D', freq)
        aggs = [pl.col('r').sum().alias('returns'), (pl.col('r') ** 2).sum().alias('RV'),
                pl.col('r').count().alias('n_returns')]
        aggs += [(pl.col('r') ** p).sum().alias(f'm{p}') for p in range(2, upperbound + 1)]
        moments = data.group_by_dynamic(index_column='timestamp', every=pl_every(freq), group_by='underlying_name') \
            .agg(aggs)
        m2 = pl.when(pl.col('m2') > 0).then(pl.col('m2').cast(pl.Float64)).otherwise(None)
        moments = moments.with_columns([(pl.col(f'm{p}') * float(K ** (p / 2 - 1)) / m2.pow(p / 2)).alias(f'm{p}')
                                        for p in range(3, upperbound + 1)])
        return moments.drop('n_returns').collect()

    @staticmethod
    def lags(data: pl.DataFrame | pl.LazyFrame, features: List[str] = ['RV'] + [f'm{i}' for i in range(2, 7)],
             freq: str = BASE_FEATURE_FREQ) -> pl.LazyFrame:
        """Lagged features. Intraday lag l: the mean of the feature over the l / freq bars before the current bar
        (Q_18; the rows are bars of length freq); a lag shorter than freq is not built. Interday lag (1W, 1M): the
        mean over the previous calendar week / month. Every lag ends before the current bar: no look-ahead. Bars
        where the feature is missing (e.g. the put-call ratio of a bar without a call trade) are skipped: a lag is the
        mean of the available values in its window, missing only when the whole window is."""
        data = data.lazy().sort(['underlying_name', 'timestamp'])
        intraday_lags_exprs = []
        for lag in INTRADAY_LAGS:
            window_size = n_bars(lag, freq)
            if window_size < 1:
                continue
            for feature in features:
                intraday_lags_exprs.append(pl.col(feature).rolling_mean(window_size, min_samples=1).shift()
                                           .over('underlying_name').alias(f'{feature}_{lag}'))
        feature_lags = data.with_columns(intraday_lags_exprs)
        all_feature_lag_pairs = []
        for lag in INTERDAY_LAGS:
            feature_lag = list(product(features, [lag]))
            all_feature_lag_pairs.extend(feature_lag)
            pl_lag = f'{lag[:-1]}mo' if 'M' in lag else lag.lower()
            feature_interday_lag = \
                (data.group_by_dynamic(index_column='timestamp', every=pl_lag, group_by='underlying_name')
                 .agg([pl.col(feature).mean().alias(f'{feature}_{lag}') for feature, lag in feature_lag]))
            feature_interday_lag = feature_interday_lag.select(
                [pl.col('underlying_name'), pl.col('timestamp')] +
                [pl.col(f'{feature}_{lag}').shift(1).over('underlying_name') for feature, lag in feature_lag])
            feature_lags = feature_lags.join(feature_interday_lag, on=['underlying_name', 'timestamp'], how='left')
        feature_lags = feature_lags.sort(['underlying_name', 'timestamp']).with_columns(
            [pl.col(f'{feature}_{lag}').fill_null(strategy='forward').over('underlying_name')
             for feature, lag in all_feature_lag_pairs])
        return feature_lags

    ####################################################################################################################
    ## Option market. Every builder returns one row per (underlying_name, bar), the bar labelled by its start, built
    ## from the snapshots inside the bar; generate_features.py shifts the contemporaneous values by one bar.
    ####################################################################################################################
    @staticmethod
    def _bars(data: pl.LazyFrame, freq: str, aggs: list, group: Optional[List[str]] = None) -> pl.LazyFrame:
        keys = ['underlying_name'] + (group or [])
        return data.sort(keys + ['timestamp']).group_by_dynamic(index_column='timestamp', every=pl_every(freq),
                                                                 group_by=keys).agg(aggs)

    @staticmethod
    def exposure_expressions(position: str) -> dict:
        """Black-Scholes exposures (r = 0) of the signed dealer position `position`, row by row. 'moneyness' is the
        log-moneyness k = log(K/F), F = S; sigma is the mark IV, tau the time to maturity in years.
        gex = position Gamma S^2, vex = gex tau sigma^2 = sigma vega, vax = gex (k + tau sigma^2 / 2) = sigma S vanna,
        vox = vax (k - tau sigma^2 / 2) / sigma^2 = volga."""
        iv2 = pl.when(pl.col('mark_iv') > 0).then(pl.col('mark_iv') ** 2).otherwise(None)
        gex = pl.col(position) * pl.col('gamma') * pl.col('underlying_price') ** 2
        vax = gex * (pl.col('moneyness') + .5 * pl.col('tau') * iv2)
        return {'gex': gex, 'vex': gex * pl.col('tau') * iv2, 'vax': vax,
                'vox': vax * (pl.col('moneyness') - .5 * pl.col('tau') * iv2) / iv2}

    def compute_exposure(self, data: pl.LazyFrame, freq: str, extended: bool = False) -> pl.LazyFrame:
        """Trade-implied dealer exposures summed over the contracts and snapshots of every bar: a flow, not an
        inventory (Q_12). data: the snapshots with a new trade, netDealerExposure = -trade sign x volume.
        extended (Q_14, Q_15): expo_{x}_share = sum / sum of absolute values (signed share in [-1, 1], free of
        units, multipliers and currencies), expo_{x}_short / expo_{x}_long by maturity (SHORT_MATURITY_DAYS) and
        expo_{x}_atm / expo_{x}_wing by moneyness (|k| <= NEAR_ATM_LOG_MONEYNESS or not)."""
        expressions = self.exposure_expressions('netDealerExposure')
        data = data.with_columns([e.alias(name) for name, e in expressions.items()])
        short = pl.col('tau') < SHORT_MATURITY_DAYS / 360
        aggs = [pl.col(x).sum() for x in EXPOSURE]
        if extended:
            aggs += [(pl.col(x).sum() / pl.col(x).abs().sum()).alias(f'expo_{x}_share') for x in EXPOSURE]
            aggs += [pl.col(x).filter(short).sum().alias(f'expo_{x}_short') for x in EXPOSURE]
            aggs += [pl.col(x).filter(~short).sum().alias(f'expo_{x}_long') for x in EXPOSURE]
            near = pl.col('moneyness').abs() <= NEAR_ATM_LOG_MONEYNESS
            aggs += [pl.col(x).filter(near).sum().alias(f'expo_{x}_atm') for x in EXPOSURE]
            aggs += [pl.col(x).filter(~near).sum().alias(f'expo_{x}_wing') for x in EXPOSURE]
        return self._bars(data, freq, aggs)

    def inventory_exposure(self, quotes: pl.LazyFrame, freq: str) -> pl.LazyFrame:
        """Inventory-based exposures (Q_12): inv_{x} sums, over the live contracts, the exposure of the cumulated
        signed dealer position of every contract ('position', the sum of its trade-implied flows since its first
        observation; initial inventory taken as zero) at the contract's last snapshot of the bar. Expired contracts
        drop out with their last snapshot."""
        expressions = self.exposure_expressions('position')
        last = (quotes.sort(['underlying_name', 'symbol', 'timestamp'])
                .group_by_dynamic(index_column='timestamp', every=pl_every(freq), group_by=['underlying_name', 'symbol'])
                .agg(pl.all().exclude(['underlying_name', 'symbol', 'timestamp']).last()))
        last = last.with_columns([e.alias(f'inv_{name}') for name, e in expressions.items()])
        return last.group_by(['underlying_name', 'timestamp']).agg([pl.col(f'inv_{x}').sum() for x in EXPOSURE])

    def put_call_ratio(self, data: pl.LazyFrame, freq: str, extended: bool = False) -> pl.LazyFrame:
        """PCR = put volume / call volume of the bar's new trades (volume: quoted size, see generate_features.py);
        missing when no call traded. extended (Q_65): spcr, the net buyer-initiated put minus call volume over the
        total volume, and dflow, the buyer-initiated minus seller-initiated delta-weighted dollar flow (when the
        chain carries the delta)."""
        is_put, is_call = pl.col('type') == 'put', pl.col('type') == 'call'
        aggs = [pl.col('volume').filter(is_put).sum().alias('put_volume'),
                pl.col('volume').filter(is_call).sum().alias('call_volume')]
        if extended:
            signed = pl.col('trade') * pl.col('volume')
            aggs += [((signed.filter(is_put).sum() - signed.filter(is_call).sum()) / pl.col('volume').sum())
                     .alias('spcr')]
            if 'delta' in data.collect_schema().names():
                aggs.append((signed * pl.col('delta') * pl.col('underlying_price')).sum().alias('dflow'))
        out = self._bars(data, freq, aggs)
        out = out.with_columns(pl.when(pl.col('call_volume') > 0).then(pl.col('put_volume') / pl.col('call_volume'))
                               .otherwise(None).alias('pcr'))
        return out.drop(['put_volume', 'call_volume'])

    def spread(self, quotes: pl.LazyFrame, freq: str, extended: bool = False) -> pl.LazyFrame:
        """spread_call / spread_put: mean absolute bid-ask spread (ask minus bid price) over the valid two-sided
        quotes of the bar. extended (Q_11): rel_spread_call / rel_spread_put, the median relative spread
        (spread / mid) of near-ATM quotes (|k| <= NEAR_ATM_LOG_MONEYNESS) with IV_MIN_DAYS to IV_MAX_DAYS to maturity
        and a price of at least MIN_OPTION_PRICE_USD, a fixed segment of the chain, so that changes in the mix of
        contracts do not move it."""
        valid = (pl.col('mid_price') > 0) & (pl.col('spread') >= 0)
        aggs = [pl.col('spread').filter(valid & (pl.col('type') == t)).mean().alias(f'spread_{t}')
                for t in ['call', 'put']]
        if extended:
            days = pl.col('tau') * 360
            segment = valid & (pl.col('moneyness').abs() <= NEAR_ATM_LOG_MONEYNESS) & \
                days.is_between(IV_MIN_DAYS, IV_MAX_DAYS) & (pl.col('mid_usd') >= MIN_OPTION_PRICE_USD)
            aggs += [(pl.col('spread') / pl.col('mid_price')).filter(segment & (pl.col('type') == t)).median()
                     .alias(f'rel_spread_{t}') for t in ['call', 'put']]
        return self._bars(quotes, freq, aggs)

    def activity(self, data: pl.LazyFrame, freq: str, extended: bool = False) -> pl.LazyFrame:
        """Trading activity across the moneyness groups ATM and ITM ('informed'), OTM ('institutional'), DOTM and
        DITM ('retail'): is_{group} = 1 for the group with the most new trades in the bar (Q_16: ties go to the first
        group in the order informed, institutional, retail; a bar without trade has all indicators at zero, set
        when the bars are completed in generate_features.py). extended: share_{group}, the share of the bar's
        new trades in each group, and share_entropy, the entropy of these shares (0: one group only; log 3: even;
        missing in a bar without trade)."""
        group = pl.when(pl.col('moneyness_label').is_in(['ATM', 'ITM'])).then(pl.lit('informed')) \
            .when(pl.col('moneyness_label') == 'OTM').then(pl.lit('institutional')).otherwise(pl.lit('retail'))
        groups = ['informed', 'institutional', 'retail']
        counts = self._bars(data.with_columns(group.alias('group')), freq,
                            [(pl.col('group') == g).sum().alias(f'n_{g}') for g in groups])
        best = pl.concat_list([pl.col(f'n_{g}') for g in groups]).list.arg_max()
        total = pl.sum_horizontal([pl.col(f'n_{g}') for g in groups])
        out = counts.with_columns([((best == i) & (total > 0)).cast(pl.UInt8).alias(f'is_{g}')
                                   for i, g in enumerate(groups)])
        if extended:
            out = out.with_columns([(pl.col(f'n_{g}') / total).alias(f'share_{g}') for g in groups])
            out = out.with_columns((-pl.sum_horizontal([pl.when(pl.col(f'share_{g}') > 0)
                                                        .then(pl.col(f'share_{g}') * pl.col(f'share_{g}').log())
                                                        .otherwise(0.) for g in groups]))
                                   .alias('share_entropy'))
        return out.drop([f'n_{g}' for g in groups])

    def implied_volatility(self, quotes: pl.LazyFrame, freq: str) -> pl.LazyFrame:
        """IV features (Q_3), from the mark IV of the bar's quotes with IV_MIN_DAYS to IV_MAX_DAYS to maturity:
        iv_atm (|k| <= NEAR_ATM_LOG_MONEYNESS), iv_rr = call wing - put wing (risk reversal: skew), iv_bf = mean of the
        wings - iv_atm (butterfly: curvature), iv_term = ATM IV at 30-60 days - ATM IV at 7-14 days (term slope)."""
        days, k = pl.col('tau') * 360, pl.col('moneyness')
        window = days.is_between(IV_MIN_DAYS, IV_MAX_DAYS) & (pl.col('mark_iv') > 0)
        atm = k.abs() <= NEAR_ATM_LOG_MONEYNESS
        put_wing = (pl.col('type') == 'put') & k.is_between(-IV_WING[1], -IV_WING[0])
        call_wing = (pl.col('type') == 'call') & k.is_between(IV_WING[0], IV_WING[1])
        iv = pl.col('mark_iv')
        out = self._bars(quotes, freq, [
            iv.filter(window & atm).mean().alias('iv_atm'), iv.filter(window & put_wing).mean().alias('_put'),
            iv.filter(window & call_wing).mean().alias('_call'),
            iv.filter(atm & days.is_between(30, 60) & (iv > 0)).mean().alias('_long'),
            iv.filter(atm & days.is_between(7, 14) & (iv > 0)).mean().alias('_short')])
        return out.with_columns((pl.col('_call') - pl.col('_put')).alias('iv_rr'),
                                ((pl.col('_call') + pl.col('_put')) / 2 - pl.col('iv_atm')).alias('iv_bf'),
                                (pl.col('_long') - pl.col('_short')).alias('iv_term')) \
            .drop(['_put', '_call', '_long', '_short'])


########################################################################################################################
## Volatility regimes, shared by generate_results.py and generate_mase_regimes.py (Q_28, Q_29)
########################################################################################################################
def market_rv(spot_features_path: str, pairs: List[str], measure: str = 'raw') -> pd.Series:
    """Market RV of every 15-minute bar, from the RV targets of spot_features.parquet.
    raw: cross-sectional mean of the pairs' RV (the paper); logz: cross-sectional mean of every pair's log RV
    standardized by its own mean and standard deviation over the previous 30 days (no pair dominates, no future
    information); btc: BTC/USDT RV alone. Pairs enter the mean from their first observation (changing coverage)."""
    rv = (pl.scan_parquet(spot_features_path).filter((pl.col('target') == 'RV') & (pl.col('freq') == '15min')
                                                     & pl.col('underlying_name').is_in(pairs))
          .select(['underlying_name', 'timestamp', 'target_values']).unique(maintain_order=True).collect().to_pandas())
    wide = rv.pivot_table(index='timestamp', columns='underlying_name', values='target_values').sort_index()
    if measure == 'raw':
        return wide.mean(axis=1)
    if measure == 'btc':
        return wide['BTCUSDT']
    if measure == 'logz':
        log_rv = np.log(wide.where(wide > 0))
        past = log_rv.shift().rolling('30D', min_periods=96 * 7)
        return ((log_rv - past.mean()) / past.std()).mean(axis=1)
    raise ValueError(f'unknown market RV measure {measure!r}')


def volatility_regimes(market: pd.Series, freqs: List[str], method: str = 'full',
                       labels: List[str] = VOL_REGIMES) -> pd.DataFrame:
    """Regime of every bar of every frequency (columns timestamp, volatility_regime, freq).
    full (the paper, ex post): the market RV of the bar, cut at the terciles of its whole-sample distribution.
    trailing (implementable, Q_28): the market RV of the previous day (the 96 bars before the bar, known at the
    bar's start), cut at the terciles of its own distribution up to the previous bar (expanding window, at least
    30 days)."""
    out = []
    for freq in freqs:
        if method == 'full':
            value = market.resample(freq).sum() if market.min() >= 0 else market.resample(freq).mean()
            regime = pd.qcut(value, q=[0, 1 / 3, 2 / 3, 1], labels=labels)
        elif method == 'trailing':
            day = market.rolling(96, min_periods=48).sum() if market.min() >= 0 else \
                market.rolling(96, min_periods=48).mean()
            day = day.shift().resample(freq).first()          # the previous day, as known at the bar's start
            history = day.shift().expanding(min_periods=n_bars('30D', freq))
            low, high = history.quantile(1 / 3), history.quantile(2 / 3)
            regime = pd.Series(np.select([day <= low, day <= high, day > high], labels, default=None),
                               index=day.index).where(low.notna() & day.notna())
        else:
            raise ValueError(f'unknown regime method {method!r}')
        frame = pd.DataFrame({'timestamp': regime.index, 'volatility_regime': regime.astype(object).values,
                              'freq': freq})
        out.append(frame.dropna(subset=['volatility_regime']))
    return pd.concat(out, ignore_index=True)
