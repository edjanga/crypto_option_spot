import argparse
import os
import shutil
from constants import *
import polars as pl
import pandas as pd
from model.lab import FeatureBuilder, pl_every, last_price_in_quote_units, check_trade_share
from itertools import product
from typing import List
from datetime import datetime
from dateutil.relativedelta import relativedelta
from model.lab import LABELS
from constants import INTRADAY_LAGS, INTERDAY_LAGS
LAGS = INTRADAY_LAGS+INTERDAY_LAGS
# a chain whose median mid price is below this share of the underlying price is quoted in coin, not in USD(T)
COIN_QUOTE_THRESHOLD = 1e-4


def return_option_chain_filename_interval(date: datetime, symbol: str, target_path: str) -> List[str]:
    dates = pd.date_range(start=date, end=date+relativedelta(days=30), freq='1D', inclusive='left')
    tmp = list(product([target_path], [symbol], dates))
    return [f'{path}/{sym}/{d.year}/options/{d.strftime(DATE_FORMAT)}' for path, sym, d in tmp]


def lag_label(feature: str) -> str:
    last = feature.split('_')[-1]
    return last if last in LAGS else 'contemporaneous'


def complete_grid(bars: pl.DataFrame, freq: str) -> pl.DataFrame:
    """Every bar from the first to the last of each pair (bars without any snapshot are added, with missing
    values), so that a shift by one row is a shift by one bar."""
    dtype = bars.schema['timestamp']
    grids = []
    for (name,), g in bars.group_by(['underlying_name']):
        grid = pl.datetime_range(g['timestamp'].min(), g['timestamp'].max(), interval=pl_every(freq), eager=True,
                                 time_unit=dtype.time_unit, time_zone=dtype.time_zone)
        grids.append(pl.DataFrame({'underlying_name': name, 'timestamp': grid}))
    return pl.concat(grids).join(bars, on=['underlying_name', 'timestamp'], how='left').sort(
        ['underlying_name', 'timestamp'])


def with_lag_and_freq(frame: pl.DataFrame, freq: str) -> pl.DataFrame:
    """Adds the lag of every feature (its suffix, or 'contemporaneous') and the sampling frequency."""
    labels = {f: lag_label(f) for f in frame['features'].unique().to_list()}
    return frame.with_columns(pl.col('features').replace_strict(labels, return_dtype=pl.String).alias('lag'),
                              pl.lit(freq).alias('freq'))


def to_long(frame: pl.DataFrame, freq: str) -> pl.DataFrame:
    out = frame.unpivot(index=['underlying_name', 'timestamp'], variable_name='features',
                        value_name='features_values')
    return with_lag_and_freq(out.with_columns(pl.col('features_values').cast(pl.Float64)), freq)


def utc(frame: pl.DataFrame) -> pl.DataFrame:
    """Timestamps as UTC microseconds, the dtype of the Parquet files read by the other scripts."""
    ts = pl.col('timestamp')
    zone = frame.schema['timestamp'].time_zone
    ts = ts.dt.replace_time_zone('UTC') if zone is None else ts.dt.convert_time_zone('UTC')
    return frame.with_columns(ts.dt.cast_time_unit('us'))


def write_parquet(frame: pl.DataFrame, path: str) -> None:
    """Writes through a temporary file renamed at the end, so that an interrupted run never leaves a partial file."""
    tmp = f'{path}.tmp'
    frame.write_parquet(tmp)
    os.replace(tmp, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script generating all option market based features presented in '
                                                 'the associated paper.\n')
    parser.add_argument('--start_date', type=str, help='Start date.', default='2023-01-01')
    parser.add_argument('--end_date', type=str, help='End date (excluded).', default='2025-07-01')
    parser.add_argument('--freq', type=str, help='Frequency used to resample and aggregate data',
                        default=BASE_FEATURE_FREQ)
    parser.add_argument('--options', type=int,
                        help='Tag indicating whether options dynamics are included in the models', default=0)
    parser.add_argument('--target_path', type=str, default='../data_centre',
                        help='Data directory. The features are written directly to <target_path>/spot_features.parquet '
                             'and <target_path>/option_features.parquet (no SQLite database or CSV export: SQLite '
                             'on a network file system fails with "disk I/O error" on tables of this size).')
    parser.add_argument('--extended', type=int, default=0,
                        help='1: also build the additional features of the robustness checks (Q_3, Q_11, Q_12, Q_14, '
                             'Q_15, Q_16, Q_19, Q_65), used by generate_results.py --feature_set extended.')
    args = parser.parse_args()
    print(f'[Generation]: Features {args} generation process has started..............................................')
    feature_builder = FeatureBuilder()
    extended = bool(args.extended)
    start, end = pd.Timestamp(args.start_date), pd.Timestamp(args.end_date)

    def in_sample(frame: pl.LazyFrame) -> pl.LazyFrame:
        ts = pl.col('timestamp').dt.replace_time_zone(None)
        return frame.filter((ts >= pl.lit(start.to_pydatetime())) & (ts < pl.lit(end.to_pydatetime())))
    ####################################################################################################################
    ## Spot market based features
    ####################################################################################################################
    if args.options == 0:
        raw = pl.scan_parquet(f'{args.target_path}/*/*/spot/*-*-*')
        columns = [pl.col('symbol').alias('underlying_name'), pl.col('timestamp'), pl.col('mid_price[0]').alias('mid')]
        if extended:
            columns.append(pl.col('spreads[0]').alias('quoted_spread'))
        raw = in_sample(raw.select(columns).filter(pl.col('underlying_name').is_in(SYMBOLS)))
        # returns and RV from 5-minute prices, the return across two sampling intervals included (bug fix); the
        # realized moments from the 5-minute returns inside every interval (Q_17)
        base = feature_builder.base_returns(raw.select(['underlying_name', 'timestamp', 'mid']))
        spot = feature_builder.returns_moments(data=base, freq=args.freq)
        base_features = ['RV'] + [f'm{i}' for i in range(2, 7)]
        extra_features = []
        if extended:                                                    # underlying benchmark features (Q_19)
            market = spot.group_by('timestamp').agg(pl.col('returns').mean().alias('mkt_ret'),
                                                     pl.col('RV').mean().alias('mkt_RV'))
            quoted = (raw.filter(pl.col('mid') > 0).sort(['underlying_name', 'timestamp'])
                      .group_by_dynamic(index_column='timestamp', every=pl_every(args.freq), group_by='underlying_name')
                      .agg((pl.col('quoted_spread') / pl.col('mid')).mean().alias('sspread')).collect())
            spot = spot.join(market, on='timestamp', how='left').join(quoted, on=['underlying_name', 'timestamp'],
                                                                      how='left')
            spot = spot.with_columns(pl.col('returns').alias('ret'))
            extra_features = ['ret', 'mkt_ret', 'mkt_RV', 'sspread']
        spot = feature_builder.lags(spot, base_features + extra_features, freq=args.freq).collect()
        # only lags of the additional features are used: their contemporaneous values overlap the target window
        spot = spot.drop(extra_features)
        targets = spot.select(['underlying_name', 'timestamp', 'returns', 'RV']).unpivot(
            index=['underlying_name', 'timestamp'], variable_name='target', value_name='target_values')
        features_spot = spot.drop(['returns', 'RV']).unpivot(index=['underlying_name', 'timestamp'],
                                                             variable_name='features', value_name='features_values')
        # the additional features enter the models of both targets; the others follow the paper (RV features for RV)
        shared = pl.col('features').str.starts_with(EXTENDED_SPOT_PREFIXES[0])
        for prefix in EXTENDED_SPOT_PREFIXES[1:]:
            shared = shared | pl.col('features').str.starts_with(prefix)
        own = features_spot.filter(~shared).with_columns(
            pl.when(pl.col('features').str.contains('RV')).then(pl.lit('RV')).otherwise(pl.lit('returns'))
            .alias('target'))
        both = features_spot.filter(shared)
        both = pl.concat([both.with_columns(pl.lit(t).alias('target')) for t in ['returns', 'RV']])
        features_spot = pl.concat([own, both])
        spot = targets.join(features_spot, on=['target', 'underlying_name', 'timestamp'])
        spot = with_lag_and_freq(spot.with_columns(pl.col('features_values').cast(pl.Float64),
                                                   pl.col('target_values').cast(pl.Float64)), args.freq)
        spot = utc(spot).select(['underlying_name', 'timestamp', 'target', 'target_values', 'features',
                                 'features_values', 'lag', 'freq'])
        write_parquet(spot, f'{args.target_path}/spot_features.parquet')
        print(f'[Insertion]: {spot.height:,} spot feature rows written to {args.target_path}/spot_features.parquet.')
    ####################################################################################################################
    ## Options market based features
    ####################################################################################################################
    else:
        date_interval = pd.date_range(start=args.start_date, end=end - pd.Timedelta(days=1), freq='30D',
                                      inclusive='both')
        lagged = ['gex', 'vax', 'vex', 'vox', 'pcr', 'spread_call', 'spread_put']
        # one Parquet file per pair, combined into option_features.parquet at the end
        parts = f'{args.target_path}/option_features_parts'
        shutil.rmtree(parts, ignore_errors=True)
        os.makedirs(parts)
        for symbol in SYMBOLS:
            print(f'[Insertion]: Process to generate option features for {symbol} has started.........................')
            carry = None                    # last snapshot of every contract of the previous 30 days
            symbol_bars = []
            for date in date_interval:
                window = f'{date.strftime(DATE_FORMAT)} and {(date+relativedelta(days=30)).strftime(DATE_FORMAT)}'
                option_chain_filenames = [f for f in return_option_chain_filename_interval(
                    date=date, symbol=symbol, target_path=args.target_path) if os.path.exists(f)]
                if not option_chain_filenames:
                    print(f'[Features]: No data for {symbol} between {window}.')
                    continue
                print(f'[Features]: Generating option features for {symbol} between {window}.........................')
                options = in_sample(pl.scan_parquet(option_chain_filenames))
                names = options.collect_schema().names()
                # the files store log(S/K), S the spot price: from here on, moneyness is k = log(K/F) = log(K/S) (r = 0)
                options = options.with_columns(
                    pl.col('moneyness').neg(),
                    ((pl.col('expiration') - pl.col('timestamp')) / pl.duration(days=360)).alias('tau'),
                    # Deribit quotes no traded volume in the chain: Volume is the quoted size, the mean of the bid and
                    # ask amounts (Q_10), never cumulated or differenced
                    ((pl.col('ask_amount') + pl.col('bid_amount')) / 2).alias('volume'))
                # prices in coin (inverse options) or in USD(T): mid_usd is always in USD(T)
                ratio = options.select((pl.col('mid_price') / pl.col('underlying_price')).median()).collect().item()
                coin = ratio is not None and ratio < COIN_QUOTE_THRESHOLD
                options = options.with_columns(
                    (pl.col('mid_price') * (pl.col('underlying_price') if coin else 1.)).alias('mid_usd'))
                # last and mid prices in the option's quote currency (coin for BTC/ETH), and the trade rule (Q_13)
                options, new_trade, previous_mid, _ = last_price_in_quote_units(options, label=f'{symbol} {window}')
                keep = ['underlying_name', 'symbol', 'timestamp', 'type', 'moneyness', 'tau', 'last_price', 'mid_price',
                        '_last_q', '_mid_q', 'mid_usd', 'spread', 'volume', 'gamma', 'mark_iv', 'underlying_price'] + \
                       (['delta'] if 'delta' in names else [])
                snapshots = options.select(keep).with_columns(pl.lit(False).alias('_carry'), pl.lit(0.).alias('_pos0'))
                if carry is not None:
                    snapshots = pl.concat([carry.lazy(), snapshots], how='diagonal_relaxed')
                snapshots = snapshots.sort(['symbol', 'timestamp'])
                # Q_13: a trade is counted once, at the first snapshot where the contract's last traded price changes,
                # and classified against the mid-quote of the previous snapshot (the quote prevailing before the
                # trade); a trade at that mid-quote is not classified. A stale last price is therefore never counted
                # twice. Repeated trades at an unchanged price within five minutes cannot be seen in the snapshots.
                snapshots = snapshots.with_columns(new_trade.alias('_new_trade'),
                    pl.when(new_trade & (pl.col('_last_q') > previous_mid)).then(1)
                    .when(new_trade & (pl.col('_last_q') < previous_mid)).then(-1).otherwise(None).alias('trade'))
                # dealers take the passive side: flow = -trade x volume; position = cumulated flow of the contract
                snapshots = snapshots.with_columns((-pl.col('trade') * pl.col('volume')).fill_null(0.)
                                                   .alias('netDealerExposure'))
                snapshots = snapshots.with_columns(
                    (pl.col('_pos0').first().over('symbol') +
                     pl.when(pl.col('_carry')).then(0.).otherwise(pl.col('netDealerExposure')).cum_sum().over('symbol'))
                    .alias('position'))
                snapshots = snapshots.collect()
                check_trade_share(snapshots, f'{symbol} {window}')
                snapshots = snapshots.filter(~pl.col('_carry'))
                carry = (snapshots.group_by('symbol').agg(pl.all().sort_by('timestamp').last())
                         .filter(pl.col('tau') > 0)
                         .with_columns(pl.lit(True).alias('_carry'), pl.col('position').alias('_pos0'),
                                       pl.lit(None, dtype=pl.Int32).alias('trade')))
                quotes = snapshots.lazy()
                is_put, is_call = pl.col('type') == 'put', ~(pl.col('type') == 'put')
                # k = log(K/F): its lowest bin (K far below F = S) is deep in the money for a call and deep out of the
                # money for a put, so puts take LABELS in order and calls in reverse order
                moneyness_dtype = pl.Enum(LABELS)
                trades = quotes.filter(pl.col('trade').is_not_null()).with_columns(
                    pl.when(is_put).then(pl.col('moneyness').cut(MONEYNESS_BINS, labels=LABELS).cast(moneyness_dtype))
                    .when(is_call).then(pl.col('moneyness').cut(MONEYNESS_BINS, labels=LABELS[::-1])
                                        .cast(moneyness_dtype)).otherwise(None).alias('moneyness_label'))
                frames = [feature_builder.compute_exposure(trades, args.freq, extended),
                          feature_builder.put_call_ratio(trades, args.freq, extended),
                          feature_builder.activity(trades, args.freq, extended),
                          feature_builder.spread(quotes, args.freq, extended)]
                if extended:
                    frames += [feature_builder.inventory_exposure(quotes, args.freq),
                               feature_builder.implied_volatility(quotes, args.freq)]
                frames = [frame.collect() for frame in frames]
                bars = frames[0]
                for frame in frames[1:]:
                    bars = bars.join(frame, on=['underlying_name', 'timestamp'], how='full', coalesce=True)
                symbol_bars.append(bars)
            if not symbol_bars:
                print(f'[Insertion]: No option data for {symbol}.')
                continue
            # the whole history of the pair at once, so that rolling and interday lags run across the 30-day chunks
            bars = pl.concat(symbol_bars, how='diagonal_relaxed')
            bars = bars.group_by(['underlying_name', 'timestamp']).agg(pl.all().first())
            bars = complete_grid(bars, args.freq)
            # a bar without a new trade: no flow (exposures 0) and no active group (Q_16)
            zero = [c for c in bars.columns if c in EXPOSURE or c.startswith('is_') or
                    (c.startswith('expo_') and not c.endswith('_share'))]
            bars = bars.with_columns([pl.col(c).fill_null(0) for c in zero])
            features = lagged + ([c for c in bars.columns if c.startswith(('inv_', 'expo_', 'rel_spread_', 'spcr',
                                                                           'dflow', 'iv_'))] if extended else [])
            bars = feature_builder.lags(bars, features, freq=args.freq).collect()
            # look-ahead fix: a bar is labelled by its start, so its contemporaneous values are only known at its end;
            # shifted by one bar, the value at t uses the snapshots of [t - f, t) only (the lags are already shifted)
            contemporaneous = [c for c in bars.columns if c not in ('underlying_name', 'timestamp')
                               and lag_label(c) == 'contemporaneous']
            bars = bars.sort(['underlying_name', 'timestamp']).with_columns(
                [pl.col(c).shift().over('underlying_name') for c in contemporaneous])
            write_parquet(utc(to_long(bars, args.freq)), f'{parts}/{symbol}.parquet')
            print(f'[Insertion]: Option features for {symbol} written to {parts}/{symbol}.parquet.')
        out = f'{args.target_path}/option_features.parquet'
        pl.scan_parquet(f'{parts}/*.parquet').sink_parquet(f'{out}.tmp')
        os.replace(f'{out}.tmp', out)
        shutil.rmtree(parts, ignore_errors=True)
        print(f'[Insertion]: Option features written to {out}.')
