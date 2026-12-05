import itertools
from datetime import datetime
try:
    from tardis_dev import download_datasets            # tardis-dev >= 3: one function (the datasets module is gone)
except ImportError:                                     # tardis-dev 2.x: datasets.download, same arguments
    from tardis_dev import datasets as _tardis_datasets
    download_datasets = _tardis_datasets.download
from tardis_dev import get_exchange_details
from typing import List
import pandas as pd
from dotenv import load_dotenv
import os
import argparse
from dateutil.relativedelta import relativedelta
import polars as pl
import torch
import concurrent
import glob
import time

DATE_FORMAT = '%Y-%m-%d'
load_dotenv()
API_KEY = os.getenv('API_KEY')
INT_COLUMNS = ['strike_price', 'expiration', 'timestamp']
FLOAT_COLUMNS = ['last_price', 'bid_price', 'bid_amount', 'bid_iv', 'ask_price', 'ask_amount', 'mark_iv', 'delta',
                 'gamma', 'vega', 'theta', 'rho', 'ask_iv']
STR_COLUMNS = ['type', 'symbol']
SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'BNBUSDT']
ENGINE = 'cuda' if torch.cuda.is_available() else 'cpu'


def return_symbol(symbol: str) -> str:
    return symbol


def column_levels_book_snapshot(level: int = 25) -> List[str]:
    column_levels = [[f'asks[{lvl}].price', f'asks[{lvl}].amount', f'bids[{lvl}].price', f'bids[{lvl}].amount']
                     for lvl in range(0, level)]
    column_levels = list(itertools.chain.from_iterable(column_levels))
    return column_levels


def _read_orderbook_snapshot_symbol(target_path: str, date: datetime, symbol: str, column_levels: List[str]):
    tmp_book_snapshot = \
        pl.scan_csv(
            source=f'{target_path}/binance_book_snapshot_25_{date.strftime(DATE_FORMAT)}_{symbol}.csv.gz',
            schema_overrides=dict([(col, pl.Float32) for col in column_levels] +
                                  [(col, pl.Int64) for col in ['timestamp']]),
            low_memory=True).select(['symbol', 'timestamp'] + column_levels).sort(['timestamp'])
    tmp_book_snapshot = tmp_book_snapshot.with_columns([(pl.col('timestamp')/1_000).cast(pl.Datetime('ms', 'UTC'))])
    return symbol, tmp_book_snapshot.collect(engine='cpu')


def save_daily_orderbook_snapshot(target_path: str, date: datetime, freq: str) -> None:
    print(f'[PROCESSING]: Orderbook snapshot {date.strftime(DATE_FORMAT)} is being processed...')
    column_levels = column_levels_book_snapshot()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SYMBOLS)) as executor:
        futures = {executor.submit(_read_orderbook_snapshot_symbol, target_path, date, symbol, column_levels): symbol
                   for symbol in SYMBOLS}
        raw_by_symbol = dict(future.result() for future in concurrent.futures.as_completed(futures))
    for symbol in SYMBOLS:
        print(f'[PROCESSING]: Orderbook snapshot for {symbol} on {date.strftime(DATE_FORMAT)} is being '
              f'processed...')
        tmp_book_snapshot = raw_by_symbol[symbol].lazy()
        volume_expr = [
            (pl.col(f'asks[{i}].amount') + pl.col(f'bids[{i}].amount')).alias(f'volume[{i}]') for i in range(0, 25)
        ]
        spread_expr = [
            (pl.col(f'asks[{i}].price') - pl.col(f'bids[{i}].price')).alias(f'spreads[{i}]') for i in range(0, 25)
        ]
        mid_expr = \
            [(.5*(pl.col(f'bids[{i}].price') + pl.col(f'asks[{i}].price'))).alias(f'mid_price[{i}]') for i in
             range(0, 25)]
        tmp_book_snapshot = tmp_book_snapshot.group_by_dynamic(
            index_column='timestamp', every=freq, period=freq, closed='left', label='left').agg(pl.all().last())
        tmp_book_snapshot = tmp_book_snapshot.with_columns(volume_expr)
        tmp_book_snapshot = tmp_book_snapshot.with_columns(spread_expr)
        tmp_book_snapshot = tmp_book_snapshot.with_columns(mid_expr)
        os.makedirs(f'{target_path}/{symbol}/{date.year}/spot', exist_ok=True)
        tmp_book_snapshot.collect(engine=ENGINE).write_parquet(
            file=f'{target_path}/{symbol}/{date.year}/spot/{date.strftime(DATE_FORMAT)}')
        print(f'[GENERATED]: Orderbook snapshots for {symbol} on {date.strftime(DATE_FORMAT)} and has been '
              f'computed.')
        os.remove(f'{target_path}/binance_book_snapshot_25_{date.strftime(DATE_FORMAT)}_{symbol}.csv.gz')
    return None


def save_daily_option_chain(target_path: str, date: datetime, freq: str) -> None:
    underlying_prices = pl.scan_parquet(source=f'{target_path}/*/{date.year}/spot/{date.strftime(DATE_FORMAT)}').select(
        [pl.col('symbol').alias('underlying_name'), pl.col('timestamp'),
         pl.col('mid_price[0]').alias('underlying_price')]
    )
    option_chain_data = \
        pl.scan_csv(
            source=f'{target_path}/deribit_options_chain_{date.strftime(DATE_FORMAT)}_OPTIONS.csv.gz',
            schema_overrides=dict([(col, pl.Float64) for col in FLOAT_COLUMNS + ['open_interest', 'strike_price']] +
                                  [(col, pl.Int64) for col in INT_COLUMNS[1:]] +
                                  [(col, pl.String) for col in ['symbol', 'type']]),
            low_memory=True
        ).select(
            ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'open_interest', 'last_price',
             'bid_price', 'bid_amount', 'ask_price', 'ask_amount', 'mark_iv', 'delta', 'gamma', 'vega',
             'theta', 'rho', 'bid_iv', 'ask_iv']
        ).with_columns(
            (pl.col('symbol').str.replace('_', '-').str.split('-').list.get(0) + 'USDT').alias('underlying_name')
        ).sort(['symbol', 'timestamp'])
    option_chain_data = option_chain_data.with_columns([(pl.col('timestamp') // 1_000).cast(pl.Datetime('ms', 'UTC'))])
    for symbol in SYMBOLS:
        tmp_option_chain_data = option_chain_data.filter(pl.col('underlying_name') == symbol)
        if tmp_option_chain_data.limit(1).collect(engine=ENGINE).height != 0:
            print(f'[PROCESSING]: Option chain data for {symbol} on {date.strftime(DATE_FORMAT)} process has started..')
            tmp_option_chain_data = \
                tmp_option_chain_data.with_columns(pl.col('underlying_name').str.replace('MATICUSDT', 'XRPUSDT'))
            tmp_underlying_prices = underlying_prices.filter(pl.col('underlying_name') == symbol)
            tmp_option_chain_data = tmp_option_chain_data.sort(by=[pl.col('underlying_name'), pl.col('timestamp')])
            tmp_option_chain_data = \
                (tmp_option_chain_data.group_by_dynamic(index_column='timestamp', every=freq.replace('in', ''),
                                                        group_by='symbol', include_boundaries=False,
                                                        period=None).agg([pl.all().last()]))
            tmp_option_chain_data = \
                tmp_option_chain_data.join(tmp_underlying_prices, on=['underlying_name', 'timestamp'], how='left')
            tmp_option_chain_data = tmp_option_chain_data.with_columns([
                (pl.col('expiration') // 1_000).cast(pl.Datetime('ms', 'UTC')).alias('expiration'),
                (pl.col('mark_iv') / 100), (pl.col('ask_iv') / 100), (pl.col('bid_iv') / 100),
                (pl.col('underlying_price') / pl.col('strike_price')).log().alias('moneyness'),
                (pl.when(pl.col('underlying_name').is_in(SYMBOLS)).then(
                    pl.col('ask_price') * pl.col('underlying_price')).otherwise(pl.col('ask_price')))
                .alias('ask_price'),
                (pl.when(pl.col('underlying_name').is_in(SYMBOLS)).then(
                    pl.col('bid_price') * pl.col('underlying_price')).otherwise(pl.col('bid_price')))
                .alias('bid_price'),
                (pl.when(pl.col('underlying_name').is_in(SYMBOLS)).then(
                    pl.col('last_price') * pl.col('underlying_price')).otherwise(pl.col('last_price')))
                .alias('last_price')
            ])
            tmp_option_chain_data = \
                tmp_option_chain_data.with_columns([(.5 * (pl.col('bid_price') + pl.col('ask_price')))
                                                   .alias('mid_price'), (pl.col('ask_price') - pl.col('bid_price'))
                                                   .alias('spread')])
            os.makedirs(f'{target_path}/{symbol}/{date.year}/options', exist_ok=True)
            tmp_option_chain_data.collect(engine=ENGINE).write_parquet(
                file=f'{target_path}/{symbol}/{date.year}/options/{date.strftime(DATE_FORMAT)}')
            print(f'[PROCESSING]: Option chain data for {symbol} on {date.strftime(DATE_FORMAT)} has been processed.')
    return None


def _read_trades_symbol(trades: pl.LazyFrame, symbol: str):
    tmp_trades = trades.filter(pl.col('underlying_name') == symbol)
    try:
        if tmp_trades.limit(1).collect(engine='cpu').height == 0:
            return symbol, None
    except pl.exceptions.ComputeError:
        return symbol, None
    tmp_trades = tmp_trades.sort(by=[pl.col('underlying_name'), pl.col('timestamp')])
    tmp_trades = tmp_trades.with_columns(pl.col('timestamp').dt.cast_time_unit('ms'))
    return symbol, tmp_trades.collect(engine='cpu')


def save_daily_trades(target_path: str, date: datetime) -> None:
    print(f'[PROCESSING]: Trade data {date.strftime(DATE_FORMAT)} is being processed...')
    # this day's file only (deribit_trades_YYYY-MM-DD_OPTIONS.csv.gz): the other downloaded days are in the same folder
    trades = pl.scan_csv(source=f'{target_path}/*_trades_{date.strftime(DATE_FORMAT)}_*.csv.gz').select(
        [pl.col('symbol'), (pl.col('timestamp')).cast(pl.Datetime('us', 'UTC')), pl.col('side'), pl.col('price'),
         pl.col('amount'),
         (pl.col('symbol').str.replace('_', '-').str.split('-').list.get(0) + 'USDT').alias('underlying_name')]
    )
    underlying_prices = pl.scan_parquet(source=f'{target_path}/*/{date.year}/spot/{date.strftime(DATE_FORMAT)}')
    underlying_prices = underlying_prices.select([pl.col('symbol').alias('underlying_name'), pl.col('timestamp'),
                                                  pl.col('mid_price[0]')])
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SYMBOLS)) as executor:
        futures = [executor.submit(_read_trades_symbol, trades, symbol) for symbol in SYMBOLS]
        raw_by_symbol = dict(future.result() for future in concurrent.futures.as_completed(futures))
    for symbol in SYMBOLS:
        tmp_trades = raw_by_symbol[symbol]
        if tmp_trades is None:
            continue
        print(f'[PROCESSING]: Trade data for {symbol} on {date.strftime(DATE_FORMAT)} '
              f'is being processed......')
        tmp_underlying_prices = underlying_prices.filter(pl.col('underlying_name') == symbol)
        tmp_trades = \
            tmp_trades.lazy().join_asof(tmp_underlying_prices, on='timestamp', left_on=None, right_on=None,
                                        by='underlying_name')
        tmp_trades = tmp_trades.with_columns(
            [pl.when(pl.col('underlying_name').is_in(['BTCUSDT', 'ETHUSDT']))
             .then(pl.col('price') * pl.col('mid_price[0]')).otherwise(pl.col('price'))
             .alias('price')])
        os.makedirs(f'{target_path}/{symbol}/{date.year}/trades', exist_ok=True)
        try:
            tmp_trades.collect(engine=ENGINE).write_parquet(
                file=f'{target_path}/{symbol}/{date.year}/trades/{date.strftime(DATE_FORMAT)}')
            print(f'[PROCESSING]: Trade data for {symbol} on {date.strftime(DATE_FORMAT)} has been processed.')
        except pl.exceptions.ComputeError:
            continue
    return None


def _read_quotes_symbol(quotes: pl.LazyFrame, symbol: str):
    tmp_quotes = quotes.filter(pl.col('underlying_name') == symbol)
    if tmp_quotes.limit(1).collect(engine='cpu').height == 0:
        return symbol, None
    tmp_quotes = tmp_quotes.sort(by=[pl.col('underlying_name'), pl.col('timestamp')])
    tmp_quotes = tmp_quotes.with_columns(pl.col('timestamp').dt.cast_time_unit('ms'))
    return symbol, tmp_quotes.collect(engine='cpu')


def save_daily_quotes(target_path: str, date: datetime) -> None:
    quotes = pl.scan_csv(source=f'{target_path}/*_quotes_{date.strftime(DATE_FORMAT)}_*.csv.gz',
                         schema_overrides={'ask_amount': pl.Float64, 'bid_amount': pl.Float64}).select(
        [pl.col('symbol'), (pl.col('timestamp')).cast(pl.Datetime('us', 'UTC')), pl.col('ask_amount'),
         pl.col('ask_price'), pl.col('bid_price'), pl.col('bid_amount'),
         (pl.col('symbol').str.replace('_', '-').str.split('-').list.get(0) + 'USDT').alias('underlying_name')],
    )
    underlying_prices = pl.scan_parquet(source=f'{target_path}/*/{date.year}/spot/{date.strftime(DATE_FORMAT)}').select(
        [pl.col('symbol').alias('underlying_name'), pl.col('timestamp'), pl.col('mid_price[0]')]
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SYMBOLS)) as executor:
        futures = [executor.submit(_read_quotes_symbol, quotes, symbol) for symbol in SYMBOLS]
        raw_by_symbol = dict(future.result() for future in concurrent.futures.as_completed(futures))
    for symbol in SYMBOLS:
        tmp_quotes = raw_by_symbol[symbol]
        if tmp_quotes is None:
            continue
        print(f'[PROCESSING]: Quote data for {symbol} on {date.strftime(DATE_FORMAT)} is being processed...')
        tmp_underlying_prices = underlying_prices.filter(pl.col('underlying_name') == symbol)
        tmp_quotes = \
            tmp_quotes.lazy().join_asof(tmp_underlying_prices, on='timestamp', left_on=None, right_on=None,
                                        by='underlying_name')
        tmp_quotes = \
            tmp_quotes.with_columns([pl.when(pl.col('underlying_name').is_in(['BTCUSDT', 'ETHUSDT']))
                                    .then(pl.col('ask_price') * pl.col('mid_price[0]')).otherwise(
                pl.col('ask_price')).alias('ask_price'),
                                     pl.when(pl.col('underlying_name').is_in(['BTCUSDT', 'ETHUSDT']))
                                    .then(pl.col('bid_price') * pl.col('mid_price[0]'))
                                    .otherwise(pl.col('bid_price'))
                                    .alias('bid_price'), pl.col('timestamp').dt.minute().alias('time_bucket')])
        os.makedirs(f'{target_path}/{symbol}/{date.year}/quotes', exist_ok=True)
        tmp_quotes.collect(engine=ENGINE).write_parquet(
            file=f'{target_path}/{symbol}/{date.year}/quotes/{date.strftime(DATE_FORMAT)}')
        print(f'[PROCESSING]: Quote data for {symbol} on {date.strftime(DATE_FORMAT)} has been processed.')
    return None


def save_daily_perpetuals(target_path: str, date: datetime) -> None:
    print(f'[PROCESSING]: Perpetual swaps data {date.strftime(DATE_FORMAT)} is being processed...')
    perps = pl.scan_csv(source=f'{target_path}/binance-futures_derivative_ticker_{date.strftime(DATE_FORMAT)}_*.csv.gz')
    perps = perps.select([(pl.col('timestamp')/1_000).cast(pl.Datetime('ms', 'UTC')), pl.col('funding_rate'),
                          pl.col('open_interest'), pl.col('mark_price').alias('price'),
                          (pl.col('symbol').str.replace('USDC', 'USDT')).alias('underlying_name')])
    underlying_prices = pl.scan_parquet(source=f'{target_path}/*/{date.year}/spot/{date.strftime(DATE_FORMAT)}').select(
        [pl.col('symbol').alias('underlying_name'), pl.col('timestamp'),
         pl.col('mid_price[0]').alias('underlying_price')]
    )
    perps = perps.sort(['underlying_name', 'timestamp'])
    underlying_prices = underlying_prices.sort(['underlying_name', 'timestamp'])
    perps = perps.group_by_dynamic(index_column='timestamp', every='1m', group_by='underlying_name').last()
    perps = perps.join(underlying_prices, on=['underlying_name', 'timestamp'])
    try:
        perps = perps.collect(engine=ENGINE)
    except pl.exceptions.ComputeError as e:
        print(f'WARNING: perpetuals join/aggregate failed for {date.strftime(DATE_FORMAT)} '
              f'({type(e).__name__}: {e}) -- skipping perpetuals for this date.')
        return None
    for symbol in SYMBOLS:
        tmp_perps = perps.filter(pl.col('underlying_name') == symbol)
        if tmp_perps.height != 0:
            print(f'[PROCESSING]: Perpetual swaps data for {symbol} on {date.strftime(DATE_FORMAT)} '
                  f'is being processed...')
            os.makedirs(f'{target_path}/{symbol}/{date.year}/perpetuals', exist_ok=True)
            tmp_perps.write_parquet(
                file=f'{target_path}/{symbol}/{date.year}/perpetuals/{date.strftime(DATE_FORMAT)}')
            print(f'[PROCESSING]: Perpetual swaps data for {symbol} on {date.strftime(DATE_FORMAT)} '
                  f'has been processed.')
    perp_files = glob.glob(f'{target_path}/binance-futures_derivative_ticker_{date.strftime(DATE_FORMAT)}_*.csv.gz')
    for f in perp_files:
        os.remove(f)
    return None


class CryptoData:

    def __init__(self, target_path: str):
        self._target_path = target_path

    def download_spot_data(self, start_date: str, end_date: str, freq: str) -> None:
        dates = list(pd.date_range(start=start_date, end=end_date, inclusive='both', freq='1D'))
        for tmp_start_date in dates[::min(7, len(dates))]:
            print(f'[FETCHING]: Orderbook snapshot data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'is being fetched....')
            download_datasets(exchange='binance', data_types=['book_snapshot_25'],
                              from_date=tmp_start_date.strftime(DATE_FORMAT),
                              to_date=(tmp_start_date + relativedelta(days=min(7,
                                                                               len(dates)))).strftime(DATE_FORMAT),
                              symbols=SYMBOLS, api_key=API_KEY,
                              format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
            print(f'[FETCHING]: Orderbook snapshot data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'has been fetched.')
            week = list(pd.date_range(start=tmp_start_date,
                                      end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
                                      inclusive='both', freq='1D'))
            for date in week:
                save_daily_orderbook_snapshot(self._target_path, date, freq)

    def download_option_chain_data(self, start_date: str, end_date: str, freq: str) -> None:
        dates = list(pd.date_range(start=start_date, end=end_date, inclusive='left', freq='1D'))
        for tmp_start_date in dates[::min(7, len(dates))]:
            print(f'[FETCHING]: Option chain data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'is being fetched....')
            download_datasets(exchange='deribit', data_types=['options_chain'],
                              from_date=tmp_start_date.strftime(DATE_FORMAT),
                              to_date=(tmp_start_date + relativedelta(days=min(7,
                                                                               len(dates)))).strftime(DATE_FORMAT),
                              symbols=['OPTIONS'], api_key=API_KEY,
                              format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
            print(f'[FETCHING]: Option chain data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'has been fetched.')
            week = list(pd.date_range(start=tmp_start_date,
                                      end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
                                      inclusive='both', freq='1D'))
            for date in week:
                save_daily_option_chain(self._target_path, date, freq)
                os.remove(f'{self._target_path}/deribit_options_chain_{date.strftime(DATE_FORMAT)}_OPTIONS.csv.gz')

    def download_trades(self, start_date: str, end_date: str) -> None:
        dates = list(pd.date_range(start=start_date, end=end_date, inclusive='both', freq='1D'))
        for tmp_start_date in dates[::min(7, len(dates))]:
            print(f'[FETCHING]: Trade data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'is being fetched....')
            download_datasets(exchange='deribit', data_types=['trades'],
                              from_date=tmp_start_date.strftime(DATE_FORMAT),
                              to_date=(tmp_start_date +
                                       relativedelta(days=min(7, len(dates)))).strftime(DATE_FORMAT),
                              symbols=['OPTIONS'], api_key=API_KEY,
                              format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
            print(f'[FETCHING]: Trade data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'has been fetched.')
            week = list(pd.date_range(start=tmp_start_date,
                                      end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
                                      inclusive='both', freq='1D'))
            for date in week:
                save_daily_trades(self._target_path, date)
                os.remove(f'{self._target_path}/deribit_trades_{date.strftime(DATE_FORMAT)}_OPTIONS.csv.gz')

    def download_quotes(self, start_date: str, end_date: str) -> None:
        dates = list(pd.date_range(start=start_date, end=end_date, inclusive='both', freq='1D'))
        for tmp_start_date in dates[::min(7, len(dates))]:
            print(f'[FETCHING]: Quote data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'is being fetched....')
            download_datasets(exchange='deribit', data_types=['quotes'],
                              from_date=tmp_start_date.strftime(DATE_FORMAT),
                              to_date=(tmp_start_date + relativedelta(days=min(7, len(dates)))).strftime(DATE_FORMAT),
                              symbols=['OPTIONS'], api_key=API_KEY,
                              format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
            print(f'[FETCHING]: Quote data between {tmp_start_date.strftime(DATE_FORMAT)} and '
                  f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
                  f'has been fetched.')
            week = list(pd.date_range(start=tmp_start_date,
                                      end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
                                      inclusive='both', freq='1D'))
            for date in week:
                save_daily_quotes(self._target_path, date)
                os.remove(f'{self._target_path}/deribit_quotes_{date.strftime(DATE_FORMAT)}_OPTIONS.csv.gz')

    # def download_perpetuals(self,  start_date: str, end_date: str) -> None:
    #     dates = list(pd.date_range(start=start_date, end=end_date, inclusive='both', freq='1D'))
    #     details = get_exchange_details('binance-futures')['availableSymbols']
    #     symbol_perps = \
    #         [detail['id'].upper() for detail in details if
    #          (detail['type'] == 'perpetual') & (detail['id'].upper() in list(map(lambda x: x.replace('USDT', 'USDC'),
    #                                                                              SYMBOLS)))]
    #     for tmp_start_date in dates[::min(7, len(dates))]:
    #         print(f'[FETCHING]: Perpetuals data between {tmp_start_date.strftime(DATE_FORMAT)} and '
    #               f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
    #               f'is being fetched....')
    #         try:
    #             datasets.download(exchange='binance-futures', data_types=['derivative_ticker'],
    #                               from_date=tmp_start_date.strftime(DATE_FORMAT),
    #                               to_date=(tmp_start_date + relativedelta(days=min(7,
    #                                                                                len(dates)))).strftime(DATE_FORMAT),
    #                               symbols=symbol_perps, api_key=API_KEY,
    #                               format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
    #         except NameError:
    #             download_datasets(exchange='binance-futures', data_types=['derivative_ticker'],
    #                               from_date=tmp_start_date.strftime(DATE_FORMAT),
    #                               to_date=(tmp_start_date + relativedelta(days=min(7,
    #                                                                                len(dates)))).strftime(DATE_FORMAT),
    #                               symbols=symbol_perps, api_key=API_KEY,
    #                               format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
    #         print(f'[FETCHING]: Perpetuals data between {tmp_start_date.strftime(DATE_FORMAT)} and '
    #               f'{(tmp_start_date + relativedelta(days=min(6, len(dates)))).strftime(DATE_FORMAT)} '
    #               f'has been fetched.')
    #         week = list(pd.date_range(start=tmp_start_date,
    #                                   end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
    #                                   inclusive='both', freq='1D'))
    #         for date in week:
    #             save_daily_perpetuals(self._target_path, date)
    def download_perpetuals(self, start_date: str, end_date: str) -> None:
        dates = list(pd.date_range(start=start_date, end=end_date, inclusive='both', freq='1D'))
        details = get_exchange_details('binance-futures')['availableSymbols']
        usdc_symbols = set(map(lambda x: x.replace('USDT', 'USDC'), SYMBOLS))
        symbol_available_since = {}
        for detail in details:
            symbol = detail['id'].upper()
            if detail['type'] == 'perpetual' and symbol in usdc_symbols:
                available_since = detail.get('availableSince')
                symbol_available_since[symbol] = (
                    pd.to_datetime(available_since).tz_localize(None) if available_since else None
                )
        for tmp_start_date in dates[::min(7, len(dates))]:
            chunk_end = tmp_start_date + relativedelta(days=min(7, len(dates)))
            for symbol, available_since in symbol_available_since.items():
                if available_since is not None and chunk_end <= available_since:
                    print(f'[SKIPPING]: {symbol} perpetuals unavailable before {available_since.date()} -- '
                          f'chunk [{tmp_start_date.strftime(DATE_FORMAT)}, {chunk_end.strftime(DATE_FORMAT)}) '
                          f'entirely precedes it.')
                    continue
                effective_from = (
                    max(tmp_start_date, available_since) if available_since is not None else tmp_start_date
                )
                print(f'[FETCHING]: Perpetuals data for {symbol} between {effective_from.strftime(DATE_FORMAT)} and '
                      f'{chunk_end.strftime(DATE_FORMAT)} is being fetched....')
                try:
                    download_datasets(exchange='binance-futures', data_types=['derivative_ticker'],
                                      from_date=effective_from.strftime(DATE_FORMAT),
                                      to_date=chunk_end.strftime(DATE_FORMAT),
                                      symbols=[symbol], api_key=API_KEY,
                                      format='csv', concurrency=os.cpu_count(), download_dir=self._target_path)
                    print(
                        f'[FETCHING]: Perpetuals data for {symbol} between {effective_from.strftime(DATE_FORMAT)} and '
                        f'{chunk_end.strftime(DATE_FORMAT)} has been fetched.')
                except Exception as e:
                    print(f'WARNING: perpetuals fetch failed for {symbol} between '
                          f'{effective_from.strftime(DATE_FORMAT)} and {chunk_end.strftime(DATE_FORMAT)} '
                          f'({type(e).__name__}: {e}) -- skipping.')
                    continue

            week = list(pd.date_range(start=tmp_start_date,
                                      end=(tmp_start_date + relativedelta(days=min(6, len(dates)))),
                                      inclusive='both', freq='1D'))
            for date in week:
                save_daily_perpetuals(self._target_path, date)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script handling data fetching from Tardis.')
    parser.add_argument('--target_path', type=str, help='Target directory to store data.', default='../data_centre')
    parser.add_argument('--start_date', type=str, help='Start date.', default='2024-06-01')
    parser.add_argument('--end_date', type=str, help='End date (excluded).', default='2025-01-01')
    parser.add_argument('--freq', type=str, help='Frequency used to resample option chain data', default='1m')
    parser.add_argument('--type', type=str, required=True,
                        choices=['spot', 'options', 'trades', 'quotes', 'perps'],
                        help='Nature of data to download. Required (no default, so a bare run cannot start a long '
                             'download by accident). The pipeline (main.py) reads spot, options, quotes and trades; '
                             'perps (Binance perpetuals: funding rate, open interest) is NOT consumed by it.')
    args = args = parser.parse_args()
    if args.type in ['trades', 'quotes', 'perps']:
        args.__delattr__('freq')
    print(args)
    crypto_data_obj = CryptoData(target_path=args.target_path)
    if args.type == 'spot':
        crypto_data_obj.download_spot_data(start_date=args.start_date, end_date=args.end_date, freq=args.freq)
    elif args.type == 'options':
        crypto_data_obj.download_option_chain_data(start_date=args.start_date, end_date=args.end_date, freq=args.freq)
    elif args.type == 'trades':
        crypto_data_obj.download_trades(start_date=args.start_date, end_date=args.end_date)
    elif args.type == 'quotes':
        crypto_data_obj.download_quotes(start_date=args.start_date, end_date=args.end_date)
    elif args.type == 'perps':
        crypto_data_obj.download_perpetuals(start_date=args.start_date, end_date=args.end_date)