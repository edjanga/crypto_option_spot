import os
import numpy as np
import pandas as pd
import pytz
from constants import SYMBOLS
from pandas.api.types import CategoricalDtype
from itertools import product
import argparse
D_DAYS = {'1D': 1, '1W': 7, '1M': 30}


def svix_rv_vs(target_path: str, figure_folder: str = './figures') -> pd.DataFrame:
    """Figures 3 and 7 of the paper (Q_60): for each pair (rows) and horizon (columns), Crypto SVIX, the forecast
    volatility sqrt(RV) of X^S and X^(S,O) (the selected RV model of the pair and horizon, the forecast annualized
    with 360 / D before the square root, as in generate_pnl.py) and the SVIX-based volatility spread
    VS = Crypto SVIX - sqrt(RV), in annualized percentage points, daily means. Figure 3 uses the aggregated Crypto
    SVIX, Figure 7 the pair-specific one. Returns the daily series (also written to crypto_option_spot/vs.csv)."""
    import polars as pl
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from generate_mase_best_models import select_best_models
    folder = f'{target_path}/crypto_option_spot'
    best = select_best_models(f'{folder}/forecasts.parquet').filter(pl.col('target') == 'RV')
    pieces = []
    for row in best.iter_rows(named=True):
        fc = (pl.scan_parquet(f'{folder}/forecasts.parquet')
              .filter((pl.col('target') == 'RV') & (pl.col('underlying_name') == row['underlying_name']) &
                      (pl.col('D') == row['D']) & (pl.col('regression') == row['regression']) &
                      (pl.col('freq') == row['freq']))
              .select(['underlying_name', 'D', 'market', 'timestamp', 'y_hat']).collect().to_pandas())
        pieces.append(fc)
    fc = pd.concat(pieces, ignore_index=True)
    fc['vol'] = np.sqrt((fc['y_hat'] * 360 / fc['D'].map(D_DAYS)).clip(lower=0)) * 100
    fc['day'] = pd.to_datetime(fc['timestamp'], utc=True).dt.floor('D')
    vol = fc.groupby(['underlying_name', 'D', 'market', 'day'])['vol'].mean().unstack('market') \
        .rename(columns={0: 'vol_S', 1: 'vol_SO'})
    svix = pd.read_parquet(f'{folder}/svix.parquet')
    svix = svix[svix['aggregated'].isin([0, 1])]
    svix['D'] = svix['D'].str.upper()
    svix['day'] = pd.to_datetime(svix['timestamp'], utc=True).dt.floor('D')
    svix = svix.groupby(['aggregated', 'underlying_name', 'D', 'day'])['svix'].mean() * 100
    out = []
    for aggregated in [1, 0]:
        s = svix.xs(aggregated, level='aggregated').rename('svix')
        frame = vol.join(s, how='inner').reset_index()
        frame['VS_S'], frame['VS_SO'] = frame['svix'] - frame['vol_S'], frame['svix'] - frame['vol_SO']
        out.append(frame.assign(aggregated=aggregated))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(f'{folder}/vs.csv', index=False)
    horizons = ['1D', '1W', '1M']
    for aggregated, name in [(1, 'svix_rv_vs.pdf'), (0, 'svix_rv_vs_non_aggregated.pdf')]:
        data = out[out['aggregated'] == aggregated]
        fig = make_subplots(rows=len(SYMBOLS), cols=len(horizons), shared_xaxes=False, vertical_spacing=.06,
                            horizontal_spacing=.05, column_titles=[f'<i>{D.lower()}</i>' for D in horizons],
                            row_titles=[p.replace('USDT', '/USDT') for p in SYMBOLS])
        series = [('svix', 'Crypto SVIX', 'black', 'solid'), ('vol_S', '√RV - X<sup>S</sup>', '#1f77b4', 'solid'),
                  ('vol_SO', '√RV - X<sup>(S,O)</sup>', '#1f77b4', 'dash'),
                  ('VS_S', 'VS - X<sup>S</sup>', '#d62728', 'solid'), ('VS_SO', 'VS - X<sup>(S,O)</sup>', '#d62728', 'dash')]
        for i, pair in enumerate(SYMBOLS):
            for j, D in enumerate(horizons):
                g = data[(data['underlying_name'] == pair) & (data['D'] == D)].sort_values('day')
                for column, label, color, dash in series:
                    if column in g:
                        fig.add_trace(go.Scatter(x=g['day'], y=g[column], mode='lines', name=label,
                                                 line=dict(color=color, dash=dash, width=1.5),
                                                 showlegend=i == 0 and j == 0), row=i + 1, col=j + 1)
        fig.update_layout(width=1600, height=1600, paper_bgcolor='white', plot_bgcolor='white',
                          legend=dict(orientation='h', yanchor='top', y=-0.04, xanchor='center', x=.5))
        fig.update_xaxes(showline=True, linecolor='black', showgrid=False)
        fig.update_yaxes(showline=True, linecolor='black', showgrid=False, zeroline=True, zerolinecolor='grey')
        os.makedirs(figure_folder, exist_ok=True)
        fig.write_image(f'{figure_folder}/{name}', format='pdf')
    print(f'Figures svix_rv_vs.pdf and svix_rv_vs_non_aggregated.pdf written to {figure_folder}; series in '
          f'{folder}/vs.csv')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script generating all performance tables.')
    parser.add_argument('--target_path', type=str, help='Directory where database is located',
                        default='./data_centre')
    parser.add_argument('--type', type=str, help='Type of table to generate (svix_rv_vs: Figures 3 and 7, with the '
                                                 'SVIX-based volatility spread VS; svix_rv_vrp_effect is its old name)',
                        default='mase_reporting')
    args = parser.parse_args()
    print(args)
    if args.type in ('svix_rv_vs', 'svix_rv_vrp_effect'):
        svix_rv_vs(args.target_path)
        raise SystemExit(0)
    # NOTE: the MASE and feature-importance branches below read the legacy metric.csv / features_importance.csv; the
    # tables of the paper are written by generate_mase_regimes.py and generate_results.py --feature_importance 1
    ####################################################################################################################
    ## Order
    ####################################################################################################################
    pairs_order = CategoricalDtype(categories=SYMBOLS, ordered=True)
    d_order = CategoricalDtype(categories=['1d', '1w', '1m'], ordered=True)
    volatility_order = CategoricalDtype(categories=['Low', 'Normal', 'High'], ordered=True)
    market_order = CategoricalDtype(categories=[0, 1], ordered=True)
    ####################################################################################################################
    ## Model selection
    ####################################################################################################################
    mase = pd.read_csv(f'{args.target_path}/crypto_option_spot/metric.csv')
    mase = mase[mase['regression'].isin(['lightgbm', 'mlp'])]     # the benchmarks are scored by generate_mase_regimes.py
    mase = mase.set_index('D')
    model_ranking = mase.groupby(by=[pd.Grouper(key='target'),
                                     pd.Grouper(key='regression'),
                                     pd.Grouper(key='freq')])[['MASE']].mean()
    mase_comparison = \
        model_ranking.groupby(['target', 'regression', 'freq'])['MASE'].mean().groupby(level='target').idxmin()
    best_model_tags = model_ranking.groupby('target').idxmin().to_dict()['MASE']
    ####################################################################################################################
    ## MASE Reporting
    ####################################################################################################################
    if args.type == 'mase_reporting':
        for target in mase_comparison.keys():
            tmp = model_ranking.xs(target, level=0, axis=0, drop_level=True)
            tmp = tmp['MASE'].unstack(level='regression')
            tmp = tmp.reindex(['15min', '30min', '1h'])
            tmp.index = \
                [f'${freq[:2]}\\mathrm{{{freq[2:]}}}$' if 'min' in freq else f'${freq[0]}\\mathrm{{{freq[1]}}}$'
                 for freq in tmp.index]
            tmp.columns = [{'lightgbm': 'LightGBM', 'mlp': 'MLP'}.get(c, c) for c in tmp.columns]
            mase_min = tmp.min().min()
            tmp = tmp.map(lambda x, y: f'$\\mathbf{{{x:.4}}}$' if x == y else x, y=mase_min)
            tmp = tmp.style.format(decimal='.', thousands=',', precision=4)
            with open(f'{args.target_path}/crypto_option_spot/mase_per_regression_freq_pair_{target}.txt', 'w') as \
                    mase_per_regression_pair:
                mase_per_regression_pair.writelines(tmp.to_latex())
        metric_per_target = dict()
        tmp = pd.read_csv(f'{args.target_path}/crypto_option_spot/metric.csv')
        tmp = tmp[tmp['regression'].isin(['lightgbm', 'mlp'])]
        for target, values in mase_comparison.items():
            metric_per_target[target] = \
                tmp.query('target == @values[0] and regression == @values[1] and freq == @values[-1]')
        mase_comparison = pd.concat(metric_per_target.values())
        for target, values in best_model_tags.items():
            regression = best_model_tags[target][1]
            freq = best_model_tags[target][-1]
            best_model = mase_comparison.query('regression == @regression and freq == @freq and target == @target')
            mase_global = \
                best_model.groupby(by=[pd.Grouper(key='D'),
                                       pd.Grouper(key='market')])[['MASE']].mean().reset_index()
            mase_global['D'] = mase_global['D'].transform(lambda x: f'<i>{x.lower()}</i>')
            mase_global['market'] = \
                np.where(mase_global['market'] == 1, '<i>X<sup>(S,O)</sup></i>', '<i>X<sup>S</sup></i>')
            mase_conditional = \
                best_model.groupby(by=[pd.Grouper(key='D'),
                                       pd.Grouper(key='volatility_regime'), pd.Grouper(key='market')])[['MASE']].mean()
            mase_conditional_copy = mase_conditional.copy()
            mase_conditional_copy = \
                mase_conditional.groupby(by=[pd.Grouper(level='D'),
                                             pd.Grouper(level='volatility_regime')],
                                         group_keys=False).apply(lambda x: 100 * x.pct_change()).round(4)
            mase_conditional = mase_conditional_copy.fillna(mase_conditional)
            mase_conditional = mase_conditional.unstack([1, -1])
            mase_conditional = mase_conditional.loc[:, [('MASE', 'Low', 0), ('MASE', 'Low', 1),
                                                        ('MASE', 'Normal', 0), ('MASE', 'Normal', 1),
                                                        ('MASE', 'High', 0), ('MASE', 'High', 1)]]
            mase_conditional.index = mase_conditional.index.str.lower()
            mase_conditional = mase_conditional.loc[d_order.categories, :]
            mase_conditional.loc[:, mase_conditional.columns.get_level_values(2) == 1] = \
                mase_conditional.loc[:, mase_conditional.columns.get_level_values(2) == 1].round(2)
            mase_conditional.columns = mase_conditional.columns.set_names('Market Regimes', level=0)
            mase_unconditional = best_model.groupby(by=[pd.Grouper(key='D'), pd.Grouper(key='market')])[['MASE']].mean()
            mase_unconditional_copy = mase_unconditional.copy()
            mase_unconditional = mase_unconditional.groupby(by=pd.Grouper(level='D'), group_keys=False).apply(
                lambda x: 100 * x.pct_change()).round(4)
            mase_unconditional = mase_unconditional.fillna(mase_unconditional_copy)
            mase_unconditional = mase_unconditional.unstack(-1)
            mase_unconditional.index = mase_unconditional.index.str.lower()
            mase_unconditional = mase_unconditional.loc[d_order.categories, :]
            mase_unconditional.columns = \
                pd.MultiIndex.from_product([['MASE'], [''], [0, 1]],
                                           names=['Market Regimes', 'volatility_regime', 'market'])
            mase_performance = pd.concat([mase_unconditional, mase_conditional], axis=1)
            mase_performance.columns.names = 3*['']
            mase_performance.index.name = ''
            mase_performance.index = [f'\\textit{{{v}}}' for v in mase_performance.index]
            mase_performance.columns = mase_performance.columns.set_levels(
                [f'\\textit{{{v.lower()}}}' if v else v for v in mase_performance.columns.levels[1]], level=1)
            option_features = pd.IndexSlice
            mase_performance.loc[:, option_features[:, :, 1]] = \
                mase_performance.loc[:, option_features[:, :, 1]].map(
                    lambda x: f'$\\mathbf{{{x:.2f}}}$\\%' if x < 0 else f'${x:.2f}$\\%')
            mase_performance.columns = mase_performance.columns.set_levels(
                ['$X^S$' if market == 0 else '$X^{(S,O)}$' for market in mase_performance.columns.levels[2]],
                level=2)
            mase_performance = mase_performance.style.format(decimal='.', thousands=',', precision=4)
            with open(f'{args.target_path}/crypto_option_spot/mase_performance_{target}.txt', 'w') as \
                    mase_performance_file:
                mase_performance_file.writelines(mase_performance.to_latex())
    ####################################################################################################################
    ## Feature importance
    ####################################################################################################################
    if args.type == 'features_importance':
        feature_importance = pd.read_csv(f'{args.target_path}/crypto_option_spot/features_importance.csv')
        for target, values in best_model_tags.items():
            regression, freq = values[1:]
            target_feature_importance = feature_importance.query('(regression == @regression) and (freq == @freq)')
            target_feature_importance['D'] = target_feature_importance['D'].str.lower()
            target_feature_importance = target_feature_importance.drop(['freq', 'market'], axis=1)
            target_feature_importance = target_feature_importance.set_index('D')
            feature_importance_ranking = target_feature_importance.groupby(by=[pd.Grouper(key='target'),
                                                                               pd.Grouper(key='volatility_regime'),
                                                                               pd.Grouper(key='feature'),
                                                                               pd.Grouper(level='D')])[['MASE']].mean()
            feature_importance_mean = feature_importance_ranking.groupby(
                by=[pd.Grouper(level=0), pd.Grouper(level=1), pd.Grouper(level=-1)]).mean().rename(
                columns={'MASE': 'benchmark'})
            feature_importance_ranking = (
                feature_importance_ranking.join(feature_importance_mean, on=['target', 'volatility_regime', 'D']))
            feature_importance_ranking = \
                feature_importance_ranking.groupby(
                    by=[pd.Grouper(level='target'), pd.Grouper(level='volatility_regime'),
                        pd.Grouper(level='D')],
                    group_keys=False).apply(
                    lambda g: g.nlargest(5, 'MASE')).reset_index()
            feature_importance_ranking['MASE'] = feature_importance_ranking['MASE'].round(4)
            feature_importance_ranking = feature_importance_ranking.dropna()
            feature_importance_ranking = \
                feature_importance_ranking.sort_values('MASE', ascending=False).groupby(['target', 'D',
                                                                                         'volatility_regime'],
                                                                                        group_keys=False).apply(
                    lambda g: g.assign(rank=g['MASE'].rank(method='first', ascending=False).astype(int).astype(str)))
            feature_importance_ranking['feature'] = \
                feature_importance_ranking.feature.str.replace(r'_1([DWM])', lambda m: f"_1{m.group(1).lower()}",
                                                               regex=True)
            feature_importance_ranking = \
                feature_importance_ranking.assign(cell=lambda x: x['feature'] + ': ' + x['MASE'].round(4).astype(str))
            feature_importance_ranking = feature_importance_ranking.pivot(index=['target', 'D', 'volatility_regime'],
                                                                          columns='rank', values='cell')
            feature_importance_ranking = feature_importance_ranking.rename(columns=lambda c: f'Rank {c}')
            feature_importance_ranking = \
                feature_importance_ranking.reindex(pd.MultiIndex.from_product(
                    [['returns', 'RV'], ['1d', '1w', '1m'], ['Low', 'Normal', 'High']],
                    names=['target', 'D', 'volatility_regime']))
            feature_importance_ranking.columns.name = ''
            feature_importance_ranking.index.names = 3*['']
            feature_importance_ranking.index = feature_importance_ranking.index.set_levels(
                [f'\\textit{{{v}}}' for v in feature_importance_ranking.index.levels[1]], level=1
            ).set_levels(
                [f'\\textit{{{v.lower()}}}' for v in feature_importance_ranking.index.levels[2]], level=2
            )
            with open(f'{args.target_path}/crypto_option_spot/features_importance.txt', 'w') as \
                    features_importance_file:
                features_importance_file.writelines(feature_importance_ranking.to_latex())
