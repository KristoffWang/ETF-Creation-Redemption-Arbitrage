
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
#   路径配置
# ============================================================================
DATA_ROOT = Path(r"./测试项目1_数据清洗准备")
ETF_DIR = DATA_ROOT / "ETF_511090_snapshot"
FUT_DIR = DATA_ROOT / "Future_TL_snapshot"
DEMO_ETF = DATA_ROOT / "Demo_511090_SH_20250401_20250430_1min.csv"
DEMO_FUT = DATA_ROOT / "Demo_TL2606_CFE_20260301_20260331_1min.csv"
WORK_DIR = Path("./work")            # 期货 parquet、主力判定表
OUT_DIR = Path("./output_任务1")      # 最终交付物
START, END = "2025-04-01", "2026-03-31"

SESSIONS = {'etf': [(930, 1130), (1300, 1500)], 'fut': [(930, 1130), (1300, 1515)]}
FIELDS = ['open', 'high', 'low', 'close', 'volume', 'amount']


# ============================================================================
#   重采样核心函数
# ============================================================================
def resample_1min(s: pd.DataFrame, kind: str, code: str) -> pd.DataFrame:
    # 口径1
    s = s[s['last'] > 0].copy()
    # 兼容带/不带毫秒的混合格式
    s['t'] = pd.to_datetime(s['trade_time'], format='ISO8601')                
    s = s.drop_duplicates('t').sort_values('t')
    # 口径5
    s['px'] = np.where(s['close'] > 0, s['close'], s['last'])                 
    s['date'] = s['t'].dt.normalize()
    # 口径2
    s['k'] = s['t'].dt.floor('min')                                            
    hm = s['k'].dt.hour * 100 + s['k'].dt.minute
    # 口径3
    s.loc[hm < 930, 'k'] = s['date'] + pd.Timedelta('9h30min')                
    hm = s['k'].dt.hour * 100 + s['k'].dt.minute
    keep = np.zeros(len(s), bool)
    # 口径4
    for a, b in SESSIONS[kind]:                                                
        keep |= ((hm >= a) & (hm <= b)).to_numpy()
    s = s[keep]

    g = s.groupby('k', sort=True)
    o = pd.DataFrame({
        'open':  g['last'].first(),                                            
        'close': g['px'].last(),
        'pmax':  np.maximum(g['px'].max(), g['last'].max()),
        'pmin':  np.minimum(g['px'].min(), g['last'].min()),
        'hce':   g['high'].last(), 'lce': g['low'].last(),                   
        'cv':    g['volume'].last(), 'ca': g['amount'].last(),              
    })
    o['date'] = o.index.normalize()
    ph = o.groupby('date')['hce'].shift()
    pl = o.groupby('date')['lce'].shift()
    # 口径6
    o['high'] = np.where(ph.isna() | (o['hce'] > ph), np.maximum(o['pmax'], o['hce']), o['pmax'])   
    o['low'] = np.where(pl.isna() | (o['lce'] < pl), np.minimum(o['pmin'], o['lce']), o['pmin'])
    # 口径7
    o['volume'] = o.groupby('date')['cv'].diff().fillna(o['cv'])                                   
    o['amount'] = np.floor(o.groupby('date')['ca'].diff().fillna(o['ca']) + 1e-6)
    # 口径8
    o = fill_grid(o, kind)                                                                          

    out = o[FIELDS].reset_index().rename(columns={'k': 'kline_time'})
    out.insert(0, 'code', code)
    out['kline_time'] = out['kline_time'].dt.strftime('%Y-%m-%d %H:%M:%S')
    out['volume'] = out['volume'].round().astype('int64')
    out['amount'] = out['amount'].astype('int64')
    return out


def fill_grid(o: pd.DataFrame, kind: str) -> pd.DataFrame:
    """口径8：对每个有数据的交易日补齐完整分钟网格，缺失分钟 OHLC 取前收、量额为 0。"""
    parts = []
    for d in o['date'].unique():
        for a, b in SESSIONS[kind]:
            st = d + pd.Timedelta(hours=a // 100, minutes=a % 100)
            en = d + pd.Timedelta(hours=b // 100, minutes=b % 100)
            parts.append(pd.date_range(st, en, freq='min'))
    o = o.reindex(parts[0].append(parts[1:]))
    o.index.name = 'k'
    o['close'] = o['close'].ffill()
    miss = o['open'].isna()
    for c in ['open', 'high', 'low']:
        o.loc[miss, c] = o.loc[miss, 'close']
    o.loc[miss, ['volume', 'amount']] = 0
    return o


# ============================================================================
#   期货快照 CSV流式读取必要列，转存 parquet
# ============================================================================
def convert_futures():
    cols = ['trade_time', 'last', 'high', 'low', 'close', 'volume', 'amount', 'open_interest', 'trading_day']
    (WORK_DIR / 'fut').mkdir(parents=True, exist_ok=True)
    files = sorted(FUT_DIR.glob('TL*.CFE_*_snapshot.csv'))
    assert files, f'未找到期货快照：{FUT_DIR}'
    for p in files:
        t0 = time.time(); code = p.name.split('_')[0]
        reader = pc.open_csv(p, read_options=pc.ReadOptions(block_size=64 << 20),
                             convert_options=pc.ConvertOptions(include_columns=cols,
                                                               column_types={'trade_time': pa.string()}))
        writer = None
        for batch in reader:
            t = pa.Table.from_batches([batch])
            if writer is None:
                writer = pq.ParquetWriter(WORK_DIR / 'fut' / f'{code}.parquet', t.schema)
            writer.write_table(t)
        writer.close()
        print(f'  {code}: {time.time() - t0:.1f}s')


# ============================================================================
#   主力合约判定
# ============================================================================
def determine_main_contract() -> pd.Series:
    series = []
    for p in sorted((WORK_DIR / 'fut').glob('*.parquet')):
        f = pd.read_parquet(p, columns=['open_interest', 'trading_day'])
        f = f[f['open_interest'] > 0]
        series.append(f.groupby('trading_day')['open_interest'].last().rename(p.stem))
    oi = pd.concat(series, axis=1).sort_index()
    oi.index = pd.to_datetime(oi.index.astype(str))
    leader = oi.idxmax(axis=1)
    order = {c: i for i, c in enumerate(sorted(oi.columns))}
    main, cur = [], None
    # 使用前一交易日的持仓排名
    for day, c in leader.shift(1).items():                                     
        if pd.isna(c):
            c = leader[day]
        if cur is None or order[c] > order[cur]:
            cur = c
        main.append(cur)
    m = pd.DataFrame({'oi_leader_prev': leader.shift(1), 'main': main}, index=oi.index)
    m.index.name = 'trading_day'
    m = m[(m.index >= START) & (m.index <= END)]
    m.to_csv(OUT_DIR / 'TL_主力合约逐日判定.csv')
    print(m[m['main'] != m['main'].shift()])
    return m['main']


# ============================================================================
#   ETF 511090 逐月重采样
# ============================================================================
def build_etf() -> pd.DataFrame:
    (OUT_DIR / 'ETF_511090_1min').mkdir(parents=True, exist_ok=True)
    cols = ['trade_time', 'last', 'high', 'low', 'close', 'volume', 'amount']
    allk = []
    for p in sorted(ETF_DIR.glob('511090.SH_*_snapshot.csv')):
        s = pd.read_csv(p, usecols=cols).dropna(subset=['trade_time', 'last'])
        k = resample_1min(s, 'etf', '511090.SH')
        a, b = p.name.split('_')[1:3]
        k.to_csv(OUT_DIR / 'ETF_511090_1min' / f'511090_SH_{a}_{b}_1min.csv', index=False)
        allk.append(k); print(f'  {p.name}: {len(k)} 根')
    etf = pd.concat(allk, ignore_index=True)
    etf.to_csv(OUT_DIR / '511090_SH_20250401_20260331_1min_all.csv', index=False)
    return etf


# ============================================================================
#   TL 主连拼接与比例复权
# ============================================================================
def build_tl(main: pd.Series):
    (OUT_DIR / 'TL_main_1min').mkdir(parents=True, exist_ok=True)
    bars, daily_close = [], {}
    for p in sorted((WORK_DIR / 'fut').glob('*.parquet')):
        c = p.stem
        f = pd.read_parquet(p)
        daily_close[c] = f[f['last'] > 0].groupby('trading_day')['last'].last()
        days = set(main[main == c].index.strftime('%Y%m%d').astype(int))
        f = f[f['trading_day'].isin(days)]
        if len(f):
            bars.append(resample_1min(f, 'fut', c)); print(f'  {c}: {len(bars[-1])} 根')
    tl = pd.concat(bars, ignore_index=True).sort_values('kline_time').reset_index(drop=True)

    dc = pd.DataFrame(daily_close); dc.index = pd.to_datetime(dc.index.astype(str))
    rolls = []
    for r in main[main != main.shift()].index[1:]:
        prev = dc.index[dc.index < r][-1]
        old, new = main[main.index < r].iloc[-1], main[r]
        ratio = dc.loc[prev, new] / dc.loc[prev, old]
        rolls.append(dict(roll_day=r.date(), old=old, new=new, ref_day=prev.date(),
                          old_close=dc.loc[prev, old], new_close=dc.loc[prev, new],
                          ratio=ratio, gap_pct=(ratio - 1) * 100))
    rolls = pd.DataFrame(rolls)
    rolls.to_csv(OUT_DIR / 'TL_换月记录.csv', index=False)
    print(rolls.to_string())

    date = pd.to_datetime(tl['kline_time'].str[:10])
    # 前复权因子
    qfq = pd.Series(1.0, index=tl.index)
    # 后复权因子
    hfq = pd.Series(1.0, index=tl.index)                                       
    for _, r in rolls.iterrows():
        before = date < pd.Timestamp(r.roll_day)
        qfq[before] *= r.ratio
        hfq[~before] /= r.ratio
    for c in ['open', 'high', 'low', 'close']:
        tl['qfq_' + c] = (tl[c] * qfq).round(6)
        tl['hfq_' + c] = (tl[c] * hfq).round(6)
    tl['qfq_factor'], tl['hfq_factor'] = qfq, hfq

    for m, g in tl.groupby(tl['kline_time'].str[:7]):
        en = (pd.Timestamp(m + '-01') + pd.offsets.MonthEnd(0)).strftime('%Y%m%d')
        c = g['code'].iloc[-1].split('.')[0]                                  
        g[['code', 'kline_time'] + FIELDS].to_csv(
            OUT_DIR / 'TL_main_1min' / f"{c}_CFE_{m.replace('-', '')}01_{en}_1min.csv", index=False)
    tl.to_csv(OUT_DIR / 'TL_main_continuous_20250401_20260331_1min.csv', index=False)
    return tl, rolls


# ============================================================================
#   Demo 逐字段校验与完整性自检
# ============================================================================
def compare(mine: pd.DataFrame, demo: pd.DataFrame, name: str) -> dict:
    m = mine.set_index('kline_time'); d = demo.set_index('kline_time')
    idx = d.index.intersection(m.index)
    eq = np.isclose(m.loc[idx, FIELDS].astype(float), d.loc[idx, FIELDS].astype(float), atol=1e-6)
    res = {'window': name, 'demo_rows': len(d), 'mine_rows': len(m), 'common': len(idx),
           'demo_only': len(d.index.difference(m.index)), 'mine_only': len(m.index.difference(d.index))}
    res.update({c: float(eq[:, i].mean()) for i, c in enumerate(FIELDS)})
    bad = ~eq.all(axis=1)
    m.loc[idx[bad], FIELDS].join(d.loc[idx[bad], FIELDS], lsuffix='_mine', rsuffix='_demo') \
        .to_csv(OUT_DIR / f'校验差异明细_{name}.csv')
    res['n_mismatch_bars'] = int(bad.sum())
    res['mine_only_days'] = ';'.join(sorted(set(m.index.difference(d.index).str[:10])))
    return res


def verify(etf: pd.DataFrame, tl: pd.DataFrame):
    d1 = pd.read_csv(DEMO_ETF, index_col=0)
    d2 = pd.read_csv(DEMO_FUT, index_col=0)
    m1 = etf[etf['kline_time'].str[:7] == '2025-04']
    m2 = tl[tl['kline_time'].str[:7] == '2026-03'][['code', 'kline_time'] + FIELDS]
    v = pd.DataFrame([compare(m1, d1, 'ETF_511090_202504'), compare(m2, d2, 'TL2606_202603')]).set_index('window')
    v.to_csv(OUT_DIR / 'Demo校验结果.csv')
    print(v.T.to_string())

    print('\n完整性自检：')
    for name, x, n in [('ETF', etf, 242), ('TL', tl, 257)]:
        c = x.groupby(x['kline_time'].str[:10]).size()
        viol = ((x['high'] < x[['open', 'close']].max(axis=1)) | (x['low'] > x[['open', 'close']].min(axis=1))).sum()
        print(f'  {name}: {len(x)} 根 / {len(c)} 个交易日 / 每日bar数异常 {(c != n).sum()} 天 / '
              f'OHLC缺失 {x[["open", "high", "low", "close"]].isna().sum().sum()} / high-low 违例 {viol}')
    diff = set(etf['kline_time'].str[:10]) ^ set(tl['kline_time'].str[:10])
    print('  ETF 与 TL 交易日差异：', diff or '无')


# ============================================================================
#   可视化
# ============================================================================
def plot(etf: pd.DataFrame, tl: pd.DataFrame, rolls: pd.DataFrame):
    fig, ax = plt.subplots(2, 1, figsize=(13, 8))
    ax[0].plot(pd.to_datetime(etf['kline_time']), etf['close'], lw=.6)
    for x in ['2025-04-21', '2025-12-01']:
        ax[0].axvline(pd.Timestamp(x), color='r', ls='--', lw=.8)
    ax[0].set_title('511090.SH 1-min close (raw); red = ex-dividend days')
    t = pd.to_datetime(tl['kline_time'])
    ax[1].plot(t, tl['close'], lw=.6, label='raw main (roll gaps kept)')
    ax[1].plot(t, tl['qfq_close'], lw=.6, label='forward-adjusted (qfq, anchored to latest)')
    ax[1].plot(t, tl['hfq_close'], lw=.6, label='backward-adjusted (hfq, anchored to earliest; used in Task 3)')
    for r in rolls['roll_day']:
        ax[1].axvline(pd.Timestamp(r), color='gray', ls=':', lw=.8)
    ax[1].legend(); ax[1].set_title('TL main continuous 1-min close; dotted = roll days')
    plt.tight_layout(); plt.savefig(OUT_DIR / '任务1_重采样结果图.png', dpi=120)


# ============================================================================
#   主流程
# ============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if '--skip-convert' not in sys.argv:
        print('== 1/6 期货快照 CSV -> parquet'); convert_futures()
    print('== 2/6 主力合约判定'); main_c = determine_main_contract()
    print('== 3/6 ETF 逐月重采样'); etf = build_etf()
    print('== 4/6 TL 主连拼接与复权'); tl, rolls = build_tl(main_c)
    print('== 5/6 Demo 校验与自检'); verify(etf, tl)
    print('== 6/6 可视化'); plot(etf, tl, rolls)
    print(f'完成，用时 {time.time() - t0:.0f}s，输出目录：{OUT_DIR.resolve()}')


if __name__ == '__main__':
    main()
