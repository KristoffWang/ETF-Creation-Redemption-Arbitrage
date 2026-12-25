
import time
from pathlib import Path

import numpy as np
import pandas as pd
import backtrader as bt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
#   路径与参数配置
# ============================================================================
DATA_ROOT = Path(r"./测试项目2_ETF申赎套利策略测试题")
ETF_FILE = DATA_ROOT / "ETF快照数据" / "511130.SH_20260501_20260831_snapshot.csv"
BOND_DIR = DATA_ROOT / "债券快照数据"
PCF_FILE = DATA_ROOT / "申赎清单PCF和现金差额" / "511130_PCF清单_2026-05-11_2026-08-31.csv"
CASH_FILE = DATA_ROOT / "申赎清单PCF和现金差额" / "511130_现金差额_2026-05-11_2026-08-31.csv"
OUT_DIR = Path("./output_任务2")
WORK_DIR = Path("./work_任务2")         # 缓存：快照面板与各次回测结果（重复运行时跳过已完成部分）

BONDS = ['019776', '019789', '019837']
# 债券基本条款（来自「债券基本条款」目录：面值 100，固定利率，半年付息，ACT/ACT）
TERMS = {'019776': dict(name='25特国02', rate=1.88, start='2025-04-25'),
         '019789': dict(name='25特国06', rate=2.15, start='2025-08-25'),
         '019837': dict(name='26特国02', rate=2.20, start='2026-04-25')}
LOT_FACE = 10            # PCF 数量单位为"手"，1 手 = 10 张 = 1000 元面值（由快照 amount/volume ≈ 10×价格 验证）
START, END = '2026-05-11', '2026-08-31'
TRADE_START, TRADE_END = '09:30:00', '14:57:00'   # 避开 ETF 开盘与 14:57 后收盘集合竞价

PARAMS = dict(
    init_cash=2_000_000,          # 资金硬约束 200 万
    max_capital=2_000_000,        # 仓位上限（策略资金上限）= 200 万
    max_baskets_per_trade=1,      # 单次交易数量上限（篮子数）；1 篮约 105 万，受 200 万约束最多 1 篮
    theta_base=0.010,             # 溢价/折价阈值基础项（元/份）
    k_safety=2.0,                 # 安全垫 = k × 历史现金差额修订的滚动标准差
    rev_window=10,                # 现金差额修订统计窗口（交易日，仅用已公布的历史）
    cooldown_sec=300,             # 两笔交易最小间隔（秒）
    max_trades_per_day=10,        # 单日交易次数上限
    comm_bond=5e-6,               # 成分债券佣金 百万分之 5
)
REV_STD_PRIOR = 500.0          # 修订标准差先验（元/篮），仅用于前 3 个交易日，数据无关的保守设定
SCENARIOS = {'主情景(ETF佣金百万分之10)': 1e-5, '情景二(ETF零佣金)': 0.0}


# ============================================================================
#   静态数据
# ============================================================================
def coupon_schedule(start: str, n: int = 12):
    s = pd.Timestamp(start)
    return [s + pd.DateOffset(months=6 * i) for i in range(n)]


def accrued_interest(code: str, d) -> float:
    """每百元面值应计利息：票面利率/2 × (d − 上一付息日) / (下一付息日 − 上一付息日)，ACT/ACT，计至交易日 d。"""
    r = TERMS[code]['rate']; ds = coupon_schedule(TERMS[code]['start']); d = pd.Timestamp(d)
    prev = max(x for x in ds if x <= d); nxt = min(x for x in ds if x > d)
    return r / 2 * (d - prev).days / (nxt - prev).days


def load_static():
    pcf = pd.read_csv(PCF_FILE)
    pcf['code'] = pcf['stock_code'].str[:6]                    # 019776.XSHG -> 019776，与快照 .SH 统一
    qty = pcf.pivot(index='date', columns='code', values='stock_amount').reindex(columns=BONDS).fillna(0)
    days = list(qty.index)

    cash = pd.read_csv(CASH_FILE)
    
    assert len(cash) == len(days)
    cash['T'] = days
    est = cash.set_index('T')['est_cash_component']                         
    actual = cash.set_index('pre_date')['cash_component']                  
    nav = cash.set_index('pre_date')['nav_per_basket']
    unit = cash.set_index('T')['unit_subscribe_redeem']

    rev = pd.Series({T: actual.get(T, np.nan) - est[T] for T in days})       
    known = rev.shift(1)                                                    
    w = PARAMS['rev_window']
    rev_mean = known.rolling(w, min_periods=3).mean().fillna(0.0)
    rev_std = known.rolling(w, min_periods=3).std().fillna(REV_STD_PRIOR)
    pred = est + rev_mean

    ai = pd.DataFrame([[accrued_interest(k, d) for k in BONDS] for d in days], index=days, columns=BONDS)
    daily = pd.DataFrame({'est_cash': est, 'actual_cash': actual.reindex(days), 'pred_cash': pred,
                          'rev_mean': rev_mean, 'rev_std': rev_std, 'nav_per_basket': nav.reindex(days),
                          'unit': unit, 'wrong_sameRow_est': cash.set_index('pre_date')['est_cash_component'].reindex(days)})
    return qty, ai, daily, cash


# ============================================================================
#   快照面板：以 ETF 快照为时间轴，merge_asof(backward) 取各成分券"最近一笔"行情，不使用未来快照
# ============================================================================
BOOK = [f'{s}_{x}{i}' for i in range(1, 6) for s in ['ask', 'bid'] for x in ['price', 'volume']]


def read_snapshot(path: Path) -> pd.DataFrame:
    cols = ['trade_time', 'last', 'volume'] + BOOK
    df = pd.read_csv(path, usecols=cols)
    df = df[(df['trade_time'] >= START) & (df['trade_time'] < '2026-09-01') & (df['last'] > 0)]   
    df['t'] = pd.to_datetime(df['trade_time'])
    return df.sort_values('t').reset_index(drop=True)


def build_panel(days) -> pd.DataFrame:
    e = read_snapshot(ETF_FILE)
    e['D'] = e['trade_time'].str[:10]
    hms = e['trade_time'].str[11:19]
    e = e[e['D'].isin(days) & (hms >= TRADE_START) & (hms <= TRADE_END)].copy()
    for k in BONDS:
        b = read_snapshot(next(BOND_DIR.glob(f'{k}.SH_*_snapshot.csv')))  
        b['D'] = b['trade_time'].str[:10]
        b = b[['t', 'D', 'last'] + BOOK].rename(columns={c: f'{k}_{c}' for c in ['last'] + BOOK})
        e = pd.merge_asof(e, b, on='t', by='D', direction='backward')   
    return e.reset_index(drop=True)


# ============================================================================
#   IOPV 构造
# ============================================================================
def book_vwap(df: pd.DataFrame, prefix: str, side: str, need: np.ndarray) -> np.ndarray:
    """按方向吃对手盘 5 档成交 need 单位的 VWAP；5 档深度不足返回 NaN（视为无法成交）。"""
    rem = need.astype(float).copy(); cost = np.zeros(len(df))
    for i in range(1, 6):
        p = df[f'{prefix}{side}_price{i}'].to_numpy(); v = df[f'{prefix}{side}_volume{i}'].to_numpy()
        v = np.where(p > 0, v, 0.0); take = np.minimum(rem, v); cost += take * p; rem -= take
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((rem <= 1e-9) & (need > 0), cost / np.where(need > 0, need, 1), np.where(need > 0, np.nan, 0.0))


def build_iopv(e: pd.DataFrame, qty, ai, daily) -> pd.DataFrame:
    D = e['D']
    q = qty.loc[D].to_numpy()                                   
    a = ai.loc[D].to_numpy()
    unit = daily.loc[D, 'unit'].to_numpy()
    est = daily.loc[D, 'est_cash'].to_numpy()

    net = np.column_stack([e[f'{k}_last'] for k in BONDS])
    bid1 = np.column_stack([e[f'{k}_bid_price1'] for k in BONDS]); ask1 = np.column_stack([e[f'{k}_ask_price1'] for k in BONDS])
    ok = (bid1 > 0) & (ask1 > 0)
    eff = np.where(ok, np.clip(net, bid1, ask1), net)           
    e['clipped_share'] = (ok & (eff != net) & (q > 0)).sum(1)
    face = q * LOT_FACE
    e['basket_last'] = (face * (eff + a)).sum(1)                
    for side in ['ask', 'bid']:                             
        px = np.column_stack([book_vwap(e, f'{k}_', side, q[:, j]) for j, k in enumerate(BONDS)])
        e[f'basket_{side}'] = (face * (px + a) * (q > 0)).sum(1) + np.where(np.isnan(px).any(1), np.nan, 0)
    need = np.full(len(e), 10000.0)
    e['etf_ask_vwap'] = book_vwap(e, '', 'ask', need)
    e['etf_bid_vwap'] = book_vwap(e, '', 'bid', need)

    e['iopv'] = (e['basket_last'] + est) / unit                                    
    e['iopv_ask'] = (e['basket_ask'] + est) / unit                                   
    e['iopv_bid'] = (e['basket_bid'] + est) / unit                                    
    e['iopv_pred'] = (e['basket_last'] + daily.loc[D, 'pred_cash'].to_numpy()) / unit  
    # 错误口径（反证分析用）
    e['iopv_noAI'] = ((face * eff).sum(1) + est) / unit                                          
    e['iopv_actualCash'] = (e['basket_last'] + daily.loc[D, 'actual_cash'].fillna(daily.loc[D, 'est_cash']).to_numpy()) / unit  #
    e['iopv_netOnly'] = (face * eff).sum(1) / unit                                                
    e['iopv_sameRowEst'] = (e['basket_last'] + daily.loc[D, 'wrong_sameRow_est'].to_numpy()) / unit  

    # 阈值（元/份）= 交易成本 + 安全垫(现金差额修订风险) + 基础阈值；安全垫只用历史已公布修订
    e['safety'] = PARAMS['k_safety'] * daily.loc[D, 'rev_std'].to_numpy() / unit
    e['valid'] = (ok | (q == 0)).all(1) & (e['bid_price1'] > 0) & (e['ask_price1'] > 0)
    e['est_cash'] = est
    e['actual_cash'] = daily.loc[D, 'actual_cash'].to_numpy()
    e['unit'] = unit
    for j, k in enumerate(BONDS):
        e[f'q_{k}'] = q[:, j]
    return e


# ============================================================================
#   backtrader 策略
# ============================================================================
class SnapFeed(bt.feeds.PandasData):
    lines = ('etf', 'sig_iopv', 'etf_ask', 'etf_bid', 'bsk_last', 'bsk_ask', 'bsk_bid',
             'est', 'act', 'safety', 'valid', 'unitn', 'dayid')
    params = tuple((l, -1) for l in lines) + (('datetime', None), ('open', 'etf'), ('high', 'etf'), ('low', 'etf'),
                                               ('close', 'etf'), ('volume', None), ('openinterest', None))


class ArbOrder:
    def __init__(self, side, sig_dt, sig_prem, thr):
        self.side, self.sig_dt, self.sig_prem, self.thr = side, sig_dt, sig_prem, thr
        self.status = 'Submitted'          # Submitted -> Completed / Canceled


class NextSnapshotBroker(bt.BrokerBase):
    params = (('init_cash', PARAMS['init_cash']), ('comm_etf', 1e-5), ('comm_bond', PARAMS['comm_bond']),
              ('price_mode', 'last'), ('max_capital', PARAMS['max_capital']),
              ('max_baskets_per_trade', PARAMS['max_baskets_per_trade']))

    def __init__(self):
        super().__init__()
        self.cash = self.startingcash = self.p.init_cash; self.data = None
        self.pending = []; self.unsettled = []; self.trades = []; self.cur_day = None

    def attach(self, data):
        self.data = data

    # ---- backtrader broker 接口 ----
    def getcash(self):
        return self.cash

    def getvalue(self, datas=None):
        return self.cash

    def getposition(self, data):
        return bt.Position()

    def get_notification(self):
        return None

    def submit(self, order: ArbOrder):
        self.pending.append(order); return order

    def cancel(self, order):
        if order in self.pending:
            self.pending.remove(order); order.status = 'Canceled'

    def next(self):
        d = self.data
        day = int(d.dayid[0])
         # T+1：结算前一交易日的现金差额修订
        if day != self.cur_day:                                
            self._settle(); self.cur_day = day
        dt = d.datetime.datetime(0)
         # 上一根提交的委托，按本根快照行情成交
        for o in self.pending:                                 
            self._fill(o, dt)
        self.pending = []

    def stop(self):
        self._settle()

    # ---- 内部 ----
    def _settle(self):
        for tr in self.unsettled:
            adj = 0.0 if np.isnan(tr['actual_cash']) else tr['sign'] * (tr['actual_cash'] - tr['est_cash']) * tr['n']
            tr['cash_true_up'] = adj; tr['pnl_final'] = tr['pnl_booked'] + adj; self.cash += adj
        self.unsettled = []

    def _fill(self, o: ArbOrder, dt):
        d = self.data; unit = d.unitn[0]; last = self.p.price_mode == 'last'
        # 买一篮成分券 -> 申购 -> 卖出 ETF；申购方支付现金差额
        if o.side == 'premium':          
            bsk = d.bsk_last[0] if last else d.bsk_ask[0]
            etf = d.etf[0] if last else d.etf_bid[0]
            sign = -1
        # 买入 ETF -> 赎回 -> 卖出一篮成分券；赎回方收取现金差额
        else:                            
            bsk = d.bsk_last[0] if last else d.bsk_bid[0]
            etf = d.etf[0] if last else d.etf_ask[0]
            sign = +1
        if np.isnan(bsk) or np.isnan(etf) or d.valid[0] <= 0:
            # 下一快照深度不足/行情无效
            o.status = 'Canceled'; return                       
        notional = max(bsk, etf * unit)
        n = int(min(self.p.max_baskets_per_trade, self.p.max_capital // notional, self.cash // notional))
        if n < 1:
            o.status = 'Canceled'; return
        est = d.est[0]
        gross = (etf * unit - bsk - est) if sign < 0 else (bsk + est - etf * unit)
        comm = self.p.comm_etf * etf * unit + self.p.comm_bond * bsk
        pnl = (gross - comm) * n
        self.cash += pnl; o.status = 'Completed'; o.exec_dt = dt
        tr = dict(sig_time=o.sig_dt, exec_time=dt, side=o.side, n=n, etf_shares=int(unit * n),
                  etf_px=etf, basket_value=bsk, est_cash=est, actual_cash=d.act[0], sign=sign,
                  sig_prem=o.sig_prem, thr=o.thr, exec_prem=etf - (bsk + est) / unit,
                  gross=gross * n, commission=comm * n, pnl_booked=pnl, cash_true_up=np.nan, pnl_final=np.nan)
        self.trades.append(tr); self.unsettled.append(tr)


class ArbStrategy(bt.Strategy):
    """只负责产生信号并向 broker 提交委托；撮合与结算全部在 NextSnapshotBroker 中完成。"""
    params = dict(comm_etf=1e-5, comm_bond=PARAMS['comm_bond'], theta_base=PARAMS['theta_base'],
                  cooldown_sec=PARAMS['cooldown_sec'], max_trades_per_day=PARAMS['max_trades_per_day'])

    def __init__(self):
        self.broker.attach(self.data)
        self.equity = []; self.last_order = None; self.trades_today = 0; self.cur_day = None

    def next(self):
        d = self.data; dt = d.datetime.datetime(0); day = int(d.dayid[0])
        if day != self.cur_day:
            self.cur_day = day; self.trades_today = 0
        o = self.last_order
        if o is not None and o.status == 'Completed' and getattr(o, 'counted', False) is False:
            o.counted = True; self.trades_today += 1
        last_fill = o.exec_dt if (o is not None and o.status == 'Completed') else None
        free = o is None or o.status != 'Submitted'
        if free and d.valid[0] > 0 and self.trades_today < self.p.max_trades_per_day and \
                (last_fill is None or (dt - last_fill).total_seconds() >= self.p.cooldown_sec):
            prem = d.etf[0] - d.sig_iopv[0]
            cost = (self.p.comm_etf * d.etf[0] * d.unitn[0] + self.p.comm_bond * d.bsk_last[0]) / d.unitn[0]
            thr = self.p.theta_base + d.safety[0] + cost
            if prem > thr:
                self.last_order = self.broker.submit(ArbOrder('premium', dt, prem, thr))
            elif -prem > thr:
                self.last_order = self.broker.submit(ArbOrder('discount', dt, prem, thr))
        self.equity.append((dt, self.broker.getvalue()))


def run_backtest(e: pd.DataFrame, iopv_col='iopv', comm_etf=1e-5, price_mode='last', **over):
    feed_df = pd.DataFrame({
        'etf': e['last'].to_numpy(), 'sig_iopv': e[iopv_col].to_numpy(),
        'etf_ask': e['etf_ask_vwap'].to_numpy(), 'etf_bid': e['etf_bid_vwap'].to_numpy(),
        'bsk_last': e['basket_last'].to_numpy(), 'bsk_ask': e['basket_ask'].to_numpy(), 'bsk_bid': e['basket_bid'].to_numpy(),
        'est': e['est_cash'].to_numpy(), 'act': e['actual_cash'].to_numpy(), 'safety': e['safety'].to_numpy(),
        'valid': e['valid'].astype(float).to_numpy(), 'unitn': e['unit'].to_numpy(),
        'dayid': pd.factorize(e['D'])[0].astype(float)}, index=pd.DatetimeIndex(e['t']))
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(SnapFeed(dataname=feed_df))
    cerebro.setbroker(NextSnapshotBroker(comm_etf=comm_etf, price_mode=price_mode))
    cerebro.addstrategy(ArbStrategy, comm_etf=comm_etf, **over)
    st = cerebro.run(runonce=False)[0]
    eq = pd.Series([v for _, v in st.equity], index=pd.DatetimeIndex([t for t, _ in st.equity]), name='equity')
    eq.iloc[-1] = cerebro.broker.getvalue()                     # 计入 stop() 中最后一日的结算
    return pd.DataFrame(cerebro.broker.trades), eq


def run_cached(key: str, e: pd.DataFrame, **kw):
    """带缓存的回测：结果存于 WORK_DIR/runs/{key}.pkl，重复运行时直接读取。"""
    p = WORK_DIR / 'runs' / f'{key}.pkl'; p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return pd.read_pickle(p)
    t0 = time.time(); out = run_backtest(e, **kw); pd.to_pickle(out, p)
    print(f'   回测 {key} 完成，用时 {time.time() - t0:.0f}s')
    return out


# ============================================================================
#   绩效指标（无风险利率取 0；年化按 252 个交易日）
# ============================================================================
def metrics(eq: pd.Series, trades: pd.DataFrame, init=PARAMS['init_cash']) -> dict:
    daily = eq.groupby(eq.index.normalize()).last()
    ret = daily.pct_change().fillna(daily.iloc[0] / init - 1)
    total = eq.iloc[-1] / init - 1
    n = len(daily)
    dd = (eq / eq.cummax() - 1).min()
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan
    m = {'期末权益(元)': round(eq.iloc[-1], 2), '绝对收益(元)': round(eq.iloc[-1] - init, 2), '绝对收益率': total,
         '年化收益率': (1 + total) ** (252 / n) - 1, '夏普比率': sharpe, '最大回撤': dd, '交易次数': len(trades), '交易日数': n}
    if len(trades):
        m.update({'溢价套利次数': int((trades.side == 'premium').sum()), '折价套利次数': int((trades.side == 'discount').sum()),
                  '胜率': float((trades.pnl_final > 0).mean()), '佣金合计(元)': round(trades.commission.sum(), 2),
                  '现金差额修订合计(元)': round(trades.cash_true_up.sum(), 2)})
    return m


# ============================================================================
#   理解度校验分析
# ============================================================================
def cash_alignment_check(qty, daily, cash):
    """实证现金差额文件的行对齐。
    原理：est_cash_component 由当日篮子决定，篮子调整当天预估现金差额会跳变。
    若对齐正确，est 的大幅跳变应恰好落在 PCF 篮子调整日；若按"同一行"错位，跳变会整体提前一天。"""
    chg = qty.ne(qty.shift()).any(axis=1); chg.iloc[0] = False
    rows = []
    for name, col in [('正确对齐(pre_date=T-1 行的 est 为 T 日预估)', 'est_cash'), ('同行错位(pre_date=T 行的 est)', 'wrong_sameRow_est')]:
        d = daily[col].diff().abs()
        jumps = d[d > 2000].index
        rows.append({'对齐方式': name, '大幅跳变日数(|Δest|>2000元)': len(jumps),
                     '其中落在篮子调整日': int(chg.reindex(jumps).sum()),
                     '跳变日': ';'.join(jumps), '篮子调整日': ';'.join(chg[chg].index)})
    return pd.DataFrame(rows)


def iopv_bias_table(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, desc in [('iopv_noAI', '漏计应计利息'), ('iopv_actualCash', '误用 T 日实际现金差额(T+1 才可得)'),
                      ('iopv_netOnly', '仅用净价(漏应计利息+漏现金差额)'), ('iopv_sameRowEst', '现金差额行错位(用到 T+1 的预估)'),
                      ('iopv_pred', '用预估的 T+1 实际现金差额(进阶口径)')]:
        diff = e[col] - e['iopv']
        rows.append({'口径': desc, '列名': col, '平均偏差(元/份)': diff.mean(), '偏差中位数(元/份)': diff.median(),
                     '平均偏差占IOPV': (diff / e['iopv']).mean(), '最大绝对偏差(元/份)': diff.abs().max(),
                     '方向': '高估' if diff.mean() > 0 else '低估'})
    return pd.DataFrame(rows)


def anchor_check(e, daily, qty, ai):
    T = '2026-05-11'
    x = e[e['D'] == T]
    ai_basket = sum(qty.loc[T, k] * LOT_FACE * ai.loc[T, k] for k in BONDS)
    return {'锚点日': T, 'cash_component(05-11 实际)': -4194.91, 'nav_per_basket': 1050858.63, 'unit': 10000,
            '漏现金差额对每份IOPV偏移(元)': 4194.91 / 10000, '占每份净值': 4194.91 / 1050858.63,
            'est_cash_component(05-11 预估)': daily.loc[T, 'est_cash'],
            '一篮应计利息(元)': ai_basket, '漏应计利息对每份IOPV偏移(元)': -ai_basket / 10000,
            '当日平均IOPV(正确)': x['iopv'].mean(), '当日平均ETF价': x['last'].mean()}


def basket_switch_table(qty) -> pd.DataFrame:
    chg = qty.ne(qty.shift()).any(axis=1)
    t = qty[chg].copy(); t.columns = [f'{c}({TERMS[c]["name"]})_手' for c in t.columns]
    t['成分券数'] = (qty[chg] > 0).sum(axis=1)
    return t


# ============================================================================
#   可视化
# ============================================================================
def plot_equity(curves: dict, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(13, 5))
    for name, eq in curves.items():
        m = eq.resample('1min').last().dropna()
        ax.plot(range(len(m)), m.values / PARAMS['init_cash'], lw=1, label=name)
    m = list(curves.values())[0].resample('1min').last().dropna()
    ticks = np.linspace(0, len(m) - 1, 8).astype(int)
    ax.set_xticks(ticks); ax.set_xticklabels([m.index[i].strftime('%m-%d') for i in ticks])
    ax.set_ylabel('NAV (initial = 1.0, capital 2,000,000 CNY)'); ax.set_xlabel('trading time (non-trading gaps removed)')
    ax.set_title(title); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_iopv(e: pd.DataFrame, path: Path):
    m = e.set_index('t')[['last', 'iopv', 'iopv_noAI', 'iopv_netOnly', 'iopv_actualCash']].resample('5min').last().dropna()
    fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    x = range(len(m))
    ax[0].plot(x, m['last'], lw=.7, label='ETF last'); ax[0].plot(x, m['iopv'], lw=.7, label='IOPV (correct)')
    ax[0].plot(x, m['iopv_noAI'], lw=.7, label='IOPV w/o accrued interest'); ax[0].plot(x, m['iopv_netOnly'], lw=.7, label='IOPV net price only')
    ax[0].legend(); ax[0].set_title('511130 ETF price vs IOPV under correct and wrong definitions (5-min samples)')
    ax[1].plot(x, m['last'] - m['iopv'], lw=.6, label='premium = ETF last − IOPV (correct)')
    ax[1].plot(x, m['last'] - m['iopv_actualCash'], lw=.6, alpha=.7, label='premium using T+1 actual cash (look-ahead)')
    ax[1].axhline(0, color='k', lw=.5); ax[1].legend(); ax[1].set_ylabel('CNY / share')
    ticks = np.linspace(0, len(m) - 1, 8).astype(int)
    ax[1].set_xticks(ticks); ax[1].set_xticklabels([m.index[i].strftime('%m-%d') for i in ticks])
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


# ============================================================================
#   主流程
# ============================================================================
def main():
    t0 = time.time(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    qty, ai, daily, cash = load_static()
    print('== 1/5 构造快照面板与 IOPV')
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pp = WORK_DIR / 'panel.parquet'
    if pp.exists():
        e = pd.read_parquet(pp)
    else:
        e = build_iopv(build_panel(list(qty.index)), qty, ai, daily); e.to_parquet(pp)
    e.set_index('t')[['last', 'iopv', 'iopv_ask', 'iopv_bid', 'iopv_pred', 'iopv_noAI', 'iopv_actualCash', 'iopv_netOnly',
                      'iopv_sameRowEst', 'basket_last', 'est_cash']].resample('1min').last().dropna(subset=['last']) \
        .to_csv(OUT_DIR / 'IOPV序列_1min.csv')
    daily_tab = daily.join(ai.add_prefix('AI_')).join(qty.add_prefix('qty_'))
    daily_tab.to_csv(OUT_DIR / '逐日_PCF数量_应计利息_现金差额.csv')
    print(f'   面板 {len(e)} 行，用时 {time.time() - t0:.0f}s')

    print('== 2/5 双情景回测（last 口径，主结果）')
    res, curves, all_trades = {}, {}, []
    for i, (name, c) in enumerate(SCENARIOS.items()):
        tr, eq = run_cached(f'scen{i}_last', e, iopv_col='iopv', comm_etf=c)
        res[name] = metrics(eq, tr); curves[name] = eq
        tr.insert(0, '情景', name); all_trades.append(tr)
        print(f'   {name}: {res[name]}')
    trades = pd.concat(all_trades, ignore_index=True)
    for k in BONDS:                                             # 成交份额明细：每篮对应各券手数
        trades[f'{k}_手'] = trades['exec_time'].dt.strftime('%Y-%m-%d').map(qty[k]) * trades['n']
    trades.to_csv(OUT_DIR / '双情景_成交与份额明细.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(curves).resample('1min').last().dropna(how='all').to_csv(OUT_DIR / '双情景_净值曲线_1min.csv')
    comp = pd.DataFrame(res)
    comp.to_csv(OUT_DIR / '双情景_绩效对比.csv', encoding='utf-8-sig')
    plot_equity(curves, OUT_DIR / '任务2_净值曲线_双情景.png', '511130 ETF creation/redemption arbitrage: equity curves (next-snapshot fills)')

    print('== 3/5 加分项：对手盘 5 档 VWAP 口径')
    vres, vcurves = {}, {}
    for i, (name, c) in enumerate(SCENARIOS.items()):
        tr, eq = run_cached(f'scen{i}_vwap', e, iopv_col='iopv', comm_etf=c, price_mode='vwap')
        vres[name] = metrics(eq, tr); vcurves[name + '·VWAP'] = eq
    pd.DataFrame(vres).to_csv(OUT_DIR / '加分项_VWAP口径_绩效.csv', encoding='utf-8-sig')
    plot_equity({**curves, **vcurves}, OUT_DIR / '加分项_净值曲线_last与VWAP口径.png',
                'Equity curves: last-price fills vs opposite-side 5-level VWAP fills')

    print('== 4/5 理解度校验与进阶分析')
    al = cash_alignment_check(qty, daily, cash); al.to_csv(OUT_DIR / '现金差额行对齐_实证.csv', index=False, encoding='utf-8-sig')
    bias = iopv_bias_table(e); bias.to_csv(OUT_DIR / 'IOPV错误口径_偏差.csv', index=False, encoding='utf-8-sig')
    anchor = anchor_check(e, daily, qty, ai)
    pd.Series(anchor).to_csv(OUT_DIR / '锚点校验_20260511.csv', header=['值'], encoding='utf-8-sig')
    wrong = {}
    for col, desc in [('iopv', '正确口径(est)'), ('iopv_pred', '预估T+1实际现金差额'), ('iopv_noAI', '漏应计利息'),
                      ('iopv_actualCash', '误用T日实际现金差额'), ('iopv_netOnly', '仅净价'), ('iopv_sameRowEst', '现金差额行错位')]:
        tr, eq = run_cached('scen0_last' if col == 'iopv' else f'wrong_{col}', e, iopv_col=col, comm_etf=1e-5)
        m = metrics(eq, tr)
        m['名义收益(信号测算,元)'] = round(((tr.sig_prem.abs() - tr.thr + PARAMS['theta_base']) * tr.etf_shares).sum(), 2) if len(tr) else 0
        wrong[desc] = m
    pd.DataFrame(wrong).to_csv(OUT_DIR / '错误口径_回测扭曲对比.csv', encoding='utf-8-sig')
    basket_switch_table(qty).to_csv(OUT_DIR / '篮子切换明细.csv', encoding='utf-8-sig')
    plot_iopv(e, OUT_DIR / '任务2_IOPV与溢价.png')

    print('== 5/5 汇总')
    print(comp.to_string()); print(pd.DataFrame(vres).to_string()); print(bias.to_string())
    print(pd.DataFrame(wrong).to_string())
    print(al[['对齐方式', '大幅跳变日数(|Δest|>2000元)', '其中落在篮子调整日', '跳变日']].to_string())
    print(f'完成，用时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
