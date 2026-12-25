
pip install arch

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import backtrader as bt
import openpyxl
from statsmodels.tsa.stattools import adfuller
from arch.unitroot import PhillipsPerron
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings('ignore', category=FutureWarning)

# ============================================================================
# 第 0 节  路径与参数配置
# ============================================================================
TASK1_DIR = Path(r"./output_任务1")                                  
ETF_FILE = TASK1_DIR / "511090_SH_20250401_20260331_1min_all.csv"
TL_FILE = TASK1_DIR / "TL_main_continuous_20250401_20260331_1min.csv"
DIV_FILE = Path(r"./测试项目3_基于 OU 过程的均值回归策略测试题/分红_511090.xlsx")
OUT_DIR = Path("./output_任务3")

SPLIT = '2025-10-01'          # 前 50%（2025-04 ~ 2025-09）训练/校准，后 50%（2025-10 ~ 2026-03）样本外验证
MULT = 10_000                 # TL 合约乘数：报价(元/百元面值) × 10000 = 每张合约价格
BARS_PER_DAY = 242
REEST_EVERY = 180             # 每 180 根 1 分钟 K 线重估一次参数
EG_CRIT_5PCT = -3.34          # Engle-Granger 两变量含常数 5% 临界值（残差 ADF 不能用普通 DF 表）

CAPITAL = 10_000_000          # 最大资金上限 1000 万
MAX_LOTS = 8                  # 最大期货仓位 8 手
FUT_MARGIN = 45_000           # TL 每手保证金（约合约价值 4%）
ETF_LOT = 100                 # ETF 最小交易单位 100 份
COST = dict(etf_comm=0.5e-4, etf_slip=0.001,   # ETF：佣金万 0.5 + 滑点 1 跳(0.001 元/份)
            fut_comm=3.0, fut_slip=100.0)      # TL：佣金 3 元/手 + 滑点 1 跳(0.01×10000=100 元/手)

BASELINE = dict(a=2.0, b=0.5, c=4.0, W=10 * BARS_PER_DAY)        # 基准参数（寻优前）
GRID = dict(a=[1.5, 2.0, 2.5, 3.0], b=[0.0, 0.25, 0.5, 1.0], c=[3.5, 4.0, 5.0, 6.0],
            W=[5 * BARS_PER_DAY, 10 * BARS_PER_DAY, 20 * BARS_PER_DAY])
TIME_STOP_HL = 3.0            # 时间止损：持仓超过 3 个半衰期强制平仓


# ============================================================================
#   数据
# ============================================================================
def load_dividends() -> pd.DataFrame:
    """分红_511090.xlsx 为"字段×批次"的转置表：读出每次的除息日(场内)与单位分红。"""
    ws = openpyxl.load_workbook(DIV_FILE, read_only=True).active
    rows = {r[0]: r[1:] for r in ws.iter_rows(values_only=True) if r and r[0]}
    df = pd.DataFrame({'ex_date': rows['除息日(场内)'], 'dividend': rows['单位分红(元)']}).dropna()
    df['ex_date'] = pd.to_datetime(df['ex_date']).dt.strftime('%Y-%m-%d')
    return df.sort_values('ex_date').reset_index(drop=True)


def load_data():
    e = pd.read_csv(ETF_FILE)[['kline_time', 'open', 'close']]
    f = pd.read_csv(TL_FILE)[['kline_time', 'code', 'open', 'close', 'hfq_open', 'hfq_close']]
    # 按 kline_time 内连接对齐：TL 15:01~15:15 的 15 根 K 线 ETF 无对应，自然剔除；其余时间轴完全一致
    d = e.merge(f, on='kline_time', suffixes=('_etf', '_tl'))
    assert len(d) == len(e), 'ETF 时间轴存在 TL 缺失的 K 线'
    d['t'] = pd.to_datetime(d['kline_time']); d['D'] = d['kline_time'].str[:10]

    divs = load_dividends()
    divs = divs[(divs.ex_date >= d.D.min()) & (divs.ex_date <= d.D.max())]
    fac = np.ones(len(d)); rec = []
    for _, r in divs.iterrows():
        i = d.index[d.D == r.ex_date][0]
        pc = d.loc[i - 1, 'close_etf']; k = pc / (pc - r.dividend)
        fac[i:] *= k
        rec.append(dict(ex_date=r.ex_date, dividend=r.dividend, prev_close=pc, first_close=d.loc[i, 'close_etf'],
                        raw_gap_pct=(d.loc[i, 'close_etf'] / pc - 1) * 100, factor=k,
                        adj_gap_pct=(d.loc[i, 'close_etf'] * fac[i] / (pc * fac[i - 1]) - 1) * 100))
    d['div_factor'] = fac
    d['etf_raw'] = d['close_etf']
    d['etf'] = d['close_etf'] * fac                                             
    d['tl'] = d['hfq_close'] * MULT

    d['etf_px'] = d['close_etf']; d['etf_px_open'] = d['open_etf']
    d['div_cash'] = 0.0
    for _, r in divs.iterrows():
        d.loc[d.index[d.D == r.ex_date][0], 'div_cash'] = r.dividend
    d['tl_px'] = d['close_tl'] * MULT; d['tl_px_open'] = d['open_tl'] * MULT
    d['tl_k'] = d['hfq_close'] / d['close_tl']                                 
    roll = d['code'].ne(d['code'].shift()) & (d.index > 0)

    d['roll_adj'] = np.where(roll, d['tl_px'].shift() * (1 - d['tl_k'].shift() / d['tl_k']), 0.0)
    d['is_roll'] = roll
    d['is_train'] = d['t'] < pd.Timestamp(SPLIT)
    return d, pd.DataFrame(rec)


# ============================================================================
#   OU 参数估计工具与样本内静态校准
# ============================================================================
def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
    return alpha, beta


def fit_ou(z: np.ndarray, day: np.ndarray, dt=1.0) -> dict:
    same = day[1:] == day[:-1]                                  
    z0, z1 = z[:-1][same], z[1:][same]
    b, a = ols(z1, z0)
    resid = z1 - b - a * z0
    s_e = resid.std(ddof=2)
    if not (0 < a < 1):
        return dict(a=a, b=b, mu=np.nan, theta=np.nan, sigma=np.nan, sigma_eq=np.nan, half_life=np.nan, s_e=s_e)
    theta = -np.log(a) / dt
    sigma = s_e * np.sqrt(2 * theta / (1 - a ** 2))
    return dict(a=a, b=b, mu=b / (1 - a), theta=theta, sigma=sigma, sigma_eq=sigma / np.sqrt(2 * theta),
                half_life=np.log(2) / theta, s_e=s_e, resid=resid)


def static_calibration(d: pd.DataFrame) -> dict:
    tr = d[d.is_train]
    out = {}
    for name, col in [('分红调整后', 'etf'), ('未做分红调整', 'etf_raw')]:
        alpha, beta = ols(tr[col].to_numpy(), tr['tl'].to_numpy())
        z = tr[col].to_numpy() - alpha - beta * tr['tl'].to_numpy()
        adf = adfuller(z, maxlag=10, autolag=None, regression='c')
        pp = PhillipsPerron(z, trend='c')
        ou = fit_ou(z, tr['D'].to_numpy())
        out[name] = dict(alpha=alpha, beta=beta, beta_raw_quote=beta * MULT,
                         notional_hedge=beta * tr['tl'].mean() / tr[col].mean(),
                         ADF=adf[0], ADF_p_DF表=adf[1], PP=pp.stat, PP_p=pp.pvalue, EG_5pct=EG_CRIT_5PCT,
                         EG判定='平稳(拒绝单位根)' if adf[0] < EG_CRIT_5PCT else '不能拒绝单位根(边界)',
                         **{k: v for k, v in ou.items() if k != 'resid'})
    return out


# ============================================================================
#   滚动估计（红线 K：beta/alpha 与 OU 参数只用"截至估计时刻"的历史 K 线）
# ============================================================================
def rolling_params(d: pd.DataFrame, W: int) -> pd.DataFrame:
    n = len(d); etf = d['etf'].to_numpy(); tl = d['tl'].to_numpy(); day = d['D'].to_numpy()
    cols = {k: np.full(n, np.nan) for k in ['alpha', 'beta', 'mu', 'theta', 'sigma_eq', 'half_life', 'adf']}
    gate = np.zeros(n, bool); est_rows = []
    for i_k in range(W - 1, n - 1, REEST_EVERY):
        sl = slice(i_k - W + 1, i_k + 1)
        alpha, beta = ols(etf[sl], tl[sl])
        z = etf[sl] - alpha - beta * tl[sl]
        ou = fit_ou(z, day[sl])
        adf = adfuller(z, maxlag=5, autolag=None, regression='c')[0]
        ok = np.isfinite(ou['theta']) and adf < EG_CRIT_5PCT    
        tgt = slice(i_k + 1, min(i_k + 1 + REEST_EVERY, n))
        for k, v in [('alpha', alpha), ('beta', beta), ('mu', ou['mu']), ('theta', ou['theta']),
                     ('sigma_eq', ou['sigma_eq']), ('half_life', ou['half_life']), ('adf', adf)]:
            cols[k][tgt] = v
        gate[tgt] = ok
        est_rows.append(dict(est_time=d['kline_time'].iat[i_k], window_start=d['kline_time'].iat[i_k - W + 1],
                             alpha=alpha, beta=beta, mu=ou['mu'], theta=ou['theta'], sigma_eq=ou['sigma_eq'],
                             half_life=ou['half_life'], adf=adf, gate=ok))
    p = pd.DataFrame(cols, index=d.index); p['gate'] = gate
    p['Z'] = etf - p['alpha'] - p['beta'] * tl
    p['S'] = (p['Z'] - p['mu']) / p['sigma_eq']
    return p, pd.DataFrame(est_rows)


# ============================================================================
#   交易规则（快速仿真器与 backtrader 共用）
# ============================================================================
def size_from_beta(S, beta_adj, div_factor, tl_k, etf_px, c):
    lots = int(np.clip(round(MAX_LOTS * min(abs(S) / c, 1.0)), 1, MAX_LOTS))
    while lots >= 1:
        beta_raw = beta_adj * tl_k / div_factor
        shares = int(round(lots / beta_raw / ETF_LOT)) * ETF_LOT
        need = shares * etf_px + lots * FUT_MARGIN                 
        if need <= CAPITAL:
            return lots, shares
        lots -= 1
    return 0, 0


def decide(pos_dir, S, gate, a, b, c, held, hl):
    if not np.isfinite(S):
        return None
    if pos_dir == 0:
        if gate and S >= a:
            return 'open_short'
        if gate and S <= -a:
            return 'open_long'
        return None
    if abs(S) > c:
        return 'stop'
    if abs(S) < b:
        return 'close'
    if np.isfinite(hl) and held > TIME_STOP_HL * hl:
        return 'time'
    return None


def fast_sim(d: pd.DataFrame, p: pd.DataFrame, a, b, c, start, end):
    idx = np.where((d['kline_time'].to_numpy() >= start) & (d['kline_time'].to_numpy() < end))[0]
    S = p['S'].to_numpy(); gate = p['gate'].to_numpy(); hl = p['half_life'].to_numpy(); beta = p['beta'].to_numpy()
    eo, ec = d['etf_px_open'].to_numpy(), d['etf_px'].to_numpy(); to, tc = d['tl_px_open'].to_numpy(), d['tl_px'].to_numpy()
    fac = d['div_factor'].to_numpy(); kk = d['tl_k'].to_numpy(); day = d['D'].to_numpy()
    div = d['div_cash'].to_numpy(); radj = d['roll_adj'].to_numpy(); isroll = d['is_roll'].to_numpy()
    cash = CAPITAL; q_e = 0; q_f = 0; f_entry = 0.0; pos = 0; held = 0; hl_e = np.nan
    pending = None; ntr = 0; eq_day = {}; first = True
    for i in idx:
        if not first:                                             
            if div[i] and q_e:
                cash += q_e * div[i]
            if isroll[i] and q_f:
                cash += q_f * radj[i] - abs(q_f) * 2 * (COST['fut_comm'] + COST['fut_slip'])
        first = False
        if pending is not None:                                 
            act, lots, sh = pending; pending = None
            if act in ('close', 'stop', 'time') and pos != 0:
                cash += q_e * eo[i] - abs(q_e) * (eo[i] * COST['etf_comm'] + COST['etf_slip'])
                cash += q_f * (to[i] - f_entry) - abs(q_f) * (COST['fut_comm'] + COST['fut_slip'])
                q_e = q_f = 0; pos = 0
            elif act in ('open_long', 'open_short') and pos == 0 and lots > 0:
                sgn = 1 if act == 'open_long' else -1
                q_e = sgn * sh; q_f = -sgn * lots; f_entry = to[i]
                cash -= q_e * eo[i] + abs(q_e) * (eo[i] * COST['etf_comm'] + COST['etf_slip'])
                cash -= abs(q_f) * (COST['fut_comm'] + COST['fut_slip'])
                pos = sgn; held = 0; hl_e = hl[i - 1]; ntr += 1
        if pos != 0:
            held += 1
        act = decide(pos, S[i], gate[i], a, b, c, held, hl_e)
        if act in ('open_long', 'open_short'):
            lots, sh = size_from_beta(S[i], beta[i], fac[i], kk[i], ec[i], c)
            pending = (act, lots, sh)
        elif act is not None:
            pending = (act, 0, 0)
        eq_day[day[i]] = cash + q_e * ec[i] + q_f * (tc[i] - f_entry)
    eq = pd.Series(eq_day)
    return eq, ntr


def grid_search(d, params_by_W):
    rows = []
    for W, p in params_by_W.items():
        for a in GRID['a']:
            for b in GRID['b']:
                for c in GRID['c']:
                    if not (0 <= b < a < c):
                        continue
                    eq, n = fast_sim(d, p, a, b, c, '2025-04-01', SPLIT)
                    r = eq.pct_change().fillna(eq.iloc[0] / CAPITAL - 1)
                    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 and n >= 5 else np.nan
                    
                    eq2, n2 = fast_sim(d, p, a, b, c, SPLIT, '2026-04-01')
                    r2 = eq2.pct_change().fillna(eq2.iloc[0] / CAPITAL - 1)
                    sh2 = r2.mean() / r2.std() * np.sqrt(252) if r2.std() > 0 and n2 >= 5 else np.nan
                    rows.append(dict(a=a, b=b, c=c, W=W, W_days=W // BARS_PER_DAY, train_sharpe=sh,
                                     train_return=eq.iloc[-1] / CAPITAL - 1, trades=n,
                                     test_sharpe_诊断=sh2, test_return_诊断=eq2.iloc[-1] / CAPITAL - 1, test_trades_诊断=n2))
    return pd.DataFrame(rows)


# ============================================================================
#   backtrader 策略：两条数据源，市价单在下一根 K 线开盘成交（backtrader 默认撮合）
# ============================================================================
class Feed(bt.feeds.PandasData):
    lines = ('S', 'gate', 'hl', 'beta', 'fac', 'k', 'Z', 'div', 'radj', 'isroll')
    params = (('datetime', None), ('volume', None), ('openinterest', None), ('S', -1), ('gate', -1),
              ('hl', -1), ('beta', -1), ('fac', -1), ('k', -1), ('Z', -1), ('div', -1), ('radj', -1), ('isroll', -1))


class EtfComm(bt.CommInfoBase):
    params = (('stocklike', True), ('commtype', bt.CommInfoBase.COMM_FIXED))

    def _getcommission(self, size, price, pseudoexec):          # price 为 ETF 原始成交价
        return abs(size) * (price * COST['etf_comm'] + COST['etf_slip'])


class FutComm(bt.CommInfoBase):
    params = (('stocklike', False), ('commtype', bt.CommInfoBase.COMM_FIXED), ('mult', MULT), ('margin', FUT_MARGIN))

    def _getcommission(self, size, price, pseudoexec):
        return abs(size) * (COST['fut_comm'] + COST['fut_slip'])


class OUPairStrategy(bt.Strategy):
    params = dict(a=2.0, b=0.5, c=4.0)

    def __init__(self):
        self.etf, self.fut = self.datas[0], self.datas[1]
        self.pos = 0; self.held = 0; self.hl_entry = np.nan
        self.log = []; self.equity = []; self.cur = None; self.adj = []
        self.prev_e = 0; self.prev_f = 0                              # 上一根收盘时的持仓（用于分红/换月结算）

    def notify_order(self, order):
        if order.status == order.Completed:
            self.log.append(dict(time=bt.num2date(order.executed.dt), data='ETF' if order.data is self.etf else 'TL',
                                 size=order.executed.size, price=order.executed.price, comm=order.executed.comm,
                                 action=self.cur))

    def next(self):
        d = self.etf
        t = bt.num2date(d.datetime[0])
        if d.div[0] > 0 and self.prev_e:                              # 除息日：上一根收盘持仓收/付分红
            amt = self.prev_e * d.div[0]; self.broker.add_cash(amt); self.adj.append((t, 'dividend', amt))
        if d.isroll[0] > 0 and self.prev_f:                           # 换月：补记展期调整并计平旧开新成本
            amt = self.prev_f * d.radj[0] - abs(self.prev_f) * 2 * (COST['fut_comm'] + COST['fut_slip'])
            self.broker.add_cash(amt); self.adj.append((t, 'roll', amt))
        if self.pos != 0:
            self.held += 1
        act = decide(self.pos, d.S[0], d.gate[0] > 0, self.p.a, self.p.b, self.p.c, self.held, self.hl_entry)
        if act in ('open_long', 'open_short'):
            lots, sh = size_from_beta(d.S[0], d.beta[0], d.fac[0], d.k[0], d.close[0], self.p.c)
            if lots > 0:
                sgn = 1 if act == 'open_long' else -1
                self.cur = act
                self.order_target_size(self.etf, sgn * sh)            # 下一根开盘成交
                self.order_target_size(self.fut, -sgn * lots)
                self.pos = sgn; self.held = 0; self.hl_entry = d.hl[0]
        elif act is not None:
            self.cur = act
            self.order_target_size(self.etf, 0); self.order_target_size(self.fut, 0)
            self.pos = 0
        self.equity.append((t, self.broker.getvalue(), self.pos, d.S[0], d.Z[0]))
        self.prev_e = self.getposition(self.etf).size; self.prev_f = self.getposition(self.fut).size


def run_bt(d, p, a, b, c, start, end):
    m = (d['kline_time'] >= start) & (d['kline_time'] < end)
    dd, pp = d[m], p[m]
    ix = pd.DatetimeIndex(dd['t'])
    extra = pd.DataFrame({'S': pp['S'].to_numpy(), 'gate': pp['gate'].astype(float).to_numpy(), 'hl': pp['half_life'].to_numpy(),
                          'beta': pp['beta'].to_numpy(), 'fac': dd['div_factor'].to_numpy(), 'k': dd['tl_k'].to_numpy(),
                          'Z': pp['Z'].to_numpy(), 'div': dd['div_cash'].to_numpy(), 'radj': dd['roll_adj'].to_numpy(),
                          'isroll': dd['is_roll'].astype(float).to_numpy()}, index=ix)
    
    etf_df = pd.DataFrame({'open': dd['etf_px_open'].to_numpy(), 'high': dd['etf_px'].to_numpy(), 'low': dd['etf_px'].to_numpy(),
                           'close': dd['etf_px'].to_numpy()}, index=ix).join(extra)
    fut_df = pd.DataFrame({'open': dd['tl_px_open'].to_numpy() / MULT, 'high': dd['tl_px'].to_numpy() / MULT,
                           'low': dd['tl_px'].to_numpy() / MULT, 'close': dd['tl_px'].to_numpy() / MULT}, index=ix).join(extra)
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(Feed(dataname=etf_df), name='ETF'); cerebro.adddata(Feed(dataname=fut_df), name='TL')
    cerebro.broker.setcash(CAPITAL)
    cerebro.broker.addcommissioninfo(EtfComm(), name='ETF'); cerebro.broker.addcommissioninfo(FutComm(), name='TL')
    cerebro.addstrategy(OUPairStrategy, a=a, b=b, c=c)
    st = cerebro.run(runonce=False)[0]
    eq = pd.DataFrame(st.equity, columns=['time', 'equity', 'pos', 'S', 'Z']).set_index('time')
    return eq, pd.DataFrame(st.log), pd.DataFrame(st.adj, columns=['time', 'kind', 'amount'])


def trades_from_log(log: pd.DataFrame, adj: pd.DataFrame = None) -> pd.DataFrame:
    if log.empty:
        return pd.DataFrame()
    g = log.groupby(['time', 'action'], sort=False)
    legs = g.apply(lambda x: pd.Series({'etf_size': x.loc[x.data == 'ETF', 'size'].sum(),
                                        'etf_px': x.loc[x.data == 'ETF', 'price'].mean(),
                                        'tl_size': x.loc[x.data == 'TL', 'size'].sum(),
                                        'tl_px': x.loc[x.data == 'TL', 'price'].mean(), 'comm': x['comm'].sum()}),
                   include_groups=False).reset_index()
    rows = []; op = None
    for _, r in legs.iterrows():
        if r.action.startswith('open'):
            op = r
        elif op is not None:
            pnl = op.etf_size * (r.etf_px - op.etf_px) + op.tl_size * (r.tl_px - op.tl_px) * MULT - op.comm - r.comm
            extra = 0.0
            if adj is not None and len(adj):                       
                extra = adj.loc[(adj.time > op.time) & (adj.time <= r.time), 'amount'].sum()
            pnl += extra
            rows.append(dict(open_time=op.time, close_time=r.time, direction='做多价差' if op.etf_size > 0 else '做空价差',
                             exit_reason={'close': '平仓', 'stop': '止损', 'time': '时间止损'}[r.action],
                             etf_shares=op.etf_size, tl_lots=op.tl_size, etf_open_px=op.etf_px, etf_close_px=r.etf_px,
                             tl_open_px=op.tl_px, tl_close_px=r.tl_px, cost=op.comm + r.comm, div_roll_adj=extra, pnl=pnl,
                             hold_min=None))
            op = None
    return pd.DataFrame(rows)


# ============================================================================
#   绩效指标（无风险利率 0，年化 252 日）
# ============================================================================
def metrics(eq: pd.Series, trades: pd.DataFrame) -> dict:
    daily = eq.groupby(eq.index.normalize()).last()
    ret = daily.pct_change().fillna(daily.iloc[0] / CAPITAL - 1)
    tot = eq.iloc[-1] / CAPITAL - 1; n = len(daily)
    m = {'期末权益': round(eq.iloc[-1], 2), '绝对收益(元)': round(eq.iloc[-1] - CAPITAL, 2), '收益率': tot,
         '年化收益率': (1 + tot) ** (252 / n) - 1, '夏普比率': ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan,
         '最大回撤': (eq / eq.cummax() - 1).min(), '交易次数': len(trades)}
    if len(trades):
        w = trades.pnl > 0
        m.update({'胜率': w.mean(), '盈亏比': trades.pnl[w].mean() / -trades.pnl[~w].mean() if (~w).any() and w.any() else np.nan,
                  '平均持仓(分钟)': trades.hold_min.mean(), '止损次数': int((trades.exit_reason == '止损').sum()),
                  '时间止损次数': int((trades.exit_reason == '时间止损').sum()), '交易成本合计': trades.cost.sum()})
    return m


# ============================================================================
#   可视化
# ============================================================================
def plot_dividend(d, path):
    tr = d[d.is_train]
    fig, ax = plt.subplots(2, 1, figsize=(13, 7))
    for col, lab in [('etf_raw', 'raw'), ('etf', 'backward-adjusted (hfq)')]:
        ax[0].plot(d['t'], d[col], lw=.6, label=f'511090 {lab}')
        al, be = ols(tr[col].to_numpy(), tr['tl'].to_numpy())
        ax[1].plot(d['t'], d[col] - al - be * d['tl'], lw=.5, label=f'spread with {lab} ETF (beta={be:.3e})')
    for x in ['2025-04-21', '2025-12-01']:
        for a_ in ax:
            a_.axvline(pd.Timestamp(x), color='r', ls='--', lw=.8)
    ax[0].legend(); ax[0].set_title('511090 price: raw vs dividend-adjusted (red = ex-dividend days)')
    ax[1].legend(); ax[1].set_title('Spread Z = ETF − α − β·TL (α, β fitted on training period only)')
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_zscore_series(eq, trades, a, b, c, path, title):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    x = np.arange(len(eq)); S = eq['S'].clip(-8, 8)
    ax.plot(x, S, lw=.35, color='gray', label='S_t (z-score)')
    for k, col, nm in [(a, 'tab:orange', 'open ±a'), (b, 'tab:green', 'exit ±b'), (c, 'tab:red', 'stop ±c')]:
        ax.axhline(k, color=col, ls='--', lw=.9, label=f'{nm} = ±{k}'); ax.axhline(-k, color=col, ls='--', lw=.9)
    pos_of = {t: i for i, t in enumerate(eq.index)}
    mk = {'做多价差': ('^', 'tab:blue'), '做空价差': ('v', 'tab:purple')}
    for _, r in trades.iterrows():
        io = pos_of.get(r.open_time); ic = pos_of.get(r.close_time)
        if io is not None:
            ax.scatter(io, S.iloc[max(io - 1, 0)], marker=mk[r.direction][0], color=mk[r.direction][1], s=28, zorder=3)
        if ic is not None:
            cm = {'平仓': 'tab:green', '止损': 'tab:red', '时间止损': 'black'}[r.exit_reason]
            ax.scatter(ic, S.iloc[max(ic - 1, 0)], marker='x', color=cm, s=28, zorder=3)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker='^', ls='', color='tab:blue'), Line2D([], [], marker='v', ls='', color='tab:purple'),
          Line2D([], [], marker='x', ls='', color='tab:green'), Line2D([], [], marker='x', ls='', color='tab:red'),
          Line2D([], [], marker='x', ls='', color='black')]
    l += ['open long spread', 'open short spread', 'exit (|S|<b)', 'stop loss (|S|>c)', 'time stop (3×half-life)']
    ax.legend(h, l, ncol=5, fontsize=8, loc='upper left')
    ticks = np.linspace(0, len(eq) - 1, 8).astype(int)
    ax.set_xticks(ticks); ax.set_xticklabels([eq.index[i].strftime('%Y-%m-%d') for i in ticks])
    ax.set_ylim(-8.5, 8.5); ax.set_title(title); ax.set_ylabel('S_t'); plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_zscore_dist(S_in, S_out, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    xs = np.linspace(-6, 6, 400)
    for k, (S, nm) in enumerate([(S_in, 'in-sample (train)'), (S_out, 'out-of-sample (test)')]):
        S = S[np.isfinite(S)]; S = S[np.abs(S) < 12]
        ax[k].hist(S, bins=120, density=True, alpha=.6, label=f'{nm}: mean={S.mean():.2f}, sd={S.std():.2f}\n'
                                                                f'skew={stats.skew(S):.2f}, ex.kurt={stats.kurtosis(S):.2f}')
        ax[k].plot(xs, stats.norm.pdf(xs), 'r', lw=1.2, label='N(0,1)'); ax[k].set_xlim(-6, 6); ax[k].legend(fontsize=8)
        ax[k].set_title(f'z-score distribution, {nm}')
        qs = np.linspace(.001, .999, 300)
        ax[2].plot(stats.norm.ppf(qs), np.quantile(S, qs), lw=1.2, label=nm)
    ax[2].plot([-4, 4], [-4, 4], 'k--', lw=.8); ax[2].set_title('QQ plot vs N(0,1)'); ax[2].legend()
    ax[2].set_xlabel('normal quantile'); ax[2].set_ylabel('sample quantile')
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_spread_position(eq, path, title):
    fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    x = np.arange(len(eq))
    ax[0].plot(x, eq['Z'], lw=.4); ax[0].set_title(f'{title}: rolling-hedged spread Z_t = ETF − α_t − β_t·TL (CNY/share)')
    ax[1].plot(x, eq['S'].clip(-8, 8), lw=.35, color='gray'); ax[1].set_title('standardized spread S_t = (Z_t − μ)/σ_eq')
    ax[2].fill_between(x, eq['pos'], step='post', alpha=.6); ax[2].set_yticks([-1, 0, 1])
    ax[2].set_yticklabels(['short spread', 'flat', 'long spread']); ax[2].set_title('position')
    ticks = np.linspace(0, len(eq) - 1, 8).astype(int)
    ax[2].set_xticks(ticks); ax[2].set_xticklabels([eq.index[i].strftime('%Y-%m-%d') for i in ticks])
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_equity(curves: dict, path):
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for nm, eq in curves.items():
        ax.plot(np.arange(len(eq)), eq['equity'].to_numpy() / CAPITAL, lw=1, label=nm)
    e0 = list(curves.values())[0]; ticks = np.linspace(0, len(e0) - 1, 8).astype(int)
    ax.set_xticks(ticks); ax.set_xticklabels([e0.index[i].strftime('%Y-%m-%d') for i in ticks])
    ax.set_title('Out-of-sample equity (capital 10,000,000 CNY): baseline vs optimized'); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


# ============================================================================
#   主流程
# ============================================================================
def main():
    t0 = time.time(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('== 1/6 数据与分红调整')
    d, div_rec = load_data()
    div_rec.to_csv(OUT_DIR / '分红除权处理.csv', index=False, encoding='utf-8-sig')
    plot_dividend(d, OUT_DIR / '任务3_分红调整前后对比.png')

    print('== 2/6 样本内静态校准')
    cal = pd.DataFrame(static_calibration(d)); cal.to_csv(OUT_DIR / '样本内校准_beta_ADF_OU参数.csv', encoding='utf-8-sig')
    print(cal.to_string())

    print('== 3/6 滚动估计（各窗口 W）')
    params, est = {}, {}
    for W in sorted(set(GRID['W'] + [BASELINE['W']])):
        params[W], est[W] = rolling_params(d, W)
        est[W].to_csv(OUT_DIR / f'滚动估计_W{W // BARS_PER_DAY}日.csv', index=False)

    print('== 4/6 训练区间超参网格搜索（目标：训练区间日度夏普）')
    g = grid_search(d, params).sort_values('train_sharpe', ascending=False)
    g.to_csv(OUT_DIR / '超参网格搜索_训练区间.csv', index=False, encoding='utf-8-sig')
    best = g.iloc[0]; OPT = dict(a=best.a, b=best.b, c=best.c, W=int(best.W))
    print(g.head(10).to_string()); print('最优：', OPT)

    print('== 5/6 backtrader：基准 vs 寻优，在训练区间与样本外验证区间分别回测')
    res, curves, trade_tabs = {}, {}, {}
    for tag, P in [('基准参数', BASELINE), ('寻优参数', OPT)]:
        for per, (s, e_) in [('训练区间', ('2025-04-01', SPLIT)), ('验证区间', (SPLIT, '2026-04-01'))]:
            eq, log, adj = run_bt(d, params[P['W']], P['a'], P['b'], P['c'], s, e_)
            tr = trades_from_log(log, adj)
            if len(tr):
                tr['hold_min'] = [int(((eq.index >= o) & (eq.index < c_)).sum()) for o, c_ in zip(tr.open_time, tr.close_time)]
            res[f'{tag}·{per}'] = {**{k: P[k] for k in 'abc'}, 'W(日)': P['W'] // BARS_PER_DAY, **metrics(eq['equity'], tr)}
            if per == '验证区间':
                curves[tag] = eq; trade_tabs[tag] = tr
                tr.to_csv(OUT_DIR / f'成交明细_{tag}_验证区间.csv', index=False, encoding='utf-8-sig')
    perf = pd.DataFrame(res); perf.to_csv(OUT_DIR / '基准vs寻优_绩效对比.csv', encoding='utf-8-sig')
    print(perf.to_string())

    print('== 6/6 输出序列与图')
    pO = params[OPT['W']]
    out = d[['kline_time', 'etf_raw', 'etf', 'div_factor', 'tl']].join(pO[['alpha', 'beta', 'mu', 'theta', 'sigma_eq',
                                                                            'half_life', 'adf', 'gate', 'Z', 'S']])
    out.rename(columns={'etf': 'etf_adj', 'tl': 'tl_contract_value', 'S': 'z_score'}).to_csv(
        OUT_DIR / 'beta_zscore序列_寻优参数.csv', index=False)
    eqO = curves['寻优参数']
    plot_zscore_series(eqO, trade_tabs['寻优参数'], OPT['a'], OPT['b'], OPT['c'], OUT_DIR / '任务3_图1_zscore时序_信号.png',
                       f"Out-of-sample z-score with thresholds and trades (a={OPT['a']}, b={OPT['b']}, c={OPT['c']}, W={OPT['W'] // BARS_PER_DAY}d)")
    plot_zscore_dist(pO.loc[d.is_train, 'S'].to_numpy(), pO.loc[~d.is_train, 'S'].to_numpy(), OUT_DIR / '任务3_图2_zscore分布_QQ.png')
    plot_spread_position(eqO, OUT_DIR / '任务3_图3_价差Z与仓位.png', 'Out-of-sample')
    plot_equity(curves, OUT_DIR / '任务3_净值曲线_验证区间.png')
    print(f'完成，用时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
