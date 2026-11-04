"""day35：漲停股「當日有解開可買」的進場驗證（接續 day34 / PROJECT_LOG 4.16）

day34 只能給區間：A(全部買得到，上限) ~ B(全部買不到，下限)。
本腳本用 OHLC（開高低收）把訊號日「收漲停」的股票分成兩類，量出真實落在區間哪裡：
  一字鎖：全天幾乎沒有低於收盤價的成交（收盤-最低 < TOL）→ 買不到
  中途打開過：最低價明顯低於收盤 → 當天有機會買到

情境（測試期、評估模型都沿用 day28 切分）：
  A  原版：訊號日收盤進場（上限）
  B  排除全部訊號日漲停股（下限）
  E1 只排除「一字鎖」，其餘漲停股仍以收盤價進場（樂觀：假設打開時買得到、成交在收盤價）
  E2 隔天開盤進場（t+1開盤買、t+4收盤賣）；隔天開盤即漲停(>=9.5%)者視為買不到、跳過後平均
     → 最貼近實際操作的版本（決策面板收盤後產生，隔天開盤下單）

用法：python day35_limit_up_unlock_test.py
  第一次執行會用 yfinance 下載 OHLC 並存成 ohlc_cache.pkl（需要網路）；之後直接讀快取。
  python day35_limit_up_unlock_test.py --refresh   強制重新下載 OHLC
需要：day28_sector_ranking.py、market_data_cache.pkl（109檔）與 watchlist.py 在同一個資料夾。
註：未計手續費/滑價；股價為還原權值價；開盤價買得到與否取決於當天流動性，仍是理想化假設。
"""
import sys, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import day28_sector_ranking as d

warnings.filterwarnings("ignore")
LIMIT = 0.095                      # 漲幅>=9.5% 視為收漲停
TOLS = (0.002, 0.005, 0.01)        # 「收盤-最低」小於此比例視為一字鎖（敏感度三檔）
TOL = 0.005
HERE = Path(__file__).parent
CACHE = HERE / "market_data_cache.pkl"
OHLC = HERE / "ohlc_cache.pkl"

obj = pickle.load(open(CACHE, "rb"))
prices, volumes = obj["prices"], obj["volumes"]
print(f"價格快取：下載於 {obj['downloaded_at']}，{prices.shape[1]} 檔、{prices.shape[0]} 個交易日")


def load_ohlc():
    if OHLC.exists() and "--refresh" not in sys.argv:
        o = pickle.load(open(OHLC, "rb"))
        print(f"OHLC 快取：下載於 {o['downloaded_at']}")
        return o
    import yfinance as yf
    syms = list(obj["symbols"])
    print(f"下載 {len(syms)} 檔 OHLC（auto_adjust=True）...")
    raw = yf.download(syms, period=obj.get("period", "3y"), progress=False, auto_adjust=True, group_by="ticker")
    out = {k: {} for k in ("open", "high", "low", "close")}
    for s in syms:
        name = d.STOCKS.get(s)
        if name is None or s not in raw.columns.get_level_values(0):
            continue
        for k, col in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close")):
            out[k][name] = raw[s][col]
    o = {k: pd.DataFrame(v) for k, v in out.items()}      # 不 ffill：缺值就是缺值
    o["downloaded_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    pickle.dump(o, open(OHLC, "wb"))
    print("✅ OHLC 快取已建立：ohlc_cache.pkl")
    return o


o = load_ohlc()
op, hi, lo = (o[k].reindex(index=prices.index, columns=prices.columns) for k in ("open", "high", "low"))
cl = prices

panel = d.build_panel(prices, volumes)


def stack(df):
    s = df.stack(); s.index.names = ["Date", "Ticker"]
    return s.reindex(panel.index).values


panel["dip"]   = stack((cl - lo) / cl)                       # 當天收盤比最低價高多少（0=全天在收盤價以上）
panel["o4"]    = stack(cl.shift(-4) / op.shift(-1) - 1)      # t+1開盤買、t+4收盤賣
panel["gap1"]  = stack(op.shift(-1) / cl - 1)                # 隔天開盤相對今日收盤的跳空
panel["open0"] = stack(op / cl.shift(1) - 1)                 # 訊號日開盤漲幅（判斷是不是開盤就在漲停）
panel["lim"]   = panel["r1"] >= LIMIT


def comp(df, label, off=0, pred="predicted", excl=None, skip=None):
    """excl：收盤即可知、排名前先排除的布林欄；skip：隔天才知道、選出後跳過再平均的布林欄"""
    rows = []
    for date, g in df.groupby(level="Date"):
        g = g.dropna(subset=[label])
        bench = g[label].mean()
        if excl is not None: g = g[~g[excl]]
        if len(g) < d.TOP_N * 2: continue
        r = g.sort_values(pred, ascending=False)
        top = r.head(d.TOP_N)
        if skip is not None: top = top[~top[skip]]
        rows.append((date, top[label].mean() if len(top) else 0.0, bench, spearmanr(r[pred], r[label])[0]))
    x = pd.DataFrame(rows, columns=["date", "long", "bench", "ic"]).set_index("date")
    s = x.iloc[off::d.FORWARD_DAYS]
    return (1 + s.long).prod() - 1, (1 + s.bench).prod() - 1, x.ic.mean()


train, test = d.split_train_test(panel)
test = test.copy()
test["predicted"] = d.train_model(train).predict(test[d.ALL_FEATURES])
print(f"\n測試期 {test.index.get_level_values('Date').min().date()} ~ {test.index.get_level_values('Date').max().date()}")

test["locked"] = test.lim & (test.dip < TOL)                 # 一字鎖（買不到）
test["unlocked"] = test.lim & ~test.locked                   # 中途打開過
test["gap_lock"] = test.gap1 >= LIMIT                        # 隔天開盤即漲停（買不到）

# ── 1. 前5名裡的漲停股，分類佔比 ────────────────────────────
tops = pd.concat([g.dropna(subset=["future_3d"]).sort_values("predicted", ascending=False).head(d.TOP_N)
                  for _, g in test.groupby(level="Date") if len(g.dropna(subset=["future_3d"])) >= d.TOP_N * 2])
print(f"\n【前5名 {len(tops)} 筆的訊號日狀態】（一字鎖門檻 TOL=收盤-最低<{TOL:.1%}）")
for tol in TOLS:
    lk = (tops.lim & (tops.dip < tol)).sum()
    print(f"  TOL={tol:.1%}: 收漲停 {tops.lim.sum()} 筆 ({tops.lim.mean():.1%})，其中一字鎖 {lk} 筆 ({lk/len(tops):.1%})，"
          f"中途打開過 {tops.lim.sum()-lk} 筆 ({(tops.lim.sum()-lk)/len(tops):.1%})")
ul = tops[tops.lim & (tops.dip >= TOL)]
if len(ul):
    print(f"  中途打開過者：最低價平均比收盤低 {ul.dip.mean():.2%}（中位 {ul.dip.median():.2%}）；"
          f"開盤就已在漲停(>=9.5%)的 {(ul.open0 >= LIMIT).mean():.1%}，開盤較低、盤中衝上去的 {(ul.open0 < LIMIT).mean():.1%}")
print(f"  前5名中，隔天開盤即漲停(跳空>=9.5%、開盤買不到)：{tops.gap1.ge(LIMIT).sum()} 筆 ({tops.gap1.ge(LIMIT).mean():.1%})")

# ── 2. 情境比較 ─────────────────────────────────────────────
def line(name, **kw):
    res = [comp(test, off=o, **kw) for o in (0, 1, 2)]
    ex = [(c - b) * 100 for c, b, _ in res]
    c0, b0, ic = res[0]
    print(f"  {name:<34} IC={ic:+.4f}  offset0 前5名={c0*100:+7.1f}% 基準={b0*100:+6.1f}% 超額={ex[0]:+7.1f} ｜"
          f" offset0/1/2={ex[0]:+.1f}/{ex[1]:+.1f}/{ex[2]:+.1f}  平均{np.mean(ex):+.1f}")

print("\n【情境比較】超額報酬（百分點）")
line("A 訊號日收盤進場(上限)", label="future_3d")
line("B 排除全部漲停(下限)", label="future_3d", excl="lim")
for tol in TOLS:
    test["locked"] = test.lim & (test.dip < tol)
    line(f"E1 只排除一字鎖 TOL={tol:.1%}(收盤進場)", label="future_3d", excl="locked")
test["locked"] = test.lim & (test.dip < TOL)
line("E2 隔天開盤進場(開盤漲停跳過)", label="o4", skip="gap_lock")
line("E2' 隔天開盤進場(不跳過,理想化)", label="o4")

# ── 3. 交叉檢查：台虹最近的漲停日分類，請對照 e-Leader ─────────
name = next((n for n in prices.columns if "台虹" in n), None)
if name:
    p = panel.xs(name, level="Ticker")
    rec = p[p.lim].tail(6)[["r1", "open0", "dip"]]
    print(f"\n【{name} 最近漲停日】（請對照 e-Leader 的開高低收確認分類是否正確）")
    for dt, r in rec.iterrows():
        k = "一字鎖" if r.dip < TOL else ("開盤即漲停後打開" if r.open0 >= LIMIT else "盤中衝上漲停")
        print(f"  {dt.date()}  漲幅{r.r1:+.2%}  開盤漲幅{r.open0:+.2%}  收盤高於最低價 {r.dip:.2%}  → {k}")
