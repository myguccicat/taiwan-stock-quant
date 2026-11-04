"""day34：進場時點驗證——回測假設「訊號日收盤價進場」，但訊號日收漲停的股票實際上買不到。

2026-10-17 起因：決策面板第1名台虹(8039)在訊號日(10/16)收漲停鎖死，收盤買不到。
本腳本檢查回測報酬有多少依賴「買得到訊號日收盤價」這個假設。

檢查項目：
  A 原版（訊號日收盤進場，day28現行做法）
  B 排除訊號日漲停股（r1>=9.5%）
  C 延後1天（t+1收盤進場、t+4收盤出場）
  1 前5名選股裡，訊號日漲停股佔多少、隔天又續鎖(也買不到)的比例
  2 用「延後1天進場」標籤重新訓練模型再評估（最關鍵：模型有沒有買得到的選股能力）

用法：python day34_entry_lag_test.py          （讀 market_data_cache.pkl，不連網、不改快取）
註：延後1天收盤進場本身仍偏樂觀（續鎖漲停的隔天也買不到），且未計手續費/滑價。
"""
import pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
import day28_sector_ranking as d

warnings.filterwarnings("ignore")
LIMIT = 0.095   # 前一日漲幅>=9.5% 視為收漲停（台股漲跌幅10%）
CACHE = Path(__file__).with_name("market_data_cache.pkl")

obj = pickle.load(open(CACHE, "rb"))
prices, volumes = obj["prices"], obj["volumes"]
print(f"快取：下載於 {obj['downloaded_at']}，{prices.shape[1]} 檔、{prices.shape[0]} 個交易日")

panel = d.build_panel(prices, volumes)
def _stack(f):
    s = pd.DataFrame({t: f(prices[t]) for t in prices.columns}).stack(); s.index.names = ["Date", "Ticker"]
    return s.reindex(panel.index).values
panel["lag1"]    = _stack(lambda p: p.shift(-4) / p.shift(-1) - 1)     # t+1收盤買、t+4收盤賣
panel["r1_next"] = _stack(lambda p: p.pct_change().shift(-1))          # 隔天報酬

def comp(df, label, drop_limit, off=0, pred="predicted"):
    rows = []
    for date, g in df.groupby(level="Date"):
        g = g.dropna(subset=[label])
        if drop_limit: g = g[g["r1"] < LIMIT]
        if len(g) < d.TOP_N * 2: continue
        r = g.sort_values(pred, ascending=False)
        rows.append((date, r[label].head(d.TOP_N).mean(), g[label].mean(), spearmanr(r[pred], r[label])[0]))
    x = pd.DataFrame(rows, columns=["date", "long", "bench", "ic"]).set_index("date")
    s = x.iloc[off::d.FORWARD_DAYS]
    return (1+s.long).prod()-1, (1+s.bench).prod()-1, x.ic.mean()

# ── 第一部分：沿用 day28 的切分與評估用模型 ──────────────
train, test = d.split_train_test(panel)
test = test.copy()
test["predicted"] = d.train_model(train).predict(test[d.ALL_FEATURES])
print(f"\n【沿用day28切分】訓練 {train.index.get_level_values('Date').min().date()}~{train.index.get_level_values('Date').max().date()}"
      f"｜測試 {test.index.get_level_values('Date').min().date()}~{test.index.get_level_values('Date').max().date()}")
for name, lab, drop in (("A 原版(訊號日收盤進場)", "future_3d", False), ("B 排除訊號日漲停股", "future_3d", True),
                        ("C 延後1天收盤進場", "lag1", False), ("D 排除漲停+延後1天", "lag1", True)):
    c, b, ic = comp(test, lab, drop)
    print(f"  {name:<22} IC={ic:+.4f}  前5名={c*100:+7.1f}%  基準={b*100:+6.1f}%  超額={(c-b)*100:+7.1f}%")

tops = []
for date, g in test.groupby(level="Date"):
    g = g.dropna(subset=["future_3d"])
    if len(g) >= d.TOP_N * 2: tops.append(g.sort_values("predicted", ascending=False).head(d.TOP_N))
top = pd.concat(tops); lu = top[top.r1 >= LIMIT]
print(f"\n前5名選股 {len(top)} 筆，其中訊號日漲停 {len(lu)} 筆 = {len(lu)/len(top):.1%}"
      f"（全體股票-日漲停比例僅 {(test.r1>=LIMIT).mean():.2%}）")
print(f"  這些漲停股隔天又漲>=9.5%(續鎖、隔天也買不到)：{(lu.r1_next>=LIMIT).mean():.1%}")
print("  延後1天進場的超額報酬(百分點)依起始offset：原版 " +
      " / ".join(f"{(lambda c,b,_:(c-b)*100)(*comp(test,'future_3d',False,o)):+.1f}" for o in (0,1,2)) + "｜延後1天 " +
      " / ".join(f"{(lambda c,b,_:(c-b)*100)(*comp(test,'lag1',False,o)):+.1f}" for o in (0,1,2)))

# ── 第二部分：用延後1天標籤重新訓練（兩個標籤都有值才納入，切分略有不同）──────────
clean = panel.dropna(subset=d.ALL_FEATURES + ["future_3d", "lag1"])
dates = clean.index.get_level_values("Date").unique().sort_values()
sp = int(len(dates) * (1 - d.TEST_SIZE))
tr = clean[clean.index.get_level_values("Date").isin(dates[:sp])]
te = clean[clean.index.get_level_values("Date").isin(dates[sp:])].copy()
def fit(target):
    m = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=d.RANDOM_STATE, n_jobs=-1)
    return m.fit(tr[d.ALL_FEATURES], tr[target])
m0, m1 = fit("future_3d"), fit("lag1")
te["p0"] = m0.predict(te[d.ALL_FEATURES]); te["p1"] = m1.predict(te[d.ALL_FEATURES])
print(f"\n【重新訓練檢查】訓練 {dates[0].date()}~{dates[sp-1].date()}｜測試 {dates[sp].date()}~{dates[-1].date()}")
for name, lab, p in (("原模型 + 原標籤評估", "future_3d", "p0"), ("原模型 + 延後1天標籤評估", "lag1", "p0"),
                     ("新模型(延後1天標籤訓練) + 同標籤評估", "lag1", "p1")):
    res = [comp(te, lab, False, o, p) for o in (0, 1, 2)]
    ex = [(c-b)*100 for c, b, _ in res]
    print(f"  {name:<34} IC={res[0][2]:+.4f}  超額 offset0/1/2 = " + " / ".join(f"{e:+.1f}" for e in ex) + f"  平均{np.mean(ex):+.1f}")
imp = lambda m: ", ".join(f"{k} {v:.1%}" for k, v in pd.Series(m.feature_importances_, index=d.ALL_FEATURES).sort_values(ascending=False).head(4).items())
print("  特徵重要性 原模型:", imp(m0)); print("  特徵重要性 新模型:", imp(m1))
