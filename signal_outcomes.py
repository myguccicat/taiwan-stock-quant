"""signal_outcomes.py — 對照 signal_log.csv 與真實的隔天開盤價（觀察模式的驗證腳本）

做法：對 signal_log.csv 裡每個訊號日 t（資料日期），用 yfinance 的還原價 OHLC 算
  隔天開盤進場：ret_open  = 收盤(t+4) / 開盤(t+1) - 1   ← 與 day35/day36 同一定義
  舊假設（對照）：ret_close = 收盤(t+3) / 收盤(t) - 1
  開盤跳空：gap1 = 開盤(t+1) / 收盤(t) - 1；gap1 >= 9.5% 視為開盤即漲停（買不到）
基準＝同一天、同一標籤下 watchlist 全部股票的平均。

用法：python signal_outcomes.py
  需要網路（yfinance）。資料還沒走完 t+4 的訊號日會被跳過，累積幾週再看才有意義。
輸出：印出摘要，並寫 signal_outcomes.csv（逐筆結果）。
註：未計手續費/滑價；前5名＝signal_log 裡 rank<=5。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
LOG = HERE / "signal_log.csv"
OUT = HERE / "signal_outcomes.csv"
LIMIT_UP = 0.095
TOP_N = 5


def load_ohlc(symbol_to_name, start):
    import yfinance as yf
    raw = yf.download(list(symbol_to_name), start=start, progress=False, auto_adjust=True)
    out = {}
    for f in ("Open", "Close"):
        df = raw.xs(f, axis=1, level=0).rename(columns=symbol_to_name)
        out[f.lower()] = df
    return out


def evaluate(log, op, cl):
    """回傳逐筆結果 DataFrame 與 每個訊號日的基準"""
    idx = cl.index
    rows, bench = [], {}
    for dd, g in log.groupby("data_date"):
        t = pd.Timestamp(dd)
        if t not in idx:
            continue
        i = idx.get_loc(t)
        if i + 4 >= len(idx):          # 資料還沒走完 t+4
            continue
        o1, c0, c3, c4 = op.iloc[i + 1], cl.iloc[i], cl.iloc[i + 3], cl.iloc[i + 4]
        ret_open = c4 / o1 - 1
        gap1 = o1 / c0 - 1
        bench[dd] = {"bench_open": ret_open.mean(), "bench_close": (c3 / c0 - 1).mean(),
                     "n_universe": int(ret_open.notna().sum())}
        for _, r in g.iterrows():
            s = r["stock"]
            if s not in ret_open.index or pd.isna(ret_open[s]):
                continue
            rows.append({"data_date": dd, "entry_date": idx[i + 1].date().isoformat(), "rank": int(r["rank"]),
                         "stock": s, "signal_limit_up": bool(r["limit_up"]), "gap1": gap1[s],
                         "open_limit_up": bool(gap1[s] >= LIMIT_UP),
                         "ret_open": ret_open[s], "ret_close": c3[s] / c0[s] - 1})
    return pd.DataFrame(rows), pd.DataFrame(bench).T


def summarize(res, bench):
    top = res[res["rank"] <= TOP_N]
    if top.empty:
        print("還沒有走完 t+4 的訊號日，累積幾天後再跑。")
        return
    dates = sorted(top["data_date"].unique())
    print(f"已評估訊號日：{len(dates)} 天（{dates[0]} ~ {dates[-1]}），前{TOP_N}名共 {len(top)} 筆")
    print(f"  前{TOP_N}名中：訊號日收漲停 {top.signal_limit_up.mean():.1%}｜隔天開盤即漲停 {top.open_limit_up.mean():.1%}")

    def per_day(sub, col="ret_open"):
        return sub.groupby("data_date")[col].mean()

    scen = {
        "A 前5名全買（隔天開盤進場，理想化）": top,
        "B 跳過『訊號日收漲停』者": top[~top.signal_limit_up],
        "C 再跳過『隔天開盤即漲停』者（最貼近實際）": top[~top.signal_limit_up & ~top.open_limit_up],
    }
    b = bench["bench_open"]
    print(f"\n{'情境':<40}{'筆數':>5}{'平均報酬':>10}{'平均基準':>10}{'平均超額':>10}{'超額為正天數':>12}")
    for name, sub in scen.items():
        d = per_day(sub)
        ex = d - b.reindex(d.index)
        print(f"{name:<40}{len(sub):>5}{d.mean():>+10.2%}{b.reindex(d.index).mean():>+10.2%}"
              f"{ex.mean():>+10.2%}{(ex > 0).sum():>8}/{len(ex)}")
    d_old = per_day(top, "ret_close")
    print(f"\n[對照] 舊假設（訊號日收盤進場）前{TOP_N}名平均 {d_old.mean():+.2%}，基準 {bench['bench_close'].reindex(d_old.index).mean():+.2%}"
          f"（含收漲停買不到的股票，僅供對照）")
    if len(dates) < 20:
        print("\n⚠ 樣本天數不足20天，數字雜訊很大，只能看趨勢，不能當結論（4.17節的回測也是6個視窗、單一市場區間）。")


def main():
    if not LOG.exists():
        print("找不到 signal_log.csv：請先讓 daily_run.py 跑幾天。")
        sys.exit(0)
    log = pd.read_csv(LOG, encoding="utf-8-sig")
    if "partial_bar" in log.columns:
        n_part = log.loc[log["partial_bar"].astype(str).str.lower() == "true", "data_date"].nunique()
        if n_part:
            print(f"略過 {n_part} 個「盤中執行」的訊號日（資料日期那根K線還沒收盤，不是收盤價）。")
        log = log[log["partial_bar"].astype(str).str.lower() != "true"]
    from watchlist import ALL_STOCKS
    start = (pd.Timestamp(log["data_date"].min()) - pd.Timedelta(days=5)).date().isoformat()
    print(f"下載 {len(ALL_STOCKS)} 檔 OHLC（自 {start}）...")
    data = load_ohlc(ALL_STOCKS, start)
    res, bench = evaluate(log, data["open"], data["close"])
    if not res.empty:
        res.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"💾 逐筆結果已存檔：{OUT}\n")
    summarize(res, bench)


if __name__ == "__main__":
    main()
