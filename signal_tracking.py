"""signal_tracking.py — daily_run 的「觀察模式」輔助函式（2026-12-06）

背景（PROJECT_LOG 4.16~4.17）：回測在「可執行的進場（隔天開盤）」下看不到選股優勢，
且前5名約三分之二是訊號日收漲停、收盤買不到。因此 daily_run 目前只做「觀察與記錄」：
  1. 報告開頭加警語，標題改為「觀察用，非買進建議」
  2. 訊號日收漲停(r1>=9.5%)的股票標示「不可買」
  3. 每天把前10名寫進 signal_log.csv，之後用 signal_outcomes.py 對照真實的隔天開盤價與後續報酬
本模組只負責格式與記錄，不改動模型與選股邏輯。
"""
from datetime import datetime, time as dtime
from pathlib import Path
import pandas as pd

LIMIT_UP = 0.095   # 訊號日漲幅>=9.5% 視為收漲停（台股漲跌幅10%）

OBSERVE_BANNER = [
    "",
    "  ⚠ 觀察模式：回測顯示在可執行進場（隔天開盤）下，",
    "     模型看不到可靠的選股優勢（見 PROJECT_LOG 4.16~4.17）。",
    "     以下排名僅供記錄與觀察，不是買進建議。",
    "     標 ⛔ 者＝訊號日收漲停，不易買進（收盤鎖死，隔天也常開盤即漲停）。",
]


def is_partial_bar(data_date, now=None) -> bool:
    """資料日期＝今天、平日、且還沒到13:35收盤 → 最新一根K線是盤中價，不是收盤價。
    排程正常是每天08:10跑（資料日期＝上一個交易日的完整收盤）；若電腦晚開機才補跑就會落在這個區間。"""
    now = now or datetime.now()
    return bool(pd.Timestamp(data_date).date() == now.date() and now.weekday() < 5 and now.time() < dtime(13, 35))


def intraday_warning_lines(data_date, now=None):
    """盤中執行時，報告開頭要加的警語；否則回傳空清單。"""
    if not is_partial_bar(data_date, now):
        return []
    now = now or datetime.now()
    return [
        "",
        f"  ⚠ 盤中執行（{now:%H:%M}）：資料日期 {pd.Timestamp(data_date).date()} 的價格是盤中價，不是收盤價，",
        "     與回測使用的收盤價不同，分數與排名僅供參考。（排程正常為每天08:10，使用上一交易日收盤資料）",
    ]


def is_limit_up(r1) -> bool:
    return pd.notna(r1) and float(r1) >= LIMIT_UP


def format_rank_lines(df, today_chg, sector_map, flag_limit=True):
    """把排名表轉成報告文字行。df 需有 stock、score、r1 欄。"""
    lines = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        name = row["stock"]
        sector = sector_map.get(name, "其他")
        chg = today_chg.get(name, float("nan"))
        chg_str = f"今日 {chg:+.2f}%" if not pd.isna(chg) else ""
        flag = "  ⛔訊號日收漲停,不易買進" if flag_limit and is_limit_up(row.get("r1")) else ""
        lines.append(f"  {i}. {name:<12} [{sector}]  分數:{row['score']:+.5f}  {chg_str}{flag}")
    return lines


def append_signal_log(path, data_date, ranking, prices, mkt_ok, sector_map, run_date, top_n=10, now=None):
    """把前 top_n 名寫進 signal_log.csv；同一個資料日期重複執行會覆蓋舊紀錄。

    欄位：data_date(訊號日)、run_date(執行日)、rank、stock、sector、score、close(訊號日收盤)、
          r1(訊號日漲幅)、limit_up(是否收漲停)、mkt_ok(大盤過濾是否通過)、
          run_time(實際執行時間)、partial_bar(執行時資料日期的那根K線是否還沒收盤)
    partial_bar：排程本來是每天08:10開盤前跑（資料日期＝上一個交易日完整收盤）。若在交易時段
    （資料日期＝當天且執行時間早於13:35）才執行，yfinance 最新一根是盤中價，標 True，
    signal_outcomes.py 會排除這些列，避免把盤中價當成收盤價。
    """
    now = now or datetime.now()
    partial = is_partial_bar(data_date, now)
    path = Path(path)
    data_date = pd.Timestamp(data_date).normalize()
    rows = []
    for rank, (_, r) in enumerate(ranking.head(top_n).iterrows(), 1):
        name = r["stock"]
        try:
            close = float(prices.loc[data_date, name])
        except Exception:
            close = float("nan")
        rows.append({
            "data_date": data_date.date().isoformat(), "run_date": pd.Timestamp(run_date).date().isoformat(),
            "rank": rank, "stock": name, "sector": sector_map.get(name, "其他"),
            "score": round(float(r["score"]), 6), "close": close,
            "r1": round(float(r["r1"]), 6) if pd.notna(r.get("r1")) else float("nan"),
            "limit_up": bool(is_limit_up(r.get("r1"))), "mkt_ok": bool(mkt_ok),
            "run_time": now.strftime("%Y-%m-%d %H:%M"), "partial_bar": partial,
        })
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        old = old[old["data_date"] != data_date.date().isoformat()]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return len(rows)
