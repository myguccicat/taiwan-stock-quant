"""day36：把 day30~33 的標籤改成「隔天開盤進場」後重跑（接續 PROJECT_LOG 4.16 / 4.16b）

背景：day28~33 的標籤 future_3d = 訊號日收盤 → t+3收盤，但訊號在收盤後才產生，
可執行的最早進場是隔天開盤。本腳本不改動 day28~33 的任何檔案：先把
day28_sector_ranking.build_panel 換成「標籤改為 t+1開盤買 → t+4收盤賣」的版本，再依序執行
day30 / day31 / day32 / day33（它們都是 `from day28_sector_ranking import build_panel`，
所以會自動吃到新標籤，訓練與評估都用同一個可執行標籤）。

用法（在 stock 資料夾，django310 環境；只讀 market_data_cache.pkl 與 ohlc_cache.pkl，不連網）：
  python day36_open_entry_rerun.py
輸出圖檔/CSV 都加 _openentry 後綴，不會覆蓋原本的 day30/31 結果。
註：未計手續費/滑價；開盤價一律視為買得到（包含隔天開盤即漲停的樣本），所以是理想化版本。
曾試過「把開盤漲停的樣本從標籤剔除」的版本，但那會讓模型在排名前就知道隔天不會開漲停（偷看未來），
結果偏高而不可信，已移除；開盤漲停跳過的估計請看 day35 的 E2。
"""
import sys, pickle, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
SUFFIX = "_openentry"

import day28_sector_ranking as d

_orig_build_panel = d.build_panel
_ohlc = pickle.load(open(HERE / "ohlc_cache.pkl", "rb"))
print(f"OHLC 快取：下載於 {_ohlc['downloaded_at']}｜標籤＝t+1開盤買→t+4收盤賣"
      "｜開盤漲停樣本：保留(理想化)")


def build_panel_open_entry(prices, volumes):
    panel = _orig_build_panel(prices, volumes)
    op = _ohlc["open"].reindex(index=prices.index, columns=prices.columns)
    lab = prices.shift(-4) / op.shift(-1) - 1
    s = lab.stack(); s.index.names = ["Date", "Ticker"]
    old = panel["future_3d"]
    panel["future_3d"] = s.reindex(panel.index).values
    print(f"  標籤已替換：有效筆數 原 {old.notna().sum()} → 新 {panel['future_3d'].notna().sum()}")
    return panel


d.build_panel = build_panel_open_entry        # 先替換，再 import day30~33

import day30_walkforward as d30, day31_naive_vs_model as d31
import day32_window5_diagnostic as d32, day33_offset_sensitivity as d33


def run(mod, name, args):
    print("\n" + "#" * 70 + f"\n# {name}（隔天開盤進場標籤）\n" + "#" * 70)
    sys.argv = [name] + args
    mod.main()


run(d30, "day30_walkforward", ["--output", str(HERE / f"day30_walkforward{SUFFIX}.png"),
                               "--csv-output", str(HERE / f"walkforward_windows{SUFFIX}.csv")])
run(d31, "day31_naive_vs_model", ["--output", str(HERE / f"day31_naive_vs_model{SUFFIX}.png"),
                                  "--csv-output", str(HERE / f"day31_walkforward_comparison{SUFFIX}.csv")])
run(d32, "day32_window5_diagnostic", ["--window-index", "6"])
run(d33, "day33_offset_sensitivity", ["--window-index", "1"])
