# 評測資料集說明 (`data/README.md`)

本目錄提供開箱即用的台灣 0–60 分鐘降雨預報公開基準資料集（總容量約 **4.6 MB**），所有氣象觀測數值皆衍生自 **交通部中央氣象署（CWA）開放資料**（依《政府資料開放授權條款－第 1 版》）。

---

## 檔案總覽

| 檔案 | 大小 | 用途 | 推論時可讀取？ |
| :--- | ---: | :--- | :---: |
| `stations.json` | ~338 KB | 1,308 座測站固定順序、名稱、縣市鄉鎮、經緯度、海拔、雷達網格座標與 5-Fold 留己分折 | **可以** |
| `manifest.json` | ~9 KB | 三季與 1 分鐘軌道的確切發報時間戳（UTC+8 & Epoch）、發報延遲規範與 SHA256 校驗碼 | **可以** |
| `inputs_public_cwa_3season.npz` | ~3.7 MB | **嚴格因果** 公開輸入包：過去 60 分鐘 10m 複合雷達回波（`384×256`）與過去 60 分鐘雨量站觀測 | **可以**（須排除目標站自身雨量） |
| `gt_full_island_3season.npz` | ~578 KB | 全島三季地面實測真值（`obs6`, `obs1`, `prev10`）、對流類型遮罩、CWA 1h QPF 與參考基線 | **僅限評測腳本讀取！** |
| `gt_1min_dec20_6st.npz` | ~9 KB | 1 分鐘高頻評測（6 測站 726 滑動視窗）之地面雨量站階梯實測與 2m 連續雷達真值 | **僅限評測腳本讀取！** |

> **嚴禁在模型推論或參數調整階段讀取 `gt_*.npz`！**

---

## `inputs_public_cwa_3season.npz` 欄位詳解

### 座標與測站靜態欄位

- `grid_lon0 = 119.45`（°E）、`grid_lat0 = 21.20`（°N）、`grid_cell_deg = 0.0125`（°）
- 雷達影格解析度為 `H = 384`（緯度方向，由南向北 `21.20°N .. 25.9875°N`）× `W = 256`（經度方向，由西向東 `119.45°E .. 122.6375°E`）。
- 任意網格點 `(y, x)` 之經緯度為：
  $$\text{lon}(x) = 119.45 + 0.0125 \cdot x, \qquad \text{lat}(y) = 21.20 + 0.0125 \cdot y$$
- `station_grid_x` / `station_grid_y`：`(1308,)` `int32`，各測站對應於 `384×256` 雷達網格之像素索引。
- `station_lat` / `station_lon` / `station_alt_m`：`(1308,)` `float32`。
- `station_lso_fold5`：`(1308,)` `int32`（取值 `0..4`），標準化 5-Fold 空間留己驗證（Leave-Self-Out）分折編號。

### 各事件因果動態欄位（`<Regime>` ∈ `{Dec20_Winter, Jul27_Thunderstorm, Aug09_Monsoon}`）

- `<Regime>__ts_wall`：`(A,)` `int64`，發報當下時間（Unix Epoch 秒）。
- `<Regime>__ts_tq`：`(A,)` `int64`，發報當下可取得之最新 10m 雷達觀測時間（恆等於 `ts_wall - 600`）。
- `<Regime>__eval_start` / `<Regime>__eval_stop`：正式評測起訖索引（前 3 筆為暖機用）。
- `<Regime>__radar_u8`：`(U, 384, 256)` `uint8`，去重後的過去雷達影格；還原 dBZ 方式為 `radar_u8.astype(np.float32) / 3.0`。
- `<Regime>__radar_idx`：`(A, 6)` `int16`，每個發報時間對應的 6 張嚴格因果雷達影格索引，依序為 `[t_q-50m, t_q-40m, t_q-30m, t_q-20m, t_q-10m, t_q]`。
- `<Regime>__gpast_mmhr`：`(A, 6, 1308)` `float16`，嚴格 $\le t_q$ 的過去 6 個 10 分鐘地面雨量站降雨率（單位 `mm/hr`，缺失值為 `NaN`）。**使用此欄位作為輸入時，必須依照 `station_lso_fold5` 遮罩目標測站自身雨量！**

---

## 若模型需接入額外多源公開觀測

若您的模型需要額外接入 CWA 2 分鐘單站雷達、衛星、三維雷達、地面自動氣象站或數值模式資料，請依據 `data/manifest.json` 內列出的確切 `ts_wall_all_iso` 時間戳自行對接公開觀測檔案，並嚴格遵守 `operational_latency_rules_sec` 中的因果截止延遲規範，同時於公布成績時透明揭露所使用之額外資料源。
