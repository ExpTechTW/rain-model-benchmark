# 評測資料集說明 (`data/README.md`)

本目錄提供開箱即用的台灣 0–60 分鐘降雨預報公開基準資料集（Git 內建總容量約 **4.8 MB**），所有氣象觀測數值皆衍生自 **交通部中央氣象署（CWA）開放資料**（依《政府資料開放授權條款－第 1 版》）與公開地形高程資料，**不含任何需會員申請或受限再散佈的第三方資料庫檔案**。

---

## 檔案總覽

### A. 倉庫內建公開檔案（`git clone` 立即取得）

| 檔案 | 大小 | 涵蓋事件 | 用途 | 推論時可讀取？ |
| :--- | ---: | :--- | :--- | :---: |
| `stations.json` | ~338 KB | 全三季 | 1,308 座雨量站固定索引、名稱、縣市鄉鎮、經緯度、海拔、雷達網格座標與 5-Fold 留己分折 | **可以** |
| `manifest.json` | ~10 KB | 全三季＋1m | 確切發報時間戳（UTC+8 & Epoch）、發報延遲規範與全部檔案 SHA256 校驗碼 | **可以** |
| `inputs_public_cwa_3season.npz` | ~3.7 MB | 全三季 | **嚴格因果** 過去 60 分鐘 10m 複合雷達（`384×256`）與過去 60 分鐘雨量站觀測 | **可以**（須排除目標站自身雨量） |
| `terrain_taiwan_dem.npz` | ~137 KB | 全三季 | 台灣區域純地形海拔（`elev_m`, 公尺）與陸地遮罩（`land_mask`, `384×256`，與雷達網格完全對齊） | **可以** |
| `inputs_dec20_surface_weather.npz` | ~55 KB | `Dec20_Winter` | **嚴格因果** CWA 地面自動氣象站逐時觀測（`2026-12-20 07:00–13:00 CST`，873 站：溫度、濕度、氣壓、風向、風速） | **可以** |
| `gt_full_island_3season.npz` | ~578 KB | 全三季 | 地面實測真值（`obs6`, `obs1`, `prev10`）、對流類型遮罩、CWA 1h QPF 與公開持續法基線 | **僅限評測腳本讀取！** |
| `gt_1min_dec20_6st.npz` | ~9 KB | `Dec20_Winter` (1m) | 1 分鐘高頻評測（6 測站 726 滑動視窗）之地面雨量站階梯實測與 2m 連續雷達真值 | **僅限評測腳本讀取！** |

### B. 選配大型公開資料包（GitHub Release `v1.0.0`，避免膨脹 Git 歷史）

| 檔案 | 大小 | 涵蓋事件 | 內容與取得方式 |
| :--- | ---: | :--- | :--- |
| `dec20_cwa_2m_radar_open.tar` | ~170 MB | `Dec20_Winter`（全島＋1m 軌） | **嚴格因果** `2026-12-20 09:00–13:48 CST` CWA 公開 2 分鐘高頻單站雷達原圖 PNG（樹林 `RCSL` 142 幀、南屯 `RCNT` 143 幀、林園 `RCLY` 146 幀，100% 政府開放資料）。執行 `python scripts/fetch_dec20_2m_radar.py` 即可自動下載並校驗 SHA256。 |

> **嚴禁在模型推論或參數調整階段讀取 `gt_*.npz`！**

---

## 各事件公開多源涵蓋差異（透明說明）

- **`Dec20_Winter`（2026-12-20）**：**100% 全公開多源齊全**。10m 複合雷達、10m 雨量站、地形 DEM、873 站地面自動氣象站逐時觀測、CWA 2m 單站雷達原圖（Release 檔）與 CWA 官方 1h QPF 全數來自 CWA 政府開放資料，零受限來源，任何開發者都能取得完全相同的公開多源條件進行頭對頭對決（含 1 分鐘高頻軌）。
- **`Jul27_Thunderstorm`（2026-07-27）與 `Aug09_Monsoon`（2026-08-09）**：這兩天屬較早期夏季歷史個案，CWA Open Data 網站本身不保留長期歷史檔案。本倉庫內建 100% 無授權疑慮的 **10m 複合雷達、10m 地面雨量站與地形 DEM**；若開發者希望於這兩天額外接入歷史逐時地面氣象站、三維雷達反演網格或歷史 2 分鐘單站雷達圖，因涉及外部氣象研究資料庫之使用授權條款，**本倉庫不提供原始檔再散佈**，請依 `data/manifest.json` 內確切時間戳自行向原資料管理單位申請取得，並同樣嚴格遵守發報延遲規範。

---

## `inputs_public_cwa_3season.npz` 欄位詳解

### 座標與測站靜態欄位

- `grid_lon0 = 119.45`（°E）、`grid_lat0 = 21.20`（°N）、`grid_cell_deg = 0.0125`（°）
- 雷達與地形 DEM 網格解析度同為 `H = 384`（由南向北 `21.20°N .. 25.9875°N`）× `W = 256`（由西向東 `119.45°E .. 122.6375°E`）：
  $$\text{lon}(x) = 119.45 + 0.0125 \cdot x, \qquad \text{lat}(y) = 21.20 + 0.0125 \cdot y$$
- `station_grid_x` / `station_grid_y`：`(1308,)` `int32`，各測站對應於 `384×256` 網格之像素索引。
- `station_lat` / `station_lon` / `station_alt_m`：`(1308,)` `float32`。
- `station_lso_fold5`：`(1308,)` `int32`（`0..4`），標準化 5-Fold 空間留己驗證（Leave-Self-Out）分折編號。

### 各事件因果動態欄位（`<Regime>` ∈ `{Dec20_Winter, Jul27_Thunderstorm, Aug09_Monsoon}`）

- `<Regime>__ts_wall`：`(A,)` `int64`，發報當下時間（Unix Epoch 秒）。
- `<Regime>__ts_tq`：`(A,)` `int64`，發報當下可取得之最新 10m 雷達觀測時間（恆等於 `ts_wall - 600`）。
- `<Regime>__eval_start` / `<Regime>__eval_stop`：正式評測起訖索引（前 3 筆為暖機用）。
- `<Regime>__radar_u8`：`(U, 384, 256)` `uint8`，去重後的過去雷達影格；還原 dBZ 方式為 `radar_u8.astype(np.float32) / 3.0`。
- `<Regime>__radar_idx`：`(A, 6)` `int16`，每個發報時間對應的 6 張嚴格因果雷達影格索引，依序為 `[t_q-50m, t_q-40m, t_q-30m, t_q-20m, t_q-10m, t_q]`。
- `<Regime>__gpast_mmhr`：`(A, 6, 1308)` `float16`，嚴格 $\le t_q$ 的過去 6 個 10 分鐘地面雨量站降雨率（單位 `mm/hr`，缺失值為 `NaN`）。**使用此欄位作為輸入時，必須依照 `station_lso_fold5` 遮罩目標測站自身雨量！**

---

## `terrain_taiwan_dem.npz` 與 `inputs_dec20_surface_weather.npz` 欄位

- `terrain_taiwan_dem.npz`：`elev_m` `(384, 256) int16`（海拔公尺）、`land_mask` `(384, 256) bool`、`grid_lon0`、`grid_lat0`、`grid_cell_deg`。
- `inputs_dec20_surface_weather.npz`：`ts_epoch` `(7,) int64`（`2026-12-20 07:00..13:00 CST`）、`station_ids` `(873,)`、`station_lat/lon/alt_m` `(873,)`、`temp_c`（°C）、`rh_pct`（%）、`pres_hpa`（hPa）、`wind_dir_deg`（°）、`wind_spd_ms`（m/s），皆為 `(7, 873) float32`（缺失為 `NaN`）。推論於時間 $t_{\text{wall}}$ 時僅可使用 `ts_epoch <= t_wall - 300` 的列。
