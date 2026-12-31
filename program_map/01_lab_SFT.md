# 01 實驗室 SFT 程式的細部結構：`SFT_WM_nochange_EN.py`

2026-12-25。行號對的是工作目錄裡現在的檔案。沒有標記的句子是直接從程式讀到的；標「（推論）」的是從程式推出來的；標「（這次量的）」的是這次用 `python3` 讀檔算出來的數字。隔壁 repo 的檔案寫成 `adaptiveSFT/adaptivesft/…`。

## 總覽

- 這支程式是實驗室版的 SFT 實驗（SFT：用反應時間看兩個特徵是怎麼一起被處理的方法）。受試者記兩個顏色和兩個語音，再回答「這個顏色和這個聲音是不是剛才都出現過」，按 `y` 或 `n`（`SFT_WM_nochange_EN.py:312-315`）。
- 檔案是手寫的一支腳本，由上往下執行，沒有 `main()`：設定常數（`SFT_WM_nochange_EN.py:37-55`）→ 匯入（`SFT_WM_nochange_EN.py:59-66`）→ 真人用的畫面函式（`SFT_WM_nochange_EN.py:70-174`）或機器人用的同名替身（`SFT_WM_nochange_EN.py:176-208`）→ 共用小函式（`SFT_WM_nochange_EN.py:213-244`）→ 校準（`SFT_WM_nochange_EN.py:248-369`）→ 主作業（`SFT_WM_nochange_EN.py:373-444`）→ 最後一段把整場依序叫出來（`SFT_WM_nochange_EN.py:448-474`）。
- 一場的順序：顏色校準 → 聲音校準 → 存校準結果 → 主作業說明 → 練習 2 組（有回饋）→ 6 個區塊、每區塊 14 組、每組 16 個探測（沒有回饋）→ 結束頁 → 存檔關視窗（`SFT_WM_nochange_EN.py:449-474`、`SFT_WM_nochange_EN.py:43-46`）。
- 每段校準：10 題暖身（有回饋）→ 48 題正式（沒有回饋，題數是照現在的常數算出來的，見 1.8）→ 用反應時間和對錯做一次擬合（擬合：找出最能解釋資料的曲線參數）→ 得到這個人的 L（難）和 H（易）兩個水準（`SFT_WM_nochange_EN.py:299-369`）。
- 層級、顏色換算、聲音的 d′ 表、擬合函式都在 `adaptive_vawm_EN.py`（`SFT_WM_nochange_EN.py:59-62`）；每個聲音加噪音的工作在 `sft_noise.py`（`SFT_WM_nochange_EN.py:63`、`SFT_WM_nochange_EN.py:91`）；擬合本身在隔壁 repo 的 `adaptivesft` 套件（`adaptive_vawm_EN.py:358-360`）。
- 加 `--robot` 時不開視窗、不放聲音，作答由程式模擬（`SFT_WM_nochange_EN.py:31`、`SFT_WM_nochange_EN.py:176-208`）；再加 `--quick` 會縮短擬合和主作業（`SFT_WM_nochange_EN.py:53-55`）。
- 輸出都在 `data/`：校準逐題檔、校準結果 json、主作業逐探測檔、PsychoPy 的標準檔（`SFT_WM_nochange_EN.py:10-14`）。

---

## 1. `SFT_WM_nochange_EN.py`

### 1.1 檔頭與啟動（第 1–32 行）

- 檔頭說明列出三種執行方式和四類輸出檔（`SFT_WM_nochange_EN.py:3-15`）。
- 把標準輸出和錯誤輸出改成 UTF-8；改不了就略過（`SFT_WM_nochange_EN.py:24-28`）。
- 把工作目錄換到這支檔案所在的資料夾（`SFT_WM_nochange_EN.py:29`）。之後的 `data/…`、`stimuli/…` 都是相對這個資料夾的路徑（推論）。
- 兩個開關，看命令列有沒有這個字：
  - `ROBOT`：有 `--robot`（`SFT_WM_nochange_EN.py:31`）。
  - `QUICK`：有 `--quick`（`SFT_WM_nochange_EN.py:32`）。

### 1.2 設定常數（第 37–55 行）

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `N_PER_LEVEL` | 5 | 校準時每個層級出幾題「不一樣」的題 | `SFT_WM_nochange_EN.py:37` |
| `P_MATCH` | 1/4 | 校準時「完全一樣」的題佔的比例 | `SFT_WM_nochange_EN.py:38` |
| `N_WARMUP` | 10 | 每段校準前的暖身題數 | `SFT_WM_nochange_EN.py:39` |
| `N_FILLER` | 8 | 填充題數（另一個維度被換掉的題，不進擬合） | `SFT_WM_nochange_EN.py:40` |
| `FIT_KW` | `tune=1000, draws=1000, chains=4, nuts_sampler="nutpie", target_accept=0.95` | 擬合取樣的設定 | `SFT_WM_nochange_EN.py:41` |
| `RT_MIN`, `RT_MAX` | 0.15, 3.0 | 進擬合的反應時間範圍（秒） | `SFT_WM_nochange_EN.py:42` |
| `N_BLOCKS` | 6 | 主作業的區塊數 | `SFT_WM_nochange_EN.py:43` |
| `SETS_PER_BLOCK` | 14 | 每區塊幾組 | `SFT_WM_nochange_EN.py:44` |
| `PROBES_PER_SET` | 16 | 每組幾個探測（探測：學習之後拿來問的那一個顏色＋聲音） | `SFT_WM_nochange_EN.py:45` |
| `N_PRACTICE_SETS` | 2 | 練習幾組 | `SFT_WM_nochange_EN.py:46` |
| `RESP_WINDOW` | 3.0 | 從探測出現算起，最多等幾秒 | `SFT_WM_nochange_EN.py:47` |
| `OTHER_TARGETS_CHANGE` | `False` | 校準時另一個維度的兩個目標要不要每題換 | `SFT_WM_nochange_EN.py:48` |
| `PROV_DE_H`, `PROV_DE_L` | 30.0, 6.0 | 聲音校準時，顏色暫用的 H / L 距離 | `SFT_WM_nochange_EN.py:49` |
| `PROV_DPRIME_H`, `PROV_DPRIME_L` | 4.3, 1.0 | 顏色校準時，聲音暫用的 H / L（單位 d′） | `SFT_WM_nochange_EN.py:50` |
| `SND_SNR_DB` | 0.0 | 整場每個聲音都加噪音，訊噪比（SNR，語音比噪音大幾分貝）固定這個值；`None` 表示不加 | `SFT_WM_nochange_EN.py:51` |

- `QUICK` 為真時改掉四個值：`FIT_KW` 換成 `tune=300, draws=300, chains=2, nuts_sampler="nutpie"`（`SFT_WM_nochange_EN.py:54`）；`N_BLOCKS, SETS_PER_BLOCK, N_PRACTICE_SETS = 1, 3, 1`（`SFT_WM_nochange_EN.py:55`）。
- 這個 `if QUICK` 沒有包在 `ROBOT` 裡面（`SFT_WM_nochange_EN.py:53`），所以只加 `--quick`、不加 `--robot` 也會縮短（推論）。
- 層級和校準規則的常數不在這裡，註解寫明它們在 `adaptive_vawm_EN.py`（`SFT_WM_nochange_EN.py:36`）。

### 1.3 匯入與共用物件（第 59–66 行）

- 從 `adaptive_vawm_EN` 匯入 17 個名字：`CALIB_BIAS`、`CALIB_LINK`、`CALIB_PLATEAU`、`LEVELS_AUDIO`、`LEVELS_COLOUR`、`TALKERS`、`audio_x`、`delta_e`、`find_colour_at`、`fit_points`、`foil_for`、`lab_to_hex`、`load_dprime`、`load_full_package`、`random_target`、`sound_file`、`to_model_units`（`SFT_WM_nochange_EN.py:59-62`）。
- 這份清單裡沒有 `score`、`make_result`、`save_calibration`、`read_calibration`、`write_blocks`（`SFT_WM_nochange_EN.py:59-62`）。這五個函式仍在第 2 節說明，但這支程式沒有呼叫它們。
- 匯入 `sft_noise`（`SFT_WM_nochange_EN.py:63`）。
- `DPRIME = load_dprime()`：聲音的 d′ 表（d′：兩個子音有多容易分辨，越大越好分）（`SFT_WM_nochange_EN.py:64`）。
- `CONSONANTS = sorted(DPRIME)`：表裡的子音名單，排序過（`SFT_WM_nochange_EN.py:65`）。
- `rng = np.random.default_rng()`：整場共用的亂數產生器，沒有給種子（`SFT_WM_nochange_EN.py:66`）。

### 1.4 真人路徑：開場物件與畫面函式（第 70–174 行，`if not ROBOT:`）

#### 開場（第 71–101 行）

依序做：

1. 匯入 PsychoPy 的 `core, event, gui, sound, visual` 和 `keyboard`（`SFT_WM_nochange_EN.py:71-72`）。
2. 選音訊輸出裝置：`AUDIO = setup_from_argv(sys.argv)`（`SFT_WM_nochange_EN.py:78-79`）。這個函式在 `audio_pick.py:261`，讀命令列後交給 `select_output_device`（`audio_pick.py:272`）。
3. 受試者對話框，欄位 `participant`（空白）和 `session`（`"001"`）；按取消就結束程式（`SFT_WM_nochange_EN.py:81-83`）。
4. `SUBJ = exp["participant"]`，之後所有檔名都用它（`SFT_WM_nochange_EN.py:84`）。
5. 把裝置名稱放進 `exp["audio_device"]`，會跟著每一列資料存下去（`SFT_WM_nochange_EN.py:85`）。
6. 建 PsychoPy 的資料記錄器 `thisExp`：檔名 `data/{SUBJ}_SFT_WM_{日期}`，同時存 pickle 和寬表文字檔（`SFT_WM_nochange_EN.py:87-89`）。
7. 開 log 檔，檔名同上加 `.log`，等級 `EXP`（`SFT_WM_nochange_EN.py:90`）。
8. 噪音混合器 `MIX`：`SND_SNR_DB` 是 `None` 就是 `None`；否則是 `sft_noise.NoiseMixer(f"data/{SUBJ}_snr", SND_SNR_DB)`（`SFT_WM_nochange_EN.py:91`）。
9. 視窗 `win`：全螢幕、黑底、單位是像素（`SFT_WM_nochange_EN.py:92`）。
10. 畫面元件：
    - `fix`：白色 `+`，高 40（`SFT_WM_nochange_EN.py:93`）。
    - `msg`：白色文字，高 28，換行寬 1000，靠左對齊、水平置中錨點（`SFT_WM_nochange_EN.py:94-95`）。
    - `patch_l`、`patch_r`、`patch_c`：三個 100 × 100 的方塊，位置 (-200, 0)、(200, 0)、(0, 0)；顏色用十六進位色碼；外框設成黑色，和背景一樣所以看不到（`SFT_WM_nochange_EN.py:96-98`）。
11. `snd`：一個聲音物件，1 秒、立體聲、加淡入淡出窗（`hamming=True`）（`SFT_WM_nochange_EN.py:99`）。
12. `clock` 和綁在這個時鐘上的鍵盤 `kb`（`SFT_WM_nochange_EN.py:100-101`）。

#### `show(text)`（第 103–108 行）

- 收：一段文字。不回傳。
- 做：把文字放進 `msg`、畫、翻頁（`SFT_WM_nochange_EN.py:104-106`）；等 `space` 或 `escape`；按到 `escape` 就 `core.quit()`（`SFT_WM_nochange_EN.py:107-108`）。
- 沒有時間上限，一直等到按鍵（`SFT_WM_nochange_EN.py:107`）。

#### `present(draw, secs, play=None)`（第 110–122 行）

- 收：`draw`（每一幀要呼叫的畫圖函式，可以是 `None`）、`secs`（持續幾秒）、`play`（要播的聲音檔路徑，可省略）。不回傳。
- 步驟：
  1. 有 `play`：把聲音設成這個檔（1 秒、淡入淡出窗）並開始播（`SFT_WM_nochange_EN.py:111-113`）。
  2. 記下開始時刻 `t0`（`SFT_WM_nochange_EN.py:114`）。
  3. 迴圈，直到經過 `secs`：有 `draw` 就畫；翻頁；讀到 `escape` 就結束程式（`SFT_WM_nochange_EN.py:115-120`）。
  4. 有 `play`：停聲音（`SFT_WM_nochange_EN.py:121-122`）。
- `draw` 是 `None` 時每一幀只翻頁不畫，畫面是空的黑底（推論，依 `SFT_WM_nochange_EN.py:116-118`）。

#### `study(c1, c2, s1, s2)`（第 124–132 行）

- 收：兩個色碼、兩個聲音檔路徑。不回傳。
- 依序呈現（秒數是直接寫在程式裡的數字，沒有具名常數）：

| 順序 | 畫面 / 聲音 | 秒 | 行 |
|---|---|---|---|
| 1 | 凝視點 `fix` | 0.3 | `SFT_WM_nochange_EN.py:126` |
| 2 | 左方塊 `patch_l`，填 `c1` | 1.0 | `SFT_WM_nochange_EN.py:127-128` |
| 3 | 右方塊 `patch_r`，填 `c2`（左方塊不再畫） | 1.0 | `SFT_WM_nochange_EN.py:129-130` |
| 4 | 空畫面，播 `s1` | 1.0 | `SFT_WM_nochange_EN.py:131` |
| 5 | 空畫面，播 `s2` | 1.0 | `SFT_WM_nochange_EN.py:132` |

- 合計 4.3 秒（推論：五段相加）。

#### `resp_keys()`（第 134–137 行）

- 不收參數。回傳：從探測出現以來按過的 `y` / `n` 鍵，依反應時間由早到晚排。
- 做：同時問兩種事件，「還按著的」（`waitRelease=False`）和「已經放開的」（`waitRelease=True`），接在一起再依 `rt` 排序（`SFT_WM_nochange_EN.py:136-137`）。
- 為什麼兩種都問寫在說明文字裡：很快按一下的鍵在被讀到之前就放開了，只問一種會漏（`SFT_WM_nochange_EN.py:135`）。

#### `probe_trial(probe_col, probe_snd)`（第 139–160 行）

- 收：探測的色碼、探測的聲音檔路徑。回傳 `(鍵名, 反應時間)`；沒按就是 `(None, None)`（`SFT_WM_nochange_EN.py:160`）。
- 步驟：
  1. 凝視點 0.3 秒（`SFT_WM_nochange_EN.py:141`）。
  2. 中央方塊填上探測色（`SFT_WM_nochange_EN.py:142`）。
  3. 清掉鍵盤裡舊的事件，時鐘歸零（`SFT_WM_nochange_EN.py:143-144`）。
  4. 設定並開始播探測的聲音（`SFT_WM_nochange_EN.py:145-146`）。
  5. 第一個迴圈，時鐘小於 1.0 秒時：畫中央方塊、翻頁；`escape` 結束程式；還沒有鍵就讀一次鍵（`keys = keys or resp_keys()`，已經有鍵就不再覆蓋）（`SFT_WM_nochange_EN.py:147-153`）。也就是說，探測一定顯示滿 1 秒，就算中途已經按鍵（`SFT_WM_nochange_EN.py:140`）。
  6. 停聲音（`SFT_WM_nochange_EN.py:154`）。
  7. 第二個迴圈，還沒有鍵而且時鐘小於 `RESP_WINDOW` 時：只翻頁（空畫面）、讀鍵、`escape` 結束程式（`SFT_WM_nochange_EN.py:155-159`）。
  8. 有鍵：回傳最早那一個的名稱和 `rt`；沒有：回傳 `(None, None)`（`SFT_WM_nochange_EN.py:160`）。
- 反應時間的零點是第 3 步的 `clock.reset()`（`SFT_WM_nochange_EN.py:144`），因為鍵盤建立時綁的是這個時鐘（`SFT_WM_nochange_EN.py:101`）（推論）。

#### `one_trial(c1, c2, s1, s2, probe_col, probe_snd)`（第 162–165 行）

- 校準用。先 `study(...)` 再 `probe_trial(...)`，回傳後者的結果（`SFT_WM_nochange_EN.py:164-165`）。校準每一題都重新學習一次（`SFT_WM_nochange_EN.py:163`）。

#### `feedback(text)`（第 167–169 行）

- 把文字放進 `msg`，顯示 0.8 秒（`SFT_WM_nochange_EN.py:168-169`）。

#### `record(row)`（第 171–174 行）

- 收：一個 dict。把每個鍵值寫進 `thisExp`，再 `nextEntry()` 換到下一列（`SFT_WM_nochange_EN.py:172-174`）。

### 1.5 機器人路徑（第 176–208 行，`else:`）

`--robot` 時不匯入 PsychoPy（匯入寫在 `if not ROBOT:` 底下，`SFT_WM_nochange_EN.py:70-72`），用同名函式取代上一節的函式。後面的校準和主作業程式不用分兩份，只在兩個地方看 `ROBOT` 決定要不要多傳一個參數（`SFT_WM_nochange_EN.py:292`、`SFT_WM_nochange_EN.py:431-432`）。

| 名稱 | 機器人版做什麼 | 行 |
|---|---|---|
| `SUBJ` | 固定是 `"robot"` | `SFT_WM_nochange_EN.py:177` |
| `MIX` | `None`：不產生加噪音的檔；種子照樣算、照樣記 | `SFT_WM_nochange_EN.py:178` |
| `show(text)` | 只把文字的第一行印到終端機，前面加 `[screen]`；不等按鍵 | `SFT_WM_nochange_EN.py:181-182` |
| `record(row)` | 什麼都不做（沒有 PsychoPy 的資料檔） | `SFT_WM_nochange_EN.py:184-185` |
| `study(...)` | 什麼都不做 | `SFT_WM_nochange_EN.py:187-188` |
| `probe_trial(probe_col, probe_snd, _info=None)` | 轉呼叫機器人版的 `one_trial`，前四個參數給 `None` | `SFT_WM_nochange_EN.py:190-191` |
| `feedback(text)` | 什麼都不做 | `SFT_WM_nochange_EN.py:193-194` |

- 之後呼叫 `load_full_package()` 載入隔壁的 `adaptivesft` 套件，並匯入 `lnrm_random`（`SFT_WM_nochange_EN.py:196-197`）。
- 機器人版 `one_trial(c1, c2, s1, s2, probe_col, probe_snd, _info=None)`（`SFT_WM_nochange_EN.py:199-208`）：
  - `_info` 拆成四個值：`dim`（哪個維度）、`x`（這一題的距離）、`is_match`（正確答案是不是「一樣」）、`other`（另一個維度是 `T` / `H` / `L`）（`SFT_WM_nochange_EN.py:200`）。
  - 分支 1，`other != "T"`（填充題）：10% 答 `y`、90% 答 `n`，反應時間固定 0.9（`SFT_WM_nochange_EN.py:201-202`）。
  - 分支 2，`is_match` 為真：10% 答 `n`、90% 答 `y`，反應時間固定 0.8（`SFT_WM_nochange_EN.py:203-204`）。
  - 分支 3，其餘（「不一樣」的題）：把 `x` 換成模型單位 `u`（`SFT_WM_nochange_EN.py:205`），用兩個累積器賽跑的模型抽一次反應（累積器：各代表一種答案的計時器，誰先到終點就答誰）（`SFT_WM_nochange_EN.py:207`）；模型說答對就回 `n`，否則回 `y`，反應時間是模型抽到的（`SFT_WM_nochange_EN.py:208`）。
  - 分支 3 傳給 `lnrm_random` 的四個數字，對照它的參數順序 `(d, mu, varZ, psi, rng)`（`adaptiveSFT/adaptivesft/race.py:90`）：

```
d    = −1.0 + 1.0·u − 0.12·u²
mu   = 1.0
varZ = 0.5
psi  = 0.2
```

  - 註解說明 `−1.0` 那一項：距離是 0 時「一樣」領先，所以答「不一樣」的機率在地板，不是 50%（`SFT_WM_nochange_EN.py:206`）。
- 主作業裡機器人收到的 `_info` 是固定的：維度一律寫 `"colour"`，`AA` 以外的探測 `x` 一律 20.0，`AA` 是 0.0，`other` 一律 `"T"`（`SFT_WM_nochange_EN.py:431`）。所以機器人在主作業的反應不分 H / L，也不分單變或雙變（推論）。

### 1.6 兩條路徑共用的小函式（第 210–244 行）

- `os.makedirs("data", exist_ok=True)`：沒有 `data/` 就建（`SFT_WM_nochange_EN.py:210`）。

#### `snd_path(wav, *tag)`（第 213–218 行）

- 收：一個乾淨聲音檔的路徑，加上一串用來認這一次呈現的標籤。回傳 `(要播的路徑, 噪音種子)`。
- 做：`seed = sft_noise.seed_for(*tag)`（`SFT_WM_nochange_EN.py:217`；種子是決定亂數的那個數，同一個種子做出同一段噪音）；`MIX` 是 `None` 就回原檔，否則回 `MIX.render(wav, seed)` 產生的加噪音檔（`SFT_WM_nochange_EN.py:218`）。
- 種子只由標籤決定，所以同一題同一個位置每位受試者都一樣，學習的聲音和探測的聲音種子不同（`SFT_WM_nochange_EN.py:214-216`）。

#### `write_csv(path, rows)`（第 221–230 行）

- 收：路徑和一串 dict。不回傳。
- 做：依第一次出現的順序收集所有鍵當欄位（`SFT_WM_nochange_EN.py:222-226`）；整個檔重寫一次，含表頭（`SFT_WM_nochange_EN.py:227-230`）。每次呼叫都是整檔覆寫（`"w"` 模式，`SFT_WM_nochange_EN.py:227`）。

#### `foil_near(cons, dprime, avoid=())`（第 233–235 行）

- 回傳：`cons` 的干擾子音（干擾項：拿來冒充目標、其實不一樣的那一個）裡，d′ 最接近 `dprime`、又不在 `avoid` 裡的那一個的名字。就是 `foil_for(DPRIME, cons, dprime, avoid)[0]`（`SFT_WM_nochange_EN.py:235`）。

#### `two_targets()`（第 238–244 行）

- 不收參數。回傳 `(t1, t2, s1, s2, k1, k2)`。
- 步驟：
  1. `t1`：一個隨機的目標顏色（`SFT_WM_nochange_EN.py:240`）。
  2. `t2`：再一個，要離 `t1` 夠遠（`random_target` 預設至少 20，見 2.3）（`SFT_WM_nochange_EN.py:241`）。
  3. `s1, s2`：從 `CONSONANTS` 抽兩個不同的子音（`SFT_WM_nochange_EN.py:242`）。
  4. `k1, k2`：從 `TALKERS` 抽兩位說話者，可以重複（沒有 `replace=False`）（`SFT_WM_nochange_EN.py:243`）。
- 顏色是 CIELAB 座標的陣列（還不是色碼），子音和說話者轉成字串（`SFT_WM_nochange_EN.py:244`）。

### 1.7 `run_calib_trial(dim, x, other, fixed, fixed_cols, tag)`（第 248–296 行）

跑一題校準。暖身和正式題都用它（`SFT_WM_nochange_EN.py:249`）。

**收到的東西**

| 參數 | 意思 |
|---|---|
| `dim` | 現在校準哪個維度：`"colour"` 或 `"audio"` |
| `x` | 這一題被校準維度的距離（顏色是 ΔE，也就是兩個顏色差多遠；聲音是 d′）；`None` 表示這個維度的探測和目標一樣 |
| `other` | 另一個維度的探測：`"T"` 是目標本身，`"H"` / `"L"` 是換成暫用的易 / 難干擾項 |
| `fixed` | 這一段校準開頭抽好的一組 `two_targets()` 結果 |
| `fixed_cols` | 聲音校準用的四個固定干擾色，鍵是 `(探哪一個目標, "H" 或 "L")` |
| `tag` | 噪音種子用的標籤，例如 `("calib", dim, i)` |

**步驟**

1. 抽一組新的目標 `t1, t2, s1, s2, k1, k2`（`SFT_WM_nochange_EN.py:250`）。
2. `OTHER_TARGETS_CHANGE` 是 `False` 時，把「另一個維度」換回固定的那一組（`SFT_WM_nochange_EN.py:251`）：
   - 校準顏色：兩個子音和兩位說話者用 `fixed` 的（`SFT_WM_nochange_EN.py:252-253`）。顏色每題新抽。
   - 校準聲音：兩個顏色用 `fixed` 的（`SFT_WM_nochange_EN.py:254-255`）。子音和說話者每題新抽。
3. `which`：0 或 1，這一題探第幾個目標（`SFT_WM_nochange_EN.py:256`）。
4. `target_col`、`target_snd`、`talker`：被探的那個目標的顏色、子音、說話者（`SFT_WM_nochange_EN.py:257-258`）。
5. `is_match = x is None`（`SFT_WM_nochange_EN.py:259`）；`answer_same = is_match and other == "T"`：兩個維度都和目標一樣，正確答案才是「一樣」（`SFT_WM_nochange_EN.py:260`）。
6. 分支 A，`dim == "colour"`（`SFT_WM_nochange_EN.py:261-273`）：
   - 探測的顏色：
     - `is_match`：就是目標色（`SFT_WM_nochange_EN.py:262-263`）。
     - 否則：`find_colour_at(target_col, x, rng)` 找一個離目標 `x` 的顏色（`SFT_WM_nochange_EN.py:265`）；找不到（回 `None`）就改用目標色（`SFT_WM_nochange_EN.py:266-267`）。這時 `is_match` 沒有跟著改。
   - `x_actual`：目標色和探測色實際的距離（`SFT_WM_nochange_EN.py:268`）；`probe_col`：探測色的色碼（`SFT_WM_nochange_EN.py:269`）。
   - 探測的聲音：
     - `other == "T"`：目標的子音、同一位說話者（`SFT_WM_nochange_EN.py:270-271`）。
     - 否則：同一位說話者念的干擾子音，d′ 最接近 `PROV_DPRIME_H`（`other == "H"`）或 `PROV_DPRIME_L`，而且不是 `s1`、`s2`（`SFT_WM_nochange_EN.py:272-273`）。
7. 分支 B，`dim == "audio"`（`SFT_WM_nochange_EN.py:274-287`）：
   - 探測的子音：
     - `is_match`：就是目標子音，`dprime = 0.0`（`SFT_WM_nochange_EN.py:275-276`）。
     - 否則：`foil_for(DPRIME, target_snd, x, avoid=(s1, s2))`，在目標子音的干擾子音裡挑 d′ 最接近 `x` 的（`SFT_WM_nochange_EN.py:277-278`）。
   - `x_actual = audio_x(dprime)`：挑到的那一對實際的 d′（`SFT_WM_nochange_EN.py:279`）；`probe_snd`：同一位說話者念這個子音的檔（`SFT_WM_nochange_EN.py:280`）。
   - 探測的顏色：
     - `other == "T"`：目標色（`SFT_WM_nochange_EN.py:281-282`）。
     - `(which, other)` 在 `fixed_cols` 裡：用那個固定的干擾色（`SFT_WM_nochange_EN.py:283-284`）。
     - 其餘：現找一個離目標 `PROV_DE_H` 或 `PROV_DE_L` 的顏色，找不到用目標色（`SFT_WM_nochange_EN.py:285-287`）。
8. 三個聲音各取一次 `(路徑, 種子)`，標籤最後分別加 `"s1"`、`"s2"`、`"probe"`（`SFT_WM_nochange_EN.py:288-290`）。
9. 組出六個參數：兩個目標色碼、兩個學習聲音、探測色碼、探測聲音（`SFT_WM_nochange_EN.py:291`）。
10. 呼叫 `one_trial`；機器人多傳 `_info=(dim, x_actual, answer_same, other)`（`SFT_WM_nochange_EN.py:292`）。
11. 計分：沒按鍵是 `None`；否則正確答案是 `y`（`answer_same` 為真）或 `n`，按對是 1、按錯是 0（`SFT_WM_nochange_EN.py:293`）。

**回傳**：一個 dict，沒有題號（`SFT_WM_nochange_EN.py:294-296`）。

| 鍵 | 內容 |
|---|---|
| `dim` | 維度 |
| `is_match` | 被校準的維度是不是和目標一樣（0 / 1） |
| `x_planned` | 排題時要的距離（可以是 `None`） |
| `x` | 實際距離，四捨五入到小數 3 位 |
| `other` | `T` / `H` / `L` |
| `probe_col` | 探測色碼 |
| `probe_snd` | 探測的**乾淨**聲音檔路徑（不是加了噪音的那個檔：這裡放的是 `probe_snd`，不是 `pp`） |
| `key`, `rt`, `correct` | 按鍵、反應時間、對錯 |
| `snd_snr_db` | `SND_SNR_DB` |
| `snd_seed_s1`, `snd_seed_s2`, `snd_seed_probe` | 三個聲音的噪音種子 |

### 1.8 `calibrate(dim, log_rows)`（第 299–369 行）

跑一整段校準並做擬合。

- 收：`dim`；`log_rows`（一個串列，顏色和聲音兩段共用，正式題一列一列加進去）。
- 回傳：這個維度的結果 dict（`SFT_WM_nochange_EN.py:357-369`）。

**(a) 排題（第 300–307 行）**

1. `levels`：顏色用 `LEVELS_COLOUR`，聲音用 `LEVELS_AUDIO`（`SFT_WM_nochange_EN.py:300`）。
2. `easiest`：最後一級，也就是最大的距離（`SFT_WM_nochange_EN.py:301`）。
3. `warmup_plan`：`(None, "T")` 和 `(easiest, "T")` 交替，共 `N_WARMUP` 題（`SFT_WM_nochange_EN.py:302`）。這份清單沒有洗牌：洗牌只做在 `plan` 上（`SFT_WM_nochange_EN.py:307`）。
4. `plan`，三種題接在一起：
   - 每一級 `N_PER_LEVEL` 題「不一樣」，另一個維度是目標（`SFT_WM_nochange_EN.py:303`）。
   - 「完全一樣」的題，題數讓它在「不一樣＋完全一樣」裡佔 `P_MATCH`（`SFT_WM_nochange_EN.py:304`）。
   - `N_FILLER` 題填充：另一個維度輪流是 `H`、`L`，被校準的維度隨機抽一級或 `None`（`SFT_WM_nochange_EN.py:305`）。
5. 把距離統一成浮點數或 `None`（`SFT_WM_nochange_EN.py:306`），洗牌（`SFT_WM_nochange_EN.py:307`）。
6. 照現在的常數，題數是（這次量的，用 `SFT_WM_nochange_EN.py:37-40` 和 `adaptive_vawm_EN.py:109-110` 的值代入）：

| 種類 | 算法 | 題數 |
|---|---|---|
| 不一樣 | 6 級 × 5 | 30 |
| 完全一樣 | round(30 × 0.25 ÷ 0.75) | 10 |
| 填充 | `N_FILLER` | 8 |
| 合計 `n_total` | | 48 |

**(b) 說明頁（第 309–319 行）**

- `n_total = len(plan)`（`SFT_WM_nochange_EN.py:309`）。
- `show(...)` 顯示一頁：標題是 "Part 1 of 3: colour calibration" 或 "Part 2 of 3: sound calibration" 加題數（`SFT_WM_nochange_EN.py:310-311`）；接著是作業說明、`Y` / `N` 的意思、先 `N_WARMUP` 題有回饋再 `n_total` 題沒有回饋、每題都要按（`SFT_WM_nochange_EN.py:312-319`）。

**(c) 這一段固定不變的東西（第 320–326 行）**

- `fixed = two_targets()`：抽一次，整段用（`SFT_WM_nochange_EN.py:320`）。
- `fixed_cols = {}`（`SFT_WM_nochange_EN.py:321`）。
- 只有 `OTHER_TARGETS_CHANGE` 為 `False` 而且在校準聲音時才填（`SFT_WM_nochange_EN.py:322`）：對兩個固定顏色各找一個 `PROV_DE_H` 和一個 `PROV_DE_L` 遠的顏色，找不到就用目標色，存成色碼（`SFT_WM_nochange_EN.py:323-326`）。共四格。

**(d) 暖身迴圈（第 328–333 行）**

每一題：

1. `run_calib_trial(...)`，標籤 `("warmup", dim, i)`（`SFT_WM_nochange_EN.py:329`）。
2. 回饋 0.8 秒：沒按是 "No response"，對是 "Correct"，錯是 "Wrong"（`SFT_WM_nochange_EN.py:330`）。
3. `record(...)` 寫一列到 PsychoPy 的檔：`phase` 是 `warmup_colour` 或 `warmup_audio`，加 `trial`、`is_match`、`x`、`other`、`key`、`rt`、`correct`（`SFT_WM_nochange_EN.py:331-332`）。
- 暖身題沒有加進 `log_rows`，所以不在 `_simple_calib_trials.csv` 裡，也不進擬合（推論，依 `SFT_WM_nochange_EN.py:328-332` 沒有 `log_rows.append`）。
- 迴圈後顯示 "Practice done. From now on there is no feedback."，等空白鍵（`SFT_WM_nochange_EN.py:333`）。

**(e) 正式題迴圈（第 335–342 行）**

每一題：

1. `run_calib_trial(...)`，標籤 `("calib", dim, i)`（`SFT_WM_nochange_EN.py:336`）。
2. 加一列到 `log_rows`，比回傳的列多一個 `trial`（這一段裡的題號，從 1 開始）（`SFT_WM_nochange_EN.py:337-340`）。
3. 把整個 `log_rows` 重寫到 `data/{SUBJ}_simple_calib_trials.csv`（`SFT_WM_nochange_EN.py:341`）。每題寫一次，所以中途停掉也留得住做完的題（推論）。
4. `record(...)` 寫同一列到 PsychoPy 的檔，`phase` 是 `calib_colour` 或 `calib_audio`（`SFT_WM_nochange_EN.py:342`）。
- 沒有回饋（迴圈裡沒有 `feedback`，`SFT_WM_nochange_EN.py:335-342`）。

**(f) 擬合（第 344–355 行）**

1. 真人：畫面顯示 "Calculating... this takes about a minute. Please wait."，翻一次頁（`SFT_WM_nochange_EN.py:344-346`）。機器人：印 "  fitting..."（`SFT_WM_nochange_EN.py:347-348`）。
2. 挑出進擬合的題 `use`，五個條件都要成立（`SFT_WM_nochange_EN.py:349-350`）：
   - 是這個維度的題；
   - 另一個維度是 `T`（填充題不進）；
   - 不是「一樣」的題；
   - 有按鍵；
   - 反應時間在 `RT_MIN` 到 `RT_MAX` 之間。
3. 記下開始時刻（`SFT_WM_nochange_EN.py:351`），呼叫 `fit_points(距離, 反應時間, 對錯, dim, levels, FIT_KW)`（`SFT_WM_nochange_EN.py:352`）。細節見 2.6。
4. 取出 `high`、`low`、`in_range`（`SFT_WM_nochange_EN.py:353`）。
5. 把每一條警告印到終端機（`SFT_WM_nochange_EN.py:354-355`）。

**(g) 結果（第 356–369 行）**

- `aa`：這個維度、另一維度是 `T`、「一樣」、有按鍵的題，每題記「是不是按了 `n`」（`SFT_WM_nochange_EN.py:356`）。它的平均就是誤報率（明明一樣卻答不一樣的比例）。
- `out`（`SFT_WM_nochange_EN.py:357-360`）：

| 鍵 | 內容 |
|---|---|
| `dim` | 維度 |
| `high`, `low` | 校準出來的 H、L（顏色是 ΔE，聲音是 d′） |
| `in_range` | 擬合出的點是否原本就在測試範圍內、順序正確 |
| `false_alarm` | `aa` 的平均；沒有這種題就是 `None` |
| `n_used` | 進擬合的題數 |
| `fit_seconds` | 擬合花了幾秒（取整數） |
| `warnings` | 警告文字 |
| `extra` | `fit_points` 給的補充資料（見 2.6） |

- 聲音維度另外在 `extra` 裡放 `dprime_high`、`dprime_low`，值就是 `high`、`low`（`SFT_WM_nochange_EN.py:361-363`）。主作業從這兩個鍵讀聲音的水準（`SFT_WM_nochange_EN.py:375`）。
- 印一行摘要到終端機（`SFT_WM_nochange_EN.py:364-365`）。
- 真人而且 `in_range` 是假：顯示一頁給實驗者看的提醒，說這個維度的校準超出測試範圍、已被截到範圍內、請記下來，等空白鍵（`SFT_WM_nochange_EN.py:366-368`）。
- 回傳 `out`（`SFT_WM_nochange_EN.py:369`）。

### 1.9 `make_study_set(calib)`（第 373–392 行）

做主作業的一組刺激。

- 收：整份校準結果 `calib`。回傳：12 個鍵的 dict。
- 步驟：
  1. 讀顏色的 H、L（`calib["colour"]["high"]`、`["low"]`）（`SFT_WM_nochange_EN.py:374`）；讀聲音的 H、L（`calib["audio"]["extra"]["dprime_high"]`、`["dprime_low"]`）（`SFT_WM_nochange_EN.py:375`）。
  2. 最多試 200 次（`SFT_WM_nochange_EN.py:376`）：抽一組 `two_targets()`（`SFT_WM_nochange_EN.py:377`）；對兩個目標各找一個 H 遠和一個 L 遠的顏色，順序是 目標 1 的 H、目標 1 的 L、目標 2 的 H、目標 2 的 L（`SFT_WM_nochange_EN.py:378`）；四個都找到就停（`SFT_WM_nochange_EN.py:379-380`）。
  3. 200 次都不行：丟出 `RuntimeError`（`SFT_WM_nochange_EN.py:381-382`）。
  4. 四個顏色取名 `h1, l1, h2, l2`（`SFT_WM_nochange_EN.py:383`）。
- 回傳的鍵（`SFT_WM_nochange_EN.py:385-392`）：

| 鍵 | 內容 |
|---|---|
| `color1_target`, `color1_H`, `color1_L` | 目標 1 的色碼，和它的 H、L 干擾色 |
| `color2_target`, `color2_H`, `color2_L` | 目標 2 的 |
| `audio1_target_file` | 說話者 `k1` 念子音 `s1` 的檔 |
| `audio1_H_file`, `audio1_L_file` | 同一位說話者念的干擾子音，d′ 最接近聲音的 H / L，而且不是 `s1`、`s2` |
| `audio2_target_file`, `audio2_H_file`, `audio2_L_file` | 目標 2 的，說話者 `k2` |

### 1.10 `COND` 和 `set_probes()`（第 396–417 行）

#### `COND`（第 396–406 行）

18 個代號，每個對到（名稱, 探測用哪個顏色欄, 探測用哪個聲音欄）。偶數代號探目標 1，奇數探目標 2（`SFT_WM_nochange_EN.py:396-406`）。

| 代號 | 名稱 | 顏色 | 聲音 | 行 |
|---|---|---|---|---|
| 0, 1 | `AA` | 目標 | 目標 | `SFT_WM_nochange_EN.py:397` |
| 2, 3 | `HA` | 目標 | H | `SFT_WM_nochange_EN.py:398` |
| 4, 5 | `LA` | 目標 | L | `SFT_WM_nochange_EN.py:399` |
| 6, 7 | `AH` | H | 目標 | `SFT_WM_nochange_EN.py:400` |
| 8, 9 | `HH` | H | H | `SFT_WM_nochange_EN.py:401` |
| 10, 11 | `LH` | L | H | `SFT_WM_nochange_EN.py:402` |
| 12, 13 | `AL` | L | 目標 | `SFT_WM_nochange_EN.py:403` |
| 14, 15 | `HL` | H | L | `SFT_WM_nochange_EN.py:404` |
| 16, 17 | `LL` | L | L | `SFT_WM_nochange_EN.py:405` |

- 名稱的兩個字母哪個是顏色、哪個是聲音，各列不是同一條規則（例如 `HA` 的 H 是聲音，`HL` 的 H 是顏色）；程式自己的註解也這樣說，所以另外存了 `col_level`、`snd_level` 兩欄（`SFT_WM_nochange_EN.py:437`）。

#### `set_probes()`（第 409–417 行）

- 不收參數。回傳：16 個代號的串列，順序洗過。
- 做：
  1. `plan`：`(0, 1)` 四次；`(2, 3)`、`(4, 5)`、`(6, 7)`、`(12, 13)` 各兩次；`(8, 9)`、`(10, 11)`、`(14, 15)`、`(16, 17)` 各一次（`SFT_WM_nochange_EN.py:414`）。也就是 AA（兩個維度都是目標）4 個、四種單變（只有一個維度被換掉）各 2 個、四種雙變（兩個維度都被換掉）各 1 個，共 16 個。
  2. 每一對裡隨機挑一個代號，等於隨機決定探目標 1 還是 2（`SFT_WM_nochange_EN.py:415`）。
  3. 洗牌，回傳（`SFT_WM_nochange_EN.py:416-417`）。

### 1.11 `run_sets(n_sets, block, calib, rows, with_feedback)`（第 420–444 行）

跑幾組主作業（練習也用它）。

- 收：`n_sets`（幾組）、`block`（區塊編號，0 是練習）、`calib`、`rows`（整場共用的串列）、`with_feedback`。不回傳，結果加進 `rows`。
- 外層迴圈，每一組 `s`（`SFT_WM_nochange_EN.py:421`）：
  1. `st = make_study_set(calib)`（`SFT_WM_nochange_EN.py:422`）。
  2. 兩個學習聲音各取 `(路徑, 種子)`，標籤 `("study", block, s, "s1")` 和 `("study", block, s, "s2")`；種子存進 `st["snd_seed_s1"]`、`st["snd_seed_s2"]`（`SFT_WM_nochange_EN.py:423-424`）。
  3. `st["snd_snr_db"] = SND_SNR_DB`（`SFT_WM_nochange_EN.py:425`）。
  4. 學習一次：`study(目標 1 色, 目標 2 色, 聲音 1, 聲音 2)`（`SFT_WM_nochange_EN.py:426`）。一組只學一次，後面接 16 個探測。
  5. 內層迴圈，`set_probes()` 的每一個代號 `cond`，探測序號 `p` 從 1 開始（`SFT_WM_nochange_EN.py:427`）：
     1. 從 `COND` 查出名稱和兩個欄名，取出探測色碼和探測聲音檔（`SFT_WM_nochange_EN.py:428-429`）。
     2. 探測聲音取 `(路徑, 種子)`，標籤 `("probe", block, s, p)`（`SFT_WM_nochange_EN.py:430`）。
     3. `probe_trial(probe_col, pp)`；機器人多傳 `_info`（`SFT_WM_nochange_EN.py:431-432`）。
     4. 計分：沒按是 `None`；`AA` 的正確答案是 `y`，其餘是 `n`（`SFT_WM_nochange_EN.py:433`）。
     5. `with_feedback` 為真：回饋 0.8 秒（`SFT_WM_nochange_EN.py:434-435`）。
     6. 組一列 `row`（`SFT_WM_nochange_EN.py:436-441`），欄位見下表。
     7. 加進 `rows`，把整個 `rows` 重寫到 `data/{SUBJ}_simple_main.csv`（`SFT_WM_nochange_EN.py:442-443`）。
     8. `record(...)` 寫到 PsychoPy 的檔，`phase` 是 `practice`（`block == 0`）或 `main`（`SFT_WM_nochange_EN.py:444`）。
- 一列的欄位：

| 欄位 | 內容 | 行 |
|---|---|---|
| `participant` | `SUBJ` | `SFT_WM_nochange_EN.py:436` |
| `block`, `set`, `probe` | 區塊、組、探測序號 | `SFT_WM_nochange_EN.py:436` |
| `condition`, `cond_name` | 代號、名稱 | `SFT_WM_nochange_EN.py:436` |
| `targetCol` | 探測的色碼 | `SFT_WM_nochange_EN.py:437` |
| `targetAud` | 探測的**乾淨**聲音檔路徑（放的是 `probe_snd`，不是加噪音後的 `pp`） | `SFT_WM_nochange_EN.py:437` |
| `correct` | 對錯 | `SFT_WM_nochange_EN.py:437` |
| `col_level`, `snd_level` | 探測的顏色、聲音是 `A`（目標）/ `H` / `L`；從欄名的第 8 個字元讀出來 | `SFT_WM_nochange_EN.py:437` |
| `ResponseBox.keys`, `ResponseBox.rt` | 按鍵、反應時間 | `SFT_WM_nochange_EN.py:438-439` |
| `snd_seed_probe` | 探測聲音的噪音種子 | `SFT_WM_nochange_EN.py:440` |
| `st` 的全部鍵 | 這一組的 12 個刺激欄，加 `snd_seed_s1`、`snd_seed_s2`、`snd_snr_db` | `SFT_WM_nochange_EN.py:441` |

- 兩個探測之間除了下一個探測開頭的 0.3 秒凝視點，沒有另外的間隔（推論，依 `SFT_WM_nochange_EN.py:427-444` 和 `SFT_WM_nochange_EN.py:141`）。

### 1.12 整場（第 448–474 行）

依序：

1. `calib_rows = []`（`SFT_WM_nochange_EN.py:448`）。
2. `colour = calibrate("colour", calib_rows)`（`SFT_WM_nochange_EN.py:449`）。
3. `audio = calibrate("audio", calib_rows)`（`SFT_WM_nochange_EN.py:450`）。兩段用同一個串列，所以逐題檔裡兩個維度都有，`trial` 在每段各自從 1 起算（推論，依 `SFT_WM_nochange_EN.py:335-337`）。
4. 組 `calib`：`info`（`participant`、`method`、`rule`）、`colour`、`audio`（`SFT_WM_nochange_EN.py:451-452`）。
   - `method` 是 `lnrm_{CALIB_LINK}` 加上（`CALIB_BIAS` 為真時）`+b0`（`SFT_WM_nochange_EN.py:451`）；照現在的常數是 `lnrm_ogival+b0`（推論，依 `adaptive_vawm_EN.py:113-114`）。
   - `rule` 是一句說明：L 是 50% 點，H 是到頂的 `CALIB_PLATEAU`（`SFT_WM_nochange_EN.py:451`）。
5. 寫 `data/{SUBJ}_simple_calib.json`（`SFT_WM_nochange_EN.py:453-454`）。這裡直接用 `json.dump`，沒有經過 `save_calibration`。
6. `main_rows = []`（`SFT_WM_nochange_EN.py:456`）。
7. 主作業說明頁："Part 3 of 3"，先練習；每一輪記兩個顏色兩個聲音，接著連答十六題；都一樣按 Y、有不同按 N；只有練習有回饋（`SFT_WM_nochange_EN.py:457-461`）。
8. 練習：`run_sets(N_PRACTICE_SETS, 0, calib, main_rows, with_feedback=True)`（`SFT_WM_nochange_EN.py:462`）。練習的列和正式的列在同一個 `main_rows`、同一個 csv，用 `block = 0` 分辨（推論）。
9. 迴圈 `b = 1 … N_BLOCKS`（`SFT_WM_nochange_EN.py:463`）：
   - 區塊開頭頁 "Main task: block b of N"，沒有回饋，等空白鍵（`SFT_WM_nochange_EN.py:464-465`）。這一頁同時就是區塊之間的休息點（推論：沒有另外的休息頁）。
   - `run_sets(SETS_PER_BLOCK, b, calib, main_rows, with_feedback=False)`（`SFT_WM_nochange_EN.py:466`）。
10. 結束頁，等空白鍵（`SFT_WM_nochange_EN.py:467`）。
11. 終端機印出兩個檔名（`SFT_WM_nochange_EN.py:468`）。
12. 真人才做：存寬表 csv、存 pickle、把 log 寫完、關視窗、結束（`SFT_WM_nochange_EN.py:469-474`）。

照現在的常數，題數是（這次量的，代入 `SFT_WM_nochange_EN.py:43-46`）：練習 2 × 16 = 32 個探測；正式 6 × 14 × 16 = 1344 個探測；每種雙變格子 6 × 14 = 84 個。

### 1.13 輸出檔一覽

| 檔案 | 誰寫 | 什麼時候 | 內容 |
|---|---|---|---|
| `data/{SUBJ}_simple_calib_trials.csv` | `write_csv`（`SFT_WM_nochange_EN.py:341`） | 每一題正式校準題後整檔重寫 | 欄位順序：`dim, trial, is_match, x_planned, x, other, probe_col, probe_snd, key, rt, correct, snd_snr_db, snd_seed_s1, snd_seed_s2, snd_seed_probe`（`SFT_WM_nochange_EN.py:337-340`） |
| `data/{SUBJ}_simple_calib.json` | `json.dump`（`SFT_WM_nochange_EN.py:453-454`） | 兩段校準都做完後一次 | `info`、`colour`、`audio` |
| `data/{SUBJ}_simple_main.csv` | `write_csv`（`SFT_WM_nochange_EN.py:443`） | 每個探測後整檔重寫 | 1.11 的欄位；練習和正式都在 |
| `data/{SUBJ}_SFT_WM_{日期}.csv` / `.psydat` / `.log` | `thisExp`（`SFT_WM_nochange_EN.py:87-90`、`SFT_WM_nochange_EN.py:470-472`） | 每題 `record`，結束時存檔 | 暖身、校準、練習、正式全部，靠 `phase` 欄分辨；只有真人路徑有 |
| `data/{SUBJ}_snr/{種子}_{原檔名}` | `NoiseMixer.render`（`sft_noise.py:147-160`） | 每個聲音要播之前 | 加了噪音的聲音檔；只有真人路徑、而且 `SND_SNR_DB` 不是 `None` 時才有（`SFT_WM_nochange_EN.py:91`、`SFT_WM_nochange_EN.py:178`） |

---

## 2. `adaptive_vawm_EN.py` 裡被用到的部分

這個檔不碰 PsychoPy（`adaptive_vawm_EN.py:2`）。

### 2.1 匯入時就會執行的東西：找到隔壁的 `adaptivesft`（第 20–92 行）

實驗程式一 `import` 這個檔，下面兩件事就發生：

- `_ensure_user_site()`（定義 `adaptive_vawm_EN.py:20-35`，執行 `adaptive_vawm_EN.py:38`）：把 Python 的使用者套件資料夾加回搜尋路徑。原因寫在說明文字：擬合要用的套件裝在那裡，而用某些方式啟動時這個資料夾會被藏起來（`adaptive_vawm_EN.py:21`）。
- `psi_module = load_psi_module()`（`adaptive_vawm_EN.py:90`），再取出 `Psi` 和 `salience_levels`（`adaptive_vawm_EN.py:91-92`）。這兩個是給舊的 `PsiCalibrator` 用的（`adaptive_vawm_EN.py:428`、`adaptive_vawm_EN.py:462`）；實驗程式沒有匯入它們（`SFT_WM_nochange_EN.py:59-62`）。

相關函式：

- `adaptivesft_root()`（`adaptive_vawm_EN.py:57-67`）：回傳隔壁 repo 的資料夾。
  - 依序試四個地方：環境變數 `ADAPTIVESFT_PATH`、這個資料夾旁邊的 `adaptiveSFT`、用可編輯方式安裝的那一份、這個資料夾裡 `adaptivesft_path.txt` 寫的路徑（`adaptive_vawm_EN.py:59-62`）。
  - 哪一個底下有 `adaptivesft/psi.py` 就用哪一個（`adaptive_vawm_EN.py:63-65`）；都沒有就丟 `ImportError`（`adaptive_vawm_EN.py:66-67`）。
- `_editable_install_root()`（`adaptive_vawm_EN.py:41-54`）：從安裝紀錄讀出可編輯安裝的路徑；任何錯誤都回 `None`。
- `load_psi_module()`（`adaptive_vawm_EN.py:70-76`）：只載入 `psi.py` 這一個檔，不執行套件的 `__init__.py`（那會匯入 PyMC）。
- `load_full_package()`（`adaptive_vawm_EN.py:79-87`）：
  1. 把已經載入的 `adaptivesft` 和它的子模組從記憶裡清掉（`adaptive_vawm_EN.py:81-83`）。
  2. 把隔壁 repo 的資料夾放到搜尋路徑最前面（`adaptive_vawm_EN.py:84-86`）。
  3. 匯入並回傳 `adaptivesft.experiment`（`adaptive_vawm_EN.py:87`）。
  - 被 `fit_points`（`adaptive_vawm_EN.py:357`）和機器人路徑（`SFT_WM_nochange_EN.py:196`）呼叫。

### 2.2 常數（第 107–116 行）

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `TALKERS` | `T01` … `T12` | 12 位說話者的代號 | `adaptive_vawm_EN.py:107` |
| `LEVELS_COLOUR` | 8, 14, 20, 28, 45, 70 | 顏色校準的六級距離。單位是 ΔE76，也就是 CIELAB 色彩空間裡的直線距離 | `adaptive_vawm_EN.py:109` |
| `LEVELS_AUDIO` | 0.4, 0.9, 1.5, 2.3, 3.3, 4.5 | 聲音校準的六級，單位 d′；每題會貼到目標子音實際有的干擾子音上 | `adaptive_vawm_EN.py:110` |
| `H_TARG_DEFAULT`, `L_TARG_DEFAULT` | 8.0, 1.3 | 舊校準器 `LNRMCalibrator` 的預設目標（`adaptive_vawm_EN.py:481`）；實驗程式沒有匯入 | `adaptive_vawm_EN.py:111-112` |
| `CALIB_LINK` | `"ogival"` | 擬合用哪種曲線形狀（S 形） | `adaptive_vawm_EN.py:113` |
| `CALIB_BIAS` | `True` | 擬合要不要多一個判準項 `b0` | `adaptive_vawm_EN.py:114` |
| `CALIB_PLATEAU` | 0.9 | H 取曲線升到頂的幾成 | `adaptive_vawm_EN.py:115` |
| `AUDIO_SHIFT` | 0.0 | 聲音換成模型單位時加的位移 | `adaptive_vawm_EN.py:116` |

### 2.3 顏色函式（第 122–195 行）

顏色在程式裡是 CIELAB 的三個數 `[L, a, b]`（亮度、紅綠、黃藍）；要畫時才換成色碼。

- `lab_to_rgb(lab)`（`adaptive_vawm_EN.py:122-150`）：
  - 收：`[L, a, b]`。回傳：三個數的陣列（紅、綠、藍），正常範圍 0–1，超出螢幕能顯示的顏色時會小於 0 或大於 1。
  - 步驟：Lab → 中間量 `fx, fy, fz`（`adaptive_vawm_EN.py:124-126`）→ 用 `finv` 還原並乘白點得到 `X, Y, Z`（`adaptive_vawm_EN.py:130-140`）→ 乘一個 3 × 3 的係數得到線性的紅綠藍（`adaptive_vawm_EN.py:141-143`）→ 每個值過一次 `gamma` 校正（`adaptive_vawm_EN.py:145-150`）。
  - `Y` 有兩個分支：`L` 大於一個小門檻用三次方，否則用線性式（`adaptive_vawm_EN.py:136-139`）。
- `is_in_gamut(lab)`（`adaptive_vawm_EN.py:153-155`）：三個值都在 0–1 之間才回 `True`，表示螢幕顯示得出來。
- `lab_to_hex(lab)`（`adaptive_vawm_EN.py:158-161`）：把值夾到 0–1，乘 255 取整數（無條件捨去），組成 `#RRGGBB`。
- `delta_e(c1, c2)`（`adaptive_vawm_EN.py:164-167`）：兩個顏色的直線距離（三個差的平方和開根號），回傳浮點數。
- `random_lab(rng)`（`adaptive_vawm_EN.py:170-175`）：亮度在 40–60、彩度在 40–60、色相任意，各自均勻抽，回傳 `[L, C·cos h, C·sin h]`。
- `random_target(rng, avoid=(), min_sep=20.0, max_tries=500)`（`adaptive_vawm_EN.py:178-184`）：
  - 最多試 500 次：抽一個 `random_lab`；顯示得出來，而且離 `avoid` 裡每個顏色都至少 `min_sep`，就回傳（`adaptive_vawm_EN.py:180-183`）。
  - 都不行：丟 `RuntimeError`（`adaptive_vawm_EN.py:184`）。
- `find_colour_at(target, de, rng, tol=0.5, max_tries=2000)`（`adaptive_vawm_EN.py:187-195`）：
  - 最多試 2000 次：抽一個隨機方向（三個常態亂數，除以長度變成單位向量）（`adaptive_vawm_EN.py:190-191`）；候選色 = 目標 + 方向 × `de`（`adaptive_vawm_EN.py:192`）；顯示得出來、而且和目標的距離與 `de` 差不超過 `tol`，就回傳（`adaptive_vawm_EN.py:193-194`）。
  - 都不行：回 `None`（`adaptive_vawm_EN.py:195`）。呼叫的人要自己處理 `None`（例如 `SFT_WM_nochange_EN.py:266-267`、`SFT_WM_nochange_EN.py:379`）。

### 2.4 聲音：d′ 表和小工具（第 201–232 行）

- `DPRIME_CSV`：`stimuli/consonant_dprime.csv` 的完整路徑（`adaptive_vawm_EN.py:201`）。
- `load_dprime(path=None)`（`adaptive_vawm_EN.py:204-216`）：
  - 回傳：`{目標子音: [(干擾子音, d′), …]}`。
  - 做：逐列讀 csv，用 `target`、`foil`、`dprime` 三欄（`adaptive_vawm_EN.py:211-213`）；目標子音不是剛好 16 個就丟 `ValueError`（`adaptive_vawm_EN.py:214-215`）。
  - 現在這個檔：16 個目標、每個 15 個干擾子音，d′ 最小 0.261、最大 4.953（這次量的）。
- `audio_x(dprime)`（`adaptive_vawm_EN.py:219-221`）：原樣回傳成浮點數。留著只是讓兩個維度的寫法對稱（顏色用 `delta_e`，聲音用 `audio_x`）。
- `sound_file(talker, cons)`（`adaptive_vawm_EN.py:224-225`）：回傳 `stimuli/{說話者}_{子音}3.wav`。
- `foil_for(table, cons, x, avoid=())`（`adaptive_vawm_EN.py:228-232`）：
  - 回傳 `(干擾子音, d′)`。
  - 做：拿 `cons` 的干擾清單，去掉 `avoid` 裡的（`adaptive_vawm_EN.py:230`）；算每個 d′ 和 `x` 差多少（`adaptive_vawm_EN.py:231`）；回差最小的那一個（`adaptive_vawm_EN.py:232`）。
  - `avoid` 的用意：學習過的子音不能拿來當「不一樣」的干擾項（`adaptive_vawm_EN.py:229`）。

### 2.5 `score` 和單位換算（第 310–342 行）

- `score(trial, key)`（`adaptive_vawm_EN.py:310-321`）：
  - 收：一題的 dict（要有 `is_match`）和按鍵。回傳 `(r, correct)`。
  - 鍵不是 `y`、`n`、`None` 之一：丟 `ValueError`（`adaptive_vawm_EN.py:312-313`）。
  - 沒按：`(None, None)`（`adaptive_vawm_EN.py:314-315`）。
  - `r`：按 `n`（答不一樣）是 1，按 `y` 是 0（`adaptive_vawm_EN.py:316`）。
  - `correct`：`is_match` 的題按 `y` 才對；其餘按 `n` 才對（`adaptive_vawm_EN.py:317-320`）。
  - 呼叫它的是兩個舊校準器的 `record`（`adaptive_vawm_EN.py:450`、`adaptive_vawm_EN.py:525`）。實驗程式自己在 `SFT_WM_nochange_EN.py:293` 和 `SFT_WM_nochange_EN.py:433` 算對錯。
- `to_model_units(dim, x)`（`adaptive_vawm_EN.py:332-336`）：顏色除以 10；聲音加 `AUDIO_SHIFT`（現在是 0，等於不變）。
- `from_model_units(dim, u)`（`adaptive_vawm_EN.py:339-342`）：反過來，顏色乘 10，聲音減 `AUDIO_SHIFT`。

### 2.6 `fit_points(xs, rts, corrects, dim, levels, fit_kw)`（第 345–386 行）

實驗用的校準擬合。

- 收：`xs`（每題的距離，刺激單位）、`rts`（秒）、`corrects`（0 / 1）、`dim`、`levels`（六級）、`fit_kw`（取樣設定）。
- 回傳：`dict(high, low, in_range, warnings, extra)`（`adaptive_vawm_EN.py:386`）。
- 步驟：
  1. 載入隔壁套件，匯入三個函式 `make_data`、`fit_lnrm_v2`、`find_points`（`adaptive_vawm_EN.py:357-360`）。
  2. 把距離換成模型單位，和反應時間、對錯整理成一張表（`adaptive_vawm_EN.py:361`）。
  3. 擬合：`fit_lnrm_v2(data, link=CALIB_LINK, L="estimate", bias=CALIB_BIAS, **fit_kw)`，得到 `trace`（很多組可能的參數值，叫後驗樣本）（`adaptive_vawm_EN.py:362`）。
  4. 從樣本解出兩個點：`find_points(trace, plateau=CALIB_PLATEAU)`（`adaptive_vawm_EN.py:363`）。
  5. 收下它給的警告（`adaptive_vawm_EN.py:364`）；`lo_lim`、`hi_lim` 是六級裡最小和最大的（`adaptive_vawm_EN.py:365`）。
  6. `low`、`high`：兩個點的中位數，換回刺激單位（`adaptive_vawm_EN.py:366-367`）。
  7. 依序四個處理（`adaptive_vawm_EN.py:368-379`）：

| 順序 | 條件 | 做什麼 | 行 |
|---|---|---|---|
| 1 | `low` 不是有限的數（解不出 50% 點） | 加警告，`low` 設成最低一級 | `adaptive_vawm_EN.py:368-370` |
| 2 | `high` 不是有限的數（解不出到頂的點） | 加警告，`high` 設成最高一級 | `adaptive_vawm_EN.py:371-373` |
| 3 | `in_range = lo_lim ≤ low < high ≤ hi_lim`；不成立時 | 加警告，把兩個值夾進範圍 | `adaptive_vawm_EN.py:374-377` |
| 4 | 夾完之後 `low ≥ high` | `high` 設成最高一級（不去動 `low`） | `adaptive_vawm_EN.py:378-379` |

  8. `extra`（`adaptive_vawm_EN.py:380-385`）：

| 鍵 | 內容 |
|---|---|
| `method` | `lnrm_{CALIB_LINK}`，有判準項就加 `+b0` |
| `rule` | `find_points` 回的規則名稱 |
| `x50_median`, `x50_ci90`, `x50_unsolved` | 50% 點的中位數、90% 區間、解不出來的樣本比例（刺激單位） |
| `plateau_median`, `plateau_ci90`, `plateau_unsolved` | 到頂點的同三項 |
| `params` | `b0`、`slope`、`midpoint`、`A` 的中位數（模型單位） |
| `varZ` | `varZ` 的中位數 |
| `divergences` | 取樣時出問題的次數 |
| `n_used` | 進擬合的題數 |

- 處理 1 或 2 把值換成最低 / 最高一級之後，第 3 步的 `in_range` 仍可能成立，所以 `in_range` 為真時 `warnings` 不一定是空的（推論，依 `adaptive_vawm_EN.py:368-374`）。
- `extra` 裡的 `x50_median`、`plateau_median` 是重新從 `pts` 取的原始中位數，沒有經過上面的替換和夾範圍（`adaptive_vawm_EN.py:382-383`）。

擬合的模型（依 `adaptiveSFT/adaptivesft/models_v2.py:33-38`、`adaptiveSFT/adaptivesft/models_v2.py:117-122` 和 `adaptiveSFT/adaptivesft/salience.py:211-220` 整理；`x` 是模型單位的距離）：

```
d(x)   = b0 + A · logistic( slope · (x − midpoint) )        A = L · 0.5，L 當參數一起估
z_對   = μ − d(x)          z_錯 = μ + d(x)          t = rt − ψ
一題的 ln 概似 = ln f(t; z_贏, σ) + ln S(t; z_輸, σ)       f、S：對數常態的密度與存活函數

L 點（low）  = d(x) = 0 的 x        = midpoint + logit(−b0 ÷ A) ÷ slope
H 點（high） = logistic = 0.9 的 x  = midpoint + logit(0.9) ÷ slope
```

### 2.7 `make_result(...)`（第 389–401 行）

- 收：`dim, log, fa, alpha, beta, high, low, target_high, target_low, x_range, warnings, extra`。回傳一個可以直接寫成 json 的 dict。
- 步驟：
  1. `in_range`：`high`、`low` 都是有限的數，而且都在 `x_range` 裡（`adaptive_vawm_EN.py:391-392`）。這裡沒有檢查 `low < high`。
  2. 不在範圍：加一條警告（`adaptive_vawm_EN.py:393-394`）。
  3. 組結果：`dim, n_trials, n_match, false_alarm, alpha, beta, high, low, p_high, p_low, x_range, in_range, warnings, extra`（`adaptive_vawm_EN.py:395-397`）。
  4. 聲音維度：在 `extra` 加 `dprime_high`、`dprime_low`（`adaptive_vawm_EN.py:398-400`）。
- 呼叫它的是兩個舊校準器的 `finish`（`adaptive_vawm_EN.py:464`、`adaptive_vawm_EN.py:571`）。實驗程式不用它，結果 dict 是自己在 `SFT_WM_nochange_EN.py:357-363` 組的，鍵比較少（沒有 `alpha`、`beta`、`p_high`、`p_low`、`x_range`、`n_trials`、`n_match`）。

### 2.8 `save_calibration` / `read_calibration`（第 578–586 行）

- `save_calibration(path, colour, audio, info=None)`（`adaptive_vawm_EN.py:578-581`）：建資料夾，把 `dict(info, colour, audio)` 寫成 json。
- `read_calibration(path)`（`adaptive_vawm_EN.py:584-586`）：讀 json 回 dict。
- 實驗程式沒有呼叫這兩個；它自己寫的 json 最上層也是 `info`、`colour`、`audio` 三個鍵（`SFT_WM_nochange_EN.py:451-454`）。在 `archive/` 以外，只有 `tests/test_adaptive_vawm.py` 用到它們（這次用 `grep` 查的）。

### 2.9 `write_blocks(...)` 和它用的兩個函式（第 589–656 行）

這一組是「先把整場的刺激表寫成 csv」的做法。實驗程式沒有呼叫（`SFT_WM_nochange_EN.py:59-62`）；主作業的刺激是 `make_study_set` 每組現做的（`SFT_WM_nochange_EN.py:422`）。在 `archive/` 以外，只有 `tests/test_adaptive_vawm.py` 呼叫 `write_blocks`（這次用 `grep` 查的）。

- `foil_near_dprime(table, cons, dprime, avoid=())`（`adaptive_vawm_EN.py:589-591`）：直接轉呼叫 `foil_for`，回 `(干擾子音, d′)`。
- `pick_two_targets_with_foils(rng, de_h, de_l, prev, min_target_sep, min_hl_sep)`（`adaptive_vawm_EN.py:594-608`）：
  - 最多試 200 次（`adaptive_vawm_EN.py:596`）：
    1. `t1`：離上一題的兩個目標至少 30（`adaptive_vawm_EN.py:597`）。
    2. `t2`：離 `t1` 和上一題的目標至少 `min_target_sep`（`adaptive_vawm_EN.py:598`）。
    3. 各找 H、L 干擾色（`adaptive_vawm_EN.py:599-602`）。
    4. 有任何一個找不到：重來（`adaptive_vawm_EN.py:603-604`）。
    5. 同一個目標的 H 和 L 兩色距離小於 `min_hl_sep`：重來（`adaptive_vawm_EN.py:605-606`）。
    6. 否則回傳六個顏色（`adaptive_vawm_EN.py:607`）。
  - 都不行：丟 `RuntimeError`（`adaptive_vawm_EN.py:608`）。
- `write_blocks(calib, out_dir, n_blocks=6, trials_per_block=24, seed=None, min_target_sep=20.0, min_hl_sep=0.0)`（`adaptive_vawm_EN.py:611-656`）：
  - 收：校準結果、輸出資料夾和幾個數量。回傳：寫出的檔案路徑串列（`adaptive_vawm_EN.py:656`）。
  - 步驟：
    1. 用 `seed` 建亂數、讀 d′ 表、取子音名單（`adaptive_vawm_EN.py:613-615`）。
    2. 讀四個水準：顏色的 `high`、`low`，聲音的 `extra.dprime_high`、`extra.dprime_low`（`adaptive_vawm_EN.py:616-619`）。
    3. 建輸出資料夾（`adaptive_vawm_EN.py:621`）；`prev = []`（`adaptive_vawm_EN.py:623`）。
    4. 外層迴圈每個區塊 `b`（`adaptive_vawm_EN.py:624`），內層迴圈每一題 `t`（`adaptive_vawm_EN.py:626`）：
       - 抽兩個目標和四個干擾色（`adaptive_vawm_EN.py:627`），更新 `prev`（`adaptive_vawm_EN.py:628`）。
       - 抽兩個不同子音、兩位說話者（`adaptive_vawm_EN.py:629-630`）。
       - 兩個子音各找 H、L 干擾子音，避開這兩個子音（`adaptive_vawm_EN.py:631-634`）。
       - 加一列：題號、色碼、各段距離、子音、d′、說話者、檔案路徑（`adaptive_vawm_EN.py:635-649`）。
    5. 每個區塊寫一個 `block{b}.csv`，欄位是 `CSV_COLUMNS`（`adaptive_vawm_EN.py:650-655`；`CSV_COLUMNS` 定義在 `adaptive_vawm_EN.py:98-106`）。

---

## 3. `sft_noise.py`：給每個聲音加噪音

純 numpy，不碰 PsychoPy（`sft_noise.py:22`）。讀寫聲音檔和算音量用 `snr_audio` 裡的小工具（`sft_noise.py:30`）。

### 3.1 常數和快取（第 32–39 行）

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `STIM_GLOB` | `stimuli/T??_*3.wav` | 所有語音檔的樣式 | `sft_noise.py:33` |
| `NOISE_LEAD_MS` | 150.0 | 噪音比語音檔早開始幾毫秒 | `sft_noise.py:34` |
| `NOISE_TAIL_MS` | 100.0 | 語音檔結束後噪音再多幾毫秒 | `sft_noise.py:35` |
| `LTAS_NFFT` | 1024 | 算平均頻譜時每一段的長度（樣本數） | `sft_noise.py:36` |
| `_WAV_CACHE` | `{}` | 讀過的聲音檔留著，不重讀 | `sft_noise.py:38` |
| `_LTAS_CACHE` | `None` | 算過的平均頻譜留著 | `sft_noise.py:39` |

用到的 `snr_audio` 內容：`ONSET_THRESH_DB = -40.0`（`snr_audio.py:51`）、`OUTPUT_RMS = 0.05`（`snr_audio.py:52`）、`PEAK_LIMIT = 0.95`（`snr_audio.py:61`）、`_rms`（均方根，代表音量；`snr_audio.py:76`）、`_read_wav`（只收 16 位元單聲道；`snr_audio.py:80-89`）、`write_wav`（寫 16 位元檔，峰值超過 `PEAK_LIMIT` 會等比縮小；`snr_audio.py:92-99`）。

### 3.2 函式

- `seed_for(*parts)`（`sft_noise.py:42-45`）：
  - 收：任意幾個識別值。回傳：一個整數種子。
  - 做：全部轉字串用 `:` 接起來（`sft_noise.py:44`）；用 `blake2b` 算 8 個位元組的雜湊，當成整數再右移一位（`sft_noise.py:45`）。同樣的輸入在每台機器上得到同樣的種子（`sft_noise.py:43`）。
- `_load(wav_rel)`（`sft_noise.py:48-56`）：
  - 回傳 `(取樣率, 波形, 起點, 終點)`，有快取。
  - 相對路徑從這個檔所在的資料夾算起（`sft_noise.py:51`）；讀檔（`sft_noise.py:52`）；門檻 = 峰值的 −40 dB（`sft_noise.py:53`）；超過門檻的第一個和最後一個樣本就是語音的起點和終點（`sft_noise.py:54-55`）。
- `_ltas()`（`sft_noise.py:59-78`）：
  - 回傳 `(頻率格點, 平均頻譜)`：所有語音檔平均起來，各頻率有多少能量。只算一次（`sft_noise.py:63`、`sft_noise.py:77`）。
  - 找不到任何語音檔：丟 `FileNotFoundError`（`sft_noise.py:65-66`）。
  - 外層迴圈每個檔（`sft_noise.py:70`）：取語音有聲的那一段（`sft_noise.py:71-72`）。內層迴圈每次前進半段（`sft_noise.py:74`）：加窗、做頻譜、內插到共用的格子上、累加（`sft_noise.py:75-76`）。窗和格子（0–8000 Hz，513 點）在迴圈前定義（`sft_noise.py:67-68`）。內插是因為各檔取樣率不同（`sft_noise.py:60-61`）。
  - 最後除以段數（`sft_noise.py:77`）。
- `_shaped_noise(n, sr, rng)`（`sft_noise.py:81-86`）：抽 `n` 個白噪音樣本（`sft_noise.py:83`）；在頻率上乘以平均頻譜，讓噪音的音色像語音（`sft_noise.py:84`）；除以自己的均方根，音量變成 1（`sft_noise.py:86`）。
- `mix_components(wav_rel, snr_db, seed)`（`sft_noise.py:89-102`）：
  - 回傳 `(取樣率, 語音, 噪音, 語音所在的區段)`；語音和噪音相加就是成品。
  - 步驟：
    1. 讀檔（`sft_noise.py:92`）。
    2. 前導和尾巴換算成樣本數，總長 = 前導 + 語音檔 + 尾巴（`sft_noise.py:93-95`）。
    3. 用 `seed` 建亂數，做一段總長的噪音（`sft_noise.py:96`）。
    4. `span`：語音有聲段在總長裡的位置（`sft_noise.py:97`）。
    5. 調整噪音大小，讓「語音有聲段的音量 ÷ 同一區段噪音的音量」剛好是指定的 SNR（`sft_noise.py:98`）。
    6. 語音放進全零的陣列裡，位置在前導之後（`sft_noise.py:99-100`）。
    7. 整體增益：讓語音加噪音的音量等於 `OUTPUT_RMS`（`sft_noise.py:101`），所以不同題的響度一樣。
    8. 回傳乘過增益的語音和噪音（`sft_noise.py:102`）。

```
噪音倍率 = ( rms(語音有聲段) ÷ 10^(SNR ÷ 20) ) ÷ rms(噪音在同一區段)
整體增益 = OUTPUT_RMS ÷ rms(語音 + 噪音)
```

- `mix(wav_rel, snr_db, seed)`（`sft_noise.py:105-107`）：回 `(取樣率, 語音 + 噪音)`。
- `realised_snr(...)`（`sft_noise.py:110-112`）：回成品實際的 SNR（dB），檢查用。
- `rebuild(wav_rel, snr_db, seed, path)`（`sft_noise.py:115-119`）：混好寫成檔，回路徑。同一個檔、同一個 dB、同一個種子會得到一模一樣的內容（`sft_noise.py:116`）。
- 類別 `NoiseMixer`（`sft_noise.py:138-160`）：
  - `__init__(outdir, snr_db)`：記下資料夾和 SNR，`self.log = []`，建資料夾（`sft_noise.py:141-145`）。
  - `render(wav_rel, seed)`（`sft_noise.py:147-160`）：
    1. 輸出路徑 = `outdir/{種子}_{原檔名}`（`sft_noise.py:148`）。
    2. 檔案不存在才 `rebuild`（`sft_noise.py:150-151`）。
    3. 在 `self.log` 記一筆 `(原檔, SNR, 種子, 路徑)`（`sft_noise.py:152`）。
    4. 回路徑（`sft_noise.py:160`）。
- `validate()`（`sft_noise.py:163-183`）：自我檢查，單獨執行這個檔時才跑（`sft_noise.py:186-187`）。檢查種子固定而且學習和探測不同（`sft_noise.py:168-169`）、三個 SNR 的實際值誤差小於 0.05 dB（`sft_noise.py:170-172`）、同種子結果相同而不同種子不同（`sft_noise.py:173-174`）、長度不到 1 秒且峰值不超過上限（`sft_noise.py:175`）、`rebuild` 和 `render` 寫出的檔一樣（`sft_noise.py:176-179`）、最長的成品不到 1 秒（`sft_noise.py:180-181`）。

### 3.3 實驗程式怎麼用它

- 開場建一個 `NoiseMixer`，輸出到 `data/{SUBJ}_snr`（`SFT_WM_nochange_EN.py:91`）。
- 每個要播的聲音都經過 `snd_path`（`SFT_WM_nochange_EN.py:213-218`），標籤如下：

| 場合 | 標籤 | 行 |
|---|---|---|
| 暖身的三個聲音 | `("warmup", dim, i, "s1" / "s2" / "probe")` | `SFT_WM_nochange_EN.py:329`、`SFT_WM_nochange_EN.py:288-290` |
| 正式校準的三個聲音 | `("calib", dim, i, "s1" / "s2" / "probe")` | `SFT_WM_nochange_EN.py:336`、`SFT_WM_nochange_EN.py:288-290` |
| 主作業的兩個學習聲音 | `("study", block, s, "s1" / "s2")` | `SFT_WM_nochange_EN.py:423-424` |
| 主作業的探測聲音 | `("probe", block, s, p)` | `SFT_WM_nochange_EN.py:430` |

- 校準每一題的三個檔都在那一題開始呈現之前就做好（`SFT_WM_nochange_EN.py:288-292`）；主作業的探測聲音是在每個探測之前才做（`SFT_WM_nochange_EN.py:430-432`）。
- 平均頻譜第一次要用時才算，要把全部語音檔讀過一遍（`sft_noise.py:63-77`），所以整場第一個聲音的準備會比後面的久（推論）。

---

## 4. 擬合最後叫到的 `adaptivesft` 函式（只看一層）

`fit_points` 直接叫三個（`adaptive_vawm_EN.py:358-363`）；機器人另外叫一個（`SFT_WM_nochange_EN.py:197`）。

| 函式 | 位置 | 做什麼 |
|---|---|---|
| `make_data(intensity, rt, correct)` | `adaptiveSFT/adaptivesft/models.py:46-55` | 把三串數字排成一張 N × 3 的表 `[rt, correct, intensity]`。三串長度不同、或有反應時間不是正數，就丟 `ValueError`（`adaptiveSFT/adaptivesft/models.py:51-54`）。 |
| `fit_lnrm_v2(data, link, L, bias, tune, draws, chains, target_accept, …)` | `adaptiveSFT/adaptivesft/models_v2.py:54-73` | 先叫 `build_model` 建模型（`adaptiveSFT/adaptivesft/models_v2.py:65`），再用 `pm.sample` 取樣（`adaptiveSFT/adaptivesft/models_v2.py:68`），把設定寫進結果的 `attrs`（`adaptiveSFT/adaptivesft/models_v2.py:72`），回傳樣本。`FIT_KW` 裡的 `nuts_sampler` 不是它的具名參數，經 `**sample_kwargs` 原樣交給 `pm.sample`（`adaptiveSFT/adaptivesft/models_v2.py:55`、`adaptiveSFT/adaptivesft/models_v2.py:68`）。亂數種子預設 42（`adaptiveSFT/adaptivesft/models_v2.py:55`）。 |
| `find_points(trace, plateau=0.9)` | `adaptiveSFT/adaptivesft/salience.py:194-228` | 只收 S 形曲線的結果，否則丟 `ValueError`（`adaptiveSFT/adaptivesft/salience.py:209`）。對每一組樣本解出 50% 點 `x50` 和到頂點 `xpl`；解不出來的記成 NaN（`adaptiveSFT/adaptivesft/salience.py:218-220`）。回傳 `high`、`low`（各含中位數、90% 區間、解不出來的比例，由 `_pack` 整理，`adaptiveSFT/adaptivesft/salience.py:69-80`；解不出來的比例超過 5% 會加一條警告，`adaptiveSFT/adaptivesft/salience.py:72-73`）、`warnings`、`rule`、`params`（`adaptiveSFT/adaptivesft/salience.py:225-228`）。 |
| `lnrm_random(d, mu, varZ, psi, rng)` | `adaptiveSFT/adaptivesft/race.py:90-99` | 模擬兩個累積器賽跑：各抽一個到達時間（`adaptiveSFT/adaptivesft/race.py:97-98`），回傳較早的時間，和「第一個是不是先到」當作對錯（`adaptiveSFT/adaptivesft/race.py:99`）。只有機器人用。 |

補充兩點，都在 `fit_lnrm_v2` 往下一層：

- `build_model` 在 S 形曲線、要估 `L`、有判準項時放的參數和先驗（先驗：看資料之前對參數的假設）：`mu`、`varZ`、`psi`（`adaptiveSFT/adaptivesft/models_v2.py:98-100`），`slope` 只取正值（`adaptiveSFT/adaptivesft/models_v2.py:107`），`midpoint`（`adaptiveSFT/adaptivesft/models_v2.py:110`），`L`（`adaptiveSFT/adaptivesft/models_v2.py:112`），`b0`（`adaptiveSFT/adaptivesft/models_v2.py:115`）。`psi` 的上限是資料裡最短的反應時間（`adaptiveSFT/adaptivesft/models_v2.py:100`）。
- 每一題的概似（在某一組參數下，出現這筆反應的可能性）由 `race_logp` 算（`adaptiveSFT/adaptivesft/models_v2.py:27-38`），在 `build_model` 裡接進模型（`adaptiveSFT/adaptivesft/models_v2.py:123`）。

---

## 5. 看到但沒有動的地方

只列出讀到的事實，沒有改任何東西。

1. 檔頭用的檔名是 `SFT_WM_nochange.py`，並提到姊妹檔 `SFT_WM_change.py`（`SFT_WM_nochange_EN.py:4`、`SFT_WM_nochange_EN.py:6-8`）。現在的檔名是 `SFT_WM_nochange_EN.py`；`SFT_WM_change.py` 只在 `archive/` 裡找到（這次用 `find` 查的）。
2. 檔頭寫主作業的 csv 可以給 `adaptive_vawm.analyze_vawm` 讀（`SFT_WM_nochange_EN.py:13`）；現在的模組名是 `adaptive_vawm_EN`（`SFT_WM_nochange_EN.py:59`）。
3. `study` 的說明文字寫「followed by 9 probes」（`SFT_WM_nochange_EN.py:125`）；`set_probes` 現在給 16 個（`SFT_WM_nochange_EN.py:414`）。
4. `run_calib_trial` 的說明文字寫「the 72 real trials」（`SFT_WM_nochange_EN.py:249`）；照現在的常數，正式題是 48 題（`SFT_WM_nochange_EN.py:303-305`，算法見 1.8）。
5. `PROBES_PER_SET = 16` 有定義（`SFT_WM_nochange_EN.py:45`），但檔案裡沒有別的地方用到這個名字（這次用 `grep` 查的）；16 這個數實際來自 `SFT_WM_nochange_EN.py:414` 的清單長度。
6. 機器人路徑匯入了 `norm`（`SFT_WM_nochange_EN.py:179`），檔案裡沒有別的地方用到（這次用 `grep` 查的）。
7. 顏色校準找不到指定距離的顏色時，探測色改成目標色（`SFT_WM_nochange_EN.py:266-267`），但 `is_match` 維持 `False`（`SFT_WM_nochange_EN.py:259`）。這一列會是 `is_match = 0`、`x = 0`，正確答案算 `n`（`SFT_WM_nochange_EN.py:293`），而且符合進擬合的條件（`SFT_WM_nochange_EN.py:349-350`）（推論）。
8. 聲音校準時 `fixed_cols` 已經把四格都填好（`SFT_WM_nochange_EN.py:322-326`），所以 `SFT_WM_nochange_EN.py:285-287` 的 `else` 在 `OTHER_TARGETS_CHANGE = False` 時走不到（推論）。
9. `probe_trial` 的時鐘在 `SFT_WM_nochange_EN.py:144` 歸零，之後才設定並播聲音（`SFT_WM_nochange_EN.py:145-146`）、才第一次畫出探測並翻頁（`SFT_WM_nochange_EN.py:149-150`）。所以反應時間的零點比探測真正出現在螢幕上早一點（推論；差多少沒有量）。
10. `--quick` 的效果沒有限定在 `--robot` 底下（`SFT_WM_nochange_EN.py:53-55`）；檔頭只寫了 `--robot --quick` 的用法（`SFT_WM_nochange_EN.py:8`）。
11. `NoiseMixer` 每次 `render` 都往 `self.log` 加一筆（`sft_noise.py:152`）；實驗程式只用了 `MIX.render` 的回傳值（`SFT_WM_nochange_EN.py:218`），沒有讀這份紀錄（這次用 `grep` 查的）。
12. `adaptive_vawm_EN.py` 開頭的說明寫校準用 `LNRMCalibrator` 或 `PsiCalibrator`，校準結果再產生 `stimuli/block1..6.csv`（`adaptive_vawm_EN.py:2`）。實驗程式沒有匯入這兩個校準器，也沒有匯入 `write_blocks`（`SFT_WM_nochange_EN.py:59-62`）。
13. `H_TARG_DEFAULT` / `L_TARG_DEFAULT` 的註解寫它們「recorded in the json」（`adaptive_vawm_EN.py:111-112`）。會把目標值寫進結果的是 `make_result` 的 `p_high` / `p_low`（`adaptive_vawm_EN.py:396`）；實驗程式自己組的結果裡沒有這兩個鍵（`SFT_WM_nochange_EN.py:357-360`）。
14. `delta_e` 和 `random_lab` 的說明文字引用 `colorpool.py` 的行號（`adaptive_vawm_EN.py:165`、`adaptive_vawm_EN.py:171`）；`colorpool.py` 只在 `archive/` 裡找到（這次用 `find` 查的）。
15. `to_model_units` 的說明文字講的是 α 和 α₂ 兩個參數（`adaptive_vawm_EN.py:333`）；實驗的擬合用 S 形曲線（`adaptive_vawm_EN.py:113`），那個模型的參數是 `slope`、`midpoint`（`adaptiveSFT/adaptivesft/models_v2.py:107-110`），α 和 α₂ 是另外兩種曲線的（`adaptiveSFT/adaptivesft/models_v2.py:102-104`）。
16. `sft_noise.py` 開頭說種子是「64-bit hash」（`sft_noise.py:11`），`seed_for` 的說明文字寫「63-bit seed」（`sft_noise.py:43`）；程式是 8 個位元組再右移一位（`sft_noise.py:45`）。
17. `PROGRAM_MAP.md` 把校準的正式題寫成 48 題（`PROGRAM_MAP.md:37`），和這次算的一致；和第 4 點的「72」不一致的是程式裡那句說明文字，不是這張表。
