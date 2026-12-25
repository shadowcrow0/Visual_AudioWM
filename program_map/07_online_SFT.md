# 07 線上 SFT 頁面（`online/sft_calib/`、`online/sft_main/`）與它的工具：內部結構

## 總覽

- 這是兩個在受試者瀏覽器裡跑的頁面，用 jsPsych 7（做線上心理實驗的 JavaScript 函式庫）寫成，放在 Pavlovia 上。內容是實驗室 SFT 腳本的兩段校準；`sft_main` 之後再接主作業。
- 一個專案資料夾裡，手寫的檔案是 `index.html`、`experiment.js`、`js/` 裡的 jsPsych 與三個外掛；它們只在 `sft_calib/` 裡改，產生器複製到 `sft_main/`（`make_sft_calib_stimuli.py:103-104`、`:361-362`）。
- 產生器寫的檔案：`conditions.json`（題目表，`make_sft_calib_stimuli.py:390-392`）、`stim/*.wav`（事先混好雜訊的聲音）、`js/sft_fit.js` 與 `js/sft_fit_wasm.js`（從 `online/sft_fit_wasm/` 寫進兩個資料夾，`:363-370`）。
- 別的工具寫的檔案：`bundles/`（`pack_stimuli.py` 把聲音包成 JSON）、`MANIFEST.sha256`（`check_pavlovia_deploy.py --write-manifest` 寫的上傳清單）。
- 一場的順序：載入題目表、聲音包、擬合模組 → 歡迎頁 → 全螢幕頁 → 三個是非題 → 耳機檢查 → 顏色校準（說明頁、30 題暖身、72 題正式、擬合）→ 休息頁 → 聲音校準（同樣四步）→（只有 `sft_main`）主作業：1 組練習 + 4 組，每組學習一次、接著 16 個探測 → 存檔 → 結束頁。
- 兩個專案的頁面程式完全相同（`diff -r` 沒有列出 `experiment.js`、`index.html`、`js/` 裡任何一個檔）。差別在題目表：`sft_main` 的 `conditions.json` 多一個 `dfp` 區塊。
- 頁面只看題目表有沒有 `dfp` 來決定要不要跑主作業（`experiment.js:207-209`、`experiment.js:592`）。
- 資料是每個探測一列。每個探測結束，頁面就把到目前為止的資料列傳到 Pavlovia；結束時再傳完整檔。
- 收到的檔案用 `pavlovia_to_sft_calib_csv.py` 轉成實驗室的格式；`fit_sft_calib.py` 可以離線再擬合一次，和頁面算的對照。

## 0. 檔案與引用的寫法

下面的引用都是「檔名:行號」，行號是現在工作目錄裡的檔案。短檔名對應的路徑：

| 短檔名 | 路徑 | 行數 |
|---|---|---|
| `experiment.js` | `online/sft_calib/experiment.js` | 619 |
| `index.html` | `online/sft_calib/index.html` | 50 |
| `sft_fit.js` | `online/sft_calib/js/sft_fit.js` | 137 |
| `make_sft_calib_stimuli.py` | `online/make_sft_calib_stimuli.py` | 421 |
| `pavlovia_to_sft_calib_csv.py` | `online/pavlovia_to_sft_calib_csv.py` | 252 |
| `fit_sft_calib.py` | `online/fit_sft_calib.py` | 109 |
| `sft_calib_browser_test.js` | `online/sft_calib_browser_test.js` | 185 |
| `sft_calib_robot.py` | `online/sft_calib_robot.py` | 41 |
| `pack_stimuli.py` | `online/pack_stimuli.py` | 59 |
| `SFT_WM_nochange_EN.py`、`adaptive_vawm_EN.py` | repo 根目錄（實驗室腳本與共用模組，別的文件負責） | |

- 沒有標記的句子是直接從程式碼讀到的。從程式碼推出來、但程式沒有直接寫的，句尾標「（推論）」。
- `PROGRAM_MAP.md` 裡「`online/sft_calib/experiment.js`」那張表和工具表的行號，這次逐一對過，全部和現在的檔案相符。
- SFT 的顏色距離是 ΔE76（CIELAB 裡的直線距離，`adaptive_vawm_EN.py:164` 的 `delta_e`；`adaptive_vawm_EN.py:109` 的註解也這樣寫）。

## 1. 兩個專案差在哪裡（`diff -r online/sft_calib online/sft_main` 的結果）

- 內容不同的檔案（四個）：
  - `conditions.json`：`diff` 只有兩段。第一段 `2,3c2,3`：第 2-3 行不同（`design`、`minutes`）。第二段 `4758a4759,10512`：`sft_main` 多出 5754 行，就是 `dfp` 區塊。其餘各行相同。
  - `bundles/index.json`：`sft_main` 多 `d1`–`d7` 七個項目。
  - `MANIFEST.sha256`：`sft_calib` 列 17 個檔，`sft_main` 列 24 個檔（多七個 `bundles/stim_d*.json`）。
  - `README.md`：各寫各的。
- 只在 `sft_main` 有：`bundles/stim_d1.json` … `stim_d7.json`、`stim/` 裡 610 個 `d_*.wav`（主作業的聲音）、`two_projects.png`。
- 只在 `sft_calib` 有：`session_v6.png`。
- 完全相同：`experiment.js`、`index.html`、`js/` 的七個檔、`stim/` 裡兩邊都有的 630 個檔、`bundles/stim_hp.json` 與 `stim_p1`–`p6.json`。
- 同一份程式怎麼決定跑不跑主作業：
  - `const D = cond.dfp || null`（`experiment.js:207`）。沒有 `dfp` 時 `dfpSets` 是空陣列（`experiment.js:208`）。
  - 主作業那一段包在 `if (dfpSets.length)` 裡（`experiment.js:592`）。
  - 同一個條件還決定三件小事：要不要載主作業的聲音包（`experiment.js:183`）、載入訊息寫 50 MB 還是 25 MB（`experiment.js:185`）、說明頁寫「Part x of 3」還是「of 2」（`experiment.js:210`）。
  - 檔頭註解說這個檔只在 `online/sft_calib/` 改（`experiment.js:8`）。

## 2. `experiment.js`（照檔案順序）

### 2.1 檔頭註解（`experiment.js:1-60`）

- 第 1-9 行：一支程式、兩個專案；資料夾是哪一個只看題目表。
- 第 11-17 行：題目表第 5 版起頁面自己做校準擬合；擬合跑不了時那個向度退回實驗室的暫用水準，資料裡的 `levels_source` 會寫明。
- 第 19-23 行：一題的時間（和實驗室相同）。
- 第 25-31 行：測試用的網址參數；連結不帶受試者代碼。
- 第 33-43 行：第 6 版加的三件事（全螢幕與縮放、每題上傳、Prolific）。
- 第 45-60 行：資料欄位的清單。

### 2.2 網址參數（`experiment.js:62-70`）

`params` 是網址問號後面那一串（`experiment.js:62`）。

| 參數 | 變數（行） | 改變什麼 |
|---|---|---|
| `skipcheck=1` | `SKIP_CHECK`（`:63`） | 不載 `hp` 聲音包（`:183`）；不檢查耳機音檔是否齊全（`:212`）；不排耳機檢查（`:438`） |
| `maxtrials=N` | `MAX_TRIALS`（`:64`） | 每個向度的暖身、正式各只取題目表的前 N 題（`:198`）；記在 `test_maxtrials`（`:219`） |
| `maxsets=N` | `MAX_SETS`（`:65`） | 主作業的組數。0：不載主作業聲音包（`:183`），`dfpSets` 變成空的。N：練習組取 `min(N, n_practice_sets)` 組（`:208`），正式組取前 N 組（`:209`）；記在 `test_maxsets`（`:219`） |
| `speed=K` | `SPEED`（`:66`，最小 1） | 凝視點、學習的顏色與聲音、回饋的時間除以 K（`:196`）；探測的長度與作答時限不變；記在 `test_speed`（`:220`） |
| `levels=a,b,c,d` | `FORCED_LEVELS`（`:67`） | 主作業改用這四個水準（顏色 H、顏色 L、聲音 H、聲音 L，`:550`）；擬合照跑照記；記在 `test_levels`（`:220`） |
| `order_seed=N` | `ORDER_SEED`（`:68`） | 校準題的順序（`:202`）與主作業每組探測的順序（`:571`）。沒給就抽一個 32 位元的亂數；記在 `order_seed`（`:218`） |

- `HP_PASS = 5`：耳機檢查要答對幾題才算通過（`experiment.js:69`）。這個數字寫在頁面裡，不在題目表裡。
- `onPavlovia`：Pavlovia 的外掛 `jsPsychPavlovia` 有沒有載到（`experiment.js:70`）。沒有載到就是本機模式。

### 2.3 Prolific 的參數與「離開頁面」的詢問（`experiment.js:71-81`）

- `PROLIFIC`：從網址讀 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID`，沒有就是空字串（`experiment.js:74`）。
- `FROM_PROLIFIC`：`PROLIFIC.pid` 不是空的（`experiment.js:75`）。
- `PROLIFIC_RETURN`：提早結束時加在最後一頁的一段字，請受試者回 Prolific 退回這次作答（`experiment.js:76`）。
- `leaving` 與一個 `beforeunload` 監聽（`experiment.js:80-81`）：`leaving` 是 `true` 時，攔下之後所有的 `beforeunload` 處理。用途寫在註解裡：Pavlovia 的外掛每次離開頁面都會問「要離開嗎」，資料存好、頁面自己要把人送走時不該再問（`experiment.js:77-79`）。`leaving` 只在送回 Prolific 的那一刻設成 `true`（`experiment.js:375`）。

### 2.4 小工具

- `fatal(what)`（`experiment.js:83-87`）
  - 收到：一段說明（可含 HTML）。
  - 做的事：把整個頁面換成「The test could not start.」加上這段說明，再丟出錯誤讓程式停下。
  - 誰呼叫：缺程式檔（`:93`）、檔案載不到（`:192`）、聲音不在聲音包裡（`:214`）。
- `LIBS` 與 `BROKEN`（`experiment.js:88-93`）
  - `LIBS`：四個函式庫檔與「它該定義的全域名稱存不存在」。
  - `BROKEN`：缺的檔名清單。jsPsych 本身缺的話只報它一個（`:91`）；另外檢查 `SftFit`（`js/sft_fit.js`）與 `SFT_FIT_WASM`（`js/sft_fit_wasm.js`）（`:92`）。
  - 清單不是空的就 `fatal`（`:93`）。
- `loadJson(name)`（`experiment.js:95-99`）
  - 收到：檔名。回傳：一個 Promise（之後才有結果的物件），結果是解析好的 JSON。
  - 分支：伺服器回的不是成功 → 錯誤訊息帶狀態碼（`:96`）；內容不是完整的 JSON → 訊息帶收到的字數（`:97`）；其他錯誤 → 訊息帶檔名（`:98`）。
- `shuffled(n, seed)`（`experiment.js:102-108`）
  - 收到：個數 n 與種子。回傳：0 到 n-1 的一個排列（陣列）。
  - 做法：mulberry32 亂數產生器加 Fisher-Yates 洗牌（`:101` 的註解、`:104`、`:106`）。同一個種子得到同一個順序。
- `participantId()`（`experiment.js:110-113`）
  - 回傳 `P` + 年月日 + `_` + 時分秒（受試者電腦的時間）。這是頁面自己產生的編號，不是受試者代碼。

### 2.5 外掛一：`SftProbePlugin`（探測這一步，`experiment.js:118-140`）

為什麼自己寫：jsPsych 內建的聲音外掛要嘛按鍵就結束（探測被切短），要嘛等滿整個時限；實驗室兩者都不是（`experiment.js:116-117`）。

- 參數（`experiment.js:138-140`）

  | 名稱 | 型別 | 預設 | 意思 |
  |---|---|---|---|
  | `color` | 字串 | 無 | 探測色塊的顏色（十六進位色碼） |
  | `audio` | 聲音 | 無 | 探測聲音的網址 |
  | `probe_ms` | 整數 | 1000 | 色塊留在畫面上多久 |
  | `window_ms` | 整數 | 3000 | 從探測出現起，最多等多久的按鍵 |

- `trial(display, trial)` 一步一步做的事
  1. 畫面換成一個舞台，中間一個色塊，底色是 `trial.color`（`:121`）。
  2. 用 `new Audio(trial.audio)` 建立聲音（`:123`）。
  3. 定義 `end()`（`:125-130`）：只會執行一次（`done`）；停聲音、取消按鍵監聽、清掉所有計時、清畫面，然後 `finishTrial`。
  4. 播聲音；播放被瀏覽器擋下時不讓這一步卡住（`:131`）。
  5. 開始聽按鍵：只收 `y`、`n`；反應時間用 `performance` 計時；只收第一個鍵；按住不放的鍵不算（`:132`）。
  6. 收到鍵時：記下 `resp`，再排一個計時，在「`probe_ms` 減掉反應時間」之後呼叫 `end`，最少 0（`:133`）。所以鍵比 `probe_ms` 早來，探測仍留滿 `probe_ms`；鍵比較晚來，立刻結束。
  7. `probe_ms` 到了：把色塊藏起來（`:134`）。
  8. `window_ms` 到了：呼叫 `end`（沒有按鍵也結束，`:135`）。
- 回傳的資料（`:129`）：`response`（`"y"`、`"n"`，沒按是 `null`）、`rt`（從探測出現起的毫秒數，四捨五入；沒按是 `null`）。
- 外掛名稱是 `"sft-probe"`（`:138`）。

### 2.6 外掛二：`SftWaitPlugin`（等到某件事結束才往下，`experiment.js:143-148`）

- 參數（`:147-148`）：`until`（一個函式，回傳 Promise 或一般的值；沒有預設）、`html`（等待時畫面上的內容，預設空字串）。
- `trial(display, trial)`（`:145`）：把畫面設成 `trial.html`；呼叫 `trial.until()`；它結束後 `finishTrial({})`。
- 回傳的資料：空物件。
- 名稱是 `"sft-wait"`（`:147`）。頁面只透過 `hold`（2.10）使用它。

### 2.7 建立 jsPsych（`experiment.js:150-170`）

- `PID = participantId()`（`:150`）；`window.__pid`（測試用，`:151`）。
- `hooks = { row, end, done }`（`:152`）：三個之後才填的函式。`row` 填在 `:357`（上傳），`end` 填在 `:308`（守衛收工），`done` 填在 `:372`（回 Prolific）。
- `DESIGN`：先設 `"sft_calib"`，題目表到了才改成它的 `design`（`:153`、`:182`）。
- `initJsPsych` 的兩個設定：
  - `on_data_update`：每寫入一列資料就呼叫 `hooks.row`（`:155`）。
  - `on_finish`（整場結束時，`:156-168`）：
    1. `hooks.end()`：守衛先收工（`:157`）。
    2. 還在全螢幕就離開全螢幕（`:158`）。
    3. 不在 Pavlovia 上時（`:159-166`）：把整份資料的 CSV 放進一個 `<pre id="jspsych-data">`（`:161`），再加一個下載連結，檔名 `<PID>_<DESIGN>.csv`（`:163-164`）。
    4. `hooks.done()`：回 Prolific（`:167`）。
- `window.jsPsychInstance`（測試用，`:170`）。

### 2.8 啟動：載入與檢查（`experiment.js:172-221`）

- 小函式
  - `SRC`：聲音檔名 → 瀏覽器內的網址（`:172`）。
  - `b64url(b64)`：把一段 base64 文字轉成 `audio/wav` 的 Blob 網址（`:173`）。
  - `snd(name)`：去掉開頭的 `stim/`，到 `SRC` 找；找不到就回原名（`:174`）。
  - `say(html)`：把頁面換成一行字（`:175`）；一開始顯示「Loading…」（`:176`）。
  - `b64bytes(b64)`：base64 → 位元組陣列，給擬合模組用（`:179`）。
  - `FIT`、`fitLoadError`：擬合模組與它載入失敗的訊息（`:180`）。
- 第一段：`loadJson("conditions.json")`（`:181-191`）
  1. `DESIGN = cond.design`（`:182`）。
  2. `parts`：要載的聲音包（`:183`）。沒有 `skipcheck` 時有 `hp`；一定有 `p1`–`p6`；題目表有 `dfp` 而且 `MAX_SETS` 不是 0 時，再加 `cond.dfp.bundle_groups` 的每個名稱。
  3. `tick()`：顯示「Loading the sounds: x of y files」（`:185-186`）。
  4. 擬合模組（`:188-189`）：先比對 `SFT_FIT_WASM.sha256` 和題目表的 `cond.fit.wasm_sha256`。不同 → 當成載入失敗。相同 → `SftFit.load(...)`，成功就存進 `FIT`。失敗時只把訊息的前 160 個字記在 `fitLoadError`，頁面照常往下（不是 `fatal`）。
  5. 同時載入每個 `bundles/stim_<名稱>.json`，每到一個就更新訊息（`:190`）。
- 任何一個檔載不到 → `fatal`（`:192`）。
- 第二段：全部到齊之後（`:193` 起，一直到檔尾）
  1. 每個聲音包的每一項轉成 Blob 網址存進 `SRC`（`:194`）。
  2. `T`：題目表 `timing_ms` 的副本（`:195`）；`fix`、`colour`、`sound`、`feedback` 四項除以 `SPEED`（`:196`）。
  3. `pick(dim, phase)`：題目表裡這個向度、這個階段的題；有 `maxtrials` 時只取前 N 題（`:198`）。
  4. `blocks`（`:199-203`）：兩個元素，順序固定是 `colour`、`audio`。每個是 `{ dim, warm, cal }`。
     - `warm`：暖身題，照題目表的順序。
     - `cal`：正式題，用 `shuffled(cal.length, ORDER_SEED + k)` 重排（k 是 0 或 1，`:202`）。
  5. `used`：兩段全部會用到的題（`:204`）。
  6. `D`、`dfpSets`（`:207-209`）：主作業要跑的組。先取 `block === 0` 的練習組，再取 `block === 1` 的正式組；組數見 2.2 的 `maxsets`。
  7. `N_PARTS`：有主作業是 3，沒有是 2（`:210`）。
  8. `want`：這一場會用到的所有聲音檔（`:211-212`）。校準每題三個檔（`file_s1`、`file_s2`、`file_probe`）；主作業每組兩個學習音，每個探測一個檔（`q.file`）或一整組檔（`q.files` 的所有值）；耳機檢查的音。
  9. `lost`：`want` 裡在 `SRC` 找不到的（`:213`）。有缺就 `fatal`，訊息帶缺幾個與第一個檔名（`:214`）。
  10. 清空頁面（`:215`）；`window.__hp`（測試用，`:216`）。
  11. 加到每一列資料的欄位（`:217-221`）：三個是非題的欄位先放空字串（`:217`）；`participant`、`id_source: "generated"`、`design`、`version`、`plan_seed`、`order_seed`（字串）、`snr_db`、四個 `test_*`、`user_agent`、三個 `prolific_*`。

### 2.9 顯示環境的紀錄（`experiment.js:222-234`）

只記錄，不擋人（`:222`）。註解說明：夜間濾光是系統在頁面畫好之後才加的，頁面看不到（`:223-224`）。

- `mq(q)`：問瀏覽器一個媒體查詢成不成立，回 1 或 0；瀏覽器不支援就回空字串（`:227`）。
- `probeStyle`：放一個畫面外的小方塊，底色設 `#7f4b9c`，再讀回瀏覽器算出來的顏色（`:228-229`）。
- 寫進每一列的欄位（`:231-234`）：

  | 欄位 | 內容 |
  |---|---|
  | `local_hour` | 當地時間，小時加分鐘/60 |
  | `tz_offset_min` | 時區差（分鐘） |
  | `forced_colors` | 強制色彩 / 高對比模式 |
  | `inverted_colors` | 反轉色彩 |
  | `prefers_dark` | 系統偏好深色 |
  | `color_gamut` | `rec2020`、`p3`、`srgb` 或空字串（由大到小，取第一個成立的） |
  | `style_probe` | 讀回來的顏色字串 |
  | `style_changed` | 讀回來的不是 `rgb(127,75,156)` 就是 1（有東西改了頁面的樣式） |

### 2.10 全螢幕與縮放的守衛（`experiment.js:236-321`）

設定來自題目表：`DISP = cond.display`（`:248`），有 `require_fullscreen`、`zoom_tolerance`、`poll_ms` 三項。

- `TXT`（`:249-256`）：這一節用到的字。`fs_gate`（全螢幕頁的說明）、`fs_button`（按鈕上的字）、`fs_lost` 與 `zoom_lost`（蓋板上的字）、`fs_unsupported`、`fb_void`（「Interrupted: this trial does not count」）、`saving`。
- `guard`（`:257`）：守衛的狀態。

  | 欄位 | 意思 |
  |---|---|
  | `armed` | 守衛啟動了沒 |
  | `active` | 現在是不是「出事中」（蓋板在上面） |
  | `shown` | 蓋板現在顯示的原因（`""`、`"fullscreen"`、`"zoom"`） |
  | `base` | 進全螢幕時記下的基準：`dpr`（裝置像素比）、`w`、`h` |
  | `fs_exits`、`zoom_events` | 離開全螢幕、看到縮放各幾次 |
  | `onTrip` | 剛出事時要呼叫的函式 |
  | `el`、`timer` | 蓋板的元素、定時檢查的計時器 |

- `inFs()`：現在是不是全螢幕（`:258`）。
- `askFs()`：要求進全螢幕；瀏覽器沒有這個功能或拒絕時不丟錯（`:259`）。
- `zoomSeen()`（`:260-265`）
  - 回傳：瀏覽器看得出來的縮放倍率，1 是 100 %。
  - 算法：視窗外框寬 ÷ 內部寬、外框高 ÷ 內部高（`:261-262`）。兩個都大於 1 取小的；兩個都小於 1 取大的；其他情況回 1（`:264`）。理由在註解：縮放會讓兩個方向一起變，側邊欄或工具列只變一個方向（`:263`）。
- `zoomBad()`（`:266-273`）
  - 回傳：空字串表示沒問題；否則是看到的東西。
  - 依序檢查：觸控板捏合的倍率和 1 差超過容許值 → `"pinch"`（`:268`）；`zoomSeen()` 和 1 差超過容許值 → `"zoom"`（`:269`）；裝置像素比和基準不同 → `"ratio"`（`:270`）；在全螢幕裡而視窗的寬或高和基準差超過 1 像素 → `"size"`（`:271`）。
  - 容許值是 `DISP.zoom_tolerance`（`:267`）。
- `showCover(why)`（`:274-284`）
  - 收到：`""`、`"fullscreen"` 或 `"zoom"`。設定 `guard.shown`（`:275`）。
  - 蓋板元素（`id="guard"`）不存在就建立，沒掛在頁面上就掛上去（`:276-277`）。
  - `why` 是空的：藏起蓋板、清空內容（`:278`）。
  - 否則：顯示文字（全螢幕用 `fs_lost`，其他用 `zoom_lost`）；原因是全螢幕時多一個「Go to full screen」按鈕（`:279-281`）。按鈕按下去：`askFs()`，200 毫秒後 `guardCheck()`（`:282-283`）。
  - 蓋板的樣子在 `index.html:40-42`：蓋滿整個視窗、黑底白字、疊在最上層。
- `guardCheck()`（`:285-297`）
  1. 守衛沒啟動就不做事（`:286`）。
  2. 算原因 `why`：要求全螢幕而現在不是 → `"fullscreen"`；否則 `zoomBad()` 有東西 → `"zoom"`；否則空（`:287-288`）。`zoomBad()` 的四種回傳在這裡都變成 `"zoom"`。
  3. 有原因而且之前不是出事中（`:289-293`）：`guard.active = true`；對應的計數加一；呼叫 `guard.onTrip(why)`。
  4. 原因和蓋板上的不同就 `showCover(why)`（`:294`）。
  5. 沒有原因就 `guard.active = false`（`:295`）。
  6. `window.__guard`（測試用，`:296`）。
- `guard.whenClear()`（`:298`）：回傳一個 Promise；每 100 毫秒看一次，`guard.active` 是 `false` 才結束。
- `armGuard()`（`:299-307`）：記下基準（`:300`）；`armed = true`（`:301`）；監聽全螢幕變化、視窗大小變化、`visualViewport` 的大小變化（`:302-304`）；每 `DISP.poll_ms` 毫秒檢查一次（`:305`）；立刻檢查一次（`:306`）。只被全螢幕頁呼叫（`:413`）。
- `hooks.end`（`:308`）：整場結束時關掉守衛、停計時器、藏蓋板。
- 鍵盤、滾輪、手勢（`:310-317`）
  - `keydown`：Ctrl 或 Cmd 加 `+`、`-`、`=`、`_` 被吃掉（`:312`）；Ctrl/Cmd+0 不攔（`:309` 的註解）。`guard.active` 時攔下所有按鍵，不讓它到作業（`:313`）。
  - `keyup`：`guard.active` 時同樣攔下（`:315`）。
  - Ctrl 加滾輪被吃掉（`:316`）；`gesturestart`、`gesturechange` 被吃掉（`:317`）。
- 一題什麼時候作廢（void）
  - `scope`（`:319`）：現在正在跑的那一題（主作業裡是那一次學習或那一個探測）；沒有題在跑時是 `null`。
  - `guard.onTrip`（`:320`）：出事的那一刻，如果 `scope` 存在而且還沒作廢，就把 `scope.void` 設成原因（`"fullscreen"` 或 `"zoom"`）。
  - `scope` 在每題開頭的等待步驟結束時建立（`:464`），在探測結束時寫進資料列並清掉（`:474`）。所以探測結束到下一題開始之間（回饋、說明頁）出事，不會讓任何一題作廢（推論）。
  - 作廢的題照樣跑完、照樣記錄（`:245-246` 的註解）；頁面的擬合不用它（`:490`）。離線的擬合（`fit_sft_calib.py:64`）與轉檔程式的摘要（`pavlovia_to_sft_calib_csv.py:234`）也跳過它。
- `hold(then)`（`:321`）
  - 收到：一個函式 `then`。回傳：一個 `SftWaitPlugin` 步驟，`until` 是 `guard.whenClear()`，畫面是空的，結束時呼叫 `then()`。
  - 用途：蓋板還在時，下一題不開始。放在每一題校準的開頭（`:464`）、主作業每組學習的開頭（`:565`）、每個探測的開頭（`:577`）。

### 2.11 每題上傳（`experiment.js:323-362`）

- `stamp`：這一場開始的時間字串（年-月-日_時h分.秒.毫秒，`:335`）。
- `saver`（`:336`）：`busy`（正在傳）、`dirty`（傳的途中又有新資料）、`ok` 與 `fail`（成功、失敗幾次）、`last_ms`（上一次花多久）、`last_rows`（上一次幾列）、`last_error`、`current`（目前這一次上傳的 Promise）、`key`（檔名）。
- `saverReady()`（`:337-341`）：回傳 `true` 或 `false`。下面全部成立才是 `true`：
  - 題目表的 `save.every_trial` 是真的，而且 Pavlovia 的外掛有載到（`:338`）；
  - 外掛的設定裡，這一場的狀態是 `OPEN`、實驗的狀態是 `RUNNING`、而且不是試跑（沒有 `__pilotToken`）（`:340`）。
- `saveNow()`（`:342-356`）
  1. `saverReady()` 不成立 → 直接回傳「沒傳」（`:343`）。
  2. 正在傳 → 把 `dirty` 設成 `true`，回傳目前那一次的 Promise（`:344`）。
  3. 否則開始傳：`busy = true`、`dirty = false`（`:345`）。
  4. 檔名只決定一次：`<實驗名>_<PID>_SESSION_<stamp>_trials.csv`（`:347`）。每次都用同一個名字。
  5. 內容：資料裡有 `task` 欄位的列（`:348`），轉成 CSV。凝視點、學習畫面那些列沒有 `task`，不在裡面（`:327-329` 的註解）。
  6. 用表單的 `key`（檔名）與 `value`（CSV）POST 到 Pavlovia 的 `.../api/v2/experiments/<專案編號>/sessions/<這一場的 token>/results`（`:349-351`）。
  7. 成功：`ok` 加一，記列數與花的毫秒（`:352`）。伺服器的回答裡有 `error` 也算失敗（`:352`）。
  8. 被拒絕或出錯：`fail` 加一，`last_error` 記訊息的前 120 個字（`:353`）。不停下這一場；下一個探測結束時會帶著全部的列再傳一次（`:334` 的註解）。
  9. 結束時 `busy = false`；途中有新資料（`dirty`）就再傳一次（`:354`）。
- 什麼時候傳：`hooks.row`（`:357`）。每寫入一列，如果它的 `task` 是 `sft_calib`、`sft_dfp` 或 `sft_fit`，就 `saveNow()`。是非題、耳機檢查那些列不會觸發上傳，但下一次上傳時會在檔案裡（它們有 `task`；`:327-328` 的註解也這樣列）。
- `window.__saver`（測試用，`:358`）。
- `stampRow(d, voided)`（`:360-362`）
  - 收到：一列資料 `d` 與作廢原因。做的事：把下面的欄位寫進 `d`。
  - `void`（原因，沒有就是空字串）、`fs_exits`、`zoom_events`、`zoom_seen`（三位小數）、`fullscreen`（1 或 0）、`device_pixel_ratio`、`viewport_w`、`viewport_h`、`save_ok`、`save_fail`、`save_last_ms`、`save_last_rows`、`save_last_error`。
  - 由探測步驟的 `on_finish` 呼叫（`:474`、`:586`）。jsPsych 先呼叫步驟的 `on_finish`，才呼叫 `on_data_update`；所以一列裡的 `save_*` 是「這一列自己被上傳之前」的數字（推論，依 `js/jspsych.js` 裡結束一步時的呼叫順序）。

### 2.12 回 Prolific（`experiment.js:364-377`）

- `PCODE`：題目表的 `prolific.completion_code`，沒有就是空字串（`:369`）。現在兩個題目表裡都是空字串（產生器的 `PROLIFIC_COMPLETION_CODE`，`make_sft_calib_stimuli.py:116`）。
- `prolificUrl`：`https://app.prolific.com/submissions/complete?cc=` 加上完成碼（`:370`）。
- `completed`：一開始是 `false`（`:371`）；結束頁開始時才設成 `true`（`:613`）。
- `hooks.done`（`:372-376`）：不是從 Prolific 來、或沒做完、或沒有完成碼 → 什麼都不做（`:373`）。否則記下 `window.__prolific`（測試用，`:374`），把 `leaving` 設成 `true` 並把頁面導到 `prolificUrl`；在 Pavlovia 上立刻導，本機等 1500 毫秒（`:375`）。
- `endEarly(html)`（`:377`）：提早結束整場，顯示 `html`；從 Prolific 來的人後面再加 `PROLIFIC_RETURN`。呼叫的地方：瀏覽器不能全螢幕（`:405`）、是非題答 no（`:431`）、耳機檢查沒過（`:456`）。提早結束的人 `completed` 仍是 `false`，不會被導回 Prolific。

### 2.13 時間表的開頭與畫面小函式（`experiment.js:379-393`）

- `timeline`：整場的步驟清單（`:379`）。
- 在 Pavlovia 上：第一步是外掛的 `init`（`:380`）。
- 預載聲音：`jsPsychPreload`，對象是 `want` 的每個檔（經過 `snd`），有進度條，最多等 600000 毫秒（`:381-382`）。
- `page(html)`：一頁字，按空白鍵繼續，之後空 300 毫秒（`:384`）。
- `still(html, ms)`：不收按鍵、顯示 `ms` 毫秒的畫面（`:385`）。
- `stage(inner)`：包一層 `<div class="stage">`（`:386`）；舞台是 600×300 像素，色塊 100×100，左、中、右三個位置（`index.html:30-32`）。
- `FIX`：舞台中間一個「+」（`:387`）。
- `nTotal = used.length`（`:388`）。
- 歡迎頁（`:390-393`）：寫明大約幾分鐘（`cond.minutes`）、母語是英語的人、有線耳機、安靜的地方、有鍵盤的電腦、先調好音量、不要改亮度或開夜間模式、會用全螢幕。

### 2.14 全螢幕頁（`experiment.js:395-423`）

一個不收按鍵的步驟，資料列的 `task` 是 `"fsgate"`（`:399`）。畫面：`TXT.fs_gate` 的說明、一個按鈕（`id="fs-go"`）、一行訊息（`id="fs-msg"`）（`:400`）。

`on_load`（畫面出現時）做的事：

1. 題目表要求全螢幕而瀏覽器沒有這個功能 → `endEarly`（`:404-406`）。
2. 定義 `pass()`（`:407-418`）：
   - 已經通過，或要求全螢幕而現在不是 → 不做事（`:408`）。
   - `zoomBad()` 有東西 → 在訊息那一行顯示 `zoom_lost` 的字，不通過（`:410`）。
   - 否則通過：停掉定時檢查（`:411`），等 400 毫秒（`:412`、`:417`；視窗要一點時間才長到全螢幕，`:397-398` 的註解），然後：
     - `armGuard()`（`:413`）；
     - 加到每一列的欄位：`fs_gate_ms`（這一頁花多久）、`fs_gate_clicks`（按了幾次按鈕）、`dpr_start`、`screen_w`、`screen_h`（`:414`）；
     - 結束這一步，這一列多一個 `zoom_seen`（`:416`）。
3. 按鈕按下去：點擊數加一，`askFs()`，之後 `pass()`（`:419`）。
4. 每 300 毫秒也跑一次 `pass()`（`:420`）：用別的方法進了全螢幕，或縮放調回來了，也能通過。
5. `window.__fsgate`：按鈕的中心座標（測試用，`:421-422`）。

### 2.15 三個是非題（`experiment.js:425-436`）

- `ask(name, html, sorry)`（`:428-431`）
  - 收到：欄位名、問題、答 no 時顯示的話。回傳：一個步驟，只收 `y`、`n`，資料列是 `task: "screen"`、`question: name`，之後空 300 毫秒。
  - `on_finish`：答案是 `y` 嗎；把 `name` 這個欄位（1 或 0）加到每一列（`:430`）；不是 `y` → `endEarly`，顯示 `sorry` 與「Nothing has been recorded.」（`:431`）。
- 三題依序是：
  1. `native_english`：英語是不是母語（`:432`）。
  2. `wired_headphones`：是不是戴有線耳機（`:433`）。
  3. `night_light_off`：請受試者現在關掉夜間濾光或藍光濾鏡（文字裡列了 Windows 的 Night light、Mac 的 Night Shift 與 True Tone、f.lux 這類程式），並回答是不是都關了（`:436`）。這是受試者自己報告的，頁面無法檢查（`:434-435` 的註解）。

### 2.16 耳機檢查（`experiment.js:438-457`，有 `skipcheck=1` 時整段不排）

- 說明頁（`:439-441`）：三個音裡有一個比較小聲，按 1、2、3 選最小聲的。
- 題目表的 `headphone_check` 每一題（`:442-448`）：
  - 三個音各一步：播完就結束，不收按鍵，畫面上顯示 1、2、3，之後空 300 毫秒（`:443-444`）。
  - 問題一步：收 `1`、`2`、`3`；資料列有 `task: "hpcheck"`、`trial`、`answer`、`kinds`（`:445-446`）；`on_finish` 算 `correct`（`:447`）；之後空 400 毫秒。
- 結果頁（`:449-456`）：
  - 算答對幾題 `n`；把 `hp_correct`、`hp_pass`（`n >= HP_PASS` 是 1）加到每一列（`:451-452`）。
  - 通過 → 顯示通過，按空白鍵繼續（`:453`）。沒通過 → 顯示答對幾題，請戴好耳機後重新載入（`:454`）；按空白鍵後 `endEarly("Thank you.")`（`:456`）。

### 2.17 `pushTrial(t, k, feedback)`：把一題校準排進時間表（`experiment.js:460-479`）

- 收到：`t`（題目表的一題）、`k`（它在這個階段的位置，從 0 起）、`feedback`（要不要回饋）。沒有回傳值；往 `timeline` 加步驟。
- `base`（`:461-463`）：探測那一列會帶的欄位。

  | 欄位 | 內容 |
  |---|---|
  | `task` | `"sft_calib"` |
  | `phase`、`dim` | `warmup` 或 `calib`；`colour` 或 `audio` |
  | `trial` | `k + 1`：這一題在這個階段的第幾個 |
  | `row` | 題目表裡的列號（決定聲音檔與雜訊種子） |
  | `is_match`、`x_planned`、`x`、`other`、`answer_same`、`which` | 題目表原樣（意思見第 4 節） |
  | `c1`、`c2`、`probe_col` | 兩個學習的顏色、探測的顏色 |
  | `snd_s1`、`snd_s2`、`probe_snd` | 三個聲音的原始檔名 |
  | `seed_s1`、`seed_s2`、`seed_probe` | 三個雜訊種子，轉成字串 |

- 排進去的步驟：

  | 順序 | 步驟 | 長度 | 來源 | 行 |
  |---|---|---|---|---|
  | 1 | `hold`：等蓋板消失；結束時 `scope = { void: "" }`（這一題從這裡開始） | 沒有固定長度 | | `:464` |
  | 2 | 凝視點「+」 | `T.fix` = 300 ms ÷ `SPEED` | `timing_ms.fix` | `:465` |
  | 3 | 左邊色塊，顏色 `t.c1` | `T.colour` = 1000 ms ÷ `SPEED` | `timing_ms.colour` | `:466` |
  | 4 | 右邊色塊，顏色 `t.c2` | 同上 | 同上 | `:467` |
  | 5 | 聲音 1（`t.file_s1`），畫面是空的舞台，不收按鍵 | `T.sound` = 1000 ms ÷ `SPEED` | `timing_ms.sound` | `:468-469` |
  | 6 | 聲音 2（`t.file_s2`） | 同上 | 同上 | `:468-469` |
  | 7 | 凝視點「+」 | `T.fix` | | `:470` |
  | 8 | 探測（`SftProbePlugin`）：中間色塊 `t.probe_col` + 聲音 `t.file_probe` | 色塊 `T.probe` = 1000 ms；時限 `T.window` = 3000 ms（都不受 `SPEED` 影響） | `timing_ms.probe`、`timing_ms.window` | `:471` |
  | 9 | 回饋（只有 `feedback` 是真的時候） | `T.feedback` = 800 ms ÷ `SPEED` | `timing_ms.feedback` | `:475-478` |

  - 這些毫秒數寫在產生器裡（`make_sft_calib_stimuli.py:380`）；其中作答時限來自實驗室腳本的 `RESP_WINDOW`（`SFT_WM_nochange_EN.py:47`）。
- 作答時限：從探測出現起 3000 毫秒，收 `y` 或 `n`。探測一定留滿 1000 毫秒；鍵在 1000 毫秒之後才來，按下就結束；3000 毫秒沒按也結束（2.5）。
- 探測步驟的 `on_start`：設 `window.__probe`（測試用，`:472`）。
- 探測步驟的 `on_finish`（`:473-474`）：
  - `d.key = d.response`。
  - `d.correct`：沒按是 `null`；否則「按 `y`」和「`answer_same` 是 1」一致就是 1，不一致是 0。
  - `stampRow(d, scope && scope.void)`：寫進作廢原因與顯示、上傳的狀態。
  - `scope = null`。
- 回饋（`:476-478`）：取最後一列 `sft_calib` 的資料。作廢 → `TXT.fb_void`；沒按 → 「No response」；答對 → 「Correct」；答錯 → 「Wrong」。
- 一題探測列最後有的欄位：`base` 的全部 + `response`、`rt`（外掛給的）+ `key`、`correct` + `stampRow` 的欄位 + 加到每一列的那些（2.8、2.9、2.14、2.15、2.16）。

### 2.18 `runFit(dim)` 與 `pushFit(dim)`：頁面上的校準擬合（`experiment.js:481-509`）

- 準備
  - `PROV = cond.levels_provisional`（`:486`）：實驗室的暫用水準。
  - `LV`（`:487`）：兩個向度目前的 H 與 L。一開始是暫用水準，`source` 是 `"provisional: not fitted"`。
- `runFit(dim)`（`:488-507`）
  - 收到：`"colour"` 或 `"audio"`。回傳：一個物件 `out`（就是擬合那一列的資料）。
  1. `rows`：這個向度所有正式校準的探測列（`:489`）。
  2. `use`：進入擬合的題（`:490`）。條件全部要成立：
     - 沒有作廢（`!r.void`）；
     - 另一個向度是學過的那一個（`other === "T"`）；
     - 不是「相同」題（`!r.is_match`）；
     - 有按鍵（`key !== null`）；
     - 反應時間（秒）在 `cond.rt_min_s` 與 `cond.rt_max_s` 之間（現在是 0.15 與 3.0）。
  3. `same`：算誤報率用的題（`:491`）：沒有作廢、`other === "T"`、是「相同」題、有按鍵。
  4. `out` 的起始值（`:492-493`）：`task: "sft_fit"`、`dim`、`n_void`（作廢幾題）、`n_used`（`use` 的題數）、`false_alarm`（`same` 裡按 `n` 的比例；`same` 是空的就是 `null`）、`high` 與 `low`（先放 `LV[dim]` 現在的值）、`in_range: null`、`warnings: "[]"`、`extra: "{}"`、`source: ""`、`fit_ms: null`。
  5. 嘗試擬合（`:495-500`）：
     - 模組沒載到 → 丟錯，訊息帶 `fitLoadError`（`:496`）。
     - `use` 少於 6 題，或全部答對、或全部答錯 → 丟錯「too few usable trials」（`:497`）。
     - 呼叫 `FIT.fitPoints(...)`（`:498-499`），傳進去的東西：`xs`（每題的 `x`）、`rts`（反應時間，秒）、`corrects`、`dim`、`levels`（`cond.levels[dim]`，測過的六個水準）、以及題目表 `fit` 裡的 `tune`、`draws`、`chains`、`target_accept`、`plateau`、`seed`。
     - 回來的 `res`：`high`、`low`、`in_range`、`warnings`、`extra`。寫進 `out`：`in_range` 變成 1 或 0，`warnings` 與 `extra` 變成 JSON 字串，`source: "fit"`（`:500`）。
  6. 丟錯時（`:501-503`）：`out.source = "provisional: " + 訊息的前 160 個字`；`high`、`low` 維持暫用水準。
  7. `fit_ms`：花了幾毫秒（`:504`）。
  8. `LV[dim] = { high, low, source }`（`:505`）：主作業之後從這裡拿水準。
- L 與 H 怎麼來：`fitPoints` 回傳的 `low` 是 50 % 點、`high` 是到頂點，由後驗中位數經過 `pointsFromSummary` 的規則得到（第 5 節）。
- `pushFit(dim)`（`:508-509`）：排進一個不收按鍵的步驟，畫面是「Calculating… this takes a few seconds. Please wait.」。畫面出現後等 80 毫秒（讓字先畫出來），執行 `runFit(dim)`，把結果放進 `window.__fit[dim]`（測試用），用 `out` 當這一步的資料結束。
- 存下來的東西：一列 `task = "sft_fit"` 的資料，欄位就是 `out`（`dim`、`n_void`、`n_used`、`false_alarm`、`high`、`low`、`in_range`、`warnings`、`extra`、`source`、`fit_ms`）。這一列寫入時也觸發一次上傳（`:357`）。

### 2.19 兩段校準的結構（`experiment.js:511-525`）

`blocks.forEach((b, bi) => ...)`，先顏色後聲音。每一段：

1. 說明頁（`:513-519`）：標題「Part {bi+1} of {N_PARTS}: colour / sound」與正式題數；一題怎麼進行；問題「Did this colour AND this sound both appear a moment ago?」；Y = 兩個都出現過，N = 至少一個不同；先幾題有回饋的練習、再幾題沒有回饋；「Answer as quickly and as accurately as you can.」；每一題都要按 Y 或 N。按空白鍵開始。
2. 暖身：`b.warm` 的每一題 `pushTrial(t, k, true)`（有回饋，`:520`）。
3. 一頁「Practice done. From now on there is no feedback.」（`:521`）。
4. 正式：`b.cal` 的每一題 `pushTrial(t, k, false)`（沒有回饋，`:522`）。
5. `pushFit(b.dim)`（`:523`）。
6. 只有第一段之後：一頁「Part 1 is done. Take a short break if you like.」（`:524`）。

題與題之間沒有另外的頁面（`:60` 的註解）。完整的題數是每段 30 題暖身 + 72 題正式（第 4 節）。

### 2.20 主作業（題目表有 `dfp` 才有，`experiment.js:527-606`）

一組 = 學習一次（兩個顏色、兩個聲音），接著 16 個探測。探測的顏色與聲音各有三種：A（學過的那個）、H（差很多）、L（差一點）（`:528-530`）。

- `nearest(values, x)`（`:536`）
  - 收到：一串數字與一個數字。回傳：最接近 `x` 的那一個的位置；一樣近時取前面的。
- `resolveSet(st, lv)`（`:537-546`）：照這個人的 H / L，決定一組的十二個刺激。
  - 收到：`st`（題目表的一組）、`lv`（`de_h`、`de_l`、`dp_h`、`dp_l` 四個水準）。回傳：物件 `out`。
  - 先放四個學習項目：`color1_target`、`color2_target`、`audio1_target_file`、`audio2_target_file`（`:538`）。
  - 對兩個學習項目（i = 1、2）、兩個水準（H、L）各做一次（`:539`）：
    - 顏色：`j = nearest(cond.dfp.de_grid, de)`，在顏色差的格點（6.0 到 70.0，每 0.5 一格，ΔE76）裡找最接近這個水準的一格（`:540`）。`color{i}_{H|L}` 是這一組的顏色表 `color{i}_grid` 的第 j 個；`color{i}_{H|L}_de` 是表裡實際的顏色差 `color{i}_grid_de[j]`（`:541`）。
    - 聲音：在 `audio{i}_foils`（每項是 [干擾子音, d′, 原始檔名]）裡找 d′ 最接近這個水準的一項（`:542`）。`audio{i}_{H|L}_foil` 是子音、`_dprime` 是它的 d′、`_file` 是原始檔名（`:543`）。
- `RES`、`DFP_LV`（`:547`）與 `resolved(si)`（`:548-556`）
  - 收到：組的位置 `si`。回傳：那一組 `resolveSet` 的結果。
  - 第一次被呼叫時才決定水準（`:549-554`）：
    - 有 `levels=` 參數 → 用那四個數字，`source` 是 `"test: levels given in the link"`（`:550`）。
    - 否則 → 用 `LV`（兩次擬合的結果，或退回的暫用水準），`source` 是 `"colour <來源>; sound <來源>"`（`:551`）。
    - 對 `dfpSets` 的每一組算一次存進 `RES`（`:552`）；`window.__dfp`（測試用，`:553`）。
  - 第一次呼叫發生在主作業第一個探測開始時（那時兩次擬合都做完了）（推論：`resolved` 只在探測步驟的參數函式與 `on_finish` 裡被呼叫，`:574`、`:584`）。
- `SET_KEYS`（`:557-558`）：一組的十二個刺激欄位名（兩個顏色、兩個聲音，各有 target、H、L）。
- `lastDfp()`（`:559`）：最後一列 `sft_dfp` 的資料（回饋用）。
- `pushSet(st, si)`（`:560-591`）：把一組排進時間表。
  - 收到：`st`（一組）、`si`（它在 `dfpSets` 裡的位置）。
  - `fb = st.block === 0`：練習組才有回饋（`:561`）。
  - `common`（`:562`）：每個探測列都帶的欄位：`task: "sft_dfp"`、`block`、`set`、`snd_seed_s1`、`snd_seed_s2`（字串）。
  - `studyVoid`（`:564`）：學習期間有沒有被打斷。
  - 學習的步驟：

    | 順序 | 步驟 | 長度 | 行 |
    |---|---|---|---|
    | 1 | `hold`：等蓋板消失；結束時 `scope = { void: "" }`、`studyVoid = ""`、設 `window.__study`（測試用） | | `:565` |
    | 2 | 凝視點 | `T.fix` | `:566` |
    | 3 | 左邊色塊 `st.color1_target` | `T.colour` | `:567` |
    | 4 | 右邊色塊 `st.color2_target` | `T.colour` | `:568` |
    | 5、6 | 聲音 `st.file_s1`、`st.file_s2` | 各 `T.sound` | `:569-570` |

  - 16 個探測：題目表的順序用 `shuffled(st.probes.length, ORDER_SEED + 100 + si)` 重排（`:571`）。對每個探測 `q`（重排後的位置 `k`）：
    - `i`：聲音是第幾個學習項目的（`q.snd_key` 的第 6 個字）；`lev = q.snd_level`；`ci`：顏色是第幾個學習項目的（`:573`）。
    - `shown()`（`:574-576`）：這個人在這個探測實際看到、聽到的東西。
      - `targetCol = R[q.col_key]`、`targetAud = R[q.snd_key]`；
      - `probe_file`：聲音是 A → `q.file`；不是 A → `q.files[這個人選到的干擾子音]`；
      - `col_de`：顏色是 A → 0；否則是選到的那一格的實際顏色差；
      - `snd_dprime`：聲音是 A → 0；否則是選到的干擾子音的 d′。
    - 步驟：

      | 順序 | 步驟 | 長度 | 行 |
      |---|---|---|---|
      | 1 | `hold`：等蓋板消失。第一個探測（`k === 0`）先把學習期間的作廢原因存進 `studyVoid`，清掉 `window.__study`；然後 `scope = { void: "" }` | | `:577` |
      | 2 | 凝視點 | `T.fix` | `:578` |
      | 3 | 探測（`SftProbePlugin`）：`color` 與 `audio` 是函式，這一步開始時才算（推論），取 `shown()` 的顏色與檔案 | 色塊 `T.probe`、時限 `T.window` | `:579` |
      | 4 | 回饋（只有練習組） | `T.feedback` | `:587-589` |

    - 探測列一開始帶的欄位（`:580-581`）：`probe`（這一組裡第幾個，`k + 1`）、`plan_probe`（題目表裡的編號）、`condition`、`cond_name`、`col_level`、`snd_level`、`answer_same`、`snd_seed_probe`（字串），加上 `common`。
    - `on_start`：設 `window.__probe`（測試用，`:582`）。
    - `on_finish`（`:583-586`）：
      - `key`、`correct`：算法和校準相同（`:583`）。
      - 十二個 `SET_KEYS` 欄位，從 `resolved(si)` 抄進來；再加 `shown()` 的五個欄位（`:584`）。
      - `dfp_de_h`、`dfp_de_l`、`dfp_dp_h`、`dfp_dp_l`、`levels_source`（`:585`）。
      - `stampRow(d, (scope && scope.void) || studyVoid)`：探測自己被打斷，或這一組的學習被打斷，都算作廢；`void_study` 是學習被打斷時為 1（`:586`）。所以學習被打斷，這一組 16 個探測全部作廢（`:563` 的註解）。
    - 回饋的字和校準相同（`:589`）。
- 組裝（`:592-606`）
  1. `nPrac`、`nMain`：練習組數、正式組數（`:593`）。
  2. 說明頁（`:594-599`）：「Part 2 is done. Take a short break if you like.」；「Part 3 of 3: the main task」與組數；每組先記兩個顏色、兩個聲音，再連續回答 `D.probes_per_set` 個問題；全部和剛才學的一樣按 Y，有任何不同按 N；有練習組時加一句「Feedback is shown during practice only.」。
  3. 對每一組（`:600-605`）：遇到第一個正式組之前，插一頁（`:601-603`）。有練習組時寫「Practice done. From now on there is no feedback.」，沒有時寫「There is no feedback in this part.」；再加「Answer as quickly and as accurately as you can.」。然後 `pushSet(st, si)`（`:604`）。
- 現在的題目表：1 組練習（`block` 0）+ 4 組正式（`block` 1），每組 16 個探測。

### 2.21 存檔與結束頁（`experiment.js:608-619`）

- 只在 Pavlovia 上才有的兩步：
  1. 「Saving the data. Please do not close this window.」（`:609-610`）：等 `saver.current`（最後一次每題上傳）結束才往下；這一列記 `save_ok`、`save_fail`。
  2. 外掛的 `finish`，帶 `participantId: PID`（`:611`）：由外掛傳完整檔並關閉這一場（`:608` 的註解）。
- 結束頁（`:613-616`）：不收按鍵。從 Prolific 來的人顯示 3000 毫秒，其他人 1500 毫秒。開始時 `completed = true`（`:613`）。
  - 字：「That is the end of the test. Thank you very much!」（`:614`）。
  - 從 Prolific 來而且有完成碼 → 加一句「會帶你回 Prolific」與連結（`:615`）。
  - 從 Prolific 來而沒有完成碼 → 「Your Prolific ID has been recorded. You can close this window and go back to Prolific.」（`:616`）。
- `window.__nTrials = nTotal`（測試用，`:617`）；`jsPsych.run(timeline)`（`:618`）。
- 時間表跑完後，jsPsych 呼叫 2.7 的 `on_finish`：本機模式在這裡給下載連結，從 Prolific 來的人在這裡被導回去。

### 2.22 測試用的掛鉤（`window.__*`）

頁面留給測試程式看的變數，不影響受試者：`__pid`（`:151`）、`jsPsychInstance`（`:170`）、`__hp`（`:216`）、`__guard`（`:296`）、`__saver`（`:358`）、`__prolific`（`:374`）、`__fsgate`（`:415`、`:422`）、`__probe`（`:472`、`:582`）、`__fit`（`:509`）、`__dfp`（`:553`）、`__study`（`:565`、`:577`）、`__nTrials`（`:617`）。

## 3. `index.html`（50 行）

- 載入順序（`index.html:10-22`）：
  1. `js/jspsych.js`，再三個外掛：`plugin-html-keyboard-response.js`、`plugin-audio-keyboard-response.js`、`plugin-preload.js`（`:10`、`:12`、`:14`、`:16`）。
  2. 每個檔後面有一行檢查（`:11`、`:13`、`:15`、`:17`）：它該定義的全域名稱不存在，就改從 unpkg 載同一個版本（jsPsych 7.3.4、外掛 1.1.3），並帶 `integrity` 雜湊值，內容不符瀏覽器不收。
  3. `js/sft_fit.js`、`js/sft_fit_wasm.js`（`:19-20`）：擬合。沒有備援來源；缺了由 `experiment.js:92-93` 報錯。
  4. Pavlovia 的外掛，從 `lib.pavlovia.org` 載；載不到只在主控台寫一行，頁面進本機模式（`:22`）。
- 樣式（`index.html:24-45`）：黑底白字（`:25`）；字 22 像素（`:26`）；舞台與色塊的位置（`:30-32`；註解說對應實驗室 100 像素的方塊放在 x = -200、0、+200，`:29`）；凝視點（`:33-34`）；`pre#jspsych-data` 不顯示（`:36`）；錯誤頁（`:37-38`）；蓋板 `#guard`（`:40-42`）；全螢幕按鈕（`:43`）；`touch-action: none`（`:44`）。
- 最後載入 `experiment.js`（`:48`）。

## 4. 題目表 `conditions.json` 與 `bundles/`

### 4.1 最上層的鍵

| 鍵 | 現在的值或形狀 | 頁面在哪裡用 |
|---|---|---|
| `design` | `"sft_calib"` 或 `"sft_main"` | `experiment.js:182`、`:218` |
| `minutes` | 25 或 30 | 歡迎頁（`:390`） |
| `prolific` | `{ completion_code: "" }` | `:369` |
| `version` | 7 | 記進資料（`:218`） |
| `built` | 建立日期 | 頁面沒有讀 |
| `plan_seed` | 20261206 | 記進資料（`:218`） |
| `snr_db` | 0.0 | 記進資料（`:219`） |
| `display` | `require_fullscreen`、`zoom_tolerance`（0.02）、`poll_ms`（400） | 守衛（`:248`） |
| `save` | `{ every_trial: true }` | `:338` |
| `n_warmup`、`n_warmup_lab`、`n_per_level`、`n_per_level_lab` | 30、10、8、5 | 頁面沒有讀 |
| `levels` | `colour`：六個顏色差（ΔE76）；`audio`：六個 d′ | 傳給擬合（`:498`） |
| `timing_ms` | `fix` 300、`colour` 1000、`sound` 1000、`probe` 1000、`window` 3000、`feedback` 800 | `:195` |
| `rt_min_s`、`rt_max_s` | 0.15、3.0 | 擬合的篩選（`:490`） |
| `trials` | 204 題的陣列 | `:198` |
| `fit` | `tune`、`draws`、`chains`、`target_accept`、`plateau`、`seed`、`wasm_sha256` | `:188`、`:499` |
| `levels_provisional` | `de_h` 30、`de_l` 6、`dp_h` 4.3、`dp_l` 1.0 | `:486` |
| `dfp` | 只有 `sft_main` 有（4.3） | `:207` |
| `headphone_check` | 6 題的陣列 | `:212`、`:442` |

### 4.2 `trials` 的一題

- 204 題 = 兩個向度 ×（30 題暖身 + 72 題正式）。每個向度的 72 題是：48 題「不同」（六個水準各 8 題）、16 題「相同」、8 題填充題（另一個向度不同，H、L 各 4 題）。暖身是「相同」與最容易的水準交替，各 15 題。（這些數字是用 `python3 -c` 讀 `conditions.json` 數出來的。）
- 欄位：

  | 欄位 | 內容 |
  |---|---|
  | `dim` | `colour` 或 `audio`：這一題校準哪個向度 |
  | `phase`、`row` | `warmup` 或 `calib`；在那個階段裡的列號（從 1 起） |
  | `is_match` | 1：探測和學過的完全相同 |
  | `x_planned` | 計畫的水準；「相同」題是 `null` |
  | `x` | 實際的差：顏色是 ΔE76，聲音是 d′；「相同」題是 0 |
  | `other` | 另一個向度：`T` 學過的那個、`H` 或 `L` 換成暫用水準的干擾（填充題） |
  | `answer_same` | 1：正確答案是 Y（`is_match` 而且 `other` 是 `T`） |
  | `which` | 探測問的是第幾個學習項目（0 或 1） |
  | `c1`、`c2`、`probe_col` | 色碼 |
  | `snd_s1`、`snd_s2`、`probe_snd` | 原始音檔（`stimuli/...`） |
  | `seed_s1`、`seed_s2`、`seed_probe` | 雜訊種子（字串） |
  | `file_s1`、`file_s2`、`file_probe` | 混好雜訊的檔（`stim/...`） |

### 4.3 `dfp`（只有 `sft_main`）

- `de_grid`：129 個顏色差，6.0 到 70.0，每 0.5 一格（ΔE76）。
- `n_practice_sets` 1、`n_sets` 4、`probes_per_set` 16。
- `conditions`：條件編號（0–17）→ 實驗室的標籤（AA、HA、LA、AH、AL、HH、LH、HL、LL）。頁面沒有讀這一項。
- `bundle_groups`：聲音包名稱（`d1`–`d7`）→ 檔名清單（共 610 個檔）。頁面只用它的名稱（`experiment.js:183`）。
- `sets`：5 組。一組的欄位：
  - `block`（0 練習、1 正式）、`set`（組號）；
  - `color1_target`、`color2_target`（色碼）；`audio1_target_file`、`audio2_target_file`（原始音檔）；
  - `color1_grid`、`color2_grid`：各 129 個色碼，對應 `de_grid` 的每一格；`color1_grid_de`、`color2_grid_de`：每一格實際的顏色差；
  - `audio1_foils`、`audio2_foils`：各 14 項，每項 [干擾子音, d′, 原始音檔]；
  - `snd_seed_s1`、`snd_seed_s2`（字串）；`file_s1`、`file_s2`（混好的學習音）；
  - `probes`：16 個探測。
- 一個探測的欄位：`probe`（編號）、`condition`、`cond_name`、`col_key` 與 `snd_key`（這個探測顯示一組裡的哪一個刺激，例如 `color2_L`、`audio1_target_file`）、`col_level` 與 `snd_level`（A / H / L）、`answer_same`、`snd_seed_probe`；聲音是 A 時有 `file`（一個檔），不是 A 時有 `files`（14 個子音各一個檔）。
- 四個正式組合計：AA 16 個，HA、LA、AH、AL 各 8 個，HH、LH、HL、LL 各 4 個（讀檔數出來的）。

### 4.4 `headphone_check` 的一題

`trial`（題號）、`files`（三個音檔）、`answer`（最小聲的是第幾個）、`kinds`（三個音的種類：`normal`、`quiet`、`antiphase` 的某個順序）。

### 4.5 `bundles/`

- `stim_<名稱>.json`：一個物件，檔名 → 那個 wav 檔的 base64 文字。頁面載入後轉成 Blob 網址（`experiment.js:194`）。
- `index.json`：每個聲音包的 `file`、`n`（幾個檔）、`mb`（大小）。頁面沒有讀它（推論：`experiment.js` 裡沒有出現這個檔名）。
- 兩個專案都有 `hp`（18 個檔）與 `p1`–`p6`（各 102 個檔 = 34 題 × 3 個檔）；`sft_main` 另有 `d1`–`d7`（前六個各 100 個檔，第七個 10 個檔）。
- 由 `pack_stimuli.py` 寫：SFT 的校準一定分成六包（`pack_stimuli.py:29-32`）；有 `dfp` 時照題目表的 `bundle_groups` 再分（`pack_stimuli.py:33-34`）。

## 5. `js/sft_fit.js`：擬合的 JavaScript 這一側（137 行）

實際的計算在 WebAssembly 模組裡（別的文件負責）。這個檔只做三件事：載入模組、把資料搬進去再把摘要搬出來、照實驗室的規則把摘要變成 L 與 H（`sft_fit.js:3-7`）。兩個專案資料夾裡的這個檔和 `online/sft_fit_wasm/sft_fit.js` 內容相同（`cmp` 比對過）。

- 外殼（`sft_fit.js:20-23`）：瀏覽器裡是 `window.SftFit`，node 裡是 `module.exports`。
- 常數
  - `DEFAULTS`（`:26`）：`tune` 1000、`draws` 1000、`chains` 4、`target_accept` 0.95、`plateau` 0.9、`seed` 42。
  - `UNITS`（`:27`）：顏色除以 10、聲音不變，換成模型的單位。
  - `PARAMS`（`:28`）：一次抽樣裡七個參數的順序。
  - `OUT`（`:29-31`）：模組回傳的 24 個數字的名稱。
  - `toModel`、`fromModel`（`:33-34`）：刺激單位和模型單位互換。
- `pointsFromSummary(s, dim, levels, nUsed)`（`sft_fit.js:40-69`）
  - 收到：摘要 `s`（模型單位）、向度、測過的水準、用了幾題。回傳：`{ high, low, in_range, warnings, extra }`（`:68`）。
  - 警告，照這個順序加進去：
    1. 多數抽樣的 `b0 ≥ 0`（`frac_b0_ge0 > 0.5`，`:47`）；否則多數抽樣到頂也不到 50 %（`frac_never_50 > 0.5`，`:48`）。
    2. 到頂點、50 % 點各自有超過 5 % 的抽樣無解（`:49-51`）。
  - L 與 H 怎麼來：
    1. `low` = 50 % 點的中位數、`high` = 到頂點的中位數，都換回刺激單位（`:53`）。
    2. `low` 不是有限的數 → 加警告，`low` 設成最低的水準（`:54`）。`high` 不是有限的數 → 加警告，`high` 設成最高的水準（`:55`）。
    3. `in_range` = 最低水準 ≤ `low` < `high` ≤ 最高水準（`:56`）。
    4. 不在範圍內（`:57-61`）：加警告；兩個都夾回最低、最高水準之間；夾完如果 `low >= high`，`high` 設成最高水準。
  - `extra`（`:62-67`）：`method`、`rule`、50 % 點與到頂點的中位數、90 % 區間、無解比例、參數 `b0` / `slope` / `midpoint` / `A`、`varZ`、`divergences`、`n_used`。
- `load(source)`（`sft_fit.js:71-134`）
  - 收到：一個網址，或模組的位元組。回傳（Promise）：`{ fitRaw, fitPoints, logp, PARAMS, OUT, DEFAULTS }`（`:133`）。
  - 是網址就先下載（`:73-77`）。
  - 給模組四個它需要的系統函式（`:80-85`）：沒有環境變數、寫出去的東西丟掉、模組要求結束時丟錯。
  - 建立模組（`:86`），拿到記憶體（`:88`），有 `_initialize` 就呼叫（`:89`）。
  - `put(values)`：在模組的記憶體裡要一塊空間，把數字放進去，回傳位置（`:91`）。
- `fitRaw(x, rt, correct, opt)`（`sft_fit.js:94-110`）：模型單位的擬合。
  - 檢查：三個陣列一樣長、至少 2 題（`:97`）；反應時間都大於 0、`correct` 只有 0 或 1（`:98`）。不符就丟錯。
  - 把三個陣列放進模組，另要一塊放結果的空間（`:99`）。
  - 呼叫模組的 `sft_fit`，參數依序是三個陣列的位置、題數、`tune`、`draws`、`chains`、`target_accept`、`seed`、`plateau`、結果的位置（`:101`）。
  - 讀回 24 個數字（`:103`），釋放空間（`:104`）。
  - 模組回的狀態不是 0 → 丟錯「the sampler could not run on these trials」（`:105`）。
  - 回傳：照 `OUT` 的名稱排好的摘要，加上 `seconds` 與 `settings`（`:106-107`）；`opt.keepDraws` 時再帶所有抽樣（`:108`）。
- `logp(x, rt, correct, theta)`（`sft_fit.js:113-119`）：在一個參數點上算對數後驗密度與梯度，回傳 `{ logp, grad }`。用來和 PyMC 對照模型（`:112` 的註解）；頁面沒有用到（推論：`experiment.js` 只呼叫 `fitPoints`，`experiment.js:498`）。
- `fitPoints(args)`（`sft_fit.js:122-131`）：頁面呼叫的那一個。
  - `args.dim` 不是 `colour` 或 `audio` → 丟錯（`:123-124`）。
  - `xs` 換成模型單位後呼叫 `fitRaw`（`:125`）。
  - `pointsFromSummary(s, dim, levels, 題數)`（`:126`）。
  - `extra` 再加：`engine`、`rhat_max`、`gradient_evals`、`fit_seconds`、`fit_kw`（`:127-128`）。
  - 回傳 `pointsFromSummary` 的結果（`:130`）。
- 檔尾對外的東西（`:136`）：`load`、`pointsFromSummary`、`DEFAULTS`、`UNITS`、`PARAMS`、`OUT`。

## 6. 產生器 `online/make_sft_calib_stimuli.py`（421 行）

跑一次寫兩個專案資料夾（`make_sft_calib_stimuli.py:1-14`）。

### 6.1 設定（`:73-119`）

| 名稱 | 值 | 行 |
|---|---|---|
| `N_WARMUP_ONLINE` | 30（實驗室 10） | `:73` |
| `N_PER_LEVEL_ONLINE` | 8（實驗室 5） | `:74` |
| `PLAN_SEED` | 20261206 | `:75` |
| `DE_GRID_STEP` | 0.5 | `:93` |
| `DFP_FILES_PER_BUNDLE` | 100 | `:94` |
| `N_DFP_PRACTICE_SETS`、`N_DFP_SETS` | 1、4 | `:95-96` |
| `DFP_SEED` | `PLAN_SEED + 2` | `:98` |
| `OUT_CALIB`、`OUT_MAIN`、`STIM` | 兩個資料夾；聲音先全部混在 `sft_main/stim` | `:100-102` |
| `PAGE_FILES` | 從 `sft_calib` 複製到 `sft_main` 的七個檔 | `:103-104` |
| `MINUTES` | `sft_calib` 25、`sft_main` 30 | `:105` |
| `REQUIRE_FULLSCREEN`、`ZOOM_TOLERANCE`、`GUARD_POLL_MS` | `True`、0.02、400 | `:108-110` |
| `SAVE_EVERY_TRIAL` | `True` | `:111` |
| `PROLIFIC_COMPLETION_CODE` | 兩個專案都是空字串 | `:116` |
| `WANTED` | 要從實驗室腳本讀的 16 個名稱 | `:118-119` |

### 6.2 怎麼讀實驗室腳本的設定：`lab_constants()`（`:122-140`）

- 實驗室腳本一匯入就會開視窗，所以不能匯入；改成讀檔（`:31-32`）。
- 做法：把 `SFT_WM_nochange_EN.py` 解析成語法樹，只看最外層的指派敘述（`:126-128`）；左邊的名稱（單一名稱或一組名稱）有任何一個在 `WANTED` 裡才處理（`:129-132`）；右邊在沒有內建函式的環境裡求值（`:133`）；每個名稱只留第一次指派的值，也就是 `if QUICK:` 改寫之前的值（`:134-136`）。
- 有名稱沒讀到 → 停下並列出（`:137-139`）。
- 結果放在 `K`（`:143`）。另外載入 d′ 表 `DPRIME`（`:144`）與子音清單 `CONSONANTS`（`:145`）。
- 擬合的設定另外由 `fit_sft_calib.lab_header()` 讀（`:371`）。
- 水準、說話者、顏色與聲音的函式直接從 `adaptive_vawm_EN.py` 匯入（`:70-71`）。

### 6.3 校準的題目表

- `two_targets(rng)`（`:148-154`）：抽兩個目標顏色（第二個避開第一個）、兩個不同的子音、兩個說話者。回傳六個值。
- `calib_trial(rng, dim, x, other, fixed, fixed_cols, tag)`（`:157-203`）：照實驗室 `run_calib_trial` 的寫法做一題。
  - 收到：亂數產生器、向度、水準 `x`（`None` 表示「相同」題）、`other`（T / H / L）、固定的目標、固定的填充顏色、種子用的標籤。回傳：題目表的一列（還沒有 `phase`、`row`、`file_*`）。
  - 先抽一次目標（`:160`）。`OTHER_TARGETS_CHANGE` 是假的時候（現在是 `False`，`SFT_WM_nochange_EN.py:48`）：校準顏色時聲音用固定的，校準聲音時顏色用固定的（`make_sft_calib_stimuli.py:161-165`）。
  - `which`：問第幾個項目（`:166`）。`is_match = x is None`（`:169`）；`answer_same = is_match and other == "T"`（`:170`）。
  - 顏色向度（`:171-183`）：
    - 探測顏色：「相同」題用目標色；否則 `find_colour_at(目標, x, rng)` 找一個相距 x 的顏色，找不到就用目標色（`:172-177`）。
    - `x_actual = delta_e(目標, 探測)`（實際的 ΔE76，`:178`）。
    - 探測聲音：`other` 是 `T` 用目標的聲音；否則用暫用的 d′ 水準（`PROV_DPRIME_H` 或 `_L`）找干擾子音（`:180-183`）。
  - 聲音向度（`:184-197`）：
    - 干擾子音：「相同」題用目標子音、d′ = 0；否則 `foil_for` 找 d′ 最接近 x 的子音，避開兩個學習的子音（`:185-188`）。`x_actual = audio_x(d′)`（`:189`）。
    - 探測顏色：`other` 是 `T` 用目標色（`:191-192`）；否則用事先算好的固定填充色（`:193-194`），沒有就現找一個（`:195-197`）。
  - 三個聲音的種子：`sft_noise.seed_for(*tag, slot)`（`:199`）。
  - 回傳的欄位見 4.2（`:200-203`）；種子存成字串，因為瀏覽器會把 64 位元整數四捨五入（`:203` 的註解）。
- `dim_plan(rng, dim)`（`:284-307`）：一個向度的暖身與正式題。
  - 暖身：（相同，T）與（最容易的水準，T）交替，共 `N_WARMUP_ONLINE` 題（`:287-288`）。
  - 正式：每個水準 `N_PER_LEVEL_ONLINE` 題（`:289`）；「相同」題的數量由 `P_MATCH` 算（`:290`）；填充題 `N_FILLER` 題，H、L 各半，水準從六個水準加「相同」裡抽（`:291`）；洗牌（`:293`）。
  - `fixed = two_targets(rng)`（`:294`）；聲音向度另外算四個固定的填充顏色（兩個目標 × H / L 的暫用顏色差，`:295-300`）。
  - 每一題呼叫 `calib_trial`，標籤是（階段, 向度, 列號），再補上 `phase` 與 `row`（`:301-306`）。

### 6.4 主作業的題目表

- `de_grid()`（`:206-210`）：顏色差的格點。下限是最低校準水準與暫用 L 兩者較小的；上限是最高校準水準；每 `DE_GRID_STEP` 一格。
- `study_set(rng)`（`:213-232`）：一組的學習項目，以及任何水準可能選到的所有干擾。
  - 重抽目標（最多 200 次），直到兩個目標色在格點的每一格都找得到色域內的顏色（`:218-224`）。
  - 四個學習項目（`:225-226`）。
  - 每個學習項目（`:227-231`）：`color{i}_grid`（每格的色碼）、`color{i}_grid_de`（每格實際的 ΔE76，三位小數）、`audio{i}_foils`（d′ 表裡這個子音的所有干擾子音，去掉兩個學習的子音，保持表的順序）。
- `check_resolve(sets)`（`:235-249`）：把轉檔程式的 `resolve_set` 和實驗室的 `foil_for` 比對。對每一組、從最低到最高聲音水準取 83 個 d′、兩個學習項目，選到的干擾子音與 d′ 必須相同；不同就停下。
- `set_probes(rng)`（`:252-257`）：一組 16 個探測的條件編號。AA 四個、四種單一干擾各兩個、四種雙重干擾各一個；每個從兩個學習項目裡隨機挑一個（`:254-255`）；洗牌（`:256`）。
- `dfp_plan(rng)`（`:260-281`）
  - 回傳：暫用水準 `lv`（`:265`）與所有的組。
  - 練習（`block` 0，`N_DFP_PRACTICE_SETS` 組）與正式（`block` 1，`N_DFP_SETS` 組）（`:267-268`）。
  - 每一組：`study_set`（`:269`）；加上 `block`、`set`、兩個學習音的種子 `seed_for("study", block, 組號, "s1" | "s2")`（`:270`）。
  - 每個探測（`:272-279`）：從實驗室的 `COND` 取標籤、`col_key`、`snd_key`（`:273`）；`level(key)`：欄位名結尾是 target 的是 A，否則是最後一個字母 H 或 L（`:277`）；`answer_same` 只有 AA 是 1；探測音的種子 `seed_for("probe", block, 組號, 探測編號)`（`:278-279`）。

### 6.5 `main()`：寫出什麼（`:310-417`）

1. 檢查雜訊的前後留白是 150 / 100 毫秒（`:311-312`）；`SND_SNR_DB` 不能是 `None`（`:313-315`）。
2. 清空 `sft_main/stim`（`:316-318`）。
3. 校準題目：`rng = default_rng(PLAN_SEED)`，先顏色再聲音（`:319-320`）。
4. 混校準的聲音（`:322-329`）：每題三個檔，檔名 `<階段的第一個字母>_<向度>_<列號兩位數>_<s1|s2|probe>.wav`（`:324`）；`sft_noise.rebuild(原始檔, snr, 種子, 路徑)`（`:326`）；把 `file_<slot>` 寫回那一題（`:327`）。
5. 主作業：`dfp_plan(default_rng(DFP_SEED))`（`:331`）；`check_resolve`（`:332`）。
6. 混主作業的聲音（`:335-351`）：每組兩個學習音 `d_b<block>_s<組號>_s1.wav`、`_s2.wav`（`:343-345`）；探測的聲音是 A → 一個檔 `..._p<編號>.wav`（`:348-349`）；不是 A → 每個可能的干擾子音一個檔 `..._p<編號>_<子音>.wav`，全部用這個探測自己的種子（`:350-351`）。
7. `dfp_groups`：主作業的檔每 100 個一包，名稱 `d1`、`d2` …（`:352`）。
8. 擬合模組（`:354-370`）：讀 `online/sft_fit_wasm/sft_fit.wasm`，算 SHA-256，和旁邊的 `.sha256` 檔不符就停下（`:356-359`）；把 `PAGE_FILES` 從 `sft_calib` 複製到 `sft_main`（`:361-362`）；在兩個資料夾各寫 `js/sft_fit.js`（從 `online/sft_fit_wasm/sft_fit.js` 抄，`:364-365`）與 `js/sft_fit_wasm.js`（雜湊值 + 模組的 base64，`:366-370`）。
9. 擬合的設定（`:371-373`）：實驗室 `FIT_KW` 的 `tune`、`draws`、`chains`、`target_accept`；`plateau = CALIB_PLATEAU`；`seed = 42`；`wasm_sha256`。
10. 耳機檢查的音（`:374-375`）：用 `make_snr_pilot_stimuli.py` 的 `headphone_check`，亂數種子 `PLAN_SEED + 1`，寫進 `sft_main/stim`。
11. 兩個題目表共用的部分 `common`（`:377-382`）：`version=7`、`built`、`plan_seed`、`snr_db`、`display`、`save`、四個題數、`levels`、`timing_ms`（`:380`）、`rt_min_s` / `rt_max_s`、`trials`、`fit`、`levels_provisional`。
12. `dfp`（`:383-384`）。
13. 完成碼只能是字母與數字，否則停下（`:385-387`）。
14. 兩個題目表（`:388-389`）：`sft_calib` = `design`、`minutes`、`prolific`、`common`、`headphone_check`；`sft_main` 多一個 `dfp`。各寫進自己的 `conditions.json`（`:390-392`）。
15. `sft_calib/stim`：清空後，把校準的聲音與耳機音從 `sft_main/stim` 複製過來（`:394-399`）。
16. 印出摘要：每個向度的題數（`:400-405`）、主作業的組數與檔數（`:406-414`）、總檔數與大小（`:415-417`）。

## 7. 轉檔 `online/pavlovia_to_sft_calib_csv.py`（252 行）

用法：`python online/pavlovia_to_sft_calib_csv.py <檔>.csv --id 代碼 [--force]`（`:5`）。受試者代碼在這裡給（`:12-13`）。

- 常數：`DESIGNS`（`:36`）；`COLS`（校準輸出的欄位，最後一個是 `void`，`:37-39`）；`SET_KEYS`（`:41-42`）；`MAIN_COLS`（主作業輸出的欄位，`:43-48`）。
- `nearest(values, x)`（`:51-57`）：和頁面的 `nearest` 同一個規則。
- `resolve_set(st, grid, lv)`（`:60-72`）：和頁面的 `resolveSet` 同一個規則，用 Python 寫。產生器的 `check_resolve` 與下面的 `convert_main` 都用它。
- `val(v)`（`:174-176`）：`None`、空字串、字串 `"null"` 都當成沒有值。
- `convert(path, pid, force)`（`:179-242`）：主流程。
  1. 讀 `task == "sft_calib"` 的列（`:180-181`）；沒有就停下（`:182-183`）。
  2. `design` 不是兩個專案之一就停下（`:184-186`）；讀那個專案的 `conditions.json`（`:187`）。
  3. 每一列和題目表比對（`:190-195`）：用（階段, 向度, 列號）找題目表的那一題；三個種子、三個原始音檔要相同。只要有不符的，全部不轉並停下（`:204-206`）。
  4. 只留 `phase == "calib"` 的列（`:196-197`）；反應時間從毫秒換成秒（`:201`）；每列加 `row` 與 `void`（`:203`）。
  5. 排序：先顏色後聲音，再照 `trial`（`:207`）。
  6. 寫 `data/<代碼>_simple_calib_trials.csv`（`:213`）；已有內容不同的同名檔而沒有 `--force` 就停下（`:214-216`）。
  7. 印摘要：專案、頁面的編號、順序種子、是每題上傳的檔還是完整檔（看檔名結尾是不是 `_trials.csv`，`:221`）（`:222-223`）；Prolific 的三個值（有的話，`:224-225`）；離開全螢幕、看到縮放、作廢的題數、上傳成功與失敗的次數（`:227-229`）；每個向度的暖身正確數、沒按的題數、誤報、各水準的正確數（`:230-239`）。摘要裡的 `use` 與 `same` 都不含作廢的題（`:234-235`）。
  8. `convert_fits`（`:240`）、`convert_main`（`:241`）。
- `convert_fits(path, pid, force)`（`:75-107`）：頁面的擬合 → `data/<代碼>_simple_calib_browser.json`。
  - 讀 `task == "sft_fit"` 的列；沒有就回 `None`（`:78-81`）。
  - `info`（`:82-88`）：代碼、在哪裡擬合的、專案、頁面的編號、題目表版本；`screening`（三個是非題）；`display`（顯示環境的欄位）；`prolific`。
  - 每個向度一項（`:89-97`）：`high`、`low`、`in_range`、`false_alarm`、`n_used`、`n_void`、`fit_seconds`（毫秒換成秒）、`warnings`、`source`、`extra`；聲音向度另把 H / L 抄成 `dprime_high` / `dprime_low`。
  - 印一行結果（`:98-100`）；已有內容不同的同名檔而沒有 `--force` 就停下（`:103-104`）。
- `convert_main(path, pid, plan, force)`（`:110-171`）：主作業 → `data/<代碼>_simple_main_online.csv`。
  - 讀 `task == "sft_dfp"` 的列；沒有就回 `None`（`:114-117`）。有這種列而題目表沒有 `dfp` → 停下（`:118-119`）。
  - 每一列的檢查（`:124-135`）：找到題目表的那一組與那個探測；用這一列寫的四個水準重算 `resolve_set`；十二個刺激、`targetCol` / `targetAud` / `probe_file`、三個種子、`col_level` / `snd_level` / `condition` 都要和重算的相同。有不符的 → 不寫主作業的檔並停下（`:152-153`）；這時校準的檔與擬合的檔已經寫好了（推論：`convert` 裡寫檔在 `:217-218`、`convert_fits` 在 `:240`，都在 `convert_main` 的 `:241` 之前）。
  - 輸出的列（`:141-150`）：實驗室主作業檔的欄位，加上線上才有的（`plan_probe`、`col_level`、`snd_level`、`levels`、四個水準、`levels_source`、`col_de`、`snd_dprime`、`probe_file`、`void`、`void_study`）；按鍵與反應時間放在 `ResponseBox.keys`、`ResponseBox.rt`（秒）。
  - 印摘要（`:163-170`）：作廢的探測不算進各配對的統計（`:164`）；九種配對各印「答對 / 有作答 / 出現」。
- 命令列（`:245-252`）：沒有 `--id` 或沒有檔案就印說明並停下；可以一次給多個檔。

## 8. 離線擬合 `online/fit_sft_calib.py`（109 行）

用法：`python online/fit_sft_calib.py --id 代碼 [--quick] [--out 路徑] [--force]`（`:3`）。讀 `data/<代碼>_simple_calib_trials.csv`，寫 `data/<代碼>_simple_calib.json`（`:5-6`）。

- `lab_header()`（`:39-54`）：從實驗室腳本讀 `RT_MIN`、`RT_MAX` 與兩個 `FIT_KW`（第一個是正式的，第二個是 `QUICK` 的）。讀不到就停下（`:51-52`）。產生器也用它（`make_sft_calib_stimuli.py:371`）。
- `num(v)`（`:57-58`）：空的變 `None`，否則轉成數字。
- `fit_dim(rows, dim, K, fit_kw)`（`:61-76`）
  - 先去掉作廢的列（`:64`）。
  - `use`：這個向度、`other == "T"`、不是「相同」題、有按鍵、反應時間在 `RT_MIN` 與 `RT_MAX` 之間（`:65-66`）。和頁面 `runFit` 的篩選相同（`experiment.js:490`）。
  - 呼叫 `adaptive_vawm_EN.fit_points`（PyMC 的擬合，`:68`）。
  - 誤報率：「相同」題裡按 `n` 的比例（`:69`）。
  - 回傳：`dim`、`high`、`low`、`in_range`、`false_alarm`、`n_used`、`fit_seconds`、`warnings`、`extra`（`:70-72`）；聲音向度加 `dprime_high` / `dprime_low`（`:73-75`）。
- 主程式（`:79-109`）：讀檔（`:86-90`）；載入完整的 `adaptivesft` 套件（`:91`）；`--quick` 用第二組設定（`:92`）；兩個向度各擬合一次並印結果（`:96-100`）；輸出路徑（`--quick` 時檔名加 `_quick`，`:101-102`）；已有同名檔而沒有 `--force` 就停下（`:105-106`）。

## 9. 模擬受試者

### 9.1 `online/sft_calib_browser_test.js`（185 行）

用法：`node online/sft_calib_browser_test.js [輸出.csv] [額外的網址參數] [answers.json] [--dir=sft_main] [--opt='{...}']`（`:3`）。

- 準備（`:33-43`）：讀參數；`project` 預設 `sft_calib`（`:37`）；`OPT` 的預設值（`:39`）；`PRO` 是編出來的 Prolific 參數（`:40`）；`freePort` 要一個空的連接埠（`:43`）。
- 啟動（`:46-53`）：用 `python3 -m http.server` 在本機送出專案資料夾（`:47`）；開無頭的 Chromium，視窗 1366×768，允許自動播放（`:51`）；不用模擬的視窗大小（`:52`，理由在 `:49-50`）。
- Pavlovia（`:57-90`）
  - 沒有 `pavlovia` 選項：擋掉 `lib.pavlovia.org`，頁面進本機模式（`:58`）。
  - 有：送出 `tests/fixtures/` 裡外掛的副本（`:70`）；假的 `config.json`（`:71`）；假的伺服器（`:72-87`）回應開場（`:75`）、上傳（`:76-84`，每次上傳都記錄；`failuploads` 指定的那幾次故意拒絕，`:79-81`）、關場（`:85`）。
- Prolific（`:92-98`）：`app.prolific.com` 的請求由假頁面回應並記下網址（`:94`）；`prolific` 是字串時，給頁面的題目表換上那個完成碼（檔案不動，`:95-98`）。
- 主迴圈（`:103-154`），每 25 毫秒一圈（`:153`）：
  - 頁面出現 `#jspsych-data` 就結束（`:104`）；Pavlovia 模式下關場後結束（`:105`）。
  - 看到蓋板的按鈕就點（`:106`）。
  - 從頁面讀目前的步驟與掛鉤（`:107-111`）。
  - 全螢幕頁：在 `__fsgate` 的座標點一下（`:112-114`）。
  - 主作業的學習：`fsexit_study` 指定的那幾組，離開全螢幕再點蓋板回來（`:115-120`）。
  - 探測（`:121-146`）：`fsexit` 指定的離開全螢幕（`:126-129`）；`zoom` 指定的把裝置像素比改成 1.25 再改回來（`:130-137`）；有 `answers.json` 而且有這一題 → 在它的時間按它的鍵，時間不到 2950 毫秒才按（`:138-140`）；否則第 25 的倍數個不按，其餘在 300 毫秒按鍵，第 7 的倍數個按錯（`:141-144`）。
  - 其他步驟（`:147-152`）：收空白鍵的按空白；是非題按 `y`（`answer_no` 指定的那一題按 `n`）；耳機檢查按題目表的答案。
- 收尾（`:155-184`）：取 CSV（`:155`）；從頁面取探測數、作廢數、全螢幕與上傳的數字（`:157-161`）；Pavlovia 模式寫 `<輸出>.uploads.json` 與 `..._trials.csv`（`:162-171`）；寫輸出檔（`:172`）；Prolific 模式等頁面離開並寫 `<輸出>.prolific.json`（`:173-178`）；印摘要（`:179-182`）；有頁面錯誤就以失敗結束（`:184`）。

### 9.2 `online/sft_calib_robot.py`（41 行）

用法：`python online/sft_calib_robot.py [--seed 1] [--out answers.json]`（`:3`）。替 `online/sft_calib/conditions.json` 的每一題校準算出一個答案（`:29`）。

- 填充題（`other` 不是 `T`）：10 % 按 `y`，其餘按 `n`，時間 0.9 秒（`:30-31`）。
- 「相同」題：10 % 按 `n`，其餘按 `y`，時間 0.8 秒（`:32-33`）。
- 「不同」題：水準換成模型單位後，從對數常態競賽模型抽一次，得到按鍵與時間（`:34-37`）。
- 輸出：以 `<階段>_<向度>_<列號>` 為鍵的 JSON，每項有 `key` 與 `rt_ms`（`:38-39`）；這個鍵和測試程式組出來的探測編號相同（`sft_calib_browser_test.js:122`）。主作業的探測沒有答案，測試程式用預設的答法（`sft_calib_browser_test.js:138`）。
- 最後印答案數、時間範圍、超過 3 秒的有幾個（`:40-41`）。

## 10. 看到但沒有動的地方

只列出來，沒有改任何檔案。

1. `sft_fit.js:13`：註解寫顏色的 `xs` 單位是「dE00」。SFT 的顏色距離是 ΔE76（`adaptive_vawm_EN.py:109`、`adaptive_vawm_EN.py:164`）。
2. `sft_fit.js:121`：註解寫「pointsFromSummary below」，但那個函式在上面（`sft_fit.js:40`）。
3. `experiment.js:8` 與產生器的說明（`make_sft_calib_stimuli.py:16-17`）說頁面程式（`experiment.js`、`index.html`、`js/`）的來源在 `online/sft_calib/`。但 `js/sft_fit.js` 與 `js/sft_fit_wasm.js` 不在 `PAGE_FILES` 裡（`make_sft_calib_stimuli.py:103-104`）；每次建置時兩個資料夾的這兩個檔都從 `online/sft_fit_wasm/` 重寫（`make_sft_calib_stimuli.py:363-370`）。所以在 `sft_calib/js/sft_fit.js` 裡做的修改會被下一次建置蓋掉（推論）。
4. `experiment.js:425`：註解寫「Two requirements」，下面實際排了三個 `ask`（`experiment.js:432`、`:433`、`:436`）；檔頭寫的是三個（`experiment.js:45`）。
5. `experiment.js:58-59`：檔頭列擬合那一列的欄位時沒有 `n_void`，程式有寫（`experiment.js:492`）。`experiment.js:52-57` 列主作業的欄位時沒有 `void_study`，程式有寫（`experiment.js:586`）。
6. `experiment.js:484`：註解說擬合「takes about a second」；畫面上的字是「this takes a few seconds」（`experiment.js:508`）。
7. `experiment.js:37`、`experiment.js:323`：註解寫「after every answered probe」才上傳。程式是每一列探測資料寫入就上傳，不管有沒有按鍵（`experiment.js:357`）。
8. `experiment.js:327-328`：註解列出每題上傳的檔裡有哪些列（是非題、耳機檢查、探測、擬合）。全螢幕頁那一列也有 `task`（`"fsgate"`，`experiment.js:399`），照 `experiment.js:348` 的篩選也會在檔裡（推論）。
9. `experiment.js:1-60`：檔頭有第 5 版、第 6 版的說明，沒有第 7 版；題目表現在是第 7 版（`make_sft_calib_stimuli.py:377`）。
10. `pavlovia_to_sft_calib_csv.py:7-9`：說明文字列輸出欄位時寫到 `row` 為止，沒有 `void`；`COLS` 裡有（`pavlovia_to_sft_calib_csv.py:39`）。
11. `experiment.js:69`：耳機檢查的通過門檻 `HP_PASS = 5` 寫在頁面裡；題數（6）來自題目表（`experiment.js:439`）。兩個數字不在同一個地方。
12. `sft_calib_robot.py:24`：沒有給 `--out` 時，答案檔預設寫進 `online/sft_calib/robot_answers.json`，也就是專案資料夾裡面。
13. `experiment.js:388`、`experiment.js:617`：`nTotal`（`window.__nTrials`）只算校準的題數，不含主作業的探測。
14. `make_sft_calib_stimuli.py:119`：`WANTED` 裡有 `N_PRACTICE_SETS`，所以 `lab_constants()` 會把它讀出來；但這個檔裡沒有任何地方用到 `K["N_PRACTICE_SETS"]`，線上的練習組數是另一個常數 `N_DFP_PRACTICE_SETS`（`make_sft_calib_stimuli.py:95`）。
