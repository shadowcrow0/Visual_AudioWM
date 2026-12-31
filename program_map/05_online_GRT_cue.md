# 05 線上 GRT 校準頁（有提示）：程式內部結構

寫法說明：

- 行號都是目前工作檔的行號。檔名縮寫：`experiment.js` = `online/grt_calib/experiment.js`；`index.html` = `online/grt_calib/index.html`；`psi.js` = `online/grt_calib/psi.js`；`make_grt_calib_stimuli.py`、`pavlovia_to_grt_calib_csv.py`、`grt_calib_browser_test.js`、`pack_stimuli.py` 都在 `online/` 底下。
- 沒有標記的句子是「程式碼字面寫的」。從程式碼推出來的結論標「（推論）」。
- `conditions.json` 的數值是用 `python3 -c` 從目前的檔讀出來的，標「（題目表現值）」，沒有行號。

## 0. 總覽

- 這一頁是什麼：一個 jsPsych 7.3.4 的網頁，在受試者的瀏覽器裡跑實驗室程式 `GRTv3_ada_EN.py` 的兩段適應性校準（顏色 72 題、聲音 72 題），校準完就結束，沒有主實驗（`experiment.js:1-3`）。每一題都是完整的工作記憶試次：四個顏色＋聲音項目 → 遮蔽 → 提示 → 四個選項 → 框出正確選項（`experiment.js:2-3`）。用滑鼠作答（`experiment.js:4-8`）。
- 專案由哪些檔組成、誰寫的：
  - `experiment.js`（826 行）、`index.html`（52 行）：手寫的頁面程式。
  - `psi.js`（140 行）：兩個 Psi（一種挑下一題水準的適應性程序）的介面，手寫；其中 `WASM_SHA256`、`WASM_B64` 兩行由 `online/build_wasm.py` 寫入（`psi.js:12-13`）。
  - `conditions.json`（題目表）、`stim/`、`timeline.png`：由 `make_grt_calib_stimuli.py` 產生（`make_grt_calib_stimuli.py:4`）。
  - `bundles/`：由 `pack_stimuli.py` 把 `stim/` 打包（`make_grt_calib_stimuli.py:5`）。
  - `js/`：jsPsych 與三個外掛的本地副本（`index.html:9-16`）。`MANIFEST.sha256`：要上傳的檔案清單，由 `online/check_pavlovia_deploy.py --write-manifest` 寫（`make_grt_calib_stimuli.py:6`）。
- 一場的執行順序：讀網址參數（`experiment.js:30-43`）→ 檢查函式庫（`experiment.js:58-64`）→ 載入題目表與聲音包（`experiment.js:120-133`）→ 等 WebAssembly 模組（`experiment.js:134-137`）→ 檢查檔案齊全、建兩個 Psi 並核對格點（`experiment.js:140-160`）→ 排序位計畫（`experiment.js:172-176`）→ 排整場時間表並開始（`experiment.js:691-820`）：歡迎 → 全螢幕 → 四題是非題與滑鼠檢查 → 耳機檢查 → 說明 → 6 題滑鼠練習 → 顏色校準 → 休息 → 聲音校準 → 存檔 → 結束頁。
- 資料離開瀏覽器後：`pavlovia_to_grt_calib_csv.py` 轉成實驗室的欄位排列，並用 `AGRT.py` 把整場重跑一次核對（`pavlovia_to_grt_calib_csv.py:19-21`）。`grt_calib_browser_test.js` 是測試用的模擬受試者（`grt_calib_browser_test.js:1`）。

---

## 1. `online/grt_calib/experiment.js`

### 1.1 檔頭與網址參數（1–37 行）

檔頭註解（`experiment.js:1-28`）說明版本沿革與網址參數。常數都在檔案最上層讀一次：

| 名稱 | 行 | 怎麼讀 | 改變什麼 |
|---|---|---|---|
| `params` | `experiment.js:30` | `URLSearchParams(window.location.search)` | 後面所有參數的來源 |
| `SKIP_CHECK` | `experiment.js:31` | `?skipcheck=1` | 不載入耳機檢查的聲音包（`experiment.js:121`）、不預載（`experiment.js:693`）、不排耳機檢查（`experiment.js:777`）；是非題照問（`experiment.js:24`）。只給測試用 |
| `MAX_TRIALS` | `experiment.js:32` | `?maxtrials=N`，沒給是 `null` | 練習、顏色、聲音三段各自最多 N 題（`experiment.js:167-168`、`experiment.js:175`）；寫進資料欄 `test_maxtrials`（`experiment.js:307`） |
| `SPEED` | `experiment.js:33` | `?speed=K`，至少 1 | 所有排程時間除以 K（`ms`，`experiment.js:421`；聲音起點 `experiment.js:466`）；作答時限不除（`experiment.js:563-564`）；寫進 `test_speed`（`experiment.js:307`） |
| `ORDER_SEED` | `experiment.js:34` | `?order_seed=N` 轉成 32 位元無號整數；沒給就用 `Math.random()` 抽一個 | 整場所有隨機抽取的種子（`RNG`，`experiment.js:169`）；以字串寫進 `order_seed`（`experiment.js:307`） |
| `HP_PASS` | `experiment.js:35` | 固定 5 | 耳機檢查答對幾題算通過（`experiment.js:793`） |
| `BAD_IDS` | `experiment.js:36` | 固定清單 | 不被當成受試者編號的佔位字（`experiment.js:85`） |
| `onPavlovia` | `experiment.js:37` | `jsPsychPavlovia` 有沒有被定義 | 有：用 Pavlovia 外掛開場與存檔（`experiment.js:692`、`experiment.js:812-814`）；沒有：結束時把 CSV 放在頁面上供下載（`experiment.js:101-108`） |

- `?participant=ID`：見 1.3 的 `participantId`。公開連結不帶這個參數（`experiment.js:22`）。

### 1.2 Prolific 參數與離開頁面（38–49 行）

- `PROLIFIC`（`experiment.js:42`）：從網址讀 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID`，存成 `{pid, study, session}`，沒有就是空字串。
- `FROM_PROLIFIC`（`experiment.js:43`）：`PROLIFIC.pid` 不是空字串就是真。
- `PROLIFIC_RETURN`（`experiment.js:44`）：提早結束時加在結束訊息後面的一段話，請受試者回 Prolific 退回這次參與。
- `leaving`（`experiment.js:48`）與 `beforeunload` 監聽（`experiment.js:49`）：Pavlovia 的外掛在每次離開頁面時都會問「要離開嗎」（`experiment.js:45-47`）。這個監聽用 capture 模式先註冊；`leaving` 為真時呼叫 `stopImmediatePropagation()`，後面的監聽就收不到事件。`leaving` 只在導回 Prolific 前設成真（`experiment.js:300`）。
- 三個值寫進每一列資料：`prolific_pid`、`prolific_study_id`、`prolific_session_id`（`experiment.js:309`）。
- 導回的部分在 1.8。

### 1.3 小工具（51–90 行）

- `fatal(what)`（`experiment.js:52-57`）
  - 收到：一段 HTML 訊息。
  - 做什麼：設 `fatal.shown = true`（`experiment.js:53`），把整個 `body` 換成 `.fatal` 區塊（標題、訊息、「沒有記錄任何東西」；`experiment.js:54-55`），然後 `throw` 一個訊息開頭是 `grt_calib:` 的錯誤（`experiment.js:56`）。不回傳。
  - `fatal.shown` 的用途：`say` 看到它為真就不再畫（`experiment.js:117`），避免還在到達的聲音包把載入訊息畫回去（`experiment.js:53` 的註解）。
- `LIBS`（`experiment.js:58-59`）與 `BROKEN`（`experiment.js:62-63`）：
  - `LIBS` 是四組「檔名, 該檔應該定義的全域名稱的 `typeof`」。
  - `BROKEN`：如果 `js/jspsych.js` 沒定義，只報這一個（外掛都建立在它上面，`experiment.js:60`）；否則報所有沒定義的；另外 `GrtPsi` 沒定義就加上 `psi.js`。
  - `BROKEN` 不是空的就 `fatal`（`experiment.js:64`）。
- `loadJson(name)`（`experiment.js:66-70`）
  - 收到：相對路徑。回傳：解析好的物件的 Promise。
  - 分支：伺服器回應不是 ok → 丟出帶狀態碼的錯誤（`experiment.js:67`）；`JSON.parse` 失敗 → 丟出「incomplete: 收到幾個字元」（`experiment.js:68`）；`fetch` 本身失敗 → 包成帶檔名的錯誤（`experiment.js:69`）。
- `makeRng(seed)`（`experiment.js:74-80`）
  - 收到：種子。回傳：`{rnd, int, perm}`。
  - `rnd`（`experiment.js:76`）：mulberry32，回傳 0 到 1 之間的數。`int(n)`（`experiment.js:77`）：0 到 n-1 的整數。`perm(n)`（`experiment.js:78`）：0 到 n-1 的隨機排列（由後往前交換）。
  - 用在兩處：整場的 `RNG`（`experiment.js:169`）、每題視覺遮蔽的 `mrng`（`experiment.js:397`）。
- `participantId()`（`experiment.js:83-88`）
  - 回傳：`{participant, id_source}`。
  - 分支：網址的 `participant` 只含英數、底線、連字號，而且小寫後不在 `BAD_IDS` 裡 → 用它，`id_source = "link"`（`experiment.js:85`）；否則用現在時間做成 `P<年月日>_<時分秒>`，`id_source = "generated"`（`experiment.js:86-87`）。
- `esc(s)`（`experiment.js:90`）：把 `&` 和 `<` 換成 HTML 實體，用來把題目表裡的文字安全地放進頁面。

### 1.4 啟動（92–165 行）

整段是一條 Promise 鏈，從 `participantId()` 的結果開始（`experiment.js:92`），最後有一個總的 `catch`（`experiment.js:821-825`）。

1. **編號與 jsPsych**
   - `PID`（`experiment.js:93`）；`window.__pid`（測試用，`experiment.js:94`）。
   - `hooks = { row, end, done }`（`experiment.js:95`）：三個之後才填的函式（每列上傳、守衛收工、導回 Prolific）。
   - `initJsPsych`（`experiment.js:96-111`）：
     - `on_data_update`：每寫一列資料就呼叫 `hooks.row`（`experiment.js:97`）。
     - `on_finish`（`experiment.js:98-110`）依序：呼叫 `hooks.end`（`experiment.js:99`）→ 如果在全螢幕就退出（`experiment.js:100`）→ 不在 Pavlovia 時，把整份 CSV 放進隱藏的 `pre#jspsych-data`，並加一個下載連結，檔名 `<PID>_grt_calib.csv`（`experiment.js:101-108`）→ 呼叫 `hooks.done`（`experiment.js:109`）。
   - `window.jsPsychInstance`（測試用，`experiment.js:112`）。
2. **容器與訊息**
   - `BYTES`（`experiment.js:114`）：wav 檔名 → 位元組陣列，要用到才解碼。
   - `URLS`（`experiment.js:115`）：耳機檢查音與圖片 → Blob URL（瀏覽器可以直接播放或顯示的暫時網址）。
   - `b64bytes(b64)`（`experiment.js:116`）：base64 字串轉成 `Uint8Array`。
   - `say(html)`（`experiment.js:117`）：把 `body` 換成一行訊息；`fatal.shown` 為真時不做。一開始顯示 `Loading…`（`experiment.js:118`）。
3. **題目表**：`loadJson("conditions.json")`，失敗就 `fatal`（`experiment.js:120`）。
4. **聲音包**
   - `groups`（`experiment.js:121`）：`cond.bundle_groups` 的所有鍵；`SKIP_CHECK` 時去掉 `hp`。
   - `tick()`（`experiment.js:123`）顯示「已到幾個檔」；每到一個就 `arrived++` 並重畫（`experiment.js:132`）。
   - 每一組讀 `bundles/stim_<組名>.json`（`experiment.js:125`），每個項目先轉成位元組（`experiment.js:127`），再分三種去處：`hp` 組 → `URLS`，型別 `audio/wav`（`experiment.js:128`）；`img` 組 → `URLS`，型別 `image/png`（`experiment.js:129`）；其他 → `BYTES`（`experiment.js:130`）。
   - 任何一個失敗就 `fatal`（`experiment.js:133`）。
5. **等 WebAssembly**：`GrtPsi.ready` 完成才往下；失敗就 `fatal`，訊息說這個瀏覽器無法啟動校準程序（`experiment.js:136`）。
6. **檔案齊全檢查**
   - 取出題目表的幾個區塊：`C = cond.constants`、`T = cond.timing`、`GEO = cond.geometry`、`S = cond.sound`、`MOUSE = cond.mouse`（`experiment.js:140`）。
   - `wantSnd`（`experiment.js:141`）：所有水準的 `hi` 與 `lo` 樣本、固定水準樣本、遮蔽樣本的檔名。
   - `wantUrl`（`experiment.js:142`）：`cond.images` 的圖片，加上（沒有 `SKIP_CHECK` 時）耳機檢查的檔。
   - `lost`（`experiment.js:143`）：不在 `BYTES` 或 `URLS` 裡的。有缺就 `fatal`，訊息寫缺幾個、總共幾個、第一個是誰（`experiment.js:144`）。
7. **兩個 Psi 與核對**（`experiment.js:147-160`）
   - 顯示 `Preparing…`（`experiment.js:147`）。
   - 先比對 `GrtPsi.WASM_SHA256` 和題目表的 `cond.psi.wasm_sha256`，不同就丟錯（`experiment.js:151`）。
   - `psiCol = GrtPsi.makeDimension(範圍, 格點數, lapse, beta 範圍)`，用 `cond.psi.colour` 的值（`experiment.js:152`）；`psiSnd` 同樣用 `cond.psi.sound`（`experiment.js:153`）。
   - 對兩個物件各做兩個檢查（`experiment.js:156-159`）：格點 `p.x` 的長度與每一個值都要和題目表的 `ref.x` 完全相等（`experiment.js:157`）；第一題的提議 `p.nextIntensityIndex` 要等於 `ref.first_index`（`experiment.js:158`）。題目表裡的 `x` 與 `first_index` 是產生器用實驗室的 `AGRT.py` 算出來的（`make_grt_calib_stimuli.py:355-357`），所以這是「和實驗室的格點是否一樣」的檢查。
   - 任一個丟錯 → `fatal`（`experiment.js:160`）。
8. **聲音裝置**：`AC = jsPsych.pluginAPI.audioContext()`（`experiment.js:161`）；沒有就 `fatal`（`experiment.js:162`）。
9. 測試用掛鉤 `window.__psi`、`window.__hp`（`experiment.js:163-164`）；清空 `body`（`experiment.js:165`）。

### 1.5 試次數與序位計畫（167–176 行）

- `N_COL`、`N_SND`（`experiment.js:167-168`）：沒有 `MAX_TRIALS` 就是 `C.N_ADAPT_COL`、`C.N_ADAPT_SND`（題目表現值都是 72）；有就取較小的。
- `RNG = makeRng(ORDER_SEED)`（`experiment.js:169`）：整場唯一的亂數來源。
- `serialPlan(n)`（`experiment.js:172`）：`RNG.perm(n)` 每個值取除以 4 的餘數。結果是長度 n 的清單，四個序位（0 到 3）各出現 n/4 次，順序隨機。
- `PLAN`（`experiment.js:173`）：`adapt_col`、`adapt_snd` 兩份計畫，長度用完整的 `C.N_ADAPT_COL` / `C.N_ADAPT_SND`，即使測試縮短了題數也一樣（`experiment.js:171`）。
- `N_PRAC`（`experiment.js:175`）：`cond.practice.n`（題目表現值 6），受 `MAX_TRIALS` 限制。
- `PLAN.practice_mouse`（`experiment.js:176`）：練習的序位計畫，在兩段校準的計畫之後才抽。
- 亂數被取用的順序是固定的：先這三份計畫，之後每一題在 `prepareTrial` 裡取（1.11）。所以同一個 `order_seed` 加上同樣的作答，可以重建整場（`experiment.js:72-73`）。

### 1.6 全螢幕與縮放守衛（178–251 行）

設定來自 `DISP = cond.display`（`experiment.js:189`；題目表現值：`require_fullscreen` 真、`zoom_tolerance` 0.02、`poll_ms` 400）。

狀態物件 `guard`（`experiment.js:190`）的欄位：

| 欄位 | 意思 |
|---|---|
| `armed` | 守衛啟動了沒有（`armGuard` 設真，`experiment.js:235`） |
| `active` | 現在是不是有問題、蓋板在上面（`experiment.js:224`、`experiment.js:229`） |
| `shown` | 蓋板現在顯示的是哪一種（`experiment.js:209`） |
| `why` | 這一次出問題的原因（`experiment.js:224`） |
| `base` | 進全螢幕時記下的基準：`dpr`、`w`、`h`（`experiment.js:234`） |
| `fs_exits`、`zoom_events` | 整場累計離開全螢幕、看到縮放的次數（`experiment.js:225`） |
| `onTrip` | 出問題當下要呼叫的函式，由進行中的試次設定（`experiment.js:489`） |
| `el`、`timer` | 蓋板的元素、定時檢查的計時器（`experiment.js:210`、`experiment.js:239`） |

函式：

- `inFs()`（`experiment.js:191`）：現在是否有全螢幕元素（含 webkit 寫法）。回傳真假。
- `askFs()`（`experiment.js:192`）：對整個文件要求全螢幕；失敗不丟錯。回傳 Promise。瀏覽器不支援時回傳已完成的 Promise。
- `zoomSeen()`（`experiment.js:193-198`）
  - 回傳：瀏覽器讓頁面看得到的縮放比例，1 = 100 %。
  - 算法：`rw` = 視窗外寬 ÷ 內寬（`experiment.js:194`），`rh` = 外高 ÷ 內高（`experiment.js:195`）。兩個都大於 1 取較小的；兩個都小於 1 取較大的；否則回 1（`experiment.js:197`）。理由寫在註解：縮放會同時改兩個方向，側邊欄只改一個方向（`experiment.js:196`）。
- `zoomBad()`（`experiment.js:199-206`）
  - 回傳：空字串 = 沒問題；否則是看到的問題種類。
  - 依序檢查：雙指縮放 `visualViewport.scale` 偏離 1 超過容許值 → `"pinch"`（`experiment.js:201`）；`zoomSeen()` 偏離 1 超過容許值 → `"zoom"`（`experiment.js:202`）；有基準而且 `devicePixelRatio` 和基準不同 → `"ratio"`（`experiment.js:203`）；有基準、在全螢幕、而且內寬或內高和基準差超過 1 像素 → `"size"`（`experiment.js:204`）。
  - 也掛成 `window.__zoomBad`（測試用，`experiment.js:207`）。
- `showCover(why)`（`experiment.js:208-218`）
  - 收到：`"fullscreen"`、`"zoom"` 或空字串。
  - 做什麼：記下 `guard.shown`（`experiment.js:209`）；第一次用到時建立 `div#guard`（`experiment.js:210`）並接到 `body`（`experiment.js:211`）。
  - 分支：`why` 是空的 → 藏起來並清空（`experiment.js:212`）。否則蓋板顯示的內容是：全螢幕的情況用題目表文字 `cond.text.fs_lost`，縮放的情況用 `cond.text.zoom_lost`（`experiment.js:213`）；只有全螢幕的情況多一個按鈕 `#fs-back`，按鈕上的字是 `cond.text.fs_button`（`experiment.js:214`）。
  - 按鈕按下：`askFs()`，200 毫秒後再跑一次 `guardCheck`（`experiment.js:217`）。
  - 蓋板的樣式在 `index.html:42-43`：蓋滿整個視窗、最上層、灰底白字。
- `guardCheck()`（`experiment.js:219-231`）
  - 沒啟動就直接返回（`experiment.js:220`）。
  - 算出 `why`（`experiment.js:222`）：要求全螢幕而且不在全螢幕 → `"fullscreen"`；否則 `zoomBad()` 有值 → `"zoom"`；否則空字串。
  - 「剛剛才出問題」（`why` 有值而且 `guard.active` 還是假，`experiment.js:223-227`）：設 `active`、記 `why`、對應的計數器加一、呼叫 `guard.onTrip(why)`。
  - `why` 和蓋板顯示的不同就 `showCover(why)`（`experiment.js:228`）；`why` 是空的就把 `active` 設回假（`experiment.js:229`）。
  - 從一種問題直接變成另一種（例如回到全螢幕但仍縮放）時，蓋板會換字，但計數器不再加、`onTrip` 不再呼叫，因為 `active` 一直是真（推論，依 `experiment.js:223-228`）。
  - 更新 `window.__guard`（測試用，`experiment.js:230`）。
- `guard.whenClear()`（`experiment.js:232`）：回傳一個 Promise，每 100 毫秒看一次，`guard.active` 是假才完成。`runTrial` 用它（`experiment.js:377`）。
- `armGuard()`（`experiment.js:233-241`）：記下基準（`experiment.js:234`）、設 `armed`（`experiment.js:235`）、監聽全螢幕變化（`experiment.js:236`）、視窗 `resize`（`experiment.js:237`）、`visualViewport` 的 `resize`（`experiment.js:238`）、每 `DISP.poll_ms` 毫秒定時檢查（`experiment.js:239`）、馬上檢查一次（`experiment.js:240`）。只在全螢幕頁通過後被呼叫（`experiment.js:720`）。
- `hooks.end`（`experiment.js:242`）：整場結束時關掉守衛、停計時器、藏蓋板。
- 擋鍵盤與滾輪（都掛在 `window` 上）：
  - `keydown`（capture，`experiment.js:244-248`）：Ctrl 或 Cmd 加 `+`、`-`、`=`、`_` → `preventDefault`（`experiment.js:246`）；蓋板在上面時 `stopImmediatePropagation`，按鍵到不了作業（`experiment.js:247`）。Ctrl/Cmd+0 不擋（`experiment.js:243`）。
  - `keyup`（`experiment.js:249`）：蓋板在上面時同樣攔下。
  - `wheel`（`experiment.js:250`）：按著 Ctrl 的滾輪 → `preventDefault`。
  - `gesturestart`、`gesturechange`（`experiment.js:251`）：`preventDefault`。

什麼讓一題作廢（void）：

- 試次開始時設 `s.void = ""`（`experiment.js:488`），並把 `guard.onTrip` 設成：還沒計分的話，`s.void` 記下第一次的原因（`"fullscreen"` 或 `"zoom"`），並把 `hold.down` 設成假（`experiment.js:489`）。
- 所以條件是：從 `runTrialNow` 開始到作答計分之前，`guardCheck` 判定「剛剛才出問題」。計分之後（回饋期間）出問題不作廢（`experiment.js:489` 的 `!scored`）。
- 作廢的題照樣做完、照樣寫一列資料，但不交給 Psi，`outcome = "void"`（`experiment.js:606`、`experiment.js:613`）。
- 下一題要等蓋板消失才開始（`experiment.js:377`）。
- 蓋板在上面時，三個滑鼠處理函式都直接返回（`experiment.js:496`、`experiment.js:505`、`experiment.js:517`）。

### 1.7 每題上傳（253–287 行）

- `stamp`（`experiment.js:264`）：頁面載入時的時間字串，格式 `年-月-日_時h分.秒.毫秒`，整場只算一次。
- `saver`（`experiment.js:265`）：狀態物件。`busy`（正在傳）、`dirty`（傳的途中又有新資料）、`ok` / `fail`（成功與失敗次數）、`last_ms`（上一次花多久）、`last_rows`（上一次帶幾列）、`last_error`（上一次的錯誤訊息）、`current`（目前這次上傳的 Promise）、`key`（檔名）。
- `saverReady()`（`experiment.js:266-270`）
  - 回傳真假。
  - 題目表的 `cond.save.every_trial` 是假，或不在 Pavlovia → 假（`experiment.js:267`）。
  - 讀 Pavlovia 外掛的 `_config` 與 `_serverMsg`（`experiment.js:268`）；要同時成立：session 狀態是 `OPEN`、實驗狀態是 `RUNNING`、伺服器訊息裡沒有 `__pilotToken`（`experiment.js:269`）。試跑（pilot）時不逐題上傳（`experiment.js:259-260`）。
- `saveNow()`（`experiment.js:271-285`）
  - 回傳：Promise，值是這次上傳成功與否。
  - 分支一：`saverReady()` 是假 → 回傳已完成的 `false`（`experiment.js:272`）。
  - 分支二：正在傳 → 設 `dirty = true`，回傳目前那一次的 Promise（`experiment.js:273`）。
  - 否則：設 `busy`、清 `dirty`（`experiment.js:274`）；第一次時定檔名 `<實驗名>_<PID>_SESSION_<stamp>_trials.csv`（`experiment.js:276`），之後每次都用同一個名字；數現在有幾列（`experiment.js:277`）；做一個表單，`key` = 檔名、`value` = jsPsych 到目前為止的**全部資料**的 CSV（`experiment.js:278`）；網址是 Pavlovia 的 `.../experiments/<專案編號>/sessions/<token>/results`（`experiment.js:279`）；用 `POST` 送出（`experiment.js:280`）。
  - 送什麼：不只工作記憶試次，是 `jsPsych.data.get().csv()`，也就是到那一刻為止所有步驟的列（`experiment.js:278`）。
  - 成功（回應的 JSON 沒有 `error`）：`ok++`，記 `last_rows`、`last_ms`（`experiment.js:281`）。
  - 被拒絕或失敗（回應有 `error`、或請求本身失敗）：`fail++`，`last_error` 記下訊息的前 120 個字元（`experiment.js:282`）。不重試、不停止這一場；下一題結束時會再送一次全部資料（`experiment.js:262`）。
  - 收尾：`busy = false`；如果途中 `dirty` 被設了，再呼叫一次 `saveNow()`（`experiment.js:283`）。
- 什麼時候送：`hooks.row`（`experiment.js:286`）在每一列資料寫入時被呼叫；只有 `task === "wm"` 的列（工作記憶試次）會觸發 `saveNow()`。
- 這一題的資料列裡記的是「這一題自己的上傳之前」的計數（`experiment.js:655-656`）。
- 整場最後：「存檔中」那一步等 `saver.current` 完成才往下（`experiment.js:813`），然後 Pavlovia 外掛用它自己的檔名再送一次完整的檔（`experiment.js:263`、`experiment.js:814`）。
- `window.__saver`（測試用，`experiment.js:287`）。

### 1.8 Prolific 返回與提早結束（289–302 行）

- `PCODE`（`experiment.js:294`）：題目表的 `cond.prolific.completion_code`，沒有就是空字串。題目表現值是空字串；原始碼裡 `PROLIFIC_COMPLETION_CODE = ""`（`make_grt_calib_stimuli.py:93`）。
- `prolificUrl`（`experiment.js:295`）：Prolific 的完成網址加上 `PCODE`。
- `completed`（`experiment.js:296`）：一開始是假；結束頁開始時才設成真（`experiment.js:816`）。
- `hooks.done`（`experiment.js:297-301`）：三個條件缺一個就什麼都不做：`FROM_PROLIFIC`、`completed`、`PCODE` 非空（`experiment.js:298`）。都成立時設測試掛鉤 `window.__prolific`（`experiment.js:299`），然後把 `leaving` 設真並把頁面導到 `prolificUrl`；在 Pavlovia 上立刻導，本機延後 1500 毫秒（`experiment.js:300`）。
- 以目前空的完成碼，`hooks.done` 一定直接返回，不會導回（推論，依 `experiment.js:298` 與題目表現值）。
- `endEarly(html)`（`experiment.js:302`）：呼叫 `jsPsych.endExperiment`，訊息是 `html`，從 Prolific 來的再加上 `PROLIFIC_RETURN`。用在：瀏覽器不支援全螢幕（`experiment.js:712`）、是非題答否（`experiment.js:739`）、沒有可懸停的指標（`experiment.js:753`）、耳機檢查沒過（`experiment.js:797`）。提早結束時 `completed` 還是假，所以不會導回（推論，依 `experiment.js:298`）。

### 1.9 每一列都帶的屬性（304–309 行）

`jsPsych.data.addProperties` 把值加到所有列：

- 先佔位成空字串、之後才填的（`experiment.js:304-305`）：`native_english`、`wired_headphones`、`night_light_off`、`uses_mouse`、`mouse_check_ms`、`mouse_check_refused`、`fs_gate_ms`、`fs_gate_clicks`、`dpr_start`、`screen_w`、`screen_h`。
- 一開始就定的（`experiment.js:306-309`）：`participant`、`id_source`、`design`、`version`、`built`（後三個來自題目表）、`order_seed`（字串）、`test_maxtrials`、`test_speed`（沒用測試參數時是空字串）、`user_agent`、`psi_engine`（`GrtPsi.engine` 加冒號加模組檢查碼前 12 位）、三個 Prolific 值。
- 之後才加的：`pointer_fine`（`experiment.js:751`）、`hp_correct` 與 `hp_pass`（`experiment.js:793`）。

### 1.10 聲音樣本的抽取與解碼（311–328 行）

- `drawn`（`experiment.js:317`）：這一題每個樣本池已抽到哪裡；`prepareTrial` 每題清空（`experiment.js:338`）。
- `take(key, samples, n)`（`experiment.js:318-324`）
  - 收到：池的名字、池的樣本清單、要幾個。回傳：n 個樣本物件。
  - 第一次用到某個池時，用 `RNG.perm` 把它洗一次並記在 `drawn[key]`（`experiment.js:319`）；之後同一題再抽同一個池，就接著往下拿，所以一題之內不會重複。
  - 池不夠就丟錯（`experiment.js:320`）。
- `half`（`experiment.js:325`）：聲音格點數的一半（題目表現值 100 → 50）。
- `levelOf(k)`（`experiment.js:326`）：格點編號 `k` → `S.levels` 的一筆。`k` 在上半就是 `k - half`，在下半就是 `half - 1 - k`；正負對稱的兩個格點共用同一筆（同一個音量大小）。
- `decoded`、`buffer(name)`（`experiment.js:327-328`）：把 `BYTES[name]` 解碼成可播放的聲音緩衝，結果（Promise）存起來，同一個檔只解碼一次。

### 1.11 `prepareTrial(phase, n)`（331–373 行）

- 收到：`phase`（`"practice_mouse"`、`"adapt_col"`、`"adapt_snd"`）與這一段裡的第幾題 `n`（從 0 起）。
- 回傳：試次物件 `s`。
- 不碰畫面；只取亂數、問 Psi、抽聲音樣本。

先決定的四個區域變數：

- `prac`（`experiment.js:333`）：是不是滑鼠練習。
- `colBlock`（`experiment.js:334`）：不是聲音段就算顏色段（練習也算顏色段）。
- `psi`（`experiment.js:335`）：這一段用的 Psi 物件。
- `k` 與 `x`（`experiment.js:336`）：
  - 練習：`RNG.int(2)` 決定用 `cond.practice.k_hi` 或 `cond.practice.k_lo`（題目表現值 99 與 0，顏色格點的兩端），`x = psiCol.x[k]`；不問 Psi。
  - 校準：`k = psi.nextIntensityIndex`、`x = psi.nextIntensity`（Psi 提議的格點編號與帶正負號的水準）。

`s` 的每個欄位：

| 欄位 | 行 | 怎麼來的 |
|---|---|---|
| `phase` | `experiment.js:337` | 傳進來的 |
| `block_trial` | `experiment.js:337` | `n + 1` |
| `trial_i` | `experiment.js:337` | 練習：`n - cond.practice.n`（-6 到 -1）；顏色段：`n`；聲音段：`C.N_ADAPT_COL + n` |
| `target_serial` | `experiment.js:337` | `PLAN[phase][n]`，目標在第幾個出現（0 到 3） |
| `k`、`adapt_x` | `experiment.js:337` | 上面的 `k` 與 `x` |
| `colour_arc` | `experiment.js:341` / `experiment.js:348` | 顏色段：`[-|x|, +|x|]`；聲音段：兩個都是 `C.ADAPT_FIX_ARC` |
| `colour_hex` | `experiment.js:342` / `experiment.js:349` | 顏色段：`[cond.colour.lo_hex[k], cond.colour.hi_hex[k]]`（查表，頁面不算顏色）；聲音段：兩個都是 `cond.colour.fixed_hex` |
| `snr` | `experiment.js:343` / `experiment.js:347` | 顏色段：兩個都是 `C.ADAPT_FIX_SNR`；聲音段：`[+|x|, -|x|]` |
| `target_item` | `experiment.js:355` | `cb + 2 * sb`（顏色位元 `cb`、聲音位元 `sb`，見下） |
| `item_snd` | `experiment.js:356` | 四個項目各自的聲音樣本，索引就是項目編號 |
| `item_hex` | `experiment.js:357` | 四個項目的顏色：`[hex0, hex1, hex0, hex1]`（項目編號的最低位元是顏色） |
| `quad_content` | `experiment.js:358` | `RNG.perm(4)`：象限（UR、UL、BL、BR 的順序）→ 放哪個項目 |
| `target_quad` | `experiment.js:359` | 目標項目在哪個象限 |
| `time_perm` | `experiment.js:360-362` | 先 `RNG.perm(4)`（象限 → 第幾個出現），再做一次交換，讓目標所在象限的序位等於 `target_serial` |
| `mask_vis_seed` | `experiment.js:363` | 用 `RNG.rnd()` 抽一個 32 位元整數，給視覺遮蔽用 |
| `mask_snd` | `experiment.js:364` | 從遮蔽樣本池 `"mask"` 抽 1 個 |
| `cue_valid`、`relation` | `experiment.js:365` | 固定 1 與 0（校準題全部是有效提示） |
| `cued_item` | `experiment.js:366` | `target_item ^ relation`，這裡就等於目標 |
| `cue_idx` | `experiment.js:367` | 被提示的項目在哪個象限（提示框出現的位置） |
| `cue_color` | `experiment.js:368` | 目標項目的顏色（提示框裡顯示的是目標的內容） |
| `probe_snd` | `experiment.js:369` | 提示項目的聲音：從 `probePool` 再抽 1 個，不會是學習時用過的那幾個 |
| `labels` | `experiment.js:370` | 四個項目的音節標籤：該項目的 SNR 大於 0 用 `C.SND_LABELS[0]`，否則用 `C.SND_LABELS[1]`（題目表現值 `[bi]`、`[pi]`） |
| `opt_perm` | `experiment.js:371` | `RNG.perm(4)`：選項位置（UR、UL、BL、BR）→ 放哪個項目 |

兩段的差別（`experiment.js:340-354`）：

- 顏色段（含練習，`experiment.js:340-345`）
  - `cb = x > 0 ? 1 : 0`：目標的顏色由 Psi 提議的正負號決定；`sb = RNG.int(2)`：聲音位元隨機（`experiment.js:344`）。
  - 學習的四個聲音：從固定水準池 `"fix"` 抽 4 個；`probePool` 也是 `"fix"`（`experiment.js:345`）。所以一題從同一個池抽 5 個，都不重複（推論，依 `take` 的寫法）。
  - 四個項目的標籤都是 `[bi]`，因為兩個 SNR 都是正的固定值（推論，依 `experiment.js:343` 與 `experiment.js:370`；題目表現值 `ADAPT_FIX_SNR` = 12）。
- 聲音段（`experiment.js:346-354`）
  - `sb = x > 0 ? 0 : 1`：Psi 提議正的 → 目標是高 SNR 的項目；`cb = RNG.int(2)`：顏色位元隨機（`experiment.js:350`）。
  - `lv = levelOf(k)`（`experiment.js:351`）；學習的四個聲音：高 SNR 池 `s<j>hi` 抽 2 個給項目 0、1，低 SNR 池 `s<j>lo` 抽 2 個給項目 2、3（`experiment.js:352`）。
  - `probePool`：目標是高 SNR 就用 `hi` 池，否則 `lo` 池（`experiment.js:353`）。目標那一側的池一題共抽 3 個，正好是每個水準的樣本數（題目表現值 `n_per_level` = 3；推論）。

亂數取用的順序（同一題內，依程式碼由上到下）：練習的 `RNG.int(2)` → 聲音樣本池的洗牌與 `RNG.int(2)` → `quad_content` → `time_perm` → `mask_vis_seed` → 遮蔽池洗牌 → `opt_perm`（`experiment.js:336-371`）。

### 1.12 `runTrial` 與 `runTrialNow`（375–681 行）

- `SLOTS = GEO.names`（`experiment.js:376`）：四個位置的名字，題目表現值 `UR, UL, BL, BR`。
- `runTrial(el, s, done)`（`experiment.js:377`）：等 `guard.whenClear()` 完成才呼叫 `runTrialNow`。
- `runTrialNow(el, s, done)`（`experiment.js:378-681`）
  - 收到：jsPsych 給的顯示元素 `el`、試次物件 `s`、做完要呼叫的函式 `done`。
  - 不回傳；最後由 `finish` 呼叫 `done(s.data)`（`experiment.js:679`）。

#### (a) 度數換成像素（379–382 行）

- `vw`、`vh`（`experiment.js:379`）：視窗內寬與內高（像素）。
- `need`（`experiment.js:381`）：畫面至少要容納的度數 = 2 ×（`GEO.ecc` + 回饋框高度的一半）+ 0.6。題目表現值代入是 2 × (7.071 + 4.75) + 0.6 ≈ 24.24 度（推論的算術）。
- `ppd`（`experiment.js:382`）：每度幾個像素。取三者中最小的：實驗室的值 `GEO.px_per_deg_lab`（題目表現值約 33.96）、`vh / need`、`vw / need`。視窗夠大就用實驗室的值，不夠就整體縮小。
- 每題都重新算一次；用的值寫進資料欄 `px_per_deg`（`experiment.js:652`）。

#### (b) 畫面元素（383–419 行）

- `el.innerHTML = "<div id='stage'></div>"`（`experiment.js:383`）；`#stage` 蓋滿視窗、灰底、游標隱藏（`index.html:36`）；裡面的元素都是絕對定位、預設看不見（`index.html:37`）。
- `add(tag, x, y, w, h, css)`（`experiment.js:385-389`）：建立一個元素，中心放在（x, y）度，寬高 w × h 度；y 向上為正（和 PsychoPy 一樣）。換算式在 `experiment.js:387`：左 = `vw/2 + x·ppd − w·ppd/2`，上 = `vh/2 − y·ppd − h·ppd/2`。
- `show(...)`、`hide(...)`（`experiment.js:390-391`）：改 `visibility`。
- `sq = GEO.square`、`P = GEO.pos`（`experiment.js:392`）：色塊邊長與四個角落的中心座標。

| 變數 | 行 | 是什麼 | 大小與位置（度） |
|---|---|---|---|
| `fix` | `experiment.js:394` | 凝視十字，兩條白色長條 | 中心；`GEO.fixation` × `GEO.fixation/5`，另一條反過來 |
| `study` | `experiment.js:395` | 四個學習色塊 | 各在 `P[q]`；`sq` × `sq`；顏色是該象限項目的 `item_hex` |
| `masks` | `experiment.js:398-403` | 四個視覺遮蔽（`C.MASK_VISUAL` 為假時是空清單） | 各在 `P[q]`；`GEO.mask_size` 見方；畫布解析度 `GEO.mask_tex_n` 見方 |
| `cueFrame` | `experiment.js:405` | 空的白色提示框 | 在 `P[s.cue_idx]`；`sq` × `sq`；框線 `GEO.cue_frame_line` 像素 |
| `cueItem` | `experiment.js:406` | 提示項目的色塊 | 同一位置；`sq` × `sq`；顏色 `s.cue_color` |
| `box` | `experiment.js:407` | 作答畫面中央的方框圖片 | 中心；`GEO.box`；圖片來源 `URLS[cond.images.box]` |
| `optLabel` | `experiment.js:408-411` | 四個選項的音節標籤 | 在 `P[q]` 往上 `GEO.gap/2`；寬 `GEO.fb_frame[0]`、高 `GEO.label_height`；字高 `GEO.label_height × ppd` 像素；文字是 `s.labels[s.opt_perm[q]]` |
| `optColour` | `experiment.js:412` | 四個選項的色塊 | 在 `P[q]` 往下 `GEO.gap/2`；`sq` × `sq`；顏色是 `s.item_hex[s.opt_perm[q]]` |
| `fbFrame` | `experiment.js:413` | 四個回饋框 | 在 `P[q]`；`GEO.fb_frame` 寬 × 高；框線 `GEO.fb_frame_line` 像素 |
| `fbText` | `experiment.js:414-415` | 回饋文字 | 中心；大小自動；字高 `GEO.fb_text_height × ppd` 像素 |
| `startBtn` | `experiment.js:416` | 起始圈（白色圓） | 中心；直徑 2 × `MOUSE.start_radius` |
| `holdHint` | `experiment.js:417-418` | 「請按住圓圈」的提醒字 | 中心下方 2.2 度；字高 0.7 × `ppd` 像素；文字 `cond.text.hold_hint` |

- 視覺遮蔽的畫法（`experiment.js:397-402`）：`mrng = makeRng(s.mask_vis_seed)`；每個畫布的每個像素取 `Math.round(255 * mrng.rnd())` 當灰階值；四個畫布依序用同一個 `mrng`。畫布放大時不做平滑（`index.html:40`）。
- `stage.style.userSelect = "none"`（`experiment.js:419`）：按住拖動時不會選到文字。

#### (c) 時間表 `ev`（421–434 行）

- `ms(sec)`（`experiment.js:421`）：秒 → 毫秒，再除以 `SPEED`。
- 四個時間點（秒）：
  - `tStudyEnd`（`experiment.js:422`）= `T.start` 的最大值 + `T.dur`。
  - `maskDur`（`experiment.js:423`）= 視覺或聲音遮蔽有任何一個開著就是 `T.mask_dur`，否則 0。
  - `tCue`、`tCueItem`、`tTask`（`experiment.js:424`）= `tStudyEnd + maskDur`、再加 `T.cue_frame`、再加 `T.cue_item`。
- `ev` 的每一筆是 `[時間(毫秒), 名稱, 要做的事]`。名稱不是空字串的事件，實際出現的時間會記進 `onsets_ms`（`experiment.js:452`）。

固定排程的事件（題目表現值：`fix_dur` 0.3、`start` 0.3 / 1.3 / 2.3 / 3.3、`dur` 1.0、`mask_dur` 0.3、`cue_frame` 1.0、`cue_item` 1.0，單位秒；「現值」欄是 `SPEED` = 1 時的毫秒）：

| 時間 | 現值 | 名稱 | 做什麼 | 行 |
|---|---|---|---|---|
| 0 | 0 | `fix` | 顯示凝視十字 | `experiment.js:425` |
| `ms(T.fix_dur)` | 300 | `fix_off` | 藏凝視十字 | `experiment.js:425` |
| `ms(T.start[序位])` | 300 / 1300 / 2300 / 3300 | `item<序位>` | 顯示該象限的學習色塊 | `experiment.js:427-428` |
| `ms(T.start[序位] + T.dur)` | 各加 1000 | （無名） | 藏該色塊 | `experiment.js:428` |
| `ms(tStudyEnd)` | 4300 | `mask` | 顯示四個視覺遮蔽 | `experiment.js:430` |
| `ms(tStudyEnd + maskDur)` | 4600 | （無名） | 藏遮蔽 | `experiment.js:430` |
| `ms(tCue)` | 4600 | `cue` | 顯示空的提示框，並呼叫 `startHold()` | `experiment.js:433` |
| `ms(tCueItem)` | 5600 | （無名） | 設 `cueDue = true`，呼叫 `maybeCue()` | `experiment.js:433` |

- `item<序位>` 名稱裡的數字是出現的序位 `s.time_perm[q]`，不是項目編號（`experiment.js:428`）。
- 排好後依時間排序（`experiment.js:434`）。

之後才加進 `ev` 的事件（時間以加入當下為準）：

| 加入的地方 | 時間 | 名稱 | 做什麼 | 行 |
|---|---|---|---|---|
| `maybeCue` | 現在 | `cue_item` | 藏提示框、顯示提示項目 | `experiment.js:541` |
| `maybeCue` | 現在 + `ms(T.cue_item)` | `task` | 藏提示項目、呼叫 `startTask()` | `experiment.js:541` |
| `answered` | 現在 + `ms(T.feedback)` | （無名） | 藏選項、回饋框、回饋文字 | `experiment.js:623` |
| `answered` | 再加 `ms(T.feedback_blank)` | （無名） | 呼叫 `finish` | `experiment.js:624` |

- 提示項目與選項不在固定排程上：提示項目要等滑鼠鍵在起始圈上按住才出現，選項在它之後 `T.cue_item` 秒出現（`experiment.js:431-432`）。
- `tTask` 在 `experiment.js:424` 算出來之後，這個檔裡沒有其他地方用到（用 grep 查過）。

#### (d) 聲音表（436–438 行）

- `sounds`（`experiment.js:436`）：四個象限各一筆 `[起始秒數, 檔名]`，起始秒數是 `T.start[s.time_perm[q]]`，檔是該象限項目的聲音 `s.item_snd[s.quad_content[q]].file`。
- `C.MASK_AUDIO` 為真時再加一筆遮蔽音，起點 `tStudyEnd`（`experiment.js:437`）。
- `probeBuf`（`experiment.js:438`）：提示項目的聲音，不預先排程，等提示項目真的出現時才播（`experiment.js:540`）。

#### (e) 每一幀的迴圈 `loop(ts)`（440–456 行）

- 狀態變數（`experiment.js:440`）：`t0`（這一題的起點，毫秒）、`frame`（估計的一幀長度，起始值 1000/60）、`last`（上一幀的時間）、`next`（`ev` 做到第幾筆）、`timed`（是否還在固定排程的階段）、`finished`。
- `log`（`experiment.js:441`）：`late`（有名事件最晚晚了多少毫秒）、`gap`（最長的幀間隔）、`hidden`（分頁有沒有被藏起來過）、`onsets`（各有名事件實際的時間）。
- `onHide`（`experiment.js:442-443`）：分頁在 `timed` 期間被藏起來就記 `log.hidden = 1`。
- `loop(ts)`（`experiment.js:444-456`）每一幀：
  - `finished` 就停（`experiment.js:445`）。
  - 算和上一幀的間隔 `dt`；`timed` 期間更新 `log.gap`；`dt` 在 3 到 40 毫秒之間時，用它慢慢修正 `frame`（`experiment.js:446`）。
  - 只要下一筆事件的時間已經到了（判斷式：`ts + frame >= t0 + 事件時間 - 1`，`experiment.js:450`），就執行它；有名字的話記下實際時間（四捨五入到 0.1 毫秒）並更新 `log.late`（`experiment.js:452`）。規則的意思寫在註解：事件放在「畫面時間最先到達它的起點」的那一幀（`experiment.js:448-449`）。
  - 用 `requestAnimationFrame` 排下一幀（`experiment.js:455`）。

#### (f) 解碼聲音後起跑（458–468 行）

- 同時等三件事（`experiment.js:461`）：聲音裝置如果不在執行狀態就 `AC.resume()`；提示聲音解碼；`sounds` 裡每個檔解碼。
- 都好了之後：
  - `probeBuf = pb`（`experiment.js:462`）。
  - `lead = 0.12` 秒，留給聲音執行緒接手排程（`experiment.js:463`）。
  - 聲音時鐘的起點 `a0 = AC.currentTime + lead`（`experiment.js:464`）；畫面時鐘的起點 `t0 = performance.now() + lead * 1000`（`experiment.js:465`）。兩個時鐘用同一個「現在 + 0.12 秒」當起點。
  - 每個聲音在 `a0 + 起始秒數 / SPEED` 開始播（`experiment.js:466`）。
  - 開始第一幀（`experiment.js:467`）。
- 解碼失敗 → `fatal`（`experiment.js:468`）。
- 解碼花的時間會把整題往後移，因為所有起點都相對於 `t0`（`experiment.js:458-459`）。

#### (g) 滑鼠作答用的變數（481–489 行）

- `deg(cx, cy)`（`experiment.js:481`）：頁面像素座標 → 以畫面中心為原點的度數，y 向上。
- `r1(v)`（`experiment.js:482`）：四捨五入到小數一位。
- `onCircle(cx, cy)`（`experiment.js:483`）：這個點離中心是否在 `MOUSE.start_radius` 度以內。
- `experiment.js:484`：`deadline`（作答時限的計時器）、`scored`（計分了沒）、`onset`（選項出現的時刻）、`rec`（軌跡記錄）、`onMove` / `onDown` / `onUp`（三個處理函式）。
- `experiment.js:485`：`cueDue`（提示項目的排定時間到了）、`cueOn`（提示項目已出現）、`optionsOn`（選項已出現）。
- `hold`（`experiment.js:486`）：`shown`（起始圈出現的時刻）、`down`（左鍵是否按著）、`press`（第一次按下離起始圈出現多久）、`wait`（提示項目比排定晚多久）、`broken`（中途放開或離開圈的次數）、`ignored`（被忽略的按下次數）、`xy`（指標最後的位置）、`out`（指標是否在圈外）。另外有兩個用到時才加的欄位：`hintTimer`（`experiment.js:534`）、`ok`（`experiment.js:549`）。
- `s.void` 與 `guard.onTrip`（`experiment.js:488-489`）：見 1.6。

#### (h) `startHold()`（491–530 行）

- 被誰呼叫：時間表的 `cue` 事件（`experiment.js:433`），和空的提示框同時。
- 做什麼：顯示起始圈、把游標改成看得見（`experiment.js:492`）；記 `hold.shown`（`experiment.js:493`）；設測試掛鉤 `window.__hold`（`experiment.js:494`）；定義三個處理函式並掛到 `document` 的 `pointerdown`、`pointerup`、`pointermove`（`experiment.js:527-529`）。

三個處理函式：

- `onDown(e)`（按下，`experiment.js:495-503`）
  - 不是左鍵、或蓋板在上面 → 不理（`experiment.js:496`）。
  - 選項已經出現 → 交給 `clickOption(e)`（`experiment.js:497`）。
  - 不是滑鼠（`pointerType` 不是 `"mouse"`）、或不在起始圈上 → `hold.ignored++`（`experiment.js:498`）。
  - 否則：`hold.down = true`、`hold.out = false`、記下位置（`experiment.js:500`）；第一次按下時記 `hold.press`（離起始圈出現幾毫秒，`experiment.js:501`）；呼叫 `maybeCue()`（`experiment.js:502`）。
- `onUp(e)`（放開，`experiment.js:504-515`）
  - 不是左鍵、不是滑鼠、或蓋板在上面 → 不理（`experiment.js:505`）。
  - 提示項目正在顯示、選項還沒出現時放開 → `hold.broken++`（`experiment.js:506`）。
  - 選項已出現、還沒計分、而且鍵原本是按著的（拖曳在這裡結束，`experiment.js:507-513`）：算放開的位置落在哪個選項的命中範圍（中心左右各 `MOUSE.hit[0]/2`、上下各 `MOUSE.hit[1]/2` 度，`experiment.js:509`）；強制記一個軌跡點（`experiment.js:510`）；`rec.releases++`（`experiment.js:511`）；第一次放開時記 `rec.release = {t, slot}`，不在任何選項上時 `slot` 是 `null`（`experiment.js:512`）。
  - 最後 `hold.down = false`（`experiment.js:514`）。
- `onMove(e)`（移動，`experiment.js:516-526`）
  - 不是滑鼠、或蓋板在上面 → 不理（`experiment.js:517`）。
  - 取瀏覽器合併掉的所有中間事件（`getCoalescedEvents`，沒有就用這一個，`experiment.js:518-519`），每一個：
    - 更新 `hold.xy`（`experiment.js:520`）。
    - 選項已出現 → 記一個軌跡點（不強制，會被取樣間隔過濾），然後結束（`experiment.js:521`）。
    - 選項還沒出現 → 看是否在圈外；「剛離開圈、鍵按著、提示項目正在顯示」→ `hold.broken++`（`experiment.js:522-523`）；更新 `hold.out`（`experiment.js:524`）。
  - `onMove` 不呼叫 `maybeCue()`。所以按著鍵離開圈再回來，提示項目不會因為回到圈內而開始；要重新按下（由 `onDown` 呼叫 `maybeCue()`）（推論，依 `experiment.js:516-526` 與 `experiment.js:502`）。

#### (i) `maybeCue()`（532–542 行）

- 被誰呼叫：排定時間到的事件（`experiment.js:433`）、`onDown`（`experiment.js:502`）。
- 第一段（`experiment.js:533-535`）：時間到了、提示項目還沒出現、而且鍵沒有按在圈上 → 啟動一個計時器（只啟動一次）；`MOUSE.hold_hint_after_ms` 毫秒後（題目表現值 3000）如果提示項目還沒出現，就顯示 `holdHint`。
- 第二段（`experiment.js:536`）：已經出現、時間還沒到、鍵沒按著、或指標在圈外 → 返回。
- 條件都滿足時（`experiment.js:537-541`）：
  - `cueOn = true`、`timed = false`、清掉提醒計時器並藏提醒字（`experiment.js:537`）。
  - `now` = 離 `t0` 幾毫秒（`experiment.js:538`）；`hold.wait` = 比排定時間 `ms(tCueItem)` 晚了多少，最小 0（`experiment.js:539`）。
  - 播提示項目的聲音，起點是聲音時鐘的現在 + 0.02 秒（`experiment.js:540`）。
  - 加兩筆事件到 `ev`：`cue_item`（現在）與 `task`（現在 + `ms(T.cue_item)`）（`experiment.js:541`）。
- `timed` 設成假之後，`log.gap` 與 `log.hidden` 不再更新（`experiment.js:442`、`experiment.js:446`）；也就是這兩個量只涵蓋學習、遮蔽、空框這段（推論）。

#### (j) `startTask()`（544–565 行）

- 被誰呼叫：`task` 事件（`experiment.js:541`）。
- 步驟：
  - 藏起始圈；顯示方框圖片、四個標籤、四個色塊（`experiment.js:545`）。
  - `optionsOn = true`；清掉 `window.__hold`（`experiment.js:546`）。
  - `onset = performance.now()`：軌跡與反應時間的零點（`experiment.js:547`）。
  - `xy`：指標最後的位置，沒有記錄過就用畫面中心（`experiment.js:548`）。
  - `hold.ok`（`experiment.js:549`）：此刻鍵按著、在圈內、而且 `hold.broken` 是 0 → 1，否則 0。
  - 建立 `rec`（`experiment.js:550`）：`x`、`y`、`t`（三個清單）、`last`（上一個保留的樣本時間）、`p0`（起點，度）、`init`（開始移動的時間）、`outside`（點在選項外的次數）、`lastXY`、`release`、`releases`。
- `rec.sample(cx, cy, tt, force)`（軌跡記錄，`experiment.js:551-558`）
  - 更新 `rec.lastXY`（`experiment.js:552`）。
  - `tt < 0`（選項出現之前的事件）→ 不記（`experiment.js:553`）。
  - 不是強制、而且離上一個保留的樣本不到 `MOUSE.min_interval_ms` 毫秒（題目表現值 4）→ 不記（`experiment.js:554`）。
  - 記一點：x = 離畫面中心的像素（右為正）、y = 離中心的像素（上為正）、t = 離 `onset` 的毫秒，都取到小數一位（`experiment.js:555`）。
  - 第一次離起點 `p0` 超過 `MOUSE.init_dist` 度（題目表現值 0.3）時，記 `rec.init`（`experiment.js:557`）。
- 起點先強制記一點，時間 0（`experiment.js:559`）。
- 設測試掛鉤 `window.__task`（選項的像素位置等，`experiment.js:561-562`）。
- 作答時限（`experiment.js:564`）：`setTimeout`，`T.resp_limit * 1000` 毫秒（題目表現值 3 秒），**不除以 `SPEED`**（`experiment.js:563`）。時間到：在最後位置強制記一點，時間就是時限，然後呼叫 `answered({ slot: null, rt: null })`。

#### (k) `clickOption(e)`（571–578 行）

- 被誰呼叫：`onDown`，選項已出現時（`experiment.js:497`）。這是「新的一次按下」：原本按著的鍵要先放開（`experiment.js:571`）。
- 不是滑鼠 → 不理（`experiment.js:572`）。
- 算按下的位置落在哪個選項的命中範圍（`experiment.js:573-574`，和 `onUp` 同一條規則）。
- 不在任何選項上 → `rec.outside++`，返回（`experiment.js:575`）。
- 在選項上 → 強制記一個軌跡點（`experiment.js:576`），呼叫 `answered({ slot: SLOTS[q], rt: e.timeStamp - onset })`（`experiment.js:577`）。
- 放開的位置只是記錄，不算作答；按下選項才是作答（`experiment.js:567-570`）。

#### (l) `answered(info)`（580–672 行）

- 收到：`info = { slot, rt }`；逾時的時候兩個都是 `null`。
- 不回傳；結果放在 `s.data`（`experiment.js:627`）。

步驟：

1. **只做一次**：已經 `scored` 就返回；否則設 `scored = true`（`experiment.js:581-582`）。
2. **收拾**：清時限計時器（`experiment.js:583`）；移除三個滑鼠監聽（`experiment.js:584-586`）；藏游標（`experiment.js:587`）；清 `window.__task`（`experiment.js:588`）；藏中央的方框圖片（`experiment.js:589`）。
3. **計分**（`experiment.js:591-599`）
   - `SLOT_ITEM`（`experiment.js:591`）：位置名 → 那個位置的選項是哪個項目（由 `s.opt_perm`）。
   - `chosen_slot`（`experiment.js:592`）；`pressed_key`：有作答就是 `"mouse"`，否則 `null`（`experiment.js:593`）。
   - `init_late`（`experiment.js:594`）：`MOUSE.init_limit` 是 `null` → 0；否則「沒有開始移動」或「開始移動晚於 `init_limit` 秒」→ 1（題目表現值 `init_limit` = 1.0）。
   - `drag_ok`（`experiment.js:595`）：`hold.ok` 為真、有放開的記錄、而且放開在某個選項上 → 1。
   - `chosen_item`（`experiment.js:596`）。
   - `outcome` 第一版（`experiment.js:597`）：沒選 → `"noresp"`；選到目標 → `"correct"`；選到被提示的項目 → `"intrusion"`；其他 → `"other"`。
   - `is_correct`（`experiment.js:598`）；`err_rel`（`experiment.js:599`）：沒選或第一版答對 → `null`，否則 `chosen_item ^ s.target_item`。
4. **Psi 更新與校準自己的計分**（`experiment.js:603-614`）
   - 只有「有選」而且「不是作廢題」才做（`experiment.js:606`）：
     - `adapt_resp`（`experiment.js:607`）：顏色段 = 所選項目的顏色位元（1 = pink）；聲音段 = 所選項目的聲音位元是 0 就記 1（1 = `[bi]`）。
     - 不是練習才 `psi.update(adapt_resp)`（`experiment.js:608`）。
     - `adapt_corr`（`experiment.js:609`）：`adapt_resp` 是否等於「`adapt_x` 大於 0」。
     - `outcome` 改寫成 `"correct"` 或 `"other"`；`is_correct` 跟著改（`experiment.js:610-611`）。只看被校準的那個維度，所以內容相同的兩個選項都算對。
   - 作廢題：`outcome = "void"`、`is_correct = false`（`experiment.js:613`）。
   - `lam`（`experiment.js:614`）：練習是 `[null, null]`；否則 `psi.estimateLambda()`（目前的 alpha、beta 估計值）。
   - `err_rel` 是在改寫之前算的，所以一列可以是 `outcome = "correct"` 同時 `err_rel` 有值（選到內容相同的另一個選項時）（推論，依 `experiment.js:597-611`）。
5. **回饋**（`experiment.js:616-624`）
   - `ok(it)`（`experiment.js:616`）：顏色段 = 顏色位元和目標相同；聲音段 = 聲音位元和目標相同。
   - 不是作廢題：每個符合 `ok` 的選項位置顯示回饋框（`experiment.js:617`）。選項本身留在畫面上。
   - 回饋文字（`experiment.js:618-620`）：
     - 作廢題：只有 `cond.text.fb_void`。
     - 其他：第一行是 `fb_correct`、`fb_noresp` 或 `fb_wrong`；第二行 `fb_framed`；`init_late` 為真加一行 `fb_init_late`；`hold.ok` 為假加一行 `fb_hold`；`hold.ok` 為真、有作答、但 `drag_ok` 為假加一行 `fb_drag`。
   - 顯示回饋文字（`experiment.js:621`）；排兩筆事件：`T.feedback` 秒後收掉選項與回饋，再 `T.feedback_blank` 秒後 `finish`（`experiment.js:622-624`；題目表現值 1.5 與 0.3 秒）。
6. **這一題的資料列 `d = s.data`**（`experiment.js:627-661`），依意思分組：

| 組 | 欄位 | 行 |
|---|---|---|
| 這是哪一題 | `task`（固定 `"wm"`）、`phase`、`is_practice`、`trial_i`、`block_trial` | `experiment.js:628` |
| Psi 給的水準 | `adapt_x`、`adapt_index`（格點編號 `s.k`） | `experiment.js:629` |
| 這一題的兩個顏色 | `colour_arc_lo`、`colour_arc_hi`、`colour_hex_lo`、`colour_hex_hi` | `experiment.js:630` |
| 這一題的兩個音量 | `snr_hi`、`snr_lo` | `experiment.js:631` |
| 學習畫面的安排 | `quad_content`、`time_perm`（JSON 字串）、`target_serial` | `experiment.js:632` |
| 四個項目的聲音檔 | `item0_file` / `_db` / `_seed` … `item3_…`（種子存成字串） | `experiment.js:660` |
| 每個角落的學習內容 | `studyUR`、`studyUL`、`studyBL`、`studyBR`，格式 `顏色|檔名|t=起始秒數` | `experiment.js:661` |
| 遮蔽 | `mask_dur`、`mask_visual`、`mask_audio`、`mask_vis_seed` | `experiment.js:633` |
| 遮蔽音 | `mask_file`、`mask_noise_seed`、`mask_noise_db`、`mask_noise_rms`、`mask_ref_rms` | `experiment.js:634` |
| 提示 | `cue_valid`、`relation`、`relation_name`、`target_item`、`cued_item` | `experiment.js:635` |
| 提示的位置與顏色 | `target_quad`、`cue_idx`、`cue_color` | `experiment.js:636` |
| 目標與被提示項目的音量名稱 | `target_snr`、`cued_snr` | `experiment.js:637` |
| 提示項目的聲音檔 | `probe_file`、`probe_db`、`probe_seed` | `experiment.js:638` |
| 選項與選了什麼 | `opt_perm`、`pressed_key`、`chosen_slot`、`chosen_item` | `experiment.js:639` |
| 同一個答案用文字寫 | `chosen_color`、`chosen_label`、`target_label` | `experiment.js:641` |
| 計分 | `outcome`、`err_rel`、`err_rel_name`、`is_correct`、`rt`（毫秒，取到 0.1；逾時是 `null`） | `experiment.js:642-643` |
| 作答時限 | `resp_limit_s` | `experiment.js:644` |
| 滑鼠軌跡 | `response_mode`（固定 `"mouse"`）、`mt_x`、`mt_y`、`mt_t`（JSON 字串）、`mt_n`（樣本數） | `experiment.js:646` |
| 開始移動與點在外面 | `mt_init_ms`、`init_limit_s`、`init_late`、`mt_clicks_outside` | `experiment.js:647` |
| 拖曳與放開 | `drag_ok`、`mt_release_ms`、`mt_release_slot`、`mt_releases` | `experiment.js:648` |
| 按住起始圈 | `hold_ok`、`hold_broken`、`hold_press_ms`、`hold_wait_ms`、`hold_ignored`、`pointer_type`（固定 `"mouse"`） | `experiment.js:649` |
| 給 Psi 的答案 | `adapt_resp`、`adapt_corr` | `experiment.js:650` |
| Psi 更新後的狀態 | `psi_alpha`、`psi_beta`、`psi_next_index`、`psi_next_x`、`psi_ties`（練習都是 `null`） | `experiment.js:651` |
| 顯示 | `px_per_deg`、`viewport_w`、`viewport_h`、`fullscreen`、`device_pixel_ratio` | `experiment.js:652` |
| 全螢幕與縮放 | `void`、`fs_exits`、`zoom_events`、`zoom_seen` | `experiment.js:654` |
| 這一題之前的上傳 | `save_ok`、`save_fail`、`save_last_ms`、`save_last_rows`、`save_last_error` | `experiment.js:656` |
| 聲音裝置 | `audio_sample_rate`、`audio_base_latency`、`audio_output_latency` | `experiment.js:657` |
| 時間品質 | `onsets_ms`（JSON 字串）、`late_max_ms`、`frame_gap_max_ms`、`hidden_during_trial` | `experiment.js:658` |

7. **最後一題聲音校準之後**（條件：`s.phase === "adapt_snd"` 而且 `s.block_trial === N_SND`，`experiment.js:663`）
   - 兩個 Psi 各取一次估計：`lc`、`ls`（`experiment.js:664`）。
   - `clip(v, lo, hi)`（`experiment.js:665`）：把值夾在範圍內。
   - 顏色的兩個水準 `c`（`experiment.js:666`）：`GrtPsi.grtIntensities(psiCol, cond.psi.overall_acc, lc)`，再夾在 `cond.colour.arc_range` 之內。
   - 聲音的兩個水準 `sn`（`experiment.js:667`）：同樣的算法，夾在 ±`C.SNR_LIM` 之內。
   - 加進這一列（`experiment.js:668-670`）：`psi_col_alpha`、`psi_col_beta`、`psi_snd_alpha`、`psi_snd_beta`、`final_colour_arc_lo`（= `c[0]`）、`final_colour_arc_hi`（= `c[1]`）、`final_snr_hi`（= `sn[1]`）、`final_snr_lo`（= `sn[0]`）、`snr_token`、`snr_lim`。
   - `N_SND` 受 `maxtrials` 影響（`experiment.js:168`），所以縮短的測試場也會在它的最後一題算出這些值（推論）。

#### (m) `finish()`（674–680 行）

- 被誰呼叫：回饋後空白結束的那筆事件（`experiment.js:624`）。
- 做什麼：`finished = true`（迴圈停止，`experiment.js:675`）；`guard.onTrip = null`（`experiment.js:676`）；移除 `visibilitychange` 監聽（`experiment.js:677`）；清空畫面（`experiment.js:678`）；`done(s.data)`（`experiment.js:679`）。

### 1.13 `GrtWmTrial`（683–688 行）

- 一個自訂的 jsPsych 外掛類別（`experiment.js:683-686`）。`trial(display_element, trial)`（`experiment.js:685`）：呼叫 `prepareTrial(trial.phase, trial.n)` 得到 `s`，交給 `runTrial`；做完時呼叫 `this.jsPsych.finishTrial(data)` 把資料列交給 jsPsych。
- `GrtWmTrial.info`（`experiment.js:687-688`）：名稱 `grt-wm-trial`，兩個參數 `phase`（字串）與 `n`（整數）。
- `prepareTrial` 是在這一題輪到時才執行的，所以 Psi 的提議已經包含前一題的答案（推論，依 `experiment.js:685` 與 `experiment.js:608`）。

### 1.14 整場時間表（690–820 行）

兩個小幫手：

- `page(html, extra)`（`experiment.js:695`）：一頁文字，按空白鍵繼續，之後空 300 毫秒。
- `lab(txt)`（`experiment.js:696`）：把題目表的文字包成 `div.labtext`（保留換行，`index.html:29`）。

依序：

| 順序 | 步驟 | 行 | 內容與檢查 |
|---|---|---|---|
| 1 | Pavlovia 開場 | `experiment.js:692` | 只有 `onPavlovia` 才有；外掛的 `init` 指令 |
| 2 | 預載耳機檢查音 | `experiment.js:693-694` | 沒有 `SKIP_CHECK` 才有；顯示進度條，最長等 600000 毫秒 |
| 3 | 歡迎頁 | `experiment.js:699` | 文字 `cond.text.welcome`；按空白鍵；結束時 `AC.resume()`（這次按鍵讓瀏覽器允許播放聲音，`experiment.js:698`） |
| 4 | 全螢幕頁 | `experiment.js:705-731` | 見下 |
| 5 | 是非題：英語母語 | `experiment.js:740` | `native_english`；答否 → 結束 |
| 6 | 是非題：有線耳機 | `experiment.js:741` | `wired_headphones`；答否 → 結束 |
| 7 | 是非題：夜間濾光已關 | `experiment.js:743` | `night_light_off`；答否 → 結束 |
| 8 | 指標種類 | `experiment.js:750-753` | 見下 |
| 9 | 是非題：用滑鼠 | `experiment.js:754` | `uses_mouse`；答否 → 結束 |
| 10 | 滑鼠檢查 | `experiment.js:755-774` | 見下 |
| 11 | 耳機檢查 | `experiment.js:777-798` | 沒有 `SKIP_CHECK` 才有；見下 |
| 12 | 作業說明 | `experiment.js:802` | 文字 `cond.text.instructions`；按空白鍵 |
| 13 | 滑鼠練習 | `experiment.js:805` | `N_PRAC` 題 `practice_mouse` |
| 14 | 練習結束頁 | `experiment.js:806` | `N_PRAC` 不是 0 才有；文字 `cond.text.practice_done` |
| 15 | 顏色校準 | `experiment.js:807` | `N_COL` 題 `adapt_col` |
| 16 | 休息頁 | `experiment.js:808` | 文字 `cond.text.rest_after_colour` |
| 17 | 聲音校準 | `experiment.js:809` | `N_SND` 題 `adapt_snd` |
| 18 | 存檔中 | `experiment.js:812-813` | 只有 `onPavlovia`；顯示 `cond.text.saving`，等最後一次逐題上傳完成 |
| 19 | Pavlovia 收尾 | `experiment.js:814` | 只有 `onPavlovia`；外掛的 `finish` 指令，帶 `participantId: PID` |
| 20 | 結束頁 | `experiment.js:816-819` | 見下 |
| — | 開始跑 | `experiment.js:820` | `jsPsych.run(timeline)` |

**全螢幕頁**（`experiment.js:705-731`）

- 不收按鍵；資料 `task = "fsgate"`（`experiment.js:705`）。畫面：文字 `cond.text.fs_gate`、按鈕 `#fs-go`、一行訊息 `#fs-msg`（`experiment.js:706-707`）。
- 載入時（`on_load`）：
  - 要求全螢幕但瀏覽器沒有這個功能 → `endEarly`，訊息 `cond.text.fs_unsupported`（`experiment.js:711-713`）。
  - `pass()`（`experiment.js:714-726`）：已經通過、或要求全螢幕而不在全螢幕 → 返回（`experiment.js:715`）；`zoomBad()` 有值 → 在訊息行顯示 `cond.text.zoom_lost`（換行改成空格），返回（`experiment.js:717`）；否則標記通過、停計時器（`experiment.js:718`），400 毫秒後（等視窗長到全螢幕大小，`experiment.js:703-704`）：`armGuard()`（`experiment.js:720`）、填屬性 `fs_gate_ms`、`fs_gate_clicks`、`dpr_start`、`screen_w`、`screen_h`（`experiment.js:721-722`）、結束這一步並記 `zoom_seen`（`experiment.js:724`）。
  - 按鈕按下：`clicks++`，`askFs()` 之後跑 `pass`（`experiment.js:727`）。
  - 另外每 300 毫秒跑一次 `pass`（用別的方式進了全螢幕、或縮放改回來的情況，`experiment.js:728`）。
  - 測試掛鉤 `window.__fsgate`（按鈕的位置，`experiment.js:729-730`）。

**是非題 `ask(name, html, sorry)`**（`experiment.js:736-739`）

- 一頁問題，按 Y 或 N（`experiment.js:736-737`）；資料 `task = "screen"`、`question = name`（`experiment.js:737`）。
- 結束時：把答案（1 或 0）寫進名為 `name` 的屬性（`experiment.js:738`）；答否 → `endEarly`，訊息是 `sorry` 加「沒有記錄任何東西」（`experiment.js:739`）。

**指標種類**（`experiment.js:750-753`）

- `fine`（`experiment.js:750`）：瀏覽器回報有精細指標而且能懸停（`any-pointer: fine` 與 `any-hover: hover`）；瀏覽器沒有 `matchMedia` 時當作真。
- 寫進屬性 `pointer_fine`（`experiment.js:751`）。
- `fine` 為假：排一個 10 毫秒的步驟，結束時 `endEarly`，訊息 `cond.text.no_pointer`（`experiment.js:752-753`）。這個判斷在排時間表時就做了，不是輪到那一步才做。
- 頁面分不出滑鼠和觸控板，兩者都回報 `"mouse"`，所以另外問第 9 步（`experiment.js:748-749`）。

**滑鼠檢查**（`experiment.js:755-774`）

- 不收按鍵；資料 `task = "mousecheck"`（`experiment.js:755`）。畫面：文字 `cond.text.mouse_check`、訊息行 `#mc-msg`、一個 56 像素的白色圓 `#mc-target`（`experiment.js:756-757`）。
- `mv`（`experiment.js:760`）：數滑鼠的移動事件。
- `dn`（按下，`experiment.js:761-770`）：不在圓上或不是左鍵 → 不理（`experiment.js:763-764`）；不是滑鼠 → `refused++`，訊息行顯示 `cond.text.mouse_check_bad`（把 `{type}` 換成瀏覽器回報的種類），不放行（`experiment.js:765`）；是滑鼠 → 移除監聽（`experiment.js:766`）、填屬性 `mouse_check_ms`、`mouse_check_refused`（`experiment.js:767`）、結束這一步並記 `moves_before_click`（`experiment.js:769`）。
- 測試掛鉤 `window.__mousecheck`（`experiment.js:772-773`）。

**耳機檢查**（`experiment.js:777-798`）

- 說明頁（`experiment.js:778-780`）：三個音，其中一個比較小聲，按 1、2、3 選最小聲的。
- 題目表 `cond.headphone_check` 的每一題（題目表現值 6 題）：三個音各一步，播完自動往下，畫面顯示第幾個（`experiment.js:782-785`）；然後一步問哪一個最小聲，資料 `task = "hpcheck"`、`trial`、`answer`、`kinds`（`experiment.js:786-787`）；結束時算 `correct`（`experiment.js:788`）。
- 結果頁（`experiment.js:790-797`）：數答對幾題 `n`（`experiment.js:792`）；填屬性 `hp_correct`、`hp_pass`（`n >= HP_PASS` 為 1，`experiment.js:793`）；通過顯示通過訊息，沒過顯示幾分之幾並請戴好耳機重新載入（`experiment.js:794-795`）；按空白鍵後，`hp_pass` 是 0 就 `endEarly`（`experiment.js:797`）。

**結束頁**（`experiment.js:816-819`）

- 不收按鍵；從 Prolific 來的顯示 3000 毫秒，否則 1500 毫秒（`experiment.js:816`）。
- 開始時設 `completed = true`（`experiment.js:816`）：到這裡資料已存好，這一場算完成（`experiment.js:815`）。
- 文字（`experiment.js:817-819`）：結束感謝語；從 Prolific 來而且有完成碼 → 加一句「將帶你回 Prolific」和連結；從 Prolific 來但沒有完成碼 → 加一句「你的 Prolific ID 已記錄，可以關閉視窗」。
- 這一頁結束後整個時間表做完，jsPsych 呼叫 `on_finish`（1.4），其中 `hooks.done` 決定是否導回。

### 1.15 最外層的 `catch`（821–825 行）

- 鏈上任何沒被 `fatal` 報過的錯誤：訊息開頭不是 `grt_calib:` 的，就用 `fatal` 顯示「An unexpected error stopped the page」（`experiment.js:823`）；然後把錯誤再丟出去（`experiment.js:824`）。

### 1.16 測試用的掛鉤

頁面把一些內部狀態掛在 `window` 上，給自動化驅動程式讀：

| 名稱 | 行 | 內容 |
|---|---|---|
| `window.__pid` | `experiment.js:94` | 受試者編號 |
| `window.jsPsychInstance` | `experiment.js:112` | jsPsych 物件 |
| `window.__psi` | `experiment.js:163` | 兩個 Psi 物件 |
| `window.__hp` | `experiment.js:164` | 耳機檢查的題目（含答案） |
| `window.__zoomBad` | `experiment.js:207` | `zoomBad` 函式 |
| `window.__guard` | `experiment.js:230` | 守衛目前的狀態 |
| `window.__saver` | `experiment.js:287` | 上傳狀態 |
| `window.__prolific` | `experiment.js:299` | 要導去的網址 |
| `window.__hold` | `experiment.js:494`、`experiment.js:546` | 起始圈出現時的位置；選項出現時清掉 |
| `window.__task` | `experiment.js:561-562`、`experiment.js:588` | 選項的位置與這一題的資訊；作答後清掉 |
| `window.__fsgate` | `experiment.js:730`、`experiment.js:723` | 全螢幕按鈕的位置；通過後清掉 |
| `window.__mousecheck` | `experiment.js:773`、`experiment.js:768` | 滑鼠檢查圓的位置；通過後清掉 |

---

## 2. 小檔

### 2.1 `online/grt_calib/index.html`（52 行）

- 函式庫載入（`index.html:9-16`）：四個檔依序從 `js/` 載入——`js/jspsych.js`（`index.html:9`）、`js/plugin-html-keyboard-response.js`（`index.html:11`）、`js/plugin-audio-keyboard-response.js`（`index.html:13`）、`js/plugin-preload.js`（`index.html:15`）。每一個後面跟一行檢查：對應的全域名稱沒被定義，就用 `document.write` 從 unpkg 載入同一版，並附 `integrity` 雜湊（`index.html:10`、`index.html:12`、`index.html:14`、`index.html:16`）。註解說明完整上傳時不會用到 CDN（`index.html:6-8`）。
- `psi.js`（`index.html:18`）：不在任何 CDN 上，缺了由頁面自己報錯（`index.html:17`）。
- Pavlovia 的橋接外掛（`index.html:20`）：從 `lib.pavlovia.org` 載入；載不到只在主控台警告，頁面走本機模式（`index.html:19`）。
- 樣式（`index.html:22-47`）：
  - 整頁灰底白字（`index.html:24`）。
  - `.labtext`（`index.html:29`）：保留換行的實驗室文字；`.labtext.instr`（`index.html:30`）：說明頁字體隨視窗高度縮小。
  - `pre#jspsych-data` 不顯示（`index.html:32`）；`.fatal` 錯誤頁（`index.html:33`）。
  - `#stage` 與它裡面的元素（`index.html:36-40`）：見 1.12 (b)。
  - `#guard` 蓋板（`index.html:42-43`）、`.fsbtn` 按鈕（`index.html:45`）。
  - `touch-action: none`（`index.html:46`）。
- 最後載入 `experiment.js`（`index.html:50`）。

### 2.2 `online/grt_calib/conditions.json`（題目表）

這個題目表**沒有逐題的清單**：每一題的內容是頁面當場決定的（1.11）。它放的是設定、聲音檔的索引、Psi 的格點、顏色表與文字。最上層 20 個鍵（題目表現值）：

| 鍵 | 內容 | 產生器哪裡寫的 |
|---|---|---|
| `design`、`version`、`built`、`plan_seed` | `"grt_calib"`、7、`"2026-12-17"`、20261206 | `make_grt_calib_stimuli.py:492` |
| `built_from` | 六個來源檔的 SHA-256（實驗室程式、`AGRT.py`、`snr_audio.py`、`snr_runtime.py`、顏色表、語音檔） | `make_grt_calib_stimuli.py:493-494` |
| `sound` | `token`、`n_per_level`、`levels`（50 筆）、`fixed`、`mask` | `make_grt_calib_stimuli.py:495-496` |
| `images` | `box` → `box.png` | `make_grt_calib_stimuli.py:497` |
| `headphone_check` | 6 題，每題 `trial`、`files`（三個檔）、`answer`、`kinds` | `make_grt_calib_stimuli.py:498` |
| `bundle_groups` | 14 組：組名 → 檔名清單 | `make_grt_calib_stimuli.py:483-488` |
| `constants` | 從實驗室程式讀出的常數（35 個） | `make_grt_calib_stimuli.py:377-379` |
| `mouse` | `start_radius`、`hit`、`init_dist`、`init_limit`、`min_interval_ms`、`hold_hint_after_ms` | `make_grt_calib_stimuli.py:380-381` |
| `practice` | `n`、`k_lo`、`k_hi` | `make_grt_calib_stimuli.py:383` |
| `display` | `require_fullscreen`、`zoom_tolerance`、`poll_ms` | `make_grt_calib_stimuli.py:384` |
| `save` | `every_trial` | `make_grt_calib_stimuli.py:385` |
| `prolific` | `completion_code`（現值是空字串） | `make_grt_calib_stimuli.py:386` |
| `timing` | `fix_dur`、`start`、`dur`、`mask_dur`、`cue_frame`、`cue_item`、`resp_limit`、`feedback`、`feedback_blank` | `make_grt_calib_stimuli.py:372-375` |
| `geometry` | 19 個值，單位是度（位置、大小、線寬、`px_per_deg_lab`） | `make_grt_calib_stimuli.py:359-369` |
| `psi` | `lapse`、`delta`、`overall_acc`、`wasm_sha256`、`colour`、`sound` | `make_grt_calib_stimuli.py:388-389` |
| `colour` | `lut`、`arc_range`、`fixed_arc`、`fixed_hex`、`lo_hex`（100 個）、`hi_hex`（100 個） | `make_grt_calib_stimuli.py:350-353` |
| `text` | 30 段給受試者看的文字 | `make_grt_calib_stimuli.py:391-420` |

最接近「一筆」的幾種項目：

- `sound.levels` 的一筆（一個音量大小，`make_grt_calib_stimuli.py:457`）：`j`（第幾個大小，0 到 49）、`db`（正半邊格點的值）、`db_mirror`（對稱格點的絕對值）、`hi`（正號那一側的 3 個樣本）、`lo`（負號那一側的 3 個樣本）。
- 一個樣本（`make_grt_calib_stimuli.py:451`）：`file`、`db`、`seed`（字串）、`realised_db`、`peak_scale`。固定水準的 30 個樣本是同樣的格式（`make_grt_calib_stimuli.py:462`）。
- 一個遮蔽樣本（`make_grt_calib_stimuli.py:471`）：`file`、`db`、`seed`、`rms`、`scale`；共 48 個。
- `psi.colour` 與 `psi.sound`（`make_grt_calib_stimuli.py:355-357`）：`range`、`steps`、`beta_range`、`x`（100 個格點）、`first_index`。

### 2.3 `online/grt_calib/bundles/`

- 由 `pack_stimuli.py` 產生。對 `grt_calib` 與 `grt_nocue`，組別直接用題目表的 `bundle_groups`（`pack_stimuli.py:38-39`）。
- 每一組一個檔 `stim_<組名>.json`（`pack_stimuli.py:50`）：一個 JSON 物件，鍵是檔名，值是那個檔的 base64 字串（`pack_stimuli.py:49`）。
- 14 個檔（題目表現值）：`stim_hp.json`（18 個耳機檢查音）、`stim_img.json`（1 張圖 `box.png`）、`stim_fix.json`（30 個固定水準的聲音）、`stim_mask.json`（48 個遮蔽音）、`stim_s0.json` 到 `stim_s9.json`（每個 30 個聲音 = 5 個大小 × 2 個正負號 × 3 個樣本）。
- `index.json`（`pack_stimuli.py:52-53`）：每一組的 `file`、`n`、`mb`。頁面不讀它（`experiment.js` 裡沒有出現這個檔名，用 grep 查過）；頁面用的是題目表的 `bundle_groups`（`experiment.js:121`）。
- 重新打包時，不屬於目前組別的舊 `stim_*.json` 會被刪掉（`pack_stimuli.py:45-47`）。

### 2.4 `online/grt_calib/psi.js`（只看 JavaScript 這一側）

- 外層（`psi.js:36-39`）：同一個檔在瀏覽器裡定義 `window.GrtPsi`，在 node 裡是 `module.exports`。
- 常數：`TIE_TOL`（`psi.js:42`）、`WASM_SHA256`（`psi.js:43`）、`WASM_B64`（`psi.js:44`，編譯好的模組，不讀也不要手改）。
- 內部小工具：
  - `bytesOf(b64)`（`psi.js:46-51`）：base64 → 位元組；node 沒有 `atob` 時用 `Buffer`。
  - `ex`（`psi.js:53`）：模組匯出的函式，還沒建立時是 `null`。
  - `need()`（`psi.js:54`）：`ex` 還沒好就丟錯，好了就回傳它。
  - `pair()`（`psi.js:55`）：從模組的記憶體讀兩個數回來（模組用這個方式回傳一對值）。
  - `ARRAYS`（`psi.js:56`）：陣列名稱 → 模組裡的編號（`x`、`alpha`、`beta`、`prior`、`expectedEntropy`、`lik0`）。

**類別 `Psi`**（`psi.js:58-94`）

- `constructor(cfg)`（`psi.js:61-66`）
  - 收到：`{ x, alpha, beta（各是 [下限, 上限]）, xSteps, aSteps, bSteps, delta }`（`psi.js:59`）。
  - 做什麼：記 `this.delta`（`psi.js:63`）；呼叫模組的 `psi_new` 建立一個物件，拿回代號 `this.h`（`psi.js:64`）；記三個格點數 `A`、`B`、`X`（`psi.js:65`）。
- `_view(which)`（`psi.js:67`）：回傳模組記憶體裡某個陣列的 `Float64Array` 視窗。
- 四個唯讀屬性：`nextIntensityIndex`（下一題提議的格點編號，`psi.js:68`）、`nextIntensity`（那個格點的值，`psi.js:69`）、`nTies`（平手規則決定了幾次，`psi.js:70`）、`nUpdates`（`psi.js:71`）。
- `update(response, forcedIndex)`（`psi.js:76-81`）
  - `response`：0、1，或沒有；其他值丟錯（`psi.js:78`）。
  - `forcedIndex`：重播時用，指定實際呈現的格點；不是合法格點就丟錯（`psi.js:79`）。
  - 呼叫模組的 `psi_update`，沒有的值傳 -1（`psi.js:80`）。不回傳。
- `estimateLambda()`（`psi.js:84`）：回傳 `[alpha, beta]` 的後驗平均。
- `estimateThreshold(thresh, lam)`（`psi.js:89-93`）：回傳 `[低, 高]` 兩個水準；沒給 `lam` 就自己取（`psi.js:90`）。
- 陣列屬性（`psi.js:95`）：`ARRAYS` 的每個名字都變成 `Psi` 的唯讀屬性，例如 `psi.x`；頁面核對格點時讀的就是它（`experiment.js:157`）。

**其他函式**

- `linspace(start, stop, num)`（`psi.js:99-104`）：等距的 num 個點，最後一個強制等於 `stop`。
- `marginalLapse(lapse)`（`psi.js:105`）、`betaRange(dimRange, steps, lapse)`（`psi.js:106`）：都交給模組算。
- `makeDimension(dimRange, steps, lapse, betaRangeGiven)`（`psi.js:111-121`）
  - 回傳：一個 `Psi`。
  - 先自己算 beta 範圍 `own`（`psi.js:112`）。
  - 有給 `betaRangeGiven`：兩端各比一次，相對誤差超過 1e-12 就丟錯（`psi.js:115-117`）；通過就用給的值（`psi.js:118`），這樣 beta 格點和實驗室的 Python 算的完全相同（`psi.js:109-110`）。
  - 建立 `Psi`：刺激範圍與 alpha 範圍都是 `dimRange`，三個格點數都是 `steps`，`delta` 是 `marginalLapse(lapse)`（`psi.js:120`）。
- `grtIntensities(psi, overallAccuracy, lam)`（`psi.js:124`）：`psi.estimateThreshold(整體正確率的平方根, lam)`。頁面只在最後一題用它（`experiment.js:666-667`）。
- `api`（`psi.js:126-128`）：對外的物件，含上述函式、`engine: "wasm"`、`ready`、`bytes`。

**模組的建立**（`psi.js:130-139`）

- 瀏覽器沒有 WebAssembly → `ready` 是一個被拒絕的 Promise（`psi.js:130`）；頁面在等 `ready` 的地方報錯（`experiment.js:136`）。
- 先試同步建立（`psi.js:132-134`）；丟錯就改用非同步的 `WebAssembly.instantiate`（`psi.js:135-138`）。
- 頁面用到的介面一共是：`GrtPsi.ready`、`GrtPsi.WASM_SHA256`、`GrtPsi.engine`、`makeDimension`、`grtIntensities`，以及 `Psi` 的 `x`、`nextIntensityIndex`、`nextIntensity`、`nTies`、`update`、`estimateLambda`（`experiment.js:136`、`experiment.js:151-153`、`experiment.js:157-158`、`experiment.js:308`、`experiment.js:336`、`experiment.js:608`、`experiment.js:614`、`experiment.js:651`、`experiment.js:666`）。

---

## 3. 產生器 `online/make_grt_calib_stimuli.py`（551 行）

這一節裡只寫 `:行號` 的地方，都是指 `make_grt_calib_stimuli.py`。

### 3.1 設定（53–117 行）

- 路徑：`OUT`（輸出資料夾）、`STIM`、`LAB_SCRIPT`（實驗室程式 `GRTv3_ada_EN.py`）、`LUT_JSON`（顏色表）（`make_grt_calib_stimuli.py:58-61`）。
- 線上才有的設定：

| 名稱 | 行 | 現值 | 用在 |
|---|---|---|---|
| `DESIGN` | `make_grt_calib_stimuli.py:63` | `"grt_calib"` | 題目表的 `design`、種子的字首 |
| `VERSION` | `make_grt_calib_stimuli.py:64` | 7（各版改了什麼寫在 `:64-69` 的註解） | 題目表的 `version` |
| `BUILT` | `make_grt_calib_stimuli.py:70` | `"2026-12-17"` | 固定的日期，讓題目表可重現 |
| `PLAN_SEED` | `make_grt_calib_stimuli.py:71` | 20261206 | 只用在耳機檢查的順序 |
| `N_PER_LEVEL` | `make_grt_calib_stimuli.py:72` | 3 | 每個帶正負號的水準幾個噪音樣本 |
| `N_FIXED` | `make_grt_calib_stimuli.py:73` | 30 | 顏色段固定水準的樣本數 |
| `N_MASK` | `make_grt_calib_stimuli.py:74` | 48 | 遮蔽音的數目 |
| `RESP_LIMIT_S` | `make_grt_calib_stimuli.py:75` | 3.0 | 作答時限（秒） |
| `MOUSE_MIN_INTERVAL_MS` | `make_grt_calib_stimuli.py:86` | 4 | 軌跡取樣的最小間隔 |
| `REQUIRE_FULLSCREEN` | `make_grt_calib_stimuli.py:88` | 真 | 要求全螢幕 |
| `ZOOM_TOLERANCE` | `make_grt_calib_stimuli.py:89` | 0.02 | 縮放的容許值 |
| `GUARD_POLL_MS` | `make_grt_calib_stimuli.py:90` | 400 | 守衛定時檢查的間隔 |
| `PROLIFIC_COMPLETION_CODE` | `make_grt_calib_stimuli.py:93` | 空字串 | Prolific 完成碼 |
| `SAVE_EVERY_TRIAL` | `make_grt_calib_stimuli.py:94` | 真 | 每題上傳 |
| `PX_PER_DEG_LAB` | `make_grt_calib_stimuli.py:99` | `1024 / 30.0 * 57.0 * 0.017455` | 實驗室視窗每度幾個像素；註解標明這是假設值（`:95-98`） |
| `LEVELS_PER_BUNDLE` | `make_grt_calib_stimuli.py:100` | 5 | 一個聲音包放幾個大小 |
| `IMAGES`、`FB_FRAMED` | `make_grt_calib_stimuli.py:103-104` | `box.png`；回饋的那一行字 | 給 `online/make_grt_nocue_stimuli.py` 換值用 |

- 要從實驗室程式讀的名稱清單：`CONSTANTS`（`make_grt_calib_stimuli.py:111-118`）、`COLOUR`（`:115`）、`MASK`（`:116`）、`PSI`（`:117`）。

### 3.2 讀實驗室程式而不執行它（124–254 行）

實驗室程式要有 PsychoPy 才能匯入，所以這裡用 `ast`（Python 內建、把原始碼解析成語法樹的模組）只取出需要的那幾句來執行（`make_grt_calib_stimuli.py:8-10`）。

- `_lab_tree()`（`make_grt_calib_stimuli.py:128-130`）：讀 `LAB_SCRIPT` 並解析成語法樹。回傳語法樹。
- `_target_names(node)`（`make_grt_calib_stimuli.py:133-144`）：一個語法節點「定義了哪些名字」。函式定義 → 函式名（`:131-132`）；單一目標的指定 → 那個名字（`:136-137`）；一組名字的指定 → 全部（`:138-139`）；其他（屬性、索引）→ `None`（`:140`）。
- `lab_exec(names, ns)`（`make_grt_calib_stimuli.py:147-165`）
  - 收到：要取的名字、執行用的命名空間。回傳：同一個命名空間。
  - 找出實驗室程式裡所有「只定義這些名字」的語句（`:148`），依行號順序一句一句執行（`:149-150`）。
  - 同一個名字被定義兩次而且值不同 → 停下並報錯（`:155-156`）；函式定義不做這個比較（`:152-153`）。
  - 有名字找不到 → 停下並報錯（`:158-160`）。
- `lab_strings()`（`make_grt_calib_stimuli.py:168-188`）
  - 回傳：文字的字典。
  - 取兩個元件的 `text=`：`text`（歡迎頁）與 `instruction_normal_text`（說明頁）（`:169-171`）。
  - 取所有字面的 `rest_msg`，選開頭是 `Part 1` 的那一個當 `rest_after_colour`（`:173-178`）。
  - 檢查原始碼裡還有四段回饋文字，沒有就停（`:180-182`）；然後把它們放進結果（`:183`）。
- `component_kwargs(name)`（`make_grt_calib_stimuli.py:191-202`）：找到 `name = visual.X(...)` 這一句，回傳它的關鍵字參數中能直接算出值的那些；找不到元件就停。用來讀各元件的大小。
- `load_agrt()`（`make_grt_calib_stimuli.py:205-237`）：把 `AGRT.py` 當模組載入。沒有 PsychoPy 時，先在 `sys.modules` 放替身（`StairHandler`、`TrialHandler` 等，`:209-229`），`AGRT.py` 本身不動。回傳模組。
- `lab_namespace(colour, mask, psi)`（`make_grt_calib_stimuli.py:240-258`）
  - 回傳：裝著實驗室程式的值與函式的命名空間。
  - 一定做：執行 `CONSTANTS`（`:240`）。
  - `colour` 或 `psi`：讀顏色表放進 `_LUT`，執行 `COLOUR`（`:241-244`）。
  - `mask`：匯入 `snr_audio`，執行 `MASK`（`:245-250`）。
  - `psi`：放進 `AGRTHandler`，執行 `PSI`，也就是實驗室程式建立 `agrt` 的那一句（`:251-253`）。

### 3.3 其他小函式（257–336 行）

- `_FixedSeed`（`make_grt_calib_stimuli.py:261-271`）：包住 `snr_audio`，讓 `new_seed()` 回傳指定的種子，其他照舊。
- `mask_file(ns, seed, path)`（`make_grt_calib_stimuli.py:274-286`）：用實驗室程式自己的 `make_mask_noise`，以指定的種子做一個遮蔽音，搬到 `path`。回傳 `(db, rms, scale)`；`scale` 是從實驗室的摘要字串裡切出來的（`:282`）。
- `sha256(path)`（`make_grt_calib_stimuli.py:289-291`）。
- `level_name(j, sign, n)`（`make_grt_calib_stimuli.py:294-295`）：聲音檔名 `s<兩位數 j><p 或 m>_<n>.wav`。
- `psi_wasm_sha256()`（`make_grt_calib_stimuli.py:298-308`）：從 `psi.js` 讀出 `WASM_SHA256` 與 `WASM_B64`，自己算一次雜湊，不符就停。回傳檢查碼，寫進題目表的 `psi.wasm_sha256`（`:384`）。
- `adapt_text(strings, C)`（`make_grt_calib_stimuli.py:311-340`）
  - 回傳：`(歡迎文字, 說明文字)`。
  - 把實驗室文字裡講「這一場的結構」的句子換成線上的說法：歡迎頁一句（`:310-315`）、說明頁的結構一句（`:316-319`）、「速度不重要」換成作答時限（`:321-323`）。
  - 實驗室的 `RESPONSE_MODE` 不是 `mouse` 就停（`:326-327`）。
  - 每一段要被換掉的舊字，和滑鼠說明裡的三句話，都先確認還在原文裡，不在就停（`:328-332`）。
  - `N_MOUSE_PRACTICE` 不是 6 就停（`:333-334`）。
  - 把按鍵的說明換成滑鼠的說明（`:335`），再做上面的替換（`:336`）。

### 3.4 `plan_static(ns)`（339–416 行）

- 收到：`lab_namespace` 的結果。回傳：題目表裡不需要聲音的那一部分（字典）。
- `C`（`make_grt_calib_stimuli.py:346`）；`col`、`snd`：實驗室的兩個 Psi 物件（`:343`）。
- `colour`（`:346-349`）：顏色表的幾個參數、`arc_range`、固定色，以及用實驗室的 `colour_for` 對每個顏色格點算出的 `lo_hex` / `hi_hex`。
- `dim(psi, rng_)`（`:351-353`）：一個維度的 `range`、`steps`、`beta_range`、`x`、`first_index`。
- `geometry`（`:355-365`）：位置與離心度來自常數；各元件的大小用 `component_kwargs` 讀。`gap` 用 `C.get("GAP")`，因為沒有提示的程式沒有這個常數（`:356`）。
- `timing`（`:368-371`）：`cue_frame` 與 `cue_item` 在這裡直接寫 1.0（`:369`）；`feedback_blank` 直接寫 0.3（`:371`）；其他來自實驗室常數或 `RESP_LIMIT_S`。
- 回傳的字典（`:372-416`）：`constants`（去掉幾個已放在別處的名字，`REL_NAME` 的鍵轉成字串，`:373-375`）、`mouse`（`:376-377`）、`practice`（`:379`）、`display`（`:380`）、`save`（`:381`）、`prolific`（`:382`）、`timing`、`geometry`（`:383`）、`psi`（`:384-385`）、`colour`（`:386`）、`text`（`:387-416`）。
- `text` 裡：來自實驗室的有歡迎、說明、休息、四段回饋、四段滑鼠提醒與練習結束語（`:387-388`、`:397-399`）；其餘是線上才有、直接寫在這裡的字（`:390-396`、`:401-416`）。

### 3.5 `main()`（419–508 行）

依序：

1. 切到 repo 根目錄，匯入 `sft_noise`（只用它的種子規則）、`SNRStimulus`（實驗室的混音器）、`make_snr_pilot_stimuli`（耳機檢查音）（`make_grt_calib_stimuli.py:424-428`）。
2. 刪掉舊的 `stim/` 與 `bundles/`，重建 `stim/`（`:426-429`）。
3. `ns = lab_namespace(colour=True, mask=True, psi=True)`（`:430`）。
4. 檢查聲音格點是偶數個、上半全正、下半全負，否則停（`:434-436`）。
5. **聲音**
   - `mixer`（`:441`）；`make(db, seed, name)`（`:443-447`）：混一個檔、搬到 `stim/`、回傳樣本的記錄。
   - 每個大小 `j`（`:450-457`）：`m` 取正半邊的格點值（`:451`），`mirror` 取對稱格點的絕對值（`:452`）；正負兩側各做 `N_PER_LEVEL` 個，種子是 `seed_for(DESIGN, "snd", j, key, n)`（`:456`）。
   - 固定水準 `N_FIXED` 個（`:458`）。
6. **遮蔽音** `N_MASK` 個，用 `mask_file`（`:462-466`）。
7. **圖片**：把 `IMAGES` 的檔從 `stimuli/` 複製到 `stim/`（`:469-471`）。
8. **耳機檢查音**（`:474-475`）：用 `PLAN_SEED` 的亂數。
9. `static = plan_static(ns)`（`:477`）。
10. **聲音包的分組**（`:478-483`）：`hp`、`img`、`fix`、`mask`，再把水準每 `LEVELS_PER_BUNDLE` 個大小一組，叫 `s0`、`s1`……；沒有圖片時去掉 `img`（`:480-481`）。
11. 組出 `cond` 並寫 `conditions.json`（`:485-494`）。
12. 畫 `timeline.png`（`:495`）。
13. 印出統計（`:497-508`）：格點與檔案數、大小、要求與實際 SNR 的最大差、被峰值限制的檔數、下一步的指令、格點的鏡像不對稱量。

### 3.6 `timeline_figure`、`snr_audio_token`、進入點（511–551 行）

- `timeline_figure(cond, path)`（`make_grt_calib_stimuli.py:517-545`）：用題目表的 `timing` 畫一題的時間軸（畫面、聲音、滑鼠三列），存成 PNG。
- `snr_audio_token(token)`（`:542-544`）：回傳語音檔的相對路徑（給 `built_from` 用）。
- 進入點（`:547-551`）：帶 `--timeline` 只重畫時間軸；否則跑 `main()`。

### 3.7 為沒有提示的專案留的分支

- `online/make_grt_nocue_stimuli.py` 用自己的值暫時換掉這個模組的 `OUT`、`LAB_SCRIPT`、`DESIGN`、`IMAGES`、`CONSTANTS`、`adapt_text`、`plan_static` 等，再呼叫這裡的 `main()`（那個檔的 `configured`，`make_grt_nocue_stimuli.py:158-172`，呼叫在 `make_grt_nocue_stimuli.py:187`；這個檔裡對應的說明在 `make_grt_calib_stimuli.py:101-102`）。
- 這個檔裡因此而有的寫法：`IMAGES` 可以是空的（`:103`、`:480-481`）；`gap=C.get("GAP")`（`:356`）；`psi_wasm_sha256` 讀的是 `OUT` 底下的 `psi.js`（`:300`）。

---

## 4. 轉換器 `online/pavlovia_to_grt_calib_csv.py`（384 行）

這一節裡只寫 `:行號` 的地方，都是指 `pavlovia_to_grt_calib_csv.py`。

用法與輸出寫在檔頭（`pavlovia_to_grt_calib_csv.py:1-28`）：輸入 Pavlovia 或本機下載的 CSV，輸出 `data/<id>_grt_calib_online.csv`、`.json`、`_posterior.npy`，另可用 `--plot` 畫圖。

### 4.1 常數與欄位清單（43–79 行）

- `DESIGNS`（`pavlovia_to_grt_calib_csv.py:45-46`）：兩個線上 GRT 專案各一筆：實驗室的 `expName`、實驗室程式檔名、輸出檔名的字尾、多出來的欄位。`grt_nocue` 多一欄 `procedure`。
- `SLOTS`（`:48`）：`UR, UL, BL, BR`。
- `MT_COLS`（`:49`）：`mouse_measures.columns()` 給的量數名稱，前面沒有 `mt_` 的加上。
- `LAB_COLS`（`:50-61`）：實驗室程式自己的欄位，照它寫檔的順序；中間插入 `MT_COLS`（`:58`）。共 101 欄（用程式數過）。
- `ONLINE_COLS`（`:62-77`）：只有線上頁面才有的欄位，照版本分段註解。共 73 欄。
- `PLAN`、`EXP_NAME`、`SUFFIX`（`:47`、`:78-79`）：模組層的三個常數。

### 4.2 小函式（82–97 行）

- `pylist(s)`（`:82-84`）：把頁面的 `[0,3,2,1]` 改成實驗室寫清單的樣子 `[0, 3, 2, 1]`。
- `pybool(v)`（`:87-88`）：`true` / `false` → `True` / `False`。
- `plan_index(plan)`（`:91-97`）：回傳「檔名 → 題目表裡那個樣本的記錄」，涵蓋所有水準、固定水準、遮蔽音。
- 從別的檔匯入：`val`（把空字串與 `null` 當成 `None`）、`write_if_same_or_new`（已有內容不同的檔就不覆蓋，除非 `--force`）（`:40`）；`mouse_measures`（`:41`）。

### 4.3 `replay(rows, finals, design)`（100–145 行）

用實驗室的 `AGRT.py` 把記錄下來的整場重跑一次。

- 收到：工作記憶試次的列、頁面算的最後數值、專案名。回傳：`(摘要字典, 兩個後驗分布)`。
- 取得實驗室的 Psi：`grt_nocue` 先用那個專案的設定再呼叫 `lab_namespace(psi=True)`（`:104-107`）；否則直接呼叫（`:109`）。`agrt`（`:110`）。
- 對兩段各自的 Psi（`:112`），每一列（`:113-131`）：
  - `k` = 頁面記的格點編號，`own` = `AGRT.py` 自己現在的提議（`:114`）。
  - 相同 → `proposals_same` 加一（`:116-117`）。
  - 不同：看頁面選的那一格的期望熵是否和最小值相差在 1e-12 以內；是 → 算平手 `ties_resolved`（`:119-121`）；不是 → 記進 `proposals_different`（`:123`）。不論哪一種，都把 Psi 的提議改成實際呈現的那一格（`:124`）。
  - 格點值和 `adapt_x` 不完全相等 → 停下並報錯（`:125-126`）。
  - 有 `adapt_resp` 才 `psi.update`（`:127-128`）；沒作答或作廢的題不更新。
  - 比較估計值：alpha 的絕對差、beta 的相對差，各記最大的（`:129-131`）。
- 兩段都跑完：用 `AGRT.py` 算主實驗的水準並夾在範圍內（`:132-136`），放進 `agrt_py`，並附上兩個顏色的色碼（`:137-139`）。
- 和頁面的最後數值比，記最大差 `max_abs_final_diff`（`:140-141`）。
- `agrees_with_agrt_py`（`:142-143`）：沒有不同的提議，而且三個差都小於 1e-9。
- `post`（`:144`）：兩個 Psi 的後驗分布。
- 滑鼠練習的列不在這兩段裡，所以不重跑（推論，依 `:112-113` 只取 `adapt_col` 與 `adapt_snd`）。

### 4.4 `plot(out, summ, path, truth)`（148–180 行）

- 兩個圖格，顏色段與聲音段各一（`:155-157`）。每格畫：每題的水準（實心 = 答 1，空心 = 答 0，`:166-168`）、Psi 的 alpha 走勢與 ±beta 的帶（`:164-165`）、主實驗的兩個水準（`:171-174`）；有 `truth` 時畫模擬觀察者的 alpha（`:169-170`）。
- 圖裡的字是英文（`:149-150`）。

### 4.5 `convert(...)`（183–368 行）

- 收到：檔案路徑、`new_id`、`force`、`do_replay`、`outdir`、`plot_path`、`truth`（`:183`）。回傳：摘要字典 `summ`（`:368`）。

**檢查**

- 讀 CSV（`:184-185`）；只留 `task == "wm"` 的列，照 `trial_i` 排序（`:186`）；一列都沒有就停（`:187-188`）。
- `design` 不在 `DESIGNS` 裡就停（`:190-192`）。
- 讀那個專案的 `conditions.json`（`:194-195`）；檔裡記的 `version`、`built` 和題目表不同就停（`:196-198`）。
- 沒給 `--id` 而且檔裡的編號不是從連結來的（`id_source` 不是 `link`）就停（`:199-200`）。
- `stored`（`:203`）：檔裡有 Pavlovia 外掛的列 → `source = "pavlovia"`，否則 `"local download"`（`:204`）。
- 題目表的位置順序不是 `SLOTS` 就停（`:212-213`）。

**逐列轉換**（`:214-251`）

- 四個項目與提示的聲音：檔名要在題目表裡，而且種子與 dB 和題目表一致；不一致記進 `bad`（`:215-218`）。遮蔽音同樣比對種子（`:219-221`）。
- `row`：先把 `LAB_COLS`、`ONLINE_COLS` 與專案多的欄位從原列照抄，空值變 `None`（`:223`）。
- 再改寫成實驗室的寫法（`:224-230`）：
  - `participant`、`expName`、`source`（`:224`）。
  - 布林值：`is_practice`、`mask_visual`、`mask_audio`、`is_correct`（`:225`）。
  - 清單：`quad_content`、`time_perm`、`opt_perm`（`:226`）。
  - `rt` 從毫秒換成秒（`:227`）。
  - `cue_audi` = 提示的檔名；`POS_cue`、`target_pos` = 對應象限的座標（`:228`）。
  - `snd_probe`、`snd_mask`、`snd_item0` 到 `snd_item3`：照實驗室的摘要字串格式重組（`summary`，`:206-208`；`:229-232`）。
- 滑鼠軌跡（`:234-250`）：
  - 用這一列的 `px_per_deg` 把像素換成度、毫秒換成秒（`:234-236`）。
  - `mouse_measures.measures_to_release(...)`（`:243-244`）：放開時在某個選項上 → 量數只算到放開為止，`mt_end = "release"`，`mt_confirm_time` 是放開到點擊的時間；否則算到最後一個樣本（`:237-241` 的說明）。
  - 寫回換算後的 `mt_x`、`mt_y`、`mt_t`（`:246`）與所有量數（`:247`）。
  - 頁面自己記的 `mt_init_ms` 和量數算的開始移動時間要是同一件事：一個有一個沒有、或相差超過 0.002 秒，記進 `bad_init`（`:248-250`）。
- 全部轉完後：`bad` 不是空的就停（`:252-253`）；`bad_init` 不是空的就停（`:255-256`）。

**重跑與摘要**

- `finals`（`:259-260`）：最後一列裡有值的那八個最後數值。
- `do_replay` 為真就呼叫 `replay`；匯入失敗（沒有 numpy / scipy）只印訊息並略過（`:262-266`）。
- `block_summary(ph)`（`:272-292`）：一段的摘要。`ans` 是有 `adapt_resp` 的列（`:276`）。滑鼠部分（`:278-287`）：幾個量數的中位數、改變主意的題數、起步太晚的題數、按住被打斷的題數、沒拖到選項就放開的題數、放開在別的選項上的題數、提示項目被延後超過 50 毫秒的題數、點在選項外的次數等。`n_void`（`:288`）：作廢題數。回傳題數、作答數、沒作答數（不含作廢）、答對數、反應時間中位數、用過幾個不同的水準、最後的 alpha 與 beta（`:290-292`）。
- `is_test`（`:294`）：用了 `maxtrials` 或 `speed`。`complete`（`:295`）：兩段的列數都等於題目表的題數。
- `summ`（`:297-321`）包含：身分與來源（`:297-299`）、是否完整與是否測試（`:299`）、三段的摘要（`:300`）、`file_kind`（檔名以 `_trials.csv` 結尾 → 逐題上傳的檔，`:303`）、最後一題之前的上傳次數（`:304`）、最後數值與顏色（`:305-306`）、Prolific 的三個值（`:308`）、篩選題的答案（`:309-311`）、耳機檢查（`:312`）、顯示（`:313-317`）、聲音裝置（`:318`）、時間品質（`:319-320`）、重跑結果與瀏覽器字串（`:321`）。

**寫檔**

- 輸出資料夾預設 `data/`（`:323`）；檔名 = 編號 + 專案的字尾（`:325`）。
- CSV：欄位順序 `LAB_COLS + ONLINE_COLS + 專案多的欄位`，行尾 `\r\n`（`:327`）；用 `write_if_same_or_new` 寫（`:328`）。JSON 同樣（`:329`）。
- 後驗分布：已有不同內容的 `.npy` 而且沒有 `--force` 就停；否則存檔（`:330-335`）。
- 有 `plot_path` 就畫圖（`:337-338`）。
- 印出摘要（`:340-367`）：題數與是否完整、兩段的 Psi 估計與滑鼠量數、主實驗的水準、重跑結果（不一致時加警告，`:360`）、全螢幕與縮放、時間品質、耳機檢查與總時間。

**頁面有但 CSV 不帶的欄位**（比對 `experiment.js:627-661` 與 `pavlovia_to_grt_calib_csv.py:57-84`，用程式比過）：`task`、`psi_ties`、`save_last_error`、`fs_gate_clicks`、`hp_correct`、`hp_pass`，以及整場層級的 `id_source`、`design`、`version`、`built`、`test_maxtrials`、`test_speed`、`user_agent`、三個 Prolific 值。其中整場層級的值大多進了 JSON 摘要（`pavlovia_to_grt_calib_csv.py:351-353`、`pavlovia_to_grt_calib_csv.py:364`、`pavlovia_to_grt_calib_csv.py:377`）。頁面的 `mt_n` 會被量數算出的 `mt_n` 蓋掉（`pavlovia_to_grt_calib_csv.py:268`；推論）。

### 4.6 命令列（371–384 行）

- 參數：一個或多個檔（`:373`）、`--id`（`:374`）、`--force`（`:375`）、`--no-replay`（`:376`）、`--outdir`（`:377`）、`--plot`（`:378`）、`--truth`（`:379`）。
- 給了 `--id` 又給多個檔 → 報錯（`:381-382`）。
- 每個檔呼叫一次 `convert`（`:383-384`）。

---

## 5. 測試驅動 `online/grt_calib_browser_test.js`（323 行）

這一節裡只寫 `:行號` 的地方，都是指 `grt_calib_browser_test.js`。

- 做什麼：用無畫面的 Chromium 把頁面從頭跑到尾，由一個模擬觀察者作答，並存下資料檔（`grt_calib_browser_test.js:1`）。不是實驗的一部分（`:48`）。
- 命令列（`:52-61`）：`--dir=` 選專案資料夾，預設 `grt_calib`（`:52-54`）；輸出檔（`:56`）；額外的網址參數（`:57`）；觀察者設定的 JSON（`:58`）；截圖資料夾（`:59`）；`speed` 從網址參數裡讀出來（`:61`）。
- `OBS`（`:58`）：觀察者的 alpha / beta（`col`、`snd`）、`lapse`、`seed`，以及各種行為的比例或清單：`miss`、`detour`、`pause`、`letgo`、`latepress`、`earlyrelease`、`fsexit`、`zoom`、`pavlovia`、`failuploads`、`prolific`。
- `rnd`（`:63-64`）：自己的 mulberry32，讓一次執行可以重現。
- `answer(task)`（`:67-74`）：照 Psi 的模型算出答 1 的機率，抽一個答案 `r`（`:69`）；找出顯示那個答案的選項位置（`:71-72`）；隨機挑一個回傳位置編號（`:73`）。
- `glide(page, from, to, ms, steps)`（`:76-81`）：把滑鼠沿直線分幾步移過去。
- `serve(damage)`（`:84-95`）：在本機一個空的埠上提供專案資料夾；`damage` 可以讓某個檔不存在或換成別的內容。
- `failures()`（`:97-123`）：五種「檔案壞掉」的情況（`:99-105`），每一種都要看到指名那個檔的錯誤頁，而且實驗沒有開始（`:116-117`）。用 `--failures` 執行（`:125`）。
- 主流程（`:126-323`）：
  - 開瀏覽器，用真實視窗大小（`:130-131`）。
  - 沒有 `pavlovia` 設定：擋掉 Pavlovia 的外掛，頁面走本機模式（`:136`）。有：載入真的外掛（測試用的副本，`:148`），用替身回答它的請求——設定檔（`:149`）、開 session（`:153`）、收結果並可故意拒絕（`:154-162`）、關 session（`:163`）。
  - 先開一頁確認佔位的編號 `participant=test` 會被換掉（`:171-176`）。
  - Prolific：用假造的三個參數（`:178`）、替身頁（`:181`）、可以把題目表的完成碼換成測試值而不動檔案（`:182-185`）。
  - 迴圈（`:193-281`）每 40 毫秒看一次頁面狀態（`:198-204`、`:280`），依狀態做一件事：
    - 看到資料或錯誤頁 → 結束（`:194`、`:197`）；蓋板的按鈕 → 按它（`:196`）。
    - 全螢幕按鈕 → 點它（`:212-215`）。
    - 滑鼠檢查 → 移過去點一下（`:216-219`）。
    - 起始圈（`window.__hold`）→ 視設定先離開全螢幕或改縮放（`:222-235`），然後移到圈上按住（`:239-240`）；可以故意晚按或提早放開（`:237-238`、`:243`）。
    - 選項（`window.__task`）→ `answer` 決定位置（`:247`）；可以故意不答（`:249`）、繞路（`:254-257`）、中途停頓（`:258-261`）、半路放開（`:262-265`）；移到選項上、放開、再點一下確認（`:266-269`）。
    - 文字頁 → 按空白鍵、`y`、或耳機檢查的正確答案（`:273-279`）。
  - 結束後：取出 CSV（`:282`）；有 Pavlovia 替身時寫出上傳記錄與最後一次逐題上傳的檔（`:283-292`）；寫輸出檔（`:293`）；印出觀察者的參數與頁面 Psi 的估計等摘要（`:305-314`）；Prolific 的去向（`:315-320`）。
  - 有頁面錯誤或沒有資料 → 結束碼 1（`:322`）。

---

## 6. 看到但沒有動的地方

只列出看到的，沒有改任何檔。這一節的行號都寫完整檔名。

1. `experiment.js:645` 的註解寫軌跡時間是 "ms from the start click"；程式的零點是選項出現的時刻 `onset`（`experiment.js:547`、`experiment.js:555`），同一個檔的 `experiment.js:478-479` 也這樣寫。
2. `experiment.js:424` 算出 `tTask`，之後這個檔裡沒有用到（`task` 事件的時間是在 `experiment.js:541` 用「現在 + `ms(T.cue_item)`」排的）。
3. `experiment.js:516-526` 的 `onMove` 不呼叫 `maybeCue()`：按著鍵離開起始圈再移回來，提示項目不會因此開始，要重新按下（推論；是否有意，程式碼裡沒寫）。
4. `experiment.js:534` 的提醒計時器用 `MOUSE.hold_hint_after_ms` 的實際毫秒，不除以 `SPEED`；`experiment.js:563` 的註解只說明了作答時限不除，檔頭 `experiment.js:26` 寫的例外也只有作答時限。
5. `make_grt_calib_stimuli.py:34-35` 的檔頭說作答時限「2.5 s since the answer is given with the mouse」，`make_grt_calib_stimuli.py:65` 的版本註解也寫 2.5 s；實際的 `RESP_LIMIT_S` 是 3.0（`make_grt_calib_stimuli.py:75`）。
6. `make_grt_calib_stimuli.py:100` 的註解寫「5 magnitudes x 2 signs x 6 samples = 60 files, about 4.3 MB」；`N_PER_LEVEL` 是 3（`make_grt_calib_stimuli.py:72`），目前每個聲音包是 30 個檔、約 2.15 MB（`bundles/index.json` 現值）。
7. `make_grt_calib_stimuli.py:101` 寫「The three names below」，下面只有兩個名字：`IMAGES`（`make_grt_calib_stimuli.py:103`）與 `FB_FRAMED`（`make_grt_calib_stimuli.py:104`）。
8. `make_grt_calib_stimuli.py:324` 的註解寫「online the options take a key」；線上現在是用滑鼠作答（`make_grt_calib_stimuli.py:330-331`）。
9. `make_grt_calib_stimuli.py:473` 的註解提到「the key picture on the instruction page」；`IMAGES` 只有 `box`（`make_grt_calib_stimuli.py:103`，同一行的註解說按鍵圖從第 3 版起不顯示）。題目表仍有 `geometry.keys_image`（`make_grt_calib_stimuli.py:367`），`index.html:31` 仍有 `.keys` 樣式；`experiment.js` 裡兩者都沒有用到（用 grep 查過）。`geometry` 的 `text_height`、`text_wrap`、`background` 在 `experiment.js` 裡也沒有用到（用 grep 查過）。
10. `make_grt_calib_stimuli.py:531` 的時間軸圖，滑鼠那一列在作答階段的標籤是「let go, move, click an option」（先放開再移動）；頁面現在的做法是按著拖到選項上才放開、再點一下（`experiment.js:567-570`）。
11. `make_grt_calib_stimuli.py:361` 是一行只有空白的行，夾在 `geometry = dict(...)` 的參數中間。
12. `pavlovia_to_grt_calib_csv.py:54` 的 `PLAN`、`pavlovia_to_grt_calib_csv.py:85` 的 `EXP_NAME`、`pavlovia_to_grt_calib_csv.py:86` 的 `SUFFIX` 在這個檔裡沒有被使用（`convert` 用的是 `DESIGNS`：`pavlovia_to_grt_calib_csv.py:204-205`、`pavlovia_to_grt_calib_csv.py:240`、`pavlovia_to_grt_calib_csv.py:381`）；在 `tests/` 與 `analyze/` 裡也沒有找到對這三個名字的引用（用 grep 查過）。
13. `pavlovia_to_grt_calib_csv.py:76` 的註解寫「the two yes/no questions」；頁面現在有四題是非題（`experiment.js:740-743`、`experiment.js:754`），四個答案的欄位分散在 `pavlovia_to_grt_calib_csv.py:76`、`pavlovia_to_grt_calib_csv.py:78`、`pavlovia_to_grt_calib_csv.py:84`。
14. 頁面每題寫的 `psi_ties`（`experiment.js:651`）、`save_last_error`（`experiment.js:656`）與全螢幕頁填的 `fs_gate_clicks`（`experiment.js:721`）不在轉換器的欄位清單裡（`pavlovia_to_grt_calib_csv.py:57-84`），轉出的 CSV 沒有這三欄（用程式比過）。
15. `grt_calib_browser_test.js:9` 的檔頭寫觀察者「presses the key of one of the two options」；實際是用滑鼠點（`grt_calib_browser_test.js:280-283`）。`grt_calib_browser_test.js:71` 的 `SLOT_KEY` 定義後沒有被使用（用 grep 查過）。`grt_calib_browser_test.js:12-13` 的「clicks the start circle」和 `grt_calib_browser_test.js:18-19` 的「presses … holds」是兩個版本的說法並存。
16. `grt_calib_browser_test.js:291` 的註解寫「the two requirement questions」；這個分支現在回答的是四題是非題（`experiment.js:740-743`、`experiment.js:754`）。
17. `PROGRAM_MAP.md` 第 232 行（「小檔」表）寫 `grt_calib_browser_test.js` 的 `answer`、`glide`、`serve`、`failures` 在 61、70、78、91 行；現在是 `grt_calib_browser_test.js:73`、`grt_calib_browser_test.js:89`、`grt_calib_browser_test.js:97`、`grt_calib_browser_test.js:110`（各差 6）。第 230 行說 `psi.js`「檔尾是編譯好的模組」；`WASM_B64` 現在在 `psi.js:44`，不在檔尾。第 141 行（工具表）寫產生器的設定在「62–111」；現在是 `make_grt_calib_stimuli.py:63-121`。
