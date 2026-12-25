# 06 線上 GRT、沒有提示的版本：`online/grt_nocue/`

這份文件怎麼讀：

- 沒有特別標記的句子，都是直接讀程式碼得到的，後面附 `檔名:行號`。
- 「（推論）」= 程式碼沒有直接寫，是從讀到的幾行推出來的。
- 「（讀檔）」= 這次用 `python3 -c` 把 `online/grt_nocue/conditions.json` 打開讀到的值，不是程式碼。
- `experiment.js:N` 一律指 `online/grt_nocue/experiment.js`。原本有提示的那一支寫成 `grt_calib/experiment.js:N`。
- 其他檔名都在 `online/` 底下：`make_grt_nocue_stimuli.py`、`make_grt_calib_stimuli.py`、`pavlovia_to_grt_calib_csv.py`、`grt_calib_browser_test.js`、`pack_stimuli.py`、`check_pavlovia_deploy.py`；`index.html`、`README.md`、`MANIFEST.sha256`、`.gitignore`、`make_procedure_figure.py` 指 `online/grt_nocue/` 裡的那一個。

## 總覽

1. 這是一個在受試者瀏覽器裡跑的網頁（用 jsPsych 7，一套把實驗拆成一頁一頁依序執行的函式庫）。內容是 GRT 的兩段適應性校準：顏色 72 題、聲音 72 題，前面加 6 題滑鼠練習，之後沒有主實驗（`experiment.js:1-2`、`experiment.js:25-26`）。
2. 和有提示的版本只差一題的後半：學習、遮蔽之後出現起始圈，左鍵一按住，作答畫面馬上出現（中央是探測的顏色方塊、聲音播一次、四個角落各一個空框），受試者拖到「這個項目剛才出現的角落」再點那個框（`experiment.js:9-12`、`experiment.js:16-19`）。
3. 答案是一個位置；計分用的是「學習時在那個角落的項目」，所以 `opt_perm` 就是 `quad_content`（`experiment.js:13-14`、`experiment.js:385`）。
4. 專案由這些檔案組成：`experiment.js`（頁面程式，人手寫的原始檔，`make_grt_nocue_stimuli.py:21`）；`index.html`、`psi.js`、`js/` 五個檔（建置時從 `online/grt_calib/` 複製，`make_grt_nocue_stimuli.py:49-50`、`make_grt_nocue_stimuli.py:175-179`）。
5. `conditions.json`（題目表）、`stim/*.wav`、`timeline.png` 由共用的產生器寫出（`make_grt_calib_stimuli.py:493`、`make_grt_calib_stimuli.py:495`），這裡是 `make_grt_nocue_stimuli.py` 換上自己的設定去跑它（`make_grt_nocue_stimuli.py:186-187`）。
6. `bundles/stim_*.json` 與 `bundles/index.json` 由 `pack_stimuli.py` 寫（`pack_stimuli.py:48-53`）；`MANIFEST.sha256` 由 `check_pavlovia_deploy.py --write-manifest` 寫（`MANIFEST.sha256:2`）；`README.md` 是人手寫的說明。
7. 一場的順序：載入題目表與聲音包 → 建兩個 Psi 物件並和題目表核對 →（Pavlovia 才有）初始化 → 歡迎頁 → 全螢幕頁 → 三個是非題 → 滑鼠是非題與滑鼠檢查 → 耳機檢查 → 說明 → 6 題滑鼠練習 → 72 題顏色校準 → 休息 → 72 題聲音校準 →（Pavlovia 才有）存檔 → 結束頁（`experiment.js:697-827`）。
8. 每做完一題工作記憶試次，就把到目前為止的全部資料上傳一次（`experiment.js:298`）。
9. 還沒有部署：`README.md:141`。Prolific 完成碼在原始碼裡是空字串（`make_grt_nocue_stimuli.py:53`）。

---

## 1. `online/grt_nocue/experiment.js`（833 行），依檔案順序

### 1.1 檔頭註解（`experiment.js:1-41`）

- 說明這一頁是什麼、和 `grt_calib` 差在哪（`experiment.js:4-14`）。
- 說明滑鼠作答的做法：遮蔽結束出現起始圈，按住左鍵，作答畫面在按住的那一刻出現，按著拖到框上、放開、再點一下確認；時限是 `timing.resp_limit` 秒（`experiment.js:16-20`）。
- 只接受 `pointerType` 是 `"mouse"` 的事件。`pointerType` 是瀏覽器在每個指標事件上附的裝置種類；觸控板也回報 `"mouse"`，頁面分不出來，所以另外用問的（`experiment.js:21-23`）。
- 註解裡引用的實驗室行號是 `GRTv3_ada_EN.py` 的（和 `grt_calib` 共用的規則），不是 `GRTv3_nocue_EN.py` 的（`experiment.js:30-31`）。
- 數字（時間、大小、格點、文字）不寫在這個檔案裡，由 `make_grt_nocue_stimuli.py` 從 `GRTv3_nocue_EN.py` 讀進 `conditions.json`（`experiment.js:31-32`）。
- 列出網址參數（`experiment.js:35-39`）。
- 種子一律存成字串，因為 63 位元的整數存成 JavaScript 數字會被四捨五入（`experiment.js:41`）。

### 1.2 網址參數（`experiment.js:43-50`）

`params` 是網址問號後面的參數（`experiment.js:43`）。

| 參數 | 讀進哪個名稱 | 怎麼讀 | 改變什麼 |
|---|---|---|---|
| `skipcheck=1` | `SKIP_CHECK`（`experiment.js:44`） | 等於字串 `"1"` 才成立 | 不載入耳機音的聲音包（`experiment.js:134`）；啟動時不檢查耳機音檔（`experiment.js:154`）；時間表不放預載頁（`experiment.js:700`）與整段耳機檢查（`experiment.js:784`） |
| `maxtrials=N` | `MAX_TRIALS`（`experiment.js:45`） | `parseInt`，沒有就是 `null` | 三段各只跑 `min(N, 原本題數)` 題：`N_COL`、`N_SND`（`experiment.js:179-180`）、`N_PRAC`（`experiment.js:187`）；寫進每一列的 `test_maxtrials`（`experiment.js:319`）。序列位置的計畫仍照完整長度抽（`experiment.js:183-185`、`experiment.js:188`） |
| `speed=K` | `SPEED`（`experiment.js:46`） | `parseFloat`，最小 1，沒有就是 1 | 經過 `ms()` 的畫面時間都除以 K（`experiment.js:429`）；學習與遮蔽聲音的起點也除以 K（`experiment.js:474`）；作答時限不除（`experiment.js:570-571`）；寫進 `test_speed`（`experiment.js:319`） |
| `order_seed=N` | `ORDER_SEED`（`experiment.js:47`） | `parseInt` 後轉成 32 位元無號整數；沒有就隨機抽一個 32 位元整數 | 整場所有隨機抽取的種子（`experiment.js:181`）；寫進每一列的 `order_seed`（字串，`experiment.js:319`） |
| `participant=ID` | `participantId()`（`experiment.js:96-101`） | 見 1.5 | 每一列的 `participant` 與 `id_source`（`experiment.js:318`）；本機下載檔名（`experiment.js:118`）；每題上傳的檔名（`experiment.js:288`） |

另外三個名稱：

- `HP_PASS = 5`：耳機檢查要答對幾題才算通過（`experiment.js:48`，用在 `experiment.js:800-801`）。
- `BAD_IDS`：不接受當受試者代號的字串清單（`experiment.js:49`）。
- `onPavlovia`：頁面上有沒有 Pavlovia 的外掛 `jsPsychPavlovia`（`experiment.js:50`）。外掛由 `index.html:20` 載入；載不到就是本機模式。

### 1.3 Prolific 參數與離開頁面（`experiment.js:51-62`）

- `PROLIFIC`：從網址讀 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID`，沒有就是空字串（`experiment.js:55`）。
- `FROM_PROLIFIC`：`PROLIFIC.pid` 不是空字串（`experiment.js:56`）。
- `PROLIFIC_RETURN`：提早結束時加在訊息後面的一句，請受試者回 Prolific「return your submission」（`experiment.js:57`）。
- `leaving` 與一個 `beforeunload` 監聽（`experiment.js:61-62`）：`leaving` 為真時攔下這個事件，其他監聽就收不到。用途寫在註解：Pavlovia 的外掛每次離開頁面都會問「要離開嗎」，資料存好、頁面自己要把人送走時這個問題是錯的（`experiment.js:58-60`）。`leaving` 只在送回 Prolific 的那一刻設成真（`experiment.js:312`）。
- 回 Prolific 的其餘部分在 1.10。

### 1.4 自我檢查：`fatal`、`LIBS`、`BROKEN`（`experiment.js:64-77`）

- `fatal(what)`（`experiment.js:65-70`）
  - 收到：一段 HTML 文字，說明哪裡出錯。
  - 做的事：把 `fatal.shown` 設成真（之後 `say` 不再覆蓋畫面，`experiment.js:66`、`experiment.js:130`）；把整個頁面換成「The session could not start.」加上 `what`（`experiment.js:67-68`）；丟出一個訊息以 `"grt_nocue: "` 開頭的錯誤（`experiment.js:69`）。
  - 不回傳（一定丟錯）。最外層的 `catch` 靠這個開頭分辨「已經報過的錯」（`experiment.js:830`）。
- `LIBS`：四個函式庫檔名和它們應該定義的全域名稱的型別（`experiment.js:71-72`）。
- `BROKEN`：缺了哪些檔。`js/jspsych.js` 缺的話只報它一個，因為其他外掛都建在它上面；`psi.js` 缺（`GrtPsi` 沒定義）另外加上（`experiment.js:73-76`）。
- `BROKEN` 不是空的就呼叫 `fatal`（`experiment.js:77`）。

### 1.5 小工具（`experiment.js:79-103`）

- `loadJson(name)`（`experiment.js:79-83`）
  - 收到：檔名。回傳：一個 Promise（「之後才會有結果」的物件），結果是解析好的 JSON。
  - 分支：伺服器回的不是成功 → 丟錯，訊息含檔名與狀態碼（`experiment.js:80`）；內容不是完整的 JSON → 丟錯，訊息含到了幾個字元（`experiment.js:81`）；其他錯誤（例如連不上）→ 包成含檔名的訊息（`experiment.js:82`）。
- `makeRng(seed)`（`experiment.js:87-93`）
  - 收到：種子。回傳：三個函式 `rnd`（0 到 1 的小數）、`int(n)`（0 到 n-1 的整數）、`perm(n)`（0 到 n-1 的隨機排列）（`experiment.js:89-92`）。
  - 是有種子的產生器（mulberry32），同一個種子加上同樣的作答就能重建整場的每一次抽取（`experiment.js:85-86`）。
- `participantId()`（`experiment.js:96-101`）
  - 回傳：`{ participant, id_source }`。
  - 分支一：網址的 `participant` 只含英數、底線、連字號，而且小寫後不在 `BAD_IDS` 裡 → 用它，`id_source = "link"`（`experiment.js:97-98`）。
  - 分支二：其他情況 → 自己造一個 `P<年月日>_<時分秒>`，`id_source = "generated"`（`experiment.js:99-100`）。
- `esc(s)`：把 `&` 和 `<` 換成 HTML 的寫法，讓文字不會被當成標籤（`experiment.js:103`）。

### 1.6 啟動（`experiment.js:105-177`）

整個程式包在一條 Promise 鏈裡，一步做完才做下一步（`experiment.js:105`、`experiment.js:133`、`experiment.js:146`、`experiment.js:149`）。

1. 取得受試者代號，存成 `PID`，並放到 `window.__pid`（`experiment.js:105-107`）。
2. `hooks = { row, end, done }`：三個之後才填的函式位置（`experiment.js:108`）。`row` 是每寫一列資料時叫的（存檔，`experiment.js:298`）；`end` 是結束時讓全螢幕守衛收工（`experiment.js:254`）；`done` 是回 Prolific（`experiment.js:309`）。
3. `initJsPsych`（`experiment.js:109-124`）
   - `on_data_update`：每寫一列資料就叫 `hooks.row`（`experiment.js:110`）。
   - `on_finish`（整場結束時）：叫 `hooks.end`（`experiment.js:112`）；離開全螢幕（`experiment.js:113`）；不在 Pavlovia 上時，把全部資料做成 CSV，放進一個隱藏的 `<pre id="jspsych-data">`，再放一個下載連結，檔名 `<PID>_grt_nocue.csv`（`experiment.js:114-121`）；最後叫 `hooks.done`（`experiment.js:122`）。
4. `BYTES`（檔名 → 位元組）與 `URLS`（檔名 → Blob URL，瀏覽器可以直接播放的記憶體內網址）兩個表（`experiment.js:127-128`）；`b64bytes` 把 base64 文字解成位元組（`experiment.js:129`）；`say(html)` 在畫面上顯示一行訊息，`fatal` 出現過之後就不再畫（`experiment.js:130`）。先顯示「Loading…」（`experiment.js:131`）。
5. 載入 `conditions.json`；失敗就 `fatal`（`experiment.js:133`）。
6. 載入聲音包（`experiment.js:134-145`）
   - 要載哪些：`cond.bundle_groups` 的每個組名；`skipcheck=1` 時跳過 `hp`（`experiment.js:134`）。
   - 進度訊息：到了幾個、共幾個（`experiment.js:136`）。
   - 每一組讀 `bundles/stim_<組名>.json`；裡面每一項是「檔名 → base64」。`hp` 組做成 `audio/wav` 的 Blob URL 放進 `URLS`，其他組的位元組放進 `BYTES`，要用到那一題才解碼（`experiment.js:138-143`、`experiment.js:127`）。
   - 任何一包失敗就 `fatal`（`experiment.js:145`）。
7. 等 `GrtPsi.ready`（`experiment.js:146-148`）：`psi.js` 的計算在 WebAssembly（瀏覽器裡執行的編譯過的模組）裡，要先準備好；失敗就 `fatal`，訊息說這個瀏覽器不能啟動校準程序（`experiment.js:148`）。
8. 把題目表拆成幾個短名稱：`C = cond.constants`、`T = cond.timing`、`GEO = cond.geometry`、`S = cond.sound`、`MOUSE = cond.mouse`（`experiment.js:152`）。
9. 檢查題目表提到的檔案都到了（`experiment.js:153-156`）
   - `wantSnd`：每個水準的 `hi` 與 `lo` 樣本、固定水準的樣本、遮蔽的樣本，取檔名（`experiment.js:153`）。
   - `wantUrl`：耳機檢查的檔名；`skipcheck=1` 時是空的（`experiment.js:154`）。
   - `lost`：不在 `BYTES` 或 `URLS` 裡的。有缺就 `fatal`，訊息寫缺幾個和第一個的檔名（`experiment.js:155-156`）。
10. 建兩個 Psi 物件（`experiment.js:159-172`）。Psi 是一種適應性程序：根據到目前為止的作答，選下一題要出的水準。
    - 先核對 `psi.js` 帶的模組檢查碼 `GrtPsi.WASM_SHA256` 等於題目表的 `cond.psi.wasm_sha256`，不同就丟錯（`experiment.js:163`）。
    - `psiCol = GrtPsi.makeDimension(範圍, 格點數, lapse, beta 範圍)`，用 `cond.psi.colour` 的值（`experiment.js:164`）；`psiSnd` 同樣用 `cond.psi.sound`（`experiment.js:165`）。
    - 和實驗室格點核對：格點 `x` 的長度與每一個值都要和題目表的 `x` 完全相等，否則丟錯（`experiment.js:169`）；第一題要提的格點 `nextIntensityIndex` 要等於題目表的 `first_index`，否則丟錯（`experiment.js:170`）。註解寫的理由：不一樣就代表這個瀏覽器的運算不是移植時測過的那個，這一場不能比較（`experiment.js:166-167`）。
    - 任何一項丟錯 → `fatal`（`experiment.js:172`）。
11. `AC = jsPsych.pluginAPI.audioContext()`，瀏覽器的聲音播放物件；沒有就 `fatal`（`experiment.js:173-174`）。
12. 測試掛鉤 `window.__psi`、`window.__hp`（`experiment.js:175-176`）；清空畫面（`experiment.js:177`）。

### 1.7 題數與序列位置計畫（`experiment.js:179-188`）

- `N_COL`、`N_SND`：兩段校準實際跑幾題（`experiment.js:179-180`）。
- `RNG = makeRng(ORDER_SEED)`：整場唯一的隨機來源（`experiment.js:181`）。
- `serialPlan(n)`：把 0 到 n-1 隨機排列後每個數取除以 4 的餘數，得到每一題目標在第幾個出現（0 到 3）（`experiment.js:184`）。n 是 4 的倍數時四個序列位置一樣多（推論）。
- `PLAN.adapt_col`、`PLAN.adapt_snd`：用完整題數 `C.N_ADAPT_COL`、`C.N_ADAPT_SND` 抽，不受 `maxtrials` 影響，所以一個種子對應一個順序（`experiment.js:183`、`experiment.js:185`）。
- `N_PRAC` 與 `PLAN.practice_mouse`：練習題數，計畫在兩段之後才抽（`experiment.js:186-188`）。

### 1.8 全螢幕與縮放的守衛（`experiment.js:190-263`）

頁面能做與不能做的事寫在註解（`experiment.js:191-200`）：全螢幕只能在點擊或按鍵時進入，受試者隨時可以離開；縮放關不掉，只能攔快捷鍵和「看」。蓋板（一個蓋住整頁的層）出現時，按鍵和點擊都到不了作業。

`DISP = cond.display`（`experiment.js:201`）。`guard` 物件的欄位（`experiment.js:202`）：

| 欄位 | 意思 |
|---|---|
| `armed` | 守衛開始工作了沒 |
| `active` | 現在是不是「失去全螢幕或有縮放」的狀態 |
| `shown` | 蓋板目前顯示哪一種（`""`、`"fullscreen"`、`"zoom"`） |
| `why` | 最近一次失去的原因 |
| `base` | 進全螢幕時記下的基準：`dpr`（裝置像素比）、`w`、`h`（視窗內寬高） |
| `fs_exits`、`zoom_events` | 整場離開全螢幕、看到縮放各幾次 |
| `onTrip` | 剛失去時要叫的函式（每一題自己設，`experiment.js:497`） |
| `el`、`timer` | 蓋板的元素、定時檢查的計時器 |

函式：

- `inFs()`：現在是不是全螢幕（`experiment.js:203`）。
- `askFs()`：要求進全螢幕；瀏覽器沒有這個功能就直接回傳完成的 Promise；失敗不丟錯（`experiment.js:204`）。
- `zoomSeen()`（`experiment.js:205-210`）
  - 回傳：瀏覽器看得出來的縮放倍率，1 = 100 %。
  - 算法：視窗外寬除以內寬 `rw`、外高除以內高 `rh`（`experiment.js:206-207`）；兩個都大於 1 取較小的，兩個都小於 1 取較大的，否則回 1（`experiment.js:209`）。理由：縮放會讓兩個方向一起變，側邊欄或瀏覽器自己的列只改一個方向（`experiment.js:208`）。
- `zoomBad()`（`experiment.js:211-218`）
  - 回傳：`""` 表示沒問題，否則是看到的東西。
  - 依序檢查四項：觸控板捏合縮放（`visualViewport.scale` 離 1 超過容許值）→ `"pinch"`（`experiment.js:213`）；`zoomSeen()` 離 1 超過容許值 → `"zoom"`（`experiment.js:214`）；裝置像素比和基準不同 → `"ratio"`（`experiment.js:215`）；全螢幕中視窗內寬或內高和基準差超過 1 像素 → `"size"`（`experiment.js:216`）。容許值是 `DISP.zoom_tolerance`（`experiment.js:212`）。
- `showCover(why)`（`experiment.js:220-230`）
  - 收到：`""`、`"fullscreen"` 或 `"zoom"`。設 `guard.shown`（`experiment.js:221`）。
  - 蓋板元素 `<div id="guard">` 第一次用到才建立、才接到頁面上（`experiment.js:222-223`）。
  - `why` 是空的：藏起蓋板、清掉內容（`experiment.js:224`）。
  - `"fullscreen"`：顯示 `cond.text.fs_lost`，下面一個按鈕（文字 `cond.text.fs_button`）；`"zoom"`：只顯示 `cond.text.zoom_lost`，沒有按鈕（`experiment.js:225-226`）。
  - 按鈕按下：`askFs()`，200 毫秒後再跑一次 `guardCheck`（`experiment.js:228-229`）。
  - 蓋板的樣式（蓋滿整頁、最上層、灰底）在 `index.html:42-43`。
- `guardCheck()`（`experiment.js:231-243`）
  - 還沒 `armed` 就什麼都不做（`experiment.js:232`）。
  - 判斷原因：要求全螢幕而現在不是 → `"fullscreen"`；否則 `zoomBad()` 有東西 → `"zoom"`；否則 `""`（`experiment.js:233-234`）。全螢幕優先。
  - 剛失去（有原因而 `guard.active` 還是假）：`active` 設真、記下 `why`、對應的計數加一、叫 `guard.onTrip(why)`（`experiment.js:235-239`）。
  - 原因和蓋板顯示的不同就換蓋板（`experiment.js:240`）；沒有原因就把 `active` 設回假（`experiment.js:241`）。
  - 更新測試掛鉤 `window.__guard`（`experiment.js:242`）。
- `guard.whenClear()`：回傳一個 Promise，每 100 毫秒看一次，等到 `guard.active` 是假才完成（`experiment.js:244`）。每一題開始前都先等它（`experiment.js:391`）。
- `armGuard()`（`experiment.js:245-253`）：記下基準 `guard.base`（`experiment.js:246`）；`armed` 設真（`experiment.js:247`）；在全螢幕變化、視窗大小變化、`visualViewport` 大小變化時跑 `guardCheck`（`experiment.js:248-250`）；另外每 `DISP.poll_ms` 毫秒跑一次（`experiment.js:251`）；馬上先跑一次（`experiment.js:252`）。由全螢幕頁通過時呼叫（`experiment.js:727`）。
- `hooks.end`：`armed`、`active` 設假，停掉計時器，藏起蓋板（`experiment.js:254`）。
- 鍵盤與滾輪的監聽（`experiment.js:256-263`）
  - `keydown`：Ctrl 或 Cmd 加 `+`、`-`、`=`、`_` 攔下（`experiment.js:257-258`）；Ctrl/Cmd+0 不攔（`experiment.js:255`）；蓋板出現時所有按鍵不往下傳（`experiment.js:259`）。
  - `keyup`：蓋板出現時不往下傳（`experiment.js:261`）。
  - `wheel`：按著 Ctrl 的滾輪攔下（`experiment.js:262`）。
  - `gesturestart`、`gesturechange`：攔下（`experiment.js:263`）。

什麼讓一題作廢：

- 每一題在 `runTrialNow` 裡把 `s.void` 設成 `""`，並把 `guard.onTrip` 設成：這一題還沒計分時，`s.void` 記下第一次的原因（`"fullscreen"` 或 `"zoom"`），並把 `hold.down` 設假（`experiment.js:496-497`）。
- 所以從這一題開始（含學習階段）到作答之前，只要 `guardCheck` 判定剛失去全螢幕或看到縮放，這一題就作廢（推論，依 `experiment.js:235-238` 與 `experiment.js:497`）。
- 作廢的題照樣做完、照樣記一列，但不更新 Psi，`outcome` 寫 `"void"`（`experiment.js:613`、`experiment.js:620`）。
- 蓋板出現時，這一題的滑鼠事件全部不處理（`experiment.js:504`、`experiment.js:513`、`experiment.js:524`）。
- 題目結束時把 `guard.onTrip` 清掉（`experiment.js:683`）。

### 1.9 每題上傳（`experiment.js:265-299`）

- `stamp`：頁面載入時的日期時間字串，用在檔名裡（`experiment.js:276`）。
- `saver` 物件（`experiment.js:277`）：`busy`（有一次上傳在路上）、`dirty`（路上那一次之後又有新資料）、`ok`、`fail`（成功、失敗次數）、`last_ms`（上一次成功花多久）、`last_rows`（上一次成功送了幾列）、`last_error`（上一次失敗的訊息）、`current`（目前這一次上傳的 Promise）、`key`（檔名）。
- `saverReady()`（`experiment.js:278-282`）
  - 回傳真假。題目表的 `cond.save.every_trial` 是假、或不在 Pavlovia 上 → 假（`experiment.js:279`）。
  - 另外要同時成立：這一場的狀態是 `"OPEN"`、實驗的狀態是 `"RUNNING"`、不是試跑（伺服器訊息裡沒有 `__pilotToken`）（`experiment.js:280-281`）。
- `saveNow()`（`experiment.js:283-297`）
  - `saverReady()` 是假 → 回傳「假」的 Promise，什麼都不送（`experiment.js:284`）。
  - 已經有一次在路上 → 把 `dirty` 設真，回傳路上那一次（`experiment.js:285`）。
  - 否則開始送：`busy` 設真、`dirty` 設假（`experiment.js:286`）。
  - 檔名只決定一次：`<實驗名稱>_<PID>_SESSION_<stamp>_trials.csv`（`experiment.js:288`）。每次都用同一個檔名（`experiment.js:267-269`）。
  - 送什麼：表單兩欄，`key` = 檔名，`value` = 到目前為止全部資料的 CSV（`experiment.js:289-290`）。
  - 送到哪：`<Pavlovia 網址>/api/v2/experiments/<專案編號>/sessions/<這一場的 token>/results`，用 POST（`experiment.js:291-292`）。
  - 成功：`ok` 加一，記 `last_rows`、`last_ms`，結果是真（`experiment.js:293`）。
  - 被拒絕或失敗：伺服器回的 JSON 帶 `error` 就當成失敗丟錯（`experiment.js:293`）；失敗時 `fail` 加一，`last_error` 記訊息的前 120 個字，結果是假（`experiment.js:294`）。不會停下這一場；也不會馬上重送（推論，依 `experiment.js:294-295`）。
  - 結束時：`busy` 設假；`dirty` 是真就再送一次（帶最新的全部資料），否則回傳這次的結果（`experiment.js:295`）。
  - 失敗之後的補救：下一題做完又會叫 `saveNow`，送的是當時的全部資料，所以上一題也在裡面（`experiment.js:274`、`experiment.js:290`、`experiment.js:298`）。
- `hooks.row`：只在寫入的那一列 `task` 是 `"wm"` 時叫 `saveNow()`（`experiment.js:298`）。也就是只有工作記憶試次會觸發上傳；是非題、耳機檢查等列不會（推論）。
- 每一列裡的 `save_ok`、`save_fail`、`save_last_ms`、`save_last_rows`、`save_last_error` 是「這一題自己的上傳之前」的狀態（`experiment.js:662-663`）。
- 最後一題的上傳要先完成，外掛才送完整檔：存檔頁等 `saver.current`（`experiment.js:818-820`）。完整檔由 Pavlovia 外掛自己在結束時存，用它自己的檔名（`experiment.js:275`、`experiment.js:821`）。
- 測試掛鉤 `window.__saver`（`experiment.js:299`）。

### 1.10 回 Prolific、提早結束、每一列都有的屬性（`experiment.js:301-321`）

- `PCODE`：題目表的 `cond.prolific.completion_code`，沒有就是空字串（`experiment.js:306`）。原始碼裡它的來源 `PROLIFIC_COMPLETION_CODE` 是空字串（`make_grt_nocue_stimuli.py:53`），題目表裡也是空字串（讀檔）。
- `prolificUrl`：`https://app.prolific.com/submissions/complete?cc=` 加上 `PCODE`（`experiment.js:307`）。
- `completed`：一開始是假（`experiment.js:308`），到結束頁開始時才設真（`experiment.js:823`）。
- `hooks.done`（`experiment.js:309-313`）
  - 三個條件缺一個就不做：不是從 Prolific 來、沒做完、沒有完成碼（`experiment.js:310`）。
  - 否則：設測試掛鉤 `window.__prolific`（`experiment.js:311`）；把 `leaving` 設真並前往 `prolificUrl`。在 Pavlovia 上立刻去，本機等 1.5 秒，讓下載連結先出現在頁面上（`experiment.js:312`）。
- `endEarly(html)`：提早結束這一場，顯示 `html`；從 Prolific 來的再加上 `PROLIFIC_RETURN`（`experiment.js:314`）。提早結束的人不會被送回去，也沒有完成碼（`experiment.js:303-305`）。
- 先加上空白的屬性，之後各頁再填：`native_english`、`wired_headphones`、`night_light_off`、`uses_mouse`、`mouse_check_ms`、`mouse_check_refused`、`fs_gate_ms`、`fs_gate_clicks`、`dpr_start`、`screen_w`、`screen_h`（`experiment.js:316-317`）。
- 馬上就有值的屬性（`experiment.js:318-321`）：`participant`、`id_source`、`design`、`version`、`built`（三個來自題目表）、`order_seed`、`test_maxtrials`、`test_speed`、`user_agent`、`psi_engine`（`GrtPsi.engine` 加檢查碼前 12 個字）、`prolific_pid`、`prolific_study_id`、`prolific_session_id`。
- 「屬性」是 jsPsych 加在每一列資料上的欄位（推論，依 `addProperties` 的用法）。

### 1.11 聲音樣本怎麼抽（`experiment.js:323-340`）

- 每個帶正負號的水準有固定的 3 個預先混好的樣本，每題從裡面隨機抽、同一題內不重複；題與題之間互相獨立（`experiment.js:324-328`）。
- `drawn`：這一題各個樣本池已經抽到哪裡，每題開始時清空（`experiment.js:329`、`experiment.js:350`）。
- `take(key, samples, n)`（`experiment.js:330-336`）
  - 收到：池的名稱、池的樣本陣列、要幾個。回傳：n 個樣本物件。
  - 這一題第一次用到這個池時先用 `RNG.perm` 排一個順序（`experiment.js:331`）；之後接著往下拿（`experiment.js:334`）。
  - 池不夠就丟錯（`experiment.js:332`）。
- `half`：聲音格點數的一半（`experiment.js:337`）。
- `levelOf(k)`：格點 k 和它的鏡像點共用一個強度，回傳 `S.levels` 裡對應的那一項（`experiment.js:338`）。
- `buffer(name)`：把 `BYTES[name]` 解碼成可播放的聲音；結果（一個 Promise）記在 `decoded` 裡，同一個檔只解一次（`experiment.js:339-340`）。

### 1.12 `prepareTrial(phase, n)`（`experiment.js:343-387`）

- 收到：`phase`（`"practice_mouse"`、`"adapt_col"`、`"adapt_snd"`）與 `n`（這一段的第幾題，從 0 起）。
- 回傳：試次物件 `s`（`experiment.js:386`）。
- 呼叫：`RNG.int`、`RNG.perm`、`RNG.rnd`、`take`、`levelOf`；讀 `psi.nextIntensityIndex`、`psi.nextIntensity`。
- 副作用：清空 `drawn`（`experiment.js:350`）。

先決定的四個區域變數：

- `prac`：是不是滑鼠練習（`experiment.js:345`）。
- `colBlock`：`phase` 不是 `"adapt_snd"` 就是顏色題；練習題也是顏色題（`experiment.js:346`）。
- `psi`：顏色題用 `psiCol`，聲音題用 `psiSnd`（`experiment.js:347`）。
- `k` 與 `x`（`experiment.js:348`）
  - 練習：不問 Psi。`RNG.int(2)` 決定用顏色格點的哪一端：`cond.practice.k_hi` 或 `cond.practice.k_lo`；`x = psiCol.x[k]`。
  - 校準：`k = psi.nextIntensityIndex`，`x = psi.nextIntensity`（Psi 提議的格點與它的值）。

`s` 的每一個欄位：

| 欄位 | 怎麼來 | 行 |
|---|---|---|
| `phase` | 傳進來的 | `experiment.js:349` |
| `block_trial` | `n + 1` | `experiment.js:349` |
| `trial_i` | 練習：`n - cond.practice.n`（負數）；顏色段：`n`；聲音段：`C.N_ADAPT_COL + n` | `experiment.js:349` |
| `target_serial` | `PLAN[phase][n]`，目標在第幾個出現 | `experiment.js:349` |
| `k`、`adapt_x` | 上面的 `k`、`x` | `experiment.js:349` |
| `colour_arc` | 顏色題：`[-｜x｜, ｜x｜]`；聲音題：兩個都是 `C.ADAPT_FIX_ARC` | `experiment.js:353`、`experiment.js:360` |
| `colour_hex` | 顏色題：`[cond.colour.lo_hex[k], cond.colour.hi_hex[k]]`；聲音題：兩個都是 `cond.colour.fixed_hex` | `experiment.js:354`、`experiment.js:361` |
| `snr` | 顏色題：兩個都是 `C.ADAPT_FIX_SNR`；聲音題：`[｜x｜, -｜x｜]` | `experiment.js:355`、`experiment.js:359` |
| `target_item` | `cb + 2 * sb`（顏色位元加 2 倍聲音位元） | `experiment.js:367` |
| `item_snd` | 四個項目各自的聲音樣本，索引就是項目編號 | `experiment.js:368` |
| `item_hex` | 四個項目的顏色：`[色0, 色1, 色0, 色1]` | `experiment.js:369` |
| `quad_content` | `RNG.perm(4)`：角落（UR、UL、BL、BR）→ 項目 | `experiment.js:370` |
| `target_quad` | 目標項目在哪個角落 | `experiment.js:371` |
| `time_perm` | 角落 → 第幾個出現；先隨機排，再對調讓目標落在 `target_serial` | `experiment.js:372-374` |
| `mask_vis_seed` | 視覺遮蔽的種子，32 位元整數 | `experiment.js:375` |
| `mask_snd` | 遮蔽聲音，從 `S.mask.samples` 抽 1 個 | `experiment.js:376` |
| `cue_valid`、`relation` | 固定 1 與 0 | `experiment.js:379` |
| `cued_item` | 等於 `target_item` | `experiment.js:380` |
| `cue_idx` | 等於 `target_quad` | `experiment.js:381` |
| `cue_color` | 目標項目的顏色；這就是探測方塊的顏色 | `experiment.js:382` |
| `probe_snd` | 探測的聲音：從目標那個水準的池再抽 1 個，不會是學習時播過的樣本 | `experiment.js:383` |
| `labels` | 四個項目的音節標籤：該項目的 SNR 大於 0 用 `C.SND_LABELS[0]`，否則 `C.SND_LABELS[1]`。這一頁不顯示，只留給資料欄 | `experiment.js:384` |
| `opt_perm` | `quad_content` 的複本：「某個角落的選項」就是學習時在那裡的項目 | `experiment.js:385` |

之後在別處才加上的欄位：`s.void`（`experiment.js:496`）、`s.data`（`experiment.js:634`）。

兩個分支怎麼決定目標與聲音：

- 顏色題（`experiment.js:352-357`）
  - 顏色位元 `cb`：`x > 0` 是 1，否則 0；聲音位元 `sb`：隨機（`experiment.js:356`）。
  - 四個項目的聲音：從固定水準的池 `"fix"` 抽 4 個；探測也從 `"fix"` 抽（`experiment.js:357`）。
- 聲音題（`experiment.js:358-366`）
  - 聲音位元 `sb`：`x > 0` 是 0，否則 1；顏色位元 `cb`：隨機（`experiment.js:362`）。
  - `lv = levelOf(k)`（`experiment.js:363`）。項目 0、1 用高 SNR 的池抽 2 個，項目 2、3 用低 SNR 的池抽 2 個（`experiment.js:364`）。
  - 探測的池：`sb` 是 0 用高的，否則用低的（`experiment.js:365`）。
- 因為 `take` 在同一題內接著往下拿，聲音題裡和目標同一個水準的池會被用到第 3 個樣本（學習 2 個加探測 1 個）（推論，依 `experiment.js:331-334`、`experiment.js:364-365`、`experiment.js:383`）。

沒有提示但留著提示欄位的理由寫在註解：讓這一頁的檔案可以被讀 `grt_calib` 檔案的同一段程式讀，兩者靠 `procedure` 分辨（`experiment.js:377-378`）。

### 1.13 `runTrial` 與 `runTrialNow`（`experiment.js:389-688`）

- `SLOTS = GEO.names`：角落的名稱，順序和位置表一樣（`experiment.js:390`）。
- `runTrial(el, s, done)`：先等 `guard.whenClear()`，蓋板不在才呼叫 `runTrialNow`（`experiment.js:391`）。
- `runTrialNow(el, s, done)`（`experiment.js:392-688`）
  - 收到：`el`（jsPsych 給的顯示區）、`s`（`prepareTrial` 的結果）、`done`（做完時要叫的函式，會收到這一題的資料）。
  - 不回傳值；所有後續都由畫面迴圈與滑鼠事件推動。

#### 1.13.1 度數怎麼變成像素（`experiment.js:393-405`）

- `vw`、`vh`：視窗內寬、內高，像素（`experiment.js:393`）。
- `need`：畫面至少要容得下幾度 = 2 ×（角落離中心的距離 `GEO.ecc` + 回饋框高度的一半）+ 0.6（`experiment.js:395`）。
- `ppd`（每度幾個像素）：取三個數的最小值：實驗室的值 `GEO.px_per_deg_lab`、`vh / need`、`vw / need`（`experiment.js:396`）。視窗夠大就用實驗室的值，不夠就縮到四個帶框的角落放得下（`experiment.js:394`）。
- 顯示區換成一個 `<div id="stage">`（`experiment.js:397-398`）。`#stage` 蓋滿整頁、灰底、游標隱藏；它裡面的每個元素都是絕對定位、預設看不見（`index.html:36-37`）。
- `add(tag, x, y, w, h, css)`（`experiment.js:399-403`）：建立一個元素。`x`、`y` 是中心位置（度，y 向上為正），`w`、`h` 是寬高（度）。左邊界 = `vw/2 + x·ppd − w·ppd/2`，上邊界 = `vh/2 − y·ppd − h·ppd/2`（`experiment.js:401`）。回傳這個元素。
- `show(...)`、`hide(...)`：把元素的 `visibility` 設成看得見或看不見（`experiment.js:404-405`）。

#### 1.13.2 畫面上的元素（`experiment.js:406-427`）

`sq = GEO.square`（方塊邊長，度），`P = GEO.pos`（四個角落的中心位置）（`experiment.js:406`）。

| 名稱 | 是什麼 | 位置與大小 | 行 |
|---|---|---|---|
| `fix` | 凝視十字，兩條白色的桿 | 中心；長 `GEO.fixation`、粗是它的 1/5 | `experiment.js:408` |
| `study` | 四個學習方塊 | 四個角落；`sq × sq`；顏色是 `s.item_hex[s.quad_content[q]]` | `experiment.js:409` |
| `masks` | 四個視覺遮蔽（畫布），`C.MASK_VISUAL` 為真才有 | 四個角落；`GEO.mask_size` 見方；每個是 `GEO.mask_tex_n` 見方的隨機灰階格子，用 `makeRng(s.mask_vis_seed)` 產生 | `experiment.js:411-417` |
| `probeSq` | 探測方塊 | 螢幕中心；`sq × sq`；顏色 `s.cue_color` | `experiment.js:419` |
| `frames` | 四個空框 | 四個學習位置；`sq × sq`；白色邊線粗 `GEO.frame_line` 像素 | `experiment.js:420` |
| `fbFrame` | 四個回饋用的粗框 | 四個角落；`GEO.fb_frame` 寬高；白色邊線粗 `GEO.fb_frame_line` 像素 | `experiment.js:421` |
| `fbText` | 回饋文字 | 中心；字高 `GEO.fb_text_height × ppd` 像素；類別 `fbtext` | `experiment.js:422-423` |
| `startBtn` | 起始圈 | 中心；直徑 `2 × MOUSE.start_radius` 度；白底、深色邊的圓 | `experiment.js:424` |
| `holdHint` | 「請按住」的提示字 | 中心下方 2.2 度；字高 `0.7 × ppd` 像素；文字 `cond.text.hold_hint` | `experiment.js:425-426` |

- 兩種框的邊線粗細是直接當像素用的，沒有乘 `ppd`（`experiment.js:420-421`）。
- 整個舞台關掉文字選取，按住拖曳時才不會選到或拖走東西（`experiment.js:427`）。
- 題目表目前的值（讀檔）：`square` 4、`ecc` 約 7.07、`fb_frame` [4, 4]、`frame_line` 1、`fb_frame_line` 4、`px_per_deg_lab` 約 33.96、`MOUSE.start_radius` 0.6、`MOUSE.hit` [4, 4]。

#### 1.13.3 時間表 `ev`（`experiment.js:429-442`）

- `ms(sec)`：秒換成毫秒再除以 `SPEED`（`experiment.js:429`）。
- `tStudyEnd`：學習結束的時刻 = 最晚的起點 `max(T.start)` + `T.dur`（`experiment.js:430`）。
- `maskDur`：視覺或聽覺遮蔽有一個開著就是 `T.mask_dur`，否則 0（`experiment.js:431`）。
- `tReady = tStudyEnd + maskDur`：起始圈出現的時刻（`experiment.js:432`）。

`ev` 是一張「時刻、名稱、要做的事」的表。有名稱的事件，實際出現的時刻會記進資料的 `onsets_ms`（`experiment.js:460`）。

| 事件名稱 | 時刻 | 用到的時間常數 | 做什麼 | 行 |
|---|---|---|---|---|
| `fix` | 0 | — | 顯示凝視十字 | `experiment.js:433` |
| `fix_off` | `ms(T.fix_dur)` | `T.fix_dur` | 藏起凝視十字 | `experiment.js:433` |
| `item0` … `item3` | `ms(T.start[第幾個出現])` | `T.start` | 顯示那個角落的學習方塊；名稱的數字是序列位置 `s.time_perm[q]` | `experiment.js:435-436` |
| （無名） | `ms(起點 + T.dur)` | `T.dur` | 藏起那個方塊 | `experiment.js:436` |
| `mask` | `ms(tStudyEnd)` | — | 顯示四個視覺遮蔽 | `experiment.js:438` |
| （無名） | `ms(tStudyEnd + maskDur)` | `T.mask_dur` | 藏起遮蔽 | `experiment.js:438` |
| `circle` | `ms(tReady)` | — | 呼叫 `startHold()`，把 `probeDue` 設真，呼叫 `maybeProbe()` | `experiment.js:441` |
| `task` | 按住的那一刻（不在固定時間表上） | — | `startTask`：作答畫面 | `experiment.js:547` |
| （無名） | 作答的時刻 + `ms(T.feedback)` | `T.feedback` | 藏起四個空框、粗框、回饋文字 | `experiment.js:630` |
| （無名） | 再加 `ms(T.feedback_blank)` | `T.feedback_blank` | `finish` | `experiment.js:631` |

- 前七種事件排好後依時刻排序一次（`experiment.js:442`）；後三種是執行中才加到表尾的。
- 作答畫面不在固定時間表上：它等左鍵在起始圈上按住，然後馬上來（`experiment.js:439-440`）。
- 題目表目前的值（讀檔）：`fix_dur` 0.3、`start` [0.3, 1.3, 2.3, 3.3]、`dur` 1.0、`mask_dur` 0.3、`resp_limit` 3.0、`feedback` 1.5、`feedback_blank` 0.3 秒。照這些值，`tStudyEnd` = 4.3、`tReady` = 4.6 秒（推論，算術）。

#### 1.13.4 聲音的排程（`experiment.js:444-446`、`experiment.js:466-476`）

- `sounds`：四個學習聲音，各自的起點是那個角落的 `T.start[s.time_perm[q]]`，檔案是那個角落的項目的樣本（`experiment.js:444`）；`C.MASK_AUDIO` 為真再加一個遮蔽聲音，起點 `tStudyEnd`（`experiment.js:445`）。
- `probeBuf`：探測的聲音，不預先排，等作答畫面出現時才播（`experiment.js:446`）。
- 開始這一題之前先把這一題的聲音都解碼（探測 1 個，加上 `sounds` 裡的；有聽覺遮蔽時 `sounds` 是 5 個，合計六個），同時確定聲音物件在運轉（`experiment.js:466-469`）。
- 解碼完成後（`experiment.js:470-475`）
  - `lead = 0.12` 秒：留給聲音執行緒接手排程的時間（`experiment.js:471`）。
  - `a0 = AC.currentTime + lead`：聲音時鐘上的零點（`experiment.js:472`）；`t0 = performance.now() + lead × 1000`：畫面時鐘上的零點（`experiment.js:473`）。兩個零點指同一刻（推論）。
  - 每個聲音排在 `a0 + 起點 / SPEED`（`experiment.js:474`）。
  - 開始畫面迴圈（`experiment.js:475`）。
- 解碼失敗 → `fatal`（`experiment.js:476`）。
- 因為先解碼再開始計時，解碼花的時間是把整題往後移，不影響題內的相對時間（`experiment.js:466-467`）。

#### 1.13.5 畫面迴圈 `loop(ts)`（`experiment.js:448-464`）

- 變數（`experiment.js:448`）：`t0`（零點）、`frame`（估計的一個畫面多長，起始值 1000/60 毫秒）、`last`（上一個畫面的時刻）、`next`（下一個要做的事件在 `ev` 的位置）、`timed`（還在固定時間表的階段）、`finished`。
- `log`（`experiment.js:449`）：`late`（事件最晚晚了多少）、`gap`（兩個畫面之間最長的間隔）、`hidden`（分頁有沒有被藏起來過）、`onsets`（有名稱的事件實際的時刻）。
- `onHide`：分頁被藏起來而且 `timed` 還是真，就把 `log.hidden` 設 1（`experiment.js:450-451`）。
- `loop(ts)` 每個畫面被瀏覽器叫一次（`requestAnimationFrame`），`ts` 是這個畫面的時刻（`experiment.js:452-464`）
  - `finished` 是真就停（`experiment.js:453`）。
  - 算和上一個畫面的間隔 `dt`：`timed` 時更新 `log.gap`；`dt` 在 3 到 40 毫秒之間時，用它慢慢修正 `frame`（每次修 10 %）（`experiment.js:454`）。
  - 做事件：只要「這個畫面真正顯示出來的時刻（`ts + frame`）」到了事件時刻減 1 毫秒，就做它，一個畫面可以做好幾個（`experiment.js:456-458`）。
  - 有名稱的事件記下實際時刻（四捨五入到 0.1 毫秒）並更新 `log.late`（`experiment.js:460`）；然後執行（`experiment.js:461`）。
  - 要求下一個畫面再叫自己（`experiment.js:463`）。

#### 1.13.6 滑鼠作答用到的變數（`experiment.js:478-497`）

- `deg(cx, cy)`：頁面像素座標 → 以螢幕中心為原點的度數，y 向上（`experiment.js:489`）。
- `r1(v)`：四捨五入到小數一位（`experiment.js:490`）。
- `onCircle(cx, cy)`：這個位置離中心是不是在 `MOUSE.start_radius` 度以內（`experiment.js:491`）。
- `deadline`、`scored`、`onset`、`rec`、`onMove`、`onDown`、`onUp`（`experiment.js:492`）：時限的計時器、答了沒、作答畫面出現的時刻、軌跡記錄、三個滑鼠事件的處理函式。
- `probeDue`（起始圈出現了）、`starting`（已經排入作答畫面）、`optionsOn`（作答畫面在畫面上）（`experiment.js:493`）。
- `hold` 物件（`experiment.js:494`）：`shown`（起始圈出現的時刻）、`down`（左鍵是不是按著）、`press`（起始圈出現到第一次有效按下，毫秒）、`wait`（起始圈預定出現到按住，毫秒）、`broken`（固定 0）、`ignored`（被忽略的按下次數）、`xy`（指標最後的位置）、`out`（指標是不是在圈外）。另外兩個是後來才加的：`hold.hintTimer`（`experiment.js:541`）、`hold.ok`（`experiment.js:556`）。
- 位置以「離螢幕中心幾個像素、y 向上」記，時間以「作答畫面出現起幾毫秒」記（`experiment.js:486-487`）。

#### 1.13.7 `startHold()`（`experiment.js:499-537`）

- 不收參數、不回傳。由 `circle` 事件呼叫（`experiment.js:441`）。
- 做的事：顯示起始圈，游標改成看得見（`experiment.js:500`）；記 `hold.shown`（`experiment.js:501`）；設測試掛鉤 `window.__hold`（`experiment.js:502`）；定義三個處理函式並掛到整個文件上（`experiment.js:534-536`）。

`onDown(e)`：按下任何指標按鍵時（`experiment.js:503-511`）

- 不是左鍵、或蓋板在 → 不處理（`experiment.js:504`）。
- 作答畫面已經在 → 交給 `clickOption(e)`，結束（`experiment.js:505`）。
- 不是滑鼠、或不在起始圈上 → `hold.ignored` 加一，結束（`experiment.js:506`）。
- 否則是有效的按下：`hold.down` 設真、`hold.out` 設假、記位置（`experiment.js:508`）；第一次的話記 `hold.press`（`experiment.js:509`）；呼叫 `maybeProbe()`（`experiment.js:510`）。

`onUp(e)`：放開時（`experiment.js:512-522`）

- 不是左鍵、不是滑鼠、或蓋板在 → 不處理（`experiment.js:513`）。
- 作答畫面在、還沒答、而且原本按著（= 拖曳到這裡結束）（`experiment.js:514`）
  - 算放開的位置落在哪個框的範圍內（每個角落中心左右各 `MOUSE.hit[0]/2`、上下各 `MOUSE.hit[1]/2` 度）；都不在就是 -1（`experiment.js:515-516`）。
  - 強制記一個軌跡點（`experiment.js:517`）；`rec.releases` 加一（`experiment.js:518`）；只有第一次放開記進 `rec.release = { t, slot }`，`slot` 是角落名稱或 `null`（`experiment.js:519`）。
- 最後 `hold.down` 設假（`experiment.js:521`）。

`onMove(e)`：移動時（`experiment.js:523-533`）

- 不是滑鼠、或蓋板在 → 不處理（`experiment.js:524`）。
- 瀏覽器會把兩個畫面之間的多個移動合成一個事件；`getCoalescedEvents` 把它們全部拿回來，沒有這個功能就只用這一個（`experiment.js:525-526`）。
- 對每一個：更新 `hold.xy`（`experiment.js:527`）。
  - 作答畫面在 → 記一個軌跡點（不強制，會被稀疏化），結束（`experiment.js:528`）。
  - 還沒 → 更新 `hold.out`；如果剛才在圈外、現在回到圈上，呼叫 `maybeProbe()`（`experiment.js:529-531`）。

起始圈出現之前就按著的左鍵不算：監聽是在 `startHold` 裡才掛上的，而 `hold.down` 一開始是假（推論，依 `experiment.js:494`、`experiment.js:534`）。

#### 1.13.8 `maybeProbe()`（`experiment.js:539-548`）

- 不收參數、不回傳。三個地方會叫它：`circle` 事件（`experiment.js:441`）、有效的按下（`experiment.js:510`）、按著從圈外拖回圈上（`experiment.js:531`）。
- 第一段（`experiment.js:540-542`）：起始圈已出現、還沒排入作答畫面、而且現在不是「按著且在圈上」→ 設一個計時器（只設一次），`MOUSE.hold_hint_after_ms` 毫秒後如果還沒開始就顯示 `holdHint`。
- 第二段（`experiment.js:543`）：四個條件缺一個就結束：還沒排入、起始圈已出現、左鍵按著、不在圈外。
- 條件都成立（`experiment.js:544-547`）
  - `starting` 設真；`timed` 設假（之後不再更新 `log.gap`、`log.hidden`）；清掉提示的計時器、藏起提示（`experiment.js:544`）。
  - `now`：現在離零點幾毫秒（`experiment.js:545`）。
  - `hold.wait = max(0, now − ms(tReady))`，四捨五入到 0.1：起始圈預定出現到按住（`experiment.js:546`）。
  - 把 `[now, "task", startTask]` 加到 `ev` 尾端（`experiment.js:547`）。畫面迴圈會在下一個輪到的畫面執行它（推論，依 `experiment.js:458`）。

#### 1.13.9 `startTask()`（`experiment.js:550-572`）

- 不收參數、不回傳。由畫面迴圈執行 `task` 事件時呼叫。
- 畫面：藏起起始圈，顯示探測方塊與四個空框（`experiment.js:551`）。
- 探測的聲音：新建一個播放來源，接上輸出，排在「現在 + 0.02 秒」，播一次（`experiment.js:552`）。
- `optionsOn` 設真，清掉 `window.__hold`（`experiment.js:553`）；`onset = performance.now()`：時間的零點（`experiment.js:554`）。
- `xy`：指標最後的位置，沒有就用螢幕中心（`experiment.js:555`）。
- `hold.ok`：這一刻「按著、在圈上、`hold.broken` 是 0」就是 1，否則 0（`experiment.js:556`）。
- 軌跡記錄 `rec`（`experiment.js:557`）：`x`、`y`、`t`（三個陣列）、`last`（上一個記下的點的時間）、`p0`（起點，度）、`init`（開始移動的時間）、`outside`（點在框外的次數）、`lastXY`、`release`、`releases`。
- `rec.sample(cx, cy, tt, force)`（`experiment.js:558-565`）
  - 更新 `lastXY`（`experiment.js:559`）；`tt < 0`（作答畫面出現前的事件）不記（`experiment.js:560`）。
  - 不是強制的話，離上一個點不到 `MOUSE.min_interval_ms` 毫秒就不記（`experiment.js:561`）。
  - 記下：x = 離中心向右幾像素，y = 向上幾像素，t = 毫秒，都到小數一位（`experiment.js:562`）。
  - 第一次離起點超過 `MOUSE.init_dist` 度時，記 `rec.init`（`experiment.js:563-564`）。
- 馬上強制記一個 t = 0 的點（`experiment.js:566`）。
- 測試掛鉤 `window.__task`：階段、題號、水準、目標項目、`opt_perm`、中心與四個框的像素位置（`experiment.js:568-569`）。
- 作答時限（`experiment.js:570-571`）：`T.resp_limit × 1000` 毫秒的計時器，不除以 `SPEED`。時間到：在最後的位置強制記一個點（t = 時限），呼叫 `answered({ slot: null, rt: null })`。

#### 1.13.10 `clickOption(e)`（`experiment.js:578-585`）

- 收到：一個「作答畫面在的時候新按下左鍵」的事件（由 `onDown` 轉來，`experiment.js:505`）。不回傳。
- 不是滑鼠 → 不處理（`experiment.js:579`）。
- 算點在哪個框的範圍內（和 `onUp` 同一個判斷）（`experiment.js:580-581`）。
- 不在任何框上 → `rec.outside` 加一，結束；這不是答案（`experiment.js:582`）。
- 在某個框上 → 強制記一個軌跡點（`experiment.js:583`）；呼叫 `answered({ slot: 角落名稱, rt: 事件時刻 − onset })`（`experiment.js:584`）。
- 拖曳規則寫在註解：按著拖到框上、放開、再點一下確認；點擊才是答案，放開的地方只是記錄；在別處放開不算答案也不結束任何事（`experiment.js:574-577`）。

#### 1.13.11 `answered(info)`（`experiment.js:587-679`）

收到：`info = { slot, rt }`，`slot` 是角落名稱或 `null`（超過時限）。不回傳。

第 1 步，收尾（`experiment.js:588-596`）

- 已經計分過就結束（點擊和時限同時到，先到的算）（`experiment.js:588`）；`scored` 設真（`experiment.js:589`）。
- 清掉時限計時器（`experiment.js:590`）；拿掉三個滑鼠監聽（`experiment.js:591-593`）；游標藏起來（`experiment.js:594`）；清掉 `window.__task`（`experiment.js:595`）。
- 藏起探測方塊，因為回饋文字要用中心（`experiment.js:596`）。

第 2 步，計分（`experiment.js:598-606`）

- `SLOT_ITEM`：角落名稱 → `s.opt_perm` 裡那個角落的項目（`experiment.js:598`）。
- `chosen_slot = info.slot`（`experiment.js:599`）；`pressed_key`：有答是 `"mouse"`，沒答是 `null`（`experiment.js:600`）。
- `init_late`：`MOUSE.init_limit` 是 `null` 就是 0；否則沒動過或太晚才動是 1（`experiment.js:601`）。題目表目前 `init_limit` 是 `null`（讀檔），所以現在一定是 0（推論）。
- `drag_ok`：`hold.ok` 是 1、有放開過、而且第一次放開在某個框上 → 1，否則 0（`experiment.js:602`）。
- `chosen_item`：點的角落在學習時的項目；沒答是 `null`（`experiment.js:603`）。
- `outcome` 的第一版：沒答 `"noresp"`；等於目標 `"correct"`；等於 `cued_item` 是 `"intrusion"`；其他 `"other"`（`experiment.js:604`）。`is_correct` = 是不是 `"correct"`（`experiment.js:605`）。
- `err_rel`：沒答或第一版答對是 `null`；否則是 `chosen_item XOR target_item`（1 = 只差顏色、2 = 只差聲音、3 = 都差）（`experiment.js:606`）。

第 3 步，Psi 更新與「只看被校準那一個維度」的計分（`experiment.js:610-621`）

- `prac`、`colBlock`、`psi` 和 `prepareTrial` 同樣的判斷（`experiment.js:610-611`）。
- `adapt_resp`、`adapt_corr` 先是 `null`（`experiment.js:612`）。
- 只有「有答而且這一題沒作廢」才進這一段（`experiment.js:613`）
  - `adapt_resp`：顏色題 = 選到的項目的顏色位元；聲音題 = 選到的項目聲音位元是 0 就是 1，否則 0（`experiment.js:614`）。
  - 不是練習才 `psi.update(adapt_resp)`（`experiment.js:615`）。
  - `adapt_corr`：`adapt_resp` 等於（`s.adapt_x > 0` 是 1，否則 0）就是 1（`experiment.js:616`）。
  - `outcome` 改寫成 `"correct"` 或 `"other"`，`is_correct` 跟著改（`experiment.js:617-618`）。
- 作廢的題：`outcome = "void"`，`is_correct = false`（`experiment.js:620`）。
- `lam`：練習題是 `[null, null]`，否則是 Psi 目前估計的 alpha、beta（`experiment.js:621`）。
- 沒答或作廢的題沒有更新 Psi，所以下一題 `prepareTrial` 讀到的還是同一個格點（推論，依 `experiment.js:348`、`experiment.js:613-615`）。

第 4 步，回饋（`experiment.js:623-631`）

- `ok(it)`：顏色題看項目的顏色位元和目標一不一樣；聲音題看聲音位元（`experiment.js:623`）。
- 沒作廢的話：四個角落裡，凡是那裡的項目在被校準的維度上是對的，就顯示那個角落的粗框（`experiment.js:624`）。四個空框沒有被藏起來，繼續留著（`experiment.js:622`）。
- 回饋文字（`experiment.js:625-627`）
  - 作廢：只有 `cond.text.fb_void`。
  - 否則第一行是 `fb_correct`、`fb_noresp` 或 `fb_wrong` 其中一個，第二行 `fb_framed`；`init_late` 是 1 再加 `fb_init_late`；`hold.ok` 是 0 再加 `fb_hold`；`hold.ok` 是 1、有答、但 `drag_ok` 是 0 再加 `fb_drag`。
- 顯示文字（`experiment.js:628`）。
- 排兩個事件：`ms(T.feedback)` 之後藏起空框、粗框、文字（`experiment.js:630`）；再 `ms(T.feedback_blank)` 之後 `finish`（`experiment.js:631`）。

第 5 步，這一題的資料列 `s.data`（`experiment.js:633-668`），依意思分組

| 組 | 欄位 | 行 |
|---|---|---|
| 這是哪一題 | `task`（固定 `"wm"`）、`procedure`（固定 `"no_cue"`）、`phase`、`is_practice`、`trial_i`、`block_trial` | `experiment.js:635` |
| 這一題的水準 | `adapt_x`、`adapt_index`（格點編號 `s.k`） | `experiment.js:636` |
| | `colour_arc_lo`、`colour_arc_hi`、`colour_hex_lo`、`colour_hex_hi` | `experiment.js:637` |
| | `snr_hi`、`snr_lo` | `experiment.js:638` |
| 學習畫面 | `quad_content`、`time_perm`（都存成 JSON 字串）、`target_serial` | `experiment.js:639` |
| | `item0_file` … `item3_seed`：四個項目各自的檔名、dB、種子（種子存成字串） | `experiment.js:667` |
| | `studyUR`、`studyUL`、`studyBL`、`studyBR`：那個角落的顏色、聲音檔、起點，用直線符號接成一個字串 | `experiment.js:668` |
| 遮蔽 | `mask_dur`、`mask_visual`、`mask_audio`、`mask_vis_seed` | `experiment.js:640` |
| | `mask_file`、`mask_noise_seed`、`mask_noise_db`、`mask_noise_rms`、`mask_ref_rms` | `experiment.js:641` |
| 提示欄位（這裡是固定值）與目標 | `cue_valid`、`relation`、`relation_name`、`target_item`、`cued_item` | `experiment.js:642` |
| | `target_quad`、`cue_idx`、`cue_color` | `experiment.js:643` |
| | `target_snr`、`cued_snr` | `experiment.js:644` |
| 探測的聲音 | `probe_file`、`probe_db`、`probe_seed` | `experiment.js:645` |
| 作答 | `opt_perm`、`pressed_key`、`chosen_slot`、`chosen_item` | `experiment.js:646` |
| | `chosen_color`、`chosen_label`（點的角落學習時那個項目的顏色與標籤）、`target_label` | `experiment.js:648` |
| | `outcome`、`err_rel` | `experiment.js:649` |
| | `err_rel_name`、`is_correct`、`rt`（毫秒，小數一位；沒答是 `null`） | `experiment.js:650` |
| | `resp_limit_s` | `experiment.js:651` |
| 滑鼠 | `response_mode`（固定 `"mouse"`）、`mt_x`、`mt_y`、`mt_t`（JSON 字串）、`mt_n`（點數） | `experiment.js:653` |
| | `mt_init_ms`、`init_limit_s`、`init_late`、`mt_clicks_outside` | `experiment.js:654` |
| | `drag_ok`、`mt_release_ms`、`mt_release_slot`、`mt_releases` | `experiment.js:655` |
| | `hold_ok`、`hold_broken`、`hold_press_ms`、`hold_wait_ms`、`hold_ignored`、`pointer_type`（固定 `"mouse"`） | `experiment.js:656` |
| Psi | `adapt_resp`、`adapt_corr` | `experiment.js:657` |
| | `psi_alpha`、`psi_beta`、`psi_next_index`、`psi_next_x`、`psi_ties`（練習題都是 `null`） | `experiment.js:658` |
| 顯示環境 | `px_per_deg`、`viewport_w`、`viewport_h`、`fullscreen`、`device_pixel_ratio` | `experiment.js:659` |
| | `void`（`""` 或失去的原因）、`fs_exits`、`zoom_events`（整場累計）、`zoom_seen` | `experiment.js:661` |
| 上傳 | `save_ok`、`save_fail`、`save_last_ms`、`save_last_rows`、`save_last_error` | `experiment.js:663` |
| 聲音裝置 | `audio_sample_rate`、`audio_base_latency`、`audio_output_latency` | `experiment.js:664` |
| 時間品質 | `onsets_ms`（JSON 字串）、`late_max_ms`、`frame_gap_max_ms`、`hidden_during_trial` | `experiment.js:665` |

第 6 步，最後一題才有的欄位（`experiment.js:670-678`）

- 條件：聲音段，而且 `block_trial` 等於 `N_SND`（`experiment.js:670`）。
- `lc`、`ls`：兩個 Psi 的最後估計（`experiment.js:671`）。
- `clip`：把值夾在上下限之間（`experiment.js:672`）。
- `c`：`GrtPsi.grtIntensities(psiCol, cond.psi.overall_acc, lc)` 算出兩個顏色水準，夾在 `cond.colour.arc_range` 裡（`experiment.js:673`）。
- `sn`：同樣算兩個聲音水準，夾在正負 `C.SNR_LIM` 裡（`experiment.js:674`）。
- 寫進這一列：`psi_col_alpha`、`psi_col_beta`、`psi_snd_alpha`、`psi_snd_beta`（`experiment.js:675`）；`final_colour_arc_lo = c[0]`、`final_colour_arc_hi = c[1]`、`final_snr_hi = sn[1]`、`final_snr_lo = sn[0]`（`experiment.js:676`）；`snr_token`、`snr_lim`（`experiment.js:677`）。
- 這些是「主實驗會用的水準」，這一頁本身不跑主實驗（`experiment.js:669`、`experiment.js:1-2`）。

#### 1.13.12 `finish()`（`experiment.js:681-687`）

- `finished` 設真，畫面迴圈停（`experiment.js:682`）；`guard.onTrip` 清掉（`experiment.js:683`）；拿掉分頁隱藏的監聽（`experiment.js:684`）；清空顯示區（`experiment.js:685`）；`done(s.data)` 把資料交出去（`experiment.js:686`）。

### 1.14 `GrtWmTrial`（`experiment.js:690-695`）

- 一個 jsPsych 外掛（把一種頁面包成 jsPsych 認得的形式）。`trial()` 做的事：`prepareTrial(trial.phase, trial.n)` 得到 `s`，交給 `runTrial`，做完用 `finishTrial(data)` 把資料列交給 jsPsych（`experiment.js:692`）。
- 參數兩個：`phase`（字串）、`n`（整數）（`experiment.js:694-695`）。

### 1.15 整場的時間表（`experiment.js:697-827`）

兩個小工具：

- `page(html, extra)`：一頁文字，按空白鍵繼續，結束後空 300 毫秒（`experiment.js:702`）。
- `lab(txt)`：把實驗室的文字跳脫後放進類別 `labtext` 的區塊（`experiment.js:703`）；`labtext` 保留換行（`index.html:29`）。

依序：

1. Pavlovia 初始化（只在 Pavlovia 上）（`experiment.js:699`）。
2. 預載耳機音（沒有 `skipcheck` 才有）：把耳機檢查的 Blob URL 交給 jsPsych 預載，顯示進度條，最多等 600000 毫秒（`experiment.js:700-701`）。
3. 歡迎頁：`cond.text.welcome`。按下空白鍵時順便 `AC.resume()`，瀏覽器才肯讓聲音時鐘走（`experiment.js:705-706`）。
4. 全螢幕頁（`task: "fsgate"`，`experiment.js:712-738`）
   - 顯示 `cond.text.fs_gate`、一個按鈕（`cond.text.fs_button`）、一行訊息位置（`experiment.js:713-714`）。
   - 瀏覽器沒有全螢幕功能而題目表要求全螢幕 → `endEarly`，顯示 `cond.text.fs_unsupported`（`experiment.js:718-720`）。
   - `pass()`（`experiment.js:721-733`）：已經通過、或要求全螢幕而還不是 → 不做事（`experiment.js:722`）；`zoomBad()` 有東西 → 在訊息位置顯示 `cond.text.zoom_lost`，不通過（`experiment.js:724`）；都好 → 等 400 毫秒（視窗要一點時間長大，`experiment.js:710-711`），然後 `armGuard()`、寫屬性 `fs_gate_ms`、`fs_gate_clicks`、`dpr_start`、`screen_w`、`screen_h`、結束這一頁並記 `zoom_seen`（`experiment.js:726-732`）。
   - 按鈕按下：次數加一，`askFs()` 之後跑 `pass`（`experiment.js:734`）；另外每 300 毫秒也跑一次 `pass`（`experiment.js:735`）。
   - 測試掛鉤 `window.__fsgate`：按鈕的位置（`experiment.js:736-737`）。
5. 是非題的做法 `ask(name, html, sorry)`（`experiment.js:743-746`）：按 Y 或 N（`task: "screen"`、`question: name`）；答案寫成屬性 `name` = 1 或 0；答 N 就 `endEarly`，顯示 `sorry` 與「Nothing has been recorded」。
   - `native_english`：英語是不是母語（`experiment.js:747`）。
   - `wired_headphones`：是不是有線耳機（`experiment.js:748`）。
   - `night_light_off`：夜間濾光有沒有關（`experiment.js:750`）。
6. 指標裝置（`experiment.js:757-760`）：`fine` = 瀏覽器回報有「精細的、可以懸停的」指標裝置；寫成屬性 `pointer_fine`。不是的話插入一頁，10 毫秒後 `endEarly`，顯示 `cond.text.no_pointer`。
7. 是非題 `uses_mouse`：是不是用滑鼠（`experiment.js:761`）。
8. 滑鼠檢查（`task: "mousecheck"`，`experiment.js:762-781`）
   - 顯示 `cond.text.mouse_check` 與一個直徑 56 像素的圓（`experiment.js:763-764`）。
   - `mv`：數滑鼠移動了幾次（`experiment.js:767`）。
   - `dn`（`experiment.js:768-777`）：不在圓上或不是左鍵 → 不理（`experiment.js:770-771`）；在圓上但不是滑鼠 → `refused` 加一，顯示 `cond.text.mouse_check_bad`（把 `{type}` 換成回報的種類）（`experiment.js:772`）；是滑鼠 → 拿掉監聽，寫屬性 `mouse_check_ms`、`mouse_check_refused`，結束這一頁並記 `moves_before_click`（`experiment.js:773-776`）。
   - 測試掛鉤 `window.__mousecheck`（`experiment.js:779-780`）。
9. 耳機檢查（沒有 `skipcheck` 才有，`experiment.js:784-805`）
   - 說明頁（`experiment.js:785-787`）。
   - 每一題：三個音依序播，畫面顯示 1、2、3（`experiment.js:789-792`）；然後問哪一個最小聲，按 1、2 或 3（`task: "hpcheck"`），結束時算 `correct`（`experiment.js:793-795`）。
   - 結果頁（`experiment.js:797-804`）：加總答對題數，寫屬性 `hp_correct`、`hp_pass`（達到 `HP_PASS` 是 1）（`experiment.js:799-800`）；通過顯示通過，沒過顯示幾分之幾並請受試者戴好耳機重新載入（`experiment.js:801-802`）；沒過的話按空白鍵後 `endEarly`（`experiment.js:804`）。
   - 題目表目前有 6 題耳機檢查（讀檔）。
10. 說明頁：`cond.text.instructions`（`experiment.js:809`）。
11. 滑鼠練習：`N_PRAC` 題 `GrtWmTrial`，`phase: "practice_mouse"`（`experiment.js:812`）；有練習的話接一頁 `cond.text.practice_done`（`experiment.js:813`）。
12. 顏色校準：`N_COL` 題，`phase: "adapt_col"`（`experiment.js:814`）。
13. 休息頁：`cond.text.rest_after_colour`（`experiment.js:815`）。
14. 聲音校準：`N_SND` 題，`phase: "adapt_snd"`（`experiment.js:816`）。
15. 存檔頁（只在 Pavlovia 上）：顯示 `cond.text.saving`，等 `saver.current` 完成才往下，並記 `save_ok`、`save_fail`（`experiment.js:819-820`）。
16. Pavlovia 結束（只在 Pavlovia 上）：外掛存完整檔，帶 `participantId: PID`（`experiment.js:821`）。
17. 結束頁（`experiment.js:823-826`）：開始時 `completed = true`；從 Prolific 來的顯示 3 秒，其他 1.5 秒（`experiment.js:823`）。文字：一句謝謝（`experiment.js:824`）；從 Prolific 來而且有完成碼 → 加一句「會被帶回 Prolific」與連結（`experiment.js:825`）；從 Prolific 來但沒有完成碼 → 加一句「Prolific ID 已記錄，可以關掉視窗回 Prolific」（`experiment.js:826`）。
18. `jsPsych.run(timeline)` 開始跑（`experiment.js:827`）。整場結束後由 `on_finish` 接手（1.6 第 3 點）。

### 1.16 最外層的錯誤處理（`experiment.js:828-833`）

- 啟動鏈裡任何沒被 `fatal` 報過的錯（訊息不是 `"grt_nocue:"` 開頭）→ 用 `fatal` 顯示「An unexpected error stopped the page」，再把錯丟出去（`experiment.js:830-831`）。

### 1.17 給自動測試用的掛鉤

都掛在 `window` 上，受試者看不到：`__pid`（`experiment.js:107`）、`jsPsychInstance`（`experiment.js:125`）、`__psi`、`__hp`（`experiment.js:175-176`）、`__zoomBad`（`experiment.js:219`）、`__guard`（`experiment.js:242`）、`__saver`（`experiment.js:299`）、`__prolific`（`experiment.js:311`）、`__hold`（`experiment.js:502`、`experiment.js:553`）、`__task`（`experiment.js:568`、`experiment.js:595`）、`__fsgate`（`experiment.js:730`、`experiment.js:737`）、`__mousecheck`（`experiment.js:775`、`experiment.js:780`）。

---

## 2. 專案裡其他的檔案

### 2.1 複製品：`index.html`、`psi.js`、`js/`

- 清單 `COPIED`：`psi.js`、`index.html`、`js/jspsych.js`、`js/jspsych.css`、三個 `js/plugin-*.js`，共 7 個檔（`make_grt_nocue_stimuli.py:49-50`）。
- 怎麼複製：`copy_page_files()` 對清單裡每一個相對路徑，從 `online/grt_calib/` 用 `shutil.copyfile` 複製到 `online/grt_nocue/`，目的資料夾不存在就先建立（`make_grt_nocue_stimuli.py:175-179`；來源資料夾 `SOURCE` 在 `make_grt_nocue_stimuli.py:47`）。
- 什麼時候複製：`main()` 一開始，在產生題目表之前，因為題目表要記 `psi.js` 裡模組的檢查碼（`make_grt_nocue_stimuli.py:185`）。
- 要改這些檔請改 `grt_calib/` 的再重建；測試會在複製品不同時失敗（`make_grt_nocue_stimuli.py:19-20`、`README.md:44-45`）。
- 這次用 `cmp` 比過：7 個檔和 `online/grt_calib/` 的完全相同（這次量到的，不是程式碼）。
- `index.html` 做什麼
  - 依序載入 jsPsych 與三個外掛；某一個沒有定義它的全域名稱時，改從 CDN 載同一版，並用雜湊檢查（`index.html:6-16`）。
  - 載入 `psi.js`（`index.html:18`）；載入 Pavlovia 的外掛，載不到只在主控台警告（`index.html:20`）。
  - 樣式：頁面灰底白字（`index.html:24`）；`#stage` 與它裡面元素的規則（`index.html:36-37`）；回饋文字 `.fbtext`（`index.html:39`）；畫布不做平滑（`index.html:40`）；蓋板 `#guard`（`index.html:42-43`）；全螢幕按鈕 `.fsbtn`（`index.html:45`）；關掉觸控手勢（`index.html:46`）。
  - 最後載入 `experiment.js`（`index.html:50`）。
- `psi.js`：兩個 Psi 程序，是 `AGRT.py` 的移植，計算在內嵌的 WebAssembly 模組裡；內部不在這份文件的範圍。這一頁用到的介面：`GrtPsi.ready`、`GrtPsi.makeDimension`、`GrtPsi.WASM_SHA256`、`GrtPsi.engine`、`GrtPsi.grtIntensities`，以及 Psi 物件的 `x`、`nextIntensityIndex`、`nextIntensity`、`nTies`、`update()`、`estimateLambda()`（用到的地方：`experiment.js:148`、`experiment.js:163-170`、`experiment.js:320`、`experiment.js:348`、`experiment.js:615`、`experiment.js:621`、`experiment.js:658`、`experiment.js:673`）。

### 2.2 `conditions.json`（題目表）

這一節的內容都是（讀檔）。

- 沒有「一題一項」的清單：這個檔案沒有 `trials` 這個鍵。每一題的內容是頁面當場由 Psi 的提議與隨機抽取組出來的（`experiment.js:343-387`）。
- 最上層 21 個鍵，依檔案裡的順序：

| 鍵 | 內容 |
|---|---|
| `design` | `"grt_nocue"` |
| `version` | 1 |
| `built` | `"2026-12-24"` |
| `plan_seed` | 一個整數 |
| `built_from` | 6 個來源檔各自的檢查碼：`GRTv3_nocue_EN.py`、`AGRT.py`、`snr_audio.py`、`snr_runtime.py`、`agrt_colour_lut.json`、一個語音 wav |
| `sound` | `token`、`n_per_level`（3）、`levels`、`fixed`、`mask` |
| `images` | 空的 |
| `headphone_check` | 6 項 |
| `bundle_groups` | 13 組：`hp`、`fix`、`mask`、`s0` … `s9`；每組是一串檔名 |
| `constants` | 34 個從實驗室程式讀來的常數 |
| `mouse` | `start_radius`、`hit`、`init_dist`、`init_limit`、`min_interval_ms`、`hold_hint_after_ms` |
| `practice` | `n`（6）、`k_lo`（0）、`k_hi`（99） |
| `display` | `require_fullscreen`（真）、`zoom_tolerance`（0.02）、`poll_ms`（400） |
| `save` | `every_trial`（真） |
| `prolific` | `completion_code`（空字串） |
| `timing` | `fix_dur`、`start`、`dur`、`mask_dur`、`resp_limit`、`feedback`、`feedback_blank` |
| `geometry` | `ecc`、`pos`、`names`、`square`、`fixation`、`mask_size`、`mask_tex_n`、`fb_frame`、`fb_frame_line`、`fb_text_height`、`text_height`、`text_wrap`、`background`、`px_per_deg_lab`、`frame_line` |
| `psi` | `lapse`、`delta`、`overall_acc`、`wasm_sha256`、`colour`、`sound`；後兩個各有 `range`、`steps`（100）、`beta_range`、`x`（100 個格點）、`first_index`（50） |
| `colour` | `lut`、`arc_range`、`fixed_arc`、`fixed_hex`、`lo_hex`（100 個）、`hi_hex`（100 個） |
| `text` | 30 段給受試者看的文字 |
| `procedure` | `"no_cue"` |

- 清單裡一項長什麼樣：
  - `sound.levels` 有 50 項，一項 = 一個強度：`j`（編號）、`db`、`db_mirror`、`hi`（3 個樣本）、`lo`（3 個樣本）。
  - 一個聲音樣本：`file`、`db`、`seed`（字串）、`realised_db`、`peak_scale`。
  - `sound.fixed`：`db` 與 `samples`（樣本格式同上）；`sound.mask`：`db`、`ref_rms`、`sr`、`samples`；一個遮蔽樣本：`file`、`db`、`seed`、`rms`、`scale`。
  - `headphone_check` 的一項：`trial`、`files`（3 個檔名）、`answer`（正確的是第幾個）、`kinds`（3 個音各是哪一種）。
- 和 `grt_calib` 的題目表比，這裡少了 `timing.cue_frame`、`timing.cue_item` 與 `geometry` 的 `gap`、`box`、`label_height`、`cue_frame_line`、`keys_image`，多了 `geometry.frame_line` 與 `procedure`（`make_grt_nocue_stimuli.py:95-99`、`make_grt_nocue_stimuli.py:106`）。

### 2.3 `bundles/`、`stim/`、`MANIFEST.sha256`、`.gitignore`

- `stim/`：產生器寫出的 wav 檔；不進版本控制（`.gitignore:2`）。現在裡面有 396 個檔（這次用 `ls` 數的）。
- `bundles/stim_<組名>.json`：一包 = 一個 JSON，「檔名 → base64」；共 13 包，組名來自題目表的 `bundle_groups`（`pack_stimuli.py:38-39`、`pack_stimuli.py:48-51`）。
- `bundles/index.json`：每一包的路徑、檔數、大小；只是打包的記錄，頁面不讀（`pack_stimuli.py:52-53`、`check_pavlovia_deploy.py:36-37`）。
- `MANIFEST.sha256`：要上傳的檔案與各自的檢查碼、大小。現在列了 22 個檔（`MANIFEST.sha256:3-46`，每個檔兩行）。怎麼重寫寫在第 2 行（`MANIFEST.sha256:2`）。

### 2.4 `README.md`、`make_procedure_figure.py` 與三張圖

只引用 `README.md` 寫了什麼，沒有重新驗證。

- 驗證（`README.md:102-137`）
  - 日期與環境：2026-12-24，開發容器，無頭 Chromium；Pavlovia 與 Prolific 的伺服器都是替身（`README.md:104`）。
  - 題目表測試 6 項、瀏覽器測試 5 項通過，並列出檢查了什麼（`README.md:106-112`）。
  - 完整長度的一場模擬：指令（`README.md:120-121`）與結果（`README.md:124-132`），包括 150 題、Psi 對模擬受試者的估計、用 `AGRT.py` 重跑 144 / 144 題水準相同、2 題作廢、150 次每題上傳。
  - 沒有驗證的：沒有真人做過；Firefox / Safari 沒試；沒有接過真的 Pavlovia 或 Prolific；其他兩項（`README.md:136-137`）。
- 部署（`README.md:139-148`）：還沒有部署，Pavlovia 上沒有這個專案（`README.md:141`）；要上傳 22 個檔（`README.md:142`）；推上去之後的檢查指令與預期輸出（`README.md:145`）；新專案的網址在研究者設定狀態之前是 404（`README.md:148`）。
- 還沒決定的事項列在 `README.md:92-100`。
- `make_procedure_figure.py`：把瀏覽器驅動程式截的圖拼成 `procedure.png`（上排 `grt_calib`、下排這裡）；兩個參數是兩個截圖資料夾（`make_procedure_figure.py:1-7`、`make_procedure_figure.py:17`）。
- `timeline.png` 由建置畫（`make_grt_nocue_stimuli.py:122`）；`example_run.png` 是完整一場模擬的圖（`README.md:121`、`README.md:125`）。

---

## 3. 建置工具 `online/make_grt_nocue_stimuli.py`（194 行）

### 3.1 它做什麼

- 匯入共用的產生器，叫它 `G`（`make_grt_nocue_stimuli.py:41`）。
- 自己不混聲音、不寫題目表；它把 `G` 的 14 個名稱暫時換成這個專案的，然後跑 `G.main()`，跑完換回去（`make_grt_nocue_stimuli.py:157-172`、`make_grt_nocue_stimuli.py:186-187`）。
- 指令的順序寫在檔頭：建置 → 打包 → 寫清單（`make_grt_nocue_stimuli.py:4-6`）。

### 3.2 自己的設定（`make_grt_nocue_stimuli.py:43-56`）

| 名稱 | 值 | 行 |
|---|---|---|
| `DESIGN` | `"grt_nocue"` | `make_grt_nocue_stimuli.py:43` |
| `VERSION` | 1 | `make_grt_nocue_stimuli.py:44` |
| `BUILT` | `"2026-12-24"`（固定日期，讓題目表可重現） | `make_grt_nocue_stimuli.py:45` |
| `OUT` | `online/grt_nocue` | `make_grt_nocue_stimuli.py:46` |
| `SOURCE` | `online/grt_calib`（複製的來源） | `make_grt_nocue_stimuli.py:47` |
| `LAB_SCRIPT` | 專案根目錄的 `GRTv3_nocue_EN.py` | `make_grt_nocue_stimuli.py:48` |
| `COPIED` | 7 個要複製的檔 | `make_grt_nocue_stimuli.py:49-50` |
| `FB_FRAMED` | `"The correct corner is framed."` | `make_grt_nocue_stimuli.py:51` |
| `PROLIFIC_COMPLETION_CODE` | 空字串 | `make_grt_nocue_stimuli.py:53` |
| `NOT_HERE` | `("GAP",)`：這支實驗室程式沒有的常數 | `make_grt_nocue_stimuli.py:55` |
| `NO_COMPONENT` | `("Cue", "BOX", "UL")`：這支實驗室程式沒有的畫面元件 | `make_grt_nocue_stimuli.py:56` |
| `FRAME_COMPONENT` | `"frameUR"`：拿它的線寬當四個空框的線寬 | `make_grt_nocue_stimuli.py:110` |

### 3.3 `configured()` 換掉哪些名稱（`make_grt_nocue_stimuli.py:157-172`）

`configured()` 是一個「情境管理器」：進入時做一件事，離開時（不管有沒有出錯）做另一件事。進入時把 `G` 的下列名稱設成新值（`make_grt_nocue_stimuli.py:166-167`），離開時設回原值（`make_grt_nocue_stimuli.py:170-172`）。原值在換之前先存起來（`make_grt_nocue_stimuli.py:165`）。換回去的理由：測試會把兩個建置匯入同一個程序（`make_grt_nocue_stimuli.py:159-160`）。

| 被換的名稱 | 換成什麼（`make_grt_nocue_stimuli.py:161-164`） | 產生器原本的值 | 產生器在哪裡用它 |
|---|---|---|---|
| `OUT` | 這裡的 `OUT` | `make_grt_calib_stimuli.py:58` | 讀 `psi.js`（`make_grt_calib_stimuli.py:300`）、寫 `conditions.json`（`make_grt_calib_stimuli.py:493`）、畫 `timeline.png`（`make_grt_calib_stimuli.py:495`） |
| `STIM` | `OUT/stim` | `make_grt_calib_stimuli.py:59` | 清掉舊檔再重建（`make_grt_calib_stimuli.py:426-429`）、放 wav（`make_grt_calib_stimuli.py:446`） |
| `LAB_SCRIPT` | `GRTv3_nocue_EN.py` | `make_grt_calib_stimuli.py:60` | 讀實驗室程式（`make_grt_calib_stimuli.py:125`） |
| `DESIGN` | `"grt_nocue"` | `make_grt_calib_stimuli.py:63` | 噪音種子的一部分（`make_grt_calib_stimuli.py:456`、`make_grt_calib_stimuli.py:458`、`make_grt_calib_stimuli.py:464`）、題目表的 `design`（`make_grt_calib_stimuli.py:486`） |
| `VERSION` | 1 | `make_grt_calib_stimuli.py:64` | 題目表的 `version`（`make_grt_calib_stimuli.py:486`） |
| `BUILT` | `"2026-12-24"` | `make_grt_calib_stimuli.py:70` | 題目表的 `built`（`make_grt_calib_stimuli.py:486`） |
| `IMAGES` | 空的 | `make_grt_calib_stimuli.py:103` | 要複製的圖片（`make_grt_calib_stimuli.py:469`） |
| `FB_FRAMED` | 這裡的 `FB_FRAMED` | `make_grt_calib_stimuli.py:104` | 檢查這句在實驗室程式裡，並放進文字（`make_grt_calib_stimuli.py:180-183`） |
| `PROLIFIC_COMPLETION_CODE` | 這裡的（空字串） | `make_grt_calib_stimuli.py:93` | 題目表的 `prolific`（`make_grt_calib_stimuli.py:382`） |
| `CONSTANTS` | 原清單去掉 `NOT_HERE` 裡的名稱 | `make_grt_calib_stimuli.py:107` | 要從實驗室程式讀哪些常數（`make_grt_calib_stimuli.py:240`、`make_grt_calib_stimuli.py:342`） |
| `adapt_text` | 這裡的函式 | `make_grt_calib_stimuli.py:307` | 改寫說明文字（`make_grt_calib_stimuli.py:367`） |
| `plan_static` | 這裡的函式 | `make_grt_calib_stimuli.py:339` | 題目表裡不含聲音的部分（`make_grt_calib_stimuli.py:477`） |
| `timeline_figure` | 這裡的函式 | `make_grt_calib_stimuli.py:511` | 畫時間軸（`make_grt_calib_stimuli.py:495`） |
| `component_kwargs` | 這裡的函式 | `make_grt_calib_stimuli.py:187` | 讀畫面元件的大小（`make_grt_calib_stimuli.py:358-363`） |

- 因為 `DESIGN` 是噪音種子的一部分，兩個專案播的不是同一批波形（`make_grt_nocue_stimuli.py:23-24`）。
- `IMAGES` 是空的時，產生器會把 `img` 這一組從 `bundle_groups` 拿掉（`make_grt_calib_stimuli.py:480-481`）。
- 沒有被換、沿用產生器的值：作答時限 `RESP_LIMIT_S`（`make_grt_nocue_stimuli.py:26`、`make_grt_calib_stimuli.py:75`）。

### 3.4 自己的函式

- `adapt_text(strings, C)`（`make_grt_nocue_stimuli.py:59-85`）
  - 收到：`strings`（從實驗室程式讀到的文字）與 `C`（常數）。回傳：兩段文字（歡迎頁、說明頁）（`make_grt_nocue_stimuli.py:85`）。
  - 三組「舊句 → 新句」：歡迎頁講場次結構的那一句（`make_grt_nocue_stimuli.py:62-67`）；說明頁講四個部分的那一句，改成兩個部分並帶入題數（`make_grt_nocue_stimuli.py:68-71`）；「speed is not important」那一句，改成有幾秒時限（用 `G.RESP_LIMIT_S`）（`make_grt_nocue_stimuli.py:72-74`）。
  - 檢查，任何一項不成立就停下並說明：實驗室的 `RESPONSE_MODE` 必須是 `'mouse'`（`make_grt_nocue_stimuli.py:75-76`）；三個舊句、`KEYS_INSTRUCTION` 都要還在原文裡，`MOUSE_INSTRUCTION` 要含三段指定的話（`make_grt_nocue_stimuli.py:77-81`）；`N_MOUSE_PRACTICE` 必須是 6（`make_grt_nocue_stimuli.py:82-83`）。
  - 說明頁另外把按鍵的說明換成滑鼠的說明（`make_grt_nocue_stimuli.py:84`）。
- `plan_static(ns)`（`make_grt_nocue_stimuli.py:91-107`）
  - 收到：從實驗室程式讀出的名稱空間。回傳：題目表裡不含聲音的部分。
  - 先跑產生器原本的 `plan_static`（事先存在 `_plan_static_calib`，`make_grt_nocue_stimuli.py:88`、`make_grt_nocue_stimuli.py:94`）。
  - 從 `timing` 拿掉 `cue_frame`、`cue_item`（`make_grt_nocue_stimuli.py:95-96`）；從 `geometry` 拿掉 `gap`、`box`、`label_height`、`cue_frame_line`、`keys_image`（`make_grt_nocue_stimuli.py:97-98`）。
  - 加上 `geometry.frame_line` = `frameUR` 元件的線寬（`make_grt_nocue_stimuli.py:99`）。
  - 兩個檢查：空框的寬要等於學習方塊的寬（`make_grt_nocue_stimuli.py:100-102`）；`fb_frame` 與 `mouse.hit` 都要等於方塊的大小（`make_grt_nocue_stimuli.py:103-105`）。不成立就停下。
  - 加上 `procedure = "no_cue"`（`make_grt_nocue_stimuli.py:106`）。
- `component_kwargs(name)`（`make_grt_nocue_stimuli.py:115-119`）
  - 收到：元件名稱。名稱在 `NO_COMPONENT` 裡 → 回傳一組空值（`make_grt_nocue_stimuli.py:117-118`）；否則交給產生器原本的函式（存在 `_component_kwargs_calib`，`make_grt_nocue_stimuli.py:112`、`make_grt_nocue_stimuli.py:119`）。
  - 用途：產生器原本的 `plan_static` 會去讀 `Cue`、`BOX`、`UL` 三個元件（`make_grt_calib_stimuli.py:358`、`make_grt_calib_stimuli.py:360`），這支實驗室程式沒有它們；回空值讓它不會停下，之後那幾項再被拿掉（`make_grt_nocue_stimuli.py:116`）。
- `timeline_figure(cond, path)`（`make_grt_nocue_stimuli.py:122-154`）
  - 收到：題目表與輸出路徑。不回傳；存一張 PNG（`make_grt_nocue_stimuli.py:154`）。
  - 三列：畫面、聲音、滑鼠（`make_grt_nocue_stimuli.py:133-138`）。時刻由題目表的 `timing` 算（`make_grt_nocue_stimuli.py:128-132`）。
  - 「按住」那一段畫成 0.5 秒，只是畫出來的寬度，不是計時（`make_grt_nocue_stimuli.py:130`）。
- `configured()`：見 3.3。
- `copy_page_files()`（`make_grt_nocue_stimuli.py:175-179`）：見 2.1。不收參數、不回傳。
- `main()`（`make_grt_nocue_stimuli.py:182-187`）
  - `online/grt_nocue/experiment.js` 不存在 → 停下，說它是這個專案自己的原始檔、不是建置的產物（`make_grt_nocue_stimuli.py:183-184`）。
  - `copy_page_files()`（`make_grt_nocue_stimuli.py:185`）。
  - 在 `configured()` 裡跑 `G.main()`（`make_grt_nocue_stimuli.py:186-187`）。
- 直接執行時（`make_grt_nocue_stimuli.py:190-194`）：帶 `--timeline` 只用現有的題目表重畫 `timeline.png`；否則跑 `main()`。

---

## 4. 共用工具裡為這個專案分支的地方

只列分支的那幾行。

- `online/pavlovia_to_grt_calib_csv.py`（把資料檔轉成 `data/` 裡的格式）
  - `DESIGNS`：兩個專案各一組設定。`grt_nocue` 的是 `exp_name="GRTv3_nocue"`、`lab="GRTv3_nocue_EN.py"`、`suffix="_grt_nocue_online"`、`extra_cols=["procedure"]`（`pavlovia_to_grt_calib_csv.py:45-46`）。
  - 選哪一組：讀第一題那一列的 `design`；不在 `DESIGNS` 裡就停下（`pavlovia_to_grt_calib_csv.py:190-193`）。題目表讀 `online/<design>/conditions.json`（`pavlovia_to_grt_calib_csv.py:194`）。
  - `procedure` 欄：輸出的欄位 = 共同欄位 + `extra_cols`，所以只有 `grt_nocue` 的檔多這一欄（`pavlovia_to_grt_calib_csv.py:223`、`pavlovia_to_grt_calib_csv.py:327`）。
  - `expName` 與輸出檔名用這一組的 `exp_name`、`suffix`（`pavlovia_to_grt_calib_csv.py:224`、`pavlovia_to_grt_calib_csv.py:325`）。
  - 重跑 `replay(rows, finals, design)`：`design` 是 `"grt_nocue"` 時，在 `configured()` 裡取實驗室的名稱空間，也就是用 `GRTv3_nocue_EN.py` 的設定建 `AGRT.py` 的物件；否則直接取（`pavlovia_to_grt_calib_csv.py:100-108`）。呼叫的地方：`pavlovia_to_grt_calib_csv.py:264`。
  - 印出的摘要：`hold_wait_ms` 超過 50 毫秒的題數，`grt_nocue` 印成「circle held more than 50 ms after it came on」，另一個印成「cue item delayed」（`pavlovia_to_grt_calib_csv.py:351-352`）。
- `online/grt_calib_browser_test.js`（用無頭瀏覽器加模擬受試者跑一場）
  - `--dir=grt_nocue`：從命令列找出 `--dir=`，取後面的名稱當專案資料夾 `NAME`，沒有就是 `grt_calib`；再把這個參數從命令列拿掉（`grt_calib_browser_test.js:52-54`）。
  - `NAME` 用在三處：載入那個資料夾的 `psi.js`（`grt_calib_browser_test.js:55`）、要服務的資料夾（`grt_calib_browser_test.js:60`）、假的 Pavlovia 設定裡的實驗名稱（`grt_calib_browser_test.js:149`）。
  - 註解寫明：這一頁的 `opt_perm` 是每個角落學習時的項目，所以模擬受試者不用改就能作答（`grt_calib_browser_test.js:40-42`）。
- `online/pack_stimuli.py`
  - `design` 是 `grt_calib` 或 `grt_nocue` 時走同一個分支：分組直接用題目表的 `bundle_groups`（`pack_stimuli.py:38-39`）。
- `online/check_pavlovia_deploy.py`
  - `EXTRA`：`grt_nocue` 和 `grt_calib` 一樣，在固定清單之外多一個 `psi.js`（`check_pavlovia_deploy.py:30`）。
  - 要上傳的清單 = 固定的 8 個 + `EXTRA` + 每一個 `bundles/stim_*.json`（`check_pavlovia_deploy.py:28-29`、`check_pavlovia_deploy.py:39-40`）。8 + 1 + 13 = 22（推論，算術；和 `README.md:142` 一致）。

---

## 5. 和 `online/grt_calib/experiment.js` 不同的地方

這一節是這次實際跑 `diff online/grt_calib/experiment.js online/grt_nocue/experiment.js` 的結果：39 個不同的區塊，`grt_calib` 那邊 81 行、這邊 88 行；其餘每一行都相同（這次量到的）。`grt_calib` 的檔 826 行，這裡 833 行。

| `grt_calib/experiment.js` 的行 | `grt_nocue/experiment.js` 的行 | 差在哪 |
|---|---|---|
| 1-9 | 1-21 | 檔頭：改寫成「沒有提示」的說明，加上兩種做法的對照與 `opt_perm = quad_content` |
| 18-19 | 30-32 | 檔頭：行號引用的說明；產生器與實驗室程式的名稱換成這個專案的 |
| 56 | 69 | `fatal` 丟的錯誤開頭 `"grt_calib: "` → `"grt_nocue: "` |
| 105 | 118 | 本機下載檔名 `_grt_calib.csv` → `_grt_nocue.csv` |
| 129 | （刪掉，位置在 141 之後） | 少了把 `img` 聲音包做成圖片 Blob URL 的那一行 |
| 142 | 154 | `wantUrl` 不再包含 `cond.images` 的圖片 |
| 144 | 156 | 缺檔訊息「sounds and pictures」→「sounds」 |
| 314 | 326 | 註解：「the cue item」→「the probe」 |
| 330 | 342 | 註解：`prepareTrial` 的標題行 |
| 365-371 | 377-385 | `prepareTrial` 的後半：`cued_item` 直接等於 `target_item`（原本是 `target_item ^ relation`）；`cue_idx` 直接等於 `target_quad`；`opt_perm` 從 `RNG.perm(4)` 改成 `quad_content` 的複本；多兩行註解 |
| 375 | 389 | 註解：一題的流程 |
| 380 | 394 | 註解：「framed options」→「framed corners」 |
| 404-412 | 418-420 | 畫面元素：拿掉提示框 `cueFrame`、提示項目 `cueItem`、方盒圖片 `box`、選項文字 `optLabel`、選項顏色 `optColour`；換成探測方塊 `probeSq` 與四個空框 `frames` |
| 424 | 432 | 時刻：`tCue`、`tCueItem`、`tTask` 三個 → 只有 `tReady` |
| 431-433 | 439-441 | 時間表：原本排 `cue`（顯示提示框並 `startHold`）與提示項目到期兩個事件；這裡只排一個 `circle`（`startHold`、`probeDue = true`、`maybeProbe`） |
| 438 | 446 | 註解：`probeBuf` 是什麼的聲音 |
| 471-477 | 479-485 | 註解：滑鼠作答的說明；這裡寫明 `hold_broken` 一直是 0 |
| 479-480 | 487-488 | 註解：「onset of the options」→「onset of the response screen」 |
| 485 | 493 | 狀態變數 `cueDue`、`cueOn` → `probeDue`、`starting` |
| 491 | 499 | 註解：`startHold` 什麼時候被叫 |
| 502 | 510 | `onDown` 裡呼叫 `maybeCue()` → `maybeProbe()` |
| 506-507 | 514 | `onUp`：少了「提示項目在的時候放開，`hold.broken` 加一」那一行；另一行只改註解 |
| 522-524 | 529-531 | `onMove`：原本在提示項目期間離開圈就 `hold.broken` 加一；這裡改成從圈外回到圈上時呼叫 `maybeProbe()` |
| 532-534 | 539-541 | 函式改名 `maybeCue` → `maybeProbe`；條件裡的 `cueDue`、`cueOn` 換成 `probeDue`、`starting` |
| 536-537 | 543-544 | 同上：提前結束的條件與設旗標 |
| 539-541 | 546-547 | `hold.wait` 的基準從 `tCueItem` 改成 `tReady`；原本在這裡播探測聲音並排 `cue_item` 與 `task` 兩個事件，這裡只排 `task` |
| 545 | 551-552 | `startTask`：原本顯示方盒與四個選項；這裡顯示探測方塊與四個空框，並在這裡播探測的聲音 |
| 549 | 556 | 註解：`hold.ok` 的意思 |
| 560 | 567 | 註解：「options」→「frames」 |
| 567-568 | 574-575 | 註解：作答規則的「option」→「frame」 |
| 571 | 578 | 註解：`clickOption` |
| 575 | 582 | 註解：「on no option」→「on no frame」 |
| 589-590 | 596-597 | `answered`：`hide(box)` → `hide(probeSq)`；計分的註解 |
| 595 | 602 | 註解：`drag_ok` |
| 615 | 622 | 註解：回饋 |
| 623 | 630 | 回饋結束時藏的東西：選項文字與顏色 → 四個空框 |
| 628 | 635 | 資料列多一欄 `procedure: "no_cue"` |
| 640 | 647 | 註解：`chosen_color`、`chosen_label` 的意思 |
| 823 | 830 | 最外層 `catch` 比對的開頭 `"grt_calib:"` → `"grt_nocue:"` |

沒有出現在 diff 裡、所以兩支完全相同的部分（推論，依上表）：網址參數、Prolific、`loadJson`、`makeRng`、`participantId`、Psi 的建立與核對、全螢幕與縮放的守衛、每題上傳、`take` / `levelOf` / `buffer`、`prepareTrial` 的前半、畫面迴圈、聲音排程、`startTask` 的軌跡記錄與時限、`clickOption` 的判斷、`answered` 的計分與 Psi 更新、資料列其餘欄位、`finish`、`GrtWmTrial`、整場的時間表。

---

## 6. 看到但沒有動的地方

只列出來，沒有改任何東西。

1. `experiment.js:37`：註解寫「the two yes/no questions stay」，但時間表裡現在有四個是非題（`experiment.js:747`、`experiment.js:748`、`experiment.js:750`、`experiment.js:761`）。
2. 註解裡的「version 3 / 4 / 5 / 6 / 7」是 `grt_calib` 的版本號（`experiment.js:24-25`、`experiment.js:51`、`experiment.js:147`、`experiment.js:190`、`experiment.js:265-266`、`experiment.js:301`、`experiment.js:660`、`experiment.js:708`、`experiment.js:749`、`experiment.js:752`）；這個專案自己的 `VERSION` 是 1（`make_grt_nocue_stimuli.py:44`）。資料裡的 `version` 欄是後者（`experiment.js:318`）。
3. `experiment.js:128`：註解說 `URLS` 放「headphone tones and pictures」，但這一頁沒有圖片（`experiment.js:154` 的註解自己寫了「no pictures on this page」；題目表的 `images` 是空的，讀檔）。
4. `experiment.js:556`：`hold.ok` 的條件裡有 `hold.broken === 0`，但 `hold.broken` 在這個檔案裡除了初值（`experiment.js:494`）與輸出（`experiment.js:656`）之外沒有別處會改它，這個條件永遠成立（推論，依 grep）。註解 `experiment.js:484` 說明了欄位是為了檔案格式留著。
5. `experiment.js:604`：`"intrusion"` 這個分支到不了，因為 `cued_item` 永遠等於 `target_item`（`experiment.js:380`），前一個條件會先成立（推論）。
6. `experiment.js:606` 與 `experiment.js:617`：`err_rel` 是用「整個項目有沒有選對」的第一版結果算的，之後 `outcome` 被改寫成只看被校準的維度。所以會有 `outcome` 是 `"correct"` 而 `err_rel` 不是空的列（選到另一個維度不同、被校準的維度相同的角落時）（推論）。這幾行和 `grt_calib` 的相同（不在 diff 裡）。
7. `experiment.js:652`：註解寫軌跡時間是「ms from the start click」；程式裡時間的零點是作答畫面出現（`experiment.js:554`），另一處註解也這樣寫（`experiment.js:486-487`）。這一行和 `grt_calib` 的相同（不在 diff 裡）。
8. 名稱是原本的：這一頁沒有「選項」，但函式叫 `clickOption`（`experiment.js:578`）、旗標叫 `optionsOn`（`experiment.js:493`）、欄位叫 `opt_perm`（`experiment.js:385`）、`cue_color` 其實是探測的顏色（`experiment.js:382`、`experiment.js:419`）。
9. `experiment.js:31` 說數字不寫在這個檔案裡，但有幾個是直接寫的：`HP_PASS = 5`（`experiment.js:48`）、`+ 0.6` 度（`experiment.js:395`）、提示字的位置 `-2.2` 與字高 `0.7`（`experiment.js:425`）、`lead = 0.12`（`experiment.js:471`）、探測聲音的 `0.02` 秒（`experiment.js:552`）、全螢幕頁的 400 與 300 毫秒（`experiment.js:732`、`experiment.js:735`）、滑鼠檢查的圓 56 像素（`experiment.js:764`）。
10. 註解引用的實驗室行號是 `GRTv3_ada_EN.py` 的，不是這個專案的實驗室程式；檔頭有說明（`experiment.js:30-31`），例如 `experiment.js:186`、`experiment.js:342`、`experiment.js:370`、`experiment.js:597`、`experiment.js:668`。
11. 題目表裡有些項目這一頁沒有讀（推論，依對 `experiment.js` 的 grep）：`constants` 的 `KEY_TO_SLOT`、`FEEDBACK_PRE_MAIN`、`SND_FEEDBACK` 等；`geometry` 的 `text_height`、`text_wrap`、`background`；`images`（空的）。
12. `index.html:31`（`.keys`）與 `index.html:38`（`#stage .label`）：這兩條樣式是給按鍵圖片與選項文字用的，這一頁的 `experiment.js` 沒有用到這兩個類別（推論，依 grep）。`index.html` 是複製品，所以和 `grt_calib` 一樣。
13. `.gitignore:1`：註解說 wav 檔由 `online/make_grt_calib_stimuli.py` 重建；在這個資料夾，實際下的指令是 `make_grt_nocue_stimuli.py`（`make_grt_nocue_stimuli.py:4`）。
14. `make_grt_calib_stimuli.py:295` 與 `make_grt_calib_stimuli.py:303`：說明與錯誤訊息寫「online/grt_calib/psi.js」，但實際讀的是 `OUT` 裡的 `psi.js`（`make_grt_calib_stimuli.py:300`），替這個專案建置時是 `online/grt_nocue/psi.js`（推論）。`make_grt_calib_stimuli.py:440` 的暫存資料夾前綴也是 `grt_calib_snd_`。
15. `make_grt_nocue_stimuli.py:137`：時間軸圖裡聲音的長度 `0.609` 秒是直接寫的數字，不是從題目表讀的。
16. `pavlovia_to_grt_calib_csv.py:45-46`：`DESIGNS` 裡的 `lab=` 這個鍵，在這支檔案裡 grep 不到讀它的地方（推論）。`pavlovia_to_grt_calib_csv.py:47` 的 `PLAN` 固定指向 `grt_calib` 的題目表，在這支檔案裡 grep 也只找到定義的那一行；`convert()` 實際讀的是 `pavlovia_to_grt_calib_csv.py:194`。
17. `pavlovia_to_grt_calib_csv.py:352`：摘要裡的鍵叫 `cue_item_delayed_trials`，對 `grt_nocue` 的檔它數的是「起始圈出現到按住超過 50 毫秒」的題數（`pavlovia_to_grt_calib_csv.py:351` 的註解有寫），名稱沒有跟著換。
18. `grt_calib_browser_test.js:207`：截圖的名稱 `4_cue_frame`、`5_cue_item` 對兩個專案都用；`make_procedure_figure.py:22` 就是拿 `adapt_col_4_cue_frame` 這張當「起始圈」那一格。`grt_calib_browser_test.js:56` 的預設輸出檔名也是 `grt_calib_browser_test.csv`。
19. `experiment.js:188`：練習題的序列位置計畫是 6 題取除以 4 的餘數，所以四個位置不會一樣多（推論，算術）；校準的 72 題是 4 的倍數，沒有這個情況。
