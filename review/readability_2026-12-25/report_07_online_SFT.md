# 易讀性評分 07：線上 SFT 頁面（`online/sft_calib/experiment.js`）

| criterion | max | score |
|---|---|---|
| A 找得到東西 | 20 | 12.7 |
| B 符合 Builder 的想法 | 20 | 8 |
| C 安全地改一個值 | 15 | 7 |
| D 每一塊的大小 | 15 | 6 |
| E 名稱 | 10 | 4.5 |
| F 註解 | 10 | 6 |
| G 殘留物 | 10 | 5 |
| **總分** | **100** | **49.2** |

範圍 44–54。最沒把握的是 B（見文末）。

讀了什麼：`online/sft_calib/experiment.js` 全部 619 行、`online/sft_calib/js/sft_fit.js` 全部 137 行、`online/sft_calib/index.html` 全部 50 行、`conditions.json` 的鍵（沒讀內容列）、指標檔 `m7.json`。為了查「名稱在哪裡定義／有沒有被用到」另外只用搜尋看了：`online/make_sft_calib_stimuli.py`（3 個名稱）、`SFT_WM_nochange_EN.py`（4 個函式的行號）、`adaptive_vawm_EN.py`（色差單位的註解）、`online/*_browser_test.js` 與 `tests/`（測試掛勾有沒有人讀）。`online/sft_main/experiment.js` 與本檔逐位元組相同（`diff -q` 確認）。沒有執行任何測試或 session，沒有改任何檔案。

這個檔案不是 Builder 產生的，整份都是手寫；所以扣分 100 % 來自手寫程式，0 % 來自產生的樣板。

---

## A. 找得到東西：12.7 / 20

「命中」指含有該字的行數（對 `experiment.js` 搜尋）。

| 任務 | 搜尋的字與命中 | 要讀多少行才確定 | 最後位置 | 分數 |
|---|---|---|---|---|
| T1 改每個學習項目呈現多久 | `duration` 6 行（385、469、476、570、588、613），沒有一行有數字，只看到 `trial_duration: T.sound`；再找 `1000` 5 行，唯一像時間的是 140（探測的預設值，改了沒有作用）；再找 `timing` 2 行 → 195 | 頁內約 40 行，再開 `conditions.json`，再開產生器 | `experiment.js:195` `const T = Object.assign({}, cond.timing_ms)` → `conditions.json` 的 `timing_ms.colour` / `timing_ms.sound` → 真正的來源 `online/make_sft_calib_stimuli.py:380` | 1 |
| T2 改校準試次數 | `calib` 26 行、`trials` 18 行、`n_calib` 0 行、`n_per_level` 0 行；頁內只找到 `MAX_TRIALS`（64，測試用）和 `pick`（198，取計畫裡的列） | 頁內約 30 行，再開 `conditions.json`，再開產生器 | 頁面不含這個數字：`experiment.js:198` 只是數 `cond.trials` 的列；真正的來源 `online/make_sft_calib_stimuli.py:73-74`（`N_WARMUP_ONLINE`、`N_PER_LEVEL_ONLINE`） | 1 |
| T3 改校準區塊前的指導語 | `Part ` 5 行，或螢幕上的句子 `practice trials with feedback` 1 行 | 7 行 | `experiment.js:513-519` | 3.33 |
| T4 按鍵變成對／錯 | `correct` 11 行 | 約 5 行（但該行很長） | `experiment.js:473`（校準）；第三部分另有一份相同的式子在 `experiment.js:583` | 3.33 |
| T5 反應時間寫進資料 | `rt` 98 行（`part`、`start` 都命中，沒用）；`addData` 0 行；改找 `rt:` 5 行 | 約 20 行（118–136），而且要先知道 `finishTrial({...})` 就是寫資料 | `experiment.js:129`，在外掛類別 `SftProbePlugin` 裡 | 2 |
| T6 試次中離開全螢幕會怎樣 | `full screen` 17 行，第一個命中是檔頭 34–36 的文字說明，指向 236 的段落 | 236–321 約 86 行，再加 464、474、490 | 說明 `experiment.js:236-247`；程式分散在 `guardCheck` 285、`guard.onTrip` 320、`hold` 321、`stampRow` 360、`runFit` 490 | 2 |

合計 12.66 → 12.7。

說明：
- T1、T2 給 1 分而不是 0：檔頭 `experiment.js:8-9` 有寫「計畫和聲音由產生器事先做好」，細心的讀者跟得到。但要經過三層（頁面 → `conditions.json` → 產生器），而且有兩個會改錯的地方：`experiment.js:140` 的預設值 1000／3000 永遠被 471 行傳入的值蓋掉；`conditions.json` 裡的 `n_per_level`、`n_warmup` 頁面完全沒讀（搜尋 0 行），手改它不會改變試次數。T2 我在 0 和 1 之間猶豫過，依「檔頭有指路」取 1。
- T4 第一個字就到，給滿分；兩份重複算在 G。
- T6 在 2 和 3.33 之間，取低的：文字說明一搜就到，但「實際做了什麼」分在五個地方。

---

## B. 符合 Builder 的想法：8 / 20

落在 7–12 這一級的下緣：流程由 Builder 模型以外的東西承載（把物件一個個 `push` 進 `timeline`、回呼函式），但從 379 行起大致照執行順序由上往下寫，也有段落註解。前 378 行（載入、全螢幕守衛、上傳、Prolific）不是照受試者經歷的順序。沒有任何一處用 Builder 的詞（routine、component、Begin Routine、End Routine）標示。

每個扣分的構造，各列一次，附讀者第一次遇到的行：

| 構造 | 第一次出現 | 為什麼這位讀者卡住 |
|---|---|---|
| 整個實驗包在一個 promise 的 `.then(([cond, ...bundles]) => {` 裡，427 行 | `experiment.js:193`（鏈的開頭在 181） | 不知道這段何時執行；參數用解構 |
| 外掛類別，裡面是回呼加計時器 | `experiment.js:118` | 探測畫面、反應時間、試次結束都在這裡，要讀懂類別才知道流程 |
| 流程是「先把物件推進陣列，之後才跑」 | `experiment.js:379` | `timeline.push(...)` 在頁面載入時就全部執行完；`on_finish`、`stimulus: () =>` 才是試次進行時執行。檔案沒有一句話說明這個差別 |
| 回傳試次物件的小函式（`page`、`still`、`hold`、`ask`） | `experiment.js:321`、`384` | 等於自製的 component，但沒有說它相當於哪一種 |
| `on_start` / `on_finish` 回呼（相當於 Begin / End Routine，但沒標示） | `experiment.js:430`、`473` | 記分和寫資料藏在一個 170 字以上的單行裡 |
| 執行中才填入的 `hooks` 物件 | `experiment.js:152` | 定義在前、內容在 200 行之後才填（308、357、372） |
| 視窗事件監聽器 | `experiment.js:81`、`302-317` | 不屬於任何 routine，隨時會被觸發 |
| 跨事件共用的變數 `scope` | `experiment.js:319` | 守衛的事件、`hold` 的結束、探測的結束三處輪流讀寫 |
| 第一次用到才計算並記住的 `resolved(si)` | `experiment.js:547-556` | 第三部分的顏色和聲音寫成 `color: () => shown().targetCol`（579），因為水準要等擬合後才知道 |
| 測試掛勾 `window.__...` 夾在流程中 | `experiment.js:151` | 12 處，讀者分不出哪些是實驗的一部分 |

有幫助、所以沒有掉到 0–6 的：檔頭 19–23 行用文字寫出一個試次的時間順序；379 行之後的段落順序就是受試者經歷的順序（歡迎 → 全螢幕 → 三個問題 → 耳機檢查 → 第一、二部分 → 第三部分 → 存檔 → 結束）。

---

## C. 安全地改一個值：7 / 15

研究者會改的值在哪裡：
- 時間：頁面裡只有名稱 `T.fix`、`T.colour`、`T.sound`、`T.probe`、`T.window`、`T.feedback`（`experiment.js:195` 起），數字在 `conditions.json` 的 `timing_ms`（鍵名帶單位 ms），而該檔由 `online/make_sft_calib_stimuli.py:380` 寫出，那裡是一個函式呼叫裡的字面值 `dict(fix=300, colour=1000, ...)`，不是具名常數。
- 試次數：`online/make_sft_calib_stimuli.py:73-74`，具名、有註解。頁面只數計畫裡的列。
- 篩選標準：`cond.rt_min_s`、`cond.rt_max_s`（`experiment.js:490`），名稱帶單位。
- 指導語：直接寫在頁面裡出現的位置（390、513、594），這點好改。
- 方塊大小與位置：在第三個地方，`index.html:31-32` 的 CSS（100 px，左 50／中 250／右 450）。

也就是「一個具名的地方」存在，但不在讀者手上的檔案裡，頁面也沒有顯示數值。

裸數字的抽樣：指標檔列 39 個；我自己列出程式行裡 0/1/2 以外的數字共 42 個（多出的幾個在指導語文字裡），全部讀過。

| 類別 | 個數 | 例子 |
|---|---|---|
| 無害：數學常數、單位換算、四捨五入、索引、訊息截斷長度 | 23（55 %） | 104 行亂數器 6 個；`/ 1000` 換秒 3 個（490、498）；`* 1000) / 1000` 4 個（360、416）；`.slice(0, 160)` 等 3 個；`q.snd_key[5]` 2 個（573） |
| 真的是邏輯裡的裸數字 | 19（45 %） | 見下 |

19 個裡面，研究者可能會想改的 11 個：`post_trial_gap: 300`（384、429、444）和 `400`（447）；可用試次下限 `6`（497）；結束頁停留 `3000 : 1500`（613）與 `1500`（375）；載入提示的 `50 : 25` MB（185）；外掛預設值 `1000`、`3000`（140）。其餘 8 個是技術性的等待時間（283 的 200、298 的 100、417 的 400、420 的 300、509 的 80、381 的 600000、571 的種子位移 100）。

要改兩處以上才會一致的值：
1. 探測 1000 ms／作答 3000 ms：`experiment.js:140` 的預設值，和計畫的 `timing_ms.probe` / `window`（471、579 傳入）。
2. 擬合設定（tune、draws、chains、target_accept、plateau、seed）：`js/sft_fit.js:26` 的 `DEFAULTS`，和 `conditions.json` 的 `fit`（`experiment.js:499` 傳入）。
3. 檔頭 20–23 行註解裡的 0.3 s／1 s／3 s／0.8 s，和計畫的數字。
4. 回饋文字 "Correct" / "Wrong" / "No response"：`experiment.js:478` 和 `589`。
5. "Practice done. From now on there is no feedback."：`experiment.js:521` 和 `602`。
6. 記分式：`experiment.js:473` 和 `583`。
7. `conditions.json` 有兩份（`sft_calib/`、`sft_main/`），頁面程式也有兩份；檔頭第 8 行有警告只能改 `sft_calib/`，這是加分。
8. 耳機檢查通過標準 `HP_PASS = 5` 在頁面（69），題數 6 在計畫。

多個值重複、約一打實驗性的裸數字，落在 3–7 這一級；因為主要的時間和標準有具名且帶單位，取該級最高 7。

---

## D. 每一塊的大小：6 / 15

數字來自指標檔。
- 最長的函式：`experiment.js:193` 的匿名函式 427 行，裡面再定義 56 個函式。它有內部段落標記（`// ----` 共 8 個在裡面），所以讀者感受到的是段落。
- 讀者實際感受到的三個最長單位（以段落標記為界）：
  1. 第三部分到檔尾，527–619，93 行（中間沒有標記；存檔和結束頁也在裡面）
  2. 全螢幕與縮放，236–322，87 行
  3. 全螢幕入口＋三個問題＋耳機檢查，395–458，64 行（問題和耳機檢查沒有自己的標記）
- 巢狀：單一函式內的 if／for 巢狀最多 2 層，這點好。但函式套函式最深 5 層，在 `experiment.js:584`（193 的回呼 → `pushSet` 560 → `forEach` 571 → `on_finish` 583 → `SET_KEYS.forEach` 584）。
- 超過 120 字的行：174 / 620 = 28 %；超過 160 字的 57 行（9 %）；最長一行 384 字（`experiment.js:436`）。很多行一行放好幾個敘述（例如 473–474、583–586）。

「幾百行但有內部標記的單位」「巢狀 5–6」「非常多長行」三項同時成立，落在 4–8 這一級。段落本身不超過 93 行、控制巢狀只有 2，所以取中間 6。

---

## E. 名稱：4.5 / 10

抽樣 60 多個名稱（`T`、`D`、`LV`、`lv`、`lev`、`DFP_LV`、`RES`、`R`、`st`、`si`、`bi`、`k`、`i`、`ci`、`q`、`t`、`d`、`b`、`f`、`r`、`c`、`m`、`z`、`fb`、`mq`、`vv`、`rw`、`rh`、`TXT`、`FIX`、`DISP`、`PROV`、`PCODE`、`SRC`、`SET_KEYS`、`N_PARTS`、`HP_PASS`、`hooks`、`guard`、`saver`、`scope`、`stamp`、`stampRow`、`base`、`page`、`still`、`stage`、`say`、`hold`、`ask`、`pick`、`snd`、`want`、`lost`、`used`、`blocks`、`warm`、`cal`、`nTotal`、`pushTrial`、`pushSet`、`pushFit`、`runFit`、`resolveSet`、`resolved`、`shown`、`nearest`、`zoomSeen`、`zoomBad`）。

扣分：
- 一兩個字母、活得很久的名稱（−2）：`T`（195 定義，用到 588，近 400 行）；`D`（207 定義，用到 598）；`LV`（487–551）；`st`、`si`、`q`、`k`、`fb`（560–589 整個 `pushSet`）；`R`（574–584）。
- 同一件東西有好幾個名稱（−1.5）：聲音是 `audio`（`dim` 的值）、`sound`（`T.sound`、512 的 `what`）、`snd`（`snd_s1`）、`Aud`（`targetAud`）；顏色是 `colour`、`color`（`color1_target`）、`col`（`probe_col`）；練習是 `warm`／`"warmup"`（200）但螢幕上寫 practice（517），第三部分又叫 `nPrac`；第三部分本身叫 `dfp`、part 3、main task、`sft_main`。資料裡 `key` 和 `response` 是同一個值（473 `d.key = d.response`）。
- 一個名稱指兩件事（−1）：`i` 在 571 是索引、在 573 是字元 "1" 或 "2"（第幾個學習項目），相隔兩行；`base` 在 257／300 是全螢幕時的基準值、在 461 是資料列的欄位；`d` 是日期（111、335）、資料列（473）、頁面元素（228）；`b` 是聲音包（194）、區塊（511）、基準值（267）、按鈕（282）；`f` 是檔名（213）、函式（259、298）、干擾項（542）。
- 名稱說的和裝的不一樣（−1）：`TXT`（249）看起來是「所有文字」，只裝全螢幕和縮放的文字，指導語不在裡面（513）；全大寫讓人以為是常數，但 `LV` 會被改寫（505）、`RES`／`DFP_LV`／`FIT`／`DESIGN` 是 `let`（547、180、153）；`nTotal`（388）只算校準和練習，不含第三部分；`hooks.row`／`end`／`done`（152）說的是何時呼叫，不是做什麼；`snd`（174）是「檔名換成網址」的函式；`stamp`（335）是時間字串，`stampRow`（360）卻是往資料列加欄位的函式。

沒有底線開頭的暫存變數（`window.__...` 是測試掛勾，算在 G）。好的名稱：`pushTrial`、`runFit`、`zoomSeen`、`zoomBad`、`showCover`、`armGuard`、`endEarly`、`want`／`lost`／`used`。

---

## F. 註解：6 / 10

確實有的好處：註解量大（純註解 144 行，佔 23 %），而且大多在說「為什麼」：77–79（為何攔下離開頁面的詢問）、116–117（為何自己寫探測外掛）、131、223–226、237–247（頁面對全螢幕和縮放能做什麼、不能做什麼）、324–334（為何每個試次都上傳）、396–398、426–427、434–435。幾乎沒有只是重述程式的註解。

扣分：

1. 今天是錯的註解，驗證過 4 個（−2）：
   - `js/sft_fit.js:13` 寫顏色單位是 dE00。實驗室程式 `adaptive_vawm_EN.py:109` 自己的註解寫的是 ΔE76，不是 ΔE00。
   - `js/sft_fit.js:121` 寫 "pointsFromSummary below"，該函式在上面（`js/sft_fit.js:40`）。
   - `experiment.js:26` 寫 `?maxsets=N` 是「只跑第三部分的 N 組」。程式（`experiment.js:208-209`）是最多 N 組練習再加 N 組正式。
   - `experiment.js:45` 寫「三個是非題最先出現」。實際順序是預載（381）、歡迎頁（390）、全螢幕入口（399），然後才是問題（432–436）。
   
   另有 3 處不精確但沒算成錯：`experiment.js:327-328` 列舉每試次上傳檔的內容時漏了 `fsgate` 那一列（399 有 `task`）；`experiment.js:425` 寫「兩個要求」，現在問三個（第三個在 434 另有註解）；`experiment.js:178` 的註解講的是 183 行的事，卻放在不相干的 `b64bytes` 上面。
   
   引用實驗室程式的行號查過都對：`SFT_WM_nochange_EN.py:124`、`:139`、`:349`、`:373`、`:420`，以及 `index.html:29` 提到的 96–98。

2. 這位讀者跟不上的用語和指向手上沒有的文件（−1）：`DECISIONS 42` 等 5 處；以「plan version 5／6」的改版歷史來組織說明（檔頭 11、33 行）；`mulberry32 + Fisher-Yates`（101）；`js/sft_fit.js:18` 的 WASI、`nuts-rs`；`js/sft_fit.js:47-50` 的警告字串是中文夾 R 的用語，和全檔英文不一致。

3. 難的地方沒有註解（−1）：`experiment.js:573` 的 `q.snd_key[5]`（取鍵名的第 6 個字元當作第幾個項目，完全沒說明）；`experiment.js:298` 的 `guard.whenClear`（用 promise 每 100 ms 輪詢）；`experiment.js:188-190` 的 promise 鏈；`experiment.js:139-140` 的外掛參數表；沒有任何一句說明「`timeline.push` 是現在排、`on_finish` 是之後跑」。

---

## G. 殘留物：5 / 10

「沒人用」都用搜尋整個儲存庫的程式檔（`.js`、`.py`、`.html`，不含 `archive/`）確認。

1. 設了但沒有人讀的測試掛勾 7 個（−2）：`window.__hp`（216）、`window.__guard`（296）、`window.__saver`（358）、`window.__prolific`（374）、`window.__fit`（509）、`window.__dfp`（553）、`window.__nTrials`（617）。SFT 的瀏覽器測試只讀 `__pid`、`__fsgate`、`__probe`、`__study`、`jsPsychInstance`。變數 `nTotal`（388）只為了餵 `__nTrials`，等於沒用。
2. 重複的區塊（−2）：
   - base64 解碼迴圈：`experiment.js:173` 和 `179`
   - 學習畫面（凝視點、左色、右色、兩個聲音）：`experiment.js:465-469` 和 `566-570`
   - 記分：`experiment.js:473` 和 `583`
   - 回饋畫面：`experiment.js:475-478` 和 `587-589`
   - 三位小數的四捨五入：`experiment.js:360` 和 `416`
3. 永遠用不到的值和開關（−1）：`experiment.js:140` 的預設值 1000／3000（兩個呼叫處 471、579 都有傳值）；`SftWaitPlugin` 的 `html` 參數永遠是空字串（321）；`js/sft_fit.js:108`、`129` 的 `keepDraws` 分支沒有任何呼叫者；`js/sft_fit.js:27` 的 `UNITS.colour.shift` 和 `UNITS.audio.scale` 沒被讀（33–34 只用另外兩個）。`js/sft_fit.js:113` 的 `logp` 頁面不用，但檢查用的 node 腳本有用，不算殘留。

沒有找到無法到達的分支。五個測試用的網址參數（63–68）有被用到，不算殘留，但它們的分支散在正式流程裡（198、208、550）。

---

## 另外回報（不計分）

### 卡住的地方（讀者自己走不下去）
1. `experiment.js:193`：`.then(([cond, ...bundles]) => {`。之後的 427 行都在一個「檔案載完才執行」的回呼裡，讀者不知道它何時跑、`cond` 從哪來。
2. `experiment.js:118-136`：探測外掛是一個類別，裡面用回呼和三個計時器決定探測何時消失、試次何時結束、反應時間怎麼取。
3. `experiment.js:460-479`：`timeline.push(...)` 是載入時排好全部試次，`on_finish` 是之後才執行；檔案沒有說明，讀者會以為整段是每個試次跑一次。
4. `experiment.js:319-321` 加上 `464`、`474`：`scope` 由全螢幕事件、等待試次、探測結束三處共用，才決定一個試次是否作廢。
5. `experiment.js:195`：`T` 的數字不在頁面裡。要改時間或試次數必須去 `online/make_sft_calib_stimuli.py:380` 與 `:73-74` 再重新產生；手改 `conditions.json` 的 `n_per_level` 沒有作用。

### 最有幫助的三件事
1. 檔頭 1–60 行：用文字寫出一個試次的時間順序、所有測試用網址參數、每一個資料欄位的意思。
2. 段落標記加上說「為什麼」的整段說明（236–247、324–334），不必讀懂程式也知道這段在做什麼。
3. 從 379 行起照受試者經歷的順序往下寫，指導語就寫在它出現的位置（390、513、594），搜尋螢幕上的字就能找到。

### 最便宜的改進（只描述，沒有動手）
1. 在 `experiment.js:195` 旁加一段「設定在哪裡」：列出 `T` 每個鍵的數值與單位、試次數，各自寫出產生器的檔名和行，並註明手改 `conditions.json` 會被覆蓋、`n_per_level` 頁面不讀。影響 A（T1、T2 各可到 2–3.33，約 +2 到 +4）和 C（約 +2）。
2. 在 193 行後加一張「流程對照表」：設定（62–69）、流程（379–618）、routine「一個試次」（460–479）裡的 component 清單，並註明 `on_start` = Begin Routine、`on_finish` = End Routine、`timeline.push` 是先排後跑。影響 B（約 +3）和 F（約 +0.5）。
3. 把超過 120 字的行拆開：試次物件一個屬性一行，`on_finish` 一個敘述一行（特別是 473–474、583–586）。影響 D（約 +2）。
4. 記分、回饋畫面、學習畫面各抽成一個具名函式，校準和第三部分共用；合併 173 和 179。影響 G（約 +2）、A 的 T4、C。
5. 改名並清理：`T` → `TIMING_MS`、`D` → `mainTask`、`LV` → `fittedLevels`、573 的 `i` → `sndItem`、`R` → `setStimuli`；刪掉 7 個沒人讀的測試掛勾和 `nTotal`；改正 4 個錯的註解。影響 E（約 +2）、G（約 +1.5）、F（約 +1.5）。

### 有多確定
總分 49.2，範圍 44–54。
- 最沒把握的是 B：如果認定「前 378 行不照執行順序，而且閉包、promise、類別承載主流程而沒有橋」，會落到 0–6 那一級（約 5–6）；如果認為 379 行後的順序和檔頭的試次說明已經夠當橋，可以到 9–10。
- 其次是 A 的 T2（0 或 1）和 T6（2 或 3.33），合計上下約 2.3 分。
- 兩處取了較低的值並已在該處說明：T2、T6。

### Builder 產生的樣板佔扣分的比例
不適用：這個檔案整份手寫。扣掉的 50.8 分全部來自手寫程式。
