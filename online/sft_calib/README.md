# 線上版 SFT：只有校準（adaptive procedure）的專案（jsPsych 7，Pavlovia `LoraC/sft_calib`）

`SFT_WM_nochange_EN.py` 的**校準階段**：顏色校準、聲音校準，每一段做完頁面就擬合校準模型、記下這個人的 L 與 H，然後整場結束。
目的（`DECISIONS.md` 第 31 條）：找大約十位受試者只做這一段，看校準模型能不能替每個人找到落在測試範圍內的 L 與 H。

**2026-12-17 起分成兩個專案（`DECISIONS.md` 第 42 條）：**

| | 這個資料夾 `online/sft_calib/` | `online/sft_main/` |
|---|---|---|
| Pavlovia / GitLab 專案 | `LoraC/sft_calib` | `LoraC/sft_main` |
| 內容 | 兩段校準 + 擬合，結束 | 同樣的兩段校準 + 擬合，再接主作業（九種配對），用這個人自己的 L / H |
| 題目表的 `design` | `sft_calib` | `sft_main` |
| 約多久 | 25 分鐘 | 30 分鐘 |

兩個專案用**同一份網頁程式**：`experiment.js`、`index.html`、`js/` 的原始檔在這個資料夾，**只改這裡的**；產生器把它們複製到 `online/sft_main/`
（`online/make_sft_calib_stimuli.py:103` `PAGE_FILES`、`:361`）。兩邊的差別只在題目表：`sft_main` 的 `conditions.json` 有 `dfp`（主作業），這裡的沒有，
頁面看到沒有就不做第 3 段（`experiment.js:207`）。校準的題目、聲音檔、噪音兩邊逐位相同。主作業的說明在 `../sft_main/README.md`。

**第 6 版（12-17）**：必須全螢幕、不允許縮放、每答完一題就上傳、可以接 Prolific（見下面「第 6 版」）。

**第 7 版（12-23，`DECISIONS.md` 第 45 條）**：只改受試者看到的字。校準說明頁加一段 "Answer as quickly and as accurately as you can."（【碼】`experiment.js:518`）；
主作業開始前那一頁的 "speed is not important" 換成同一句（【碼】`experiment.js:603`，只有 `sft_main` 會出現）。題目、聲音檔、資料欄位都和第 6 版相同。
【量】12-23，開發容器：重建後兩個專案各只有 `conditions.json`（`version`、`built` 兩行）與 `experiment.js` 不同，打包檔逐位相同；
`pytest -q tests/test_sft_calib_online.py tests/test_grt_calib_plan.py tests/test_online_manifest.py` 70 項通過；`pytest -q tests/test_sft_calib_browser.py`（兩個頁面，無頭 Chromium）9 項通過，445 秒。
測試不檢查說明頁的字；新句子在兩份 `experiment.js` 各出現 2 次、舊句子 0 次（`grep -c`）。沒有人實際看過這一版的畫面，也沒有跑完整長度的一場（題目流程沒有變）。

**第 5 版（12-17）頁面自己擬合**：每一段校準題做完，頁面用編成 WebAssembly 的實驗室模型算出 L / H（見下面「場中的擬合」）。
`online/fit_sft_calib.py`（PyMC，離線）仍然可以對同一批資料再算一次，當作核對。

標記：**【碼】** 程式碼字面寫的；**【量】** 在開發容器裡實際跑出來的；**【推論】** 沒有直接量。

## 一場是什麼

| | 顏色 | 聲音 |
|---|---|---|
| 練習（有回饋） | 30 題 | 30 題 |
| 校準（沒有回饋） | 72 題 = 六個層級 × 8 題 + 16 題相符 + 8 題填充 | 同左 |

校準共 204 題，前面加三題是非題與 6 題耳機檢查；每一段校準題之後是一次擬合（畫面顯示「Calculating…」，約 1–2 秒）。【碼】`online/make_sft_calib_stimuli.py:284`（`dim_plan`）。

一題的流程和實驗室相同【碼】（`experiment.js:460` `pushTrial`；實驗室是 `SFT_WM_nochange_EN.py:124` `study`、`:139` `probe_trial`）：

```
+ 0.3 秒 → 左邊色塊 1 秒 → 右邊色塊 1 秒 → 第一個音 1 秒 → 第二個音 1 秒
+ 0.3 秒 → 中間出現一個顏色，同時播一個音，1 秒；從這一刻起 3 秒內按 Y（兩個都出現過）或 N（至少一個不一樣）
```

探測一定顯示滿 1 秒，即使更早按鍵；之後按了鍵就結束，沒按就等到 3 秒（`experiment.js:118` 自己寫的 `SftProbePlugin`，因為 jsPsych 內建的聲音元件做不到這個規則）。

**一場多久**【量 + 推論】：無頭瀏覽器裡、每題 0.3 秒就按鍵時，相鄰兩題間隔 6.4 秒（練習，含 0.8 秒回饋）。
照真人的反應時間（約 1–1.3 秒）估，204 題約 20–22 分鐘（練習 60 題 × 約 6.6 秒 + 校準 144 題 × 約 5.9 秒），加耳機檢查、說明、載入，**大約 24–27 分鐘**。沒有真人做過。

**題目表第 2 版（2026-12-08，`DECISIONS.md` 第 35 條）**：第 1 版有 4 題聲音題的干擾音是另一個學過的子音，答案卻記成「不同」；第 2 版改掉這 4 題的探測音（其餘 200 題不變），
實驗室程式同一處也改了。資料裡有 `version` 欄；轉檔時聲音檔名與題目表不符會被拒絕。
**顏色段裡聲音不會變**：顏色段（前 102 題）每一題學的都是同一對聲音，探測音一定是其中之一，只有顏色會變；聲音段（後 102 題）反過來。只試做前面幾題的人只會遇到顏色段。
想直接聽聲音段：連結加 `maxtrials=5`，前 10 題是顏色，之後就是聲音。

## 場中的擬合（第 5 版，2026-12-17）

實驗室在每一段校準題之後當場擬合（`SFT_WM_nochange_EN.py:349-361`，`adaptive_vawm_EN.py:345` `fit_points`），得到 L（50% 點）與 H（高原）。
線上從第 5 版起做同一件事【碼】`experiment.js:488` `runFit`、`:508` `pushFit`：

- **用哪些題**：和實驗室同一個篩選（`SFT_WM_nochange_EN.py:349-350`）：另一個維度是學過的、不是相符題、有作答、反應時間在 0.15–3 秒之間。
- **用什麼算**：`js/sft_fit.js` + `js/sft_fit_wasm.js`（實驗室的模型用 Rust 寫、編成 WebAssembly，取樣器是實驗室 `nutpie` 底層的函式庫；
  原始碼與和 PyMC 的比對在 `../sft_fit_wasm/README.md`）。設定是實驗室的 `FIT_KW`（暖身 1000、取樣 1000、4 條鏈、target_accept 0.95），
  由產生器從實驗室檔頭讀出來寫進題目表（`make_sft_calib_stimuli.py:372`）。亂數種子固定 42（`fit_lnrm_v2` 的預設值），所有人相同。
- **記下什麼**：每個維度一列 `task = sft_fit`：`high`、`low`、`in_range`、`n_used`、`false_alarm`、`warnings`、`extra`（含 `rhat_max`、`divergences`）、`source`、`fit_ms`。
  轉檔寫成 `data/<編號>_simple_calib_browser.json`，格式同實驗室的 `_simple_calib.json`。
- **算不了的時候**：可用的題少於 6 題、全部答對或全部答錯、或模組載不進來，那個維度記實驗室的暫定值（顏色 ΔE 30 / 6，聲音 d′ 4.3 / 1.0），
  `source` 寫 `provisional: 原因`（`experiment.js:497`）。**算得了但結果不好（有警告、超出範圍）時，照實驗室的做法：記下夾過的值與警告，繼續。**
  這一條要不要改（例如請受試者重做、或直接結束）是研究者的決定，目前沒有改。
- 頁面一開始就先把模組載入並核對檢查碼（`experiment.js:188`），瀏覽器跑不了的話在開始前就知道，不會做到一半才發現。

**怎麼看「模型找到了」**：`in_range` 是 1、`warnings` 是 `[]`、`low` < `high`。

## 第 6 版：全螢幕、禁止縮放、每題上傳、Prolific（2026-12-17，`DECISIONS.md` 第 43 條）

研究者指定「線上 SFT 也加全螢幕、禁止縮放、每題上傳」與「加上整合到 Prolific」。做法和線上 GRT 校準頁（`online/grt_calib/`）相同，兩個 SFT 專案都有（同一份程式）。

### 場次的順序

歡迎頁 → **全螢幕頁** → 三個是非題 → 耳機檢查 → 第 1 段 … →（Pavlovia 上）「Saving」→ 結束頁 →（從 Prolific 來的人）導回 Prolific。

### 全螢幕【碼】`experiment.js:399`（進入）、`:285`（檢查）

- 瀏覽器只允許在按鍵或點擊時進全螢幕，受試者也隨時可以按 Esc 離開，所以：歡迎頁之後有一頁請受試者先按 Ctrl+0（把縮放設回 100%）再點「Go to full screen」；
  之後只要離開全螢幕，畫面就被一張蓋板蓋住，上面有同一個按鈕，點了回到全螢幕才繼續。
- 瀏覽器不支援全螢幕 → 說明後結束，一題都不做。

### 縮放【碼】`experiment.js:266`（怎麼看）、`:310` 起（擋快捷鍵）

- 網頁**關不掉**瀏覽器的縮放。能做的兩件事：擋掉可以擋的快捷鍵（Ctrl／Cmd 加 `+` `-`、Ctrl 加滾輪、觸控板捏合；Ctrl+0 不擋），以及**看**：
  捏合縮放要是 1；`devicePixelRatio` 與全螢幕時的視窗大小要和進全螢幕那一刻相同；Chrome／Edge／Safari 另外看視窗外框與內框的比例要是 100%（容許 ±2%，題目表的 `display.zoom_tolerance`）。
- Firefox 不讓網頁知道目前的縮放倍率，只看得到「開始之後有沒有變」，所以開始前請受試者先按 Ctrl+0。**一開始就縮放著進來的 Firefox 使用者偵測不到。**
- 看到縮放 → 同一張蓋板，請受試者按 Ctrl+0；縮放回來就自動繼續。

### 被打斷的那一題作廢【碼】`experiment.js:320`（記在哪一題）、`:321`（下一題等蓋板消失）、`:490`（擬合不用）

- 蓋板出現時按鍵到不了作業。當時正在進行的那一題會在蓋板底下照原本的時間跑完，記進資料，`void` 欄寫 `fullscreen` 或 `zoom`。
  **作廢的校準題不進擬合**（頁面的擬合與離線的 `online/fit_sft_calib.py:64` 都跳過），每個維度作廢幾題記在擬合那一列的 `n_void`。練習題作廢時回饋顯示「Interrupted: this trial does not count」。
- 下一題要等蓋板消失才開始（每一題、第 3 段的每一個探測開頭各有一個等待點）。
- 題目表是固定的，作廢的題**不會補做**。作廢多了，可用的題少於 6 題時擬合算不了，那個維度退回暫定值（見「場中的擬合」）。
- 每個探測的列多了：`void`、`fs_exits`、`zoom_events`（整場累計）、`zoom_seen`、`fullscreen`、`device_pixel_ratio`、`viewport_w`、`viewport_h`；整場另有 `fs_gate_ms`、`fs_gate_clicks`、`dpr_start`、`screen_w`、`screen_h`。

### 每題上傳【碼】`experiment.js:337`（條件）、`:342`（上傳）、`:357`（何時）、`:609`–`:611`（結束）

- 第 5 版以前整場做完才送一次資料，中途關掉頁面的人什麼都沒留下。現在每答完一個探測（以及每次擬合之後）就把到目前為止的資料送到 Pavlovia，
  **永遠用同一個檔名** `<專案>_<頁面編號>_SESSION_<開始時間>_trials.csv`，每次蓋掉上一次的。整場結束時 Pavlovia 的外掛照舊送出完整的檔。
- **每題上傳的檔只放有 `task` 的列**（全螢幕頁、是非題、耳機檢查、探測、擬合）：jsPsych 把每個凝視點、每個學習畫面也記成一列，全部都送的話每次上傳是六倍大（`experiment.js:348`）。完整檔裡什麼都有。
- 條件和 Pavlovia 外掛自己的一樣：專案是 RUNNING、不是試跑（pilot）。PILOTING 或本機開啟時不逐題上傳。
- 一次只送一個；送的時候又有新的一題答完，就在送完後再送一次最新的。上傳失敗只計數，下一題連同之前的一起重送，不會中斷場次。每列的 `save_ok`、`save_fail`、`save_last_ms`、`save_last_rows`、`save_last_error` 記的是**這一題之前**的上傳情況。
- 完整檔的檔名從這一版起帶頁面編號（`<專案>_P年月日_時分秒_SESSION_…csv`，原本是 `…_PARTICIPANT_SESSION_…`），和每題上傳的檔對得起來。
- 轉檔對兩種檔都能用；只有 `_trials.csv` 的場次就是沒做完的，轉出來的是離開前的每一題。

**還沒驗證（和 GRT 第 4 版同一件事）**：Pavlovia 的伺服器怎麼處理「同一個檔名重複上傳」（蓋掉、還是各存一份）、一場扣幾個額度。收資料前請用 RUNNING 狀態跑一場 `?maxtrials=2` 看後台。

### Prolific【碼】`experiment.js:74`（讀參數）、`:372`（導回）、`:377`（中途結束）

連結帶 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID` 時記下這三個值，做完且資料存好之後導回 Prolific 並帶完成碼；中途結束的人請他回 Prolific 退回這次參加，不給完成碼。
完成碼放在產生器（`make_sft_calib_stimuli.py:116`），**目前是空的**，所以現在做完只會顯示「Prolific ID 已記錄」。設定步驟、連結怎麼寫、怎麼核對，見 `../PROLIFIC.md`。

## 和實驗室版一樣的

【碼】層級（`adaptive_vawm_EN.LEVELS_COLOUR` / `LEVELS_AUDIO`）、相符題的比例、填充題、另一個維度用的暫定 H / L、
一題怎麼由層級產生（`make_sft_calib_stimuli.py:157` `calib_trial` 逐行對照 `SFT_WM_nochange_EN.py:248` `run_calib_trial`，用同一批函式）、
整場的 SNR（讀 `SND_SNR_DB`，2026-12-09 起 0 dB，之前 +3 dB；題目表第 4 版）、噪音種子（`sft_noise.seed_for(phase, dim, 題號, 位置)`，探測和學過的音用不同的噪音）。
實驗室程式一載入就會開視窗，不能 import，所以它檔頭的常數是**從檔案讀出來的**（`make_sft_calib_stimuli.py:122` `lab_constants`），不是抄一份。

## 和實驗室版不一樣的

1. **題數**（研究者 12-06 指定：一場約 25 分鐘，練習 30 題就夠，校準才需要題數）。【碼】`make_sft_calib_stimuli.py:73-74`。

   | 每個維度 | 線上 | 實驗室 |
   |---|---|---|
   | 練習 | 30 | 10 |
   | 每個層級的「不同」題 | 8（共 48） | 5（共 30） |
   | 相符題 | 16 | 10 |
   | 填充題 | 8 | 8 |
   | 校準合計 | 72 | 48 |

   每個層級 8 題的資料可以再抽成每層 5 題，回頭問「實驗室那個題數在同一個人身上會算出什麼」。
   練習比實驗室多，可能讓校準出來的層級比較低（比較會分了）。線上和實驗室的數值在比對過之前不要當成同一個東西。
2. **所有人用同一份題目。**【碼】`PLAN_SEED`。實驗室每個人各自抽目標顏色和子音；線上的聲音要事先混好，所以大家看到的是同一組目標，
   只有校準題的順序每人不同（`experiment.js:202`，`order_seed` 記在資料裡）。十個人都在同一組目標上做，校準失敗時分不出是人還是這組目標的問題。
3. **顏色沒有校正。** 瀏覽器在不明的螢幕上顯示不出 hex 色碼代表的 Lab 值。線上得到的顏色**數值**不是實驗室的；能回答的是「模型找不找得到」。
4. **反應時間比實驗室粗。**【推論】鍵盤時間用瀏覽器的 `performance.now()`，聲音用 `Audio.play()` 啟動，兩者之間有幾毫秒到幾十毫秒不固定的延遲；
   實驗室用的是 PsychToolbox。校準模型同時用正確率和反應時間，這個差別會不會影響結果沒有量過。
   **音量也沒有校正**：實驗室 12-08 定為 65 dB（`DECISIONS.md` 第 34 條，用分貝計設）；線上受試者的音量和耳機不在我們手上，頁面只請他們設到舒適後不要動。
5. **版面用像素**：色塊 100 px，位置 −200 / 0 / +200 px（`index.html` 的 `.stage`、`.patch`；實驗室 `SFT_WM_nochange_EN.py:96-98` 也是像素，不是視角）。
6. **不顯示「超出範圍」的提示。** 第 5 版起場中會擬合（見上），結果只記在資料裡，不給受試者看。
7. **不帶受試者編號**：頁面自己產生 `P年月日_時分秒`，轉檔時用 `--id` 給編號。
8. **三個是非題**（前兩題研究者 12-07 指定，第三題 12-17）：歡迎頁之後、耳機檢查之前問「Is English your first language?」、
   「Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?」與「請關掉夜光／藍光濾鏡，都關了嗎？」，按 Y / N（`experiment.js:428-436`）。
   任何一題答 N，頁面說明原因後結束，一題都不做、不送資料。
   答案記在每一列的 `native_english`、`wired_headphones`、`night_light_off`（1 = 是）；自我報告，頁面無法查證。歡迎頁也寫明前兩個條件。
   要有線耳機的理由：無線耳機的聲音會晚一段頁面量不到的時間，而這一段的模型用到反應時間。
9. **夜光與螢幕狀態**（12-17，`DECISIONS.md` 第 42 條）：夜光濾鏡（Windows 的 Night light、Mac 的 Night Shift 與 True Tone、f.lux 等）是作業系統在網頁畫好之後才套上的，
   **網頁偵測不到**，所以只能請受試者關掉並回答。頁面另外記下它看得到的東西，不因此擋人（`experiment.js:227-234`）：當地時間 `local_hour`（這類濾鏡多半日落後自動開）、
   `forced_colors`、`inverted_colors`、`prefers_dark`、`color_gamut`，以及頁面設的一個顏色讀回來有沒有被改（`style_changed`，會改寫頁面顏色的擴充功能會讓它變 1）。

**作答時間沒有改**：和實驗室一樣，探測刺激一出現就開始收按鍵，3 秒內有效（`RT_MAX`，`SFT_WM_nochange_EN.py` 檔頭）。GRT 線上版 12-07 改成 2 秒，SFT 沒有跟著改，
因為 3 秒是實驗室擬合時用的篩選範圍；要改要連實驗室一起改。

## 檔案

```
online/sft_calib/                  ← 要上傳到 Pavlovia（LoraC/sft_calib）的是這個資料夾裡的 17 個檔
   index.html  experiment.js       兩個專案共用的網頁程式的原始檔（只改這裡，產生器複製到 sft_main/）
   conditions.json                 題目表：校準 204 題、擬合的設定；沒有 dfp（主作業）
   js/            jsPsych 7.3.4 與三個元件（和 calib_pilot 的相同）、sft_fit.js 與 sft_fit_wasm.js（擬合；由產生器從 ../sft_fit_wasm/ 寫入，不要手改）
   bundles/       stim_hp.json（耳機檢查）、stim_p1.json–stim_p6.json（校準的 612 個音節），共約 26 MB
   MANIFEST.sha256   17 個檔的雜湊值
   stim/          中間產物（wav），不進版控、不上傳
online/sft_main/                   ← 另一個專案（LoraC/sft_main），見 ../sft_main/README.md
online/make_sft_calib_stimuli.py   一次產生兩個資料夾的 stim/、conditions.json、網頁程式
online/pack_stimuli.py <資料夾>    stim/ → bundles/
online/sft_calib_browser_test.js   無頭瀏覽器把整場跑一遍（--dir=sft_main 跑另一個專案）
online/sft_calib_robot.py          實驗室的模擬受試者對每一題的答案（給上面那支用）
online/pavlovia_to_sft_calib_csv.py   兩個專案的資料檔 → data/<編號>_simple_calib_trials.csv、_simple_calib_browser.json（sft_main 另有 _simple_main_online.csv）
online/fit_sft_calib.py            離線擬合（PyMC）→ data/<編號>_simple_calib.json（實驗室的格式），和頁面算的對照
tests/test_sft_calib_online.py     題目表、兩個專案的一致性、轉檔
tests/test_sft_calib_browser.py    無頭瀏覽器裡跑兩個專案的短場次
```

## 重新產生

```bash
python online/make_sft_calib_stimuli.py                                   # 兩個資料夾一起產生
python online/pack_stimuli.py sft_calib
python online/pack_stimuli.py sft_main
python online/check_pavlovia_deploy.py --pilot sft_calib --write-manifest
python online/check_pavlovia_deploy.py --pilot sft_main --write-manifest
```

改了 `SFT_WM_nochange_EN.py` 的 `SND_SNR_DB`、`PROV_*`、`FIT_KW`，`adaptive_vawm_EN.py` 的層級，`experiment.js` / `index.html`，
或重編了擬合模組（`python online/build_wasm.py`）之後，都要重跑這五行，再把兩個資料夾各自推上去。

## 放上 Pavlovia（檔案已上線，狀態與存檔未確認）

**12-17（第 6 版：全螢幕、縮放、每題上傳、Prolific）**：已推上 `LoraC/sft_calib`，逐檔比對 `17 of 17 files identical.`。

**12-23（第 7 版：指導語又快又準）**：已推上 `LoraC/sft_calib`，逐檔比對 `17 of 17 files identical.`。
Prolific 的完成碼還是空的（要研究者建了 Prolific 研究才有）；放進去之後要重新產生並再推一次。沒有人在 Pavlovia 上開過這一版。

**12-17（第 5 版，只有校準）**：已推上 `LoraC/sft_calib`，`python online/check_pavlovia_deploy.py LoraC sft_calib --pilot sft_calib` 得到 `17 of 17 files identical.`。
原本在這個專案裡的第 3 段搬到新專案 `LoraC/sft_main`。沒有人在 Pavlovia 上開過這一版；狀態（PILOTING / RUNNING）與存檔仍未確認。

以下是 12-07 至 12-09 的紀錄（當時這個專案還含第 3 段，檔案數是當時的）。

12-07：GitLab 專案 `LoraC/sft_calib` 用 git 推檔的方式建立（15 個檔，分支 `master`）。
12-08：`https://run.pavlovia.org/LoraC/sft_calib/` 有東西了，`check_pavlovia_deploy.py` 逐檔比對 `15 of 15 files identical.`（12-09 加第 3 段後是 16 個檔）。
**還沒確認的**：狀態是 PILOTING 還是 RUNNING（研究者 12-08 修好後回報已更新；從開發容器看不到後台）、能不能存檔；沒有人在 Pavlovia 上開過這一頁。

**12-08 的錯誤與修法**（之後用推檔建專案都可能遇到）：研究者在 Pavlovia 後台操作時出現

```
[500] unable to pull the project from the GitLab repository ... error: The following untracked working tree files
would be overwritten by merge: bundles/stim_hp.json ... index.html ... Please move or remove them before you merge.
```

意思是 Pavlovia 的伺服器上已經有這 15 個檔，但不是它的 git 追蹤的，所以它 `git pull` 不下來；這時頁面看得到，但之後推上去的更新它都收不到。
為什麼伺服器上會先有一份沒追蹤的檔，不知道〔推論：和專案不是從 Pavlovia 後台建立的有關〕。修法是連推三次（先在本機用假的 repo 重現並試過）：

1. 把 15 個檔從 repo 拿掉，只留一個列出這些路徑的 `.gitignore` 和一個記號檔 → 伺服器 pull 成功（20 秒內記號檔出現在執行網址上；這一步之後頁面暫時是 404）。
2. 把 15 個檔原樣加回來（`git add -f`）→ 伺服器 pull 成功，`15 of 15 files identical.`。
3. 拿掉 `.gitignore` 和記號檔 → 伺服器跟著拿掉，15 個檔仍然相同。

三步都在 20 秒內生效，所以現在伺服器會跟著每一次推送更新。

每次推送更新之後跑 `python online/check_pavlovia_deploy.py LoraC sft_calib --pilot sft_calib`，要看到 `17 of 17 files identical.`。
給受試者的連結不帶任何參數（從 Prolific 來的連結帶它的三個參數，見 `../PROLIFIC.md`）。測試用參數：`?skipcheck=1`、`?maxtrials=4`、`?order_seed=數字`、`?speed=8`（凝視點、學習項目、回饋縮短成 1/8；探測與作答時間不變）。

## 資料回來之後

```bash
cp <下載的檔>.csv data/
python online/pavlovia_to_sft_calib_csv.py data/<下載的檔>.csv --id <編號>   # 寫 data/<編號>_simple_calib_trials.csv 與 _simple_calib_browser.json（頁面算的 L / H），印出各層級答對數與誤報
python online/fit_sft_calib.py --id <編號>                                  # 實驗室的擬合（需要 PyMC 和旁邊的 adaptiveSFT），寫 data/<編號>_simple_calib.json，和頁面算的對照
python push_data.py
```

`fit_sft_calib.py` 用的試次篩選和擬合就是實驗室場次裡那一段（`SFT_WM_nochange_EN.py:349-361`）：另一個維度是目標、不是相符題、有作答、反應時間在 0.15–3 秒之間；`fit_points` 與 `FIT_KW` 相同。

**怎麼判斷「模型找到了」**：`_simple_calib_browser.json`（頁面算的）或 `_simple_calib.json`（離線算的）裡每個維度的 `in_range` 是 `true`、`warnings` 是空的、`low` < `high`。
`in_range: false` 或出現「no 50 % point」「no plateau」的警告，就是這個人在這組層級上校準不出來。

## 驗證

【量】第 6 版（2026-12-17，開發容器，無頭 Chromium；Prolific 與 Pavlovia 的伺服器都是替身）：

- 整套測試 181 項通過（`tests/test_sft_calib_online.py` 18 項、`tests/test_sft_calib_browser.py` 9 項）。瀏覽器測試跑了：全螢幕頁排在是非題之前；
  離開全螢幕／縮放的那一題作廢且不進擬合；學習階段被打斷時整組 16 題作廢；每題上傳同一個檔名、被拒絕的由下一次補上；試跑（pilot）不逐題上傳；
  題目表有完成碼時導回 Prolific、沒有時不導；Prolific 受試者答 N 時顯示「return your submission」。
- **這個專案（只有校準）沒有另外跑完整一場**；完整一場跑的是 `sft_main`：

- **`sft_main` 完整一場，第 6 版**（模擬受試者，原速；用 Pavlovia 真的外掛對一個假的伺服器、連結帶假的 Prolific 參數、題目表臨時給一個測試用的完成碼；
    第 40、230 題離開全螢幕，第 100 題縮放，主作業第 3 組的學習階段離開全螢幕，第 50、51 次上傳故意被伺服器拒絕）：
    - 284 個探測，24.7 分鐘，沒有頁面錯誤，每一題結束時都回到了全螢幕。
    - **作廢 19 題**：校準 2 題（全螢幕 1、縮放 1）、主作業 17 題（學習階段被打斷的那一組 16 題 + 單獨 1 題）。顏色的擬合記 `n_void` = 2。
    - **每題上傳 286 次**（284 個探測 + 2 次擬合），全部同一個檔名；被拒絕的 2 次由下一次補上。單次從 8 kB 長到 285 kB，整場合計 37.6 MB；最後外掛送出完整檔 1.62 MB。
      最後一次每題上傳的檔和完整檔各自轉檔，校準 144 題與主作業 80 題的內容逐欄相同。
    - 外掛關閉場次之後，頁面導到 `https://app.prolific.com/submissions/complete?cc=<測試碼>`，瀏覽器沒有問「要離開嗎」；三個 Prolific 參數記在每一列。
    - 頁面算的 L / H：顏色 9.95 / 18.66、聲音 1.32 / 3.51；離線 PyMC 對同一批資料 9.96 / 18.04、1.32 / 3.55。
  - **頁面的 H 有取樣本身的隨機誤差，這一場剛好偏大**：同一批按鍵跑了三場（每場記到的反應時間差幾毫秒，最多 22 毫秒），頁面的顏色 H 是 18.10、18.20、18.66，L 是 9.89、9.97、9.95。
    把每一場的資料用 8 個不同的亂數種子重算：H 的標準差 0.14–0.34 ΔE（這一場 8 個種子的平均是 18.15），L 的標準差 0.02–0.03。
    也就是：L（50% 點）很穩；**H（高原）在同一批資料上會有約 ±0.3 ΔE 的隨機變動**，比主作業顏色表的一格（0.5 ΔE）小。實驗室的 PyMC 擬合也是只跑一個種子，原理上有同樣的變動，沒有另外量。
    要縮小它可以把取樣數加倍（多約 2 秒），但那會和實驗室的設定不同，沒有改。
  
  ![完整一場：哪些題算數、資料什麼時候送出](session_v6.png)
  
  圖：上半是一場的 284 個探測，藍色算數、橘色與紫色是作廢的；下半是每一次上傳的大小（對數刻度），叉號是故意被拒絕的兩次，綠色方塊是最後的完整檔。


【量】第 5 版與分成兩個專案之後（2026-12-17，開發容器，無頭 Chromium）：

- `tests/test_sft_calib_online.py` 16 項（題目表、兩個專案共用的檔案逐位相同、`sft_calib` 沒有主作業的聲音、層級 → 刺激的規則與實驗室一致、轉檔）；
  `tests/test_sft_calib_browser.py` 4 項；整套測試 173 項通過。
- **這個專案的短場次**（每段 14 題練習 + 14 題校準，學習階段加速）：兩次擬合都在頁面上跑完，之後直接結束，沒有第 3 段；
  轉檔只寫出校準檔與 `_simple_calib_browser.json`。同一個連結在 `sft_main` 跑出來的校準題、作答、兩次擬合用到的題數都相同。
- **頁面的擬合 = 模組在 node 裡的結果**：把頁面選到的題原樣交給 node 裡的同一個模組，L、H、`in_range`、警告、後驗摘要逐位相同。
- 擬合算不了的短場次（每段 1 題）：資料寫 `provisional: too few usable trials`，L / H 是暫定值。
- **這個專案本身沒有跑完整一場**；完整一場跑的是 `sft_main`（校準部分是同一份程式、同一份題目）：

  - **`sft_main` 完整一場**（實驗室的模擬受試者 `online/sft_calib_robot.py`，原速，含耳機檢查）：284 個探測（校準 204 + 主作業 80），24.7 分鐘，沒有頁面錯誤；
    校準在第 22.2 分鐘結束，主作業 5 組約 2.4 分鐘。17 題沒有作答（模擬受試者超過 3 秒的答案）。兩次擬合在頁面上各花 2.3 與 2.4 秒（同一台機器同時還在跑別的工作）。
    轉檔後用實驗室的 PyMC 擬合對同一批資料再算一次：

    | | 頁面算的（WebAssembly） | 離線 PyMC |
    |---|---|---|
    | 顏色 L / H（ΔE） | 9.89 / 18.10，in_range ✓，沒有警告，rhat 1.010，發散 0 | 9.93 / 18.04，in_range ✓ |
    | 聲音 L / H（d′） | 1.32 / 3.59，in_range ✓，沒有警告，rhat 1.009，發散 0 | 1.32 / 3.60，in_range ✓ |

    主作業 80 列用的層級就是上面頁面算的（ΔE 18.1 / 9.89，d′ 3.59 / 1.32），每一列的刺激經轉檔重算相符。
  - **同一批按鍵再跑一場**（分專案之前的頁面，題目與答案相同）：顏色 9.97 / 18.20，聲音 1.32 / 3.50。兩場的按鍵時間相同，但頁面記到的反應時間每題差幾毫秒，
    擬合結果因此差約 0.1 ΔE、0.09 d′。這是「同一個人重做一次按得一模一樣」時結果會動的幅度的下限。（第 6 版的第三場顯示 H 的變動比這大，見上面第 6 版的驗證。）
  - 以上是模擬的觀察者，只說明流程是通的、頁面算的和實驗室的算法一致，不代表真人校準得出來。

**還沒做的（第 5 版）**：真人；Firefox、Safari；受試者機器上擬合要多久；Pavlovia 上的執行與存檔。


【量】在開發容器裡（2026-12-06，第 1 版；以下各項的檔案數與測試數是當時的）：

- `tests/test_sft_calib_online.py` 5 項：題目結構與實驗室常數相符、種子等於實驗室的 `seed_for`、同一題三個音的噪音都不同、15 個上傳檔與清單相符、轉檔寫出實驗室的欄位。
- 無頭瀏覽器跑短場次（每段 4 題）：耳機檢查、兩個維度的練習與校準、結束畫面都走完，沒有頁面錯誤；資料每題有 `key`、`rt`、`correct`。
- `fit_sft_calib.py` 用一場實驗室資料驗證（EN01，11-24）：選到的題數（29 / 30）和誤報率與當場的檔相同；顏色算出 L 18.6、H 41.5，
  和 `review/pilot_2026-11-24_EN01_s002.md` 用同一個模型重算的 L 18.7、H 41.7 相符。
- 612 個音節檔長度 0.81–0.93 秒（都短於 1 秒的呈現時間）。
- 加了兩個是非題之後（12-07）：短場次（每段 3 題）從頭走到尾，沒有頁面錯誤，每列都記到 `native_english = 1`、`wired_headphones = 1`；任何一題答 N，頁面顯示原因並結束，做了 0 題。
  下面那場完整的模擬是加這兩題之前跑的，試次的程式沒有動。

- **完整一場，從頁面到擬合**：實驗室的模擬受試者（`online/sft_calib_robot.py`，和 `SFT_WM_nochange_EN.py --robot` 同一個觀察者）在無頭瀏覽器裡做完 204 題，
  22.1 分鐘，沒有頁面錯誤。190 個在時限內的按鍵全部被記到，記錄的反應時間比按下的時間晚 4–36 毫秒（中位數 16）；14 個超過 3 秒的答案如預期沒有被記。
  每題的節奏：練習 6.7–7.1 秒、校準 6.1–6.2 秒。轉檔後用完整設定擬合：

  | | 經過瀏覽器 | 同一批答案直接擬合 |
  |---|---|---|
  | 顏色 L / H | 9.93 / 17.98，in_range ✓，沒有警告 | 9.90 / 18.25，in_range ✓ |
  | 聲音 L / H | 1.32 / 3.80，in_range ✓，沒有警告 | 1.33 / 3.81，in_range ✓ |

  兩邊的差別在取樣雜訊之內：頁面沒有改變擬合的結果。這是模擬的觀察者，只說明流程是通的，不代表真人也校準得出來。

**還沒做的**：真人；真的 Pavlovia（存檔、credit）；不同瀏覽器和作業系統；聲音啟動的延遲有多大（上面量到的 4–36 毫秒是按鍵記錄的延遲，不是聲音的）。
