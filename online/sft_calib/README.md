# 線上版 SFT 校準階段（jsPsych 7，Pavlovia）

`SFT_WM_nochange_EN.py` 的**校準階段**（顏色校準、聲音校準），之後接一小段**主實驗的作業**（第 3 段，2026-12-09 加，見下面「第 3 段」）。
目的（`DECISIONS.md` 第 31 條）：找大約十位受試者只做這一段，看校準模型能不能替每個人找到落在測試範圍內的 L 與 H。
模型擬合不在瀏覽器裡做；頁面只收反應，回來用實驗室同一個擬合離線算。
（12-17：這個擬合已經有可以在瀏覽器裡跑的 WebAssembly 版，和實驗室的 PyMC 結果比對過，見 `../sft_fit_wasm/README.md`；**這一頁還沒有用它**，第 3 段仍是暫定的 H / L。）

標記：**【碼】** 程式碼字面寫的；**【量】** 在開發容器裡實際跑出來的；**【推論】** 沒有直接量。

## 一場是什麼

| | 顏色 | 聲音 |
|---|---|---|
| 練習（有回饋） | 30 題 | 30 題 |
| 校準（沒有回饋） | 72 題 = 六個層級 × 8 題 + 16 題相符 + 8 題填充 | 同左 |

校準共 204 題，前面加 6 題耳機檢查，後面接第 3 段（5 組 × 16 個探測 = 80 個探測）。【碼】`online/make_sft_calib_stimuli.py:212`（`dim_plan`）。

一題的流程和實驗室相同【碼】（`experiment.js:191`；實驗室是 `SFT_WM_nochange_EN.py:124` `study`、`:139` `probe_trial`）：

```
+ 0.3 秒 → 左邊色塊 1 秒 → 右邊色塊 1 秒 → 第一個音 1 秒 → 第二個音 1 秒
+ 0.3 秒 → 中間出現一個顏色，同時播一個音，1 秒；從這一刻起 3 秒內按 Y（兩個都出現過）或 N（至少一個不一樣）
```

探測一定顯示滿 1 秒，即使更早按鍵；之後按了鍵就結束，沒按就等到 3 秒（`experiment.js:70` 自己寫的 `SftProbePlugin`，因為 jsPsych 內建的聲音元件做不到這個規則）。

**一場多久**【量 + 推論】：無頭瀏覽器裡、每題 0.3 秒就按鍵時，相鄰兩題間隔 6.4 秒（練習，含 0.8 秒回饋）。
照真人的反應時間（約 1–1.3 秒）估，204 題約 20–22 分鐘（練習 60 題 × 約 6.6 秒 + 校準 144 題 × 約 5.9 秒），加耳機檢查、說明、載入，**大約 24–27 分鐘**。沒有真人做過。

**題目表第 2 版（2026-12-08，`DECISIONS.md` 第 35 條）**：第 1 版有 4 題聲音題的干擾音是另一個學過的子音，答案卻記成「不同」；第 2 版改掉這 4 題的探測音（其餘 200 題不變），
實驗室程式同一處也改了。資料裡有 `version` 欄；轉檔時聲音檔名與題目表不符會被拒絕。
**顏色段裡聲音不會變**：顏色段（前 102 題）每一題學的都是同一對聲音，探測音一定是其中之一，只有顏色會變；聲音段（後 102 題）反過來。只試做前面幾題的人只會遇到顏色段。
想直接聽聲音段：連結加 `maxtrials=5`，前 10 題是顏色，之後就是聲音。

## 第 3 段：九種配對（DFP，研究者 12-08 指定「線上的測試階段也要有九種情境」）

校準的兩段各只變一個維度。第 3 段是實驗室主實驗的作業（`SFT_WM_nochange_EN.py:409` `set_probes`、`:420` `run_sets`）：
一組 = 學一次（兩個顏色、兩個聲音），接著連問 16 題，每題是一個顏色配一個聲音。顏色有三種可能（學過的 A、差很多的 H、差一點的 L），聲音也是，3 × 3 = 9 種配對：

| 探測的顏色 \ 探測的聲音 | 學過的 | 差很多（H） | 差一點（L） |
|---|---|---|---|
| 學過的 | 4 題，答 Y | 2 題 | 2 題 |
| 差很多（H） | 2 題 | 1 題 | 1 題 |
| 差一點（L） | 2 題 | 1 題 | 1 題 |

除了左上角，其餘都答 N。這個比例是實驗室的（Houpt 等 2014 表 3）。【碼】`make_sft_calib_stimuli.py:181` `set_probes`、`:163` `study_set`、`:189` `dfp_plan`；頁面 `experiment.js:232` `pushSet`。

- **幾組**：1 組練習（有回饋）+ 4 組（沒有回饋）。【碼】`make_sft_calib_stimuli.py:67-68`。實驗室是 2 組練習 + 6 × 14 組。
  4 組 = 雙變的四格各 4 題，**只夠看作業長什麼樣、資料對不對，遠不夠算 SIC / MIC**（實驗室每格 84 題）。組數是我定的，改那兩個數字重跑三個指令即可，每多一組約多 30 秒。
- **H 與 L 是多少**：實驗室用每個人自己校準出來的值；那個擬合是離線算的，頁面做不到。線上用實驗室檔頭的**暫定值**，所有人相同：
  顏色 ΔE 30 / 6，聲音 d′ 4.3 / 1.0（`SFT_WM_nochange_EN.py:49-50` 的 `PROV_*`）。所以這一段的難度沒有個人化，結果不能和實驗室的主實驗合併（轉出的檔名帶 `_online`）。
- **順序**：16 題的順序每人洗牌（題目表裡的編號記在 `plan_probe`，它決定聲音檔與噪音種子）。組與組之間不停頓，和實驗室一樣。
- **資料**：每個探測一列（`task = sft_dfp`）。轉檔寫出 `data/<編號>_simple_main_online.csv`，欄位是實驗室 `_simple_main.csv` 的欄位，另加 `col_level`、`snd_level`（A / H / L，探測的顏色與聲音實際是哪一種）。
- **`cond_name` 的字母順序不一致（實驗室原本就這樣）**：`HA`、`LA`、`AH`、`AL` 是「聲音在前、顏色在後」；`LH`、`HL` 卻是「顏色在前、聲音在後」
  （`SFT_WM_nochange_EN.py:396-406` 的 `COND`，承自 `archive/legacy_vawm_nobox/VAWM_nobox.py:1779`、`:1791`）。SIC / MIC 對 `LH`、`HL` 對稱，不受影響；
  但**按字母把雙變格分成「聲音 H / L」「顏色 H / L」的分析會把兩個維度對調**（`analyze/main_task_summary.py:54-55` 就是這樣分的）。線上資料請用 `col_level` / `snd_level`。見 `DECISIONS.md` 第 36 條；分析程式 12-09 已改成不靠字母順序（第 37 條）。
- **時間**：模擬受試者（每題 0.3 秒就按）做完 5 組是 2.3 分鐘；真人約 3 分鐘〔推論〕。整場約 27–30 分鐘。
- 測試參數 `maxsets=N`：第 3 段只做 N 組（0 = 不做）。`maxtrials=N` 不影響第 3 段，所以 `maxtrials=1` 可以很快走到第 3 段。

## 和實驗室版一樣的

【碼】層級（`adaptive_vawm_EN.LEVELS_COLOUR` / `LEVELS_AUDIO`）、相符題的比例、填充題、另一個維度用的暫定 H / L、
一題怎麼由層級產生（`make_sft_calib_stimuli.py:114` `calib_trial` 逐行對照 `SFT_WM_nochange_EN.py:248` `run_calib_trial`，用同一批函式）、
整場的 SNR（讀 `SND_SNR_DB`，2026-12-09 起 0 dB，之前 +3 dB；題目表第 4 版）、噪音種子（`sft_noise.seed_for(phase, dim, 題號, 位置)`，探測和學過的音用不同的噪音）。
實驗室程式一載入就會開視窗，不能 import，所以它檔頭的常數是**從檔案讀出來的**（`make_sft_calib_stimuli.py:79` `lab_constants`），不是抄一份。

## 和實驗室版不一樣的

1. **題數**（研究者 12-06 指定：一場約 25 分鐘，練習 30 題就夠，校準才需要題數）。【碼】`make_sft_calib_stimuli.py:58-59`。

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
   只有校準題的順序每人不同（`experiment.js:123`，`order_seed` 記在資料裡）。十個人都在同一組目標上做，校準失敗時分不出是人還是這組目標的問題。
3. **顏色沒有校正。** 瀏覽器在不明的螢幕上顯示不出 hex 色碼代表的 Lab 值。線上得到的顏色**數值**不是實驗室的；能回答的是「模型找不找得到」。
4. **反應時間比實驗室粗。**【推論】鍵盤時間用瀏覽器的 `performance.now()`，聲音用 `Audio.play()` 啟動，兩者之間有幾毫秒到幾十毫秒不固定的延遲；
   實驗室用的是 PsychToolbox。校準模型同時用正確率和反應時間，這個差別會不會影響結果沒有量過。
   **音量也沒有校正**：實驗室 12-08 定為 65 dB（`DECISIONS.md` 第 34 條，用分貝計設）；線上受試者的音量和耳機不在我們手上，頁面只請他們設到舒適後不要動。
5. **版面用像素**：色塊 100 px，位置 −200 / 0 / +200 px（`index.html` 的 `.stage`、`.patch`；實驗室 `SFT_WM_nochange_EN.py:96-98` 也是像素，不是視角）。
6. **場中不擬合、不顯示「超出範圍」的提示。**
7. **不帶受試者編號**：頁面自己產生 `P年月日_時分秒`，轉檔時用 `--id` 給編號。
8. **兩個是非題**（研究者 12-07 指定）：歡迎頁之後、耳機檢查之前問「Is English your first language?」與
   「Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?」，按 Y / N（`experiment.js:162`）。任何一題答 N，頁面說明原因後結束，一題都不做、不送資料。
   答案記在每一列的 `native_english`、`wired_headphones`（1 = 是）；自我報告，頁面無法查證。歡迎頁也寫明這兩個條件。
   要有線耳機的理由：無線耳機的聲音會晚一段頁面量不到的時間，而這一段的模型用到反應時間。

**作答時間沒有改**：和實驗室一樣，探測刺激一出現就開始收按鍵，3 秒內有效（`RT_MAX`，`SFT_WM_nochange_EN.py` 檔頭）。GRT 線上版 12-07 改成 2 秒，SFT 沒有跟著改，
因為 3 秒是實驗室擬合時用的篩選範圍；要改要連實驗室一起改。

## 檔案

```
online/sft_calib/                  ← 要上傳到 Pavlovia 的就是這個資料夾裡的 16 個檔
   index.html  experiment.js  conditions.json
   js/            jsPsych 7.3.4 與三個元件（和 calib_pilot 的相同）
   bundles/       stim_hp.json（耳機檢查）、stim_p1.json–stim_p6.json（校準的 612 個音節）、stim_d1.json（第 3 段的 90 個音節），共約 29 MB
   MANIFEST.sha256   16 個檔的大小與雜湊值
   stim/          中間產物（wav），不進版控、不上傳
online/make_sft_calib_stimuli.py   產生 stim/ 與 conditions.json
online/pack_stimuli.py sft_calib   stim/ → bundles/
online/sft_calib_browser_test.js   無頭瀏覽器把整場跑一遍
online/sft_calib_robot.py          實驗室的模擬受試者對每一題的答案（給上面那支用）
online/pavlovia_to_sft_calib_csv.py   資料檔 → data/<編號>_simple_calib_trials.csv（實驗室的欄位）
online/fit_sft_calib.py            離線擬合 → data/<編號>_simple_calib.json（實驗室的格式）
tests/test_sft_calib_online.py
```

## 重新產生

```bash
python online/make_sft_calib_stimuli.py
python online/pack_stimuli.py sft_calib
python online/check_pavlovia_deploy.py --pilot sft_calib --write-manifest
```

改了 `SFT_WM_nochange_EN.py` 的 `SND_SNR_DB`、`PROV_*` 或 `adaptive_vawm_EN.py` 的層級之後要重跑這三行，再重新上傳 `conditions.json` 和八個 bundle。

## 放上 Pavlovia（檔案已上線，狀態與存檔未確認）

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

每次推送更新之後跑 `python online/check_pavlovia_deploy.py LoraC sft_calib --pilot sft_calib`，要看到 `16 of 16 files identical.`。
給受試者的連結不帶任何參數。測試用參數：`?skipcheck=1`、`?maxtrials=4`、`?order_seed=數字`。

## 資料回來之後

```bash
cp <下載的檔>.csv data/
python online/pavlovia_to_sft_calib_csv.py data/<下載的檔>.csv --id <編號>   # 寫 data/<編號>_simple_calib_trials.csv，印出各層級答對數與誤報
python online/fit_sft_calib.py --id <編號>                                  # 實驗室的擬合（需要 PyMC 和旁邊的 adaptiveSFT），寫 data/<編號>_simple_calib.json
python push_data.py
```

`fit_sft_calib.py` 用的試次篩選和擬合就是實驗室場次裡那一段（`SFT_WM_nochange_EN.py:349-361`）：另一個維度是目標、不是相符題、有作答、反應時間在 0.15–3 秒之間；`fit_points` 與 `FIT_KW` 相同。

**怎麼判斷「模型找到了」**：`simple_calib.json` 裡每個維度的 `in_range` 是 `true`、`warnings` 是空的、`low` < `high`。
`in_range: false` 或出現「no 50 % point」「no plateau」的警告，就是這個人在這組層級上校準不出來。

## 驗證

【量】在開發容器裡（2026-12-06）：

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
