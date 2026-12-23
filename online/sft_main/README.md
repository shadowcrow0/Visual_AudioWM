# 線上版 SFT：正式的專案（校準 → 擬合 → 主作業）（jsPsych 7，Pavlovia `LoraC/sft_main`）

2026-12-17 從 `online/sft_calib/` 分出來（研究者：「把正式跟只有 adaptive procedure 在 pavlovia 分開實驗專案，在 Gitlab 也是」，`DECISIONS.md` 第 42 條）。

| | `online/sft_calib/` | 這個資料夾 `online/sft_main/` |
|---|---|---|
| Pavlovia / GitLab 專案 | `LoraC/sft_calib` | `LoraC/sft_main` |
| 內容 | 兩段校準 + 擬合，結束 | 同樣的兩段校準 + 擬合，再接主作業，用這個人自己的 L / H |
| 題目表的 `design` | `sft_calib` | `sft_main` |

![兩個專案各自的一場，以及各自資料夾裡有什麼](two_projects.png)

圖：上半是兩個專案各自一場的內容（時間取自 `sft_main` 完整一場的模擬，不含載入聲音）；下半是兩個資料夾要上傳的檔案，斜線表示兩邊逐位相同。

標記：**【碼】** 程式碼字面寫的；**【量】** 在開發容器裡實際跑出來的；**【推論】** 沒有直接量。

**這個資料夾裡的 `experiment.js`、`index.html`、`js/` 是複製品，不要改。** 原始檔在 `../sft_calib/`，
`online/make_sft_calib_stimuli.py:361` 每次產生時複製過來；`tests/test_sft_calib_online.py` 檢查兩邊逐位相同。
這個專案和 `sft_calib` 的差別只在題目表：這裡的 `conditions.json` 多了 `dfp`（主作業），頁面看到有才做第 3 段（`../sft_calib/experiment.js:207`）。

校準的部分（題數、一題的流程、和實驗室的異同、三個是非題、場中的擬合）和 `sft_calib` 完全相同，說明在 `../sft_calib/README.md`，這裡只寫主作業。

## 一場是什麼

```
三個是非題（英語母語、有線耳機、夜光已關）→ 耳機檢查 6 題
第 1 段  顏色校準：練習 30 題（有回饋）+ 校準 72 題 → 擬合，得到顏色的 L / H
第 2 段  聲音校準：練習 30 題（有回饋）+ 校準 72 題 → 擬合，得到聲音的 L / H
第 3 段  主作業：練習 1 組（有回饋）+ 4 組（沒有回饋），每組 16 個探測，用上面得到的 L / H
```

## 第 3 段：主作業，九種配對

實驗室主實驗的作業（`SFT_WM_nochange_EN.py:409` `set_probes`、`:420` `run_sets`）：
一組 = 學一次（兩個顏色、兩個聲音），接著連問 16 題，每題是一個顏色配一個聲音。顏色有三種可能（學過的 A、差很多的 H、差一點的 L），聲音也是，3 × 3 = 9 種配對：

| 探測的顏色 \ 探測的聲音 | 學過的 | 差很多（H） | 差一點（L） |
|---|---|---|---|
| 學過的 | 4 題，答 Y | 2 題 | 2 題 |
| 差很多（H） | 2 題 | 1 題 | 1 題 |
| 差一點（L） | 2 題 | 1 題 | 1 題 |

除了左上角，其餘都答 N。這個比例是實驗室的（Houpt 等 2014 表 3）。
【碼】`make_sft_calib_stimuli.py:252` `set_probes`、`:213` `study_set`、`:260` `dfp_plan`；頁面 `../sft_calib/experiment.js:560` `pushSet`。

### H 與 L 是每個人自己的（第 5 版，12-17）

實驗室用每個人校準出來的 H / L 產生主作業的刺激（`SFT_WM_nochange_EN.py:373` `make_study_set`）。線上的聲音要事先混好、學的項目所有人相同，
所以題目表替每一組帶著「任何 H / L 都選得到」的材料，頁面在第 3 段開始時依這個人的兩次擬合結果選：

| | 題目表裡帶什麼 | 頁面怎麼選 |
|---|---|---|
| 顏色 | 每個學過的顏色一張表：從 6 到 70 ΔE、每 0.5 一格，共 129 個干擾色（`make_sft_calib_stimuli.py:206` `de_grid`、`:213` `study_set`） | 取離這個人的 L（或 H）最近的一格 |
| 聲音 | 每個會出現聲音干擾的探測（每組 8 個），對 14 個可能的干擾子音各混一個檔，用這個探測自己的噪音種子（`:340` 附近的 `q["files"]`） | 實驗室的規則：d′ 離這個人的 L（或 H）最近的那個子音（`adaptive_vawm_EN.py:228` `foil_for`） |

同一條規則寫在三個地方，互相核對：頁面 `../sft_calib/experiment.js:537` `resolveSet`；轉檔 `pavlovia_to_sft_calib_csv.py:60` `resolve_set`（資料的**每一列**都用它重算，
不符就拒絕轉檔）；產生器 `make_sft_calib_stimuli.py:235` `check_resolve` 產生時拿它和實驗室的 `foil_for` 比對一輪。

- 顏色表是 ΔE76（CIELAB 直線距離，`adaptive_vawm_EN.py:164`），和實驗室的 SFT 相同；表上每一格實際的色差（與格值差 0.5 以內）記在 `color1_grid_de`，探測實際的色差記在資料的 `col_de`。
- 擬合算不了的維度用實驗室的暫定值（顏色 30 / 6，聲音 4.3 / 1.0），資料的 `levels_source` 會寫明。
- **擬合算得了但不好（警告、超出範圍）時，目前照實驗室：用夾過的值繼續做主作業。** 要不要改是研究者的決定。

### 其他

- **幾組**：1 組練習（有回饋）+ 4 組（沒有回饋）。【碼】`make_sft_calib_stimuli.py:95-96`。實驗室是 2 組練習 + 6 × 14 組。
  **4 組是 12-09 為了「看作業長什麼樣、資料對不對」定的，遠不夠算 SIC / MIC**（雙變的四格各 4 題；實驗室每格 84 題）。分成兩個專案時沒有改這個數字。
  要改成正式的題數，有兩件事要先定：(1) 每組的聲音約 4.5 MB（122 個檔），現在是開始前一次載完；84 組約 380 MB，要改成邊做邊載；
  (2) 時間：每組約 45 秒〔推論〕，84 組約一小時，加上校準約 25 分鐘。
- **順序**：16 題的順序每人洗牌（題目表裡的編號記在 `plan_probe`，它決定聲音檔與噪音種子）。組與組之間不停頓，和實驗室一樣。
- **資料**：每個探測一列（`task = sft_dfp`）。轉檔寫出 `data/<編號>_simple_main_online.csv`，欄位是實驗室 `_simple_main.csv` 的欄位，
  另加 `col_level`、`snd_level`（A / H / L）、這個人的層級 `dfp_de_h`、`dfp_de_l`、`dfp_dp_h`、`dfp_dp_l`、`levels_source`、探測實際的差距 `col_de`、`snd_dprime`、播的檔 `probe_file`。
  檔名帶 `_online`：顏色沒有校正、組數少，**不能和實驗室的主實驗合併**。
- **`cond_name` 的字母順序不一致（實驗室原本就這樣）**：`HA`、`LA`、`AH`、`AL` 是「聲音在前、顏色在後」；`LH`、`HL` 卻是「顏色在前、聲音在後」
  （`SFT_WM_nochange_EN.py:396-406` 的 `COND`）。分析請用 `col_level` / `snd_level`（`DECISIONS.md` 第 36、37 條）。
- 測試參數：`maxsets=N`（第 3 段只做 N 組，0 = 不做）、`levels=deH,deL,dpH,dpL`（第 3 段用指定的層級，擬合照跑照記）、
  `maxtrials=N`、`skipcheck=1`、`order_seed=數字`、`speed=8`。給受試者的連結不帶任何參數。

## 指導語：又快又準（第 7 版，12-23）

主作業開始前那一頁原本寫 "Answer as accurately as you can; speed is not important."，改成 "Answer as quickly and as accurately as you can."
（【碼】`../sft_calib/experiment.js:603`）；校準說明頁也加了同一句（`:518`）。其他都和第 6 版相同。`DECISIONS.md` 第 45 條。

## 全螢幕、縮放、每題上傳、Prolific（第 6 版）

和 `sft_calib` 完全相同（同一份程式），說明在 `../sft_calib/README.md`「第 6 版」與 `../PROLIFIC.md`。主作業多一條規則【碼】`../sft_calib/experiment.js:564`：

- 全螢幕或縮放在**某個探測進行中**被打斷 → 那一個探測作廢（`void` = `fullscreen` / `zoom`）。
- 在**一組的學習階段**被打斷 → 這一組的 16 個探測全部作廢（`void_study` = 1），因為要記的東西沒有好好看到／聽到。
- 作廢的探測留在 `_simple_main_online.csv` 裡，`void` 欄有值；`analyze/_common.py:86` 讀檔時會略過。作廢的不補做。
- 每答完一個探測就上傳；主作業 80 個探測就是 80 次。

## 檔案

```
online/sft_main/                   ← 要上傳到 Pavlovia（LoraC/sft_main）的是這個資料夾裡的 24 個檔
   index.html  experiment.js  js/  複製自 ../sft_calib/（不要改這裡的）
   conditions.json                 題目表：校準 204 題（和 sft_calib 相同）+ dfp（5 組、顏色表、每個探測的 14 個聲音檔）
   bundles/       stim_hp.json、stim_p1–p6.json（和 sft_calib 的逐位相同）、stim_d1–d7.json（主作業的 610 個音節），共約 48 MB
   MANIFEST.sha256   24 個檔的雜湊值
   stim/          中間產物（wav），不進版控、不上傳
```

產生、打包、轉檔、測試的程式和 `sft_calib` 共用，列在 `../sft_calib/README.md` 的「檔案」與「重新產生」。

## 放上 Pavlovia

**12-17（第 6 版：全螢幕、縮放、每題上傳、Prolific）**：已推到 GitLab 專案 `LoraC/sft_main`（`master`）。執行網址仍是 404，原因同下（等後台設狀態）。

**12-23（第 7 版：指導語又快又準）**：已推到 `LoraC/sft_main`（`master`）。執行網址仍是 404，比對印出 `0 of 24 files identical.`，原因同下。

**12-17**：GitLab 專案 `LoraC/sft_main` 用 git 推檔的方式建立（24 個檔，分支 `master`，`git ls-remote` 看得到）。
**執行網址 `https://run.pavlovia.org/LoraC/sft_main/` 目前是 404**：用推檔建立的專案要等研究者在 Pavlovia 後台把狀態設成 PILOTING 或 RUNNING 才會出現
（`grt_calib` 12-08 也是這樣）。設好之後跑

```bash
python online/check_pavlovia_deploy.py LoraC sft_main --pilot sft_main      # 要看到 24 of 24 files identical.
```

如果後台出現 `[500] unable to pull the project from the GitLab repository ... untracked working tree files would be overwritten`，
是 `sft_calib` 12-08 遇過的同一個問題，修法（連推三次）寫在 `../sft_calib/README.md`「12-08 的錯誤與修法」。
沒有人在 Pavlovia 上開過這一頁；能不能存檔未確認。

## 資料回來之後

```bash
cp <下載的檔>.csv data/
python online/pavlovia_to_sft_calib_csv.py data/<下載的檔>.csv --id <編號>
#   data/<編號>_simple_calib_trials.csv     校準的每一題（實驗室的欄位）
#   data/<編號>_simple_calib_browser.json   頁面算的 L / H（實驗室 _simple_calib.json 的格式）
#   data/<編號>_simple_main_online.csv      主作業的每個探測
python online/fit_sft_calib.py --id <編號>      # 離線用 PyMC 再算一次，和頁面算的對照
python push_data.py
```

轉檔依資料的 `design` 欄讀這個資料夾的題目表（`pavlovia_to_sft_calib_csv.py:185`）。

## 驗證

【量】第 6 版（2026-12-17，開發容器，無頭 Chromium；Prolific 與 Pavlovia 的伺服器都是替身）。整套測試 181 項通過；瀏覽器測試的項目列在 `../sft_calib/README.md`「驗證」。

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

![完整一場：哪些題算數、資料什麼時候送出](../sft_calib/session_v6.png)

圖：上半是一場的 284 個探測，藍色算數、橘色與紫色是作廢的；下半是每一次上傳的大小（對數刻度），叉號是故意被拒絕的兩次，綠色方塊是最後的完整檔。


【量】2026-12-17，開發容器，無頭 Chromium：

- `tests/test_sft_calib_online.py` 16 項、`tests/test_sft_calib_browser.py` 4 項；整套測試 173 項通過。
- **短場次**（每段 14 題練習 + 14 題校準、主作業 1 組練習 + 1 組）：兩次擬合在頁面上跑完，主作業 32 列的層級等於擬合的結果，
  每一列的十二個刺激與播的聲音檔等於轉檔用 `resolve_set` 重算的；頁面的擬合與 node 裡同一個模組逐位相同。
- **連結裡指定層級、每段只做 1 題的短場次**：擬合算不了，資料寫明用暫定值；主作業照連結給的層級做完，轉檔核對通過。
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

**還沒做的**：真人；Firefox、Safari；受試者機器上擬合要多久、48 MB 的聲音要載多久；Pavlovia 上的執行與存檔；正式的組數（見上面「幾組」）。
