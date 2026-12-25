# online/grt_nocue：GRT 校準的「沒有提示」版本（線上）

2026-12-24。`DECISIONS.md` 第 46 條。實驗室對應的程式是 `GRTv3_nocue_EN.py`。
標記：【碼】= 程式碼字面寫的；【量】= 這次在開發容器裡量到的；【推】= 從程式碼推出來的。

## 這是什麼

研究者 12-24 的要求：**原本的做法保留**（`online/grt_calib/`、`GRTv3_ada_EN.py`，一個字都沒動），**另外加一個沒有提示的做法**，
寫成另一支程式。這個資料夾就是線上的那一支：自己的頁面程式、自己的題目表、自己的 Pavlovia 專案與資料檔。

和 `grt_calib` 的差別只在一題的後半段。`procedure.png` 是兩個頁面的實際截圖並排（上排原本、下排這裡；由 `make_procedure_figure.py` 用瀏覽器驅動程式的截圖拼成），
`timeline.png` 是這裡一題的時間軸（`grt_calib` 的在 `../grt_calib/timeline.png`）：

| | `grt_calib`（原本） | `grt_nocue`（這裡） |
|---|---|---|
| 學習（四個角落各一個顏色＋聲音）、遮蔽 | 相同 | 相同 |
| 之後 | 一個角落出現空框 1 秒 → 框裡出現提示項目 1 秒 | **沒有這一段** |
| 作答畫面 | 四個選項（顏色＋文字），每題重排 | **探測**（四個項目之一：顏色在螢幕中央、聲音播一次）＋四個角落各一個**空框** |
| 受試者做什麼 | 點和提示項目相同的選項 | 把滑鼠移到**這個項目剛才出現的角落**，點那個框 |
| 答案是什麼 | 一個選項 | 一個位置；計分用的是「學習時在那個角落的項目」 |

【碼】`experiment.js:385`：`opt_perm = quad_content`。原本 `opt_perm` 是「選項位置 → 項目」（隨機），這裡是「角落 → 學習時在那裡的項目」。
之後的計分、給 Psi 的回饋（顏色段看顏色位元、聲音段看音節位元）都是 `grt_calib` 原來那幾行，沒有改。
校準題裡有兩個角落在被校準的維度上是對的（另一個維度不變），點哪一個都算對，和原本「兩個選項內容相同」一樣。

## 一題的流程

1. 凝視點 0.3 秒，四個項目各 1 秒，遮蔽 0.3 秒（和 `grt_calib` 相同，數字來自 `GRTv3_nocue_EN.py`）。
2. 遮蔽一結束，螢幕中央出現起始圈（【碼】`experiment.js:441`）。受試者在圈上按住滑鼠左鍵。
3. 一按住，作答畫面**馬上**出現（【碼】`:539` `maybeProbe`、`:550` `startTask`）：中央是探測的顏色（`:419`），同時播探測的聲音一次，
   四個角落各一個空框（`:420`，大小和學習時的方塊一樣，4 × 4 度）。從這一刻開始記錄滑鼠軌跡。
4. 按著拖到一個框上、放開、再點一下那個框確認（和 `grt_calib` 同一套拖曳規則）。3 秒內沒點就記成沒作答（`:571`）。
5. 回饋 1.5 秒：四個框留著，對的角落加粗框；探測的方塊收掉（`:596`），因為回饋的字在中央。

沒有提示，所以起始圈到作答畫面之間沒有固定的等待：`hold_wait_ms` 在這裡的意思是「起始圈出現 → 按住」（`:546`），
`hold_broken` 永遠是 0（欄位留著，檔案格式和 `grt_calib` 一樣）。

## 和 `grt_calib` 共用什麼、各自有什麼

【碼】`../make_grt_nocue_stimuli.py`：

- **建置程式共用**。`make_grt_nocue_stimuli.py` 用自己的設定去跑 `make_grt_calib_stimuli.py`（`:158` `configured()`，跑完把原本的設定放回去）。
  聲音、遮蔽、Psi 的設定、顏色、常數都是同一段程式從 `GRTv3_nocue_EN.py` 讀出來的，沒有抄第二份。
- **`psi.js`、`index.html`、`js/` 是複製品**（`:49` `COPIED`），建置時從 `../grt_calib/` 複製過來。要改請改 `grt_calib/` 的，再重建這裡；
  `tests/test_grt_nocue_plan.py` 會在兩邊不一樣時失敗。
- **`experiment.js` 不共用**：這裡的是這個專案自己的原始檔。它一開始是 `grt_calib/experiment.js` 的複本，之後兩支分開維護，改一邊不會動到另一邊。
- **題目表自己的部分**：沒有 `timing.cue_frame` / `cue_item`，沒有選項與方盒圖片的幾何（`:91` `plan_static`）；多一個 `procedure: "no_cue"`；
  說明文字取自 `GRTv3_nocue_EN.py`（`:59` `adapt_text`）。
- **噪音樣本是自己的**：種子帶專案名稱，所以兩個專案播的不是同一批波形。數量相同（每個水準 3 個、固定水準 30 個、遮蔽 48 個）。

## 資料檔

和 `grt_calib` 同樣的欄位，多一欄 `procedure`（每一題都是 `no_cue`）。沒有提示，但提示相關的欄位留著，填的是「提示和探測一致」的值：
`cue_valid = 1`、`relation = 0`、`cued_item = target_item`、`cue_idx = target_quad`、`cue_color` = 探測的顏色。這樣原本讀 `grt_calib` 的程式也讀得了這裡的檔；
要分辨兩種做法看 `procedure` 或 `design`。**`cue_valid = 1` 在這裡不代表有提示。**

`chosen_slot` 是點的角落，`chosen_item` 是學習時在那個角落的項目，`chosen_color` / `chosen_label` 是那個項目的顏色與音節標籤。

轉檔用同一支程式，它看檔案裡的 `design` 自己選題目表（【碼】`../pavlovia_to_grt_calib_csv.py:45` `DESIGNS`）：

```bash
python online/pavlovia_to_grt_calib_csv.py <Pavlovia 的檔>.csv --id NC01
# -> data/NC01_grt_nocue_online.csv、.json、_posterior.npy
```

## 建置與測試

```bash
python online/make_grt_nocue_stimuli.py
python online/pack_stimuli.py grt_nocue
python online/check_pavlovia_deploy.py --pilot grt_nocue --write-manifest
pytest -q tests/test_grt_nocue_plan.py tests/test_grt_nocue_browser.py
node online/grt_calib_browser_test.js out.csv "order_seed=11" --dir=grt_nocue      # 完整長度一場，模擬受試者
```

改了 `GRTv3_nocue_EN.py` 的常數或文字、或改了 `grt_calib/` 的 `psi.js` / `index.html` / `js/`，都要重跑上面前三行。
改這個頁面的行為時把 `make_grt_nocue_stimuli.py:44` 的 `VERSION` 加一，並在這裡加一段。

## 和實驗室程式（`GRTv3_nocue_EN.py`）不同的地方

12-25 請另一個代理人只讀程式逐項比對出來的（`DECISIONS.md` 第 47 條）。和 `grt_calib` 共通的差異（噪音樣本是預混的、只收滑鼠事件、全螢幕與縮放、每題上傳、沒有鍵盤作答）寫在 `../grt_calib/README.md`「與實驗室程式的差異」，這裡只列這個做法要注意的：

1. **作答時限 3 秒只有線上有**（`experiment.js:571`），探測的聲音在這 3 秒裡播。實驗室等到作答為止。
2. **沒作答或作廢的題**只會在線上出現：不更新 Psi，下一題同一個水準再出一次，題數不補（`experiment.js:613-615`）。
3. **說明文字**：場次結構那兩句改寫，最後一句「speed is not important」換成 3 秒時限的句子（`../make_grt_nocue_stimuli.py:72-73`）；歡迎頁和 `grt_calib` 一樣改寫。線上另有全螢幕頁、四個是非題、滑鼠檢查、耳機檢查、存檔頁。
4. **起始圈出現時左鍵已經按在中央**：實驗室直接通過，圈不會畫出來，遮蔽之後馬上是作答畫面（`GRTv3_nocue_EN.py:1853-1858`）；線上一定要在圈出現後按一次（`experiment.js:499`、`:534`）。
5. **很快作答時探測的聲音**：實驗室在作答那一刻把聲音停掉（`GRTv3_nocue_EN.py:2085`），線上讓它播完（`experiment.js:552`，檔長 0.61 秒，回饋有 1.8 秒，不會碰到下一題）。只有在音節播完之前就點完才有差別。
6. **`hold_ok`**：實驗室永遠是 1（等到按住才往下，`GRTv3_nocue_EN.py:1925`），所以「按住」的提醒在實驗室不會出現；線上晚一個畫面才判定（`experiment.js:556`），按下後 16 毫秒內放開會得到 0 和那句提醒。
7. **時間的零點與探測聲音的起點**：同 `grt_calib` 第 32、33 項（實驗室 `GRTv3_nocue_EN.py:2020`、`:1988`；線上 `experiment.js:554`、`:552`）。
8. **`late_max_ms`** 在這一頁每題都含「按住到作答畫面」那一個畫面的延遲（最多約一次更新），不代表學習階段的畫面晚了。

## 還沒決定的（都照原本的值在跑）

- **作答時限 3 秒**（`grt_calib` 的值）。原本計時開始前探測已經看過、聽過；這裡探測的聲音是在這 3 秒裡播的。要不要加長由研究者決定。
- **「太晚開始移動」的提醒關掉了**（`MOUSE_INIT_LIMIT = None`，【碼】`GRTv3_nocue_EN.py:504`）。原本是選項出現後 1 秒內要離開中央；
  這裡探測和框同時出現，受試者得先看、先聽，所以我把它關掉，起動時間仍然有記錄（`mt_init_ms`）。要不要設一個新的時限由研究者決定。
- **說明文字是我寫的草稿**（`GRTv3_nocue_EN.py:426`、`:522`、`:523`、`:515`、`:516`），請研究者看過。
- **探測的方塊留到作答為止**，聲音只播一次。很快作答時聲音要不要停，實驗室和線上現在不一樣（上面第 5 項）。
- **Prolific 完成碼是空的**（`make_grt_nocue_stimuli.py:53`）。等研究者給。
- **Pavlovia 專案還沒建**。見下面「部署」。

## 驗證

【量】2026-12-24，開發容器，無頭 Chromium；Pavlovia 與 Prolific 的伺服器都是替身。

- `pytest -q tests/test_grt_nocue_plan.py`：6 項通過。題目表每一項都等於現在從 `GRTv3_nocue_EN.py` 讀出來的值；沒有提示與選項的項目；
  複製品和 `grt_calib/` 相同；建完之後原本產生器的設定都還原。
- `pytest -q tests/test_grt_nocue_browser.py`：5 項通過（兩場短的模擬，各幾題）。檢查的是這個做法自己的部分：
  - 記錄到的畫面順序是「四個項目 → 遮蔽 → 起始圈 → 作答畫面」，中間沒有提示；
  - `opt_perm` 等於 `quad_content`，點的框在哪個角落、計分的就是學習時在那裡的項目；兩個對的角落點哪個都算對；
  - 轉檔時整場用 `AGRT.py` 重跑，頁面的 Psi 每一題提的水準都相同；
  - 每題上傳與完整檔的檔名是 `grt_nocue_…`；離開全螢幕的那一題作廢、不給 Psi。
- `pytest -q tests/test_grt_calib_browser.py`（原本的頁面，15 項）在改了共用的驅動程式與轉檔程式之後照過。
- 不需要瀏覽器的整套測試 173 項通過（390 秒）。

**完整長度一場**（模擬受試者，原速；Pavlovia 真的外掛對假的伺服器，連結帶假的 Prolific 參數，題目表臨時給測試用的完成碼；
第 40 題離開全螢幕、第 100 題縮放、第 50 與 51 次上傳故意拒絕）：

```bash
node online/grt_calib_browser_test.js full.csv "order_seed=11" '{"col":[2.0,4.0],"snd":[-1.5,3.0],"lapse":0.04,"seed":3,"pavlovia":"running","prolific":"C1TEST99","fsexit":[40],"zoom":[100],"failuploads":[50,51]}' --dir=grt_nocue
python online/pavlovia_to_grt_calib_csv.py full.csv --id NCFULL --outdir <dir> --plot online/grt_nocue/example_run.png --truth 2,4,-1.5,3
```

- 6 + 72 + 72 = 150 題，19.5 分鐘，頁面沒有錯誤；150 題都在全螢幕；最晚的畫面比排程晚 31.1 毫秒，沒有一題晚超過 50 毫秒。
- Psi 對模擬受試者的真值：顏色 α 1.91 / β 4.06（真值 2.0 / 4.0），聲音 α -1.52 / β 3.42（真值 -1.5 / 3.0）。圖 `example_run.png`
  （圖例的「answered "pink"」在這裡的意思是：點的角落學習時是粉紅那一個）。
- 轉檔時用 `AGRT.py`（`GRTv3_nocue_EN.py` 的設定）整場重跑：144 / 144 題提的水準相同，α、β 最大差 3.6e-15、1.7e-15。
- 2 題作廢（全螢幕、縮放各一），沒有給 Psi。
- 150 次每題上傳都是同一個檔名（`grt_nocue_BROWSERTEST_SESSION_…_trials.csv`，37–333 kB，合計 27.0 MB），故意拒絕的 2 次下一次補齊；最後 1 個完整檔。
- 做完被送到 `https://app.prolific.com/submissions/complete?cc=C1TEST99`，瀏覽器沒有問「要離開嗎」。
- 起始圈出現到按住：中位數 27 毫秒，最長 2.3 秒（模擬受試者按得很快，真人會慢得多；這段時間不計入作答）。作答時間中位數 0.96 秒、最長 1.13 秒，
  都在 3 秒的時限內，但**模擬受試者不用聽完聲音才動**，這個數字不能說明真人夠不夠時間。

**獨立檢查（12-25）**：另外請兩個代理人只讀程式，一個比對實驗室與線上、一個比對這一支與原本的。沒有找到會讓資料出錯的問題；找到的差異寫在上面「和實驗室程式不同的地方」。一個欄位因此改了：實驗室的 `POS_cue` 原本寫螢幕中央，現在和線上轉檔後一樣寫目標的角落（`GRTv3_nocue_EN.py:1825`）。

**沒有驗證的**：沒有真人做過；Firefox / Safari 沒試；沒有接過真的 Pavlovia 或 Prolific；無頭瀏覽器的截圖看不到游標，
「游標壓在探測方塊上」實際看起來如何沒看過；探測的聲音和畫面是不是同時，頁面記的是排程時間，不是量到的聲音輸出。

## 部署

**還沒有部署**（2026-12-24）。Pavlovia 上沒有 `grt_nocue` 這個專案；建立新專案（推到 `LoraC/grt_nocue`）等研究者說要不要做、用什麼名稱。
要上傳的 22 個檔列在 `MANIFEST.sha256`。推上去之後的檢查：

```bash
python online/check_pavlovia_deploy.py LoraC grt_nocue --pilot grt_nocue      # 要印出 "22 of 22 files identical."
```

新專案的執行網址在研究者到 Pavlovia 後台設定狀態之前會是 404。
