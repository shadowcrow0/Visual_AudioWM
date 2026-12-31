# online/grt_retrocue：GRT 的 retro-cue 版本（線上）

2026-12-31。`DECISIONS.md` 第 54、55 條。實驗室對應的程式是 `GRTv3_retrocue_EN.py`。
標記：【碼】= 程式碼字面寫的；【量】= 這次在開發容器裡量到的；【推】= 從程式碼推出來的。

## 這是什麼

第三個線上 GRT 專案，自己的頁面程式、自己的題目表、自己的資料檔。另外兩個（`grt_calib` 有位置提示、`grt_nocue` 沒有提示）
的頁面程式沒有動。

和 `grt_nocue` 的差別：

| | `grt_nocue` | `grt_retrocue`（這裡） |
|---|---|---|
| 學習的四個項目 | 都是方塊，噪音都是平穩的 | 每個項目有形狀（方 / 圓）和噪音種類（平穩 / 起伏），四種組合每題重新分給四個項目 |
| 遮蔽之後 | 起始圈，按住就進作答畫面 | 起始圈，按住後先有 **1 秒的提示時段**，再進作答畫面 |
| 提示時段放什麼 | 沒有這一段 | 有提示的題：螢幕中央一個灰色的形狀，同時播一段沒有語音的噪音；沒有提示的題：凝視十字、沒有聲音 |
| 作答畫面 | 探測在中央＋四個空框，點項目出現過的角落 | 相同 |
| 一場做到哪裡 | 兩段校準做完就結束 | 校準之後接著做練習 15 題與主實驗（4 個區段 × 144 題） |

`timeline.png` 是一題的時間軸。

## 一題的流程

1. 凝視點 0.3 秒，四個項目各 1 秒，遮蔽 0.3 秒（數字來自 `GRTv3_retrocue_EN.py`）。
2. 起始圈出現，受試者在圈上按住左鍵。
3. 一按住，提示時段開始（【碼】`experiment.js:621` `maybeProbe`、`:637` `startCue`）。時段的長度從提示**真的畫到螢幕上的那一格**算起，
   1 秒後收掉（`:645` `endCue`），作答畫面馬上出現（`:647` `startTask`）。**每一題都有這 1 秒**，校準題也有（放凝視十字），
   所以學習到作答之間的時間在整場都一樣。
4. 提示時段裡放開按鍵或離開圓圈：`hold_broken` 加一（`:594`、`:612`），這一題照常進行。
5. 作答畫面與拖曳規則和 `grt_nocue` 相同（`:457`：`opt_perm = quad_content`）。3 秒內沒點記成沒作答。
6. 計分（`:703`）：點到探測項目的角落 = `correct`；無效提示的題點到被提示項目的角落 = `intrusion`；其他 = `other`。
7. 回饋：校準與練習框出正確的角落；主實驗沒有對錯回饋，只在需要時顯示 1 秒的滑鼠提醒（`:741`）。

## 題目表

【碼】練習與主實驗的題目由頁面自己排（`experiment.js:190` `practicePlan`、`:203` `mainPlan`），規則照 `GRTv3_retrocue_EN.py`：

- 三種題的比例 有效 : 無效 : 沒有提示 = 2 : 1 : 1。
- 主實驗每一格（探測項目 × 學習順序，16 格）有效 18、無效 9、沒有提示 9 題；每個區段 144 題裡有效 72、無效 36、沒有提示 36，每格 9 題。
- 一格的 9 題無效：被提示的項目和探測差顏色、差聲音、兩者都差，各 3 題。
- 練習 15 題：有效 7、無效 4、沒有提示 4。
- 校準與滑鼠練習：全部沒有提示，探測用中性的樣子（菱形、平穩噪音），所以 Psi 量到的是顏色與聲音，不是形狀。

【量】`tests/test_grt_retrocue_browser.py` 讀頁面排出來的整份題目表（`window.__plan`，`:222`）逐項數過，數字如上。

## 校準之後用什麼顏色和聲音

【碼】最後一題聲音校準做完時（`experiment.js:800-804`）：

- 聲音：預先混好的 100 個水準裡，取離估計值最近的那兩個。【量】最多差 0.18 dB（格距 0.364 dB 的一半）。估計值與實際播的值都寫進資料
  （`final_snr_hi / lo`、`main_snr_hi / lo`）。
- 顏色：題目表帶著實驗室的整張色表（5001 個顏色），用和實驗室 `colour_for` 相同的查法（`:228`）。【量】隨機 400 個值和兩端都和實驗室的函式結果一致
  （`tests/test_grt_retrocue_plan.py`）。

## 聲音檔

【碼】`../make_grt_retrocue_stimuli.py:207` `extra_sounds`，掛在共用建置程式 `../make_grt_calib_stimuli.py` 的 `EXTRA_SOUNDS` 上（另外兩個專案沒有設，輸出不變）：

- 每個水準除了平穩噪音的 3 個樣本，再做起伏噪音的 3 個（檔名前面多一個 `p`）。
- 固定水準（顏色校準用的 +12 dB）起伏版 15 個。
- 提示用的噪音（沒有語音，1 秒）：平穩、起伏各 12 個。

【量】總共 735 個 wav、41.2 MB；打包後的 `bundles/` 53 MB（`grt_nocue` 的兩倍左右）。平穩版樣本的 SNR 誤差最大 4.5e-10 dB。

## 資料欄位

除了 `grt_nocue` 的欄位，多了：`block`、`cue_type`（valid / invalid / none）、`item_shape`、`item_kind`、`cue_shape`、`cue_kind`、`cue_file`、`cue_seed`、
`cue_dur`、`cue_gap`、`cue_dur_measured_ms`、`probe_form`、`probe_shape`、`probe_kind`、`main_snr_hi / lo`、`main_colour_hex_lo / hi`。
`procedure` 是 `retro_cue`。沒有提示的題，`cued_item`、`cue_idx`、`cue_valid` 是空的。

轉檔：`python online/pavlovia_to_grt_calib_csv.py <檔案> --id <代號>` → `data/<代號>_grt_retrocue_online.csv / .json / _posterior.npy`。
摘要多了練習與主實驗各種題的答對數、提示的好處（有效 − 沒有提示）與代價（沒有提示 − 無效）。

## 測過什麼

```bash
python online/make_grt_retrocue_stimuli.py
python online/pack_stimuli.py grt_retrocue
python online/check_pavlovia_deploy.py --pilot grt_retrocue --write-manifest
pytest -q tests/test_grt_retrocue_plan.py tests/test_grt_retrocue_lab.py tests/test_grt_retrocue_browser.py      # 27 項，約 80 秒
node online/grt_calib_browser_test.js out.csv "maxtrials=3&speed=20&skipcheck=1&order_seed=5" '{"seed":9,"rt":200}' --dir=grt_retrocue
```

【量】縮短的一場（每段 3 題、時間除以 20）：24 題全部作答；提示時段的實際長度和設定差不到一格畫面；頁面的 Psi 和實驗室 `AGRT.py` 重播的結果
6 題提議全部相同（α 差 8.9e-15）；每題上傳與整場的檔名都帶 `grt_retrocue`。

**沒有測的**：完整長度的一場（約 110 分鐘）沒有模擬過；沒有放上 Pavlovia；沒有人做過；起伏的噪音聽起來和平穩的分不分得出來，沒有人聽過。

## 還沒決定的（都照預設值做的）

1. **提示可能直接給出答案**：答案是位置，提示用形狀＋噪音指一個項目。記得「哪種形狀＋噪音在哪個角落」的人，有效提示的題不用看探測就能答。
   探測照學習時的樣子畫（現在的設定）時，三種題都可以只靠探測的形狀＋噪音作答。`PROBE_FORM` 改成 `neutral` 只能擋掉後者。
2. 一場約 110 分鐘、主實驗 4 個區段全做（`../make_grt_retrocue_stimuli.py:65`）。要不要減少區段或分兩次。
3. 比例 2 : 1 : 1、提示 1 秒、沒有提示時放凝視十字、校準不放提示。
4. 圓形與菱形的大小、提示的灰色、說明文字。
5. 作答時限 3 秒（主實驗也是）。
6. Prolific 完成碼是空的；要不要建 Pavlovia 專案。
