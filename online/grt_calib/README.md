# 線上 GRT 校準（jsPsych 7，Pavlovia）

`GRTv3_ada_EN.py` 的**校準階段**搬到瀏覽器：顏色校準 72 題 → 聲音校準 72 題，每題都是完整的工作記憶試次，每題答完框出正確選項。
**第 2 版（2026-12-07，研究者指定）**：每個水準 3 段噪音、每題隨機抽；四個選項出現後 2 秒內作答；開始前問兩個是非題（英語是不是母語、是不是有線耳機），答「否」就結束。第 1 版（12-06）是 6 段輪用、不限時、不問。
練習 15 題與主實驗 576 題**不在這裡**。目的：找約十個人線上做，看校準程序能不能找到可用的水準。
12-07：GitLab 專案 `LoraC/grt_calib` 已經用 git 推檔建立（23 個檔，分支 `master`，重新 clone 後逐檔與本資料夾相同）。**還不能執行**：`https://run.pavlovia.org/LoraC/grt_calib/` 回 404，要在 pavlovia.org 的 Dashboard → Experiments 把狀態改成 PILOTING（免費試跑）或 RUNNING（正式，用 credit），這一步只能在 Pavlovia 網頁上做。`sft_calib` 在這一步出現過「unable to pull … untracked working tree files would be overwritten」的錯誤，修法記在 `online/sft_calib/README.md`「放上 Pavlovia」；這個專案若出現同樣的錯誤，照那三步做。改完後跑 `python online/check_pavlovia_deploy.py LoraC grt_calib --pilot grt_calib`，要看到 `23 of 23 files identical.`。

標記：〔字面〕＝程式碼直接寫的；〔推論〕＝從程式碼或 PsychoPy 的行為推出來的，這裡無法執行驗證。

## 檔案

| 檔案 | 作用 |
|---|---|
| `index.html`、`experiment.js` | 頁面。載入方式、錯誤畫面、耳機檢查、Pavlovia 接法、受試者編號沿用 `online/calib_pilot/` |
| `psi.js` | 兩個 Psi 程序（`AGRT.py` 的移植，GPL-3） |
| `conditions.json` | 計畫：常數、時間、版面、Psi 設定、每個格點的顏色、每個音檔的 dB 與種子、文字。**由產生器從實驗室程式讀出，不要手改** |
| `bundles/stim_*.json` | 14 個 base64 包（聲音、遮蔽音、耳機檢查音、兩張圖），共 29.6 MB，每個 < 4.4 MB |
| `js/` | jsPsych 7.3.4 與外掛，從 `calib_pilot/js/` 複製 |
| `MANIFEST.sha256` | 要上傳的 23 個檔（9 個頁面檔 + 14 個包） |
| `timeline.png` | 一題的時間結構（產生器畫的） |
| `stim/` | 產生器寫出的 wav，不進版控（`.gitignore`），可重建 |
| `../make_grt_calib_stimuli.py` | 產生器 |
| `../pavlovia_to_grt_calib_csv.py` | 資料轉檔 |
| `../grt_calib_browser_test.js` | 無頭 Chromium + 模擬受試者 |
| `../../tests/test_grt_calib_psi.py`、`_plan.py`、`_browser.py` | 測試 |
| `../pack_stimuli.py:35`、`../check_pavlovia_deploy.py:30` | 各加一個 `grt_calib` 分支，其餘沒動 |

## 指令

```
python online/make_grt_calib_stimuli.py                                  # stim/、conditions.json、timeline.png（約 3 秒）
python online/pack_stimuli.py grt_calib                                  # stim/ -> bundles/
python online/check_pavlovia_deploy.py --pilot grt_calib --write-manifest
python online/check_pavlovia_deploy.py <帳號> <實驗名> --pilot grt_calib   # 上傳後逐檔比對

python -m pytest -q tests/test_grt_calib_psi.py tests/test_grt_calib_plan.py tests/test_grt_calib_browser.py
python tests/test_grt_calib_psi.py                                       # 印出 Psi 對照的數字
node online/grt_calib_browser_test.js out.csv "maxtrials=6&speed=8"      # 縮短的整場
node online/grt_calib_browser_test.js out.csv "order_seed=11" '{"col":[2,4],"snd":[-1.5,3],"lapse":0.04,"seed":3}'   # 完整一場，約 23 分鐘；觀察者可加 "rt":900（幾毫秒後按鍵）、"miss":0.05（幾成的題目不按）

python online/pavlovia_to_grt_calib_csv.py <Pavlovia 下載的檔>.csv --id GC01 [--plot GC01.png]
```

網址參數（測試用的會記進資料）：`order_seed=N`、`skipcheck=1`（跳過耳機檢查，兩個是非題還在）、`maxtrials=N`（每段 N 題）、`speed=K`（所有時間除以 K，作答時限除外）。
公開連結不帶受試者編號，頁面自己產生 `P<日期>_<時間>`（`experiment.js:59`）；編號在轉檔時用 `--id` 給。

## 一題的時間結構

![一題的時間結構](timeline.png)

| 段落 | 時間 | 實驗室程式 |
|---|---|---|
| 凝視點 | 0–0.3 s | `GRTv3_ada_EN.py:1168` 〔字面〕 |
| 四個項目（色塊 + 聲音），一個角落一個 | 起始 0.3 / 1.3 / 2.3 / 3.3 s，各 1.0 s | `:1176-1177` 〔字面〕 |
| 視覺 + 聽覺遮蔽 | 4.3–4.6 s | `:888`；study 在最後一個元件結束時結束 〔推論：Builder 的 routine 規則，`:1574-1579`〕 |
| 空框（在提示位置） | 4.6–5.6 s | `:1859` 〔字面〕 |
| 同一位置出現項目（顏色 + 聲音）；空框此時已經不畫 | 5.6–6.6 s | `:1873`、`:1893`、`:1907`、`:1825` 〔字面〕 |
| 四個選項，按 i / o / k / l；**從選項出現那一刻起算 2 秒內**作答 | 6.6–8.6 s（按了就往下） | `:2285`、`:2337` 〔字面〕；2 秒的時限是線上才有的，實驗室不限時 |
| 回饋：框出正確選項 + Correct / Wrong | 1.5 s | `:2424-2443` 〔字面〕 |
| 空白 | 0.3 s | `:2445` 〔字面〕 |

這些數字不寫在 `experiment.js` 裡：產生器用 `ast` 從 `GRTv3_ada_EN.py` 取出來放進 `conditions.json`（`make_grt_calib_stimuli.py:109`、`:282`）；
Builder 寫成比較式的三個時間（空框 1.0、項目 1.0、回饋後空白 0.3）是手抄的，`tests/test_grt_calib_plan.py` 檢查那幾行原文還在。

**作答時限**（線上才有，`make_grt_calib_stimuli.py:67`、`experiment.js:301`）：四個選項一畫上去就開始收按鍵，2 秒內沒有按就記 `outcome = noresp`，
畫面顯示「No response」並照樣框出正確選項。這一題不給 Psi 任何資料，下一題 Psi 提出的還是同一個水準；題數照算（每段仍是 72 題），所以沒作答的題會讓該段實際用到的資料變少。
選項出現之前按的鍵不算。說明頁把實驗室的「speed is not important」換成了 2 秒的規則。

**場次長度**（從時間結構算）：每題固定 8.4 s，頁面另加約 0.15 s（排程提前量 0.12 s + 解碼），實測每題 ≈ 8.54 s + 作答時間；作答時間最多 2 秒。

| 作答時間 | 144 題 | 加上載入、說明、兩個是非題、耳機檢查（約 35 s）、中間休息 |
|---|---|---|
| 1.0 s | 22.9 分 | 約 26 分 |
| 1.5 s | 24.1 分 | 約 27–28 分 |
| 2.0 s（每一題都拖到時限） | 25.3 分 | 約 29 分 |

有了時限，一場不會超過約 29 分鐘（載入特別慢的網路除外）。`CLAUDE.md` 寫的「兩段約 20–25 分鐘」只算試次本身。

## Psi 的移植與一致性

`psi.js` 移植 `AGRT.py` 裡校準用到的部分：格點與概似表（`AGRT.py:81-133`）、後驗更新與下一個刺激（`:140-158`）、α β 的估計（`:160-161`）、
最後的兩個水準（`:163-171`、`:406`）、邊際 lapse 與 β 範圍（`:288-303`）。格點、先驗、lapse 與實驗室相同：100 點、均勻先驗、
lapse 0.08（`GRTv3_ada_EN.py:950-953`、`:865`）。

`tests/test_grt_calib_psi.py`：用實驗室程式自己那一行 `AGRTHandler(...)` 建 Python 物件，`node` 跑 `psi.js`，兩邊餵同一串反應。
每個維度四串、每串 72 題（模擬受試者兩種、亂猜、全答同一邊），共 576 題。

| 比較 | 結果 |
|---|---|
| 每一題提出的刺激（格點編號與數值） | 576 題全部相同（數值逐位元相同） |
| 三個格點（x、α、β）與邊際 lapse | 逐位元相同 |
| 期望熵曲線 | 最大差 1.4e-14 |
| α 估計（每一題之後） | 最大差 3.6e-14（刺激單位） |
| β 估計 | 最大相對差 3.7e-15 |
| 最後的兩個水準 | 最大差 1.4e-14 |
| `psi.js` 自己算的 β 範圍 | 相對差 2.7e-15 |

**Python 裡不確定的地方**：`AGRT.py` 的 Psi 沒有亂數，但第一題是平手——先驗與格點都對稱，x 與 −x 的期望熵數學上相等，
`np.argmin`（`AGRT.py:157`）取到哪一個由捨入誤差決定（實測兩者差 5.8e-14，數值本身約 3.4），換機器或換 numpy 版本可能不同 〔推論〕。
`psi.js` 的規則：與最小值相差 1e-12 以內都算平手，取編號最大的（`psi.js:35`、`:168`），結果與開發機上 numpy 的選擇相同（格點 50，正的最小值）。
測試把同一條規則套在 Python 物件上，numpy 若選了平手中的另一個才改指標；開發機上一次都不需要。第一題之後最小的間距是 5.8e-10（另外的模擬）到 2.7e-8（測試裡），
遠大於兩邊的數值差。

轉檔時會把整場資料再餵給 `AGRT.py` 重跑一次（`pavlovia_to_grt_calib_csv.py:81`），所以**每一位受試者**的資料都會檢查頁面的 Psi 是否等於 `AGRT.py`。

`AGRT.py:406` 傳入 `sqrt(0.64)`，`:170` 又開一次根號，每維目標是 0.64^(1/4) = 0.894（`review/voicing×顏色互動_資料怎麼量到.md` 已記載）。移植照做，沒有修正。

## 聲音刺激

Psi 從 100 點的格子選 x（−18 到 +18 dB，間距 0.364 dB），該題的兩個水準是 +|x| 與 −|x|（`GRTv3_ada_EN.py:1157`）。
格子**沒有變粗**：100 個帶正負號的水準全部用實驗室的混音器（`snr_runtime.SNRStimulus.make`）預先混好。

| 內容 | 檔數 | wav | base64 包 |
|---|---|---|---|
| 100 個水準 × 3 個噪音樣本 | 300 | 16.1 MB | 21.5 MB（10 包） |
| 顏色段用的固定水準 +12 dB（`GRTv3_ada_EN.py:877`） | 30 | 1.6 MB | 2.15 MB |
| 聽覺遮蔽（0.3 s 噪音，用實驗室程式自己的 `make_mask_noise`，`GRTv3_ada_EN.py:909-920`） | 48 | 1.3 MB | 1.70 MB |
| 耳機檢查音 | 18 | 3.2 MB | 4.23 MB |
| 兩張圖（`stimuli/box.png`、`box_keys_iokl.png`） | 2 | — | 0.06 MB |
| 合計 | 398 | 22.2 MB | **29.6 MB** |

每個檔的 dB 與種子都在 `conditions.json`，資料裡每題記五個聲音與遮蔽音的檔名、dB、種子（字串）。
`tests/test_grt_calib_plan.py` 從 dB + 種子重建抽樣的檔，與包裡的逐位元相同；要求的 SNR 與實際的最大差 4.5e-10 dB，沒有檔被限幅。

**每個水準 3 個樣本，每題隨機抽**（研究者 12-07 指定；`make_grt_calib_stimuli.py:64`、`experiment.js:154`）：一題裡同一個水準最多出現三次（兩個學習項目 + 提示項目），
3 個是「同一題裡不重複」的下限。頁面每題把該水準的 3 個樣本重新洗牌、依序取用，所以同一題裡三個聲音的噪音一定不同，提示項目的波形也一定不是學過的那個；
題與題之間是獨立抽的，同一個樣本可能連續兩題出現。固定水準（30 個裡每題抽 5 個）與遮蔽音（48 個裡每題抽 1 個）也是隨機抽。

代價：Psi 會一直回到少數幾個水準（模擬：每段 10–25 個不同的 |x|，最常出現的那個水準在一段裡呈現 23–66 次），所以那個水準的每個波形一段裡會聽到約 8–22 次，
同一段噪音重複聽會被學起來（`snr_audio.py:14`）。這不是實驗室的「每次新噪音」。

| 每水準樣本數 | 總下載量 | 最常出現的水準，每個波形重複幾次 |
|---|---|---|
| **3（現在）** | **29.6 MB** | 8–22 |
| 4 | 36.8 MB | 6–17 |
| 6（第 1 版） | 51.1 MB | 4–11 |
| 8 | 65.4 MB | 3–8 |

改 `N_PER_LEVEL` 一個數字、重跑三個指令即可（小於 3 頁面會停下來報錯）。

## 資料

原始檔每個 WM 試次一列（`task = wm`）。轉檔後 `data/<id>_grt_calib_online.csv`：先是實驗室的欄名（`pavlovia_to_grt_calib_csv.py:42`），再是線上才有的（`:51`）。

- 實驗室欄名：`phase`（`adapt_col` / `adapt_snd`）、`trial_i`（0–143）、`colour_arc_lo/hi`、`snr_hi/lo`、`quad_content`、`time_perm`、`target_serial`、`studyUR…BR`、
  `mask_*`、`snd_mask`、`cue_valid`、`relation`、`target_item`、`cued_item`、`target_quad`、`cue_idx`、`cue_color`、`cue_audi`、`opt_perm`、`pressed_key`、
  `chosen_slot`、`chosen_item`、`outcome`、`err_rel`、`is_correct`、`rt`（秒）、`snd_item0…3`、`snd_probe`、`adapt_x`、`adapt_resp`、`adapt_corr`；
  最後一題另有 `psi_col_alpha/beta`、`psi_snd_alpha/beta`、`final_colour_arc_lo/hi`、`final_snr_hi/lo`、`snr_token`、`snr_lim`（同 `GRTv3_ada_EN.py:2410-2419`）。
- 線上才有：`block_trial`、`adapt_index`（格點編號）、`colour_hex_lo/hi`、每個聲音的 `*_file`、`*_db`、`*_seed`、`psi_alpha`、`psi_beta`（**每一題之後**的估計）、
  `psi_next_index`、`px_per_deg`、視窗大小、`fullscreen`、音訊取樣率與延遲、`onsets_ms`（各畫面實際出現時間）、`late_max_ms`、`frame_gap_max_ms`、`hidden_during_trial`、`order_seed`。
- `.json`：最後的估計與水準（含顏色 hex）、兩段的正確率、耳機檢查、顯示與音訊、是否測試、與 `AGRT.py` 重跑的比對。`_posterior.npy`：兩個後驗，格式同 `AGRT.py:422`。

計分照實驗室（`GRTv3_ada_EN.py:2337-2391`）：校準題只算被校準的那一維，兩個內容相同的角落都算對；`err_rel` 保留第一次計分的值（實驗室也沒有覆寫），所以 `outcome = correct` 的列可能有 `err_rel`。

## 與實驗室程式的差異

**顯示**

1. 視角 → 像素。實驗室 `units='deg'`、`monitor='testMonitor'`（`GRTv3_ada_EN.py:218-221`）〔字面〕。頁面用 33.96 px/deg（`make_grt_calib_stimuli.py:72`），
   這是「testMonitor 沒被改過（30 cm、57 cm、1024 px）」的假設 〔推論；實驗機的值程式啟動時會印出來，`GRTv3_ada_EN.py:396-399`，這裡看不到〕。
   視窗放不下時整體等比縮小到選項外框放得下為止（`experiment.js:214-215`）；1366×768 全螢幕是 31.68 px/deg。每題記 `px_per_deg`。
   實際視角取決於受試者的螢幕與距離，沒有控制。
2. 顏色：hex 值相同（`agrt_colour_lut.json`，查表用實驗室的 `colour_for`），螢幕沒有校正（已知並接受）。
3. 畫面更新：實驗室逐格檢查；頁面用 `requestAnimationFrame`，同一條規則（預計顯示時間到了就放上這一格，`experiment.js:278`）。更新率未知，每題記實際時間。
   完整的兩場（無頭 Chromium，60 Hz）：各畫面比計畫晚 1–16 ms（落在下一格），相鄰畫面的間隔與計畫差 −0.6 到 +0.2 ms；每場 144 題裡有 3–4 題出現過超過兩格的停頓（最長 167 ms），都沒有壓到任何起始時間。分頁被切到背景時畫面會停、聲音照排程播，該題記 `hidden_during_trial = 1`。
4. 凝視十字的粗細（1/5）、標籤字高 4 度當作字體大小、字型 Arial（沒有時退到系統無襯線字）〔推論：PsychoPy 的繪製方式，沒有執行比對〕。
5. 視覺遮蔽：一樣是每角落 32×32 的均勻灰階雜訊、不內插（`GRTv3_ada_EN.py:925-931`、`:1227`），但亂數來自頁面的產生器（種子記在 `mask_vis_seed`），不是 numpy，像素不會與實驗室相同。
6. 頁面在第一次按空白鍵時要求全螢幕；瀏覽器可能拒絕，受試者也可以按 Esc 離開。每題記 `fullscreen`。
7. 說明頁：字與圖隨視窗高度縮小，避免圖掉到畫面外。

**聲音**

8. 噪音樣本是固定的一組（每個水準 3 個），每題隨機抽、同一題不重複，不是每次呈現新混一段（上一節）。遮蔽音 48 個、固定水準 30 個也是每題隨機抽。
9. Psi 選到負的 x 時，播的檔是用鏡像格點的 |x| 混的，兩者差最多 3.6e-15 dB（`np.linspace` 的格點不是逐位元對稱）。資料裡 `snr_hi/lo` 是 Psi 的值，`*_db` 是檔案的值。
10. 播放：Web Audio，裝置取樣率（瀏覽器重新取樣），音量由受試者決定，絕對音壓未知；SNR 在檔案裡，不受影響。
    實驗室 12-08 定為 65 dB（`DECISIONS.md` 第 34 條，用分貝計設系統音量）；線上無法做到，頁面只請受試者設到舒適後不要動。
    PsychoPy 的 `hamming=True`（`GRTv3_ada_EN.py:1201`）對檔案聲音做了什麼這裡無法確認，頁面沒有加任何起訖漸變 〔未驗證〕。
11. 聲音比畫面晚，晚的量是輸出裝置的延遲（瀏覽器有回報時記在 `audio_output_latency`；有線耳機通常幾十毫秒，藍牙可到 150–300 ms）。頁面沒有補償。
12. 實驗室沒找到耳機就不執行（`GRTv3_ada_EN.py:42`）；線上改用三音耳機檢查，6 題對 5 題才繼續（沿用 `calib_pilot`）。
13. 噪音種子是 `sft_noise.seed_for` 的 63 位元確定值（每個人聽到同一組檔），實驗室是每次新抽的亂數種子。

**程序**

14. 只有校準兩段。最後的水準照算並記錄（`experiment.js:370`），但沒有用在任何試次上。
15. 亂數（目標的另一維、位置、順序、選項排列）來自有種子的產生器（`experiment.js:50`，`order_seed` 記進資料），實驗室是沒有種子的 numpy（`GRTv3_ada_EN.py:430`）。分布相同。
16. Psi 的平手規則（上面）；估計值與 `AGRT.py` 差在 1e-13 以內，不是逐位元。
17. 每題開始前多約 0.15 s（排聲音的提前量 + 解碼），實驗室是約 26 ms 的混音（`snr_runtime.py:14-17`）。
18. 文字：歡迎頁與說明頁裡講場次結構的句子改寫（`make_grt_calib_stimuli.py:260`），並加了耳機與音量的說明；其餘是實驗室原文。第一段結束的休息訊息是原文（`GRTv3_ada_EN.py:2468-2474`）。
19. Esc：實驗室按 Esc 結束程式；頁面沒有這個功能。
20. 資料在最後才送出（Pavlovia 的 `finish`，`experiment.js:451`）；中途關掉分頁不會留下任何資料（`calib_pilot` 相同）。

**資料**

21. 沒有實驗室的時鐘欄（`*.started`、`mask_onset` 等）與 Builder 的管理欄。
22. `studyUR…`、`cue_audi`、`snd_*` 裡是預混檔的檔名，不是每場的 wav 路徑；實驗室寫成 `None` 的格子是空的；`POS_cue` 寫成純數字的 tuple。

**第 2 版加的（研究者 12-07 指定，實驗室都沒有）**

23. **作答時限 2 秒**，從四個選項出現那一刻起算（上面「作答時限」）。實驗室等到按鍵為止（`GRTv3_ada_EN.py:2285`）。沒作答的題記 `noresp`，不更新 Psi。資料每題記 `resp_limit_s`。
24. **兩個是非題**，在歡迎頁之後、耳機檢查之前（`experiment.js:411`）：「Is English your first language?」「Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?」，按 Y / N。
    任何一題答 N，頁面說明原因後結束，一題都不做、不送資料。答案記在每一列的 `native_english`、`wired_headphones`（1 = 是）。這是自我報告，頁面無法查證。
25. 歡迎頁加了「It is for people whose first language is English.」與「Please use wired headphones (not Bluetooth or other wireless ones, which delay the sound)」（`make_grt_calib_stimuli.py:264`）。

## 驗證了什麼

執行過的：

- Psi 對照（上表）；`psi.js` 的常態 CDF 對 scipy 絕對差 < 2e-15，erfinv 相對差 < 1e-13。
- 計畫與實驗室程式一致、音檔與遮蔽音可重建、包與清單完整（`tests/test_grt_calib_plan.py`）。
- 頁面在無頭 Chromium 從頭到尾：縮短版（含耳機檢查）與測試裡的端到端（頁面 → 資料 → 轉檔 → `AGRT.py` 重跑，逐題核對計分規則）。
- 上傳檔壞掉時的畫面（`node online/grt_calib_browser_test.js --failures`，五種情況都停在指名該檔的訊息）。
- **第 2 版（12-07）**：`tests/test_grt_calib_browser.py` 新增兩項——模擬受試者故意有一半的題不按鍵：那些題記 `noresp`、沒有按鍵與反應時間、Psi 的估計不動、
  下一題是同一個格點，用 `AGRT.py` 重跑仍然相同；兩個是非題的答案記進每一列。另外手動確認：任何一個是非題答 N，頁面顯示原因後結束，做了 0 題。
- **第 2 版完整一場**（144 題、原速、含兩個是非題與耳機檢查；模擬受試者按鍵前等 0.9 s、lapse 0.04、5% 的題故意不按）：23.4 分鐘，沒有頁面錯誤。

  | | 模擬受試者 | 頁面的 Psi（72 題後） |
  |---|---|---|
  | 顏色 α / β（dE00） | 2.0 / 4.0 | 2.01 / 3.90 |
  | 聲音 α / β（dB） | −1.5 / 3.0 | −1.37 / 2.98 |
  | 主實驗的顏色水準 | −3.39 / +7.39 | −3.25 / +7.27 |
  | 主實驗的 SNR 水準 | −5.54 / +2.54 | −5.38 / +2.64 |

  - 沒作答 8 題（顏色 2、聲音 6），正好是模擬受試者沒按的那 8 題；有按的 136 題反應時間 0.90–0.95 s，全部記到。
  - 用 `AGRT.py` 重跑：144 / 144 題提出的刺激相同，α 最大差 8.9e-15。
  - 每題的節奏：有作答的題 9.47 s（中位數），沒作答的題 10.50 s（8.4 + 2 秒時限 + 頁面的 0.1 s）。畫面最晚比計畫晚 28 ms，沒有超過 50 ms 的。
  - 聲音段用到 18 個不同的 |x|；每一題的五個聲音都是不同的檔。最常出現的水準呈現 27 次，它的 3 個波形各播 9 次（整場任何一個波形最多 9 次）。
  - 這一場的估計比第 1 版那兩場接近真值，是單獨一場的運氣，不代表第 2 版比較準（60 場模擬的散布見下面）。

  ![第 2 版完整一場](example_run_v2.png)
- **完整的兩場，第 1 版的頁面**（每水準 6 個樣本輪用、不限時、沒有是非題；各 144 題、原速、含耳機檢查，各 21.9 分鐘；模擬受試者反應時間 0.37 s、lapse 0.04）。
  Psi 與計分的程式第 2 版沒有動，所以下表對 Psi 仍然成立；時間與「同一個波形播幾次」是第 1 版的數字。

| | 第 1 場：模擬受試者 | 頁面的 Psi（72 題後） | 第 2 場：模擬受試者 | 頁面的 Psi（72 題後） |
|---|---|---|---|---|
| 顏色 α（dE00） | 2.0 | 1.70 | −3.0 | −4.51 |
| 顏色 β | 4.0 | 5.17 | 6.0 | 5.43 |
| 聲音 α（dB） | −1.5 | −1.35 | 1.0 | 1.03 |
| 聲音 β | 3.0 | 2.70 | 2.0 | 2.06 |
| 主實驗的顏色水準（真值） | −3.39 / +7.39 | −5.27 / +8.68 | −11.09 / +5.09 | −11.84 / +2.81 |
| 主實驗的 SNR 水準（真值） | −5.54 / +2.54 | −5.00 / +2.29 | −1.70 / +3.70 | −1.75 / +3.81 |
| 用 `AGRT.py` 重跑 | | 144 / 144 題相同，α 差 8.9e-15 | | 144 / 144 題相同，α 差 4.4e-15 |
| 時間 | | 畫面晚 4–16 ms，4 題有長停頓（最長 150 ms） | | 畫面晚 1–12 ms，3 題有長停頓（最長 167 ms） |

  「真值」＝模擬受試者在每維 0.894 的那兩點（α ± 1.348 β）。停頓都沒有壓到任何起始時間；第 1 場進行時機器上同時在跑別的計算，第 2 場沒有。

  估計有多準，另外單用 `psi.js` 模擬了第 1 場那位受試者 60 場（不經瀏覽器）：顏色 α 1.96 ± 0.70（真值 2.0）、β 4.44 ± 0.82（真值 4.0）；
  聲音 α −1.60 ± 0.61（真值 −1.5）、β 3.34 ± 0.78（真值 3.0）。也就是 72 題後 α 的 SD 約 0.6–0.7，β 還粗而且平均偏高 0.3–0.4（往先驗的方向）。
  第 2 場顏色 α 差 1.5：那位受試者的 β 是 6，曲線平，同樣 72 題定出的中點本來就比較不準〔推論，沒有另外模擬這一組參數〕。

  聲音段實際用到 16–18 個不同的 |x|；最常出現的水準呈現 26–32 次，同一個波形最多播 5–6 次（第 1 版，6 個樣本輪用）。耳機檢查兩場都是 6/6。

![完整一場的例子（第 1 版頁面的第 2 場）](example_run.png)

只讀過、沒有執行的：

- `GRTv3_ada_EN.py`（開發環境沒有 PsychoPy）。它的值與小函式是用 `ast` 取出來執行的，整支程式沒有跑過；PsychoPy 怎麼畫字、畫十字、處理聲音是推論。
- Pavlovia：檔案在 GitLab 上，但執行網址還沒開（見最上面），沒有在 Pavlovia 上開過頁面。`jsPsychPavlovia` 那兩行與 `calib_pilot` 相同，這個資料夾沒有實際存過檔。
- 真的聲音輸出、延遲、其他瀏覽器（Firefox、Safari）、手機或平板（頁面需要實體鍵盤）。

## 需要研究者決定的事

已經定的（12-07）：每水準 3 個噪音樣本、隨機抽；要求有線耳機；要求英語母語；2 秒內作答（場次因此不超過約 29 分鐘）。

還沒定的：

1. **px/deg**：請看實驗機啟動時印的 `width_cm / dist_cm / res`；若不是 30 / 57 / 1024，改 `make_grt_calib_stimuli.py:72` 後重跑產生器。
2. 說明文字（實驗室原文）說標籤在顏色「underneath」，但程式把標籤畫在顏色**上方**（`GRTv3_ada_EN.py:2011-2012`，y 向上）。線上照原文與原版面，沒有改。
3. **2 秒從哪裡起算**：現在是從四個選項出現起算（選項的位置每題重排，選項出現之前受試者不知道該按哪個鍵）。如果要的是「提示項目一出現就能作答」，
   選項必須和提示項目同時出現，那會改掉試次的結構（實驗室是提示項目消失後才出選項），要另外決定。
4. **沒作答的題要不要補**：現在不補（每段固定 72 題，沒作答的題 Psi 少一筆資料）。要補的話場次長度就沒有上限。
5. 實驗室的 `GRTv3_ada_EN.py` 沒有改：它仍然不限時、每次呈現新混噪音、沒有這兩個是非題。線上與實驗室的數值在比對過之前不要當成同一個東西。
