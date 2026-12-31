# PROGRAM_MAP.md — 每支程式裡面有什麼（索引，按程式語言分開；細部在 `program_map/`）

2026-12-25。行號是用 `grep -n` 對現在的檔案抓的（提交 `4e9284f` 之後）。**改過檔案行號就會移**：每一段都附了可以搜尋的標記字串
（例如 `# --- Prepare to start Routine "task" ---`），行號對不上時用標記找。
這份只講「東西在哪、分成哪幾塊」；誰擁有哪個常數看 `ARCHITECTURE.md` §3，為什麼是這個值看 `DECISIONS.md`。

> **2026-12-31 之後多了四支程式，這份和 `program_map/` 還沒有寫到**（DECISIONS 55）：`GRTv3_retrocue_EN.py`、`SFT_WM_retrocue_EN.py`、
> `online/grt_retrocue/`、`online/sft_retrocue/`。它們的說明先看 `online/grt_retrocue/README.md` 與 `review/paper/retrocue_programs/`。
> 同一天 `snr_audio.py`、`sft_noise.py`、`snr_runtime.py` 加了噪音種類（`kind`）與只有噪音的提示聲；下面各份引用這些檔案的行號已對齊到新的位置，
> 但新增的函式與參數沒有寫進細部說明，檔頭寫的總行數也是舊的。

## 細部（每支程式一份，各自分開寫，2026-12-25）

這一頁只到「每個函式／段落在哪一行」。函式**裡面**的每一步、每個分支、設了哪些變數、畫什麼播什麼多久、寫哪些資料欄位，在 `program_map/`：

| 檔案 | 寫的是 | 行數 | 引用數 |
|---|---|---|---|
| `program_map/01_lab_SFT.md` | 實驗室 SFT：`SFT_WM_nochange_EN.py`、它用到的 `adaptive_vawm_EN.py`、`sft_noise.py` | 769 | 553 |
| `program_map/02_lab_GRT_cue.md` | 實驗室 GRT（有提示）：`GRTv3_ada_EN.py` | 1179 | 813 |
| `program_map/03_lab_GRT_nocue.md` | 實驗室 GRT（沒有提示）：`GRTv3_nocue_EN.py`，含和上一支的逐段差異 | 949 | 877 |
| `program_map/04_shared_python_modules.md` | 共用模組：`AGRT.py`、`snr_audio.py`、`snr_runtime.py`、`mouse_measures.py`、`audio_pick.py`、`agrt_setup.py` | 820 | 742 |
| `program_map/05_online_GRT_cue.md` | 線上 GRT（有提示）：`online/grt_calib/`、產生器、轉檔、測試用的模擬受試者 | 1020 | 1085 |
| `program_map/06_online_GRT_nocue.md` | 線上 GRT（沒有提示）：`online/grt_nocue/`、它的建置工具，含和上一支的逐段差異 | 858 | 838 |
| `program_map/07_online_SFT.md` | 線上 SFT：`online/sft_calib/`、`sft_main/`、產生器、轉檔、離線擬合 | 808 | 765 |
| `program_map/08_rust_wasm.md` | Rust 的兩個 WebAssembly 模組、建置、JavaScript 怎麼呼叫 | 813 | 645 |

- 行數與引用數是各份完成時回報的。放進來之前另外用一支腳本把其中 5413 個引用對過現在的檔案：沒有一個行號超出檔案範圍；另外隨機抽了 17 句和它引用的程式行並排讀過，都相符。**沒有**逐句人工核對全部內容。
- 02、03 裡單寫 `:123` 的是該份主檔的行號（各份開頭有說明）；05–08 的短檔名（`experiment.js`、`psi/lib.rs` 等）指哪個檔，也寫在各份開頭。
- 每份最後一節「看到但沒有動的地方」列了過時的註解、用不到的程式、看起來不一致的地方，附行號；**程式都沒有改**。
- 改過程式行號就會移。這 8 份是 2026-12-25 的紀錄，之後不逐次更新；要查現在的位置，用各段附的函式名或標記字串搜尋。

目錄：1 Python（1.1 實驗室程式 → 1.2 共用模組 → 1.3 工具）｜2 JavaScript（線上頁面）｜3 Rust（WebAssembly）｜4 R / Stan

---

## 1. Python

### 1.1 實驗室程式（在實驗機的 PsychoPy 裡跑）

#### `SFT_WM_nochange_EN.py`（474 行，手寫；小函式 + 最後一段把整場寫出來）

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 1–33 | 檔頭 | 說明、輸出檔名；`ROBOT`（`:31`，`--robot` 不開視窗自己作答）、`QUICK`（`:32`） |
| 37–51 | **設定** | `N_PER_LEVEL`（每層題數）、`P_MATCH`、`N_WARMUP`、`N_FILLER`、`FIT_KW`（擬合取樣）、`RT_MIN/MAX`、`N_BLOCKS`、`SETS_PER_BLOCK`、`PROBES_PER_SET`、`N_PRACTICE_SETS`、`RESP_WINDOW`、`OTHER_TARGETS_CHANGE`、`PROV_*`（另一個維度還沒校準時暫用的層級）、`SND_SNR_DB` |
| 59–66 | 匯入 | 從 `adaptive_vawm_EN.py` 拿層級、顏色函式、d′ 表、`fit_points`；`DPRIME`、`CONSONANTS`、亂數 |
| 70–101 | 開場（有 PsychoPy 時） | 選音訊裝置（`:78`）、受試者對話框（`:81`）、資料記錄器（`:87`）、噪音混合器（`:91`）、視窗（`:92`）、凝視點與三個色塊（`:93-98`）、聲音與鍵盤（`:99-101`） |
| 103 | `show(text)` | 顯示一頁文字，等空白鍵 |
| 110 | `present(draw, secs, play)` | 畫某樣東西持續幾秒，可同時播一個聲音；所有呈現都靠它 |
| 124 | `study(c1, c2, s1, s2)` | 學習階段：凝視點 0.3 → 左色塊 1 → 右色塊 1 → 聲音 1 → 聲音 2 |
| 134 | `resp_keys()` | 讀 y / n（按住與放開兩種事件都讀） |
| 139 | `probe_trial(col, snd)` | 探測：凝視點 0.3 → 色塊＋聲音 1 秒 → 等到 `RESP_WINDOW`；回傳（鍵, 反應時間） |
| 162 | `one_trial(...)` | 校準用：一次學習＋一次探測 |
| 167 | `feedback(text)` | 回饋文字 0.8 秒 |
| 171 | `record(row)` | 寫一列到 PsychoPy 的資料檔 |
| 176–211 | 機器人替身 | 同名函式的假版本：`show` 只印字、`study` 不做事、`one_trial`（`:199`）用模型模擬作答 |
| 213 | `snd_path(wav, *tag)` | 一次呈現的（要播的檔, 噪音種子） |
| 221 | `write_csv` | 寫純文字 csv |
| 233 | `foil_near` | 找 d′ 最接近的干擾子音 |
| 238 | `two_targets()` | 抽兩個目標顏色、兩個子音、兩位說話者 |
| 248 | **`run_calib_trial(...)`** | 一題校準：抽目標（`:250-255`）→ 探哪一個（`:256`）→ 顏色維度的探測（`:261-273`）或聲音維度的（`:274-287`）→ 三個聲音檔（`:288-290`）→ 跑一題（`:292`）→ 計分（`:293`）→ 回傳一列（`:294`） |
| 299 | **`calibrate(dim, log_rows)`** | 一段校準：排題（`:302-307`）→ 說明頁（`:310-319`）→ 固定的另一維度目標（`:320-326`）→ 暖身（`:328-332`）→ 正式 48 題（`:335-342`）→ 擬合（`:349-353`）→ 結果與警告（`:356-369`） |
| 373 | `make_study_set(calib)` | 主作業的一組：兩個目標＋各自的 H / L 干擾色與干擾音 |
| 396 | `COND` | 18 種探測代號 → （名稱, 用哪個顏色, 用哪個聲音） |
| 409 | `set_probes()` | 一組的 16 個探測（AA×4、單變各 2、雙變各 1），洗牌 |
| 420 | **`run_sets(...)`** | 跑幾組：做一組（`:422`）→ 學習（`:426`）→ 16 個探測逐一呈現、計分、寫檔（`:427-444`） |
| 448–474 | **整場** | 顏色校準（`:449`）→ 聲音校準（`:450`）→ 存校準結果（`:453`）→ 練習（`:462`）→ 6 個區塊（`:463-466`）→ 結束與存檔（`:467-474`） |

#### `GRTv3_ada_EN.py`（2953 行，PsychoPy Builder 產生後手改；有提示的 GRT）

Builder 的寫法：每個「routine」（畫面段落）都是同一個樣板：**準備**（`# --- Prepare to start Routine "X" ---`，設定這一題的內容）→
**逐幀迴圈**（`# --- Run Routine "X" ---`，每個元件一段 `# *名稱* updates`，決定這一幀要不要開始／結束）→ **結束**（`# --- Ending Routine "X" ---`，寫資料）。
手寫的部分塞在「準備」和「結束」裡（標記 `Run 'Begin Routine' code from …` / `Run 'End Routine' code from …`）。

最外層的函式：

| 行 | 函式 | 做什麼 |
|---|---|---|
| 92 | `showExpInfoDlg` | 受試者對話框 |
| 115 | `setupData` | 資料檔名與記錄器 |
| 161 | `setupLogging` | log 檔 |
| 196 | `setupWindow` | 視窗（`units='deg'`、灰底） |
| 250 | `setupDevices` | 鍵盤等裝置 |
| 286 | `pauseExperiment` | 暫停時的處理 |
| 343 | **`run`** | 整個實驗（下表） |
| 2830 | `savePartial` | 每題做完把到目前為止的資料寫到 `_partial.csv` |
| 2860 | `saveData` | 存完整檔，刪掉 partial |
| 2879 / 2913 | `endExperiment` / `quit` | 收尾 |
| 2939 | `if __name__ == '__main__'` | 依序呼叫上面幾個 |

`run()` 裡面，由上到下：

| 行 | 段落 | 內容 |
|---|---|---|
| 395–435 | 元件（一） | 歡迎頁（`:395`）、說明頁（`:411`，文字在 `:413`）、學習階段的開頭（`:428`） |
| 436–534 | **手寫：設定與題目計畫** | `REL_NAME`（`:439`）；主實驗的格子與分區塊（`:441-461`：每格 24 題提示正確 + 3×4 題提示錯誤，4 個區塊各 144）；校準計畫（`:463-469`，`_adapt_plan` `:467`）；練習題數與回饋秒數（`:471-473`）；**作答方式**（`:475-503`：`RESPONSE_MODE` `:485`、起動時限 `:486`、點擊範圍 `:491`、起始圈半徑 `:492`、提示延遲 `:493`、滑鼠練習題數 `:497`、各句提醒與說明文字 `:494-503`）；練習計畫（`:506-512`）；合成 `trial_plan`（`:514-516`）；滑鼠練習計畫（`:520-521`） |
| 529–560 | 顏色表 | 讀 `agrt_colour_lut.json`（`:529-534`）；`colour_for(arc)`（`:535`）弧長 → 色碼 |
| 561–748 | 元件（二） | 四角的色塊與聲音（`colorUR` `:564` 等）；提示用的框、項目、聲音（`:617-640`：`Cue` `:618`、`targetC` `:625`、`targetAudi` `:632`）；作答畫面的方盒圖、四個標籤、四個色塊（`:641-706`）；滑鼠（`:707`）；休息頁（`:709`） |
| 749–890 | 歡迎頁 routine | 逐幀 `:782`，結束 `:875` |
| 891–1002 | **手寫：Psi、聲音、遮蔽** | `OVERALL_ACC` `:903`、`LAPSE` `:904`、`SND_TOKEN` `:907`、`SNR_LIM` `:908`、`ITEM_SNR` `:911`、校準時另一維度固定的值 `:915-916`；聲音產生器 `snd` `:921`；遮蔽的設定 `:927-929`、`_mask_ref_rms` `:935`、`make_mask_noise` `:948`、遮蔽元件 `:961`；回饋文字與框 `:981-987`；起始圈與提示字 `:989-992`；**兩個 Psi** `agrt` `:994` |
| 1003–1140 | 說明頁 routine | 逐幀 `:1038`，結束 `:1132` |
| 1145 / 1162 | 試次迴圈 | 建立迴圈 `:1145`；`for thisTrial in trials:` `:1162` |

試次迴圈裡的一題（`:1162-2828`）：

| 行 | routine | 內容 |
|---|---|---|
| 1173–1671 | **study（學習）** | 準備 `:1182`：題號與階段（`:1183-1191`）→ 依階段決定兩個顏色、兩個 SNR（滑鼠練習 `:1194`、顏色校準 `:1203` 問 Psi、聲音校準 `:1211` 問 Psi）→ 混出四個聲音（`:1220-1222`）→ 四個位置與出現時刻（`:1226-1238`）→ 哪個角落放哪個項目、順序（`:1240-1245`）→ 設定元件（`:1247` 起）。逐幀 `:1311`：凝視點 `:1325`，四組「聲音＋色塊」`:1359-1573`。結束 `:1641`，寫學習的欄位 `:1649` |
| 1672–1831 | **mask（遮蔽）** | 逐幀 `:1700`（四角雜訊圖＋噪音 `maskAudi` `:1743`），結束 `:1804` |
| 1832–2086 | **cue（提示）** | 準備 `:1841`：提示的位置與內容（`:1842-1857`）、按住追蹤器（`:1859-1862`）。逐幀 `:1885`：**起始圈與等按住** `:1897-1922`；空框 `Cue` `:1925`；提示項目 `targetC` `:1959`；聲音 `targetAudi` `:1993`。結束 `:2055`，寫提示的欄位 `:2063-2076` |
| 2087–2441 | **task（作答畫面）** | 準備 `:2096`：位置（`:2097-2101`）、標籤（`:2103-2105`）、選項重排 `opt_perm`（`:2112`）、設定元件（`:2120-2136`）、拖曳追蹤器（`:2143-2146`）。逐幀 `:2167`：方盒 `:2181`、四個標籤 `:2201-2261`、四個色塊 `:2281-2341`、**作答** `key_resp_2` `:2361`（滑鼠 `:2381-2389`，鍵盤 `:2390-2398`）。結束 `:2434` |
| 2442–2623 | **作答之後**（手寫） | 位置 → 項目、判定結果（`:2443-2473`）→ 寫作答欄位（`:2475-2488`）→ 滑鼠軌跡與指標（`:2490-2516`，`measures_to_release` `:2494`）→ 聲音紀錄（`:2518`）→ 滑鼠練習的計分（`:2523-2528`）→ **Psi 更新**（`:2530-2547`）→ 校準最後一題算出主實驗的水準（`:2549-2572`）→ 滑鼠提醒（`:2574-2582`）→ **回饋**（`:2583-2606`）→ 主實驗只顯示提醒（`:2607-2613`） |
| 2624–2828 | **rest（休息頁）** | 準備 `:2633`：做完幾題 `n_done`（`:2634`）、各階段的訊息（`:2636-2676`）。逐幀 `:2701`，結束 `:2797`。**`thisExp.nextEntry()` `:2820`、`savePartial` `:2821`** |

#### `GRTv3_nocue_EN.py`（2599 行；上一支的複本，拿掉提示）

結構和 `GRTv3_ada_EN.py` 完全相同，只有下面幾處不一樣（其餘段落行號都往前移一些）：

| 行 | 段落 | 和原本的差別 |
|---|---|---|
| 12–23 | 檔頭 | 說明這一支是什麼 |
| 454–545 | 設定與題目計畫 | `N_PER_CELL = 36`（`:456`，沒有提示錯誤的題）；`MOUSE_INIT_LIMIT = None`（`:504`）；點擊範圍 4 × 4（`:511`）；提醒與說明文字（`:515-523`）；練習從 16 格抽 15 格（`:527-529`） |
| 638–666 | 元件 | 四個空框 `frameUR/UL/BL/BR`（`:638` 起），`FRAMES`（`:666`）；沒有 `Cue`、方盒圖、選項的標籤與色塊 |
| 1141 | 試次迴圈 | study `:1152-1650`、mask `:1651-1810` 和原本逐字相同 |
| 1811–1891 | **ready（等按住）** 取代 cue | 準備探測的顏色與聲音（`:1821-1834`）→ 起始圈、等到左鍵按在圈上（`:1850-1869`）→ 寫欄位，含 `procedure`（`:1875-1888`） |
| 1893–2085 | **task（作答畫面）** | `opt_perm = quad_content`（`:1913`）；四個框放到四角（`:1916-1917`）。逐幀 `:1948`：四個框＋探測方塊一起出現（`:1962-1974`）、探測的聲音（`:1976-2002`）、作答（`:2004` 起）。結束 `:2077`，停聲音 `:2085` |
| 2086–2269 | 作答之後 | 和原本相同的程式；回饋改成畫四個框＋粗框（`:2227-2245`） |
| 2270–2475 | rest | 訊息裡的「option」改成「corner」；`nextEntry` `:2466`、`savePartial` `:2467` |

### 1.2 共用模組（不含 PsychoPy）

#### `adaptive_vawm_EN.py`（714 行；SFT 的層級、顏色、聲音尺、校準擬合）

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 20–79 | `_ensure_user_site`、`adaptivesft_root`、`load_psi_module`、`load_full_package` | 找到並載入隔壁 repo 的 `adaptivesft` 套件 |
| 109–116 | **常數** | `LEVELS_COLOUR`、`LEVELS_AUDIO`、`H_TARG_DEFAULT`、`L_TARG_DEFAULT`、`CALIB_LINK`、`CALIB_BIAS`、`CALIB_PLATEAU` |
| 122–187 | 顏色 | `lab_to_rgb`、`is_in_gamut`、`lab_to_hex`、`delta_e`（ΔE76，`:164`）、`random_lab`、`random_target`（`:178`）、`find_colour_at`（`:187`，找距離剛好的顏色） |
| 204–252 | 聲音 | `load_dprime`（讀 d′ 表）、`audio_x`、`sound_file`、`foil_for`（`:228`，找干擾子音）、`feature_distance`、`foils_at_distance` |
| 260–324 | 單題 | `make_colour_trial`、`make_audio_trial`、`make_trial`、`score`、`false_alarm_rate` |
| 332–339 | 單位換算 | `to_model_units`、`from_model_units` |
| 345 | **`fit_points`** | 實驗用的校準擬合：擬合 → 取 L（50% 點）與 H（到頂 90%）→ 超出範圍時的處理 |
| 389 | `make_result` | 把結果整理成 dict |
| 407 / 471 | `PsiCalibrator` / `LNRMCalibrator` | 舊的逐題校準器（只有測試與除錯用） |
| 578–699 | 檔案與分析 | `save_calibration`、`read_calibration`、`write_blocks`、`vawm_to_dfp_rows`、`analyze_vawm` |

#### 其他模組

| 檔案 | 行 | 內容 |
|---|---|---|
| `AGRT.py`（596） | 75 | `agrtPsiObject`：一個 Psi。`__init__` `:81`（格點與先驗）、`update` `:140`（收一個答案、挑下一個水準）、`estimateLambda` `:160`、`estimateThreshold` `:163` |
| | 194 | `AGRTHandler`：包兩個 Psi（顏色、聲音）。`__init__` `:199`、`estimateLambda` `:372`、`estimateGRTintensities` `:377`（算主實驗的兩個水準）、`savePosterior` `:408` |
| | 432–539 | 原作者的執行函式（`RunAdaptiveBlock` 等），實驗沒有用 |
| `snr_audio.py`（398） | 142 | `_load_speech`（讀語音、對齊起點與音量）；`speech_shaped_noise` `:226`；`mix_components` `:247`；`mix_at_snr` `:276`；`realised_snr` `:285`；`new_seed` `:293`；`mix_at_snr_logged` `:298`；`render_at_snr` `:322`；`validate` `:337` |
| `snr_runtime.py`（278） | 61 | `SNRStimulus`：實驗中即時混音。`make` `:102`（一個聲音）、`make_many` `:157`、`drain_log` `:167`、`rebuild` `:200`（由種子重建） |
| `sft_noise.py`（162） | 42 | `seed_for`（種子規則）；`mix_components` `:88`；`mix` `:104`；`rebuild` `:114`；`NoiseMixer` `:121`（`render` `:130`） |
| `mouse_measures.py`（334） | 93 | `measures`：一條軌跡的指標（起動時間、停頓、偏離、面積、速度…）；`resample` `:167`；`time_normalise` `:179`；`to_target_frame` `:188`；`side_of` `:209`；`columns` `:221` |
| | 231 | `HoldTracker`：起始圈有沒有按住（`update` `:248`、`ready` `:268`、`ok` `:272`） |
| | 277 | `DragAnswer`：拖到選項、放開、點擊確認（`slot_at` `:296`、`update` `:302`、`drag_ok` `:319`）；`measures_to_release` `:324` |
| `audio_pick.py`（397） | 204 | `select_output_device`（選輸出裝置，優先耳機）；`setup_from_argv` `:261`；`list_output_devices` `:108`；`main` `:349`（單獨執行時列出裝置） |

### 1.3 工具（開發機上跑）

| 檔案 | 行 | 內容 |
|---|---|---|
| `online/make_grt_calib_stimuli.py`（551） | 63–117 | 線上才有的設定（版本、樣本數、作答時限、全螢幕、Prolific 完成碼）；要從實驗室程式讀的名稱清單（`CONSTANTS` 等） |
| | 124–236 | **讀實驗室程式而不執行它**：`lab_exec` `:143`（執行定義某些名稱的那幾行）、`lab_strings` `:164`（說明文字）、`component_kwargs` `:187`（元件的大小）、`load_agrt` `:201`、`lab_namespace` `:236` |
| | 270–339 | `mask_file` `:270`、`psi_wasm_sha256` `:294`、`adapt_text` `:307`（把說明文字改成線上的說法）、**`plan_static`** `:339`（題目表裡不含聲音的部分） |
| | 419 | **`main`**：混所有聲音 → 遮蔽 → 耳機檢查音 → 寫 `conditions.json` → 畫時間軸；`timeline_figure` `:511` |
| `online/make_grt_nocue_stimuli.py`（194） | 59–182 | 自己的 `adapt_text` `:59`、`plan_static` `:91`、`component_kwargs` `:115`、`timeline_figure` `:122`；`configured()` `:158`（換上自己的設定去跑上一支）；`copy_page_files` `:175`；`main` `:182` |
| `online/make_sft_calib_stimuli.py`（421） | 122–310 | `lab_constants` `:122`（讀 SFT 腳本的設定）、`two_targets` `:148`、`calib_trial` `:157`、`de_grid` `:206`、`study_set` `:213`、`check_resolve` `:235`、`set_probes` `:252`、`dfp_plan` `:260`、`dim_plan` `:284`、`main` `:310` |
| `online/pack_stimuli.py`（59） | 25 | `main`：把 `stim/` 的聲音包成 `bundles/*.json` |
| `online/check_pavlovia_deploy.py`（147） | 35–108 | `upload_list`、`write_manifest` `:56`、`check_local` `:78`、`describe` `:94`、`main` `:108`（逐檔比對 Pavlovia 上的檔） |
| `online/pavlovia_to_grt_calib_csv.py`（384） | 45–183 | `DESIGNS` `:45`、欄位清單 `:50` / `:62`、`replay` `:100`（整場用 `AGRT.py` 重跑）、`plot` `:148`、**`convert`** `:183` |
| `online/pavlovia_to_sft_calib_csv.py`（252） | 51–179 | `nearest`、`resolve_set` `:60`、`convert_fits` `:75`、`convert_main` `:110`、`convert` `:179` |
| `online/fit_sft_calib.py`（109） | 39–61 | `lab_header`、`fit_dim` `:61`（離線用 PyMC 擬合線上的校準檔） |
| `online/build_wasm.py`（66） | | 編譯兩個 Rust 模組並寫進 js 檔 |
| `analyze/`（28 檔）、`tests/`（19 檔）、`push_data.py` | | 分析、測試、把資料推到私有 repo |

---

## 2. JavaScript（線上頁面，在受試者的瀏覽器裡跑）

每個專案的資料夾：`index.html`（載入函式庫與樣式）、`experiment.js`（實驗本身）、`conditions.json`（題目表，由產生器寫）、`js/`（jsPsych 7.3.4）、`bundles/`（聲音）。

#### `online/grt_calib/experiment.js`（826 行；有提示的 GRT 校準）

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 1–37 | 檔頭、網址參數 | `skipcheck`、`maxtrials`、`speed`、`order_seed` |
| 38–50 | Prolific | 讀三個參數；離開頁面時不再詢問的處理 |
| 52 / 66 / 74 / 83 | `fatal`、`loadJson`、`makeRng`、`participantId` | 錯誤頁、讀檔、可重現的亂數、頁面自己產生的編號 |
| 92–145 | 啟動 | 建立 jsPsych（`:96`）、載入 `conditions.json`（`:120`）與聲音包（`:125`）、檢查檔案齊全（`:141-144`） |
| 146–177 | 兩個 Psi | 照題目表建立，並核對和實驗室的格點相同（`:156`）；序位計畫（`:172`） |
| 178–252 | 全螢幕與縮放 | `zoomSeen` `:193`、`zoomBad` `:199`、`showCover` `:208`（蓋板）、`guardCheck` `:219`、`armGuard` `:233`、擋快捷鍵 `:244` |
| 253–288 | 每題上傳 | `saverReady` `:266`、`saveNow` `:271` |
| 289–310 | Prolific 返回 | 做完後導回（`:297`）、提早結束 `endEarly` `:302` |
| 311–329 | 聲音樣本 | `take` `:318`（一題內不重複抽樣本）、`levelOf` `:326`、`buffer` `:328`（解碼） |
| 331 | **`prepareTrial(phase, n)`** | 一題的內容：水準（問 Psi）、目標項目、四個項目的聲音與顏色、哪個角落放什麼、順序、遮蔽、提示、探測的聲音、選項重排 |
| 378 | **`runTrialNow(el, s, done)`** | 把一題畫到螢幕上，裡面再分： |
| | 379–418 | 度數換像素（`:382`）、建立所有畫面元素（凝視點、四個色塊、遮蔽、提示框、選項、回饋框、起始圈） |
| | 421–438 | 排時間表 `ev`（凝視點、四個項目、遮蔽、提示）與聲音表 |
| | 444 | `loop(ts)`：每一幀檢查時間表，該出現的就出現 |
| | 461–468 | 解碼聲音後起跑（畫面與聲音用同一個起點） |
| | 491 | `startHold()`：起始圈出現，開始聽滑鼠（`onDown` `:495`、`onUp` `:504`、`onMove` `:516`） |
| | 532 | `maybeCue()`：時間到而且按住了，才出現提示項目 |
| | 544 | `startTask()`：出現四個選項，開始記錄軌跡，開始 3 秒時限（`:564`） |
| | 571 | `clickOption(e)`：點在哪個選項上 |
| | 580 | **`answered(info)`**：計分（`:590-599`）→ Psi 更新（`:600-614`）→ 回饋（`:615-624`）→ 這一題的資料列（`:626-661`）→ 最後一題算主實驗水準（`:662-671`） |
| | 674 | `finish()`：清畫面，把資料交給 jsPsych |
| 683 | `GrtWmTrial` | 把上面包成一個 jsPsych 步驟 |
| 690–819 | **整場** | 歡迎頁 `:699` → 全螢幕頁 `:705` → 是非題 `:740` 起 → 滑鼠檢查 `:755` → 耳機檢查 `:776` → 說明 `:802` → 滑鼠練習 `:805` → 顏色校準 `:807` → 休息 `:808` → 聲音校準 `:809` → 存檔 `:812-814` → 結束頁 `:816` |

#### `online/grt_nocue/experiment.js`（833 行；沒有提示的）

和上一支同樣的結構，行號略有不同；不一樣的地方：

| 行 | 名稱 | 差別 |
|---|---|---|
| 343 | `prepareTrial` | `opt_perm = quad_content`（`:385`），沒有選項重排 |
| 392 | `runTrialNow` | 元素改成探測方塊（`:419`）＋四個空框（`:420`）；時間表在遮蔽結束時只排起始圈（`:441`） |
| 499 | `startHold()` | 同上一支 |
| 539 | **`maybeProbe()`** 取代 `maybeCue()` | 按住就排入作答畫面，沒有提示項目那 1 秒 |
| 550 | `startTask()` | 出現探測方塊＋四個框，同時播探測的聲音（`:552`） |
| 578 / 587 / 681 | `clickOption`、`answered`、`finish` | 計分程式相同；回饋時收掉探測方塊；資料多 `procedure`（`:635`） |
| 697–826 | 整場 | 相同（歡迎 `:706`、全螢幕 `:712`、是非題 `:747`、滑鼠檢查 `:762`、說明 `:809`、三段試次 `:812-816`、存檔 `:821`） |

#### `online/sft_calib/experiment.js`（619 行；`sft_main/` 是它的複本）

SFT 的頁面不是「一個函式畫一題」，而是把一題拆成好幾個 jsPsych 小步驟排進時間表。

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 62–76 | 網址參數、Prolific | `maxtrials`、`maxsets`、`speed`、`levels`、`order_seed` |
| 83 / 95 / 102 / 110 | `fatal`、`loadJson`、`shuffled`、`participantId` | |
| 118 | `SftProbePlugin` | 探測這一步：一個色塊＋一個聲音，從出現起收 y / n |
| 143 | `SftWaitPlugin` | 等蓋板消失才往下的一步 |
| 181–221 | 啟動 | 載入題目表與聲音（`:181`）；兩段校準的題目 `blocks`（`:199`）；主作業的組 `dfpSets`（`:208`）；檢查檔案齊全（`:211-213`） |
| 222–235 | 顯示環境 | 記錄色彩相關的瀏覽器資訊 |
| 236–322 | 全螢幕與縮放 | `zoomSeen` `:260`、`zoomBad` `:266`、`showCover` `:274`、`guardCheck` `:285`、`armGuard` `:299`、`hold` `:321` |
| 323–363 | 每題上傳 | `saverReady` `:337`、`saveNow` `:342`、`stampRow` `:360` |
| 364–378 | Prolific 返回 | `endEarly` `:377` |
| 379–458 | 開場的頁面 | `page` `:384`、`still` `:385`；全螢幕頁（`:395`）；是非題（`ask` `:428`）；耳機檢查 |
| 460 | **`pushTrial(t, k, feedback)`** | 把一題校準排進時間表：等待 → 凝視點 → 色塊 1 → 色塊 2 → 聲音 1 → 聲音 2 → 探測 →（回饋） |
| 488 | **`runFit(dim)`** | 一段校準做完，在頁面上擬合（呼叫 WebAssembly） |
| 508 | `pushFit(dim)` | 「計算中」這一步 |
| 510–526 | 兩段校準 | 每段：說明頁（`:513`）→ 暖身 → 正式 → 擬合 |
| 527–610 | 主作業（只有 `sft_main`） | `nearest` `:536`、`resolveSet` `:537`（照這個人的 H / L 選顏色與干擾音）、`resolved` `:548`、`pushSet` `:560`（一組：學習＋16 個探測） |
| 611–619 | 存檔與結束 | `jsPsych.run` `:618` |

#### 小檔

| 檔案 | 內容 |
|---|---|
| `online/grt_calib/psi.js`（140） | `Psi` 類別（`:58` 起）：`nextIntensity`、`update`、`estimateLambda`、`estimateThreshold`，實際計算都交給 WebAssembly；`makeDimension` `:111`；`grtIntensities` `:124`；編譯好的模組嵌在 `:44`（`WASM_B64`，不要手改） |
| `online/sft_calib/js/sft_fit.js`（137） | `pointsFromSummary` `:40`（由擬合摘要算 H / L 與警告）；`load` `:71`；`fitRaw` `:94`；`logp` `:113`；`fitPoints` `:122` |
| `online/grt_calib_browser_test.js`（323） | 測試用：`answer(task)` `:67`（模擬受試者）、`glide` `:76`（移動滑鼠）、`serve` `:84`（本機伺服器）、`failures` `:97`、主迴圈（按住起始圈、拖到選項、點擊） |
| `online/sft_calib_browser_test.js`（185） | 同上，SFT 版（按 y / n） |

---

## 3. Rust（編譯成 WebAssembly，給線上頁面做計算）

#### `online/grt_calib_psi_wasm/src/lib.rs`（371 行；Psi）

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 23–89 | 數學 | `centre`、`tail`、`norm_cdf` `:50`、`erf` `:59`、`erfinv` `:66`、`linspace` `:89` |
| 96 / 101 | `marginal_lapse`、`beta_range` | Psi 的參數範圍 |
| 108 / 124 | `struct Psi` 與 `impl Psi` | `new`（格點、先驗）、`update`（收答案、算後驗、挑下一個水準）、`estimate_lambda`、`estimate_threshold` |
| 242–340 | 給 JavaScript 呼叫的入口 | `psi_new` `:252`、`psi_update` `:261`、`psi_next_index` `:266`、`psi_estimate_lambda` `:305`、`psi_estimate_threshold` `:310` 等 |

#### `online/sft_fit_wasm/src/lib.rs`（427 行；SFT 校準擬合）

| 行 | 名稱 | 做什麼 |
|---|---|---|
| 47 / 86 | `struct Model` 與 `impl Model` | `new`（資料）、`constrain`、`init`、`logp_grad`（對數機率與梯度） |
| 157 / 163 | 接取樣器的介面 | `HasDims`、`CpuLogpFunc` |
| 184–203 | `FitSettings`、`Fit`、**`sample`** `:203` | 跑取樣（nuts-rs） |
| 245–290 | 摘要 | `percentile`、`median`、`split_rhat` `:266`、`summarise` `:290`（算 50% 點與到頂點） |
| 319–373 | 給 JavaScript 呼叫的入口 | `sft_alloc`、`sft_free`、`sft_fit` `:338`、`sft_draws_ptr`、`sft_logp` `:373` |

---

## 4. R / Stan（隔壁的 `adaptiveSFT` repo）

模型的原始版本（R 腳本與 `.stan` 檔，共 6 個）。Python 套件 `adaptivesft/`（9 個檔）是從它移植的，實驗只用 Python 這一份；
R / Stan 留著對照。細節見 `../adaptiveSFT/README.md`。
