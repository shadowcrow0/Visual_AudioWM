# ARCHITECTURE.md — 系統架構、耦合規則、後續更新方法

2026-11-17。給之後任何人或任何模型：**改東西之前先讀這份，不要讀整個 repo**。
原則：一份程式只有一份來源；參數只定義一次；UI／受試者體驗不因重構而變；能不讀的大檔不讀。

---

## 1. 三個 repo、各自的角色

```
   Visual_AudioWM（私有，主開發）          adaptiveSFT（私有，模型套件）        VAWM_run（公開，實驗機用的快照）
   ─────────────────────────────         ──────────────────────────         ────────────────────────────────
   實驗腳本、刺激、校準邏輯、文件          LNRM 擬合、反解 H/L、SIC、DDM       Visual_AudioWM/ 的執行檔 + adaptiveSFT/ 套件
   受試者資料 data/（只放這裡）            scripts/ 檢定力掃描（研發用）       數字開頭的 .bat、README、RUN_ON_*.md
   review/ 決策與查核筆記                  tests/                              ⚠ 永遠不放 data/；永遠由 make_run_bundle.py 產生，不手改
```

VAWM_run 的內容 = `make_run_bundle.py --repo <VAWM_run>` 的輸出。要改實驗機上的檔案，改 Visual_AudioWM 再重打包；.bat 與 README 例外（它們只住在 VAWM_run）。

## 2. 執行層的檔案與相依（只有這些會在實驗機上跑）

```
   SFT 實驗                                          GRT 實驗
   ──────────────────────────────────────────       ───────────────────────────────────────────
   SFT_WM_nochange_EN.py   流程（校準→練習→主實驗）     GRTv3_ada_EN.py            Builder 單檔（main）
         │                                                 │ 或 GRTv3_ada_modular.py + grtv3/（branch modular）
         ├─> adaptive_vawm_EN.py   校準邏輯、常數、d′ 表     ├─> AGRT.py             兩個 Psi（numpy/scipy）
         │        └─> adaptiveSFT  fit_lnrm_v2、反解       ├─> snr_audio.py         即時混噪音
         ├─> audio_pick.py        選輸出裝置               │     └─> snr_runtime.py
         ├─> sft_noise.py         每次呈現即時混噪音        ├─> agrt_colour_lut.json 顏色弧長表
         │     └─> snr_audio.py（讀寫 wav、輸出位準）      └─> audio_pick.py
         └─> stimuli/consonant_dprime.csv、T??_*3.wav
   sound_perception_EN.py  純知覺測試 ─> adaptive_vawm_EN、stimuli/sound_pairs.csv
   debug_adaptivesft_EN.py 全鏈診斷   ─> adaptive_vawm_EN、audio_pick（exit code 1 = 有問題）
```

相依方向只能往下：腳本 → `adaptive_vawm_EN` → `adaptiveSFT`；腳本 → `audio_pick`。**`adaptive_vawm_EN` 不得 import 任何實驗腳本或 PsychoPy**（它在沒有 PsychoPy 的機器上要能測）。

## 3. 唯一來源表（Single source of truth）— 改數字只能改這一格

| 東西 | 唯一定義處 | 誰讀它 |
|---|---|---|
| 顏色／聲音校準水準 `LEVELS_COLOUR` / `LEVELS_AUDIO`（顏色 [8,14,20,28,45,70]，DECISIONS 23、25） | `adaptive_vawm_EN.py` | SFT 腳本（import）、純知覺測試、debug |
| 校準模型與規則 `CALIB_LINK` (ogival) / `CALIB_BIAS` (b₀) / `CALIB_PLATEAU` (.9)；L = 50% 點、H = 到頂點 | `adaptive_vawm_EN.py`（`fit_points`） | SFT 腳本 `fit_calibration`（DECISIONS 25） |
| Houpt 漂移差目標 `H_TARG_DEFAULT` / `L_TARG_DEFAULT`（8.0 / 1.3） | `adaptive_vawm_EN.py` | 只有 `LNRMCalibrator`（R 對齊測試、debug），實驗不用 |
| 聲音軸（每對子音的 d′） | `stimuli/consonant_dprime.csv` ← `make_sound_pairs.py` ← `consonant_distance.py`（離線） | `adaptive_vawm_EN.load_dprime`；實驗只讀 csv |
| 純知覺測試的 80 對 | `stimuli/sound_pairs.csv` ← `make_sound_pairs.py` | `sound_perception_EN.py` |
| 顏色弧長 → hex | `agrt_colour_lut.json` ← `agrt_setup.py`（離線，需 colour-science） | GRT 腳本、`grtv3/colour.py` |
| 語音 token 鍵名 `'bi'` | `snr_audio.SPEECH_FILES` | `snr_runtime` 預設、GRT 腳本的 `SND_TOKEN`、`grtv3/config.py` |
| SFT 的試次結構（探測比例、區塊數、反應窗）、`SND_SNR_DB`（整場 SNR，None = 乾淨） | `SFT_WM_nochange_EN.py` 檔頭 36–60 行 | 只有它自己 |
| 噪音種子規則 `seed_for(phase, 試次, slot)`，探測另一個種子 | `sft_noise.py` docstring | SFT 腳本 `snd_path`、`sound_perception_EN.py` |
| GRT 的常數（Builder 版） | `GRTv3_ada_EN.py` 436–522、905–928 行 | 只有它自己（modular 版在 `grtv3/config.py`） |
| GRT 怎麼作答（`RESPONSE_MODE` 'mouse' / 'keys'）、起動時限 `MOUSE_INIT_LIMIT`、起始圈半徑與提醒文字（`MOUSE_START_RADIUS`、`MOUSE_HOLD_*`、`MOUSE_DRAG_TEXT`）、滑鼠練習題數 `N_MOUSE_PRACTICE`、滑鼠版的說明文字 | `GRTv3_ada_EN.py` 檔頭常數區（`FEEDBACK_SEC` 之後） | 它自己、`online/make_grt_calib_stimuli.py`（用 ast 讀） |
| GRT「沒有提示」的做法（DECISIONS 46）：流程、常數、說明文字 | `GRTv3_nocue_EN.py`（由 `GRTv3_ada_EN.py` 改寫，**之後兩支分開維護**，改一支不會動到另一支） | 只有它自己；線上的 `online/make_grt_nocue_stimuli.py` 從它讀常數與文字 |
| 線上 `grt_nocue` 的頁面程式 | `online/grt_nocue/experiment.js`（自己的原始檔）；`psi.js`、`index.html`、`js/` 是 `online/grt_calib/` 的複製品，由產生器複製 | `tests/test_grt_nocue_plan.py` 檢查複製品相同 |
| GRT 的 retro-cue 做法（DECISIONS 55）：提示的比例 `CUE_MIX`、時間 `CUE_DUR` / `CUE_GAP`、形狀 `SHAPES`、探測的樣子 `PROBE_FORM` / `PREMAIN_PROBE_FORM`、每格題數 `N_PER_CELL` | `GRTv3_retrocue_EN.py`（由 `GRTv3_nocue_EN.py` 改寫，之後分開維護） | 只有它自己；線上的 `online/make_grt_retrocue_stimuli.py` 從它讀常數與文字 |
| SFT 的 retro-cue 做法（DECISIONS 55）：`CUE_DUR`、`CUE_MIX`、`PROBE_FORM`、`SHAPES`、`CUE_COLOUR` | `SFT_WM_retrocue_EN.py` 檔頭（由 `SFT_WM_nochange_EN.py` 改寫，之後分開維護；校準仍用 `adaptive_vawm_EN.py`） | 只有它自己；線上的 `online/make_sft_retrocue_stimuli.py` |
| 噪音的種類 `NOISE_KINDS`（平穩 / 起伏）、起伏的頻率 `PULSE_HZ` 與深度 `PULSE_DEPTH`、只有噪音的提示聲 `noise_alone` | `snr_audio.py`（`sft_noise.py` 與 `snr_runtime.py` 轉用） | 兩支 retro-cue 程式與它們的線上產生器；其他程式一律是平穩的，輸出和以前逐位元相同 |
| 線上 `grt_retrocue` 的頁面程式 | `online/grt_retrocue/experiment.js`（自己的原始檔，校準之後接練習與主實驗）；`psi.js`、`index.html`、`js/` 是 `online/grt_calib/` 的複製品 | `tests/test_grt_retrocue_plan.py` 檢查複製品相同 |
| 線上兩個計算模組的原始碼（GRT 的 Psi、SFT 的校準擬合，WebAssembly） | `online/grt_calib_psi_wasm/src/lib.rs`、`online/sft_fit_wasm/src/lib.rs` | `online/build_wasm.py` 編譯；Psi 寫進 `online/grt_calib/psi.js`，擬合寫成 `online/sft_fit_wasm/sft_fit.wasm`，再由 `online/make_sft_calib_stimuli.py` 以 base64 寫進兩個線上 SFT 專案的 `js/sft_fit_wasm.js`（DECISIONS 42） |
| 滑鼠軌跡的指標怎麼算（起動時間、停頓、猶豫時間、MAD、AUC…）與門檻 | `mouse_measures.py` | `GRTv3_ada_EN.py`（每題算）、`online/pavlovia_to_grt_calib_csv.py`（轉檔時算） |
| 實驗機的 PsychoPy 路徑 | `VAWM_run/_env.bat` | 所有 .bat |
| 資料推到哪個 repo、哪些檔會被推（`PRIVATE`、`KEEP`、`SKIP_PREFIX`） | `push_data.py` 44–49 行 | 操作指引 `RUN_ON_*.md`、`VAWM_run` 的 .bat（每場結束後呼叫） |
| 每個數字為什麼是這個值 | `DECISIONS.md` | 人 |

同一個值出現在第二個地方 = bug。新增常數時先問：它屬於上表哪一列？

## 4. 已排除的高耦合（2026-11-17 這次做的）

| 之前 | 問題 | 現在 |
|---|---|---|
| 每支腳本有 zh / `_EN` 兩份（7 對、~9000 行） | 每個修改要做兩次；AST 比對證實只差 print/raise 的語言 | 只留 `_EN`（實驗機跑的那份）；zh 版凍結在 `archive/zh_comments/` |
| `LEVELS_*`、`H_TARG`/`L_TARG` 在 SFT 腳本與 `adaptive_vawm` 各定義一次 | 改一邊忘另一邊 | SFT 腳本 import |
| 舊流程 `VAWM_nobox.py`(7462 行)+`VAWM_calibrate`+`make_adaptive_blocks`+`make_simple_psyexp`+`*.psyexp`+`generate_trials.py` 留在根目錄 | 讀 repo 時被當成現行程式；佔 token | 移到 `archive/legacy_vawm_nobox/`；bundle 不再帶 `generate_trials.py` |
| 11 個 .bat 各自寫死 PsychoPy 路徑 | 換機器要改 11 處 | `_env.bat` 一處 |
| `debug_adaptivesft_EN.py` 永遠回傳 0 | 批次檔分不出成敗 | 有 ✘ 就 exit 1 |
| 聲音軸是 `generate_trials.CONFUSION_DATA` 的對數 | 不是單位、把 voicing 對排最遠 | d′ 表（DECISIONS 21） |

## 5. 還存在、刻意不動的耦合（動了風險大於收益）

- `GRTv3_ada_EN.py` 是 Builder 輸出的 2748 行單檔。**不要在 main 上重構它**；要模組化的版本在 branch `modular`（`grtv3/`），等實驗機驗過再合併。
- `adaptive_vawm_EN.py` 裡的 `write_blocks` / `CSV_COLUMNS` 與 `stimuli/practice.csv` 只服務舊流程，但有測試覆蓋；留著不礙事。
- `adaptiveSFT` 有 `models.py`（v1）與 `models_v2.py`：**實驗用 v2**（`fit_lnrm_v2`，pm.LogNormal）；v1 給 `scripts/` 的模擬與 R 對照用。不要把 v1 刪掉，也不要在實驗裡用它。
- `AGRT.py` 是第三方（GPL），只打過一個 scipy 相容補丁；不要改它，要擴充就在外面包（`grtv3/calibration.py` 就是這樣做）。

## 6. 之後要改東西的標準流程（給任何模型）

```
   1 讀：CLAUDE.md（規則）→ 本檔 §3 找到唯一來源 → DECISIONS.md 對應那一條（為什麼是這個值）
   2 改：只改唯一來源那一格；UI 文字不動（除非任務就是改文字）
   3 驗：pytest tests/                 （Visual_AudioWM；2026-12 起 181 個、含無頭瀏覽器，全部約 17 分鐘——
                                        哪些先跑、哪些丟背景、環境怎麼裝，見 CLAUDE.md「Workflow」的表）
          pytest tests/test_grtv3.py    （branch modular）
          python -m py_compile <改過的 .py>   （有 PsychoPy 的檔案這裡只能編譯，不能跑——要說清楚）
   4 記：DECISIONS.md 加一條（決定 / 為什麼 / 在哪），不要改舊條目的內容
   5 包：python make_run_bundle.py --repo <VAWM_run 的 checkout> → 在 VAWM_run commit + push
   6 推：Visual_AudioWM 的 main 與工作分支；改到 grtv3/ 或共用模組時把 main 合進 modular
```

工作流程的輔助檔在 `.claude/`（2026-12-25 加）：`settings.json` 有一個 hook，用編輯工具改完 `.py` / `.js` 之後自動檢查語法（只檢查語法，不會執行；用指令列改檔時不會觸發）；
`skills/procedure`（把論文的流程段落對著現行程式重寫，結果存 `review/paper/generated/`）、`skills/wrap-up`（收尾清單：檔案路徑、跑過什麼、沒跑什麼、留給研究者的步驟）、`skills/eli5`。

線上版（`online/`）另有產生、打包、清單、推上 Pavlovia 的步驟，寫在 `online/CLAUDE.md`（處理 `online/` 的檔案時才會載入；2026-12-22 從根目錄的 CLAUDE.md 搬過去）。

## 7. 寫程式的規則

1. **一份來源**：不開 zh/EN 分支、不複製檔案改幾行。語言差異用字串表（`grtv3/text_en.py` 的做法）。
2. **新常數先進 §3 的表**，再寫程式。
3. **純邏輯與 PsychoPy 分層**：計畫、計分、尺度、擬合包裝不 import psychopy，放可測的模組；PsychoPy 只出現在流程檔與 `display` 層。
4. **資料欄位名是介面**：`outcome / is_correct / rt / phase / x / adapt_x / audio_device / snd_*` 等名稱不改；新增欄位可以，刪改要同時改分析腳本並記 DECISIONS。
5. **UI 不變**：受試者看到的文字、按鍵、時序、回饋是研究設計的一部分；重構不得改動，改動要走 DECISIONS。
6. **錯誤要出聲**：找不到檔案、超出範圍、裝置開不了 → 丟錯或印清楚的 ✘ 並 exit 1；不要悄悄退回預設值（`colour_for` 丟錯而不是截掉，就是這個意思）。
7. **註解寫為什麼**，中英皆可；特別是「試過更簡單的做法、為何不行」要留著。
8. **資料不進公開 repo**：`data/` 只在 Visual_AudioWM；VAWM_run 的 `.gitignore` 擋 data，但人為 `git add -f` 擋不住——不要。
9. **archive/ 是凍結區**：不改、不打包、不 import（例外：`consonant_distance.py` 讀 `archive/legacy_vawm_nobox/generate_trials.py` 的舊次數表，只為了 `confusion` 這個對照指標）。
10. commit 訊息說「改了什麼、為什麼」，不放模型名稱。

## 8. Token 預算：做什麼任務讀哪些檔（不要讀的也列出來）

`practice/` 是研究者練習改程式的地方：題庫與工具在那裡，改的是 `practice/work/` 的複本，不是執行層的檔案；不打包、不被任何實驗程式匯入（`practice/README.md`，DECISIONS 50）。

要找「某個函式或段落在哪一行、裡面做什麼」：先看 `PROGRAM_MAP.md`（每支程式的段落與行號），再看 `program_map/` 裡那一支的細部（2026-12-25 的紀錄；行號對不上時用函式名搜尋）。不要為了找位置把長的實驗室腳本整支讀進來。

| 任務 | 讀 | 不要讀 |
|---|---|---|
| 改 SFT 的試次數／比例／反應窗 | `SFT_WM_nochange_EN.py` 1–60 行、DECISIONS 14–18 | 其餘 400 行 |
| 改校準水準／規則 | `adaptive_vawm_EN.py` 105–120 行與 `fit_points`、DECISIONS 23、25 | `LNRMCalibrator` 內部（R 對齊用） |
| 改聲音軸 | `make_sound_pairs.py`、`consonant_distance.py` 的 docstring、`review/GRT擬合MN_B路線_D2.md` §4 | 擬合細節 |
| 聲音裝置問題 | `audio_pick.py` 檔頭 docstring、`_env.bat` | 其他 |
| SFT 噪音／SNR／種子 | `sft_noise.py` docstring、DECISIONS 24 | `snr_audio.py` 內部（它只借 wav 讀寫與位準常數） |
| 擬合不收斂／點找不到 | `adaptivesft/salience.py` `find_points`、`models_v2.py`（`bias`）、DECISIONS 25 | `models.py`（v1）、`find_salience`（Houpt 對齊） |
| GRT 流程 | branch modular 的 `grtv3/session.py`（200 行）與 `review/GRTv3_ada_模組化.md` 的對照表 | `GRTv3_ada_EN.py` 全文（2818 行）——用 grep 定位行號即可 |
| 寫論文方法 | `review/paper_draft_sound_scale_EN.md`、`論文規格書_聲音軸.md` | 其他 review 筆記（它們是 dated records） |
| 任何事 | — | `archive/`、`review/papers/*.pdf`（除非任務是查原文）、`data/*.psydat` |

grep 比讀全文便宜：`grep -n "^[A-Z_]* *=" SFT_WM_nochange_EN.py` 就能列出所有旋鈕。

## 9. 分支

```
   main                                    現行；實驗機用的就是這裡打包出去的
   claude/grtv3-ada-adaptivesft-feasibility-btx6w8   工作分支，與 main 等價（每次 push 兩邊都推）
   modular                                 GRTv3_ada 的 grtv3/ 套件版；main 定期合進來；驗過再反向合併
```

## 10. 線上版（online/）

`online/snr_pilot/` 是純知覺子音測驗的 jsPsych 版，給 Pavlovia 用來選 SNR（DECISIONS 24）。刺激由 `online/make_snr_pilot_stimuli.py` 用 `sft_noise` 預先混好（同一套 seed），瀏覽器只播檔案；`online/pavlovia_to_perception_csv.py` 把 Pavlovia 的資料轉回 `data/<id>_sound_perception_dprime_snr<dB>.csv`，分析腳本不用改。不是主實驗的替代品（RT 精度、環境不可控）。改試次設計要同時改 `sound_perception_EN.py` 與 `experiment.js`；這是刻意的兩份，因為語言不同。

`online/calib_pilot/` 是「聲音校準前測」的試作（單一 SNR +6 dB、216 題不同 + 108 題相同、題目依頻譜圖差別鋪開；`online/make_calib_pilot_stimuli.py` 產生，讀 `analyze/out/acoustic_scale_pairs.csv`）。它是提案的試作，不是實驗的一部分：實驗主程式沒有因它改動，要不要採用見 `review/evaluation_2026-11-24_current_vs_proposed_sound_scale.md` §7。`online/snr_pilot/` 保持原樣（WEB01 的資料出自它）；兩者共用 `pack_stimuli.py` 與 `pavlovia_to_perception_csv.py`。

線上 SFT 有兩個專案資料夾（DECISIONS 42），由 `online/make_sft_calib_stimuli.py` 一次產生：`online/sft_calib/`（只有校準：兩段校準各自做完就在頁面上擬合並記下 L / H，然後結束；Pavlovia `LoraC/sft_calib`）與 `online/sft_main/`（正式：同樣的校準與擬合，再接主作業，用每個人自己的 L / H；`LoraC/sft_main`）。網頁程式只有一份：`experiment.js`、`index.html`、`js/` 的原始檔在 `sft_calib/`，產生器複製到 `sft_main/`，不要改複製品；兩邊的差別只在 `conditions.json` 有沒有 `dfp`。轉檔 `online/pavlovia_to_sft_calib_csv.py` 依資料的 `design` 欄讀對應的題目表。線上 GRT 只有校準（`online/grt_calib/`）。三個線上專案都要求全螢幕、不允許縮放、每題上傳，並可以接 Prolific（完成碼放在兩支產生器的 `PROLIFIC_COMPLETION_CODE`，設定步驟在 `online/PROLIFIC.md`；DECISIONS 40、43）。

線上 GRT 也有兩個專案資料夾（DECISIONS 46），但關係不同：`online/grt_calib/`（原本的做法）和 `online/grt_nocue/`（沒有提示的做法）是**兩支頁面程式**，各有自己的 `experiment.js` 與實驗室腳本（`GRTv3_ada_EN.py` / `GRTv3_nocue_EN.py`）。共用的是建置程式（`online/make_grt_nocue_stimuli.py` 用自己的設定跑 `make_grt_calib_stimuli.py`）、`psi.js` / `index.html` / `js/`（複製）、轉檔程式（看 `design`）與瀏覽器驅動程式（`--dir=grt_nocue`）。說明在 `online/grt_nocue/README.md`。第三個是 `online/grt_retrocue/`（DECISIONS 55；`GRTv3_retrocue_EN.py`）：同樣共用建置程式、複製品、轉檔程式與驅動程式（`--dir=grt_retrocue`），自己的 `experiment.js`；它多做的聲音（每個水準的起伏噪音版、提示用的噪音）掛在 `make_grt_calib_stimuli.py` 的 `EXTRA_SOUNDS` 上，另外兩個專案沒有設、輸出不變。說明在 `online/grt_retrocue/README.md`。線上 SFT 的 retro-cue 版在 `online/sft_retrocue/`（`online/make_sft_retrocue_stimuli.py`、`online/pavlovia_to_sft_retrocue_csv.py`）。

上傳到 Pavlovia 之後用 `online/check_pavlovia_deploy.py <帳號> <實驗名>` 逐檔比對（大小與 SHA-256；`online/calib_pilot/MANIFEST.sha256` 是同一份清單，`tests/test_online_manifest.py` 檢查它沒有過期）。檔案一律上傳或用 git 推，不用貼上文字建立：2026-11-26 部署上的 `js/jspsych.js` 只有前 20000 位元組，連結打不開（`online/calib_pilot/README.md`「2026-11-26 的事故」）。`online/calib_pilot_failure_test.js` 測檔案壞掉時頁面顯示什麼。

## 11. 事後分析（analyze/）

`analyze/` 放的是「讀 `data/*.csv`、`*.json` 與 `stimuli/` 算出筆記裡那些數字」的程式，每支從 repo 根目錄執行（`python analyze/<name>.py`），清單與對應的筆記見 `analyze/README.md`。規則：

- 相依方向：`analyze/*` → `adaptive_vawm_EN`、`snr_audio`、`sft_noise`、`consonant_distance`、`adaptiveSFT`。**實驗程式不得 import `analyze/`**；它不進 `make_run_bundle.py`、不上實驗機、不進公開的 VAWM_run（讀的是受試者資料）。
- 不複製常數：層級、目標值、單位換算從 `adaptive_vawm_EN` 讀；取樣設定 `FIT_KW` 用 `analyze/_common.experiment_fit_kw()` 從 `SFT_WM_nochange_EN.py` 以 ast 讀出（那個檔 import 就要 PsychoPy）。
- 過濾規則只寫在 `analyze/_common.py`（RT 窗、`other == "T"`、block 0 = 練習），各支程式共用，數字才對得起來。
- 輸出寫到 `analyze/out/`（gitignore）；要放進筆記的圖另外複製到 `review/figures/`。
- 只有檔名以 `calibration_refit` / `calibration_link_comparison` / `calibration_seed_stability` 開頭的三支需要 PyMC；其餘只要 numpy / scipy / pandas / matplotlib。
