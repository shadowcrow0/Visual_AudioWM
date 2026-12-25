# `GRTv3_nocue_EN.py` — 內部結構（細部）

2026-12-25。對象：`/home/user/Visual_AudioWM/GRTv3_nocue_EN.py`（2599 行），實驗室用、**沒有提示**的 GRT 程式。

怎麼讀這份文件：

- 反引號裡以冒號開頭、後面接行號（或「起-迄」）的，都是指 `GRTv3_nocue_EN.py` 的行號。別的檔案會寫全名（例 `GRTv3_ada_EN.py:2112`，那是原本那支設定 `opt_perm` 的那一行）。
- 沒有特別標的句子，是直接從程式碼讀到的。標「（推論）」的，是從程式碼推出來的，程式碼沒有直接寫。
- 行號是對現在的工作檔抓的。檔案一改行號就會移，這時用標記字串找（例 `# --- Prepare to start Routine "task" ---`）。
- 匯入的模組（`AGRT.py`、`snr_runtime.py`、`snr_audio.py`、`mouse_measures.py`、`audio_pick.py`）只寫「呼叫了什麼、帶什麼參數」，不進去講。

## 0. 總覽

- 這是什麼：PsychoPy 實驗程式。受試者記四個「顏色＋語音」項目，之後畫面中央再出現其中一個（探測項目，probe），受試者回答「它剛才在哪個角落」。沒有提示框，沒有四個選項（`:12-23`）。
- 來源：PsychoPy Builder（圖形介面）產生的程式再手改。它是 `GRTv3_ada_EN.py` 的複本，兩支分開維護（`:13-14`）。
- 檔案排法：檔頭與匯入（`:1-103`）→ 六個外層函式（`:105-353`）→ `run()`（`:356-2473`，整個實驗都在裡面）→ 四個存檔／收尾函式（`:2476-2581`）→ 主程式段（`:2585-2599`）。
- `run()` 裡面由上到下：建立元件與手寫設定（`:408-696`）→ 歡迎頁（`:728-871`）→ Psi、聲音、遮蔽的設定（`:873-980`）→ 說明頁（`:982-1121`）→ 試次迴圈（`:1124-2469`）。
- 迴圈裡一題的順序：study（學習）→ mask（遮蔽）→ ready（等按住起始圈）→ task（作答畫面）→ 作答之後的計分與回饋 → rest（只有階段交界才顯示）。
- 一場的順序（`RESPONSE_MODE = 'mouse'` 時）：6 題滑鼠練習 → 72 題顏色校準 → 72 題聲音校準 → 15 題練習 → 576 題主實驗（4 個區塊各 144 題）（`:542-544`）。
- 每題做完寫一列資料，並把到目前為止的資料存到 `_partial.csv`（`:2466-2467`）。

---

## 1. 檔頭、匯入、全域設定（`:1-103`）

- 說明文字（docstring，`:3-27`）
  - `:12-23`：這一支和原本那支哪裡相同、哪裡不同。相同：四個學習項目、遮蔽、聲音、兩段 Psi 校準、練習、區塊、滑鼠流程、資料欄位（`:15-16`）。不同：沒有提示；探測項目和四個空框在同一個畫面出現；答案是一個角落（`:17-20`）。
  - `:20-23`：被選角落上學過的項目記成 `chosen_item`；`opt_perm` 就是 `quad_content`；每題 `relation` 是 0、`cued_item = target_item`；欄位 `procedure` 寫 `'no_cue'`。
  - `:25-26`：原本那支（`GRTv3_ada.py`）的說明，照留。`:23` 最後一句交代了這件事。
- 匯入
  - PsychoPy 的模組與狀態常數（`:30-39`），numpy（`:41-44`），`os`、`sys`（`:45-46`），鍵盤（`:48`）。
  - `from audio_pick import setup_from_argv`（`:54`），`import json`（`:55`），`import mouse_measures`（`:56`）。
  - `AUDIO = setup_from_argv(sys.argv, require_headphones=True)`（`:57`）：一匯入就選音訊輸出裝置，要求耳機。之後只用到 `AUDIO['name']`（`:80`、`:295`）。
  - `from psychopy.hardware.button import ButtonBox`（`:59`）。
- 全域變數
  - `deviceManager`（`:63`）：PsychoPy 管理鍵盤等裝置的物件。
  - `_thisDir`（`:65`）：這支程式所在的資料夾。
  - `psychopyVersion = '2026.1.1'`、`expName = 'GRTv3_nocue'`、`expVersion = ''`（`:67-69`）。
  - `runAtExit = []`（`:71`）：實驗結束時要呼叫的函式清單，全檔沒有往裡面加東西（推論：只在 `:2554` 被讀）。
  - `expInfo`（`:73-81`）：場次資訊。`participant` 預設是隨機六位數（`:74`），`session` 是 `'001'`（`:75`）。鍵名後面的 `|hid` 表示對話框裡不顯示。`audio_device` 記實際出聲的裝置名（`:80`）。
- 試跑模式（pilot mode）
  - `PILOTING = core.setPilotModeFromArgs()`（`:90`）。
  - 預設全螢幕 `_fullScr = True`、視窗大小 `_winSize = (1024, 768)`（`:92-93`）。
  - 試跑時依偏好設定改成視窗模式、把受試者代號換成 `'pilot'`（`:95-103`）。

## 2. `run()` 之前的外層函式（`:105-353`）

### 2.1 `showExpInfoDlg(expInfo)`（`:105-125`）

- 用 `gui.DlgFromDict` 開受試者對話框，標題是 `expName`（`:119-121`）。
- 按取消就 `core.quit()`（`:122-123`）。
- 回傳 `expInfo`（`:125`）。

### 2.2 `setupData(expInfo, dataDir=None)`（`:128-171`）

- 把鍵名裡的 `|hid` 這類對話框語法去掉（`:145-147`）。
- `dataDir` 沒給就用 `_thisDir`（`:150-151`）。
- 檔名主幹：`data/<participant>_<expName>_<date>`（`:152`）。
- 建立 `data.ExperimentHandler`（PsychoPy 的資料記錄器）：`savePickle=True`、`saveWideText=True`、`sortColumns='time'`，檔名是 `dataDir + os.sep + filename`（`:159-165`）。
- 寫一欄 `piloting`（`:167`），設定兩個欄位的排序優先度（`:168-169`）。
- 回傳 `thisExp`（`:171`）。

### 2.3 `setupLogging(filename)`（`:174-206`）

- 主控台訊息等級：試跑時照偏好設定，否則 `'warning'`（`:189-194`）。
- 開 log 檔 `filename + '.log'`（`:196`），等級：試跑時照偏好設定，否則 `info`（`:197-204`）。
- 回傳 `logFile`（`:206`）。

### 2.4 `setupWindow(expInfo=None, win=None)`（`:209-260`）

- 沒給視窗就建立一個（`:228-238`）：`size=_winSize`、`fullscr=_fullScr`、`screen=0`、`winType='pyglet'`、`monitor='testMonitor'`、底色 `[0,0,0]`（灰）、`units='deg'`（單位是視角度數）、`useFBO=True`、`checkTiming=False`。
- 有給視窗就只改底色、色彩空間、背景圖、單位（`:239-245`）。
- 量螢幕更新率，放進 `expInfo['frameRate']`（`:246-250`）。
- `win.hideMessage()`（`:251`）；試跑時顯示試跑標記、強制顯示滑鼠（`:252-258`）。
- 回傳 `win`（`:260`）。

### 2.5 `setupDevices(expInfo, thisExp, win)`（`:263-297`）

- `ioServer`、`eyetracker` 都是 `None`（`:283-287`）。
- 沒有預設鍵盤就加一個，名稱 `'defaultKeyboard'`，後端 `'ptb'`（`:290-293`）。
- `register_label(AUDIO['name'], label='Laptop')`（`:294-295`）：把選到的音訊裝置登記成 `'Laptop'` 這個名字。所有聲音元件的 `speaker` 都寫 `'Laptop'`（例 `:578`）。
- 回傳 `True`（`:297`）。

### 2.6 `pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None)`（`:299-353`）

- 狀態不是 `PAUSED` 就直接返回（`:316-317`）。
- 開一個計時器量暫停多久（`:320`）；暫停目前 routine 的播放元件（`:322-324`）。
- 確保有預設鍵盤（`:326-332`）。
- 迴圈等到不再是 `PAUSED`：按 Esc 就 `endExperiment`（`:336-337`）；每圈睡 1 毫秒（`:343`）。
- 暫停中被要求結束（`FINISHED`）就 `endExperiment`（`:345-346`）。
- 恢復播放（`:348-350`）；把暫停的時間從傳進來的計時器扣掉（`:352-353`）。

## 3. `run()` 的開頭（`:356-406`）

- 簽名：`run(expInfo, thisExp, win, globalClock=None, thisSession=None)`（`:356`）。
- 狀態設成 `STARTED`（`:375`）；更新 `expInfo` 的日期、名稱、版本（`:377-380`）。
- 視窗拉到最前面（`:382`）；`exec` 環境（`:384`）。
- 取得 `ioServer`、預設鍵盤、`eyetracker`（`:386-393`）。
- 切到程式所在資料夾（`:395`）。之後的相對路徑（`agrt_colour_lut.json`、`stimuli/…`）都從這裡算。
- `filename = thisExp.dataFileName`（`:397`）：之後聲音資料夾、後驗檔都用它當開頭。
- `frameTolerance = 0.001`（`:398`）：判斷「這一幀該不該開始」時容許的誤差（秒）。
- `endExpNow = False`（`:399`）。
- `frameDur`：一幀多長。有量到更新率就用 `1.0 / round(frameRate)`，否則當 60 Hz（`:401-404`）。

## 4. 手寫：設定與題目計畫（`:441-545`）

這一段在 Builder 的標記 `# --- Initialize components for Routine "study" ---`（`:441`）下面，整場只跑一次。

### 4.1 亂數與項目編碼

- `rng = np.random.default_rng()`（`:445`）：沒有給種子。排題、位置、順序都用它。
- 項目編碼的註解（`:448-449`）：四個項目編號 0–3；顏色是 `i & 1`，聲音是 `i >> 1`。實際對應在 `:1202`（`itemColhex`）與 `:890`（`ITEM_SNR = [0, 0, 1, 1]`）。

  | 項目 | 顏色（`i & 1`） | 聲音（`i >> 1`） |
  |---|---|---|
  | 0 | 第 0 個顏色 | 高 SNR |
  | 1 | 第 1 個顏色 | 高 SNR |
  | 2 | 第 0 個顏色 | 低 SNR |
  | 3 | 第 1 個顏色 | 低 SNR |

  （SNR = 訊噪比，語音比噪音大多少，單位 dB。）
- `REL_NAME = {0: 'valid', 1: 'colour_only', 2: 'sound_only', 3: 'both'}`（`:452`）：兩個項目編號做 XOR（逐位元比對）後的名稱。這一支裡 `relation` 永遠是 0，1–3 只會出現在答錯時的 `err_rel_name`（`:2129`）。

### 4.2 主實驗計畫

- `N_PER_CELL = 36`（`:456`）：每一格 36 題。註解寫這個數字是「等研究者決定的預設值」（`:457`）。
- `BLOCK_SIZE = 144`（`:458`）：一個區塊的題數。
- 格子 `strata`（`:460-463`）：4 個探測項目 × 4 個序列位置（探測項目在學習時第幾個出現）= 16 格。每格的條件是 `(1, 項目, 0, 序列位置)`，各 `N_PER_CELL` 題。
- `N_MAIN = sum(...)`（`:465`）= 16 × 36 = 576（推論：算術）。
- `n_blocks = N_MAIN // BLOCK_SIZE`（`:466`）= 4（推論：算術）。
- 分區塊（`:467-472`）：把每格的題目一題一題輪流丟進各區塊（`blocks[_k % n_blocks]`）。每格 36 題、4 個區塊，所以每格在每個區塊各 9 題（推論）。
- 每個區塊內部洗牌（`:473-474`）。
- `main_plan`：四個區塊接起來（`:475`）。

### 4.3 校準計畫

- `N_ADAPT_COL = 72`、`N_ADAPT_SND = 72`、`N_ADAPT = 144`（`:477-479`）。
- `_adapt_plan(n)`（`:480-482`）：序列位置用 `i % 4` 排（四個位置平均），洗牌後每列是 `(1, None, 0, 序列位置)`。探測項目先填 `None`，到每題的準備階段才決定（見 10.1）。
- `adapt_plan = _adapt_plan(N_ADAPT_COL) + _adapt_plan(N_ADAPT_SND)`（`:483`）：前 72 列給顏色校準，後 72 列給聲音校準。

### 4.4 練習與回饋

- `N_PRACTICE = 15`（`:485`）。
- `FEEDBACK_PRE_MAIN = True`（`:486`）：主實驗之前的階段都給回饋。
- `FEEDBACK_SEC = 1.5`（`:487`）：回饋畫面停幾秒。
- 練習計畫（`:526-529`）：16 格 `_pool`（`:527`）隨機抽 15 格、每格最多一次（`:528`），再洗一次牌（`:529`）。沒有提示錯誤的題可以混。

### 4.5 作答方式的常數

`:488-502` 是一段長註解，說明兩種作答方式。常數：

| 行 | 名稱 | 值 | 意思 |
|---|---|---|---|
| `:503` | `RESPONSE_MODE` | `'mouse'` | 作答方式。`'mouse'`：按住起始圈 → 拖到某個框 → 放開 → 再點一下確認。`'keys'`：沒有起始圈，用 i / o / k / l 選角落（`:500-502`） |
| `:504` | `MOUSE_INIT_LIMIT` | `None` | 作答畫面出現後幾秒內游標該離開中央。`None` = 不提醒、不標記。註解寫這是「等研究者決定的預設值」（`:504-509`） |
| `:510` | `MOUSE_LATE_TEXT` | `'Please start moving sooner.'` | 起動太慢的提醒 |
| `:511` | `MOUSE_HIT_W`, `MOUSE_HIT_H` | `4.0`, `4.0` | 度。點擊算數的範圍 = 看得到的空框 = 回饋畫的粗框 |
| `:512` | `MOUSE_START_RADIUS` | `0.6` | 度。中央起始圈的半徑 |
| `:513` | `MOUSE_HOLD_HINT_SEC` | `3.0` | 起始圈出現後這麼久還沒按住，就加一行提示 |
| `:514` | `MOUSE_HOLD_HINT` | `'Press and hold the left mouse button on the circle.'` | 那一行提示 |
| `:515` | `MOUSE_HOLD_TEXT` | `'Keep the button pressed on the circle until the frames appear.'` | 作答後的提醒：沒按住到作答畫面出現 |
| `:516` | `MOUSE_DRAG_TEXT` | `'Keep the button pressed until the pointer is on the frame you choose; let go there, then click it.'` | 作答後的提醒：沒有一路按著拖到框上 |
| `:517` | `N_MOUSE_PRACTICE` | `6` | 滑鼠練習題數。不給 Psi、不計分（`:517-520`） |
| `:521` | `MOUSE_PRACTICE_DONE` | 一段文字 | 滑鼠練習做完的休息頁訊息 |
| `:522` | `KEYS_INSTRUCTION` | 一段文字 | 說明頁裡「用按鍵作答」的那一段 |
| `:523` | `MOUSE_INSTRUCTION` | 一段文字 | 說明頁裡「用滑鼠作答」的那一段 |

- 滑鼠模式時，把說明頁文字裡的 `KEYS_INSTRUCTION` 換成 `MOUSE_INSTRUCTION`（`:524-525`）。這靠字串完全相同才換得到；這次用 `python3` 實際比對過，`:522` 的文字確實是 `:426` 文字的一部分。

### 4.6 合成 `trial_plan`、滑鼠練習計畫、計數器

- `trial_plan = adapt_plan + practice_plan + main_plan`（`:531`）。
- `N_PRE = N_ADAPT + N_PRACTICE`（`:532`）= 159（推論：算術）。主實驗從 `trial_i = 159` 開始。
- `N_TRIALS = len(trial_plan)`（`:533`）= 144 + 15 + 576 = 735（推論：算術）。
- `N_MP = N_MOUSE_PRACTICE if RESPONSE_MODE == 'mouse' else 0`（`:537`）。
- `mouse_practice_plan`（`:538`）：`N_MP` 列，每列 `(1, None, 0, i % 4)`，順序隨機。它是另一個清單，不放進 `trial_plan`（原因在註解 `:534-536`：這樣後面所有計數都不用改）。
- `trial_i = -1 - N_MP`（`:539`）：題號計數器。滑鼠練習的題號是 -6 … -1，校準第一題是 0。
- `practice_correct = 0`（`:540`）：練習答對幾題。
- 印出計畫摘要（`:542-544`）。

### 4.7 `trial_plan` 的一列是什麼

一列是四個值的 tuple，在每題開頭拆開（`:1163`）：

| 位置 | 拆出來的名字 | 內容 | 這一支裡的值 |
|---|---|---|---|
| 0 | `cue_valid` | 提示是否正確 | 永遠 1（`:463`、`:482`、`:527`、`:538`） |
| 1 | `target_item` | 探測項目 0–3 | 練習與主實驗：0–3；校準與滑鼠練習：`None`，準備階段才填（`:1181`、`:1189`、`:1197`） |
| 2 | `relation` | 提示項目和探測項目差在哪 | 永遠 0 |
| 3 | `target_serial` | 探測項目在學習時第幾個出現（0–3） | 0–3 |

## 5. 顏色表（`:546-562`）

- 讀 `agrt_colour_lut.json`（`:547-548`）。`_LUT_HEX` 是色碼清單（`:549`）；`_LUT_ARC` 是每個色碼對應的弧長座標（沿著顏色軸走了多少 ΔE00，ΔE00 是一種知覺色差單位），由 `arc_min` 加上 `step` 的倍數算出（`:550`）。
- `colour_for(arc)`（`:552-557`）：弧長 → 色碼。超出範圍就丟出錯誤，不會悄悄夾住（`:554-556`）；範圍內取最近的一格（`:557`）。
- `COLOUR_ARC = [-3.0, +3.0]`、`COLOUR_HEX`（`:559-560`）：先給的初值，印出來（`:561-562`）。到 `:977-978` 會被蓋掉。

## 6. 視覺與聲音元件

位置單位都是度（視窗 `units='deg'`，`:236`）。四個角落的座標每題在 `:1205-1209` 算：`d = 10.0 / np.sqrt(2)`，`POS = [(d, d), (-d, d), (-d, -d), (d, -d)]`，順序是 UR（右上）、UL（左上）、BL（左下）、BR（右下）（`:1210`）。每個角落離中央 10 度（推論：√(d² + d²) = 10）。

### 6.1 歡迎頁與說明頁

| 行 | 名稱 | 是什麼 | 大小／位置 |
|---|---|---|---|
| `:415-421` | `text` | 歡迎頁文字 | 字高 1.0，`wrapWidth=24`，位置 (0, 0) |
| `:422` | `key_resp` | 歡迎頁的鍵盤 | — |
| `:425-431` | `instruction_normal_text` | 說明頁文字 | 字高 0.65，`wrapWidth=26`，位置 (0, 3.0) |
| `:432-438` | `instruction_key_img` | 四個按鍵對四個角落的圖 `stimuli/box_keys_iokl.png` | 大小 (5.5, 5.0)，位置 (0, -7.0)。只有按鍵模式會畫（`:1015-1016`） |
| `:439` | `instruction_normal_key` | 說明頁的鍵盤 | — |

### 6.2 學習階段

| 行 | 名稱 | 是什麼 | 大小／位置 |
|---|---|---|---|
| `:564-570` | `Fixation` | 凝視點，白色十字 | 大小 (0.5, 0.5)，中央 |
| `:573-580` | `audiUR` | 右上角項目的聲音 | 建立時先放佔位音 `'A'`，每題再換（`:1236`） |
| `:581-587` | `colorUR` | 右上角的色塊（矩形，無框線） | 4 × 4，位置每題設（`:1240`） |
| `:588-595` | `audiUL` | 左上角的聲音 | 同上 |
| `:596-602` | `colorUL` | 左上角的色塊 | 4 × 4 |
| `:603-610` | `audiBL` | 左下角的聲音 | 同上 |
| `:611-617` | `colorBL` | 左下角的色塊 | 4 × 4 |
| `:618-625` | `audiBR` | 右下角的聲音 | 同上 |
| `:626-632` | `colorBR` | 右下角的色塊 | 4 × 4 |

- 聲音後端設成 `'ptb'`（`:572`）。四個聲音元件都是立體聲、`hamming=True`、`speaker='Laptop'`、音量 1.0（例 `:573-580`）。
- 色塊的 `colorSpace='hex'`（例 `:586`），所以直接吃 `'#RRGGBB'`。

### 6.3 作答畫面（這一支特有）

| 行 | 名稱 | 是什麼 | 大小／位置 |
|---|---|---|---|
| `:638-644` | `frameUR` | 右上角的空框：白色框線、不填色 | 4.0 × 4.0，線寬 1.0 |
| `:645-651` | `frameUL` | 左上角的空框 | 同上 |
| `:652-658` | `frameBL` | 左下角的空框 | 同上 |
| `:659-665` | `frameBR` | 右下角的空框 | 同上 |
| `:666` | `FRAMES` | 四個框的清單，順序同 `POS` 與 `NAMES` | 位置每題設（`:1916-1917`） |
| `:667-673` | `targetC` | 探測項目的色塊（矩形，無框線） | 4 × 4，每題放到中央（`:1831`） |
| `:674-681` | `targetAudi` | 探測項目的聲音 | `secs=1.0` |
| `:685` | `key_resp_2` | 作答用的鍵盤元件（滑鼠模式也靠它記開始時刻與計時） | — |
| `:686` | `resp_mouse` | 滑鼠，`visible=False` 起始 | — |

- 註解說明框的大小和學習時的色塊一樣大，所以框剛好標出色塊出現過的位置（`:635-637`）。
- 這一支沒有選項文字、選項色塊、方盒圖（`:684`）。

### 6.4 遮蔽、回饋、起始圈、休息頁

| 行 | 名稱 | 是什麼 | 大小／位置 |
|---|---|---|---|
| `:941-950` | `maskUR`, `maskUL`, `maskBL`, `maskBR`（清單 `MASK_VIS_STIMS`） | 四角的雜訊圖（`GratingStim`，貼 32 × 32 的隨機材質） | `MASK_SIZE` = 4.0 見方；位置每題設（`:1263`） |
| `:951-958` | `maskAudi` | 遮蔽用的噪音 | `secs=MASK_DUR` |
| `:960-962` | `adapt_text` | 回饋與提醒的文字 | 字高 0.8，中央，`wrapWidth=26` |
| `:963-966` | `fb_frame` | 回饋用的粗框：白色框線、不填色 | 4.0 × 4.0，線寬 4.0。註解說它等於 `MOUSE_HIT_W`、`MOUSE_HIT_H`，有測試檢查（`:964`） |
| `:968-969` | `start_circle` | 起始圈：白色實心圓，深灰框線 | 半徑 `MOUSE_START_RADIUS`（0.6），中央，線寬 2.0 |
| `:970-971` | `hold_hint` | 「請按住圓圈」那一行字 | 字高 0.7，位置 (0, -2.2) |
| `:689-695` | `rest_text` | 休息頁文字 | 字高 0.8，`wrapWidth=26`，中央 |
| `:696` | `rest_key` | 休息頁的鍵盤 | — |

### 6.5 計時器（`:698-726`）

- `globalClock`：主程式段傳進來的是字串 `'float'`（`:2596`），這裡轉成 `core.Clock(format='float')`（`:704-708`）。整場的時間戳都用它。
- `routineTimer = core.Clock()`（`:721`）：每個 routine 自己的時鐘，routine 結束時歸零。
- `expInfo['expStart']`：記下開始的日期時間（`:724-726`）。

## 7. Builder 的固定樣板（只講一次）

「routine」是 Builder 的畫面段落。每個 routine 都是同一套寫法，下面用歡迎頁當例子。之後各 routine 只講它特有的部分。

- 準備（`# --- Prepare to start Routine "X" ---`）
  - 建立 `data.Routine`，列出這一段有哪些元件（例 `:730-733`）。
  - `continueRoutine = True`（`:735`）。
  - 記開始時刻，寫欄位 `X.started`（`:742-745`）。
  - 把每個元件的 `tStart`、`tStop` 等清掉，狀態設成 `NOT_STARTED`（`:749-755`）。
  - `t = 0`、`frameN = -1`（`:757-759`）。
- 逐幀迴圈（`# --- Run Routine "X" ---`）
  - 每一幀先取三個時間：`t`（routine 時鐘）、`tThisFlip`（下一次畫面更新時 routine 時鐘的值）、`tThisFlipGlobal`（同一時刻的全域時間）（`:766-768`）；`frameN` 加一（`:769`）。
  - 每個元件一段 `# *名稱* updates`：
    - 開始：狀態是 `NOT_STARTED` 且 `tThisFlip >= 開始時刻 - frameTolerance`（例 `:775`）。記下 `frameNStart`、`tStart`、`tStartRefresh`（`:777-780`），寫欄位 `名稱.started`（`:782`），狀態改 `STARTED`（`:784`），`setAutoDraw(True)`（之後每一幀自動畫，`:785`）。
    - 結束（有設時間長度的元件才有）：`tThisFlipGlobal > tStartRefresh + 長度 - frameTolerance`（例 `:1327`）。記 `tStop` 等（`:1329-1331`），寫 `名稱.stopped`（`:1333`），狀態改 `FINISHED`（`:1335`），`setAutoDraw(False)`（`:1336`）。
    - 聲音元件：開始時 `play(when=win)`，和畫面更新同步（例 `:1350`）；`名稱.started` 用 `addData` 直接寫 `tThisFlipGlobal`（`:1347`）；過了長度或播完（`isFinished`）就 `stop()`（`:1355-1364`）。
    - 鍵盤元件：開始時在下一次畫面更新把自己的時鐘歸零、清掉舊按鍵（`:808-809`）；之後每幀讀鍵，有鍵就記 `keys`、`rt`、`duration`，並把 `continueRoutine` 設成 `False`（`:810-818`）。
  - Esc：`defaultKeyboard.getKeys(keyList=["escape"])` 有東西就把狀態設成 `FINISHED`，接著 `endExperiment` 並 `return`（`:821-825`）。
  - 暫停：狀態是 `PAUSED` 就呼叫 `pauseExperiment`，跳過這一幀（`:827-835`）。
  - 有元件要求結束就跳出（`:838-842`）。
  - 所有元件都 `FINISHED` 也結束（`:844-848`）。
  - 還要繼續才 `win.flip()`（更新畫面，`:851-852`）。
- 結束（`# --- Ending Routine "X" ---`）
  - 所有元件 `setAutoDraw(False)`（`:855-857`）。
  - 寫 `X.stopped`（`:859-861`）。
  - `routineTimer.reset()`（`:871`）。

## 8. 歡迎頁、說明頁

### 8.1 歡迎頁 `Intro`（`:728-871`）

- 元件：`text`、`key_resp`（`:732`）。兩個都從 0 秒開始（`:775`、`:796`）。
- 只收空白鍵（`:811`）。
- 結束時寫 `key_resp.keys`、`key_resp.rt`、`key_resp.duration`（`:863-868`），然後 `thisExp.nextEntry()`（`:869`）：歡迎頁自己佔資料檔的一列。

### 8.2 說明頁 `instruction_normal`（`:982-1121`）

- 元件：`instruction_normal_text`、`instruction_normal_key`（`:986`）。
- 按鍵模式才把按鍵圖設成自動畫（`:1015-1016`）；迴圈結束後一律關掉（`:1110`）。這張圖不在元件清單裡，是手動開關的。
- 只收空白鍵（`:1067`）。
- 結束時寫 `instruction_normal.stopped`（`:1118`），`thisExp.nextEntry()`（`:1119`）：說明頁也佔一列。這裡沒有把按的鍵寫進資料（`:1111-1121` 之間沒有那幾行）。

## 9. Psi、聲音、遮蔽的設定（`:873-980`）

這一段夾在歡迎頁和說明頁之間。

### 9.1 Psi 模型的註解（`:873-879`）

註解框裡只剩一條公式（`:876`）：

```
P(r=1 | x) = δ/2 + (1 − δ) · [ 1 − Φ( (α − x) / β ) ]
```

Psi 是一種適應性校準方法：每題挑一個最能提供資訊的刺激強度 x，依作答更新對 α（門檻）與 β（斜率）的估計。δ 是亂答的比例，Φ 是常態分布的累積函數。

### 9.2 常數

| 行 | 名稱 | 值 | 意思 |
|---|---|---|---|
| `:882` | `OVERALL_ACC` | `0.64` | 主實驗整體目標正確率，交給 `agrt.estimateGRTintensities`（`:2195`）。`AGRT.py:406` 把它的平方根交給每一維的 `estimateThreshold` |
| `:883` | `LAPSE` | `0.08` | 亂答比例，交給 `AGRTHandler`（`:973`） |
| `:886` | `SND_TOKEN` | `'bi'` | 用哪個語音檔（`snr_audio.SPEECH_FILES` 的鍵） |
| `:887` | `SNR_LIM` | `18.0` | SNR 的上下限（± dB） |
| `:888` | `SNR_NAMES` | `['hi_snr', 'lo_snr']` | 寫進 `target_snr`、`cued_snr` 欄的名稱（`:1885-1886`） |
| `:889` | `SND_LABELS` | `['[bi]', '[pi]']` | 音節標籤，只用來寫 `chosen_label`、`target_label`（`:1907`、`:2125-2126`） |
| `:890` | `ITEM_SNR` | `[0, 0, 1, 1]` | 項目 → 用高還是低 SNR |
| `:891` | `AUDIO_HI`, `AUDIO_LO` | `+6.0`, `-6.0` | 初值，`:979` 會蓋掉 |
| `:892` | `_ARC_LIM` | `min(-_LUT_ARC[0], _LUT_ARC[-1])` | 顏色軸可用的對稱範圍。以現在的 `agrt_colour_lut.json` 算是 24.13（推論：`arc_min` = -25.87、最後一格 = 24.13，取小的） |
| `:894` | `ADAPT_FIX_ARC` | `0.0` | 聲音校準時，兩個顏色都固定在這個弧長 |
| `:895` | `ADAPT_FIX_SNR` | `12.0` | 顏色校準與滑鼠練習時，四個聲音都固定在這個 SNR（dB） |
| `:898` | `SND_FEEDBACK` | `True` | 只有定義，全檔沒有別處讀它 |

### 9.3 聲音產生器

- `snd = SNRStimulus(outdir=filename + '_snr', token=SND_TOKEN)`（`:900`）。輸出資料夾是資料檔名加 `_snr`。
- 這支程式用到它的四個東西：
  - `snd.make_many(四個 dB 值, tags=[...])`（`:1200-1201`）：一次做四個學習項目的聲音。
  - `snd.make(dB 值, tag='probe')`（`:1828`）：做探測項目的聲音。
  - `snd.drain_log()`（`:2162`）：取出這一題做過的聲音的紀錄。
  - `snd.outdir`（`:935`）：遮蔽噪音也寫到同一個資料夾。

### 9.4 遮蔽（mask：學習結束後蓋掉殘留印象的雜訊）

| 行 | 名稱 | 值 | 意思 |
|---|---|---|---|
| `:906` | `MASK_DUR` | `0.3` | 遮蔽多長（秒） |
| `:907` | `MASK_VISUAL` | `True` | 要不要視覺遮蔽 |
| `:908` | `MASK_AUDIO` | `True` | 要不要聽覺遮蔽 |
| `:909` | `MASK_NOISE_DB` | `0.0` | 噪音相對於參考音量的偏移（dB） |
| `:910` | `MASK_TEX_N` | `32` | 雜訊圖的格數（32 × 32） |
| `:911` | `MASK_SIZE` | `4.0` | 雜訊圖的大小（度） |

- `_mask_ref_rms(n_seeds=16)`（`:914-921`）：算「0 dB SNR 時噪音有多大聲」當參考。做法：用種子 0–15 各呼叫一次 `snr_audio.mix_components(SND_TOKEN, 0.0, …)`（`:917-918`），取噪音去掉開頭 `_lead` 與結尾 `NOISE_TAIL_MS` 的那一段的均方（`:919-920`），16 個平均後開根號（`:921`）。回傳取樣率與這個 RMS（音量的均方根）。
- `MASK_SR, MASK_REF_RMS = _mask_ref_rms()`（`:922`）；`MASK_N_SAMP`：0.3 秒是幾個取樣點（`:923`）；印出（`:924-925`）。
- `make_mask_noise(trial_idx)`（`:927-938`）：每題做一段新的噪音。
  - 新種子 `snr_audio.new_seed()`（`:929`）。
  - 音量 `MASK_REF_RMS * 10 ** (dB / 20)`（`:930-931`）。
  - `snr_audio.speech_shaped_noise(MASK_N_SAMP, …)` 乘上音量（`:932-933`）。speech-shaped noise 是頻譜形狀像語音的噪音。
  - 檔名 `mask_<題號四位數>_<dB>dB.wav`，放在 `snd.outdir`（`:934-935`）。
  - `snr_audio.write_wav` 寫檔，回傳縮放倍率（`:936`）。
  - 回傳 `(種子, dB, RMS, 路徑, 摘要字串)`（`:937-938`）。
- 遮蔽元件 `MASK_VIS_STIMS`、`maskAudi`（`:941-958`），見 6.4。

### 9.5 兩個 Psi

- `agrt = AGRTHandler(nTrials=N_ADAPT_COL + N_ADAPT_SND, lapse=LAPSE, dim1range=[-_ARC_LIM, _ARC_LIM], dim2range=[-SNR_LIM, SNR_LIM], dim1steps=100, dim2steps=100)`（`:973-976`）。第 1 維是顏色（弧長），第 2 維是聲音（SNR）。
- 這支程式直接用它裡面的兩個物件：
  - `agrt._psi1.nextIntensity`（`:1183`）、`agrt._psi1.update(作答)`（`:2177`）：顏色。
  - `agrt._psi2.nextIntensity`（`:1191`）、`agrt._psi2.update(作答)`（`:2180`）：聲音。
  - `agrt.estimateLambda()`（`:2194`）、`agrt.estimateGRTintensities(OVERALL_ACC, _lams)`（`:2195`）、`agrt.savePosterior(filename + '_posterior')`（`:2203`）：校準結束時用。
- 校準開始前把水準重設（`:977-979`）：`COLOUR_ARC = [ADAPT_FIX_ARC, ADAPT_FIX_ARC]`、`COLOUR_HEX` 跟著算、`AUDIO_HI, AUDIO_LO = ADAPT_FIX_SNR, ADAPT_FIX_SNR`。
- 印出校準計畫（`:980`）。

## 10. 試次迴圈（`:1124-2469`）

### 10.0 迴圈本身

- `trials = data.TrialHandler2(name='trials', nReps=N_TRIALS + N_MP, method='random', trialList=[None], isTrials=False, …)`（`:1124-1133`）。這個物件只是用來「重複這麼多次」；題目內容不靠它，靠 `trial_plan`。
- `thisExp.addLoop(trials)`（`:1134`）。
- `for thisTrial in trials:`（`:1141`）。每題開頭寫時間戳欄 `thisRow.t`（`:1146`）。
- 因為 `isTrials=False`，PsychoPy 不會自己換列，所以迴圈尾端要手寫 `thisExp.nextEntry()`（`:2466`）。

### 10.1 study（學習），`:1152-1649`

元件：`Fixation` 和四組「聲音＋色塊」（`:1156`）。

準備（`:1161-1269`）一步一步：

1. 題號與階段
   - `trial_i += 1`（`:1162`）。
   - 取這一題的計畫列：題號小於 0 取 `mouse_practice_plan[trial_i + N_MP]`，否則取 `trial_plan[trial_i]`（`:1163`）。
   - `phase`（`:1164-1167`）：

     | 條件 | `phase` |
     |---|---|
     | `trial_i < 0` | `'practice_mouse'`（滑鼠練習） |
     | `trial_i < N_ADAPT_COL`（72） | `'adapt_col'`（顏色校準） |
     | `trial_i < N_ADAPT`（144） | `'adapt_snd'`（聲音校準） |
     | `trial_i < N_PRE`（159） | `'practice'`（練習） |
     | 其餘 | `'main'`（主實驗） |

   - 三個旗標：`is_practice`、`is_mouse_practice`、`is_adapt`（`:1168-1170`）。
2. 依階段決定兩個顏色、兩個 SNR、探測項目（`:1172-1197`）。先 `adapt_x = None`（`:1172`）。
   - `'practice_mouse'`（`:1173-1181`）
     - `_mp_x`：`_ARC_LIM` 乘上隨機的正負號（`:1175`）。也就是校準格子裡最大的顏色差。不問 Psi 也不告訴 Psi（`:1174`）。
     - 兩個顏色 = `±|_mp_x|`（`:1176-1177`）。
     - 四個聲音都用 `ADAPT_FIX_SNR`（`:1178`）。
     - 探測項目的顏色位元 `_cb`：`_mp_x > 0` 是 1，否則 0（`:1179`）；聲音位元 `_sb` 隨機（`:1180`）；`target_item = _cb + 2 * _sb`（`:1181`）。
   - `'adapt_col'`（`:1182-1189`）
     - `adapt_x = float(agrt._psi1.nextIntensity)`（`:1183`）：Psi 提議的帶正負號的距離。
     - 兩個顏色 = `±|adapt_x|`（`:1184-1185`）；四個聲音都用 `ADAPT_FIX_SNR`（`:1186`）。
     - `_cb`：`adapt_x > 0` 是 1（`:1187`）；`_sb` 隨機（`:1188`）；`target_item = _cb + 2 * _sb`（`:1189`）。
   - `'adapt_snd'`（`:1190-1197`）
     - `adapt_x = float(agrt._psi2.nextIntensity)`（`:1191`）。
     - `AUDIO_HI, AUDIO_LO = abs(adapt_x), -abs(adapt_x)`（`:1192`）。
     - 兩個顏色都是 `ADAPT_FIX_ARC`（`:1193-1194`），所以四個色塊同色。
     - `_sb`：`adapt_x > 0` 是 0（高 SNR），否則 1（`:1195`）；`_cb` 隨機（`:1196`）；`target_item = _cb + 2 * _sb`（`:1197`）。
   - `'practice'` 與 `'main'`：這裡沒有分支。`COLOUR_ARC`、`COLOUR_HEX`、`AUDIO_HI`、`AUDIO_LO` 沿用校準最後一題算出來的值（`:2200-2202`）（推論：從執行順序）；`target_item` 用計畫列裡的。
3. 做出四個項目
   - `SNR_LEVELS = [AUDIO_HI, AUDIO_LO]`（`:1199`）。
   - `itemAudi = snd.make_many([SNR_LEVELS[ITEM_SNR[_i]] for _i in range(4)], tags=['item0', …, 'item3'])`（`:1200-1201`）。四個項目各做一個聲音檔，即使其中兩個 SNR 相同。
   - `itemColhex = [COLOUR_HEX[0], COLOUR_HEX[1], COLOUR_HEX[0], COLOUR_HEX[1]]`（`:1202`）。
4. 時間與位置常數
   - `Fix_Dur = .3`（`:1203`）：凝視點 0.3 秒。
   - `d`、`POS`、`NAMES`（`:1205-1210`），見第 6 節開頭。
   - `START = [0.3, 1.3, 2.3, 3.3]`（`:1211`）：四個項目的出現時刻（秒）。
   - `DUR = 1.0`（`:1212`）：每個項目 1 秒。
   - `posURx, posURy` 等八個座標（`:1214-1217`）。
5. 哪個角落放哪個項目、哪個角落第幾個出現
   - `quad_content`：0–3 的隨機排列（`:1219`）。`quad_content[q]` = 第 q 個角落放的項目。
   - `target_quad = quad_content.index(target_item)`（`:1220`）：探測項目在哪個角落。
   - `time_perm`：0–3 的隨機排列（`:1222`）。`time_perm[q]` = 第 q 個角落第幾個出現。
   - 接著做一次交換，讓探測項目所在的角落剛好排在 `target_serial`（`:1223-1224`）。
6. 套到元件上
   - 每個角落的色碼與聲音：`StudyUR, itemAudiUR = itemColhex[quad_content[0]], itemAudi[quad_content[0]]`，其餘三角同理（`:1226-1229`）。
   - 每個角落的出現時刻：`TimeStartUR = START[time_perm[0]]` 等（`:1231-1234`）。
   - 四組元件：`setSound(…, secs=DUR, hamming=True)`、音量 1.0、`seek(0)`、`setFillColor`、`setPos`（`:1236-1255`）。
7. 這裡順便準備下一段的遮蔽（`:1256-1269`）
   - 先把幾個遮蔽變數清成 `None`（`:1256-1257`）。
   - 視覺（`:1258-1263`）：新種子 `mask_vis_seed`；四張雜訊圖各貼一張 -1 到 1 之間的隨機材質（`:1262`），放到四個角落（`:1263`）。
   - 聽覺（`:1264-1269`）：`make_mask_noise(trial_i)` 做噪音檔，設給 `maskAudi`（`secs=MASK_DUR`）。

逐幀（`:1293-1618`）：

| 元件 | 開始 | 結束 | 行 |
|---|---|---|---|
| `Fixation` | 0 秒 | `Fix_Dur`（0.3 秒）後 | `:1307`、`:1327` |
| `audiUR` / `colorUR` | `TimeStartUR` | `DUR`（1.0 秒）後；聲音播完也算結束 | `:1341`、`:1355`、`:1369`、`:1389` |
| `audiUL` / `colorUL` | `TimeStartUL` | 同上 | `:1403`、`:1417`、`:1431`、`:1451` |
| `audiBL` / `colorBL` | `TimeStartBL` | 同上 | `:1465`、`:1479`、`:1493`、`:1513` |
| `audiBR` / `colorBR` | `TimeStartBR` | 同上 | `:1527`、`:1541`、`:1555`、`:1575` |

- 沒有設總長度。所有元件都結束時 routine 才結束（`:1609-1614`）。最後一個項目 3.3 秒開始、播 1.0 秒，所以大約 4.3 秒（推論）。

結束（`:1620-1649`）：

- 寫 `study.stopped`（`:1627`）。
- 寫學習的欄位（`:1629-1642`），見第 12 節。
- 四個聲音 `pause()`（`:1644-1647`）；`routineTimer.reset()`（`:1649`）。

### 10.2 mask（遮蔽），`:1651-1809`

- 元件清單看開關：`MASK_VISUAL` 開就放四張雜訊圖，`MASK_AUDIO` 開就放 `maskAudi`（`:1652-1656`）。兩個都關的話 `continueRoutine` 一開始就是 `False`，整段跳過（`:1658`）。
- 這一段沒有自己的手寫準備；內容在 study 的準備裡已經設好（`:1256-1269`）。
- 逐幀（`:1682-1781`）
  - 四張雜訊圖用一個迴圈處理（`:1694`）：0 秒開始（`:1696`），`MASK_DUR`（0.3 秒）後結束（`:1711`）。時間戳欄名是 `元件名 + '.started'` / `'.stopped'`（`:1703`、`:1717`）。
  - `maskAudi`：0 秒開始（`:1725`），`play(when=win)`（`:1734`）；過了 `MASK_DUR + frameDur`（多留一幀）或播完就停（`:1738`）。
- 結束（`:1783-1809`）
  - 寫 `mask.stopped`（`:1790`）。
  - 從元件實際的開始／結束時刻取最早與最晚（`:1791-1792`），寫遮蔽的欄位（`:1793-1804`），見第 12 節。
  - `maskAudi.pause()`（`:1806-1807`）；`routineTimer.reset()`（`:1809`）。

### 10.3 ready（等按住起始圈），`:1811-1891`

這一段是原本「提示」routine 剩下的部分（`:1811-1814`）：沒有角落的框、沒有框裡的項目、沒有固定的 2 秒。它做兩件事：準備探測項目；滑鼠模式下顯示起始圈並等左鍵按住。

準備（`:1815-1846`）：

- `ready = data.Routine(name='ready', components=[])`（`:1815-1818`）：元件清單是空的，所以這一段不走第 7 節的逐幀樣板。
- 提示相關的變數照算，只為了寫欄位：
  - `cued_item = target_item ^ relation`（`:1821`）。`relation` 是 0，所以等於 `target_item`。
  - `cue_idx = quad_content.index(cued_item)`（`:1822`），等於 `target_quad`。
  - `target_posx, target_posy = POS[target_quad]`（`:1824`）。
  - `PROBE_POS = (0.0, 0.0)`；`POS_cue = POS[cue_idx]`（`:1825`）。探測項目畫在中央；`POS_cue` 存的是探測項目學習時的角落。
- 探測項目的內容：
  - `cue_color = itemColhex[target_item]`（`:1827`）。
  - `cue_audi = snd.make(SNR_LEVELS[ITEM_SNR[target_item]], tag='probe')`（`:1828`）：另外再做一個聲音檔，不是重用學習時的那一個。
- 設到元件上：`targetC` 填色、放到 `PROBE_POS`（`:1830-1831`）；`targetAudi.setSound(cue_audi, secs=1.0, hamming=True)`、音量 1.0、`seek(0)`（`:1832-1834`）。
- 按住追蹤器：
  - `_hold_on = (RESPONSE_MODE == 'mouse')`（`:1836`）。
  - `_hold = mouse_measures.HoldTracker(MOUSE_START_RADIUS)`（`:1837`）。
  - `_hold_gate, _hold_wait = False, 0.0`（`:1838`）；`_hold_clock = core.Clock()`，0 = 起始圈出現（`:1839`）。
  - 滑鼠模式就把游標顯示出來（`:1840-1841`）。
- 寫 `ready.started`（`:1843-1846`）。

等按住的迴圈（`:1848-1869`，只有滑鼠模式會進去）：

1. 先讀一次滑鼠，呼叫 `_hold.update(x, y, 左鍵是否按著, False, _hold_clock.getTime())`（`:1852-1853`）。所以左鍵本來就按在中央的話，直接通過（註解 `:1856`）。
2. `_w0 = _hold_clock.getTime()`（`:1857`）。
3. `while not _hold.ready:`（`:1858`）。每一圈：
   - 等超過 `MOUSE_HOLD_HINT_SEC`（3.0 秒）就畫 `hold_hint`（`:1859-1860`）。
   - 畫 `start_circle`（`:1861`），`win.flip()`（`:1862`）。這時畫面上只有起始圈（和提示字）。
   - 按 Esc：直接 `endExperiment` 並 `return`（`:1863-1865`）。
   - 再讀滑鼠、再 `_hold.update(…)`（`:1866-1867`）。
4. 跳出後：`_hold_wait = _hold_clock.getTime() - _w0`（等了多久，`:1868`）；`_hold_gate = True`（`:1869`）。

- 這個等待沒有時間上限（推論：迴圈的條件只有 `_hold.ready`，`:1858`）。
- 什麼算「按住了」由 `mouse_measures.HoldTracker` 決定；註解的說法是：按下是從圈上開始的、沒有放開、游標還在圈上（`:1855`）。
- 按鍵模式：`_hold_on` 是 `False`，整個迴圈不跑，遮蔽結束就直接到作答畫面。

結束（`:1871-1891`）：

- 寫 `ready.stopped`（`:1872-1873`）。
- 寫原本提示 routine 的那些欄位，再加一欄 `procedure = 'no_cue'`（`:1874-1888`），見第 12 節。
- `routineTimer.reset()`（`:1891`）：上面的等待不算進 routine 時鐘，作答畫面從 0 開始。

### 10.4 task（作答畫面），`:1893-2085`

元件：`FRAMES + [targetC, targetAudi, key_resp_2]`（`:1897`），也就是四個空框、探測色塊、探測聲音、鍵盤。

準備（`:1902-1946`）：

- 再定義一次 `d` 與 `POS`（`:1903-1904`），值和 study 裡的一樣。
- `final_value`：四個項目的色碼（`:1906`）；`TXT`：四個項目的音節標籤，SNR 大於 0 是 `'[bi]'`，否則 `'[pi]'`（`:1907-1908`）。這兩個不拿來畫，只用來寫欄位（`:2124-2126`）。
- **`opt_perm = [int(x) for x in quad_content]`（`:1913`）**；`UR_item, UL_item, BL_item, BR_item = opt_perm`（`:1914`）。
  - 在原本那支，`opt_perm` 是「四個選項隨機排到四個角落」的排列（`GRTv3_ada_EN.py:2112`），`UR_item` 是右上角那個選項代表的項目。
  - 這一支沒有選項。答案是一個角落，而一個角落代表的是「學習時放在那裡的項目」，這正是 `quad_content`。所以把 `opt_perm` 設成 `quad_content`，`UR_item` 就是「右上角學過的項目」（註解 `:1910-1912`）。
  - 後面的 `SLOT_ITEM`（`:2088`）照樣用這四個名字查「角落 → 項目」，所以計分、Psi 更新、回饋的程式碼和原本一樣，不必改（註解 `:1911-1912`）。第 13 節的比對也顯示：那一段除了回饋畫的東西與一個字（#48、#49）以外，只有註解不同。
- 四個空框放到四個角落（`:1916-1917`）。
- 鍵盤元件歸零（`:1919-1921`）。
- 滑鼠用的變數：
  - `_mt_x, _mt_y, _mt_t, _mouse_slot = [], [], [], None`（`:1924`）：軌跡的 x、y、時間，和被點的角落。
  - `_hold_ok = bool(_hold_on and _hold.ok)`（`:1925`）：作答畫面開始時是否還按在圈上。
  - `_drag = mouse_measures.DragAnswer(dict(zip(NAMES, POS)), MOUSE_HIT_W, MOUSE_HIT_H, held=_hold_on and _hold.ready, down=_hold_on and _hold.prev_down)`（`:1926-1927`）：追蹤「拖 → 放 → 點」的物件。目標是四個角落名稱對座標；點擊範圍 4.0 × 4.0。
- 寫 `task.started`，樣板的其餘部分（`:1929-1946`）。

逐幀（`:1951-2075`）：

1. 四個空框和探測色塊一起出現（`:1962-1974`）
   - 一個迴圈處理 `FRAMES + [targetC]` 五個東西（`:1963`）。
   - 都在 0 秒開始（`:1964`），寫 `元件名.started`（`:1971`），`setAutoDraw(True)`（`:1974`）。
   - 沒有結束的條件：它們一直留到作答為止（註解 `:1962`）。
2. 探測聲音 `targetAudi`（`:1976-2002`）
   - 0 秒開始（`:1979`），寫 `targetAudi.started`（`:1985`），`play(when=win)`（`:1988`）。和框、色塊同一幀開始。
   - 過了 1.0 秒或播完就停（`:1993-2002`）。只播一次。
3. 作答 `key_resp_2`（`:2004-2041`）
   - 0 秒開始（`:2008`）。開始那一幀：寫 `key_resp_2.started`（`:2015`）；在下一次畫面更新時把它的時鐘歸零（`:2020`）、清掉舊按鍵（`:2021`）；滑鼠模式再把游標設成看得見（`:2022-2023`）。所以反應時間的 0 = 作答畫面出現。
   - 開始那一幀 `waitOnFlip = True`（`:2019`），不讀作答；從下一幀起才讀。
   - **滑鼠分支**（`:2024-2032`，`RESPONSE_MODE == 'mouse'`）每一幀：
     - 讀游標位置（`:2025`）。
     - 把 x、y、時間（`key_resp_2.clock.getTime()`）各加到 `_mt_x`、`_mt_y`、`_mt_t`（`:2026`）。每幀一個點。
     - `_mouse_slot = _drag.update(x, y, t, 左鍵是否按著)`（`:2027`）。
     - 回傳不是 `None`（= 在某個框上點了確認的那一下，`:2028`）：`key_resp_2.keys = 'mouse'`（`:2029`）、`key_resp_2.rt = 這一幀的時間`（`:2030`）、`key_resp_2.duration = None`（`:2031`）、`continueRoutine = False`（`:2032`）。
   - **按鍵分支**（`:2033-2041`）：讀 `i`、`o`、`k`、`l`（`:2034`）；有鍵就記最後一個鍵的名稱、`rt`、`duration`（`:2037-2039`），結束 routine（`:2041`）。
4. Esc、暫停、結束判斷同樣板（`:2043-2075`）。框、色塊、鍵盤都不會自己變成 `FINISHED`，所以這一段只會因為作答而結束（推論：沒有時間上限）。

結束（`:2077-2085`）：

- 所有元件停止自動畫（`:2078-2080`）：框和探測色塊這時才消失。
- 寫 `task.stopped`（`:2082-2084`）。
- `targetAudi.pause()`（`:2085`）：聲音還沒播完就作答的話，把它停掉，免得疊到下一題的學習項目。

### 10.5 作答之後（`:2086-2268`）

這一大段是手寫的（標記 `# Run 'End Routine' code from recog`，`:2086`）。

1. 角落 → 項目（`:2087-2104`）
   - `KEY_TO_SLOT = {'i': 'UL', 'o': 'UR', 'k': 'BL', 'l': 'BR'}`（`:2087`）。
   - `SLOT_ITEM = {'UR': UR_item, 'UL': UL_item, 'BL': BL_item, 'BR': BR_item}`（`:2088`）。
   - `pressed_key = key_resp_2.keys`；是清單就取最後一個（`:2090-2092`）。
   - 滑鼠模式先把游標藏起來（`:2094-2095`）。
   - 滑鼠模式且有點到：`chosen_slot = _mouse_slot`，`chosen_item = SLOT_ITEM[chosen_slot]`（`:2096-2098`）。
   - 否則按的鍵在表裡：`chosen_slot = KEY_TO_SLOT[pressed_key]`，`chosen_item` 同樣查表（`:2099-2101`）。
   - 都不是：兩個都是 `None`（`:2102-2104`）。
2. 判定結果 `outcome`（`:2106-2113`）

   | 條件 | `outcome` |
   |---|---|
   | `chosen_item is None` | `'noresp'`（`:2106-2107`） |
   | `chosen_item == target_item` | `'correct'`（`:2108-2109`） |
   | `chosen_item == cued_item` | `'intrusion'`（`:2110-2111`） |
   | 其餘 | `'other'`（`:2112-2113`） |

   - `is_correct = (outcome == 'correct')`（`:2115`）。
   - `err_rel`：答錯時是 `chosen_item ^ target_item`（1 = 只差顏色、2 = 只差聲音、3 = 都差），答對或沒作答是 `None`（`:2117`）。
3. 寫作答的欄位（`:2119-2132`），見第 12 節。
4. 滑鼠軌跡與指標（`:2133-2160`，只有滑鼠模式）
   - `_init_late = False`（`:2133`）。
   - `_mm, _mt_end, _mt_confirm = mouse_measures.measures_to_release(_mt_x, _mt_y, _mt_t, dict(zip(NAMES, POS)), chosen_slot, _drag.release_t, _drag.release_slot)`（`:2138-2139`）。註解：指標描述的是「移動」，算到在框上放開左鍵為止；從放開到確認那一點的時間另外記成 `mt_confirm_time`（`:2136-2137`）。
   - `_init_late`：`MOUSE_INIT_LIMIT` 不是 `None`，而且起動時間 `init_time` 沒有值或超過它（`:2140`）。現在 `MOUSE_INIT_LIMIT` 是 `None`，所以永遠是 `False`（推論）。
   - `_drag_ok = _drag.drag_ok(_hold_ok)`（`:2141`）。
   - 寫滑鼠的欄位（`:2142-2160`），見第 12 節。指標的欄名來自 `mouse_measures.columns(...)`；名字不是 `mt_` 開頭的就在前面加 `mt_`（`:2159-2160`）。
5. 聲音紀錄（`:2162-2163`）：`snd.drain_log()` 的每一筆寫成欄位 `'snd_' + tag`，內容是該筆的 `summary`。
6. 練習答對數（`:2165-2166`）：練習階段且 `outcome == 'correct'` 就 `practice_correct += 1`。
7. 滑鼠練習的重新計分（`:2167-2172`）：只看顏色對不對（`(chosen_item & 1) == (target_item & 1)`，`:2169`），因為有兩個角落的項目內容完全一樣（`:2168`）。`outcome` 改成 `'correct'` 或 `'other'`，重寫 `outcome`、`is_correct` 兩欄（`:2170-2172`）。
8. Psi 更新（`:2174-2191`）
   - 條件：校準階段而且有作答（`:2174`）。
   - 顏色校準：`adapt_resp = chosen_item & 1`（1 = 第 1 個顏色，註解寫 pink），`agrt._psi1.update(adapt_resp)`（`:2175-2177`）。
   - 聲音校準：`adapt_resp = 1 if (chosen_item >> 1) == 0 else 0`（1 = 高 SNR，註解寫 `[bi]`），`agrt._psi2.update(adapt_resp)`（`:2178-2180`）。
   - `adapt_corr = int(adapt_resp == int(adapt_x > 0))`（`:2181`）：作答和這一題 x 的正負號是否一致。
   - 用它重寫 `outcome`、`is_correct`（`:2182-2185`）。所以校準階段只計被校準的那一維。
   - 沒作答或不是校準：`adapt_resp = adapt_corr = None`（`:2186-2187`）。沒作答的校準題不更新 Psi（推論：`:2174` 的條件）。
   - 校準階段一律寫 `adapt_x`、`adapt_resp`、`adapt_corr`（`:2188-2191`）。
9. 校準最後一題：算出主實驗的水準（`:2193-2216`）
   - 條件：`trial_i == N_ADAPT - 1`（`:2193`）。
   - `_lams = agrt.estimateLambda()`（`:2194`）：兩維各自的 (α, β) 估計。
   - `(_c_lo, _c_hi), (_s_lo, _s_hi) = agrt.estimateGRTintensities(OVERALL_ACC, _lams)`（`:2195`）。
   - 顏色夾在顏色表範圍內（`:2196-2197`）；SNR 夾在 `±SNR_LIM`（`:2198-2199`）。
   - `COLOUR_ARC = [_c_lo, _c_hi]`、`COLOUR_HEX` 跟著算（`:2200-2201`）；`AUDIO_HI, AUDIO_LO = _s_hi, _s_lo`（`:2202`）。之後的練習與主實驗都用這組。
   - `agrt.savePosterior(filename + '_posterior')`（`:2203`）。
   - 寫 `psi_*`、`final_*`、`snr_token`、`snr_lim` 幾欄（`:2204-2213`），印出（`:2214-2216`）。
10. 滑鼠的提醒（`:2218-2226`）
    - `_mouse_notes = []`（`:2219`）。只有滑鼠模式會加：
    - `_init_late` → `MOUSE_LATE_TEXT`（`:2221-2222`）。
    - `not _hold_ok` → `MOUSE_HOLD_TEXT`（`:2223-2224`）。
    - 否則有選角落但 `not _drag_ok` → `MOUSE_DRAG_TEXT`（`:2225-2226`）。
11. 回饋（`:2227-2252`）
    - 條件：不是主實驗，且 `FEEDBACK_PRE_MAIN`（`:2227`）。
    - 哪些項目算對 `_fb_ok`（`:2228-2233`）：

      | 階段 | 算對的條件 |
      |---|---|
      | `'adapt_col'`、`'practice_mouse'` | 顏色位元和探測項目相同（`:2228-2229`） |
      | `'adapt_snd'` | 聲音位元和探測項目相同（`:2230-2231`） |
      | 其餘（練習） | 就是探測項目（`:2232-2233`） |

    - `_slot_pos`：角落名稱 → 座標（`:2234`）。
    - 畫四個空框（`:2237-2238`）；對 `SLOT_ITEM` 裡每個算對的角落，把 `fb_frame` 移過去畫一次（`:2239-2242`）。校準與滑鼠練習會框到兩個角落（推論：四個項目裡有兩個同一個位元）。探測色塊不畫（註解 `:2235-2236`）。
    - 文字：`'Correct'`、`'No response'` 或 `'Wrong'`（`:2243-2244`），加一行 `'The correct corner is framed.'`（`:2245`），有提醒再接在後面（`:2246-2247`）。
    - `adapt_text.draw()`、`win.flip()`、等 `FEEDBACK_SEC`（1.5 秒）（`:2248-2250`）；再 `win.flip()` 清空、等 0.3 秒（`:2251-2252`）。
12. 主實驗只顯示提醒（`:2253-2259`）：有提醒才顯示，等 1.0 秒，清空後等 0.3 秒。主實驗沒有對錯回饋。
13. 鍵盤元件的欄位（`:2260-2266`）：`key_resp_2.keys`；有作答再寫 `key_resp_2.rt`、`key_resp_2.duration`。這三欄是用 `trials.addData` 寫的（`:2263-2266`），其他欄位都用 `thisExp.addData`。
14. `routineTimer.reset()`（`:2268`）。

### 10.6 rest（休息頁），`:2270-2452`

元件：`rest_text`、`rest_key`（`:2274`）。每題都會走到這裡，但只有階段交界才真的顯示。

準備（`:2279-2322`）：

- `n_done = trial_i + 1`（`:2280`）：做完幾題（滑鼠練習期間是負數或 0）。
- `_key_lines`：四個按鍵的提示，只有按鍵模式才有內容（`:2282-2283`）。
- 選訊息：

  | 條件 | 訊息 | 行 |
  |---|---|---|
  | `n_done == 0 and N_MP > 0` | `MOUSE_PRACTICE_DONE`：滑鼠練習結束，第 1 部分（顏色校準）開始，之後每題都算 | `:2285-2286` |
  | `n_done == N_ADAPT_COL` | 第 1 部分結束；第 2 部分是同樣的作業，這次調整聲音，色塊都同色；休息一下 | `:2287-2293` |
  | `n_done == N_ADAPT` | 第 2 部分結束；接著是 `N_PRACTICE` 題練習，答完仍會框出正確的角落 | `:2294-2300` |
  | `n_done == N_PRE` | 練習結束；答對幾題與百分比（`:2302`、`:2305`）；覺得像在猜請告訴實驗者；主實驗開始、沒有回饋、分 `n_blocks` 個區塊 | `:2301-2310` |
  | `n_done > N_PRE`、剛好做完一個區塊、且不是最後一題 | 第幾個區塊結束（`done_blocks`，`:2312`）；休息 | `:2311-2317` |
  | 其餘 | `continueRoutine = False`，訊息是空字串：這一題不顯示休息頁 | `:2318-2320` |

- 最後一個區塊做完時 `n_done == N_TRIALS`，不符合 `:2311` 的條件，所以沒有休息頁；迴圈結束後直接 `endExperiment`（`:2473`）。檔案裡沒有結束語的畫面（推論：`:2469-2473` 之間沒有別的東西）。
- `rest_text.setText(rest_msg)`（`:2322`）。

逐幀（`:2350-2441`）：文字與鍵盤都從 0 秒開始（`:2364`、`:2385`）；只收空白鍵（`:2400`）。

結束（`:2443-2452`）：寫 `rest.stopped`（`:2450`）；`routineTimer.reset()`（`:2452`）。按的鍵沒有寫進資料。

### 10.7 一題的收尾（`:2453-2469`）

- 把 `thisTrial` 標成 `FINISHED`（`:2454-2455`）。
- 迴圈被要求暫停就在這裡暫停（`:2457-2465`）。
- **`thisExp.nextEntry()`（`:2466`）**：換到資料檔的下一列。手寫的，原因見 10.0。
- **`savePartial(thisExp)`（`:2467`）**：每做完一題就把全部資料存一次。
- 迴圈跑完：`trials.status = FINISHED`（`:2469`），`endExperiment(thisExp, win=win)`（`:2473`）。

## 11. `run()` 之後的函式與主程式段（`:2476-2599`）

### 11.1 `savePartial(thisExp)`（`:2476-2503`）

- 用途（docstring `:2478-2483`）：程式或機器中途掛掉時，留下已做完的題目。
- 取 `thisExp.entries` 的每一列（`:2487`）與場次資訊 `extraInfo`（`:2488`）。
- 欄位順序：各列出現過的鍵依出現順序，再補上場次資訊裡還沒有的鍵（`:2489-2494`）。
- 先寫到 `<資料檔名>_partial.csv.tmp`（`:2495-2500`，編碼 `utf-8-sig`，每列把場次資訊併進去），再用 `os.replace` 換成 `<資料檔名>_partial.csv`（`:2501`）。這樣寫到一半當掉也不會留下半個檔。
- 任何錯誤只印出來，不中斷實驗（`:2502-2503`）。

### 11.2 `saveData(thisExp)`（`:2506-2522`）

- `thisExp.saveAsWideText(filename + '.csv', delim='auto')`（`:2518`）；`thisExp.saveAsPickle(filename)`（`:2519`）。
- 完整的 `.csv` 存在、`_partial.csv` 也存在時，把 `_partial.csv` 刪掉（`:2521-2522`）。

### 11.3 `endExperiment(thisExp, win=None)`（`:2525-2556`）

- 停掉目前 routine 的播放元件（`:2540-2542`）。
- 清掉所有自動畫的東西，再更新一次畫面（`:2543-2548`）。
- 主控台訊息等級調回 `WARNING`（`:2550`）；狀態設成 `FINISHED`（`:2552`）。
- 執行 `runAtExit` 裡的函式（`:2554-2555`）；`logging.flush()`（`:2556`）。
- 它不關視窗、不結束程式（docstring `:2529`）。

### 11.4 `quit(thisExp, win=None, thisSession=None)`（`:2559-2581`）

- `thisExp.abort()`（`:2570`）：避免離開時再存一次。
- 更新一次畫面後關視窗（`:2572-2576`）；`logging.flush()`（`:2577`）；有 `thisSession` 就停掉（`:2578-2579`）；`core.quit()`（`:2581`）。

### 11.5 主程式段（`:2585-2599`）

直接執行這個檔時，依序：

1. `showExpInfoDlg`（`:2587`）
2. `setupData`（`:2588`）
3. `setupLogging`（`:2589`）
4. `setupWindow`（`:2590`）
5. `setupDevices`（`:2591`）
6. `run(…, globalClock='float')`（`:2592-2597`）
7. `saveData`（`:2598`）
8. `quit`（`:2599`）

- 中途按 Esc 時，`run` 先呼叫 `endExperiment` 再 `return`（例 `:824-825`），接著照樣走到 `saveData` 與 `quit`（推論：從這裡的呼叫順序）。

## 12. 寫進資料檔的欄位（依寫入的位置）

一題一列。每個場次另外有 `expInfo` 的欄位（`participant`、`session`、`date`、`expName`、`expVersion`、`psychopyVersion`、`audio_device`，`:73-81`；`frameRate`，`:250`；`expStart`，`:724`）與 `piloting`（`:167`）。

### 12.1 時間戳（Builder 樣板自動寫的）

| 段落 | 欄位 | 行 |
|---|---|---|
| 每題開頭 | `thisRow.t` | `:1146` |
| study | `study.started`、`study.stopped` | `:1274`、`:1627` |
| study | `Fixation.started` / `.stopped` | `:1314`、`:1333` |
| study | `audiUR.started` / `.stopped`、`colorUR.started` / `.stopped` | `:1347`、`:1361`、`:1376`、`:1395` |
| study | `audiUL…`、`colorUL…` | `:1409`、`:1423`、`:1438`、`:1457` |
| study | `audiBL…`、`colorBL…` | `:1471`、`:1485`、`:1500`、`:1519` |
| study | `audiBR…`、`colorBR…` | `:1533`、`:1547`、`:1562`、`:1581` |
| mask | `mask.started`、`mask.stopped` | `:1663`、`:1790` |
| mask | `maskUR.started` / `.stopped` 等四組（欄名由元件名組成） | `:1703`、`:1717` |
| mask | `maskAudi.started` / `.stopped` | `:1731`、`:1744` |
| ready | `ready.started`、`ready.stopped` | `:1846`、`:1873` |
| task | `task.started`、`task.stopped` | `:1932`、`:2084` |
| task | `frameUR.started`、`frameUL.started`、`frameBL.started`、`frameBR.started`、`targetC.started`（欄名由元件名組成；沒有 `.stopped`） | `:1971` |
| task | `targetAudi.started` / `.stopped` | `:1985`、`:1999` |
| task | `key_resp_2.started` | `:2015` |
| rest | `rest.started`、`rest_text.started`、`rest_key.started`、`rest.stopped` | `:2331`、`:2371`、`:2392`、`:2450` |

- `targetAudi.stopped` 只有聲音在作答前就播完（或滿 1 秒）才會寫；作答早於那個時刻的話，逐幀迴圈已經結束，走不到 `:1999`（推論）。
- 歡迎頁與說明頁各自一列：`Intro.started`（`:745`）、`text.started`（`:782`）、`key_resp.started`（`:803`）、`Intro.stopped`（`:861`）、`key_resp.keys` / `.rt` / `.duration`（`:865-868`）；`instruction_normal.started`（`:999`）、`instruction_normal_text.started`（`:1038`）、`instruction_normal_key.started`（`:1059`）、`instruction_normal.stopped`（`:1118`）。

### 12.2 study 結束時（`:1629-1642`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `phase` | 階段名稱 | `:1629` |
| `is_practice` | 練習或滑鼠練習就是 `True` | `:1630` |
| `trial_i` | 題號（滑鼠練習是 -6 … -1） | `:1631` |
| `colour_arc_lo`、`colour_arc_hi` | 這一題兩個顏色的弧長 | `:1632-1633` |
| `snr_hi`、`snr_lo` | 這一題兩個 SNR（dB） | `:1634-1635` |
| `quad_content` | 四個角落各放哪個項目（字串） | `:1636` |
| `time_perm` | 四個角落各是第幾個出現（字串） | `:1637` |
| `target_serial` | 探測項目第幾個出現 | `:1638` |
| `studyUR`、`studyUL`、`studyBL`、`studyBR` | `色碼|聲音檔|t=出現時刻` | `:1639-1642` |

### 12.3 mask 結束時（`:1793-1804`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `mask_onset`、`mask_offset` | 遮蔽元件最早的開始、最晚的結束（全域時間） | `:1793-1794` |
| `mask_dur` | `MASK_DUR`；沒有元件時是 0.0 | `:1795` |
| `mask_visual`、`mask_audio` | 兩個開關 | `:1796-1797` |
| `mask_vis_seed` | 雜訊圖的種子 | `:1798` |
| `mask_noise_seed`、`mask_noise_db`、`mask_noise_rms` | 噪音的種子、dB、音量 | `:1799-1801` |
| `mask_ref_rms` | 參考音量 `MASK_REF_RMS` | `:1802` |
| `snd_mask` | 噪音的摘要字串（聽覺遮蔽開著才寫） | `:1803-1804` |

### 12.4 ready 結束時：提示的欄位照留（`:1875-1888`）

註解（`:1874`）：這些是原本提示 routine 的欄位，留著讓分析程式也能讀這個檔；`procedure` 用來分辨兩支程式。

| 欄位 | 這一支裡的值 | 行 |
|---|---|---|
| `procedure` | `'no_cue'`（這一支才有的欄位） | `:1875` |
| `cue_valid` | 永遠 1。**不代表有顯示提示** | `:1876` |
| `relation` | 永遠 0 | `:1877` |
| `relation_name` | 永遠 `'valid'` | `:1878` |
| `target_item` | 探測項目 0–3 | `:1879` |
| `cued_item` | 等於 `target_item` | `:1880` |
| `target_quad` | 探測項目學習時的角落（0 = UR、1 = UL、2 = BL、3 = BR）= 正確答案 | `:1881` |
| `cue_idx` | 等於 `target_quad` | `:1882` |
| `cue_color` | 探測色塊的色碼 | `:1883` |
| `cue_audi` | 探測聲音的檔案 | `:1884` |
| `target_snr`、`cued_snr` | `'hi_snr'` 或 `'lo_snr'`；兩欄相同 | `:1885-1886` |
| `POS_cue` | 探測項目學習時角落的座標（不是探測色塊畫的位置） | `:1887` |
| `target_pos` | 同一個座標 | `:1888` |

### 12.5 作答之後

作答（`:2119-2132`）：

| 欄位 | 內容 | 行 |
|---|---|---|
| `opt_perm` | 這一支等於 `quad_content` | `:2119` |
| `pressed_key` | 按的鍵；滑鼠作答是 `'mouse'` | `:2120` |
| `chosen_slot` | 選的角落 `'UR'` / `'UL'` / `'BL'` / `'BR'` | `:2121` |
| `chosen_item` | 那個角落學過的項目 | `:2122` |
| `chosen_color`、`chosen_label` | 那個項目的色碼與音節標籤 | `:2124-2125` |
| `target_label` | 探測項目的音節標籤 | `:2126` |
| `outcome` | `'correct'` / `'intrusion'` / `'other'` / `'noresp'`；校準與滑鼠練習會被重寫（`:2171`、`:2184`） | `:2127` |
| `err_rel`、`err_rel_name` | 答錯時錯在哪一維 | `:2128-2129` |
| `is_correct` | 是否答對；同樣會被重寫（`:2172`、`:2185`） | `:2130` |
| `rt` | 反應時間（秒，從作答畫面出現算起） | `:2131` |
| `response_mode` | `'mouse'` 或 `'keys'` | `:2132` |

滑鼠（`:2142-2160`，只有滑鼠模式）：

| 欄位 | 內容 | 行 |
|---|---|---|
| `mt_x`、`mt_y` | 游標軌跡（JSON 字串，度，四捨五入到 3 位） | `:2142-2143` |
| `mt_t` | 每個點的時間（秒，從作答畫面出現算起，4 位） | `:2144` |
| `mt_clicks_outside` | `_drag.clicks_outside` | `:2145` |
| `init_limit_s` | `MOUSE_INIT_LIMIT`（現在是 `None`） | `:2146` |
| `init_late` | 起動太慢的標記（現在永遠 0，推論） | `:2147` |
| `mt_end` | `measures_to_release` 回傳的第二個值（指標算到哪裡為止） | `:2148` |
| `mt_confirm_time` | 在框上放開 → 確認那一點，隔了幾秒 | `:2149` |
| `drag_ok` | 是否從圈一路按著拖到框上 | `:2150` |
| `mt_release_ms`、`mt_release_slot`、`mt_releases` | `_drag.release_t`（換成毫秒）、`_drag.release_slot`、`_drag.releases` | `:2151-2153` |
| `hold_ok` | 作答畫面開始時是否還按在圈上 | `:2154` |
| `hold_broken` | `_hold.broken` | `:2155` |
| `hold_press_ms` | 圈出現 → 第一次按在圈上（毫秒） | `:2156` |
| `hold_wait_ms` | 圈出現 → 按住，也就是作答畫面等了多久（毫秒） | `:2157` |
| `hold_ignored` | `_hold.ignored` | `:2158` |
| `mt_<指標名>` | `mouse_measures.columns(...)` 列出的每個指標。清單在 `mouse_measures.py:68-69`（`rt`、`init_time`、`move_time`、…、`mt_n`、`mt_hz`）加上每個角落一個 `closest_<角落>`（`mouse_measures.py:221-223`） | `:2159-2160` |

其他：

| 欄位 | 內容 | 行 |
|---|---|---|
| `snd_<tag>` | 這一題做過的每個聲音的摘要。tag 是 `item0`–`item3`（`:1201`）與 `probe`（`:1828`），所以是 `snd_item0` … `snd_item3`、`snd_probe`（推論：欄名由 tag 組成） | `:2162-2163` |
| `adapt_x`、`adapt_resp`、`adapt_corr` | 校準階段：Psi 提議的 x、送給 Psi 的作答、是否一致 | `:2189-2191` |
| `psi_col_alpha`、`psi_col_beta`、`psi_snd_alpha`、`psi_snd_beta` | 只在校準最後一題：兩維的 α、β | `:2204-2207` |
| `final_colour_arc_lo`、`final_colour_arc_hi`、`final_snr_hi`、`final_snr_lo` | 只在校準最後一題：主實驗用的水準 | `:2208-2211` |
| `snr_token`、`snr_lim` | 只在校準最後一題：`SND_TOKEN`、`SNR_LIM` | `:2212-2213` |
| `key_resp_2.keys`、`key_resp_2.rt`、`key_resp_2.duration` | 鍵盤元件的原始紀錄 | `:2263-2266` |

### 12.6 檔案

| 檔案 | 誰寫的 | 行 |
|---|---|---|
| `data/<participant>_GRTv3_nocue_<date>.csv` 與同名的 pickle 檔 | `saveData` | `:152`、`:2518-2519` |
| `…_partial.csv` | `savePartial`，每題一次；完整檔存好後刪掉 | `:2501`、`:2521-2522` |
| `….log` | `setupLogging` | `:196` |
| `…_snr/` 資料夾（學習、探測的聲音檔與遮蔽噪音） | `SNRStimulus`、`make_mask_noise` | `:900`、`:935` |
| `…_posterior` | `agrt.savePosterior`，校準最後一題 | `:2203` |

## 13. 和 `GRTv3_ada_EN.py` 不同的地方

做法：`diff -U0 GRTv3_ada_EN.py GRTv3_nocue_EN.py`，共 50 個不同的區段。下表照順序列出（相鄰且屬於同一件事的合成一列）。「原」= `GRTv3_ada_EN.py`（2953 行），「無提示」= `GRTv3_nocue_EN.py`（2599 行）。「（無）」表示那一邊沒有對應的行。

| # | 原（行） | 無提示（行） | 差在哪 |
|---|---|---|---|
| 1 | （無，插在 11 之後） | 12–24 | 檔頭多一段：這一支是什麼、和原本哪裡不同 |
| 2 | 55 | 68 | `expName`：`'GRTv3_ada'` → `'GRTv3_nocue'` |
| 3 | 413 | 426 | 說明頁文字：改成「項目在中央再出現、選它出現過的角落」 |
| 4 | 441–444 | 454–459 | `N_VALID_PER_CELL = 24`、`N_INVALID_PER_CELL = 4` → `N_PER_CELL = 36` |
| 5 | 448–451 | 463–464 | 格子：原本每格 1 種正確 + 3 種錯誤的提示；這裡每格只有一種 |
| 6 | 475–484 | 488–502 | 作答方式的說明註解重寫 |
| 7 | 486–489 | 504–509 | `MOUSE_INIT_LIMIT`：`1.0` → `None` |
| 8 | 491 | 511 | `MOUSE_HIT_W, MOUSE_HIT_H`：`7.0, 9.5` → `4.0, 4.0` |
| 9 | 493 | 513 | `MOUSE_HOLD_HINT_SEC` 的註解（值一樣是 3.0） |
| 10 | 495–496 | 515–516 | `MOUSE_HOLD_TEXT`、`MOUSE_DRAG_TEXT`：`options` / `option` → `frames` / `frame` |
| 11 | 502–503 | 522–523 | `KEYS_INSTRUCTION`、`MOUSE_INSTRUCTION` 的文字 |
| 12 | 506–511 | 526–528 | 練習計畫：原本 10 題正確 + 5 題錯誤的提示；這裡從 16 格抽 15 格 |
| 13 | 617–620 | 634–661 | 元件：`Cue`（提示框）沒了，換成 `frameUR`、`frameUL`、`frameBL` 與 `frameBR` 的開頭 |
| 14 | （無，插在 624 之後） | 666 | 多一行 `FRAMES = [...]` |
| 15 | 642–705 | 684 | 元件：`BOX`（方盒圖）、`UL` / `UR` / `BL` / `BR`（選項標籤）、`vUL` / `vUR` / `vBL` / `vBR`（選項色塊）沒了，剩一行註解 |
| 16 | 707 | 686 | `resp_mouse` 的註解 |
| 17 | 985 | 964 | `fb_frame` 的大小：`7.0 × 9.5` → `4.0 × 4.0` |
| 18 | 1832–1836 | 1811–1817 | routine 名稱 `cue` → `ready`；元件清單 `[Cue, targetC, targetAudi]` → `[]` |
| 19 | 1838 | 1819 | `cue.status` → `ready.status` |
| 20 | 1840–1845 | 1821–1823 | 註解改寫；`cue_posx, cue_posy` 那一行沒了 |
| 21 | 1847–1848 | 1825–1826 | 多了 `PROBE_POS = (0.0, 0.0)` |
| 22 | 1851–1852 | 1829 | `Cue.setPos(POS_cue)` 沒了 |
| 23 | 1854 | 1831 | `targetC.setPos`：提示的角落 → 中央 |
| 24 | 1858 | 1835 | 註解 |
| 25 | 1861–1862 | 1838–1839 | 註解 |
| 26 | 1865–1921 | 1842–1860 | 原本：2 秒的逐幀迴圈，1 秒時若沒按住就停住等，等的時間用 `routineTimer.addTime` 扣掉。這裡：沒有逐幀迴圈，只有一個等按住的迴圈 |
| 27 | 1923–2052 | （無） | `Cue`、`targetC`、`targetAudi` 的逐幀區塊與迴圈尾端（Esc、暫停、結束判斷）整段沒了 |
| 28 | 2054–2063 | 1863–1875 | 等待迴圈的後半；結束段改成 `ready` 的；多一欄 `procedure` |
| 29 | 2077–2086 | 1889–1892 | 原本用固定 2 秒的 non-slip 校正（從時鐘扣掉預定長度）；這裡改成 `routineTimer.reset()` |
| 30 | 2091 | 1897 | task 的元件清單 |
| 31 | 2099–2101 | （無） | `GAP`、`POS_TXT`、`POS_COL`（選項的標籤與色塊位置）沒了 |
| 32 | 2107–2112 | 1910–1913 | `opt_perm`：隨機排列 → `quad_content` |
| 33 | 2114–2136 | 1915–1917 | 設定選項標籤與色塊的 23 行 → 把四個框放到四角 |
| 34 | 2141–2142 | 1922–1923 | 註解 |
| 35 | 2144 | 1925 | `_hold_ok` 的註解 |
| 36–39 | 2181–2360 | 1962–2003 | task 逐幀：`BOX`、四個標籤、四個色塊各一段 → 一個迴圈處理四個框與探測色塊，加上探測聲音的開始與結束 |
| 40 | 2385 | 2028 | 註解 |
| 41 | （無，插在 2441 之後） | 2085 | 多一行 `targetAudi.pause()` |
| 42 | 2479 | 2123 | 註解 |
| 43 | 2492 | 2136 | 註解 |
| 44 | 2500 | 2144 | 註解 |
| 45 | 2505–2506 | 2149–2150 | 註解 |
| 46 | 2513 | 2157 | `hold_wait_ms` 的註解：意思從「提示項目晚了多久」變成「作答畫面等了多久」 |
| 47 | 2524 | 2168 | 註解 |
| 48 | 2591 | 2235–2237 | 回饋：原本重畫八個選項元件；這裡畫四個空框 |
| 49 | 2599 | 2245 | 回饋文字 `option` → `corner` |
| 50 | 2652 | 2298 | 休息頁文字 `option` → `corner` |

兩邊完全相同的大段（同一次 `diff` 的結果，相同的行數 40 行以上的才列）：

| 原（行） | 無提示（行） | 內容 |
|---|---|---|
| 12–54 | 25–67 | 原本的檔頭說明、匯入 |
| 56–412 | 69–425 | 全域設定、`run()` 之前的函式、`run()` 開頭、歡迎頁元件 |
| 512–616 | 529–633 | `trial_plan` 的合成、滑鼠練習計畫、顏色表、學習階段的元件 |
| 708–984 | 687–963 | 休息頁元件、計時器、歡迎頁、Psi／聲音／遮蔽的設定 |
| 986–1831 | 965–1810 | 兩個 Psi、說明頁、試次迴圈的開頭、**study 與 mask 整段** |
| 2386–2441 | 2029–2084 | task 的作答分支後半、迴圈尾端、結束段 |
| 2525–2590 | 2169–2234 | 滑鼠練習的計分、Psi 更新、算出主實驗水準、提醒、回饋的判定 |
| 2600–2651 | 2246–2297 | 回饋的後半、休息頁的準備前半 |
| 2653–2953 | 2299–2599 | 休息頁的其餘、收尾、四個存檔／收尾函式、主程式段 |

- 作答之後那一大段（原 2442–2622、無提示 2086–2268）裡的差別是 #42–#49：其中 #48（回饋畫什麼）與 #49（回饋文字的一個字）是程式碼，#42–#47 都只是註解。計分、Psi 更新、算水準的程式碼一行都沒變。#41（多一行停聲音）在這一段的前一行。

## 14. 看到但沒有動的地方

只記錄，沒有修改任何檔案。

1. `:25-26`：檔頭後半仍是原本那支的說明（例如寫「correct option framed」）。`:23` 有交代這是原程式的描述。
2. `:59`：`ButtonBox` 匯入後全檔沒有再出現。
3. `:162`：`originPath` 是寫死的另一台機器上的路徑，指向 `GRTv2.py`。
4. `:410`、`:443`：`from psychopy import monitors` 出現兩次，`monitors` 之後沒有用到。`:444` 的 `import numpy as np` 與 `:41` 重複；`:546` 的 `import json` 與 `:55` 重複。
5. `:416` 歡迎頁寫「two parts」；`:426` 說明頁寫「four parts」；滑鼠模式另外還有 6 題滑鼠練習（`:523`）。三處的說法不一樣。
6. `:524-525`：說明頁的滑鼠版本靠字串替換。`:522` 的文字只要和 `:426` 裡的那一段差一個字，就不會換、也不會報錯（推論）。現在兩者相同（這次比對過）。
7. `:559-560`（顏色 ±3.0）與 `:891`（±6 dB）的初值在 `:977-979` 被蓋掉，沒有被拿去呈現刺激；`:561-562` 仍會把 ±3.0 印出來。
8. `:898`：`SND_FEEDBACK = True` 只有定義，沒有任何地方讀它。上一行 `:897` 是一個空的 `#`。
9. `:873-879`、`:902-905`：註解框裡的標題文字不在了，只剩框線和空的 `#`（`:876` 留了一條公式）。`:450` 也是一個空的 `#`。
10. `:1838`、`:1869`：`_hold_gate` 被設了兩次，但沒有任何地方讀它。原本那支把它傳給 `_hold.update`（`GRTv3_ada_EN.py:1900` 一帶）；這裡兩次呼叫都直接傳 `False`（`:1853`、`:1867`）。
11. `:1858-1867`：等按住的迴圈只檢查 Esc，沒有其他 routine 都有的暫停檢查（例 `:2050-2058`）；Esc 在這裡是直接呼叫 `endExperiment`（`:1864`），其他地方是先把狀態設成 `FINISHED`（例 `:2044-2048`）。
12. `:1903-1904`：`d`、`POS` 在 task 的準備裡又定義一次，和 `:1205-1209` 的值相同。
13. `:1906-1908`：`final_value`、`TXT` 原本是畫選項用的；這裡沒有選項，只剩寫 `chosen_color`、`chosen_label`、`target_label` 三欄的用途（`:2124-2126`）。
14. `:2022-2023`：作答畫面開始時再把游標設成看得見；滑鼠模式下 `:1841` 已經設過一次（推論：重複）。
15. `:2110-2111`：`outcome = 'intrusion'` 這個分支到不了（推論）。`cued_item` 永遠等於 `target_item`（`:1821`），所以 `:2108` 會先成立。
16. `:504`、`:2140`、`:2221-2222`：`MOUSE_INIT_LIMIT` 是 `None`，所以 `_init_late` 永遠是 `False`，`MOUSE_LATE_TEXT`（`:510`）不會出現，`init_late` 欄永遠是 0（推論）。`:504-509` 的註解寫明這是暫定的預設值。
17. `:456-457`：`N_PER_CELL = 36` 的註解同樣寫明是暫定的預設值。
18. `:640`、`:964`：四個空框與 `fb_frame` 的大小是直接寫的 `4.0`，不是引用 `MOUSE_HIT_W`、`MOUSE_HIT_H`（`:511`）。`:964` 的註解說有測試檢查兩者一致。
19. `:612`、`:627`：`colorBL`、`colorBR` 多寫了 `units='deg'`，`colorUR`、`colorUL` 沒有（`:582`、`:597`）。視窗本來就是 `deg`（`:236`），效果相同（推論）。
20. `:934`、`:1266`：遮蔽噪音的檔名用 `trial_i` 排成四位數；滑鼠練習的 `trial_i` 是負的，檔名會是 `mask_-006_…` 這種樣子（推論：從格式字串 `:04d`）。
21. `:2031`、`:2264-2266`：滑鼠作答時 `key_resp_2.duration` 是 `None`，仍然會寫 `key_resp_2.duration` 這一欄。
22. `:2263-2266`：這三欄用 `trials.addData`，其餘欄位都用 `thisExp.addData`。
23. `:2468`：註解寫「completed N_TRIALS repeats」，實際的重複次數是 `N_TRIALS + N_MP`（`:1126`）。
24. `:869`、`:1119`：歡迎頁與說明頁各呼叫一次 `nextEntry`，所以資料檔最前面有兩列不是試次（推論）。
25. `:1876-1878`：`cue_valid = 1`、`relation = 0`、`relation_name = 'valid'` 每題都一樣，而這一支根本沒有顯示提示；要靠 `procedure`（`:1875`）分辨。這是設計上刻意留的（`:1874`），列在這裡是提醒讀資料的人。
26. `:2311-2320`、`:2469-2473`：最後一題之後沒有休息頁，也沒有結束語的畫面，直接收尾。
