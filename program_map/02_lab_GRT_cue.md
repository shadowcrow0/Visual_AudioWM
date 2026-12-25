# 02 實驗室 GRT（有提示）：`GRTv3_ada_EN.py` 的內部結構

2026-12-25。對象是現在工作目錄裡的 `GRTv3_ada_EN.py`（2953 行）。

怎麼讀這份文件：

- 單寫 `:123` 或 `:123-130` 的，都是 `GRTv3_ada_EN.py` 的行號。別的檔案會寫全名，例如 `mouse_measures.py:231`。
- 沒有標記的句子是「程式碼字面上寫的」。標了「（推論）」的是從程式碼算出來或推出來的，程式裡沒有直接寫。
- 「routine」是 PsychoPy Builder 的用語，指一段畫面（例如學習、遮蔽、提示、作答）。「元件」（component）是 routine 裡的一樣東西（一個色塊、一個聲音、一個按鍵偵測）。
- 匯入的模組（`AGRT.py`、`snr_runtime.py`、`snr_audio.py`、`mouse_measures.py`、`audio_pick.py`）只寫「呼叫了什麼、給了什麼參數」，裡面怎麼做不在這份的範圍。

---

## 總覽

1. 這支程式是實驗室版、有提示（cue）的 GRT 實驗：每題學四個「顏色＋語音」項目，接著一個遮蔽、一個提示，最後在四個選項裡選一個。`:12-13`
2. 檔案是 PsychoPy Builder 產生後手改的。最外層是幾個函式：對話框、資料檔、log、視窗、裝置、暫停、`run`、存檔、收尾。`:92-343`、`:2830-2935`
3. 幾乎所有內容都在 `run()` 裡（`:343-2827`）：先建元件與設定（`:395-1001`），再跑歡迎頁與說明頁，最後是試次迴圈（`:1162-2821`）。
4. 手寫的部分集中在四處：設定與題目計畫（`:434-527`）、Psi／聲音／遮蔽的設定（`:894-1001`）、每個 routine 的「準備」與「結束」段、作答之後的計分段（`:2442-2613`）。
5. 一場的順序：選音訊裝置（`:44`）→ 受試者對話框 → 開視窗 → 歡迎頁 → 說明頁 → 6 題滑鼠練習 → 72 題顏色校準 → 72 題聲音校準 → 15 題練習 → 主實驗 4 個區塊 × 144 題。`:525-527`
6. 迴圈總共跑 741 次（735 + 6）（推論，由 `:516`、`:520`、`:1147` 的數字算出）。
7. 一題的 routine 順序固定：study → mask → cue → task →（作答之後的計分與回饋）→ rest。`:1173`、`:1672`、`:1832`、`:2087`、`:2442`、`:2624`
8. 每題最後呼叫 `thisExp.nextEntry()` 換下一列，再呼叫 `savePartial` 把到目前為止的資料寫到 `_partial.csv`。`:2820-2821`
9. 迴圈跑完後 `endExperiment`，回到 `__main__` 存完整的 csv 與 pickle，刪掉 partial，關視窗。`:2827`、`:2952-2953`

---

## 1. 檔頭與全域設定（`:1-90`）

### 1.1 說明字串與匯入

- 說明字串寫這是 Builder v2026.1.1 在 2026 年 8 月 13 日產生的。`:4-5`
- 手寫的一行簡介：兩個維度（顏色弧長 ±24 dE00、錨點 303°；單一 /bi/ 音檔的 SNR ±18 dB）各由一個 Psi 程序校準，校準用的是完整的工作記憶作業；第 1 段校準顏色、第 2 段校準聲音，然後 `N_PRACTICE` 題練習，再進主實驗。`:13`
- PsychoPy 的匯入：`sound`、`gui`、`visual`、`core`、`data`、`event`、`logging`、`clock`、`hardware` 等，以及狀態常數（`NOT_STARTED`、`STARTED`、`FINISHED`、`PAUSED` 等）。`:17-26`
- `plugins.activatePlugins()` 在匯入時就執行。`:20`
- numpy 與其亂數函式、`os`、`sys`、PsychoPy 的 `keyboard`。`:28-35`
- `from audio_pick import setup_from_argv`、`import json`、`import mouse_measures`。`:41-43`
- `from psychopy.hardware.button import ButtonBox`。`:46`

### 1.2 音訊裝置（匯入時就執行）

- `AUDIO = setup_from_argv(sys.argv, require_headphones=True)`：呼叫 `audio_pick.py` 選輸出裝置，並要求一定要是耳機。`:44` 這一行在模組最外層，所以在對話框出現之前就跑。（推論）
- 上方註解列出指定裝置的三種方式（`--audio-device "NAME"`、環境變數 `VAWM_AUDIO_DEVICE`、`python audio_pick.py --set "NAME"`），以及 `--require-headphones`、`--list-audio` 兩個旗標。`:37-40`

### 1.3 全域變數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `deviceManager` | `hardware.DeviceManager()` | 管理鍵盤、喇叭等裝置 | `:50` |
| `_thisDir` | 這支程式所在的資料夾 | 相對路徑的起點 | `:52` |
| `psychopyVersion` | `'2026.1.1'` | 寫進資料檔 | `:54` |
| `expName` | `'GRTv3_ada'` | 實驗名稱，會進檔名 | `:55` |
| `expVersion` | `''` | 空字串 | `:56` |
| `runAtExit` | `[]` | 結束時要跑的函式清單（空的） | `:58` |
| `expInfo` | 字典 | 對話框的內容與每列都會存的場次資訊 | `:60-68` |

`expInfo` 的鍵：

- `participant`：預設是 0–999999 的隨機六位數字串。`:61`
- `session`：`'001'`。`:62`
- `date|hid`、`expName|hid`、`expVersion|hid`、`psychopyVersion|hid`：鍵名尾端都帶 `|hid`。`:63-66` 這是 PsychoPy 對話框的語法，表示這一欄不顯示在對話框上（推論：程式裡只有 `:131` 的註解說「dialog-specific syntax」）。
- `audio_device|hid`：`AUDIO['name']`，實際播放聲音的裝置名稱，會存進每一列。`:67`

### 1.4 pilot 模式

- `PILOTING = core.setPilotModeFromArgs()`：從命令列參數判斷是不是 pilot 模式。`:77`
- 預設 `_fullScr = True`、`_winSize = (1024, 768)`。`:79-80`
- pilot 模式下依偏好設定改成視窗模式與指定大小，並可把受試者代號換成 `'pilot'`。`:82-90`

---

## 2. 最外層的函式

### 2.1 `showExpInfoDlg(expInfo)`（`:92-112`）

1. 用 `gui.DlgFromDict` 顯示對話框，內容是 `expInfo`，標題是 `expName`，不重排鍵的順序，視窗置頂。`:106-108`
2. 按取消就 `core.quit()`。`:109-110`
3. 回傳 `expInfo`。`:112`

### 2.2 `setupData(expInfo, dataDir=None)`（`:115-158`）

1. 把鍵名裡的 `|hid` 之類語法拿掉（`data.utils.parsePipeSyntax`），鍵變成乾淨的 `date`、`expName` 等。`:132-134`
2. `dataDir` 沒給就用 `_thisDir`。`:137-138`
3. 檔名主幹：`data/<participant>_<expName>_<date>`。`:139`
4. 檔名若是絕對路徑，改成相對於 `dataDir`。`:141-143`
5. 建立 `data.ExperimentHandler`（資料記錄器，之後叫 `thisExp`）：`savePickle=True`、`saveWideText=True`、`dataFileName=dataDir + os.sep + filename`、`sortColumns='time'`、`extraInfo=expInfo`。`:146-152`
6. 寫一欄 `piloting`。`:154`
7. 設定欄位優先序：`thisRow.t` 最優先，`expName` 低。`:155-156`
8. 回傳 `thisExp`。`:158`

### 2.3 `setupLogging(filename)`（`:161-193`）

1. 主控台的訊息等級：pilot 模式用偏好設定，否則 `'warning'`。`:176-181`
2. 建 log 檔 `filename + '.log'`。`:183`
3. log 檔的等級：pilot 模式用偏好設定，否則 `info`。`:184-191`
4. 回傳 `logFile`。`:193`

### 2.4 `setupWindow(expInfo=None, win=None)`（`:196-247`）

1. 沒有給視窗就新建一個：大小 `_winSize`、是否全螢幕 `_fullScr`、`screen=0`、`winType='pyglet'`、`allowGUI=False`、`monitor='testMonitor'`、底色 `[0,0,0]`（`rgb` 色彩空間）、`blendMode='avg'`、`useFBO=True`、單位 `units='deg'`（視角度）、`checkTiming=False`。`:215-225`
2. 有給視窗就只改安全的屬性（底色、色彩空間、背景圖、單位）。`:226-232`
3. 量螢幕更新率（`win.getActualFrameRate`），存到 `expInfo['frameRate']`。`:233-237`
4. `win.hideMessage()`。`:238`
5. pilot 模式下可顯示 pilot 標記、強制顯示滑鼠。`:239-245`
6. 回傳 `win`。`:247`

### 2.5 `setupDevices(expInfo, thisExp, win)`（`:250-284`）

1. `ioServer`、`eyetracker` 都是 `None`，把 `ioServer` 存進 `deviceManager`。`:270-274`
2. 沒有預設鍵盤就加一個，名稱 `defaultKeyboard`，後端 `'ptb'`。`:277-280`
3. `register_label(AUDIO['name'], label='Laptop')`：呼叫 `audio_pick.py`，讓 Builder 元件用的喇叭標籤 `'Laptop'` 指到選好的裝置。`:281-282`
4. 回傳 `True`。`:284`

### 2.6 `pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None)`（`:286-340`）

1. `thisExp.status` 不是 `PAUSED` 就直接返回。`:303-304`
2. 開一個計時器量暫停了多久。`:307`
3. 暫停目前 routine 裡會播放的元件。`:309-311`
4. 確保有預設鍵盤。`:313-319`
5. 暫停期間的迴圈：按 Esc 就 `endExperiment`；替反應元件分派訊息；每圈睡 1 毫秒。`:321-330`
6. 暫停中若被要求結束（`FINISHED`），呼叫 `endExperiment`。`:332-333`
7. 恢復播放元件。`:335-337`
8. 把暫停的時間從傳進來的計時器扣掉（`timer.addTime(-pauseTimer.getTime())`）。`:339-340`

### 2.7 `run(expInfo, thisExp, win, globalClock=None, thisSession=None)`（`:343-2827`）

整個實驗。內部由上到下是：

| 行 | 段落 | 本文的節 |
|---|---|---|
| `:361-391` | 開頭的例行設定 | 3 |
| `:395-426` | 元件（一）：歡迎頁、說明頁 | 5 |
| `:428-527` | 手寫：設定與題目計畫 | 6 |
| `:529-545` | 顏色表 | 7 |
| `:547-717` | 元件（二）：學習、提示、作答、休息 | 8 |
| `:719-747` | 計時器 | 9 |
| `:749-892` | 歡迎頁 routine `Intro` | 10 |
| `:894-1001` | 手寫：Psi、聲音、遮蔽 | 11 |
| `:1003-1142` | 說明頁 routine `instruction_normal` | 12 |
| `:1144-1171` | 建立試次迴圈 | 13 |
| `:1173-2821` | 一題（study、mask、cue、task、作答之後、rest） | 14–20 |
| `:2822-2827` | 迴圈結束、`endExperiment` | 21 |

### 2.8 `savePartial(thisExp)`（`:2830-2857`）

每題結束時呼叫一次（`:2821`）。

1. 把 `thisExp.entries`（到目前為止的每一列）轉成字典的清單。`:2841`
2. 取出場次資訊 `thisExp.extraInfo`。`:2842`
3. 欄位順序：依各列第一次出現的順序收集，再把場次資訊的鍵補在後面。`:2843-2848`
4. 先寫到暫存檔 `<資料檔名>_partial.csv.tmp`，編碼 `utf-8-sig`，每一列都帶場次資訊。`:2849-2854`
5. 用 `os.replace` 把暫存檔換成 `<資料檔名>_partial.csv`。`:2855`
6. 任何錯誤只印一行訊息，不中斷實驗。`:2856-2857`

說明字串寫的用意：PsychoPy 在場次結束時才寫資料檔，機器或程式中途掛掉時，這個檔就是剩下的東西；先寫暫存檔再搬過去，寫到一半當掉也不會留下半個檔。`:2834-2837`

### 2.9 `saveData(thisExp)`（`:2860-2876`）

1. `thisExp.saveAsWideText(filename + '.csv', delim='auto')`：存完整的 csv。`:2872`
2. `thisExp.saveAsPickle(filename)`：存 pickle 檔。`:2873`
3. 完整 csv 存在、partial 也存在時，刪掉 `_partial.csv`。`:2875-2876`

### 2.10 `endExperiment(thisExp, win=None)`（`:2879-2910`）

1. 停掉目前 routine 裡正在播放的元件。`:2894-2896`
2. 清掉視窗上所有自動繪製的東西，再翻一次畫面。`:2897-2902`
3. 主控台的訊息等級調回 `WARNING`。`:2904`
4. `thisExp.status = FINISHED`。`:2906`
5. 執行 `runAtExit` 裡的函式（清單是空的，`:58`），`logging.flush()`。`:2908-2910`

說明字串註明：這個函式不關視窗、不結束 Python，那是 `quit` 的事。`:2883`

### 2.11 `quit(thisExp, win=None, thisSession=None)`（`:2913-2935`）

1. `thisExp.abort()`；旁邊的註解說不這樣做的話，離開時資料檔會再存一次。`:2924`
2. 視窗翻最後一次，然後關掉。`:2926-2930`
3. `logging.flush()`；有 session 就停掉。`:2931-2933`
4. `core.quit()` 結束 Python。`:2935`

### 2.12 `if __name__ == '__main__':`（`:2939-2953`）

依序呼叫：

1. `showExpInfoDlg(expInfo=expInfo)`。`:2941`
2. `setupData(expInfo=expInfo)`。`:2942`
3. `setupLogging(filename=thisExp.dataFileName)`。`:2943`
4. `setupWindow(expInfo=expInfo)`。`:2944`
5. `setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)`。`:2945`
6. `run(expInfo=expInfo, thisExp=thisExp, win=win, globalClock='float')`。`:2946-2951`
7. `saveData(thisExp=thisExp)`。`:2952`
8. `quit(thisExp=thisExp, win=win)`。`:2953`

---

## 3. `run()` 的開頭（`:361-391`）

- `thisExp.status = STARTED`。`:362`
- 更新 `expInfo` 的 `date`、`expName`、`expVersion`、`psychopyVersion`。`:364-367`
- 把視窗帶到前景。`:369`
- 取得 `ioServer`、預設鍵盤、`eyetracker`。`:373-380`
- 把工作目錄切到 `_thisDir`。`:382`
- `filename = thisExp.dataFileName`：後面聲音資料夾與後驗檔的檔名都用它。`:384`
- `frameTolerance = 0.001`：判斷「這一幀該不該開始」時的容許誤差（秒）。`:385`
- `endExpNow = False`。`:386`
- `frameDur`：一幀的長度。有量到更新率就用 `1.0 / round(frameRate)`，否則當作 1/60 秒。`:388-391`

---

## 4. Builder 的樣板（只講一次）

每個 routine 都是同一個樣板。以歡迎頁 `Intro` 為例：

### 4.1 準備（`:749-780`）

1. 建一個 `data.Routine` 物件，列出這個 routine 的元件。`:751-754`
2. `status = NOT_STARTED`、`continueRoutine = True`。`:755-756`
3. （手寫的「Begin Routine」程式碼放在這裡。）
4. 記錄 routine 的開始時間，寫一欄 `<routine>.started`。`:763-766`
5. 把每個元件的 `tStart`、`tStop`、`tStartRefresh`、`tStopRefresh` 清成 `None`，狀態設回 `NOT_STARTED`。`:770-776`
6. `t = 0`、`frameN = -1`。`:778-780`

### 4.2 逐幀迴圈（`:782-873`）

每一幀做的事：

1. 取時間：`t`（routine 計時器的現在）、`tThisFlip`（下一次翻頁在 routine 計時器上的時間）、`tThisFlipGlobal`（同一個時刻在全域時鐘上的時間）；`frameN` 加 1。`:787-790`
2. 每個元件一段「`# *名稱* updates`」：
   - 開始：元件還沒開始，而且 `tThisFlip >= 開始時間 - frameTolerance`，就記下開始的幀與時間、用 `thisExp.timestampOnFlip` 寫一欄 `<元件>.started`、狀態改成 `STARTED`、`setAutoDraw(True)`（之後每幀自動畫）。`:796-806`
   - 結束（有設定長度的元件才有）：`tThisFlipGlobal > 元件的 tStartRefresh + 長度 - frameTolerance` 時，寫 `<元件>.stopped`、狀態改 `FINISHED`、`setAutoDraw(False)`。例：`:1346-1357`
   - 聲音元件：開始時 `play(when=win)`（對齊翻頁），`.started` 用 `thisExp.addData` 寫 `tThisFlipGlobal`；結束時 `stop()`。例：`:1362-1385`
   - 按鍵元件：開始時在翻頁當下重設它的時鐘、清掉舊按鍵；之後每幀 `getKeys`，有按鍵就記下鍵名、反應時間、按住多久，並把 `continueRoutine` 設成 `False`。`:817-839`
3. 按 Esc：`thisExp.status = FINISHED`，接著 `endExperiment(thisExp, win=win)` 然後 `return`（離開 `run`）。`:842-846`
4. 若被要求暫停，呼叫 `pauseExperiment`，跳過這一幀。`:848-856`
5. 有元件要求結束就跳出迴圈。`:859-863`
6. 所有元件都 `FINISHED` 也結束。`:865-869`
7. 還要繼續就 `win.flip()`。`:872-873`

### 4.3 結束（`:875-892`）

1. 所有元件 `setAutoDraw(False)`。`:876-878`
2. 寫一欄 `<routine>.stopped`。`:880-882`
3. （手寫的「End Routine」程式碼放在這裡。）
4. `routineTimer.reset()`。`:892`

下面各節不再重複這些，只寫每個 routine 自己的內容。

---

## 5. 元件（一）：歡迎頁與說明頁（`:395-426`）

- 「check_screen」程式碼：印出螢幕設定檔的名稱、寬度、觀看距離、解析度與視窗大小。`:397-401`

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `text` | 文字 | 歡迎語：說這一場有兩部分（校準、主實驗），請戴好耳機，按空白鍵繼續。位置 (0, 0)、字高 1.0、換行寬度 24、白色 | `:402-408` |
| `key_resp` | 鍵盤 | 歡迎頁的按鍵 | `:409` |
| `instruction_normal_text` | 文字 | 作業說明全文。位置 (0, 3.0)、字高 0.65、換行寬度 26、白色 | `:412-418` |
| `instruction_key_img` | 圖片 | `stimuli/box_keys_iokl.png`，位置 (0, -7.0)、大小 (5.5, 5.0)。畫四個鍵對應四個角落 | `:419-425` |
| `instruction_normal_key` | 鍵盤 | 說明頁的按鍵 | `:426` |

說明全文（`:413`）的段落：

1. 四個色塊一次一個出現在四個角落，各自帶一個語音；要記住哪個顏色配哪個聲音、出現在哪裡。
2. 接著某個角落出現一個框，框裡出現一個項目；看到框時回想剛才出現的東西。
3. 作答方式的一段（鍵盤版的字；滑鼠模式下會被換掉，見 6.6）。
4. 這一場有四部分：顏色校準、聲音校準、短練習、主實驗（四個區塊，每個之後休息）。校準與練習時，答完會把正確選項框起來。顏色與聲音會被調到一直有難度，不確定很正常，每題都盡量猜；求準確，速度不重要。
5. 按空白鍵開始。

---

## 6. 手寫：設定與題目計畫（`:428-527`）

### 6.1 亂數與項目編碼

- `rng = np.random.default_rng()`：這支程式手寫部分用的亂數產生器，沒有給種子。`:432`
- 註解寫的項目編碼：`itemColhex = [C1, C2, C1, C2]`，顏色是 `i & 1`；`itemAudi = [S1, S1, S2, S2]`，聲音是 `i >> 1`。`:435-436`
  - 也就是項目 0–3 用 2 個位元表示：低位是顏色，高位是聲音。（推論）
- `REL_NAME = {0: 'valid', 1: 'colour_only', 2: 'sound_only', 3: 'both'}`：`relation` 的四個值對應的名字。`:439`

### 6.2 主實驗的計畫

常數：

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `N_VALID_PER_CELL` | 24 | 每一格「提示正確」的題數 | `:441` |
| `N_INVALID_PER_CELL` | 4 | 每一格、每一種「提示錯誤」的題數 | `:442` |
| `BLOCK_SIZE` | 144 | 一個區塊的題數 | `:443` |

建法：

1. 一「格」是（目標項目 `_it` 0–3）×（目標在學習時第幾個出現 `_sp` 0–3），共 16 格。`:446-447`
2. 每格先放一組提示正確的：`(1, _it, 0, _sp)`，24 題。`:448`
3. 每格再放三組提示錯誤的：`(0, _it, _rel, _sp)`，`_rel` 是 1、2、3，各 4 題。`:449-450`
4. `N_MAIN` 是全部題數的總和；`n_blocks = N_MAIN // BLOCK_SIZE`。`:452-453`
   - 算出來：每格 24 + 3 × 4 = 36 題，16 格共 576 題，4 個區塊。（推論）
5. 分到區塊：照 `strata` 的順序一題一題輪流發給各區塊（`blocks[_k % n_blocks]`），計數器 `_k` 不歸零。`:454-459`
   - 結果是每個區塊裡每格都有 6 題提示正確、三種提示錯誤各 1 題；每個區塊 96 題正確、48 題錯誤，比例 2:1。（推論，在這裡用同樣的算法重算過）
6. 每個區塊內部各自洗牌。`:460-461`
7. `main_plan` 是四個區塊接起來。`:462`

### 6.3 校準的計畫

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `N_ADAPT_COL` | 72 | 顏色校準的題數 | `:464` |
| `N_ADAPT_SND` | 72 | 聲音校準的題數 | `:465` |
| `N_ADAPT` | 144 | 兩段相加 | `:466` |

- `_adapt_plan(n)`：先排出 `n` 個出現順序 `i % 4`（0、1、2、3 輪流），再洗牌；每一題是 `(1, None, 0, 順序)`。`:467-469`
  - 也就是：都是提示正確、`relation` 0；目標項目先留 `None`，到那一題才由 Psi 決定（見 14.2）；72 題裡四個出現順序各 18 題。（推論）
- `adapt_plan = _adapt_plan(N_ADAPT_COL) + _adapt_plan(N_ADAPT_SND)`：顏色的在前，聲音的在後。`:470`

### 6.4 練習與回饋的常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `N_PRACTICE` | 15 | 校準之後的練習題數 | `:472` |
| `FEEDBACK_PRE_MAIN` | `True` | 主實驗之前的階段要不要給回饋 | `:473` |
| `FEEDBACK_SEC` | 1.5 | 回饋畫面停留的秒數 | `:474` |

### 6.5 作答方式的常數

上方的長註解說明兩種模式：`'mouse'` 是按住畫面中央的起始圈、拖到選項、放開、再點一下確認；`'keys'` 是原本的 i / o / k / l 四個鍵，留著當備用開關。`:475-484`

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `RESPONSE_MODE` | `'mouse'` | 作答方式 | `:485` |
| `MOUSE_INIT_LIMIT` | 1.0 | 選項出現後幾秒內游標應該離開中心；超過就在答完後提醒，該題保留並標記 `init_late`。`None` 表示不提醒 | `:486-489` |
| `MOUSE_LATE_TEXT` | `'Please start moving sooner.'` | 起動太慢的提醒 | `:490` |
| `MOUSE_HIT_W`, `MOUSE_HIT_H` | 7.0, 9.5 | 點擊算數的範圍（度）：以選項位置為中心的方框，和回饋畫的框一樣大 | `:491` |
| `MOUSE_START_RADIUS` | 0.6 | 起始圈的半徑（度） | `:492` |
| `MOUSE_HOLD_HINT_SEC` | 3.0 | 提示項目該出現但還沒按住時，等這麼久之後顯示一行字 | `:493` |
| `MOUSE_HOLD_HINT` | `'Press and hold the left mouse button on the circle.'` | 那一行字 | `:494` |
| `MOUSE_HOLD_TEXT` | `'Keep the button pressed on the circle until the options appear.'` | 沒有一直按住的提醒 | `:495` |
| `MOUSE_DRAG_TEXT` | `'Keep the button pressed until the pointer is on your option; let go there, then click it.'` | 沒有拖到選項上才放開的提醒 | `:496` |
| `N_MOUSE_PRACTICE` | 6 | 滑鼠練習的題數，排在顏色校準之前；不給 Psi、不計分 | `:497-500` |
| `MOUSE_PRACTICE_DONE` | 一段字 | 滑鼠練習結束頁的訊息：練習結束，第 1 部分（顏色校準）開始，之後每題都算 | `:501` |
| `KEYS_INSTRUCTION` | 一段字 | 說明頁裡鍵盤版的作答說明 | `:502` |
| `MOUSE_INSTRUCTION` | 一段字 | 說明頁裡滑鼠版的作答說明 | `:503` |

### 6.6 說明頁文字的替換

- `RESPONSE_MODE == 'mouse'` 時，把 `instruction_normal_text` 的文字裡等於 `KEYS_INSTRUCTION` 的那一段換成 `MOUSE_INSTRUCTION`。`:504-505`
- `KEYS_INSTRUCTION` 確實是 `:413` 那段全文的子字串，所以替換會發生。（推論，在這裡用字串比對確認過）
- `MOUSE_INSTRUCTION` 的內容：框出現時畫面中央有一個小圈，按住左鍵不放；按住時項目才出現在框裡；四個選項出現後，按著拖到想選的選項、放開、再點一下確認；選項一出現就開始移動，不要在中間等到決定好；前六題是滑鼠練習，不算分。`:503`

### 6.7 練習的計畫

1. `_n_valid = round(N_PRACTICE * 2 / 3)`，`_n_invalid = N_PRACTICE - _n_valid`；註解寫 10 題正確、5 題錯誤。`:506-507`
2. `_valid_pool`：16 種提示正確的組合 `(1, 項目, 0, 順序)`。`:508`
3. `_inval_pool`：48 種提示錯誤的組合 `(0, 項目, 關係, 順序)`。`:509`
4. 從兩個池子各自不重複地隨機抽出需要的題數。`:510-511`
5. 再把 15 題洗牌。`:512`

### 6.8 合成整場的計畫

- `trial_plan = adapt_plan + practice_plan + main_plan`。`:514`
- `N_PRE = N_ADAPT + N_PRACTICE`：主實驗之前的題數（不含滑鼠練習）。`:515`
  - 144 + 15 = 159。（推論）
- `N_TRIALS = len(trial_plan)`。`:516`
  - 144 + 15 + 576 = 735。（推論）
- 滑鼠練習另外一張表：`N_MP` 在滑鼠模式是 `N_MOUSE_PRACTICE`，否則 0。`:520`
- `mouse_practice_plan`：`N_MP` 題，每題 `(1, None, 0, i % 4)`，順序洗過。`:521`
- `trial_i = -1 - N_MP`：題號的起點。每題一開始先加 1（`:1183`），所以滑鼠練習的題號是 -6 … -1，顏色校準從 0 開始。`:522`
- 註解說明為什麼分開：這樣後面所有以題號算的東西（`N_ADAPT_COL`、`N_PRE`、區塊、遮蔽檔的編號）都不用改；而且 `trial_plan[-1]` 會是最後一題主實驗，不能拿負的題號去查。`:517-519`
- `practice_correct = 0`：練習答對題數的計數器。`:523`
- 印出一行計畫摘要。`:525-527`

### 6.9 `trial_plan` 的一列

一列是四個值的 tuple，在 `:1184` 依序拆成：

| 位置 | 變數 | 值 | 意思 | 行 |
|---|---|---|---|---|
| 0 | `cue_valid` | 1 或 0 | 提示是否正確 | `:448`、`:450` |
| 1 | `target_item` | 0–3，校準與滑鼠練習是 `None` | 目標項目：提示時顯示它的內容，計分也以它為準 | `:469`、`:1849`、`:2464` |
| 2 | `relation` | 0–3 | 被提示位置的項目與目標差在哪：0 相同、1 只差顏色、2 只差聲音、3 都不同 | `:439`、`:1842` |
| 3 | `target_serial` | 0–3 | 目標在學習階段第幾個出現 | `:1244-1245` |

題號與階段的對應（`:1185-1188`）：

| `trial_i` | `phase` | 題數 |
|---|---|---|
| 小於 0 | `practice_mouse` | 6 |
| 0 … 71 | `adapt_col` | 72 |
| 72 … 143 | `adapt_snd` | 72 |
| 144 … 158 | `practice` | 15 |
| 159 … 734 | `main` | 576 |

（題號範圍是由 `:464-466`、`:515-516` 的數字算出來的，推論。）

---

## 7. 顏色表（`:529-545`）

- 讀 `agrt_colour_lut.json`。`:530-531`
- `_LUT_HEX = _LUT['hex']`：色碼的清單。`:532`
- `_LUT_ARC = _LUT['arc_min'] + np.arange(len(_LUT_HEX)) * _LUT['step']`：每個色碼對應的弧長座標。`:533` 單位是 dE00（一種色差單位），寫在 `colour_for` 的說明字串裡（`:536`）。
  - 現在這個 json 的內容：`anchor_h` 303.0、`lstar` 55.0、`cstar` 38.0、`arc_min` 約 -25.87、`arc_max` 約 24.13、`step` 0.01、5001 個色碼。（在這裡讀 json 檔得到的，不是程式碼裡寫的）
- `colour_for(arc)`：弧長 → `'#RRGGBB'`。超出表的範圍就丟 `ValueError`，不會悄悄截斷；範圍內取最接近的一格。`:535-540`
- `COLOUR_ARC = [-3.0, +3.0]`、`COLOUR_HEX` 是對應的兩個色碼，並印出一行。這兩個值在 `:998-999` 會被蓋掉。`:542-545`

---

## 8. 元件（二）：學習、提示、作答、休息（`:547-717`）

聲音元件的共同設定：`sound.Sound('A', secs=-1, stereo=True, hamming=True, speaker='Laptop')`，音量 1.0；後端設成 `'ptb'`（`:555`）。色塊的共同設定：`visual.Rect`，4 × 4 度，位置先放 `[0,0]`（每題再設），色彩空間 `'hex'`，沒有邊線。

### 8.1 學習階段（study）

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `Fixation` | 圖形 | 十字凝視點，大小 (0.5, 0.5)、位置 (0, 0)、白色 | `:547-553` |
| `audiUR` | 聲音 | 右上角項目的語音 | `:556-563` |
| `colorUR` | 色塊 | 右上角項目的顏色，4 × 4 | `:564-570` |
| `audiUL` | 聲音 | 左上角 | `:571-578` |
| `colorUL` | 色塊 | 左上角，4 × 4 | `:579-585` |
| `audiBL` | 聲音 | 左下角 | `:586-593` |
| `colorBL` | 色塊 | 左下角，4 × 4 | `:594-600` |
| `audiBR` | 聲音 | 右下角 | `:601-608` |
| `colorBR` | 色塊 | 右下角，4 × 4 | `:609-615` |

### 8.2 提示階段（cue）

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `Cue` | 空框 | 4 × 4，白色邊線、線寬 1.0、沒有填色 | `:618-624` |
| `targetC` | 色塊 | 框裡顯示的顏色，4 × 4 | `:625-631` |
| `targetAudi` | 聲音 | 提示時播的語音，`secs=1.0` | `:632-639` |

### 8.3 作答畫面（task）

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `BOX` | 圖片 | `stimuli/box.png`，位置 (0, 0)、大小 (6, 6) | `:642-649` |
| `UL` | 文字 | 左上選項的音節標籤，字高 4.0、白色 | `:650-656` |
| `UR` | 文字 | 右上選項的標籤，字高 4.0 | `:657-663` |
| `BL` | 文字 | 左下選項的標籤，字高 4.0 | `:664-670` |
| `BR` | 文字 | 右下選項的標籤，字高 4.0 | `:671-677` |
| `vUL` | 色塊 | 左上選項的顏色，4 × 4 | `:678-684` |
| `vUR` | 色塊 | 右上選項的顏色，4 × 4 | `:685-691` |
| `vBL` | 色塊 | 左下選項的顏色，4 × 4 | `:692-698` |
| `vBR` | 色塊 | 右下選項的顏色，4 × 4 | `:699-705` |
| `key_resp_2` | 鍵盤 | 作答元件；滑鼠模式也借用它的時鐘與欄位 | `:706` |
| `resp_mouse` | 滑鼠 | `event.Mouse(win=win, visible=False)`；滑鼠模式下從提示框出現到作答為止顯示游標 | `:707` |

### 8.4 休息頁（rest）

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `rest_text` | 文字 | 位置 (0, 0)、字高 0.8、換行寬度 26、白色；文字每題再設 | `:710-716` |
| `rest_key` | 鍵盤 | 休息頁的按鍵 | `:717` |

### 8.5 在後面才建的元件（`:961-992`，細節見第 11 節）

| 元件 | 類型 | 內容與大小 | 行 |
|---|---|---|---|
| `maskUR`、`maskUL`、`maskBL`、`maskBR` | 雜訊圖 | 四角的視覺遮蔽，各 4 × 4 度 | `:962-971` |
| `maskAudi` | 聲音 | 遮蔽的噪音，`secs=MASK_DUR` | `:972-979` |
| `adapt_text` | 文字 | 回饋與提醒的字，位置 (0, 0)、字高 0.8、換行寬度 26 | `:981-983` |
| `fb_frame` | 空框 | 回饋時框住正確選項：寬 7.0、高 9.5、白色邊線、線寬 4.0 | `:984-987` |
| `start_circle` | 圓 | 起始圈：半徑 `MOUSE_START_RADIUS`、位置 (0, 0)、白色填滿、線寬 2.0 | `:989-990` |
| `hold_hint` | 文字 | 文字是 `MOUSE_HOLD_HINT`，位置 (0, -2.2)、字高 0.7、換行寬度 30 | `:991-992` |

---

## 9. 計時器（`:719-747`）

- `globalClock`：全域時鐘。`__main__` 傳進來的是字串 `'float'`（`:2950`），所以建成 `core.Clock(format='float')`。`:722-729`
- `logging.setDefaultClock(globalClock)`。`:738`
- `routineTimer = core.Clock()`：每個 routine 的計時器。`:742`
- 翻一次畫面，記下 `expInfo['expStart']`（實驗開始的日期時間字串）。`:743-747`

---

## 10. 歡迎頁 routine `Intro`（`:749-892`）

- 元件：`text`、`key_resp`。`:751-754`
- `text` 在 0 秒開始顯示，沒有結束時間。`:796-806`
- `key_resp` 在 0 秒開始，只收空白鍵（`keyList=['space']`）；按了就結束 routine。`:817-839`
- 結束時寫 `Intro.stopped`、`key_resp.keys`，有按鍵時再寫 `key_resp.rt`、`key_resp.duration`。`:882-889`
- `thisExp.nextEntry()`：歡迎頁自己佔資料檔的一列。`:890`

---

## 11. 手寫：Psi、聲音、遮蔽的設定（`:894-1001`）

「Psi」是一種自適應程序：每題依照目前對受試者的估計，挑下一題最有資訊的刺激強度（這一句是一般性的背景說明，不是從這支程式讀到的）。這裡用 `AGRT.py` 的 `AGRTHandler`（`AGRT.py:194`），裡面有兩個 Psi 物件 `_psi1`、`_psi2`（`AGRT.py:307`、`AGRT.py:312`）；這支程式拿 `_psi1` 問顏色（`:1204`）、拿 `_psi2` 問聲音（`:1212`）。

### 11.1 Psi 與聲音的常數

開頭的註解框裡只留了一行公式（`:897`），其餘是空的。`:894-900`

```
P(r=1 | x) = δ/2 + (1 − δ) · [ 1 − Φ( (α − x) / β ) ]
```

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `OVERALL_ACC` | 0.64 | 算主實驗水準時傳給 `estimateGRTintensities` 的整體正確率目標 | `:903` |
| `LAPSE` | 0.08 | 建 `AGRTHandler` 時傳的 `lapse` | `:904` |
| `SND_TOKEN` | `'bi'` | 用哪個語音檔（`snr_audio.SPEECH_FILES` 的鍵） | `:907` |
| `SNR_LIM` | 18.0 | SNR（訊噪比，語音相對於噪音的強度，單位 dB）的範圍上下限 ±18 | `:908` |
| `SNR_NAMES` | `['hi_snr', 'lo_snr']` | 兩個聲音水準的名字 | `:909` |
| `SND_LABELS` | `['[bi]', '[pi]']` | 選項上顯示的音節標籤 | `:910` |
| `ITEM_SNR` | `[0, 0, 1, 1]` | 項目 0–3 各用哪個聲音水準（0 = 高 SNR，1 = 低 SNR） | `:911` |
| `AUDIO_HI`, `AUDIO_LO` | +6.0, -6.0 | 兩個 SNR 的起始值；在 `:1000` 被蓋掉 | `:912` |
| `_ARC_LIM` | `min(-_LUT_ARC[0], _LUT_ARC[-1])` | 顏色弧長的對稱上限：表的兩端取離 0 較近的那一邊 | `:913` |
| `ADAPT_FIX_ARC` | 0.0 | 聲音校準時顏色固定在的弧長（錨點色） | `:915` |
| `ADAPT_FIX_SNR` | 12.0 | 顏色校準與滑鼠練習時聲音固定的 SNR（dB） | `:916` |
| `SND_FEEDBACK` | `True` | 只在這裡指定，檔案裡沒有別處讀它 | `:919` |

- 以現在的 json 來算，`_ARC_LIM` 約 24.13。（推論）
- `snd = SNRStimulus(outdir=filename + '_snr', token=SND_TOKEN)`：聲音產生器（`snr_runtime.py:61`）。輸出資料夾是 `<資料檔名>_snr`。`:921`

### 11.2 遮蔽的常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `MASK_DUR` | 0.3 | 遮蔽的長度（秒） | `:927` |
| `MASK_VISUAL` | `True` | 要不要視覺遮蔽 | `:928` |
| `MASK_AUDIO` | `True` | 要不要聲音遮蔽 | `:929` |
| `MASK_NOISE_DB` | 0.0 | 遮蔽噪音相對於參考強度的偏移（dB） | `:930` |
| `MASK_TEX_N` | 32 | 雜訊圖一邊有幾格 | `:931` |
| `MASK_SIZE` | 4.0 | 雜訊圖的大小（度） | `:932` |

### 11.3 兩個輔助函式

`_mask_ref_rms(n_seeds=16)`（`:935-942`）：算「0 dB SNR 時噪音有多強」當參考。

1. 用種子 0 到 15 各混一次：`snr_audio.mix_components(SND_TOKEN, 0.0, np.random.default_rng(_s))`，拿回取樣率、語音、噪音、前導長度。`:937-939`
2. 算尾巴的樣本數（`snr_audio.NOISE_TAIL_MS`）。`:940`
3. 取噪音從前導之後到尾巴之前的那一段，算平方的平均。`:941`
4. 回傳（取樣率, 16 次平均後開根號）。`:942`

- 呼叫一次，得到 `MASK_SR`、`MASK_REF_RMS`。`:943`
- `MASK_N_SAMP = int(round(MASK_DUR * MASK_SR))`：遮蔽噪音的樣本數。`:944`
- 印出一行遮蔽設定。`:945-946`

`make_mask_noise(trial_idx)`（`:948-959`）：每題做一段新的遮蔽噪音。

1. 抽新種子 `snr_audio.new_seed()`。`:950`
2. 強度：`_rms = MASK_REF_RMS * 10.0 ** (_db / 20.0)`，`_db` 是 `MASK_NOISE_DB`。`:951-952`
3. 產生語音頻譜形狀的噪音 `snr_audio.speech_shaped_noise(MASK_N_SAMP, rng)`，乘上強度。`:953-954`
4. 檔名 `mask_<題號四位數>_<dB>dB.wav`，放在 `snd.outdir`。`:955-956`
5. `snr_audio.write_wav` 寫檔，拿回縮放量。`:957`
6. 摘要字串：`ssn|<dB>dB|seed=<種子>|<檔名>|scale=<縮放量>`。`:958`
7. 回傳（種子, dB, 強度, 路徑, 摘要）。`:959`

### 11.4 遮蔽、回饋、起始圈的元件

- 四個視覺遮蔽 `maskUR`、`maskUL`、`maskBL`、`maskBR`：`visual.GratingStim`，材質先放 32 × 32 的零（每題再換成亂數），大小 (4, 4)，`sf=1.0 / MASK_SIZE`，`interpolate=False`。`:962-971` 空間頻率是大小的倒數，所以材質在整張圖上剛好鋪一次。（推論）
- `maskAudi`：聲音元件，`secs=MASK_DUR`。`:972-979`
- `adapt_text`、`fb_frame`、`start_circle`、`hold_hint`：見 8.5 的表。`:981-992`

### 11.5 建立 Psi

- `agrt = AGRTHandler(nTrials=N_ADAPT_COL + N_ADAPT_SND, lapse=LAPSE, dim1range=[-_ARC_LIM, _ARC_LIM], dim2range=[-SNR_LIM, SNR_LIM], dim1steps=100, dim2steps=100)`。`:994-997`
  - 第 1 維是顏色（弧長），第 2 維是聲音（SNR）。（推論，由範圍用的常數看出）
- 接著把顏色與聲音重設成校準用的固定值：`COLOUR_ARC = [ADAPT_FIX_ARC, ADAPT_FIX_ARC]`、`COLOUR_HEX` 兩個都是錨點色、`AUDIO_HI, AUDIO_LO = ADAPT_FIX_SNR, ADAPT_FIX_SNR`。`:998-1000`
- 印出一行校準計畫。`:1001`

---

## 12. 說明頁 routine `instruction_normal`（`:1003-1142`）

- 元件：`instruction_normal_text`、`instruction_normal_key`。`:1005-1008`
- `RESPONSE_MODE` 不是 `'mouse'` 時才把四個鍵的圖 `instruction_key_img` 打開；它不在元件清單裡，是手動開關的。`:1036-1037`
- 文字在 0 秒開始；按鍵只收空白鍵，按了就結束。`:1052`、`:1088-1095`
- 結束時關掉鍵位圖。`:1131`
- 寫 `instruction_normal.stopped`，`thisExp.nextEntry()`：說明頁也佔資料檔的一列。`:1139-1140`

---

## 13. 試次迴圈的外殼（`:1144-1171`、`:2807-2827`）

- `trials = data.TrialHandler2(name='trials', nReps=N_TRIALS + N_MP, method='random', extraInfo=expInfo, originPath=-1, trialList=[None], seed=None, isTrials=False)`。`:1145-1154`
  - 條件清單只有一個 `None`，重複 `N_TRIALS + N_MP` 次：迴圈只負責「跑幾次」，每題的內容由手寫的 `trial_plan` 決定。（推論）
- `thisExp.addLoop(trials)`。`:1155`
- `for thisTrial in trials:`。`:1162`
- 每題一開始：迴圈狀態設成 `STARTED`，並在下一次翻頁時寫 `thisRow.t`（這一列的時間戳）。`:1163-1167`
- 每題的最後（rest 之後）：把 `thisTrial` 標成完成；若迴圈在等暫停就暫停。`:2807-2819`
- `thisExp.nextEntry()`：換到下一列。`:2820` 迴圈建成 `isTrials=False`（`:1153`）。repo 根目錄的專案說明檔（「Gotchas」一節）說這一行是手寫的，沒有它每題都會寫在同一列；這個說明不在這支程式的註解裡。
- `savePartial(thisExp)`。`:2821`

---

## 14. 一題：study（學習）（`:1173-1670`）

### 14.1 元件清單

`Fixation`、`audiUR`、`colorUR`、`audiUL`、`colorUL`、`audiBL`、`colorBL`、`audiBR`、`colorBR`。`:1175-1178`

### 14.2 準備：題號、階段、這一題的顏色與聲音（`:1182-1223`）

1. `trial_i += 1`。`:1183`
2. 取這一題的計畫：題號小於 0 時查 `mouse_practice_plan[trial_i + N_MP]`，否則查 `trial_plan[trial_i]`；拆成 `cue_valid, target_item, relation, target_serial`。`:1184`
3. 決定 `phase`（見 6.9 的表）。`:1185-1188`
4. 三個旗標：`is_practice`（`phase == 'practice'`）、`is_mouse_practice`（`phase == 'practice_mouse'`）、`is_adapt`（`phase` 以 `'adapt'` 開頭）。`:1189-1191`
5. `adapt_x = None`。`:1193`

接著依階段分支：

**滑鼠練習 `practice_mouse`**（`:1194-1202`）

- `_mp_x` = `_ARC_LIM` 乘上隨機的 +1 或 -1：顏色校準格點裡最大的顏色差。`:1196`
- `COLOUR_ARC = [-abs(_mp_x), abs(_mp_x)]`，`COLOUR_HEX` 是對應的兩個色碼。`:1197-1198`
- 兩個 SNR 都是 `ADAPT_FIX_SNR`。`:1199`
- 目標的顏色位元 `_cb`：`_mp_x > 0` 時是 1，否則 0。`:1200`
- 目標的聲音位元 `_sb`：隨機 0 或 1。`:1201`
- `target_item = _cb + 2 * _sb`。`:1202`
- 註解：不問 Psi，也不告訴 Psi。`:1195`

**顏色校準 `adapt_col`**（`:1203-1210`）

- `adapt_x = float(agrt._psi1.nextIntensity)`：向顏色的 Psi 要下一個強度（帶正負號的弧長）。`:1204`
- `COLOUR_ARC = [-abs(adapt_x), abs(adapt_x)]`：兩個顏色在錨點兩側、距離相同。`:1205-1206`
- 兩個 SNR 都是 `ADAPT_FIX_SNR`：四個項目的聲音水準相同。`:1207`
- `_cb = 1 if adapt_x > 0 else 0`：`adapt_x` 的正負號決定目標是哪一個顏色。`:1208`
- `_sb` 隨機，`target_item = _cb + 2 * _sb`。`:1209-1210`

**聲音校準 `adapt_snd`**（`:1211-1218`）

- `adapt_x = float(agrt._psi2.nextIntensity)`：向聲音的 Psi 要下一個強度（帶正負號的 SNR）。`:1212`
- `AUDIO_HI, AUDIO_LO = abs(adapt_x), -abs(adapt_x)`。`:1213`
- `COLOUR_ARC = [ADAPT_FIX_ARC, ADAPT_FIX_ARC]`：兩個顏色相同，都是錨點色。`:1214-1215`
- `_sb = 0 if adapt_x > 0 else 1`：`adapt_x` 為正時目標是高 SNR 的那一個。`:1216`
- `_cb` 隨機，`target_item = _cb + 2 * _sb`。`:1217-1218`

**練習 `practice` 與主實驗 `main`**

- 沒有分支。`target_item` 用計畫裡的值；`COLOUR_ARC`、`COLOUR_HEX`、`AUDIO_HI`、`AUDIO_LO` 沿用最後一題校準結束時算出來的值（`:2556-2558`）。（推論：`:1194-1218` 的 if / elif 沒有對應這兩個階段的分支）

分支之後，所有階段共用：

- `SNR_LEVELS = [AUDIO_HI, AUDIO_LO]`：索引 0 是高 SNR（`[bi]`），1 是低 SNR（`[pi]`）。`:1220`
- `itemAudi = snd.make_many([四個項目各自的 SNR], tags=['item0', 'item1', 'item2', 'item3'])`：請聲音產生器混出四個 wav，拿回四個路徑。`:1221-1222`
- `itemColhex = [COLOUR_HEX[0], COLOUR_HEX[1], COLOUR_HEX[0], COLOUR_HEX[1]]`：四個項目的顏色。`:1223`
- `Fix_Dur = .3`：凝視點的長度。`:1224`

### 14.3 準備：位置、出現時刻、哪個角落放什麼（`:1226-1255`）

- 四個角落的位置：`d = 10.0 / np.sqrt(2)`，`POS` 依序是右上 (d, d)、左上 (-d, d)、左下 (-d, -d)、右下 (d, -d)。`:1226-1230`

```
d = 10 ÷ √2 ≈ 7.07 度
角落到畫面中心的距離 = √(d² + d²) = 10 度      （推論）
```

- `NAMES = ['UR', 'UL', 'BL', 'BR']`：角落的名字，索引 0–3。`:1231`
- `START = [0.3, 1.3, 2.3, 3.3]`：四個出現時刻（秒）；`DUR = 1.0`：每個項目呈現的長度。`:1232-1233`
- `quad_content`：0–3 的隨機排列；`quad_content[q]` 是角落 `q` 放的項目。`:1240`
- `target_quad = quad_content.index(target_item)`：目標在哪個角落。`:1241`
- `time_perm`：0–3 的隨機排列；`time_perm[q]` 是角落 `q` 第幾個出現。`:1243`
- 接著交換兩格，讓目標所在的角落正好是第 `target_serial` 個出現。`:1244-1245`
- 每個角落的顏色與聲音檔：`StudyUR, itemAudiUR = itemColhex[quad_content[0]], itemAudi[quad_content[0]]`，其餘三個角落同理。`:1247-1250`
- 每個角落的出現時刻：`TimeStartUR = START[time_perm[0]]`，其餘同理。`:1252-1255`

### 14.4 準備：設定元件與遮蔽（`:1257-1290`）

- 四組聲音＋色塊：`setSound(檔案, secs=DUR, hamming=True)`、音量 1.0、`seek(0)`；色塊 `setFillColor`、`setPos`。`:1257-1276`
- 遮蔽用的變數先清空。`:1277-1278`
- 視覺遮蔽（`MASK_VISUAL` 為真時）：抽一個種子 `mask_vis_seed`，用它建亂數產生器，四張雜訊圖各換上 32 × 32、值在 -1 到 1 之間的均勻亂數，並放到四個角落。`:1279-1284`
- 聲音遮蔽（`MASK_AUDIO` 為真時）：`make_mask_noise(trial_i)` 做出這一題的噪音檔，設給 `maskAudi`。`:1285-1290`

遮蔽的內容是在 study 的準備段就做好的，不是在 mask routine 裡才做。（推論，由程式碼的位置看出）

### 14.5 逐幀（`:1311-1639`）

| 元件 | 開始 | 結束 | 行 |
|---|---|---|---|
| `Fixation` | 0 秒 | 開始後 `Fix_Dur`（0.3 秒） | `:1328`、`:1348` |
| `audiUR` | `TimeStartUR` | 開始後 `DUR`，或聲音自己播完 | `:1362`、`:1376` |
| `colorUR` | `TimeStartUR` | 開始後 `DUR` | `:1390`、`:1410` |
| `audiUL` | `TimeStartUL` | 同上 | `:1424`、`:1438` |
| `colorUL` | `TimeStartUL` | 同上 | `:1452`、`:1472` |
| `audiBL` | `TimeStartBL` | 同上 | `:1486`、`:1500` |
| `colorBL` | `TimeStartBL` | 同上 | `:1514`、`:1534` |
| `audiBR` | `TimeStartBR` | 同上 | `:1548`、`:1562` |
| `colorBR` | `TimeStartBR` | 同上 | `:1576`、`:1596` |

- 同一個角落的聲音與色塊用同一個開始時刻，所以同時出現。（推論）
- 四個項目一個接一個，各 1 秒；最後一個在 3.3 秒開始，所以 study 大約 4.3 秒。（推論，由 `:1232-1233` 的數字算出）
- 所有元件都結束後 routine 自己結束。`:1631-1635`

### 14.6 結束：寫的欄位（`:1641-1670`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `study.started` / `study.stopped` | routine 的開始與結束時間 | `:1295`、`:1648` |
| `phase` | 階段名稱 | `:1650` |
| `is_practice` | `practice` 或 `practice_mouse` 時為真 | `:1651` |
| `trial_i` | 題號（滑鼠練習是負的） | `:1652` |
| `colour_arc_lo`、`colour_arc_hi` | 這一題兩個顏色的弧長 `COLOUR_ARC[0]`、`COLOUR_ARC[1]` | `:1653-1654` |
| `snr_hi`、`snr_lo` | 這一題兩個 SNR | `:1655-1656` |
| `quad_content` | 四個角落各放哪個項目（轉成字串） | `:1657` |
| `time_perm` | 四個角落各第幾個出現（轉成字串） | `:1658` |
| `target_serial` | 目標第幾個出現 | `:1659` |

另外四欄 `studyUR`、`studyUL`、`studyBL`、`studyBR`，每欄是一個字串，用直線符號隔成三段：色碼、聲音檔路徑、`t=出現時刻`。`:1660-1663`

逐幀時還寫了各元件的時間戳：`Fixation.started`／`.stopped`，以及四個角落的 `audiXX.started`／`.stopped`、`colorXX.started`／`.stopped`。例：`:1335`、`:1354`、`:1368`、`:1382`、`:1397`、`:1416`

最後暫停四個聲音、重設 routine 計時器。`:1665-1670`

---

## 15. 一題：mask（遮蔽）（`:1672-1830`）

### 15.1 準備

- 元件清單是動態的：`MASK_VISUAL` 為真就放四張雜訊圖，`MASK_AUDIO` 為真就加 `maskAudi`。`:1673-1677`
- `continueRoutine = bool(mask.components)`：兩種遮蔽都關掉時，整個 routine 直接跳過。`:1679`
- 寫 `mask.started`。`:1684`

### 15.2 逐幀（`:1700-1802`）

- 四張雜訊圖（一個迴圈處理四張）：0 秒開始，開始後 `MASK_DUR`（0.3 秒）結束；時間戳欄位是 `<名稱>.started`、`<名稱>.stopped`。`:1715-1741`
- `maskAudi`：0 秒開始（`play(when=win)`）；結束條件是開始後 `MASK_DUR + frameDur`，或聲音自己播完。`:1744-1768` 也就是比視覺遮蔽多留一幀。（推論）

### 15.3 結束：寫的欄位（`:1804-1830`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `mask.stopped` | routine 結束時間 | `:1811` |
| `mask_onset` | 各元件開始時間裡最早的（沒有元件就空字串） | `:1812`、`:1814` |
| `mask_offset` | 各元件結束時間裡最晚的 | `:1813`、`:1815` |
| `mask_dur` | `MASK_DUR`；沒有元件時是 0.0 | `:1816` |
| `mask_visual`、`mask_audio` | 兩個開關 | `:1817-1818` |
| `mask_vis_seed` | 視覺雜訊的種子 | `:1819` |
| `mask_noise_seed`、`mask_noise_db`、`mask_noise_rms` | 噪音的種子、dB、強度 | `:1820-1822` |
| `mask_ref_rms` | 參考強度 `MASK_REF_RMS` | `:1823` |
| `snd_mask` | `make_mask_noise` 回傳的摘要字串（`MASK_AUDIO` 為真時） | `:1824-1825` |

逐幀時另有 `maskAudi.started`（`:1752`）、`maskAudi.stopped`（`:1765`）。

---

## 16. 一題：cue（提示）（`:1832-2085`）

### 16.1 元件清單

`Cue`、`targetC`、`targetAudi`。起始圈 `start_circle` 與提示字 `hold_hint` 不在清單裡，是手動畫的。`:1834-1837`

### 16.2 準備：提示的位置與內容（`:1841-1857`）

- `cued_item = target_item ^ relation`：`^` 是位元互斥或；旁邊的註解寫 `relation` 為 0 時被提示的項目就是目標。`:1842` `relation` 是 1 時只翻顏色位元，2 只翻聲音位元，3 兩個都翻。（推論，由 6.1 的編碼）
- `cue_idx = quad_content.index(cued_item)`：被提示的項目在學習時的角落。`:1843`
- `POS_cue = POS[cue_idx]`：框的位置。同時算出目標的位置 `target_posx, target_posy = POS[target_quad]`（只用來寫欄位）。`:1845-1847`
- `cue_color = itemColhex[target_item]`：框裡顯示的顏色是**目標**的顏色。`:1849`
- `cue_audi = snd.make(SNR_LEVELS[ITEM_SNR[target_item]], tag='probe')`：框裡播的聲音是**目標**的 SNR，另外新混一個檔。`:1850`
- 設定元件：`Cue.setPos(POS_cue)`；`targetC` 填 `cue_color`、放在同一個位置；`targetAudi.setSound(cue_audi, secs=1.0, hamming=True)`。`:1852-1857`

所以框的位置是「被提示項目學習時的位置」，框裡的內容是「目標項目」。提示錯誤的題兩者不同。（推論，由 `:1842-1854` 合起來看）

### 16.3 準備：按住起始圈的追蹤器（`:1858-1864`）

- `_hold_on = (RESPONSE_MODE == 'mouse')`。`:1859`
- `_hold = mouse_measures.HoldTracker(MOUSE_START_RADIUS)`：追蹤「左鍵是不是按在圈上」的物件（`mouse_measures.py:231`）。`:1860`
- `_hold_gate = False`（提示項目放行了沒）、`_hold_wait = 0.0`（等了多久）。`:1861`
- `_hold_clock = core.Clock()`：從 routine 開始（也就是圈出現）起算。`:1862`
- 滑鼠模式下把游標顯示出來。`:1863-1864`

### 16.4 逐幀：起始圈與「等按住」的閘門（`:1897-1922`）

整段只在 `_hold_on` 為真時執行。`:1898`

每一幀：

1. 讀游標位置，呼叫 `_hold.update(x, y, 左鍵是否按下, _hold_gate, _hold_clock.getTime())`。第四個參數告訴追蹤器「提示項目是否已經在畫面上」。`:1899-1900`
2. 如果閘門還沒開，而且這一幀已經到了提示項目該出現的時刻（`tThisFlip >= 1.0 - frameTolerance`），進入等待：`:1901`
   - 記下開始等的時間 `_w0`。`:1905`
   - `while not _hold.ready:`：只要左鍵沒有按在圈上就一直繞。`:1906`
   - 等超過 `MOUSE_HOLD_HINT_SEC`（3.0 秒）就畫出 `hold_hint`。`:1907-1908`
   - 每圈畫起始圈、翻頁。`:1909-1910`
   - 按 Esc 就 `endExperiment` 然後離開 `run`。`:1911-1913`
   - 再讀一次游標，更新追蹤器（這裡第四個參數固定給 `False`）。`:1914-1915`
   - 離開等待後：`_hold_wait` 是等了多久。`:1916`
   - `routineTimer.addTime(-_hold_wait)`：把等的時間從 routine 計時器扣掉。`:1917`
   - `_hold_gate = True`，並重新取 `t`、`tThisFlip`、`tThisFlipGlobal`。`:1918-1921`
3. 每一幀都畫起始圈（`start_circle.draw()`）。`:1922`

註解的說明：等待期間 routine 的時鐘是停住的；空框還在畫面上（它的元件要到下面才會被停掉），圈也在。`:1902-1904`

- 如果到 1.0 秒時左鍵已經按在圈上，`while` 一圈都不會跑，提示項目準時出現。（推論）
- 鍵盤模式下這一段完全跳過，提示照 Builder 的固定時間走。（推論，由 `:1898` 的條件）

### 16.5 逐幀：三個元件

迴圈條件多了一個上限：`while continueRoutine and routineTimer.getTime() < 2.0`。`:1888`

| 元件 | 開始 | 結束 | 行 |
|---|---|---|---|
| `Cue`（空框） | 0 秒 | 開始後 1.0 秒（用全域時鐘算） | `:1928`、`:1948` |
| `targetC`（框裡的顏色） | routine 計時器 1 秒 | 開始後 1.0 秒 | `:1962`、`:1982` |
| `targetAudi`（聲音） | routine 計時器 1 秒 | 開始後 1.0 秒，或聲音自己播完 | `:1996`、`:2010` |

- 沒有等待時：0–1 秒空框，1–2 秒框的位置出現顏色並播聲音，一共 2 秒。（推論）
- 有等待時：空框的結束條件用的是全域時鐘，等待期間全域時鐘照走，所以閘門一開空框就在那一幀結束，同一幀 `targetC` 與 `targetAudi` 開始。（推論，由 `:1917-1921`、`:1948`、`:1962` 合起來看）
- 閘門開了之後如果放開左鍵或移出圈外，程式不會停下提示；只有追蹤器的 `broken` 計數會增加，之後變成提醒（見 18.8）。（推論：逐幀段裡沒有依 `_hold` 狀態中斷的程式碼；計數在 `mouse_measures.py:248` 的 `update` 裡）

### 16.6 結束：寫的欄位（`:2055-2085`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `cue.started` / `cue.stopped` | routine 的開始與結束時間 | `:1869`、`:2062` |
| `cue_valid` | 提示是否正確（1 / 0） | `:2064` |
| `relation` | 0–3 | `:2065` |
| `relation_name` | `REL_NAME[relation]` | `:2066` |
| `target_item` | 目標項目 0–3 | `:2067` |
| `cued_item` | 被提示位置的項目 0–3 | `:2068` |
| `target_quad` | 目標學習時的角落索引 | `:2069` |
| `cue_idx` | 框出現的角落索引 | `:2070` |
| `cue_color` | 框裡顯示的色碼 | `:2071` |
| `cue_audi` | 框裡播的聲音檔路徑 | `:2072` |
| `target_snr` | 目標的聲音水準名稱（`hi_snr` / `lo_snr`） | `:2073` |
| `cued_snr` | 被提示項目的聲音水準名稱 | `:2074` |
| `POS_cue` | 框的座標（字串） | `:2075` |
| `target_pos` | 目標學習時的座標（字串） | `:2076` |

逐幀時另有 `Cue.started`／`.stopped`、`targetC.started`／`.stopped`、`targetAudi.started`／`.stopped`。`:1935`、`:1954`、`:1969`、`:1988`、`:2002`、`:2016`

最後暫停 `targetAudi`；routine 計時器用「非滑動」的方式處理：`cue.maxDurationReached` 時扣掉 `cue.maxDuration`，被強制結束時重設，其餘（正常結束）扣掉 2.0 秒（`routineTimer.addTime(-2.000000)`）。`:2078-2085`

---

## 17. 一題：task（作答畫面）（`:2087-2441`）

### 17.1 元件清單

`BOX`、`UL`、`UR`、`BL`、`BR`、`vUL`、`vUR`、`vBL`、`vBR`、`key_resp_2`。`:2089-2092`

### 17.2 準備：位置、標籤、選項重排（`:2096-2136`）

- 四個角落的位置 `POS` 與 study 相同。`:2097-2098`
- `GAP = 4.2`。標籤的位置 `POS_TXT` 是角落往上 `GAP/2`，色塊的位置 `POS_COL` 是角落往下 `GAP/2`。`:2099-2101`
  - 也就是每個選項是「上面一個音節標籤、下面一個色塊」，兩者中心相距 4.2 度。（推論）
- `final_value = [COLOUR_HEX[0], COLOUR_HEX[1], COLOUR_HEX[0], COLOUR_HEX[1]]`：四個項目的顏色。`:2103`
- `TXT`：四個項目的標籤。該項目的 SNR 大於 0 就是 `SND_LABELS[0]`（`[bi]`），否則 `SND_LABELS[1]`（`[pi]`）。`:2104-2105`
  - 標籤是看 SNR 數值的正負決定的，不是看項目的聲音位元。顏色校準與滑鼠練習時兩個 SNR 都是 12，所以四個選項的標籤都是 `[bi]`。（推論，由 `:1199`、`:1207`、`:2104` 合起來看）
- `opt_perm`：0–3 的隨機排列；拆成 `UR_item, UL_item, BL_item, BR_item`，也就是右上、左上、左下、右下各放哪個項目。`:2112-2113`
- 每個角落的顏色與標籤照 `opt_perm` 取出，設給元件。`:2115-2136`

### 17.3 準備：作答用的變數（`:2137-2146`）

- 清空 `key_resp_2.keys`、`key_resp_2.rt`。`:2138-2140`
- `_mt_x, _mt_y, _mt_t, _mouse_slot = [], [], [], None`：游標軌跡（x、y、時間）與被點的選項。`:2143`
- `_hold_ok = bool(_hold_on and _hold.ok)`：提示項目呈現的整段時間裡，左鍵是否一直按在圈上。`:2144`
- `_drag = mouse_measures.DragAnswer(dict(zip(NAMES, POS)), MOUSE_HIT_W, MOUSE_HIT_H, held=_hold_on and _hold.ready, down=_hold_on and _hold.prev_down)`：追蹤「拖到選項、放開、再點」的物件（`mouse_measures.py:277`）。`:2145-2146`
  - 傳進去的目標位置是四個角落的中心 `POS`（不是色塊或標籤的中心），命中範圍是以它為中心的 7.0 × 9.5 方框。（推論，由 `:2145` 與 `:491` 合起來看）
- 寫 `task.started`。`:2151`

### 17.4 逐幀：顯示

`BOX`、四個標籤、四個色塊都在 0 秒開始，沒有結束條件，一直顯示到作答。`:2184`、`:2204`、`:2224`、`:2244`、`:2264`、`:2284`、`:2304`、`:2324`、`:2344`

### 17.5 逐幀：作答元件 `key_resp_2`（`:2361-2398`）

開始（0 秒，`:2365`）：

- 在翻頁當下重設 `key_resp_2.clock`、清掉舊按鍵。之後的反應時間都從選項出現的那次翻頁起算。`:2377-2378`
- 滑鼠模式下在翻頁時把游標設成可見。`:2379-2380`

**滑鼠分支**（`RESPONSE_MODE == 'mouse'`，`:2381-2389`）。開始的那一幀不執行（`waitOnFlip` 為真）；之後每一幀：

1. 讀游標位置。`:2382`
2. 把 x、y、時間（`key_resp_2.clock.getTime()`）各加進 `_mt_x`、`_mt_y`、`_mt_t`。`:2383`
3. `_mouse_slot = _drag.update(x, y, t, 左鍵是否按下)`：確認的那一下點在某個選項上時，回傳那個選項的名字，否則 `None`。`:2384`
4. 有回傳就是作答了：`key_resp_2.keys = 'mouse'`、`key_resp_2.rt = _mt_t[-1]`、`key_resp_2.duration = None`、`continueRoutine = False`。`:2385-2389`

**鍵盤分支**（`:2390-2398`）：

1. `getKeys(keyList=['i','o','k','l'], ignoreKeys=["escape"], waitRelease=False)`。`:2391`
2. 有按鍵就記最後一個鍵的名字、反應時間、按住多久，結束 routine。`:2392-2398`

沒有時間限制：routine 只有在作答（或被強制結束）時才會結束。（推論：這個 routine 的元件都沒有結束條件，`while` 也沒有時間上限，`:2170`）

### 17.6 結束

- 所有元件停止自動繪製，寫 `task.stopped`。`:2435-2441`
- 逐幀時寫的時間戳：`BOX.started`、`UL.started`、`UR.started`、`BL.started`、`BR.started`、`vUL.started`、`vUR.started`、`vBL.started`、`vBR.started`、`key_resp_2.started`。`:2191`、`:2211`、`:2231`、`:2251`、`:2271`、`:2291`、`:2311`、`:2331`、`:2351`、`:2372`

---

## 18. 一題：作答之後（手寫，`:2442-2622`）

這一段在 task 的「結束」裡（從 `:2442` 的標記開始），rest 的準備（`:2624`）之前。

### 18.1 位置 → 項目 → 結果（`:2443-2473`）

1. `KEY_TO_SLOT = {'i': 'UL', 'o': 'UR', 'k': 'BL', 'l': 'BR'}`：按鍵對應的角落。`:2443`
2. `SLOT_ITEM = {'UR': UR_item, 'UL': UL_item, 'BL': BL_item, 'BR': BR_item}`：角落對應的項目（來自 `opt_perm`）。`:2444`
3. `pressed_key = key_resp_2.keys`；如果是清單就取最後一個。`:2446-2448`
4. 滑鼠模式下把游標藏起來。`:2450-2451`
5. 決定 `chosen_slot`（選了哪個角落）與 `chosen_item`（那個角落的項目）：`:2452-2460`
   - 滑鼠模式而且 `_mouse_slot` 有值：用它。
   - 否則，按的鍵在 `KEY_TO_SLOT` 裡：用按鍵對應的角落。
   - 都不是：兩者都是 `None`。
6. `outcome`（結果標籤）：`:2462-2469`

| `outcome` | 條件 |
|---|---|
| `noresp` | `chosen_item` 是 `None` |
| `correct` | `chosen_item == target_item` |
| `intrusion` | 不是目標，但等於 `cued_item`（選了被提示位置的那個項目） |
| `other` | 其餘 |

7. `is_correct = (outcome == 'correct')`。`:2471`
8. `err_rel`：沒作答或答對時是 `None`，否則 `chosen_item ^ target_item`（選的項目和目標差在哪：1 顏色、2 聲音、3 兩者）。`:2473`

提示正確的題 `cued_item` 等於 `target_item`，所以不會出現 `intrusion`。（推論）

### 18.2 寫作答的欄位（`:2475-2488`）

| 欄位 | 內容 | 行 |
|---|---|---|
| `opt_perm` | 四個角落（右上、左上、左下、右下）各放哪個項目（字串） | `:2475` |
| `pressed_key` | 按的鍵；滑鼠作答時是字串 `'mouse'`（推論，由 `:2386`、`:2446`） | `:2476` |
| `chosen_slot` | 選的角落名稱 | `:2477` |
| `chosen_item` | 選的項目 0–3 | `:2478` |
| `chosen_color` | 選的選項的色碼 | `:2480` |
| `chosen_label` | 選的選項的音節標籤 | `:2481` |
| `target_label` | 目標的音節標籤 | `:2482` |
| `outcome` | 結果標籤 | `:2483` |
| `err_rel` | 錯在哪（數字） | `:2484` |
| `err_rel_name` | `REL_NAME[err_rel]`；沒有錯就是空字串 | `:2485` |
| `is_correct` | 是否答對 | `:2486` |
| `rt` | `key_resp_2.rt`；滑鼠模式是確認那一下的時間（從選項出現起算） | `:2487` |
| `response_mode` | `RESPONSE_MODE` | `:2488` |

### 18.3 滑鼠的軌跡與指標（`:2489-2516`，只在滑鼠模式）

1. `_init_late = False`（預設）。`:2489`
2. `_mm, _mt_end, _mt_confirm = mouse_measures.measures_to_release(_mt_x, _mt_y, _mt_t, dict(zip(NAMES, POS)), chosen_slot, _drag.release_t, _drag.release_slot)`：算軌跡的指標（`mouse_measures.py:324`）。`:2494-2495`
   - 註解：指標描述的是「移動」，算到在選項上放開左鍵為止；從放開到確認那一下的時間另記為 `mt_confirm_time`。`:2491-2493`
3. `_init_late`：`MOUSE_INIT_LIMIT` 不是 `None`，而且（`_mm['init_time']` 是 `None` 或大於 `MOUSE_INIT_LIMIT`）。`:2496`
4. `_drag_ok = _drag.drag_ok(_hold_ok)`：是否從圈上一直按到游標在某個選項上才放開。`:2497`

寫的欄位：

| 欄位 | 內容 | 行 |
|---|---|---|
| `mt_x`、`mt_y` | 每幀的游標座標（度，0 是畫面中心，y 向上為正），四捨五入到 3 位，存成 JSON 字串 | `:2498-2499` |
| `mt_t` | 每幀的時間（秒，從選項出現起算），四捨五入到 4 位，JSON 字串 | `:2500` |
| `mt_clicks_outside` | 點在選項以外的次數（`_drag.clicks_outside`） | `:2501` |
| `init_limit_s` | `MOUSE_INIT_LIMIT` | `:2502` |
| `init_late` | 起動是否太慢（0 / 1） | `:2503` |
| `mt_end` | 指標算到哪裡為止（`measures_to_release` 回傳的第二個值） | `:2504` |
| `mt_confirm_time` | 在選項上放開到確認那一下的秒數 | `:2505` |
| `drag_ok` | `_drag_ok`（0 / 1） | `:2506` |
| `mt_release_ms` | 第一次放開左鍵的時間（毫秒）；沒有就 `None` | `:2507` |
| `mt_release_slot` | 第一次放開時在哪個選項上 | `:2508` |
| `mt_releases` | 放開的次數 | `:2509` |
| `hold_ok` | `_hold_ok`（0 / 1） | `:2510` |
| `hold_broken` | 提示項目呈現時，按住被中斷的次數 | `:2511` |
| `hold_press_ms` | 圈出現到第一次按在圈上的時間（毫秒） | `:2512` |
| `hold_wait_ms` | 提示項目比預定晚了多久才出現（毫秒；0 表示準時） | `:2513` |
| `hold_ignored` | 按在圈外的次數 | `:2514` |

再加上 `mouse_measures.columns(dict(zip(NAMES, POS)))` 列出的每一個指標：名稱已經以 `mt_` 開頭的照用，否則前面加 `mt_`。`:2515-2516`

- 照 `mouse_measures.py:68-69` 的 `KEYS` 與 `mouse_measures.py:221-223`，欄位會是：`mt_rt`、`mt_init_time`、`mt_move_time`、`mt_pause_time`、`mt_n_pauses`、`mt_hesitation`、`mt_path_len`、`mt_straight_len`、`mt_MAD`、`mt_MAD_time`、`mt_MAD_side`、`mt_AD`、`mt_AUC`、`mt_x_flips`、`mt_y_flips`、`mt_vel_max`、`mt_vel_max_time`、`mt_init_angle`、`mt_init_slot`、`mt_changed_mind`、`mt_n`、`mt_hz`、`mt_closest_UR`、`mt_closest_UL`、`mt_closest_BL`、`mt_closest_BR`。（推論，把兩邊的程式合起來看）

### 18.4 聲音的紀錄（`:2518-2519`）

- `snd.drain_log()` 取出這一題混過的每個聲音的紀錄，每筆寫一欄 `'snd_' + tag`，內容是該筆的摘要字串。`:2518-2519`
- 這一題用過的 tag 是 `item0`–`item3`（`:1222`）與 `probe`（`:1850`），所以欄位是 `snd_item0`、`snd_item1`、`snd_item2`、`snd_item3`、`snd_probe`。（推論）
- 摘要字串的格式在 `snr_runtime.py:149`：語音名、dB、種子、檔名，用直線符號隔開。

### 18.5 練習與滑鼠練習的計分（`:2521-2528`）

- 練習階段答對時 `practice_correct += 1`。`:2521-2522`
- 滑鼠練習而且有作答時，改用「只看顏色」計分：`is_correct = (chosen_item & 1) == (target_item & 1)`；`outcome` 改成 `'correct'` 或 `'other'`；再寫一次 `outcome` 與 `is_correct`（蓋掉 18.2 寫的）。`:2523-2528`
  - 註解：和顏色校準一樣，只有顏色算數（有兩個選項內容相同）。`:2524`

### 18.6 Psi 的更新（`:2530-2547`）

只在校準階段而且有作答時（`is_adapt and chosen_item is not None`）：`:2530`

| 階段 | 餵給 Psi 的位元 `adapt_resp` | 更新哪個物件 | 行 |
|---|---|---|---|
| `adapt_col` | `chosen_item & 1`（選的選項的顏色位元；註解：1 = pink） | `agrt._psi1.update(adapt_resp)` | `:2531-2533` |
| `adapt_snd` | 選的選項的聲音位元為 0 時是 1，否則 0（註解：1 = [bi]） | `agrt._psi2.update(adapt_resp)` | `:2534-2536` |

- `adapt_corr = int(adapt_resp == int(adapt_x > 0))`：這個反應和 `adapt_x` 的正負號是否一致。`:2537`
- `outcome` 改成 `'correct'` 或 `'other'`，`is_correct = bool(adapt_corr)`，再寫一次這兩欄。`:2538-2541`
- 校準階段但沒有作答：`adapt_resp = adapt_corr = None`，Psi 不更新。`:2542-2543`
- 校準階段一律寫三欄：`adapt_x`（Psi 給的強度）、`adapt_resp`、`adapt_corr`。`:2544-2547`

滑鼠練習、練習、主實驗都不呼叫 Psi。（推論：`is_adapt` 只在兩個校準階段為真，`:1191`）

### 18.7 最後一題校準：算出主實驗的水準（`:2549-2572`）

條件：`trial_i == N_ADAPT - 1`（聲音校準的最後一題）。`:2549`

1. `_lams = agrt.estimateLambda()`：兩個維度各自的（位置 α, 斜率 β）估計（`AGRT.py:372`）。`:2550`
2. `(_c_lo, _c_hi), (_s_lo, _s_hi) = agrt.estimateGRTintensities(OVERALL_ACC, _lams)`：依整體正確率目標，拿回每個維度的低、高兩個水準（`AGRT.py:377`）。`:2551`
3. 顏色的兩個值夾在顏色表的範圍內（`np.clip` 到 `_LUT_ARC[0]` … `_LUT_ARC[-1]`）。`:2552-2553`
4. 聲音的兩個值夾在 `-SNR_LIM` … `SNR_LIM` 之間。`:2554-2555`
5. `COLOUR_ARC = [_c_lo, _c_hi]`，`COLOUR_HEX` 是對應的色碼。`:2556-2557`
6. `AUDIO_HI, AUDIO_LO = _s_hi, _s_lo`。`:2558`
7. `agrt.savePosterior(filename + '_posterior')`：存後驗分布（`AGRT.py:408`）。`:2559`
8. 寫欄位（只會出現在這一題的那一列，推論）：

| 欄位 | 內容 | 行 |
|---|---|---|
| `psi_col_alpha`、`psi_col_beta` | 顏色的 α、β | `:2560-2561` |
| `psi_snd_alpha`、`psi_snd_beta` | 聲音的 α、β | `:2562-2563` |
| `final_colour_arc_lo`、`final_colour_arc_hi` | 主實驗用的兩個顏色弧長 | `:2564-2565` |
| `final_snr_hi`、`final_snr_lo` | 主實驗用的兩個 SNR | `:2566-2567` |
| `snr_token` | `SND_TOKEN` | `:2568` |
| `snr_lim` | `SNR_LIM` | `:2569` |

9. 印出兩行結果。`:2570-2572`

之後的練習與主實驗就用這組 `COLOUR_ARC`、`COLOUR_HEX`、`AUDIO_HI`、`AUDIO_LO`。（推論，見 14.2）

### 18.8 滑鼠的提醒（`:2574-2582`）

`_mouse_notes` 是這一題要顯示的提醒清單，只在滑鼠模式下才會有內容（`:2575-2576`）：

| 條件 | 加進去的字 | 行 |
|---|---|---|
| `_init_late` | `MOUSE_LATE_TEXT` | `:2577-2578` |
| `not _hold_ok` | `MOUSE_HOLD_TEXT` | `:2579-2580` |
| 否則，有選到選項但 `not _drag_ok` | `MOUSE_DRAG_TEXT` | `:2581-2582` |

第二、三條是 if / elif，一題最多出現其中一條。`:2579-2582`

### 18.9 回饋（`:2583-2606`）

條件：`phase != 'main' and FEEDBACK_PRE_MAIN`。所以滑鼠練習、兩段校準、練習都有回饋。`:2583`

1. 決定「哪些項目算對」的函式 `_fb_ok`：`:2584-2589`

| 階段 | 算對的項目 |
|---|---|
| `adapt_col`、`practice_mouse` | 顏色位元和目標相同的 |
| `adapt_snd` | 聲音位元和目標相同的 |
| 其餘（`practice`） | 就是目標本身 |

2. 重畫四個色塊與四個標籤（不畫 `BOX`）。`:2591-2592`
3. 對每個角落：那裡的項目算對，就把 `fb_frame` 移到那個角落的位置畫出來。`:2590`、`:2593-2596`
   - 校準與滑鼠練習時有兩個項目算對，所以會框兩個角落；練習時只框一個。（推論）
4. 文字：答對是 `'Correct'`，沒作答是 `'No response'`，否則 `'Wrong'`；下一行固定接 `'The correct option is framed.'`。`:2597-2599`
5. 有滑鼠提醒就接在後面。`:2600-2601`
6. 畫出文字、翻頁、等 `FEEDBACK_SEC`（1.5 秒）。`:2602-2604`
7. 再翻一次（清空畫面），等 0.3 秒。`:2605-2606`

### 18.10 主實驗只顯示提醒（`:2607-2613`）

- 主實驗沒有回饋。但如果 `_mouse_notes` 有內容，就只顯示提醒文字 1.0 秒，再空白 0.3 秒。`:2607-2613`
- 沒有提醒時，主實驗作答後什麼都不顯示，直接往下。（推論）

### 18.11 Builder 原本的欄位（`:2614-2622`）

- `key_resp_2.keys` 空的話設成 `None`。`:2615-2616`
- `trials.addData('key_resp_2.keys', ...)`；有反應時再寫 `key_resp_2.rt`、`key_resp_2.duration`。這三欄是用 `trials.addData` 寫的，其餘都用 `thisExp.addData`。`:2617-2620`
- 重設 routine 計時器。`:2622`

---

## 19. 一題：rest（休息頁）（`:2624-2806`）

### 19.1 元件清單

`rest_text`、`rest_key`。`:2626-2629`

### 19.2 準備：這一題之後要不要顯示、顯示什麼（`:2633-2676`）

- `n_done = trial_i + 1`：做完幾題（不含滑鼠練習；滑鼠練習做完時剛好是 0）。`:2634`
- `_key_lines`：四個鍵的提醒兩行，只在鍵盤模式才有內容；滑鼠模式是空字串。`:2636-2637`

| 條件 | 什麼時候 | 訊息內容 | 行 |
|---|---|---|---|
| `n_done == 0 and N_MP > 0` | 滑鼠練習最後一題之後 | `MOUSE_PRACTICE_DONE` | `:2639-2640` |
| `n_done == N_ADAPT_COL` | 顏色校準做完 | 第 1 部分結束；第 2 部分是同樣的作業，這次調的是聲音，所有方塊顏色相同；休息一下；按空白鍵繼續 | `:2641-2647` |
| `n_done == N_ADAPT` | 聲音校準做完 | 第 2 部分結束；接著是 `N_PRACTICE` 題短練習，顏色與聲音已經為你設好，答完仍會框出正確選項 | `:2648-2654` |
| `n_done == N_PRE` | 練習做完 | 練習結束；答對 `practice_correct` / `N_PRACTICE` 題（百分比）；如果覺得像在猜，現在告訴實驗者；主實驗接著開始，不再有回饋，分成 `n_blocks` 個區塊；（鍵盤模式加四個鍵的提醒） | `:2655-2664` |
| `n_done > N_PRE and (n_done - N_PRE) % BLOCK_SIZE == 0 and n_done < N_TRIALS` | 主實驗每個區塊做完（最後一個除外） | 第幾個區塊結束；休息、眼睛離開螢幕一下；（鍵盤模式加四個鍵的提醒） | `:2665-2671` |
| 其餘 | 其他所有題 | `continueRoutine = False`，訊息是空字串：整個 routine 跳過 | `:2672-2674` |

- `rest_text.setText(rest_msg)`。`:2676`
- 寫 `rest.started`（跳過的題也會寫，因為這一行在逐幀迴圈之前；推論）。`:2685`

主實驗 4 個區塊裡，休息頁出現在第 1、2、3 個區塊之後；第 4 個區塊做完時 `n_done` 等於 `N_TRIALS`，不符合條件，直接結束。（推論，由 `:2665`）

### 19.3 逐幀與結束

- `rest_text` 在 0 秒開始。`:2718`
- `rest_key` 在 0 秒開始，只收空白鍵；按了就結束。`:2739`、`:2754-2761`
- 沒有時間限制。（推論）
- 結束時寫 `rest.stopped`，重設 routine 計時器。`:2804-2806`
- 逐幀時的時間戳：`rest_text.started`、`rest_key.started`。`:2725`、`:2746`

---

## 20. 一題的最後（`:2807-2821`）

1. 把 `thisTrial` 標成完成。`:2808-2809`
2. 迴圈若在等暫停，就在這裡暫停。`:2811-2819`
3. `thisExp.nextEntry()`：這一題所有 `addData` 寫的欄位到這裡成為一列。`:2820`
4. `savePartial(thisExp)`：註解寫「每一題做完都已經在磁碟上，才開始下一題」。`:2821`

一題裡資料寫入的位置整理：

| 寫在哪 | 欄位群 | 本文的節 |
|---|---|---|
| 迴圈開頭 | `thisRow.t`（`:1167`） | 13 |
| study 結束 | 階段、題號、這一題的水準、角落與順序、四個 `studyXX` | 14.6 |
| mask 結束 | `mask_*`、`snd_mask` | 15.3 |
| cue 結束 | 提示與目標的身分、位置、顏色、聲音 | 16.6 |
| task 結束之後 | 作答、結果、滑鼠軌跡與指標、`snd_*`、校準的 `adapt_*`、最後一題校準的 `psi_*` 與 `final_*` | 18 |
| task 結束之後（`trials.addData`） | `key_resp_2.keys`、`.rt`、`.duration` | 18.11 |
| 各 routine 的準備與結束 | `<routine>.started` / `.stopped` | 4 |
| 各 routine 的逐幀 | `<元件>.started` / `.stopped` | 4 |

---

## 21. 一場怎麼結束、寫出哪些檔

### 21.1 正常結束

1. 迴圈跑完，`trials.status = FINISHED`。`:2823`
2. `endExperiment(thisExp, win=win)`：停聲音、清畫面、狀態設成 `FINISHED`。`:2827`
3. `run` 返回，回到 `__main__`：`saveData` 存完整檔並刪掉 partial，`quit` 關視窗、結束 Python。`:2952-2953`

### 21.2 中途按 Esc

- 每個 routine 的逐幀段都檢查 Esc：`thisExp.status = FINISHED`，然後 `endExperiment`、`return`。例：`:1608-1612`
- 等按住起始圈的迴圈裡也有一樣的檢查。`:1911-1913`
- `run` 返回後 `__main__` 照樣往下執行 `saveData` 與 `quit`，所以中途按 Esc 也會存完整檔、刪掉 partial。（推論，由 `:2946-2953` 的順序）
- 沒有完成的那一題：它已經寫的欄位還沒經過 `nextEntry`（`:2820`）；這些欄位最後會不會出現在檔案裡，要看 PsychoPy 存檔時怎麼處理未結束的那一列，這支程式裡沒有寫。

### 21.3 寫出的檔案

檔名主幹是 `data/<participant>_GRTv3_ada_<date>`（`:139`、`:55`）。

| 檔案 | 什麼時候寫 | 行 |
|---|---|---|
| `<主幹>.log` | `setupLogging` 建立，全程寫 | `:183` |
| `<主幹>_snr/` 資料夾 | 建聲音產生器時指定；每題的四個項目聲音、提示聲音、遮蔽噪音 wav 都在裡面 | `:921`、`:956`、`:1221`、`:1850` |
| `<主幹>_partial.csv`（先寫 `.tmp` 再換名） | 每題結束 | `:2849-2855` |
| `<主幹>_posterior`（存後驗分布） | 最後一題校準之後 | `:2559` |
| `<主幹>.csv` | `saveData` | `:2872` |
| pickle 檔（`saveAsPickle(filename)`） | `saveData` | `:2873` |

- 完整 csv 存好後，`_partial.csv` 被刪掉。`:2875-2876`
- 所以資料夾裡如果還留著 `_partial.csv`，表示那一場沒有走到 `saveData`。（推論）
- `ExperimentHandler` 建立時 `savePickle=True`、`saveWideText=True`（`:150`）；`quit` 先呼叫 `thisExp.abort()`，註解說是為了避免離開時再存一次（`:2924`）。

---

## 看到但沒有動的地方

下面只是讀程式時注意到的地方，沒有改任何東西。

1. **說明字串的檔名與現在的檔名不同。** 說明字串寫 `GRTv3_ada.py`，實際檔名是 `GRTv3_ada_EN.py`。`:12`
2. **`originPath` 指向舊檔。** `setupData` 裡的 `originPath` 是一條 Windows 的絕對路徑，結尾是 `GRTv2.py`，路徑裡含有一個使用者帳號名稱。`:149`
3. **歡迎頁說「兩部分」，說明頁說「四部分」。** 歡迎頁：「This session has two parts: a short calibration, then the main experiment」；說明頁：「The session has four parts: colour calibration, sound calibration, a short practice, then the main experiment」。`:403`、`:413`
4. **說明寫「每個區塊之後休息」，程式在最後一個區塊之後沒有休息頁。** 文字在 `:413` 與 `:2662`；條件裡有 `n_done < N_TRIALS`。`:2665`
5. **鍵盤版說明寫標籤在顏色「下面」，畫面上標籤在上面。** `KEYS_INSTRUCTION` 寫「syllable label … underneath」（`:502`，`:413` 的原文相同）；`POS_TXT` 是往上、`POS_COL` 是往下（`:2100-2101`）。滑鼠版說明寫的是「above it」（`:503`），與畫面一致。只有 `RESPONSE_MODE` 改成 `'keys'` 時才看得到這段字。
6. **說明頁在滑鼠模式下仍寫「speed is not important」，同一頁的滑鼠說明寫「Start moving as soon as the options appear」。** `:413`、`:503`
7. **一開始指定、之後沒有用到就被蓋掉的值。** `COLOUR_ARC = [-3.0, +3.0]` 與對應的 `COLOUR_HEX` 只被印出來（`:542-545`），`AUDIO_HI, AUDIO_LO = +6.0, -6.0`（`:912`）沒有被讀；兩者都在第一題之前被 `:998-1000` 蓋掉。
8. **`SND_FEEDBACK` 沒有被讀。** 只有指定的那一行，檔案裡沒有別處用它；它上面是一行只有 `#` 的空註解。`:918-919`
9. **空的註解框。** `:894-900` 的框裡只剩一行公式；`:923-926` 的框是空的；`:434-438` 的框只有兩行編碼說明。
10. **重複或沒有用到的匯入。** `from psychopy import monitors` 出現兩次（`:397`、`:430`）；`import numpy as np` 在 `:28` 與 `:431`；`import json` 在 `:42` 與 `:529`；`ButtonBox` 匯入後檔案裡沒有再出現（`:46`）；`m = win.monitor` 只用來印訊息（`:398-401`）。
11. **迴圈結尾的註解與實際次數不同。** 註解寫「completed N_TRIALS repeats」，實際的 `nReps` 是 `N_TRIALS + N_MP`。`:2822`、`:1147`
12. **校準與滑鼠練習的 `err_rel` 沒有跟著改。** 這些階段的 `outcome`、`is_correct` 會改成只看被校準的維度再寫一次（`:2525-2528`、`:2537-2541`），但 `err_rel`、`err_rel_name` 仍是用「整個項目是否相同」算的（`:2473`、`:2484-2485`）。所以選到「被校準的維度正確、另一個位元不同」的選項時，同一列會是 `outcome = 'correct'` 而 `err_rel` 不是空的。（推論）
13. **`is_practice` 這個名字有兩個意思。** 程式裡的變數 `is_practice` 只指 `phase == 'practice'`（`:1189`），而且只有它會累加 `practice_correct`（`:2521`）；寫進資料檔的欄位 `is_practice` 則把滑鼠練習也算進去（`:1651`）。
14. **音節標籤是看 SNR 的正負號決定的。** `TXT` 用 `SNR_LEVELS[...] > 0` 判斷（`:2104`）。主實驗的兩個 SNR 來自校準結果（`:2558`），程式沒有檢查它們是不是一正一負；如果兩個都大於 0，四個選項的標籤會全是 `[bi]`，都不大於 0 則全是 `[pi]`。（推論）
15. **四個標籤只有 `BL` 多設了一次顏色。** `BL.setColor('white', colorSpace='rgb')`，其他三個沒有這一行。`:2124`
16. **`units='deg'` 只寫在部分元件上。** `colorBL`、`colorBR`、`UL` 明寫了 `units='deg'`（`:595`、`:610`、`:653`），同類的其他元件沒有寫；視窗本身的單位就是 `deg`（`:223`）。
17. **`key_resp_2` 的三欄用的是 `trials.addData`。** 其餘欄位都用 `thisExp.addData`。`:2617-2620`
18. **滑鼠練習的遮蔽檔名帶負號。** `make_mask_noise(trial_i)` 用題號排檔名（`:955`、`:1287`），滑鼠練習的題號是負的，所以檔名會像 `mask_-006_…`。（推論）
19. **等按住起始圈的迴圈裡沒有暫停的處理。** 其他逐幀段都有 `pauseExperiment` 的檢查（例 `:2028-2036`），這個內層迴圈只檢查 Esc。`:1906-1915`
20. **說明文字裡的數字是寫死的。** `MOUSE_INSTRUCTION` 寫「The first six trials」（`:503`），題數常數是 `N_MOUSE_PRACTICE`（`:497`）；說明頁寫「four blocks」（`:413`），區塊數是算出來的 `n_blocks`（`:453`）。現在的值兩邊一致；常數改了文字不會跟著變。（推論）
21. **檔名裡的日期與資料列裡的 `date` 可能差幾秒到幾分鐘。** 檔名用的是模組載入時取的日期字串（`:63`、`:139`）；`run()` 一開始又把 `expInfo['date']` 換成當下的時間（`:364`），而每列帶的場次資訊就是這個 `expInfo`（`:148`）。（推論）
