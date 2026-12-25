# 易讀性評分 04：實驗室 GRT 腳本匯入的 Python 模組

檔案：`AGRT.py`、`snr_audio.py`、`snr_runtime.py`、`mouse_measures.py`、`audio_pick.py`（共 1496 行程式碼）。
讀者：用 PsychoPy Builder、會寫 Code Component 的研究者，只有程式檔，用 Ctrl-F 找東西。

## 合併分數（整組）

| criterion | max | score |
|---|---|---|
| A 找得到 | 20 | 18.7 |
| B 合乎 Builder 的想法 | 20 | 11.0 |
| C 安全地改數值 | 15 | 11.4 |
| D 每一塊的大小 | 15 | 10.4 |
| E 命名 | 10 | 6.4 |
| F 註解 | 10 | 6.1 |
| G 殘留物 | 10 | 5.9 |
| **合計** | **100** | **69.8** |

範圍 65–74。最沒把握的是 B（「模組該放進哪個分頁」沒有現成的尺，是判斷），其次是 A 的 T6。

算法：B–G 是各檔分數依程式碼行數加權（401、281、213、276、325，合計 1496）；A 依評分表的定義，是六個找東西任務的直接加總。

```
B = (401×6  + 281×11 + 213×16 + 276×13 + 325×12) / 1496 = 16393 / 1496 = 10.96
C = (401×9  + 281×12 + 213×12 + 276×13 + 325×12) / 1496 = 17025 / 1496 = 11.38
D = (401×7  + 281×15 + 213×12 + 276×10 + 325×10) / 1496 = 15588 / 1496 = 10.42
E = (401×4  + 281×7  + 213×8  + 276×6  + 325×8 ) / 1496 =  9531 / 1496 =  6.37
F = (401×3  + 281×6  + 213×8  + 276×7  + 325×8 ) / 1496 =  9125 / 1496 =  6.10
G = (401×2  + 281×7  + 213×6  + 276×8  + 325×8 ) / 1496 =  8855 / 1496 =  5.92
A = 3.33 + 3.33 + 3.33 + 3.33 + 3.33 + 2 = 18.65
合計 = 18.65 + 10.96 + 11.38 + 10.42 + 6.37 + 6.10 + 5.92 = 69.80
```

對照：如果 A 也照各檔加權（每檔把自己的任務換算成 20 分），A = 28216 / 1496 = 18.86，合計 = (401×51 + 281×78 + 213×74 + 276×77 + 325×78) / 1496 = 104733 / 1496 = 70.01。兩種算法差 0.2 分。

## 各檔分數

每檔的 A = 該檔任務的平均 ÷ 3.33 × 20。

| criterion | max | `AGRT.py` | `snr_audio.py` | `snr_runtime.py` | `mouse_measures.py` | `audio_pick.py` |
|---|---|---|---|---|---|---|
| A | 20 | 20 (T2) | 20 (T1) | 12 (T6) | 20 (T3, T4) | 20 (T5) |
| B | 20 | 6 | 11 | 16 | 13 | 12 |
| C | 15 | 9 | 12 | 12 | 13 | 12 |
| D | 15 | 7 | 15 | 12 | 10 | 10 |
| E | 10 | 4 | 7 | 8 | 6 | 8 |
| F | 10 | 3 | 6 | 8 | 7 | 8 |
| G | 10 | 2 | 7 | 6 | 8 | 8 |
| 合計 | 100 | **51** | **78** | **74** | **77** | **78** |
| 程式碼行數 | | 401 | 281 | 213 | 276 | 325 |

一句話：四個自己寫的模組都在 74–78，拉低整組的是第三方的 `AGRT.py`（51），它佔了 27% 的行數。

## A. 找得到（18.7 / 20）

| 任務 | 搜尋字 → 命中行數 | 要讀幾行 | 落點 | 分數 |
|---|---|---|---|---|
| T1 dB 怎麼變成噪音音量 | `noise` → 20 行，第 12 個命中就是答案；或 `snr_db` → 12 行，第 2 個是函式開頭、第 4 個是答案 | `mix_components` 27 行 | `snr_audio.py:267`（噪音相對語音的大小），`snr_audio.py:272`（整段再調到固定音量） | 3.33 |
| T2 適應程序怎麼選下一個刺激 | `choose` → 0；`next` → 11 行，第 3 個是註解 `#Generate next intensity` | `update` 19 行（140–158） | `AGRT.py:157`（期望熵最小的那一格） | 3.33 |
| T3 最大偏離（MAD）的定義 | `maximum` → 0；`MAD` → 8 行，第 1 個就是文字定義 | 定義 1 行 + 程式 8 行（139–146） | `mouse_measures.py:29`（文字），`mouse_measures.py:146`（程式） | 3.33 |
| T4 改「按住起始圓」的規則 | `hold` → 11 行，前 5 個是不相干的 `_hold` 函式與說明；`start circle` → 2 行，第 1 個就是 | `HoldTracker` 44 行（231–274） | `mouse_measures.py:248`–`265`（`update`），`mouse_measures.py:269`（`ready`） | 3.33 |
| T5 怎麼選耳機輸出裝置 | `headphone` → 39 行（太多，但開頭說明就寫了順序）；`choose` → 2 行，第 1 個就是 | 說明 23–35，函式 55 行 | `audio_pick.py:204`（`select_output_device`），順序在 `audio_pick.py:79`（`rank_names`），關鍵字在 `audio_pick.py:44` | 3.33 |
| T6 噪音種子記在哪 | `seed` → 17 行，第 7、8 個是答案 | `make` 54 行，再追 `_log` → `drain_log` → 說明裡的 `addData` | `snr_runtime.py:144`、`snr_runtime.py:149`（放進一個清單），`snr_runtime.py:167`（取出），真正寫進資料檔只出現在說明 `snr_runtime.py:42`–`43` | 2 |

T6 給 2 的理由：種子先進 `self._log`，要再搜一次 `_log` 才知道由 `drain_log` 交出去，寫進資料檔的那一行不在這個檔裡，值分在三處。
T4 補充：圓的半徑不在這個檔（由呼叫的人傳進 `HoldTracker(radius)`，`mouse_measures.py:243`），但規則本身都在 `update` 裡，所以仍給滿分。

## B. 合乎 Builder 的想法（11.0 / 20）

問題是：只看模組，讀者知不知道在 Code Component 的哪個分頁呼叫什麼？

**`AGRT.py` 6 分**（在 6 與 7 之間拿不定，取低）
- 流程由類別承載：`class agrtPsiObject`（`AGRT.py:75`）、繼承 `StairHandler` 的 `class AGRTHandler`（`AGRT.py:194`）。
- 迭代協定：`__next__`（`AGRT.py:349`）、`next = __next__`（`AGRT.py:361`）。
- 回呼函式：`RunAdaptiveBlock(trialFun, ...)`（`AGRT.py:432`），整個試次要包成一個函式交進去，跟 Builder 的 routine 完全不同。
- 唯一的使用說明是 `AGRT.py:210`–`266` 的說明文字，但它講的參數（`intensRange`、`alphaRange`、`stepType`、`expectedMin`…）在 `AGRT.py:199`–`208` 的參數列裡一個都沒有，上面還留著 `# UPDATE DOC STRING`（`AGRT.py:209`）。
- 實驗腳本實際用的是 `agrt._psi1.nextIntensity` 和 `agrt._psi1.update(...)`（查名稱時看到 `GRTv3_ada_EN.py:1204`、`GRTv3_ada_EN.py:2533`），是底線開頭的內部物件；模組公開的 `addResponse`、`next` 在整個 repo 沒人呼叫。讀者照模組的說明走，走不到實際的用法。
- 有分節橫幅（`AGRT.py:71`–`73` 等），`RunAdaptiveBlock`（`AGRT.py:446`–`460`）勉強算一座橋：建立 → 迴圈 → 回報 → 估計。

**`snr_audio.py` 11 分**
- 有分節（設定 / 基本工具 / 語音 / 噪音 / 混音 / 自我檢查），開頭有用法（`snr_audio.py:19`–`21`）。
- 沒寫任何分頁。
- 兩個「入口」互相打架：開頭用法示範 `mix_at_snr_logged`，`snr_audio.py:325` 說「實驗執行期用這個」（`render_at_snr`），而這兩個函式在 repo 裡都沒人用；實際入口是 `snr_runtime.py`。
- 函式一層叫一層（`render_at_snr` → `mix_at_snr_logged` → `mix_at_snr` → `mix_components` → `speech_shaped_noise` → `_ltas` → `_load_speech`），而且排列是由下往上（先工具、後主功能）。
- 執行時改模組全域變數：`global _SPEECH_CACHE`（`snr_audio.py:153`）、`global _LTAS_CACHE`（`snr_audio.py:208`）。

**`snr_runtime.py` 16 分**（這組最好）
- 用法直接用 Builder 的東西寫：`thisExp.dataFileName`、`audiUR.setSound(path, secs=1.0, hamming=True)`、`thisExp.addData`（`snr_runtime.py:35`–`43`）。
- 點名分頁與時機：「發生在 Begin Routine」（`snr_runtime.py:15`）、「每個試次結束時呼叫一次」（`snr_runtime.py:168`）。
- 扣分：建立物件該放哪個分頁（Begin Experiment）沒明說，要從 `filename = thisExp.dataFileName` 推；主體是類別（`snr_runtime.py:61`）；`@staticmethod`（`snr_runtime.py:199`）。

**`mouse_measures.py` 13 分**
- 呼叫範例在 `mouse_measures.py:7`；「每個試次之後算」（`mouse_measures.py:3`）可推到 End Routine；`HoldTracker.update`、`DragAnswer.update` 都寫「called once per frame」（`mouse_measures.py:234`、`mouse_measures.py:281`），可對到 Each Frame。
- 扣分：物件何時建立（Begin Routine）沒寫；`ready`、`ok`、`drag_ok`、`measures_to_release` 各自該在哪個分頁用沒寫；兩個帶狀態的類別加 `@property`（`mouse_measures.py:267`）；函式裡再定義函式（`mouse_measures.py:158`）。

**`audio_pick.py` 12 分**
- 有寫要呼叫什麼：「The scripts call `setup_from_argv(sys.argv)`」（`audio_pick.py:23`）；`register_label` 提到 Builder 的 `deviceLabel='Laptop'`（`audio_pick.py:276`）。
- 扣分：沒寫哪個分頁（必須在聲音元件建立之前）；第一步整段是命令列（`audio_pick.py:12`–`21`）、裝置名用 `--audio-device` 從命令列給（`audio_pick.py:26`），Builder 使用者按 Run 時沒有命令列；三層 try/except 逐一試後端（`audio_pick.py:115`–`153`）；把函式當參數傳（`probe=None`，`audio_pick.py:204`）。

## C. 安全地改數值（11.4 / 15）

起點是指標檔的「不是 0/1/2、也不在全大寫指定式裡的數字」，五個檔共 121 個，全部讀過。

| 檔 | 個數 | 真的是邏輯裡的裸數字 | 無害 | 分數 |
|---|---|---|---|---|
| `AGRT.py` | 15 | 3（20%）：`.99` 兩次、`4` | 12：預設參數 `100`×6、`0.75`×2，索引 `3`×2，容差 `1e-6`×2 | 9 |
| `snr_audio.py` | 55 | 8（15%）：分析窗 `0.005`、`0.001`、`0.025`、`0.005`，門檻 `0.5`、`1e-4`，音高範圍 `300`、`70` | 47：其中 34 個在自我檢查 `validate()`，其餘是單位換算 `1000`、dB 公式的 `10`/`20`、16-bit 常數 | 12 |
| `snr_runtime.py` | 33 | 1（3%）：`1024` | 32：其中 27 個在 `validate()`；`keep_last=32` 是有名字的預設值 | 12 |
| `mouse_measures.py` | 11 | 1（9%）：`0.05` | 10：極小值、`360.0`、`hz=60.0` 預設 | 13 |
| `audio_pick.py` | 7 | 5（71%）：`60.0`×3、`0.2`×2 | 2：`13`（有註解）、種子預設 | 12 |
| 合計 | 121 | 18（15%） | 103 | |

好的地方：研究者會改的值在檔頭、有名字、有單位、有「為什麼」——`snr_audio.py:42`–`61`、`mouse_measures.py:60`–`66`、`audio_pick.py:44`–`50`。

要改兩處以上才一致的值：
- `AGRT.py:295` 與 `AGRT.py:300`：飽和機率 `.99`，兩個維度各寫一次。
- `AGRT.py:203`、`AGRT.py:432`、`AGRT.py:518`：格點數預設 `100` 出現在三個函式的參數列。
- `snr_runtime.py:79` 與 `snr_runtime.py:200`：預設 token `'bi'` 各寫一次，還要跟 `snr_audio.py:36` 的鍵一致。
- `audio_pick.py:314`、`audio_pick.py:336`、`audio_pick.py:354`：校準噪音預設 60 秒，程式裡三處，說明 `audio_pick.py:18` 再一處。
- `audio_pick.py:317`：說明裡寫死「65 dB」，而數值在 `LEVEL_TARGET_DB`（`audio_pick.py:47`）。
- `mouse_measures.py:133`：速度平滑窗 `0.05` 秒沒有名字，只在說明 `mouse_measures.py:35` 寫「50 ms」。
- `mouse_measures.py:228`–`229`：同一套按住 / 拖曳規則在線上版的 JavaScript 另有一份，改這裡不會改到那裡（註解自己有講）。
- `AGRT.py` 沒有任何單位說明：`dim1range`、`dim2range` 的單位完全看呼叫的人。

## D. 每一塊的大小（10.4 / 15）

| 檔 | 最長三塊 | 最深巢狀 | 超過 120 字元的行 | 分數 |
|---|---|---|---|---|
| `AGRT.py` | `AGRTHandler.__init__` 118 行（199 起，其中 57 行是錯的說明）、`GRTSubjectModel` 57 行（539）、`agrtPsiObject.__init__` 53 行（81） | 5 層，`AGRT.py:398` | 31 / 597 = 5.2%；13 行超過 160，最長 275 字元（`AGRT.py:506`）、266（`AGRT.py:151`） | 7 |
| `snr_audio.py` | `validate` 58（337）、`_load_speech` 47（142）、`mix_components` 27（247） | 3 層 | 0 | 15 |
| `snr_runtime.py` | `validate` 61（214）、`make` 54（102）、`__init__` 18（79） | 2 層 | 0 | 12 |
| `mouse_measures.py` | `measures` 72（93，內有三個 `# ----` 標記）、`to_target_frame` 19（188）、`update` 18（248） | 4 層，`mouse_measures.py:85` | 7 / 335 = 2.1% | 10 |
| `audio_pick.py` | `list_output_devices` 61（108）、`select_output_device` 55（204）、`main` 45（349） | 4 層，`audio_pick.py:251` | 8 / 398 = 2.0% | 10 |

`AGRT.py` 的問題不在函式長度，而在一行塞一整個算式：`AGRT.py:133`（208 字元）、`AGRT.py:151`（266）、`AGRT.py:161`（199）、`AGRT.py:450`（243）。

## E. 命名（6.4 / 10）

抽看的名稱（共 60 個以上）與發現：

**`AGRT.py` 4 分**（看了 `agrtPsiObject`、`xPrecision`、`aPrecision`、`bPrecision`、`delta`、`lapse`、`marginalLapse`、`lapseRate`、`lam`、`lamb`、`lambdas`、`dim1steps`、`Xsteps`、`nTrials`、`numTrials`、`trialFun`、`trialFunction`、`blockingFactor`、`blockFactor`、`savePosterior`、`_psi1`、`mymean`、`mystim`、`intensity`）
- 名字跟內容不符：`xPrecision` / `aPrecision` / `bPrecision`（`AGRT.py:81`）裝的是格點「數」，不是精度（`AGRT.py:91` 直接當 `linspace` 的點數）。
- 名字跟內容不符：`agrtPsiObject.savePosterior`（`AGRT.py:182`）不存檔，只回傳（`AGRT.py:184`）。
- 一件事多個名字：失誤率叫 `delta`（`AGRT.py:81`）、`lapse`（`AGRT.py:204`）、`marginalLapse`（`AGRT.py:288`）、`lapseRate`（`AGRT.py:432`）。
- 一件事多個名字：參數對叫 `lam`（`AGRT.py:163`）、`lamb`（`AGRT.py:165`）、`lambdas`（`AGRT.py:377`）。
- 一件事多個名字：`dim1steps` / `Xsteps`，`nTrials` / `numTrials`，`trialFun` / `trialFunction`，`blockingFactor` / `blockFactor`（`AGRT.py:203`、`AGRT.py:432`、`AGRT.py:474`、`AGRT.py:491`）。
- 一個名字兩件事：`delta` 在 `AGRT.py:96` 是失誤率，在 `AGRT.py:550`、`AGRT.py:555` 是決策界線的截距。
- 底線開頭的 `_psi1`、`_psi2`（`AGRT.py:307`、`AGRT.py:312`）其實是實驗腳本從外面直接用的東西。

**`snr_audio.py` 7 分**（看了全部 11 個大寫常數、`mix_components`、`mix_at_snr`、`realised_snr`、`new_seed`、`sp`、`nz`、`w`、`W`、`f`、`fn`、`lead`、`on`、`ac`）
- 常數與函式名清楚。
- 一個名字兩件事：`w` 是檔案（`snr_audio.py:73`）也是白噪音（`snr_audio.py:235`），旁邊還有大寫 `W`（`snr_audio.py:236`）；`f` 是一段聲音（`snr_audio.py:129`）也是頻率軸（`snr_audio.py:237`）；`fn` 是檔名（`snr_audio.py:159`）也是頻率軸（`snr_audio.py:386`）。
- 一兩個字母的名字活過 5 行：`x` 在 `_load_speech` 從 159 行用到 186 行，`sp` / `nz`。

**`snr_runtime.py` 8 分**（看了 `SNRStimulus`、`make`、`make_many`、`drain_log`、`stats`、`rebuild`、`keep_wavs`、`keep_last`、`n_made`、`_log`、`_written`、`_t_total`、`realised`、`peak_scale`）
- 大致清楚。`_rms`（`snr_runtime.py:57`）跟 `snr_audio.py:68` 是同一個函式兩份。`r`、`a`、`b`、`ya`、`yb` 只在自我檢查裡。

**`mouse_measures.py` 6 分**（看了 7 個門檻常數、`KEYS`、`_hold`、`_flips`、`measures`、`HoldTracker`、`held`、`out`、`ready`、`ok`、`broken`、`p`、`g`、`w`、`k`、`L`、`u`、`s_`）
- 名字跟內容不符：`KEYS`（`mouse_measures.py:68`）裝的是量數的名稱，在 PsychoPy 的情境裡會被讀成鍵盤按鍵。
- 一個字兩件事：`_hold`（`mouse_measures.py:72`）是「取最後一筆樣本」，`HoldTracker`（`mouse_measures.py:231`）是「按住按鈕」；搜 `hold` 先掉進前者。
- 一個名字兩件事：`out` 在 `mouse_measures.py:95` 是結果字典，在 `mouse_measures.py:245` 是「游標在圓外」。
- `ready` 與 `ok`（`mouse_measures.py:268`、`mouse_measures.py:272`）差別只在說明文字裡。
- `measures` 裡一個字母的名字活很久：`p`（102 到 154 行）、`g`（`mouse_measures.py:122`）、`w`（`mouse_measures.py:123`）、`L`（`mouse_measures.py:140`）。

**`audio_pick.py` 8 分**（看了 5 個常數與 18 個函式名、`cand`、`order`、`tried`、`host`、`a`、`ap`）
- 函式名幾乎都自己說明用途（`looks_like_headphones`、`rank_names`、`probe_device`…）。
- `parse_argv`（`audio_pick.py:88`）其實還讀環境變數和檔案。
- `host` 在 `audio_pick.py:218` 是電腦名稱，`host_api` 在 `audio_pick.py:161` 是音訊介面。
- `a` 在 `audio_pick.py:361` 之後活了 30 行。

## F. 註解（6.1 / 10）

查證為「今天是錯的」的註解共 **10 個**（`AGRT.py` 4、`snr_audio.py` 4、`snr_runtime.py` 1、`audio_pick.py` 1、`mouse_measures.py` 0）。

**`AGRT.py` 3 分**
- 錯 1：`AGRT.py:210`–`266` 整段參數說明對不上 `AGRT.py:199`–`208` 的參數。
- 錯 2：`AGRT.py:409` 說存成 pickle 檔，`AGRT.py:422` 用的是 `np.save`。
- 錯 3：`AGRT.py:541`–`542` 說回傳「反應機率」，實際回傳一個抽出來的反應（`AGRT.py:586`、`AGRT.py:595`）。
- 錯 4：`AGRT.py:477` 寫參數叫 `blockFactor`，實際叫 `blockingFactor`（`AGRT.py:474`）。
- 難的地方沒註解或只有記號：`AGRT.py:133`（四維陣列一行算完）、`AGRT.py:161`、`AGRT.py:170`、`AGRT.py:590`（自己呼叫自己的 lambda）。`#Create P(lambda | x, r)` 這類註解（`AGRT.py:147`）對這位讀者是術語。
- 有用的：`AGRT.py:124`–`126` 說明 alpha、beta、x 各是什麼——但它在被註解掉的區塊裡。

**`snr_audio.py` 6 分**
- 加分：這組最好的「為什麼」註解——`snr_audio.py:42`–`61`（每個常數為什麼必要、不做會怎樣、實測數字）、`snr_audio.py:265`–`266`、`snr_audio.py:303`–`313`。
- 錯 1：`snr_audio.py:6`–`7` 說受試者報告「較吵 / 較清楚」；實驗腳本開頭寫的是報告 [bi] / [pi]（查名稱時看到 `GRTv3_ada_EN.py:13`）。
- 錯 2：`snr_audio.py:42`「兩個 token 對齊」、`snr_audio.py:47` 與 `snr_audio.py:147` 的 be / pe 實測值——現在 `SPEECH_FILES` 只有一個 `'bi'`（`snr_audio.py:36`），檔頭 `snr_audio.py:5` 也寫「單一 token」。
- 錯 3：`snr_audio.py:325`「實驗執行期用這個」——`render_at_snr` 在 repo 沒人呼叫。
- 錯 4：`snr_audio.py:40`「見 90_Sources/winn2020.md」——那個資料夾裡沒有這個檔（列目錄確認）。
- 沒註解的難處：`snr_audio.py:128`–`136`（用自相關找有聲段，`300`、`70` 是什麼沒講）、`snr_audio.py:235`–`240`。
- 未查證、不計分：`snr_audio.py:36` 說 44.1 kHz，`snr_runtime.py:14` 說 22050 Hz，兩句對不起來（沒有讀音檔確認）。

**`snr_runtime.py` 8 分**
- 加分：`snr_runtime.py:6`–`31` 解釋為什麼即時做、為什麼回傳路徑不回傳陣列，還交代延遲多少、落在哪個分頁。
- 錯 1：`snr_runtime.py:133`「>0 表示峰值被壓下來過」——`write_wav` 沒壓時回傳 1.0，壓過才小於 1（`snr_audio.py:88`、`snr_audio.py:90`），「>0」永遠成立。
- `snr_runtime.py:10`–`12` 講已封存的舊腳本的做法，對今天的讀者是雜訊。

**`mouse_measures.py` 7 分**
- 加分：`mouse_measures.py:17`–`43` 每個量數一行定義加單位；`mouse_measures.py:45`–`49` 說明哪些跟慣例一致、哪些不是。逐一對過 `init_time`、`pause_time`、`MAD`、`AD`、`AUC`、`vel_max`、`mt_hz`、`init_angle`，都與程式相符，錯 0 個。
- 沒註解的難處：`mouse_measures.py:106`（`np.hypot(*(...).T)` 這個寫法出現五次）、`mouse_measures.py:131`、`mouse_measures.py:158`–`161`（函式裡的函式加 lambda）。
- `mouse_measures.py:49`、`mouse_measures.py:226` 指向「DECISIONS 39 / 40」，讀者手上沒有那份文件。

**`audio_pick.py` 8 分**
- 加分：`audio_pick.py:1`–`37` 把「為什麼需要、怎麼用、取用順序」講完；`audio_pick.py:129`–`131`、`audio_pick.py:179` 是真正的「為什麼」。
- 錯 1（小）：`audio_pick.py:212` 列的回傳鍵少了 `host`（`audio_pick.py:246`–`247`）；另外 `--clear`（`audio_pick.py:357`）不在開頭的選項清單。
- `audio_pick.py:316` 引用別的檔的行號（`snr_audio.py:272`、`sft_noise.py:100`），今天都對，但一改就會錯。
- `audio_pick.py:330` 的檔名樣式 `T??_*3.wav` 沒說明為什麼。

## G. 殘留物（5.9 / 10）

「沒人用」都用整個 repo 的 `.py` / `.js`（排除 `archive/`）搜過。

**`AGRT.py` 2 分**
- 沒人用的函式 / 類別：`RunAdaptiveBlock`（432–460）、`GRTHandler`（467–484）、`RunGRTBlock`（491–510）、`RunAdaptiveGRTExperiment`（517–532）、`GRTSubjectModel`（539–595）。本地補的 `mvnun` 備援（29–63）只服務 `GRTSubjectModel`。合計約 200 / 597 行（三分之一）在這個 repo 用不到。
- `addResponse`（`AGRT.py:318`）、`__next__`（`AGRT.py:349`）也沒人呼叫（實驗腳本直接用 `_psi1`）。
- 註解掉的程式：`AGRT.py:93`–`94`、`119`–`128`、`131`、`135`–`138`、`173`–`180`、`201`–`202`、`270`、`297`、`302`；註解掉的匯入 `AGRT.py:20`、`24`、`25`、`27`。
- Python 2 的相容匯入：`AGRT.py:17`–`19`。
- 到不了的分支：`AGRT.py:114`–`115`（外層 `AGRT.py:106` 已保證 `AGRT.py:112` 的條件為真）。
- 重複指定：`AGRT.py:82` 同一行把 `_probLambdaGivenXResponse` 指定兩次。
- 重複區塊：`AGRT.py:295`–`298` 對 `300`–`303`；`307`–`311` 對 `312`–`316`；`450`–`453` 對 `506`–`510`；`393`–`395` 對 `403`–`405`。

**`snr_audio.py` 7 分**
- 沒人用：`render_at_snr`（322–330）、`mix_at_snr_logged`（298–319，只被前者與開頭用法提到）。
- 重複：`_rms`（68–69）與 `snr_runtime.py:57`–`58` 一模一樣；`realised_snr`（285–290）與 `snr_runtime.py:126`–`128` 是同一個計算。
- 兩個 token 時代留下的說明（見 F）。

**`snr_runtime.py` 6 分**
- 沒人用：`stats()`（172–180）與只餵給它的 `_t_total`（`snr_runtime.py:92`、`snr_runtime.py:138`）。
- 設了沒人動的開關：`keep_wavs` / `keep_last`（`snr_runtime.py:79`）沒有任何呼叫者傳值，所以 `_prune`（186–197）從來不會執行。
- 沒用到的變數：`a, b`（`snr_runtime.py:236`）。
- 重複：見上（`_rms`、實際 SNR 的計算）。

**`mouse_measures.py` 8 分**
- `resample`、`time_normalise`、`to_target_frame`、`side_of`（167–218，52 行）只有測試在用；說明有交代是為日後分析準備（`mouse_measures.py:51`–`54`）。

**`audio_pick.py` 8 分**
- 重複區塊：`audio_pick.py:227`–`229` 對 `235`–`238`（列出裝置再報錯）；`audio_pick.py:311` 對 `346`。
- 沒有未用的匯入或函式（`beep`、`level` 只走命令列）。

## 不計分的報告

**會卡住的地方**
1. `AGRT.py:133`：一行用四維陣列廣播算出整張機率表，這位讀者無從拆解。
2. `AGRT.py:210`：照這段說明傳參數會直接出錯，而且看不出該信哪一邊。
3. `mouse_measures.py:248`：規則靠三個跨幀的旗標（`held`、`out`、`prev_down`）加 `@property` 組成，要改規則得先在腦中跑過每一幀。
4. `audio_pick.py:115`：三層 try/except 加 `getattr` 抓內部方法，看不出自己的機器走哪一條。
5. `snr_audio.py:128`：用自相關判斷有聲段，`300` 和 `70` 沒有任何說明。

**最有幫助的三件事**
1. 會改的值放在檔頭、有名字、有單位、有「不這樣做會怎樣」：`snr_audio.py:42`–`61`、`mouse_measures.py:60`–`66`、`audio_pick.py:44`–`50`。
2. 開頭說明直接用 Builder 的物件示範並點名分頁：`snr_runtime.py:15`、`snr_runtime.py:35`–`43`；量數逐一定義加單位：`mouse_measures.py:17`–`43`。
3. 函式小、一個只做一件事，而且 `snr_audio.py`、`snr_runtime.py` 可以單獨執行自我檢查（`snr_audio.py:337`、`snr_runtime.py:214`）。

**最便宜的改進**（只描述，沒有改）
1. `AGRT.py`：把 `AGRT.py:210`–`266` 換成十行「本 repo 的用法」——Begin Experiment 建立 `AGRTHandler`、Begin Routine 讀 `_psi1.nextIntensity`、End Routine 呼叫 `_psi1.update`、區段結束 `estimateGRTintensities`。影響 B、F；該檔約 +6，整組約 +1.6。
2. `AGRT.py`：在 `AGRT.py:432` 前加一條橫幅「以下本 repo 未使用」，並刪掉註解掉的程式。影響 G、D；該檔約 +4，整組約 +1.1。
3. `snr_audio.py`、`mouse_measures.py`、`audio_pick.py` 的開頭各加四行「哪個分頁呼叫什麼」。影響 B；每檔約 +3，整組約 +1.8。
4. 修掉查到的錯註解：`snr_audio.py:6`–`7`、`42`、`47`、`147`、`325`、`40`，`snr_runtime.py:133`。影響 F；整組約 +0.6。
5. `mouse_measures.py` 改名：`KEYS`、`_hold`、`self.out`，並把 `0.05`（`mouse_measures.py:133`）取名；`snr_runtime.py` 拿掉 `stats` 與 `a, b`。影響 E、C、G；整組約 +0.6。

**把握程度**
- 合計 69.8，範圍 65–74。
- 最沒把握：B。評分表的級距是為實驗腳本寫的，套在模組上要自己換算。`AGRT.py` 的 B 若給 7、`snr_audio.py` 若給 13，整組多 0.6。
- A 的 T1 與 T6 各有 1.3 分的上下空間（T1 若嚴格要求第一個字就落點會變 2；T6 若把說明裡的 `addData` 範例算作落點會變 3.33）。

**第三方與本地的比例**
- `AGRT.py` 被扣的 49 分幾乎都來自上游原始碼；本地補丁（`AGRT.py:29`–`63`）只貢獻 G 的一小部分（它服務的函式在這裡沒人用），估計不到一成。
- 這組沒有 Builder 產生後手改的檔案。

**讀取範圍**
- 只讀了這五個檔與指標檔。為了確認名稱有沒有被使用，在其他程式檔做了搜尋，並看了 `GRTv3_ada_EN.py`、`sft_noise.py`、`online/grt_calib/experiment.js` 的命中行。沒有執行任何測試或實驗，沒有改 repo。
