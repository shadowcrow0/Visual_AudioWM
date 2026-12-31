# 04 實驗室 GRT 腳本共用的 Python 模組（細部結構）

## 總覽

- `AGRT.py`：Psi 適應式程序（每一題挑「最能縮小不確定」的刺激水準）。第三方 GPL 程式，本地只補了一段 scipy 相容碼。兩支 GRT 實驗室腳本、線上工具與測試都用它。
- `snr_audio.py`：把一個語音檔混進「語音頻譜噪音」，訊噪比（SNR，語音比噪音大多少，單位 dB）可以是任意實數。`snr_runtime.py`、兩支 GRT 腳本（做遮蔽噪音）、`sft_noise.py`、`audio_pick.py` 和幾支分析程式用它。
- `snr_runtime.py`：`SNRStimulus`，實驗進行中現混現存 wav、留紀錄、可由種子重建。GRT 腳本與線上的刺激產生器用它。
- `mouse_measures.py`：一條滑鼠軌跡的各項指標，加上「按住起始圈」「拖到選項再點」兩段逐幀邏輯。兩支 GRT 腳本與線上轉檔程式用同一份。
- `audio_pick.py`：找出並試開音訊輸出裝置，優先耳機。GRT 腳本、SFT 腳本、`sound_perception_EN.py` 開場都呼叫它。
- `agrt_setup.py`：離線建立「顏色弧長（dE00，CIEDE2000 色差單位）↔ 色相角」對照，寫出 `agrt_colour_lut.json`。實驗腳本只讀那個 JSON，不匯入這支。

標示方式：沒有標記的句子是「程式碼字面上寫的」。「（推論）」是我從程式碼推出來的。「（本次實算）」是這次在開發機用 python 把模組載進記憶體算出的數字，沒有寫任何檔、沒有跑任何場次。行號是目前工作目錄的檔案。

---

## 1. `AGRT.py`（596 行）

### 1.0 檔案的組成

- 檔頭是 GPL v3 授權聲明與 2022 年的著作權行（`AGRT.py:1-15`）。
- 匯入：`warnings`、`random`、`os`（`AGRT.py:21-23`）、`numpy`（`AGRT.py:26`）、`scipy` 的 `stats` 與 `special`（`AGRT.py:28`）。
- 匯入 PsychoPy 的四樣東西：`logging`、`handleFileCollision`、`TrialHandler`、`StairHandler`（`AGRT.py:64-67`）。所以這個檔在沒有 PsychoPy 的環境不能直接 `import`（推論）；線上工具為此先放替身模組，見 1.6。
- `__all__` 列出六個對外名稱（`AGRT.py:68`）。`agrtPsiObject` 不在裡面，但實驗腳本是透過 `AGRTHandler` 的屬性 `_psi1`、`_psi2` 拿到它的（`AGRT.py:307`、`AGRT.py:312`）。

### 1.1 它假設的模型

一個 Psi 物件只管一個維度。答案 `r` 只有 0 或 1（`AGRT.py:95`）。模型的四個量：

- `x`：這一題的刺激水準（顏色是 dE00 弧長，聲音是 dB）。被註解掉的舊迴圈旁寫明它是「知覺分布的平均」（`AGRT.py:126`）。
- `α`（alpha）：判斷界線，超過就答另一類（`AGRT.py:124`）。
- `β`（beta）：知覺分布的標準差，越大表示越分不清（`AGRT.py:125`）。
- `δ`（delta）：亂答的比例（lapse，不看刺激隨便答）。

實際在用的那一行是 `AGRT.py:133`（「With lapse」，`AGRT.py:132`）：

```
P(r=0 | α, β, x)  =  δ/2  +  (1 − δ) · Φ( (α − x) / β )

P(r=1 | α, β, x)  =  1 − P(r=0 | α, β, x)
                  =  δ/2  +  (1 − δ) · [ 1 − Φ( (α − x) / β ) ]
```

- `Φ` 是標準常態的累積機率。程式寫的是 `stats.norm.cdf(self._alpha, loc=self._x, scale=self._beta)`（`AGRT.py:133`），等於 `Φ((α − x)/β)`（推論：依 scipy 對 `loc`、`scale` 的定義）。
- 結果：x 越大，答 1 的機率越高；曲線的下限是 `δ/2`、上限是 `1 − δ/2`（推論）。
- 第二式與實驗腳本裡留著的那行註解相同（`GRTv3_ada_EN.py:897`）。
- 沒有 lapse 的版本（`AGRT.py:131`）、2AFC / Yes-No 的版本（`AGRT.py:135-138`）都被註解掉，不會執行。

`δ` 不是直接給的。`AGRTHandler` 收的是「整體 lapse」，再換成單一維度的：

```
δ  =  1 − √(1 − lapse)                                   AGRT.py:288
```

- 實驗腳本給 `lapse = 0.08`（`GRTv3_ada_EN.py:904`、`GRTv3_ada_EN.py:994`），所以 `δ = 0.040834`（本次實算）。

### 1.2 本地補丁：`mvnun` 的替代品（`AGRT.py:29-63`）

- 起因寫在註解：`scipy.stats.mvn.mvnun` 在 SciPy 1.12 被移除（`AGRT.py:29`）。
- 做法：先試著匯入原本的 `mvnun`（`AGRT.py:30-31`）；匯入失敗才定義自己的兩個函式（`AGRT.py:32-63`）。
- `_mvn_cdf(point, mean, cov)`（`AGRT.py:36-49`）
  - 收：一個點（各座標可為 ±無限大）、平均向量、共變異矩陣。回傳：多變量常態在「各座標都 ≤ 該點」的機率（float）。
  - 步驟：任一座標是 −∞ 就回 0.0（`AGRT.py:39-40`）；只留有限的座標（`AGRT.py:41`），全都不是有限值就回 1.0（`AGRT.py:42-43`）；取出對應的平均與共變異（`AGRT.py:44-46`）；只剩一維就用單變量常態（`AGRT.py:47-48`），否則用 `multivariate_normal(...).cdf`（`AGRT.py:49`）。
- `mvnun(lower, upper, means, covar, maxpts=None, abseps=1e-6, releps=1e-6)`（`AGRT.py:51-63`）
  - 收：矩形的下界與上界。回傳：`(機率, 0)`，第二個 0 是為了讓舊的 `mvnun(...)[0]` 寫法照常可用（`AGRT.py:54`、`AGRT.py:63`）。
  - 步驟：對矩形的每個角（每個座標取上界或下界，`AGRT.py:60-61`）算 `_mvn_cdf`，依取了幾個下界決定加或減（`AGRT.py:62`），最後夾在 0 到 1 之間（`AGRT.py:63`）。`maxpts`、`abseps`、`releps` 收了但沒有用（推論）。
- 誰用到：只有 `GRTSubjectModel`（`AGRT.py:582-585`），實驗不呼叫它（見 1.5）。所以這段補丁不影響實驗的校準計算，只是讓檔案在新版 SciPy 下能匯入（推論）。
- 補丁以外有沒有別的改動：repo 裡沒有原版可以比對（`Adaptive-GRT/` 是空資料夾，本次查看），所以無法確認；`ARCHITECTURE.md:80` 寫的是「只打過一個 scipy 相容補丁」。

### 1.3 `class agrtPsiObject`（`AGRT.py:75`）

一個維度的 Psi。docstring 註明方法出處與「改成 Adaptive GRT 的測量模型」（`AGRT.py:77-78`）。

#### `__init__(self, x, alpha, beta, xPrecision, aPrecision, bPrecision, delta=0, stepType='lin', prior=None)`（`AGRT.py:81`）

- 收到的東西
  - `x`、`alpha`、`beta`：各是兩個數 `[最小, 最大]`。
  - `xPrecision`、`aPrecision`、`bPrecision`：各格點的「點數」（直接當 `np.linspace` 的個數用，`AGRT.py:86`、`AGRT.py:91-92`）。舊寫法把它當「步長」的兩行已註解掉（`AGRT.py:93-94`）。
  - `delta`：上面的 `δ`；`stepType`：`'lin'` 或 `'log'`；`prior`：先驗（看資料之前對 α、β 各組合的相信程度），可不給。
- 依序做的事
  1. 把六個之後才會算的屬性先設成 `None`（其中一個名稱寫了兩次，`AGRT.py:82`）。
  2. 刺激格點 `self.x`：`'lin'` 用等距（`AGRT.py:85-86`），`'log'` 用對數等距（`AGRT.py:87-88`），其他字串丟 `RuntimeError`（`AGRT.py:89-90`）。
  3. `self.alpha`、`self.beta`：等距格點（`AGRT.py:91-92`）。
  4. `self.r = [0, 1]`（`AGRT.py:95`）、`self.delta`（`AGRT.py:96`）。
  5. 四個「攤成四維」的版本 `_r`、`_alpha`、`_beta`、`_x`，軸的順序固定是 `[r, α, β, x]`（`AGRT.py:99-103`）。之後所有表都照這個順序。
  6. 先驗 `self._probLambda`，形狀 `(1, α點數, β點數, 1)`：
     - 沒給先驗，或給的形狀不對 → 每格都是 `1 / (α點數 × β點數)` 的均勻表（`AGRT.py:106`、`AGRT.py:109-110`）；形狀不對時多發一個警告（`AGRT.py:107-108`）。
     - 形狀剛好對 → 直接用（`AGRT.py:112-113`）。
     - `AGRT.py:114-115` 的 `reshape` 分支到不了：能走到 `AGRT.py:111` 的 `else` 表示形狀已經相等（推論）。
  7. 概似表 `self._probResponseGivenLambdaX`：對每個 `(r, α, β, x)` 存 1.1 的機率，形狀 `(2, α點數, β點數, x點數)`（`AGRT.py:133`）。建好之後不再改（推論：其他方法只讀它）。
- 用實驗腳本的設定建出來的樣子（本次實算；設定見 1.4）

| | 顏色（`_psi1`） | 聲音（`_psi2`） |
|---|---|---|
| `x` 格點 | −24.134 … +24.134 dE00，100 點，間距 0.4876 | −18 … +18 dB，100 點，間距 0.3636 |
| `alpha` 格點 | 同 `x` 的範圍與點數 | 同 `x` 的範圍與點數 |
| `beta` 格點 | 0.1044 … 10.4447，100 點 | 0.0779 … 7.7900，100 點 |
| 先驗每格 | 1/10000 | 1/10000 |
| 概似表形狀 | (2, 100, 100, 100) | (2, 100, 100, 100) |
| 第一題提出的格點 | 索引 50（從 0 數），x = +0.2438 | 索引 50（從 0 數），x = +0.1818 |

  - 100 是偶數，所以格點裡沒有 0（推論；線上產生器也檢查這一點，`online/make_grt_calib_stimuli.py:439-440`）。

#### `update(self, response=None)`（`AGRT.py:140`）

收：`response` 是 0、1 或 `None`。不回傳值，只改屬性。每呼叫一次做五步：

```
0. 有答案才做：    P(α,β)  ←  P(α,β | x = 上次提出的那格, r = 這次的答案)      AGRT.py:141-142
1. P(r | x)        =  ∑α ∑β  P(r | α,β,x) · P(α,β)                            AGRT.py:145
2. P(α,β | x, r)   =  P(α,β) · P(r | α,β,x)  ÷  P(r | x)                      AGRT.py:148
3. H(x, r)         =  − ∑α ∑β  P(α,β | x,r) · log10 P(α,β | x,r)              AGRT.py:151
4. E[H(x)]         =  ∑r  H(x, r) · P(r | x)                                  AGRT.py:154
5. 下一題的 x       =  讓 E[H(x)] 最小的那一格                                 AGRT.py:157-158
```

- 第 0 步：後驗（看了答案之後的相信程度）不是重新算，而是從上一輪第 2 步已經算好的大表 `_probLambdaGivenXResponse` 裡，取出「答案 = `response`、刺激 = `nextIntensityIndex`」那一片，變成新的 `_probLambda`（`AGRT.py:142`）。所以它一定假設「實際呈現的就是上次提出的那一格」（推論）。`response=None` 只在剛建立時用（`AGRT.py:141` 的註解）。
- 第 1 步的結果 `_probResponseGivenX`：每個 x、每種答案出現的機率，形狀 `(2, 1, 1, x點數)`（`AGRT.py:145`）。
- 第 2 步的結果 `_probLambdaGivenXResponse`：「如果下一題出 x、答案是 r，後驗會變成什麼」，對所有 x 和 r 預先算好，形狀同概似表（`AGRT.py:148`）。
- 第 3 步：熵（機率表有多分散；越小越確定）。用的是以 10 為底的對數；機率為 0 的格子記 0，不取對數（`AGRT.py:151` 的 `out=`、`where=`）。
- 第 4 步：把兩種答案的熵依出現機率加權平均，得到每個 x 的「預期熵」`_expectedEntropyX`，形狀 `(1, 1, 1, x點數)`（`AGRT.py:154`）。
- 第 5 步：`nextIntensityIndex` 是預期熵最小那格的索引（`AGRT.py:157`），`nextIntensity` 是該格的 x 值（`AGRT.py:158`）。有並列最小時 `np.argmin` 取哪一格由 numpy 決定；測試檔記了這件事在不同機器上可能不同（`tests/test_grt_calib_psi.py:18-23`）。
- 整個物件沒有用到亂數（推論；`tests/test_grt_calib_psi.py:18` 也這樣寫）。

#### `estimateLambda(self)`（`AGRT.py:160`）

- 不收參數。回傳 `(α 的估計, β 的估計)` 兩個數。
- 算法是後驗的加權平均，不是取機率最高的那一格（`AGRT.py:161`）：

```
E[α]  =  ∑α ∑β  α · P(α,β)          E[β]  =  ∑α ∑β  β · P(α,β)          AGRT.py:161
```

#### `estimateThreshold(self, thresh, lam)`（`AGRT.py:163`）

- 收：`thresh`（一個機率）、`lam`（`(α, β)`，給 `None` 就現算，`AGRT.py:164-167`）。`lam` 沒有預設值，一定要傳。
- 回傳兩個刺激水準 `(第一個, 第二個)`（`AGRT.py:170-171`）：

```
第一個  =  α − β · √2 · erfinv( (2·√thresh − δ) ÷ (1 − δ) − 1 )               AGRT.py:170
第二個  =  α − β · √2 · erfinv( (2·(1 − √thresh) − δ) ÷ (1 − δ) − 1 )         AGRT.py:171
```

- 白話（推論：把 1.1 的式子反解）：第一個是「答 0 的機率剛好等於 `√thresh`」的 x；第二個是「答 1 的機率剛好等於 `√thresh`」的 x。`√thresh > 0.5` 時，第一個在 α 的下方、第二個在上方，兩者以 α 為中心對稱。
- 注意函式內部自己又對 `thresh` 開了一次根號（`AGRT.py:170`）。呼叫端的影響見 1.4 的 `estimateGRTintensities`。
- 沒有 lapse 的版本與 2AFC 版本是註解（`AGRT.py:173-180`）。

#### `savePosterior(self)`（`AGRT.py:182`）

- 只回傳 `_probLambda`（`AGRT.py:184`），不寫檔。寫檔那行已註解掉，改由 `AGRTHandler` 寫（`AGRT.py:183`）。

### 1.4 `class AGRTHandler(StairHandler)`（`AGRT.py:194`）

把兩個 `agrtPsiObject` 包在一起：`_psi1` 是第一維，`_psi2` 是第二維（`AGRT.py:307`、`AGRT.py:312`）。兩個物件各算各的，彼此不交換任何資訊（推論：沒有任何一行同時讀兩者的機率表）。

#### `__init__(self, nTrials, dim1range, dim2range, dim1steps=100, dim2steps=100, lapse=0, prior=None, fromFile=False, extraInfo=None, name='')`（`AGRT.py:199-208`）

- 收到的東西
  - `nTrials`：題數；`dim1range`、`dim2range`：各維的 `[最小, 最大]`；`dim1steps`、`dim2steps`：格點數。
  - `lapse`：整體亂答比例；`prior`：兩個先驗的序列，或一個 `.npy` 檔的路徑（配 `fromFile=True`）。
- 依序做的事
  1. 呼叫父類別的建構式，`startVal=None`（`AGRT.py:268-272`）。
  2. `self.finished = None`（`AGRT.py:274`）。
  3. 先驗：`fromFile` 為真就 `np.load`，讀不到就記警告並改用均勻（`AGRT.py:277-283`）；沒有先驗就設成 `[None, None]`（`AGRT.py:284-285`）。
  4. 算單維的 `δ`：`marginalLapse = 1 − √(1 − lapse)`（`AGRT.py:288`）。
  5. 算兩個維度的 β 範圍（`AGRT.py:295`、`AGRT.py:298`、`AGRT.py:300`、`AGRT.py:303`）：

     ```
     βmax  =  ( 範圍的中點 − 範圍的最小值 )  ÷  ( √2 · erfinv( (2·(0.99 − δ/2) − δ) ÷ (1 − δ) − 1 ) )
     βmin  =  βmax ÷ 格點數
     ```

     - 註解的說法：βmax 是「界線在範圍中點、刺激在範圍最小值時，作答機率剛好比飽和值少 0.01」的那個標準差（`AGRT.py:291`）；βmin 是 βmax 除以格點數（`AGRT.py:292`）。
     - `lapse = 0.08` 時分母是 2.3107（本次實算；`agrt_setup.py:225-226` 也記了同一個數）。
  6. 建兩個 Psi 物件。每個物件的 `x` 範圍與 `alpha` 範圍都傳同一個 `dimNrange`，三種格點數都傳同一個 `dimNsteps`，`stepType='lin'`，`delta=marginalLapse`（`AGRT.py:307-310`、`AGRT.py:312-315`）。所以 `dim2steps` 一個數同時決定刺激、α、β 三個格點的粗細。
  7. 各呼叫一次 `update(None)`，算出第一題要提的水準（`AGRT.py:311`、`AGRT.py:316`）。
- docstring 描述的參數（`intensRange`、`alphaRange`、`expectedMin`…）不是這個函式實際的參數（`AGRT.py:209-266`；`AGRT.py:209` 自己標了「UPDATE DOC STRING」）。

#### `addResponse(self, result, intensity=None)`（`AGRT.py:318`）

- 收：`result` 是兩個答案 `(r1, r2)`。不回傳。
- 步驟：把 `result` 加進 `self.data`（`AGRT.py:333`）；有掛實驗物件就寫一欄 `<name>.response`（`AGRT.py:334-336`）；若給了 `intensity`，換掉最後一筆水準後直接丟 `RuntimeWarning`，不會更新（`AGRT.py:339-344`）；否則兩個 Psi 各 `update` 一次（`AGRT.py:346-347`）。
- 兩支實驗腳本沒有呼叫它（本次 grep `addResponse`，在 `GRTv3_ada_EN.py`、`GRTv3_nocue_EN.py`、`online/*.py`、`tests/*.py` 都沒有結果）。

#### `__next__(self)` / `next`（`AGRT.py:349`、`AGRT.py:361`）

- 先 `_checkFinished()`（`AGRT.py:352`）。沒結束：`thisTrialN` 加 1、把兩個提出的水準記進 `self.intensities`、回傳 `(水準1, 水準2)`（`AGRT.py:353-357`）。結束了：呼叫父類別的 `_terminate()`（`AGRT.py:358-359`）。
- 實驗腳本沒有用迭代的方式取水準，而是直接讀 `agrt._psi1.nextIntensity` / `agrt._psi2.nextIntensity`（`GRTv3_ada_EN.py:1204`、`GRTv3_ada_EN.py:1212`）。

#### `_checkFinished(self)`（`AGRT.py:363`）

- `self.intensities` 的長度到了 `nTrials` 就把 `finished` 設成 `True`，否則 `False`（`AGRT.py:367-370`）。

#### `estimateLambda(self)`（`AGRT.py:372`）

- 回傳 `((α1, β1), (α2, β2))`，就是兩個 Psi 各自的 `estimateLambda()`（`AGRT.py:375`）。

#### `estimateGRTintensities(self, overallAccuracy, lambdas=None)`（`AGRT.py:377`）

- 收：`overallAccuracy`（整體正確率的目標）、`lambdas`（可傳入已算好的 `estimateLambda()` 結果，省得重算）。
- 回傳：`((低1, 高1), (低2, 高2))`，各維度主實驗要用的兩個水準（`AGRT.py:378-380`、`AGRT.py:406`）。
- 步驟
  1. `lambdas` 是 `None` → 當成 `(None, None)`（`AGRT.py:388-389`）。
  2. 有給的話檢查形狀：長度不是 2 → 警告並改成 `(None, None)`（`AGRT.py:392-395`）；裡面某一對長度不是 2 → 警告並想把那一對設成 `None`（`AGRT.py:397-401`）；過程中出現 `TypeError` → 警告並改成 `(None, None)`（`AGRT.py:402-405`）。
  3. 對每個維度呼叫 `estimateThreshold(√overallAccuracy, 該維的 λ)`（`AGRT.py:406`）。
- 兩層根號合起來（推論，數字為本次實算）：這裡先開一次（`AGRT.py:406`），`estimateThreshold` 裡又開一次（`AGRT.py:170`），所以每個維度實際對應的機率是

```
overallAccuracy^(1/4)        0.64 → 0.8944 ；兩維相乘 0.8944² = 0.80
```

  - 實驗腳本傳的是 `OVERALL_ACC = 0.64`（`GRTv3_ada_EN.py:903`、`GRTv3_ada_EN.py:2551`）。
  - 這一點 `review/voicing×顏色互動_資料怎麼量到.md:743` 已經記錄過。

#### `savePosterior(self, fileName, fileCollisionMethod='rename')`（`AGRT.py:408`）

- 收：檔名。不回傳。
- 步驟：檔名已存在就交給 PsychoPy 的 `handleFileCollision` 換名字（`AGRT.py:417-421`）；用 `np.save` 存 `(第一維的後驗, 第二維的後驗)`（`AGRT.py:422`）；寫檔出錯只發警告、不中斷（`AGRT.py:423-425`）。
- 寫到磁碟的東西：一個 numpy 檔。實驗腳本給的檔名是 `filename + '_posterior'`（`GRTv3_ada_EN.py:2559`）；`np.save` 會自動補上 `.npy`（推論：numpy 的行為）。線上轉檔程式存的同型陣列在測試裡是 `(2, 1, 100, 100, 1)`（`tests/test_grt_calib_browser.py:183`）。

### 1.5 檔尾的執行函式（實驗沒有用，各一行）

- `RunAdaptiveBlock(...)`（`AGRT.py:432`）：自己建 `AGRTHandler`、用迴圈跑完適應式區段、回傳 `estimateGRTintensities` 的結果（`AGRT.py:447-460`）。
- `class GRTHandler(TrialHandler)`（`AGRT.py:467`）：四種刺激 `(0,0)`…`(1,1)` 的隨機題序（`AGRT.py:482-484`）。
- `RunGRTBlock(...)`（`AGRT.py:491`）：用 `GRTHandler` 跑主實驗區段（`AGRT.py:501-510`）。
- `RunAdaptiveGRTExperiment(...)`（`AGRT.py:517`）：先跑適應式區段，再把得到的水準交給主實驗區段（`AGRT.py:526-532`）。
- `GRTSubjectModel(...)`（`AGRT.py:539`）：模擬受試者，用 `mvnun` 算四種答案的機率後抽一個（`AGRT.py:578-586`）；有給 `logfile` 就寫一行（`AGRT.py:589-593`）。

這五個名稱在 `GRTv3_ada_EN.py`、`GRTv3_nocue_EN.py`、`online/*.py`、`tests/*.py` 裡都沒有被呼叫（本次 grep）。

### 1.6 誰呼叫 `AGRT.py`

| 呼叫的地方 | 做什麼 |
|---|---|
| `GRTv3_ada_EN.py:901` | `from AGRT import AGRTHandler` |
| `GRTv3_ada_EN.py:994-997` | 建立：`nTrials=N_ADAPT_COL + N_ADAPT_SND`、`lapse=LAPSE`、`dim1range=[-_ARC_LIM, _ARC_LIM]`、`dim2range=[-SNR_LIM, SNR_LIM]`、兩個 `steps` 都是 100 |
| `GRTv3_ada_EN.py:1204`、`GRTv3_ada_EN.py:1212` | 讀 `_psi1.nextIntensity`（顏色校準題）/ `_psi2.nextIntensity`（聲音校準題） |
| `GRTv3_ada_EN.py:2533`、`GRTv3_ada_EN.py:2536` | 答完直接呼叫 `_psi1.update(答案)` / `_psi2.update(答案)`；一題只更新一個維度 |
| `GRTv3_ada_EN.py:2550-2551` | 校準最後一題：`estimateLambda()`、`estimateGRTintensities(OVERALL_ACC, _lams)` |
| `GRTv3_ada_EN.py:2559` | `savePosterior(filename + '_posterior')` |
| `GRTv3_nocue_EN.py:880`、`GRTv3_nocue_EN.py:973`、`GRTv3_nocue_EN.py:1183`、`GRTv3_nocue_EN.py:1191`、`GRTv3_nocue_EN.py:2177`、`GRTv3_nocue_EN.py:2180`、`GRTv3_nocue_EN.py:2194-2195`、`GRTv3_nocue_EN.py:2203` | 無提示版，同樣的用法 |
| `online/make_grt_calib_stimuli.py:205-237` | `load_agrt()`：沒有 PsychoPy 時，先把那四個匯入要用到的 PsychoPy 模組換成替身，再 `import AGRT`（不改 `AGRT.py`） |
| `online/make_grt_calib_stimuli.py:255-257` | `lab_namespace(psi=True)`：照實驗室腳本那幾行建出同一個 `AGRTHandler` |
| `online/make_grt_calib_stimuli.py:436-437` | 產生器取 `agrt._psi1`、`agrt._psi2` 的格點來排聲音檔 |
| `online/pavlovia_to_grt_calib_csv.py:111-156` | `replay()`：把線上一整場的刺激與答案逐題餵給 `_psi1` / `_psi2`，比對頁面的提案與估計，最後取兩個後驗 |
| `tests/test_grt_calib_psi.py:120-122`、`tests/test_grt_calib_psi.py:152-153` | 拿 `_psi1`、`_psi2` 與瀏覽器端的 Psi 逐題比對；用 `estimateThreshold` 比最後的水準 |

- 實驗腳本只用到 `AGRTHandler` 的建構、兩個 `_psi` 的 `nextIntensity` 與 `update`、`estimateLambda`、`estimateGRTintensities`、`savePosterior`。`addResponse`、`__next__`、`intensities`、`finished` 都沒用到，所以傳進去的 `nTrials` 對實驗沒有作用（推論）。
- `SFT_WM_nochange_EN.py` 沒有用 `AGRT.py`（本次 grep）。

---

## 2. `snr_audio.py`（398 行）

用途：把語音混進噪音，SNR 精確到任意實數 dB。只需要 `wave`、`pathlib`、`numpy`（`snr_audio.py:24-27`）。

### 2.1 模組層級的常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `SPEECH_FILES` | `{'bi': 'stimuli/kutlu_mcmurray_2024/cv/beachpeach1_cv.wav'}` | 可用的語音檔，鍵是 token 名稱 | `snr_audio.py:33-37` |
| `TARGET_RMS` | 0.05 | 語音「有聲段」對齊到的 RMS（均方根，聲音大小的量） | `snr_audio.py:42` |
| `ONSET_LEAD_MS` | 10.0 ms | 每個語音的聲學起點都移到這個位置 | `snr_audio.py:46` |
| `ONSET_THRESH_DB` | −40.0 dB | 判定起點的門檻（相對於該檔最大值） | `snr_audio.py:51` |
| `OUTPUT_RMS` | 0.05 | 混好之後整段的 RMS | `snr_audio.py:52` |
| `NOISE_LEAD_MS` | 200.0 ms | 噪音比語音早開始多久 | `snr_audio.py:58` |
| `NOISE_TAIL_MS` | 200.0 ms | 語音結束後噪音再持續多久 | `snr_audio.py:59` |
| `LTAS_NFFT` | 1024 點 | 估長時平均頻譜的窗長 | `snr_audio.py:60` |
| `PEAK_LIMIT` | 0.95 | 寫檔時允許的最大峰值 | `snr_audio.py:61` |
| `_SPEECH_CACHE` | 起始 `None` | 載入並對齊好的語音（快取） | `snr_audio.py:113` |
| `_LTAS_CACHE` | 起始 `None` | 算好的頻譜（快取） | `snr_audio.py:207` |

- 語音檔實際是 44100 Hz、16-bit、單聲道、12983 點（294 ms）（本次用 `wave` 讀檔頭）。

### 2.2 基本工具

- `_rms(x)`（`snr_audio.py:76-77`）：收一段波形，回傳 RMS（float）。
- `_read_wav(path)`（`snr_audio.py:80-89`）
  - 收：wav 路徑。回傳：`(取樣率, 波形)`，波形是 −1 到 1 之間的 float64。
  - 步驟：不是 16-bit 就丟 `ValueError`（`snr_audio.py:82-84`）；不是單聲道也丟（`snr_audio.py:85-86`）；讀出整數樣本後除以 32768（`snr_audio.py:88-89`）。
- `write_wav(path, sr, y)`（`snr_audio.py:92-106`）
  - 收：路徑、取樣率、波形。回傳：縮放量 `scale`（沒壓就是 1.0，`snr_audio.py:96`）。
  - 步驟：峰值超過 `PEAK_LIMIT` 就整段等比例縮小（`snr_audio.py:97-99`）；需要時建立上層資料夾（`snr_audio.py:100`）；寫成單聲道 16-bit，樣本乘 32767 後取整（`snr_audio.py:101-105`）。
  - 寫到磁碟：一個 wav 檔。

### 2.3 語音：載入、對齊

- `_acoustic_onset(x, sr)`（`snr_audio.py:116-124`）
  - 收：波形、取樣率。回傳：聲學起點的樣本索引（int）。
  - 步驟：用 5 ms 的窗、每 1 ms 移一次（`snr_audio.py:118-119`），算每個窗的能量（dB，`snr_audio.py:120-121`）；沒有任何窗就回 0（`snr_audio.py:122-123`）；回傳第一個能量高於「最大窗能量 + `ONSET_THRESH_DB`」的窗的位置（`snr_audio.py:124`）。
- `_voiced_rms(x, sr, thr=0.5)`（`snr_audio.py:127-147`）
  - 收：波形、取樣率、門檻。回傳：只算「有聲（有週期性）」那些窗的 RMS。
  - 步驟：25 ms 的窗、每 5 ms 移一次（`snr_audio.py:133-134`）；每個窗先減掉平均（`snr_audio.py:137`），太小聲（RMS < 1e-4）就跳過（`snr_audio.py:138-139`）；算自相關並除以零延遲的值（`snr_audio.py:140-141`）；在相當於 70–300 Hz 的延遲範圍內，最大值超過 `thr` 就算有聲（`snr_audio.py:142-144`）；一個有聲窗都沒有就丟 `ValueError`（`snr_audio.py:145-146`）；回傳所有有聲窗接起來的 RMS（`snr_audio.py:147`）。
- `_load_speech()`（`snr_audio.py:150-196`）
  - 不收參數。回傳：`(取樣率, {token 名稱: 波形})`；第二次以後直接回快取（`snr_audio.py:161-163`）。
  - 步驟
    1. 以這個檔所在的資料夾為基準（`snr_audio.py:165`），逐一讀 `SPEECH_FILES`：檔案不在丟 `FileNotFoundError`（`snr_audio.py:169-170`），取樣率不一致丟 `ValueError`（`snr_audio.py:174-175`）。
    2. 對齊起點：算 `lead`（10 ms 對應的樣本數，`snr_audio.py:179`）；起點比 `lead` 晚就切掉前面多的（`snr_audio.py:183-184`），比 `lead` 早就在前面補零（`snr_audio.py:185-186`）。
    3. 補到同樣長（`snr_audio.py:190`、`snr_audio.py:193`）。
    4. 乘上 `TARGET_RMS ÷ 有聲段 RMS`（`snr_audio.py:194`）。
    5. 存進 `_SPEECH_CACHE` 並回傳（`snr_audio.py:195-196`）。
  - 目前只有一個 token，對齊後是 9200 點（208.6 ms）（本次實算）。
- `speech_names()`（`snr_audio.py:199-200`）：回傳 token 名稱的 tuple，目前是 `('bi',)`。

### 2.4 噪音

- `_ltas()`（`snr_audio.py:210-231`）
  - 回傳：`(取樣率, 平均振幅頻譜, 對應的頻率)`；有快取（`snr_audio.py:216-218`）。LTAS 是「長時平均頻譜」：語音在各頻率平均有多少能量。
  - 步驟：Hann 窗、每次移半個窗（`snr_audio.py:221-222`）；對所有 token 的每個窗取頻譜的絕對值並累加（`snr_audio.py:224-227`）；一個窗都湊不出來丟 `ValueError`（`snr_audio.py:228-229`）；除以窗數得到平均（`snr_audio.py:230`）。
  - 頻譜有 513 個頻率點，0 到 22050 Hz（本次實算）。
- `speech_shaped_noise(n_samples, rng=None)`（`snr_audio.py:234-249`）
  - 收：要幾個樣本、亂數產生器（不給就新建一個，`snr_audio.py:240`）。回傳：RMS 為 1 的噪音，頻譜形狀跟語音的 LTAS 一樣。
  - 步驟：抽常態白噪音（`snr_audio.py:243`）→ 轉到頻率域（`snr_audio.py:244`）→ 把 LTAS 內插到這段長度的頻率點（`snr_audio.py:245-246`）→ 相乘後轉回時間域（`snr_audio.py:247`）→ 除以自己的 RMS（`snr_audio.py:249`）。

### 2.5 混音

- `mix_components(name, snr_db, rng=None)`（`snr_audio.py:282-308`）
  - 收：token 名稱、SNR（dB）、亂數產生器。回傳：`(取樣率, 語音成分, 噪音成分, lead 樣本數)`；兩個成分相加就是要播的聲音（`snr_audio.py:285-286`）。
  - 步驟
    1. 取語音；名稱不存在丟 `KeyError`（`snr_audio.py:289-291`）。
    2. 總長 = 前導噪音 + 語音 + 尾端噪音（`snr_audio.py:295-297`）。
    3. 產生整段噪音（`snr_audio.py:299`）。
    4. 只看「和語音重疊的那一段」來定噪音大小（`snr_audio.py:300-302`）：

       ```
       噪音 ← 噪音 · ( RMS(語音) ÷ 10^(snr_db/20) ) ÷ RMS(噪音與語音重疊的那一段)        snr_audio.py:302
       ```

    5. 語音放進全零陣列的中段（`snr_audio.py:304-305`）。
    6. 整段再乘一個增益，讓「語音 + 噪音」的 RMS 等於 `OUTPUT_RMS`（`snr_audio.py:307`）；兩個成分乘同一個增益，所以 SNR 不變（推論）。
  - 用 `bi` 混出來是 26840 點（608.6 ms），`lead` = 8820 點（本次實算）。
- `mix_at_snr(name, snr_db, rng=None)`（`snr_audio.py:311-317`）：回傳 `(取樣率, 語音成分 + 噪音成分)`。
- `realised_snr(name, snr_db, rng=None)`（`snr_audio.py:320-325`）：重混一次，在語音那一段量兩個成分的 RMS，回傳實際的 SNR（dB）。
- `new_seed()`（`snr_audio.py:328-330`）：回傳一個新的整數種子，取自 `np.random.SeedSequence().entropy`；是 128 位元的整數（本次實算）。
- `mix_at_snr_logged(name, snr_db, seed=None)`（`snr_audio.py:333-354`）：沒給種子就抽一個（`snr_audio.py:350-352`），用它建亂數產生器去混（`snr_audio.py:353`），回傳 `(取樣率, 波形, 種子)`（`snr_audio.py:354`）。
- `render_at_snr(name, snr_db, path, seed=None)`（`snr_audio.py:357-365`）：混音後 `write_wav`，回傳種子。寫到磁碟：一個 wav。

### 2.6 自我檢查

- `validate()`（`snr_audio.py:372-429`）：只印報告，不寫檔。依序印：各 token 的長度與 RMS（`snr_audio.py:380-386`）、十個 SNR 的要求值對實際值（`snr_audio.py:390-397`）、0.001 dB 的差能不能分辨（`snr_audio.py:400-403`）、兩次呼叫的噪音是否不同（`snr_audio.py:406-409`）、四個 SNR 的峰值（`snr_audio.py:412-415`）、四個頻帶的語音與噪音頻譜（`snr_audio.py:418-428`）。
- 直接執行這個檔就跑 `validate()`（`snr_audio.py:432-433`）。

### 2.7 誰呼叫 `snr_audio.py`

| 呼叫的地方 | 用了什麼 |
|---|---|
| `snr_runtime.py:54`、`snr_runtime.py:80`、`snr_runtime.py:95-96`、`snr_runtime.py:119`、`snr_runtime.py:126-128`、`snr_runtime.py:138`、`snr_runtime.py:233` | `speech_names`、`_load_speech`、`speech_shaped_noise`、`new_seed`、`mix_components`、`NOISE_TAIL_MS`、`write_wav`、`mix_at_snr` |
| `GRTv3_ada_EN.py:934-942` | `_mask_ref_rms`：用 `mix_components` 在 0 dB、16 個種子下量噪音的參考 RMS |
| `GRTv3_ada_EN.py:950-957` | `make_mask_noise`：`new_seed`、`speech_shaped_noise`、`write_wav` 做每題的遮蔽噪音 |
| `GRTv3_ada_EN.py:1280` | `new_seed()` 當視覺遮蔽的種子 |
| `GRTv3_nocue_EN.py:913-921`、`GRTv3_nocue_EN.py:929-936`、`GRTv3_nocue_EN.py:1259` | 無提示版，同樣三處 |
| `online/make_grt_calib_stimuli.py:252-254`、`online/make_grt_calib_stimuli.py:276-279`、`online/make_grt_calib_stimuli.py:548-550` | 讓實驗室的遮蔽函式在產生器裡照跑（種子固定）；查 token 的檔名 |
| `sft_noise.py:30`、`sft_noise.py:52-53`、`sft_noise.py:86`、`sft_noise.py:98`、`sft_noise.py:101`、`sft_noise.py:118` | `_read_wav`、`ONSET_THRESH_DB`、`_rms`、`OUTPUT_RMS`、`write_wav`（SFT 的噪音混合借用這些） |
| `audio_pick.py:321-324` | `_read_wav`、`OUTPUT_RMS`、`write_wav`（音量校正用的噪音） |
| `check_wav_levels.py:17`、`check_wav_levels.py:29-33` | `_read_wav`、`_acoustic_onset`、`_voiced_rms` |
| `analyze/consonant_acoustics.py:29`、`analyze/stimuli_voice_check.py:25`、`analyze/acoustic_scale_compute.py:37` | 分析程式借用讀檔、起點、RMS |
| `tests/test_audio_pick.py:85-95`、`tests/test_grt_calib_plan.py:142-150` | 測試：位準、由種子重建後寫檔比對 |

- `mix_at_snr_logged`、`render_at_snr`、`realised_snr` 在上述呼叫者裡沒有人用，只有檔內的 `validate` 用到 `realised_snr`（本次 grep；`snr_audio.py:391`、`snr_audio.py:400-401`）。

---

## 3. `snr_runtime.py`（278 行）

用途：實驗進行中「要一個就混一個」，並把做過的全部記下來。匯入 `os`、`time`、`numpy`、`snr_audio`（`snr_runtime.py:49-54`）。檔內另有自己的 `_rms`（`snr_runtime.py:57-58`）。

### 3.1 `class SNRStimulus`（`snr_runtime.py:61`）

#### `__init__(self, outdir, token='bi', keep_wavs=True, keep_last=32)`（`snr_runtime.py:79`）

- 收：輸出資料夾、token 名稱、要不要把 wav 全留著、不留時磁碟上保留最近幾個。
- 步驟：token 不在 `snr_audio.speech_names()` 裡就丟 `KeyError`（`snr_runtime.py:80-82`）；記下四個設定（`snr_runtime.py:83-86`）；建立資料夾（`snr_runtime.py:87`）；把語音與 LTAS 先算好，免得第一題特別慢（`snr_runtime.py:94-96`）。
- 設定的屬性

| 屬性 | 起始值 | 意思 | 行 |
|---|---|---|---|
| `outdir`、`token`、`keep_wavs`、`keep_last` | 傳入值 | 設定 | `snr_runtime.py:83-86` |
| `n_made` | 0 | 已經做了幾個，也是檔名的流水號 | `snr_runtime.py:89` |
| `_log` | `[]` | 還沒被取走的紀錄 | `snr_runtime.py:90` |
| `_written` | `[]` | 還留在磁碟上的檔案路徑 | `snr_runtime.py:91` |
| `_t_total` | 0.0 | 累計花的秒數 | `snr_runtime.py:92` |

#### `make(self, snr_db, tag=None, seed=None)`（`snr_runtime.py:102`）

- 收：SNR（dB，任意實數）、標籤（這個聲音在這一題的角色，只進紀錄）、種子（要重建舊刺激才給）。回傳：wav 的路徑（字串）。
- 步驟
  1. 開始計時；沒給種子就向 `snr_audio.new_seed()` 要一個（`snr_runtime.py:116-120`）。
  2. 用 `snr_audio.mix_components` 混，拿到分開的語音與噪音成分（`snr_runtime.py:126-127`）。
  3. 在語音那一段量這個檔實際的 SNR（`snr_runtime.py:128-130`）。
  4. `n_made` 加 1，組檔名（`snr_runtime.py:132-135`）：

     ```
     <5 位數流水號>_<tag，沒給就是 na>_<SNR，帶正負號、兩位小數>dB.wav        snr_runtime.py:133
     ```

  5. `snr_audio.write_wav` 寫檔，拿到縮放量（`snr_runtime.py:138`）。
  6. 停止計時並累加（`snr_runtime.py:140-141`）。
  7. 往 `_log` 加一筆紀錄（`snr_runtime.py:142-154`）。
  8. 路徑加進 `_written`；`keep_wavs` 是假就清舊檔（`snr_runtime.py:156-158`）；回傳路徑（`snr_runtime.py:159`）。
- 一筆紀錄的欄位（`snr_runtime.py:142-154`）

| 鍵 | 內容 |
|---|---|
| `n` | 流水號 |
| `tag` | 標籤；沒給時是流水號的字串（注意檔名裡沒給時寫的是 `na`，`snr_runtime.py:133`、`snr_runtime.py:144`） |
| `snr_db` | 要求的 SNR |
| `realised_db` | 量回來的 SNR |
| `seed` | 噪音種子 |
| `token` | 語音名稱 |
| `path` | wav 路徑 |
| `peak_scale` | 寫檔時的縮放量 |
| `ms` | 這一個花了幾毫秒 |
| `summary` | 一行摘要：`<token>|<SNR>dB|seed=<種子>|<檔名>`（`snr_runtime.py:153`） |

- 寫到磁碟：`outdir` 裡每呼叫一次多一個 wav。

#### 其他方法

- `make_many(self, snr_db_list, tags=None)`（`snr_runtime.py:161-189`）：收一串 SNR 與同樣長的標籤（長度不同丟 `ValueError`，`snr_runtime.py:187-188`），逐一呼叫 `make`，回傳路徑的 list，順序不變（`snr_runtime.py:189`）。這裡不能指定種子，每個都抽新的（推論：呼叫 `make` 時沒有傳 `seed`）。
- `drain_log(self)`（`snr_runtime.py:194-197`）：回傳目前累積的紀錄並清空。
- `stats(self)`（`snr_runtime.py:199-207`）：回傳 dict：`n_made`、`total_s`、`mean_ms`、`outdir`、`on_disk`。
- `_prune(self)`（`snr_runtime.py:213-224`）：`_written` 超過 `keep_last` 時，從最舊的開始刪；刪不掉就略過（`snr_runtime.py:219-224`）。
- `rebuild(seed, snr_db, token='bi')`（靜態方法，`snr_runtime.py:226-234`）：用紀錄裡的種子與 SNR 呼叫 `snr_audio.mix_at_snr`，回傳 `(取樣率, 波形)`；不寫檔。

### 3.2 自我檢查

- `validate(outdir=None, cleanup=True)`（`snr_runtime.py:241-301`）：在暫存資料夾建一個 `SNRStimulus`（`snr_runtime.py:244`、`snr_runtime.py:249`），依序檢查六個 SNR 的誤差（`snr_runtime.py:253-260`）、同一個 dB 兩次的噪音不同（`snr_runtime.py:263-269`）、同種子重建兩次完全相同（`snr_runtime.py:272-276`）、兩個 SNR 的音量一致（`snr_runtime.py:279-281`）、五個刺激的耗時（`snr_runtime.py:284-289`）、印一筆紀錄（`snr_runtime.py:292-295`）；最後刪掉暫存資料夾（`snr_runtime.py:300-301`）。
- 直接執行這個檔就跑它（`snr_runtime.py:304-305`）。

### 3.3 誰呼叫 `snr_runtime.py`

| 呼叫的地方 | 做什麼 |
|---|---|
| `GRTv3_ada_EN.py:905`、`GRTv3_ada_EN.py:921` | 匯入；`snd = SNRStimulus(outdir=filename + '_snr', token=SND_TOKEN)` |
| `GRTv3_ada_EN.py:1221-1222` | 每題 `make_many` 四個項目的聲音，標籤 `item0`…`item3` |
| `GRTv3_ada_EN.py:1850` | `make(..., tag='probe')`：探測的聲音 |
| `GRTv3_ada_EN.py:956` | 遮蔽噪音的 wav 也寫進 `snd.outdir` |
| `GRTv3_ada_EN.py:2518-2519` | 每題結束 `drain_log()`，把每筆的 `summary` 寫進資料欄 `snd_<tag>` |
| `GRTv3_nocue_EN.py:884`、`GRTv3_nocue_EN.py:900`、`GRTv3_nocue_EN.py:1200`、`GRTv3_nocue_EN.py:1828`、`GRTv3_nocue_EN.py:935`、`GRTv3_nocue_EN.py:2162-2163` | 無提示版，同樣的用法 |
| `GRTv3_EN.py:481`、`GRTv3_EN.py:490`、`GRTv3_EN.py:1026`、`GRTv3_EN.py:1476`、`GRTv3_EN.py:2055` | 固定水準版，同樣的用法 |
| `online/make_grt_calib_stimuli.py:427`、`online/make_grt_calib_stimuli.py:445`、`online/make_grt_calib_stimuli.py:447-451` | 產生器用同一個 `SNRStimulus` 預先混好線上要用的聲音（這裡有給 `seed`），再讀 `drain_log()` 的 `realised_db`、`peak_scale` |
| `online/pavlovia_to_grt_calib_csv.py:219` | 轉檔時照 `summary` 的格式組出同樣的字串 |
| `tests/test_grt_calib_plan.py:143-150` | `SNRStimulus.rebuild` 重建聲音，和線上的檔比對 |

- `stats()` 在三支 GRT 腳本裡都沒有被呼叫（本次 grep）。
- `SFT_WM_nochange_EN.py` 沒有用 `snr_runtime.py`（本次 grep）。

---

## 4. `mouse_measures.py`（334 行）

用途：把一題的滑鼠軌跡變成一組數字；另有兩個類別管「按住起始圈」與「拖到選項再點」。只需要 `math` 與 `numpy`（`mouse_measures.py:56-58`）。

### 4.1 輸入的約定（docstring，`mouse_measures.py:9-15`）

- `x`、`y`：視角度數（deg），y 向上為正，`(0, 0)` 是螢幕中心（也是起始鈕）。
- `t`：秒，從選項出現起算，不能倒退。
- 第一個樣本是選項出現時游標的位置，最後一個是點擊（或時限）時的位置。
- 游標在兩個樣本之間視為「停在前一個樣本的位置」；所以跟時間有關的量都先換到 10 ms 的格子上再算。

### 4.2 常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `INIT_DIST` | 0.30 deg | 離起點超過這個距離才算「開始動」 | `mouse_measures.py:60` |
| `PAUSE_WIN` | 0.10 s | 判斷停頓用的時間窗 | `mouse_measures.py:61` |
| `PAUSE_DIST` | 0.05 deg | 時間窗內淨移動少於這個就算停著 | `mouse_measures.py:62` |
| `FLIP_DIST` | 0.30 deg | 某一軸上的回頭要大於這個才算一次 | `mouse_measures.py:63` |
| `HEAD_DIST` | 2.0 deg | 離起點這麼遠時讀「一開始往哪走」 | `mouse_measures.py:64` |
| `GRID` | 0.01 s | 時間格子 | `mouse_measures.py:65` |
| `N_NORM` | 101 | 時間正規化的點數 | `mouse_measures.py:66` |
| `KEYS` | 22 個名稱 | `measures()` 固定會回傳的欄位 | `mouse_measures.py:68-69` |

- docstring 說這些門檻是「為這個實驗選的，不是標準」（`mouse_measures.py:48-49`）。

### 4.3 兩個小工具

- `_hold(t, v, grid)`（`mouse_measures.py:72-75`）：收樣本時間、樣本值、格子時間；回傳每個格子時間上「最近一個不晚於它的樣本」的值。
- `_flips(v, thr)`（`mouse_measures.py:78-90`）：收一個軸的位置序列與門檻，回傳回頭次數（int）。
  - 逐點走：還沒有方向時，離目前極值超過 `thr` 才定方向（`mouse_measures.py:83-85`）；順著方向走就更新極值（`mouse_measures.py:86-87`）；從極值退回超過 `thr` 就記一次回頭、方向反過來（`mouse_measures.py:88-89`）。

### 4.4 `measures(x, y, t, targets, chosen=None)`（`mouse_measures.py:93`）

- 收：三個等長的序列；`targets` 是 `{選項名稱: (x, y)}`（選項中心，deg）；`chosen` 是選到的選項名稱或 `None`。
- 回傳：一個 dict，鍵是 `KEYS` 再加每個選項一個 `closest_<名稱>`；算不出來的是 `None`（`mouse_measures.py:95-96`）。
- 依執行順序
  1. 全部先設 `None`，`mt_n` = 樣本數（`mouse_measures.py:95-97`）。
  2. 沒有樣本 → 直接回傳（`mouse_measures.py:98-99`）。
  3. 長度不一致或時間倒退 → `ValueError`（`mouse_measures.py:100-101`）。
  4. `rt` = 最後一個樣本的時間（`mouse_measures.py:103-104`）。
  5. `closest_<名稱>`：整條軌跡離每個選項中心最近的距離（`mouse_measures.py:105-106`）。
  6. `dist0` = 每個樣本離起點的距離；`moved` = 超過 `INIT_DIST` 的樣本（`mouse_measures.py:107-108`）。
  7. `path_len` = 各段長度的總和；`straight_len` = 起點到終點的直線距離（`mouse_measures.py:109-111`）。
  8. 從沒離開起點 → `pause_time=0`、`n_pauses=0`、`hesitation=rt`、兩個 flips = 0，然後回傳；其餘維持 `None`（`mouse_measures.py:112-114`）。
  9. `init_time` = 第一個離開起點的樣本的時間；`move_time` = `rt − init_time`（`mouse_measures.py:115-116`）。
  10. `mt_hz` = 1 ÷（有移動的那些樣本間隔的中位數）（`mouse_measures.py:117-118`）。
  11. 停頓（`mouse_measures.py:121-132`）
      - 建 0 到 `rt` 的 10 ms 格子，把位置填上去（`mouse_measures.py:121-122`）。
      - 時間窗是 10 格（`mouse_measures.py:123`）。某一格到 10 格之後的淨位移小於 `PAUSE_DIST`，這 11 格都標成「停著」（`mouse_measures.py:125-128`）。
      - `init_time` 之前的不算停頓（`mouse_measures.py:129`）。
      - `pause_time` = 停著的格數 × 0.01 s（`mouse_measures.py:130`）；`n_pauses` = 連續停著的段數（`mouse_measures.py:131`）；`hesitation` = `init_time + pause_time`（`mouse_measures.py:132`）。
  12. 速度（`mouse_measures.py:133-137`）：每 5 格（50 ms）的位移除以 0.05 s；`vel_max` 是最大值（deg/s），`vel_max_time` 是那個 50 ms 區間的中點。
  13. 偏離直線（`mouse_measures.py:140-149`；直線距離幾乎是 0 時整段跳過，`mouse_measures.py:141`）
      - `perp`：每個樣本到「起點→終點」直線的垂直距離，行進方向的左邊為正（`mouse_measures.py:142-143`）；`along`：沿直線方向走了多遠（`mouse_measures.py:144`）。
      - `MAD` = 最大的 |perp|；`MAD_time` = 發生的時間；`MAD_side` = +1（左）/ −1（右）/ 0（`mouse_measures.py:145-146`）。
      - `AD` = 在 101 個等間隔時間點上 |perp| 的平均（`mouse_measures.py:147-148`）。
      - `AUC` = 軌跡與直線之間的面積，用梯形法、兩側都取絕對值相加（deg²，`mouse_measures.py:149`）。
  14. `x_flips`、`y_flips`：兩個軸各自的回頭次數（`mouse_measures.py:150`）。
  15. 一開始往哪走（`mouse_measures.py:153-163`）
      - 取第一個離起點 ≥ `HEAD_DIST` 的樣本；整條軌跡都沒那麼遠就取最遠處（`mouse_measures.py:153`）。
      - `init_angle` = 起點到該樣本的方向（度，0 = 右、90 = 上，`mouse_measures.py:154-156`）。
      - `init_slot` = 方向和 `init_angle` 夾角最小的選項（`mouse_measures.py:158-161`）。
      - 有 `chosen` 時，`changed_mind` = `init_slot` 不等於 `chosen` 則 1，否則 0（`mouse_measures.py:162-163`）。

### 4.5 整條軌跡用的準備函式

- `resample(x, y, t, hz=60.0, t_end=None)`（`mouse_measures.py:167-176`）：回傳 `(x, y, t)` 三個陣列，是固定頻率（預設 60 Hz）格子上的軌跡，每格取最近一個不晚於它的樣本。
- `time_normalise(x, y, t, n=N_NORM)`（`mouse_measures.py:179-185`）：回傳 `(x, y)`，在第一個與最後一個樣本之間等分成 `n` 個時刻，位置線性內插。
- `to_target_frame(x, y, target, start=None)`（`mouse_measures.py:188-206`）：把原點移到起點（沒給 `start` 就用第一個樣本，`mouse_measures.py:200`）、把軸轉到朝向 `target`；回傳 `(along, perp)`，`perp` 左邊為正（`mouse_measures.py:206`）。`target` 就在起點上會丟 `ValueError`（`mouse_measures.py:203-204`）。
- `side_of(targets, chosen, start=(0.0, 0.0))`（`mouse_measures.py:209-218`）：對其他每個選項，回傳它在「起點→`chosen`」這條直線的左邊（+1）、右邊（−1）或正前正後（0）。
- `columns(targets)`（`mouse_measures.py:221-223`）：回傳 `measures()` 的欄位名稱，順序固定（`KEYS` 之後接各個 `closest_<名稱>`）。

### 4.6 `class HoldTracker`（`mouse_measures.py:231`）：選項出現之前，按住起始圈

- `__init__(self, radius)`（`mouse_measures.py:243-246`）：收圓的半徑（deg）。設定 `held`（正按著而且是從圈上按下去的）、`out`（上一幀游標在圈外）、`prev_down`（上一幀按鍵是否按著）都為 `False`；`press_t = None`；`ignored = 0`；`broken = 0`。
- `update(self, x, y, down, cue_on, t=None)`（`mouse_measures.py:248-265`）：每一幀呼叫一次。收游標位置（deg）、左鍵是否按著、提示項目是否正在畫面上、時間。回傳 `ready`。
  1. `on` = 游標是否在圈內（離原點 ≤ 半徑，`mouse_measures.py:249`）。
  2. 這一幀是新按下（`mouse_measures.py:250`）：在圈上 → `held = True`，第一次的話記 `press_t`（`mouse_measures.py:251-254`）；不在圈上 → `ignored` 加 1（`mouse_measures.py:255-256`）。
  3. 按鍵沒按著（`mouse_measures.py:257`）：原本按住而且提示項目在畫面上 → `broken` 加 1（`mouse_measures.py:258-259`）；`held = False`（`mouse_measures.py:260`）。
  4. 還按著、但這一幀剛移出圈外、而且提示項目在畫面上 → `broken` 加 1（`mouse_measures.py:261-262`）。
  5. 更新 `out`、`prev_down`（`mouse_measures.py:263-264`），回傳 `ready`（`mouse_measures.py:265`）。
- `ready`（屬性，`mouse_measures.py:267-269`）：`held` 而且不在圈外。
- `ok`（屬性，`mouse_measures.py:271-274`）：`ready` 而且 `broken == 0`。
- 屬性的意思（docstring，`mouse_measures.py:238-240`）：`press_t` 第一次在圈上按下的時間；`ignored` 在圈外開始的按壓次數；`broken` 提示項目在畫面上時失去按住的次數。

### 4.7 `class DragAnswer`（`mouse_measures.py:277`）：選項出現之後，拖過去、放開、再點一下

- `__init__(self, targets, hit_w, hit_h, held=True, down=None)`（`mouse_measures.py:290-294`）
  - 收：`{選項名稱: (中心 x, 中心 y)}`、判定框的寬與高（deg）、選項出現時是否正按住起始圈、當時按鍵是否按著。
  - `prev_down` 起始值：沒給 `down` 就等於 `held`（`mouse_measures.py:293`）；這樣「選項出現時本來就按著」不會被當成新的按下。
  - 其他起始值：`release_t = None`、`release_slot = None`、`releases = 0`、`clicks_outside = 0`、`answer = None`（`mouse_measures.py:294`）。
- `slot_at(self, x, y)`（`mouse_measures.py:296-300`）：回傳游標所在的選項名稱（在以選項中心為中心、寬 `hit_w` 高 `hit_h` 的框內），都不在就回 `None`。
- `update(self, x, y, t, down)`（`mouse_measures.py:302-317`）：每一幀呼叫一次；回傳答案（選項名稱）或 `None`。
  1. 已經有答案 → 直接回傳（`mouse_measures.py:303-304`）。
  2. 按住的鍵這一幀放開（`mouse_measures.py:305`）：`releases` 加 1；第一次時記 `release_t` 與 `release_slot`（放在哪個選項上，或 `None`）（`mouse_measures.py:306-308`）；`held = False`（`mouse_measures.py:309`）。
  3. 這一幀是新按下（`mouse_measures.py:310`）：不在任何選項上 → `clicks_outside` 加 1（`mouse_measures.py:312-313`）；在某個選項上 → 那就是答案（`mouse_measures.py:314-315`）。
  4. 更新 `prev_down`，回傳 `answer`（`mouse_measures.py:316-317`）。
- `drag_ok(self, hold_ok)`（`mouse_measures.py:319-321`）：`hold_ok` 為真、有放開過、而且是放在某個選項上，才回 `True`。

### 4.8 `measures_to_release(x, y, t, targets, chosen=None, release_t=None, release_slot=None)`（`mouse_measures.py:324`）

- 回傳三樣：`(measures 的 dict, mt_end, mt_confirm_time)`（`mouse_measures.py:329-330`）。
- 有放開時間、放在某個選項上、而且有答案（`mouse_measures.py:331`）：只取時間不晚於放開的樣本去算 `measures`（`mouse_measures.py:332-333`）；`mt_end = "release"`；`mt_confirm_time` = 最後一個樣本的時間 − 放開的時間（秒）。
- 否則：用全部樣本算；有答案是 `"click"`，沒有是 `"limit"`；第三個值是 `None`（`mouse_measures.py:334`）。

### 4.9 誰呼叫 `mouse_measures.py`

| 呼叫的地方 | 做什麼 |
|---|---|
| `GRTv3_ada_EN.py:43` | `import mouse_measures` |
| `GRTv3_ada_EN.py:1860` | `HoldTracker(MOUSE_START_RADIUS)`；半徑 0.6 deg（`GRTv3_ada_EN.py:492`） |
| `GRTv3_ada_EN.py:2145-2146` | `DragAnswer(dict(zip(NAMES, POS)), MOUSE_HIT_W, MOUSE_HIT_H, held=..., down=...)`；判定框 7.0 × 9.5 deg（`GRTv3_ada_EN.py:491`） |
| `GRTv3_ada_EN.py:2494-2495` | `measures_to_release(...)`，用 `_drag.release_t`、`_drag.release_slot` |
| `GRTv3_ada_EN.py:2497` | `_drag.drag_ok(_hold_ok)` |
| `GRTv3_ada_EN.py:2515-2516` | 依 `columns(...)` 的順序把指標寫進資料檔，名稱前面補 `mt_` |
| `GRTv3_ada_EN.py:2501`、`GRTv3_ada_EN.py:2507-2514` | 把 `_drag.clicks_outside`、`release_t`、`release_slot`、`releases`、`_hold.broken`、`press_t`、`ignored` 寫成欄位 |
| `GRTv3_nocue_EN.py:56`、`GRTv3_nocue_EN.py:1837`、`GRTv3_nocue_EN.py:1926`、`GRTv3_nocue_EN.py:2138`、`GRTv3_nocue_EN.py:2159` | 無提示版，同樣的用法；判定框 4.0 × 4.0 deg（`GRTv3_nocue_EN.py:511`） |
| `online/make_grt_calib_stimuli.py:57`、`online/make_grt_calib_stimuli.py:380` | 把 `INIT_DIST` 寫進線上的題目表，頁面用同一個距離 |
| `online/pavlovia_to_grt_calib_csv.py:41`、`online/pavlovia_to_grt_calib_csv.py:56`、`online/pavlovia_to_grt_calib_csv.py:264-265` | 轉檔：欄位名稱用 `columns`；指標用 `measures_to_release` 從線上的原始樣本算 |
| `tests/test_mouse_measures.py:10` 起 | `measures`、`to_target_frame`、`side_of`、`resample`、`time_normalise`、`columns` 的測試 |
| `tests/test_grt_mouse_lab.py:18-19`、`tests/test_grt_mouse_lab.py:44`、`tests/test_grt_mouse_lab.py:83`、`tests/test_grt_mouse_lab.py:106` | `HoldTracker`、`DragAnswer`、`measures_to_release` 的測試 |
| `tests/test_grt_nocue_lab.py:23`、`tests/test_grt_nocue_lab.py:241` | 無提示版的同類測試 |

- `SFT_WM_nochange_EN.py` 沒有用 `mouse_measures.py`（本次 grep）。
- `resample`、`time_normalise`、`to_target_frame`、`side_of` 在實驗腳本與線上工具裡沒有被呼叫，只有測試用到（本次 grep）。

---

## 5. `audio_pick.py`（397 行）

用途：在任何一台機器上找到能用的音訊輸出裝置，並讓 PsychoPy 用它。檔頭匯入 `json`、`os`、`platform`、`sys`（`audio_pick.py:39-42`）；PsychoPy 相關的匯入都寫在函式裡面，所以沒有 PsychoPy 也能匯入這個檔（推論；`audio_pick.py:54` 的註解也說前半段是「不需 PsychoPy、測試涵蓋的部分」）。

### 5.1 常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `HEADPHONE_WORDS` | `headphone`、`headset`、`earphone`、`earbud`、`airpods`、`buds`、`耳機`、`耳机` | 名稱裡有這些字就當作耳機 | `audio_pick.py:44` |
| `CHOICE_FILE` | 這個檔旁邊的 `audio_device.txt` | 記住的裝置名稱 | `audio_pick.py:45` |
| `ENV_VAR` | `"VAWM_AUDIO_DEVICE"` | 環境變數的名字 | `audio_pick.py:46` |
| `LEVEL_TARGET_DB` | 65.0 dB | 音量計要讀到的數字；程式不能設也不能檢查，只提供訊號 | `audio_pick.py:47-49` |
| `LEVEL_FILE` | `stimuli/level_calibration_noise.wav` | 音量校正用的噪音檔 | `audio_pick.py:50` |

### 5.2 不需要 PsychoPy 的小函式

- `looks_like_headphones(name)`（`audio_pick.py:56-58`）：名稱轉小寫後含任何一個 `HEADPHONE_WORDS` 就回 `True`。
- `unique_names(devices)`（`audio_pick.py:61-68`）：收裝置 dict 的 list，回傳不重複的名稱，順序不變。
- `find_named(names, wanted)`（`audio_pick.py:71-76`）：回傳名稱裡含 `wanted` 的裝置（不分大小寫）；完全相同的排最前面。
- `rank_names(names, saved=())`（`audio_pick.py:79-85`）：自動選擇時的順序：像耳機的 → PsychoPy 偏好設定裡存的 → 其他。
- `parse_argv(argv)`（`audio_pick.py:88-102`）
  - 回傳 `(裝置名稱或空字串, 是否要求耳機, 是否只列出)`。
  - 裝置名稱的來源依序：命令列 `--audio-device=名稱` 或 `--audio-device 名稱`（`audio_pick.py:92-96`）→ 環境變數（`audio_pick.py:97-98`）→ `audio_device.txt` 的內容（`audio_pick.py:99-101`）。
  - 另外兩個值看命令列有沒有 `--require-headphones`、`--list-audio`（`audio_pick.py:102`）。

### 5.3 和 PsychoPy 打交道的函式

- `list_output_devices()`（`audio_pick.py:108-168`）
  - 回傳：每個輸出裝置一個 dict：`name`、`index`、`host_api`、`channels`、`sample_rate`（`audio_pick.py:160-162`）；沒有名稱的去掉（`audio_pick.py:168`）。
  - 依序嘗試四個來源，前一個拿不到才試下一個：
    1. PsychoPy 的 `SpeakerDevice` 後端的裝置清單（`audio_pick.py:115-127`）。
    2. `psychtoolbox.audio.get_devices`；在 Windows 而且偏好設定 `audioWASAPIOnly` 為真（讀不到時預設真）時只列 WASAPI 裝置（`audio_pick.py:128-142`）。
    3. `sounddevice.query_devices()`（`audio_pick.py:143-153`）。
    4. 以上都沒有而 `SpeakerDevice` 存在：`SpeakerDevice.getAvailableDevices()`，只有名稱與索引（`audio_pick.py:163-167`）。
  - 輸出聲道數為 0 的（只有輸入，例如麥克風）跳過（`audio_pick.py:158-159`）。
- `probe_device(name)`（`audio_pick.py:171-180`）：真的建立 `SpeakerDevice(name=name)` 試開。回傳 `(True, "opened")` 或 `(False, 錯誤訊息)`；`KeyboardInterrupt` 與 `SystemExit` 照常往外丟（`audio_pick.py:177-178`）；其餘一律接住，包含不繼承 `Exception` 的錯誤（`audio_pick.py:179-180`）。
- `saved_preference()`（`audio_pick.py:183-189`）：回傳 PsychoPy 偏好設定 `hardware/audioDevice` 的 list；讀不到回空 list。
- `apply_preference(name, save=False)`（`audio_pick.py:192-201`）：把偏好設定指到 `name`（`audio_pick.py:198`）；`save=True` 才寫進使用者設定檔（`audio_pick.py:199-200`）。沒有 PsychoPy 回 `False`（`audio_pick.py:196-197`）。
- `select_output_device(name="", require_headphones=False, devices=None, probe=None, saved=None, verbose=True)`（`audio_pick.py:204-258`）
  - 收：指定的裝置名稱（可只給一部分）、是否要求耳機；`devices`、`probe`、`saved` 是給測試換掉真實來源用的（`audio_pick.py:210`、`audio_pick.py:214-216`）。
  - 回傳 dict：`name`、`is_headphones`、`explicit`、`candidates`、`tried`、`host`（`audio_pick.py:246-247`）。
  - 步驟
    1. 一個裝置都沒有 → `RuntimeError`（`audio_pick.py:219-221`）。
    2. 有指定名稱：用 `find_named` 找；找不到 → `RuntimeError`，訊息裡列出現有的裝置（`audio_pick.py:224-229`）。指定的名稱不檢查是不是耳機（`audio_pick.py:209`）。
    3. 沒指定：用 `rank_names` 排序（`audio_pick.py:231`）；`require_headphones` 為真時只留像耳機的，一個都沒有 → `RuntimeError`（`audio_pick.py:232-238`）。
    4. 照順序逐一試開（`audio_pick.py:241-243`）。第一個開得起來的：`apply_preference`（`audio_pick.py:245`）、印出用了哪個（`audio_pick.py:248-250`）、自動選到的不像耳機時印警告（`audio_pick.py:251-253`）、回傳（`audio_pick.py:254`）。開不起來就印一行再試下一個（`audio_pick.py:255-256`）。
    5. 全部開不起來 → `RuntimeError`（`audio_pick.py:257-258`）。
- `setup_from_argv(argv=None, require_headphones=False, verbose=True)`（`audio_pick.py:261-272`）：實驗腳本呼叫的入口。
  - 用 `parse_argv` 讀設定（`audio_pick.py:268`）；有 `--list-audio` 就印表並結束程式（`audio_pick.py:269-271`）；否則呼叫 `select_output_device`，「要求耳機」是命令列旗標與腳本自己的參數取「或」，所以命令列只能加上要求、不能取消（`audio_pick.py:264-265`、`audio_pick.py:272`）。
- `register_label(name, label="Laptop")`（`audio_pick.py:275-280`）：在 PsychoPy 的 `DeviceManager` 裡，讓標籤 `label` 指向裝置 `name`；已有同名標籤先移除（`audio_pick.py:278-280`）。

### 5.4 命令列用的函式

- `print_table(devices, saved=None, file=None)`（`audio_pick.py:286-302`）：印主機名稱、存的偏好、有沒有 `audio_device.txt`、每個裝置一列（像耳機的加記號），最後印自動選擇會嘗試的順序。
- `beep(name, secs=1.0)`（`audio_pick.py:305-311`）：在該裝置播一個音。
- `write_level_noise(secs=60.0, path=LEVEL_FILE, seed=20261208)`（`audio_pick.py:314-325`）：寫一段穩定噪音，RMS 等於 `snr_audio.OUTPUT_RMS`，頻譜用 SFT 的遮蔽噪音（`sft_noise._shaped_noise`，`audio_pick.py:323`），取樣率取自一個 SFT 語音檔（`audio_pick.py:322`）。回傳 `(路徑, 取樣率, RMS)`。寫到磁碟：一個 wav。
- `_any_token()`（`audio_pick.py:328-333`）：回傳第一個符合 `stimuli/T??_*3.wav` 的檔；找不到就結束程式。
- `level(name, secs=60.0)`（`audio_pick.py:336-346`）：寫出上面那個噪音並播放，印出用音量計調到 `LEVEL_TARGET_DB` 的說明。
- `main(argv=None)`（`audio_pick.py:349-393`）：單獨執行這個檔時的流程（`audio_pick.py:396-397`）。
  1. 讀參數：`--probe`、`--beep`、`--level [秒]`、`--set 名稱`、`--clear`、`--json 檔`、`--audio-device 名稱`、`--require-headphones`（`audio_pick.py:352-361`）。
  2. `--clear`：刪掉 `audio_device.txt`（`audio_pick.py:363-365`）。
  3. 列出裝置並印表（`audio_pick.py:367-368`）。
  4. `--json`：把主機名稱、裝置表、存的偏好寫成 JSON（`audio_pick.py:369-373`）。
  5. `--probe`：每個裝置都試開一次並印結果（`audio_pick.py:375-379`）。
  6. 有 `--set`、`--beep`、`--level`、`--audio-device`、`--require-headphones` 任一個才真的選裝置（`audio_pick.py:381-383`）；`--set` 把選到的名稱寫進 `audio_device.txt` 並存進 PsychoPy 偏好設定（`audio_pick.py:384-388`）；`--beep` 播音（`audio_pick.py:389-390`）；`--level` 播校正噪音（`audio_pick.py:391-392`）。
- 這個檔會寫到磁碟的東西：`audio_device.txt`（`audio_pick.py:385-386`）、PsychoPy 的使用者設定（`audio_pick.py:387`）、`--json` 指定的檔（`audio_pick.py:370-372`）、校正噪音 wav（`audio_pick.py:324`）；`--clear` 會刪 `audio_device.txt`（`audio_pick.py:364`）。

### 5.5 誰呼叫 `audio_pick.py`

| 呼叫的地方 | 做什麼 |
|---|---|
| `GRTv3_ada_EN.py:41`、`GRTv3_ada_EN.py:44` | `AUDIO = setup_from_argv(sys.argv, require_headphones=True)`：沒有耳機就不跑 |
| `GRTv3_ada_EN.py:281-282` | `register_label(AUDIO['name'], label='Laptop')` |
| `GRTv3_nocue_EN.py:54`、`GRTv3_nocue_EN.py:57`、`GRTv3_nocue_EN.py:294-295` | 無提示版，同樣兩處 |
| `SFT_WM_nochange_EN.py:78-79` | `AUDIO = setup_from_argv(sys.argv)`：沒有加「要求耳機」 |
| `sound_perception_EN.py:107-108` | 同上 |
| `debug_adaptivesft_EN.py:335-336` | 檢查程式：`select_output_device(*parse_argv([])[:2])` |
| `make_run_bundle.py:22` | 打包清單裡有這個檔 |
| `tests/test_audio_pick.py:8` 起 | 用假的裝置清單測選擇邏輯、`parse_argv`、`print_table`、`write_level_noise` |

---

## 6. `agrt_setup.py`（533 行）與 `agrt_colour_lut.json`

用途：做出一條「知覺上等距」的顏色軸。座標是從錨點色相出發、帶正負號的 dE00 弧長；亮度 L\* 與彩度 C\* 固定，只有色相角在變（`agrt_setup.py:13-16`）。需要外部套件 `colour`（`agrt_setup.py:46`）；PsychoPy 內建的 Python 沒有它，所以實驗只讀事先匯出的 JSON（`agrt_setup.py:517-518`）。

### 6.1 設定常數

| 名稱 | 值 | 意思 | 行 |
|---|---|---|---|
| `ANCHOR_H` | 303.0 度 | 錨點色相角，弧長座標 0 在這裡 | `agrt_setup.py:79` |
| `LSTAR` | 55.0 | 固定的亮度 | `agrt_setup.py:83` |
| `CSTAR` | 38.0 | 固定的彩度 | `agrt_setup.py:84` |
| `SPAN_DEG` | 60.0 度 | 對照表涵蓋錨點左右各多少度 | `agrt_setup.py:93` |
| `LUT_N` | 20001 | 對照表的取樣點數 | `agrt_setup.py:97` |
| `GAMUT_TOL` | 1e-6 | 判斷「出色域」的容忍值（色域：螢幕畫得出來的顏色範圍） | `agrt_setup.py:101` |
| `D65` | 由 `colour` 取得 | 白點；只在報告裡印出 | `agrt_setup.py:114`、`agrt_setup.py:428` |
| `BETA_MAX_DIVISOR` | 2.3107 | `AGRT.py` 算 β 上限的分母（`lapse = 0.08` 時） | `agrt_setup.py:222-226` |
| `CANDIDATES_CSV` | `data/bv_candidates_for_advisor.csv` | 拿來對照的舊色票檔 | `agrt_setup.py:379-380` |

### 6.2 顏色轉換的小函式

- `lch_to_lab(L, C, h_deg)`（`agrt_setup.py:117-125`）：收亮度、彩度、色相角（度，可為陣列）；回傳 CIELab，最後一軸是 `(L, a, b)`。
- `lab_to_srgb(lab)`（`agrt_setup.py:128-130`）：Lab → sRGB，不裁切，所以可能超出 0 到 1。
- `srgb_to_lab(rgb)`（`agrt_setup.py:133-135`）：反方向。
- `de00(lab1, lab2)`（`agrt_setup.py:138-141`）：兩個 Lab 之間的 CIEDE2000 色差。
- `in_gamut(rgb, tol=GAMUT_TOL)`（`agrt_setup.py:144-147`）：三個值都在 0 到 1（加容忍值）之內就回 `True`。
- `to_hex(rgb)`（`agrt_setup.py:150-153`）：裁到 0 到 1、乘 255 四捨五入，回傳 `'#RRGGBB'`。

### 6.3 匯入時就建好的對照表（`agrt_setup.py:163-194`）

這一段在 `import` 的當下執行，是這個模組唯一的匯入副作用（`agrt_setup.py:157`）；只在記憶體裡，不寫檔。

1. `_HUE_GRID`：從 243 度到 363 度等分成 20001 個色相角（`agrt_setup.py:163`）。每步 0.006 度（本次實算）。
2. `_LAB_GRID`、`_RGB_GRID`：每個色相角對應的 Lab 與未裁切的 sRGB（`agrt_setup.py:164-165`）。
3. `_STEP_DE00`：相鄰兩點之間的 dE00（`agrt_setup.py:166`）。
4. `_ARC_GRID`：把這些小段累加成弧長（`agrt_setup.py:167`），再整體平移，讓錨點色相剛好是 0（`agrt_setup.py:168`）。
5. `_ARC_MIN`、`_ARC_MAX`：表的兩端（`agrt_setup.py:170-171`）。本次實算是 −28.546 與 +24.137。
6. `ANCHOR_LAB`、`ANCHOR_HEX`：錨點色本身（`agrt_setup.py:174-175`）。本次實算 `ANCHOR_HEX` 是 `#8B7ABB`。
7. `_OK_GRID`：每個點是否在色域內（`agrt_setup.py:179`）。
8. 從錨點往兩邊走，找「包含錨點、連續不出色域」的那一段（`agrt_setup.py:186-191`）；錨點自己就出界時兩端都設成錨點，不在這裡丟錯（`agrt_setup.py:181-184`）。
9. `_ARC_GAMUT_MIN`、`_ARC_GAMUT_MAX`：那一段的弧長兩端（`agrt_setup.py:193-194`）。本次實算是 −25.866 與 +24.137，對應色相角 250.284 到 363.0 度。

### 6.4 對外的函式

- `arc_range()`（`agrt_setup.py:201-210`）：回傳整張表的 `(最小, 最大)` 弧長。
- `arc_range_in_gamut()`（`agrt_setup.py:213-219`）：回傳不需裁切的 `(最小, 最大)` 弧長。
- `usable_half_length()`（`agrt_setup.py:229-236`）：回傳以錨點為中心、左右對稱可用的半長，即 `min(−_ARC_GAMUT_MIN, _ARC_GAMUT_MAX)`。本次實算 24.137。
- `max_supportable_sd()`（`agrt_setup.py:239-245`）：半長 ÷ `BETA_MAX_DIVISOR`。本次實算 10.446。
- `_check_arc(arc)`（`agrt_setup.py:248-262`）：轉成 float；不是數字丟 `TypeError`（`agrt_setup.py:250-253`）；不是有限值丟 `ValueError`（`agrt_setup.py:254-255`）；超出表的範圍丟 `ValueError`，不會默默夾住（`agrt_setup.py:256-261`）。
- `hue_for(arc)`（`agrt_setup.py:265-274`）：弧長 → 色相角（度），在表上線性內插；角度不取 360 的餘數，可能大於 360（`agrt_setup.py:268-269`）。
- `de00_to_rgb(arc, return_clipped=False)`（`agrt_setup.py:277-288`）：弧長 → 三個 0 到 1 的 sRGB 值（已裁切）；`return_clipped=True` 時多回傳一個「有沒有被裁切」的布林值。
- `de00_to_hex(arc, return_clipped=False)`（`agrt_setup.py:291-303`）：同上，回傳 `'#RRGGBB'`。
- `is_in_gamut(arc)`（`agrt_setup.py:306-309`）：該弧長不需裁切就回 `True`。

### 6.5 檢查與報告用的函式

- `max_in_gamut_chroma(hue_deg=None, lstar=None, c_max=150.0, step=0.01)`（`agrt_setup.py:316-334`）：對每個色相角，從 0 起每 0.01 試彩度，回傳還在色域內的最大彩度。
- `de00_per_degree()`（`agrt_setup.py:337-341`）：回傳 `(色相角中點, 每一度相當於多少 dE00)`。
- `hex_resolution(n_samples=60001)`（`agrt_setup.py:344-361`）：在可用範圍上密集取樣，數出 8-bit 顏色實際有幾種；回傳 `(相異顏色數, 相鄰間距的中位數, 最大間距)`。
- `pair_for_de00(target)`（`agrt_setup.py:364-375`）：取弧長 `−target/2` 與 `+target/2` 兩個顏色，回傳 `(hexA, hexB, 兩者實際的 dE00)`。
- `_compare_with_candidates_csv()`（`agrt_setup.py:383-415`）：讀 `CANDIDATES_CSV`，挑出色相中心等於 `ANCHOR_H` 的列，把表算出的色對和 CSV 的並排印出；檔案不存在就印一行略過（`agrt_setup.py:390-392`）。
- `validate()`（`agrt_setup.py:418-503`）：印完整報告：設定（`agrt_setup.py:424-429`）、色域（`agrt_setup.py:433-457`）、弧長表是否嚴格遞增與各種範圍（`agrt_setup.py:461-486`）、色相不均勻的程度（`agrt_setup.py:490-497`）、與舊色票的對照（`agrt_setup.py:501-502`）。不寫檔。
- 直接執行這個檔就跑 `validate()`（`agrt_setup.py:506-507`）。

### 6.6 `export_lut(path='agrt_colour_lut.json', step=0.01)`（`agrt_setup.py:514-533`）

- 收：輸出路徑、弧長的步長（dE00）。回傳：路徑。
- 步驟：取可用範圍（`agrt_setup.py:521`）；從最小值起每 `step` 取一點（`agrt_setup.py:522`）；每一點算 hex（`agrt_setup.py:526`）；寫成 JSON（`agrt_setup.py:528-529`）；印出點數、範圍與相異顏色數（`agrt_setup.py:530-532`）。
- 寫到磁碟：一個 JSON 檔。
- 沒有任何程式自動呼叫它（本次 grep，`archive/` 以外沒有呼叫者）；要換顏色區域時由人手動執行（推論）。

### 6.7 `agrt_colour_lut.json` 的結構（只列鍵）

| 鍵 | 型別 | 目前的值 | 來源 |
|---|---|---|---|
| `anchor_h` | 數字 | 303.0 | `agrt_setup.py:524` |
| `lstar` | 數字 | 55.0 | `agrt_setup.py:524` |
| `cstar` | 數字 | 38.0 | `agrt_setup.py:524` |
| `arc_min` | 數字 | −25.8659（dE00） | `agrt_setup.py:525` |
| `arc_max` | 數字 | +24.1341（dE00） | `agrt_setup.py:525` |
| `step` | 數字 | 0.01（dE00） | `agrt_setup.py:525` |
| `hex` | 字串的 list | 5001 個 `'#RRGGBB'`，其中 298 種相異 | `agrt_setup.py:526` |

- 「目前的值」是本次直接讀 JSON 檔得到的。第 i 個 hex 對應的弧長是 `arc_min + i × step`（推論：依 `agrt_setup.py:522` 的取點方式；實驗腳本也是這樣還原，`GRTv3_ada_EN.py:533`）。

### 6.8 誰用 `agrt_setup.py` 與 JSON

| 用的地方 | 做什麼 |
|---|---|
| `GRTv3_ada_EN.py:530-533` | 讀 JSON，還原每個 hex 的弧長座標 `_LUT_ARC` |
| `GRTv3_ada_EN.py:535-540` | `colour_for(arc)`：超出範圍丟錯；否則回傳弧長最接近的那一格 hex |
| `GRTv3_ada_EN.py:913` | `_ARC_LIM = min(−第一格, 最後一格)`：顏色 Psi 的對稱範圍（本次實算 24.134） |
| `GRTv3_ada_EN.py:2552-2553` | 校準出的顏色水準夾在表的範圍內 |
| `GRTv3_nocue_EN.py:547-557`、`GRTv3_nocue_EN.py:892`、`GRTv3_nocue_EN.py:2196-2197` | 無提示版，同樣的用法 |
| `GRTv3_EN.py:463-473` | 固定水準版，同樣讀 JSON |
| `online/make_grt_calib_stimuli.py:61`、`online/make_grt_calib_stimuli.py:246-248`、`online/make_grt_calib_stimuli.py:350` | 產生器讀同一個 JSON，並把六個數字鍵抄進線上的題目表 |
| `make_run_bundle.py:25` | 打包清單裡有 JSON（沒有 `agrt_setup.py`） |

- 沒有任何實驗腳本、線上工具或測試匯入 `agrt_setup.py`；匯入它的只有 `archive/lc_gamut_search.py:6` 與 `archive/lc_candidate_compare.py:6`（本次 grep）。
- 實驗腳本沒有讀 `arc_max` 這個鍵（本次 grep：只有 `online/make_grt_calib_stimuli.py:350` 提到它）。
- `SFT_WM_nochange_EN.py` 不用這條顏色軸（本次 grep）。

---

## 7. 看到但沒有動的地方

以下只是記錄，沒有改任何檔，也不是修改建議。

### `AGRT.py`

1. `AGRT.py:82`：同一行把 `_probLambdaGivenXResponse` 設成 `None` 兩次。
2. `AGRT.py:114-115`：先驗的 `reshape` 分支到不了（推論，理由見 1.3）。
3. `AGRT.py:209-266`：`AGRTHandler.__init__` 的 docstring 講的是另一組參數（`intensRange`、`alphaRange`、`expectedMin` 等），和 `AGRT.py:199-208` 的實際參數不同；`AGRT.py:209` 自己註明要更新。
4. `AGRT.py:382-383`：docstring 說 `lambdas` 是「maximum likelihood lambda」，但 `AGRT.py:161` 算的是後驗平均。
5. `AGRT.py:406` 與 `AGRT.py:170`：`overallAccuracy` 被開了兩次根號，每維實際對應 `overallAccuracy^(1/4)`（0.64 → 0.8944，本次實算）。`AGRT.py:378-380` 的 docstring 只說「依指定的整體正確率」。`review/voicing×顏色互動_資料怎麼量到.md:743` 已記錄。
6. `AGRT.py:401`：`lambdas[i] = None`；`lambdas` 是 tuple 時這行會出 `TypeError`，再被 `AGRT.py:402-405` 接住，整組改成 `(None, None)`（推論）。
7. `AGRT.py:339-344`：`addResponse` 給了 `intensity` 時是 `raise RuntimeWarning`（中斷），不是發警告；而且在丟出之前已經改了 `self.intensities`。
8. `AGRT.py:151`：熵用 `log10`。
9. `AGRT.py:432-595`：五個執行函式與 `GRTHandler` 在實驗、線上工具、測試裡都沒有被呼叫（本次 grep）。`AGRT.py:29-63` 的補丁只服務其中的 `GRTSubjectModel`（`AGRT.py:582-585`）。
10. `AGRT.py:318`、`AGRT.py:349`：實驗腳本不走 `addResponse` / `__next__`，而是直接碰 `_psi1`、`_psi2`（`GRTv3_ada_EN.py:1204`、`GRTv3_ada_EN.py:2533`）；所以 `agrt.intensities`、`agrt.data`、`agrt.finished`、`nTrials` 在實驗裡沒有作用（推論）。
11. `ARCHITECTURE.md:80` 提到 `grtv3/calibration.py`，但 repo 裡沒有 `grtv3/` 資料夾（本次 `ls`）。`Adaptive-GRT/` 是空的，無法和原版比對。

### `snr_audio.py`

12. `snr_audio.py:5-9`：docstring 說受試者報告的是「較吵 / 較清楚」。目前 `GRTv3_ada_EN.py:910` 的標籤是 `[bi]` / `[pi]`。
13. `snr_audio.py:42-50`、`snr_audio.py:155-159`：註解用「be / pe 兩個 token」的實測數字說明為何要對齊；目前 `SPEECH_FILES` 只有 `bi` 一個（`snr_audio.py:33-37`），所以「補到等長」「取樣率要一致」這兩步現在沒有對象（推論）。
14. `snr_audio.py:117`：docstring 寫「超過峰值 `ONSET_THRESH_DB`」；程式比的是各窗能量（dB）的最大值，不是波形峰值（`snr_audio.py:124`）。
15. `snr_audio.py:333`、`snr_audio.py:357`：`mix_at_snr_logged`、`render_at_snr` 沒有呼叫者（本次 grep）。`snr_audio.py:360` 的 docstring 說「實驗執行期用這個」，實際用的是 `SNRStimulus` 的 `make_many` 與 `make`（`GRTv3_ada_EN.py:1221`、`GRTv3_ada_EN.py:1850`）。
16. `snr_audio.py:147`：有聲窗每 5 ms 移一次、每窗 25 ms，接起來時同一段樣本會被算好幾次（推論）。

### `snr_runtime.py`

17. `snr_runtime.py:14`：docstring 寫「22050 Hz、968 ms 的段落」。目前的 token 是 44100 Hz，混出來是 608.6 ms（本次實算）。
18. `snr_runtime.py:10-12`、`snr_runtime.py:19-20`：docstring 提到「9 個檔案的 b/p 連續體」「24 個的噪音池」「`GRTv3_a.py`」，都是舊設計。
19. `snr_runtime.py:136`：註解寫「>0 表示峰值超過上限被壓下來過」；`write_wav` 沒壓時回 1.0、有壓時回小於 1 的數（`snr_audio.py:96-98`），兩者都大於 0。
20. `snr_runtime.py:133` 與 `snr_runtime.py:144`：沒給 `tag` 時，檔名用 `na`，紀錄裡的 `tag` 卻是流水號字串。
21. `snr_runtime.py:199`：`stats()` 的 docstring 說「實驗結束時印出來」，三支 GRT 腳本都沒有呼叫它（本次 grep）。
22. `snr_runtime.py:57-58`：自己再定義一次 `_rms`，內容和 `snr_audio.py:76-77` 相同。

### `mouse_measures.py`

23. `mouse_measures.py:3-4`：docstring 說使用者是 `GRTv3_ada_EN.py` 與線上轉檔程式；`GRTv3_nocue_EN.py:56` 也用，docstring 沒有列。`mouse_measures.py:227-229` 同樣只提 `GRTv3_ada_EN.py`。
24. `mouse_measures.py:286`、`mouse_measures.py:306-309`：`releases` 的說明是「放開了幾次」，但第一次放開後 `held` 就變 `False`，之後不會再加，所以它只會是 0 或 1（推論）。
25. `mouse_measures.py:141`：起點到終點的直線距離幾乎為 0 時，`MAD`、`MAD_time`、`MAD_side`、`AD`、`AUC` 維持 `None`，其他欄位照算。
26. `mouse_measures.py:167-218`：`resample`、`time_normalise`、`to_target_frame`、`side_of` 只有測試在用（本次 grep）。

### `audio_pick.py`

27. `audio_pick.py:212`：docstring 列的回傳鍵沒有 `host`，實際回傳的 dict 有（`audio_pick.py:247`）。
28. `audio_pick.py:264`：docstring 只舉 `GRTv3_ada` 為「要求耳機」的例子；`GRTv3_nocue_EN.py:57` 也是。
29. `audio_pick.py:351`：`--help` 的說明取 docstring 的第一段。
30. `audio_pick.py:314-325`：校正噪音用的是 SFT 的噪音頻譜與 SFT 語音檔的取樣率（`audio_pick.py:322-323`；`stimuli/T01_b3.wav` 是 15000 Hz，本次讀檔頭），GRT 的聲音是 44100 Hz（本次讀檔頭）；docstring 說兩種實驗的刺激都正規化到同一個 RMS（`audio_pick.py:315-316`）。

### `agrt_setup.py` 與 JSON

31. `agrt_setup.py:18`、`agrt_setup.py:75`、`agrt_setup.py:82`：多處說常數沿用 `generate_bv_candidates_for_advisor.py`；那支現在在 `archive/` 底下（本次 `ls`）。
32. `agrt_setup.py:379-380`：`CANDIDATES_CSV` 指向 `data/bv_candidates_for_advisor.csv`，該路徑沒有檔案，檔案在 `archive/data/`（本次 `find`）；所以 `validate()` 的對照那一段會印「找不到…略過」（推論，依 `agrt_setup.py:390-392`）。
33. `agrt_setup.py:70`：註解說 303 度是「`#887BBC` 那種」；模組自己算出的 `ANCHOR_HEX` 是 `#8B7ABB`（本次實算）。
34. `agrt_setup.py:506-514`：`export_lut` 定義在 `if __name__ == "__main__": validate()` 之後；直接執行這個檔只會跑 `validate()`，不會匯出 JSON。
35. `agrt_setup.py:31-34`：docstring 的「PsychoPy Builder 典型用法」是 `import agrt_setup`；同一個檔的 `agrt_setup.py:517-518` 說在實驗裡匯入 `colour` 會讓實驗開不起來，現行腳本改讀 JSON（`GRTv3_ada_EN.py:530-531`）。
36. `agrt_colour_lut.json` 的 `arc_max`（+24.1341）是最後一個取樣點，比本次重算的可用上限（+24.1372）小 0.003；`arc_min` 和本次重算的值在小數第 15 位不同（本次實算；可能是套件版本不同，推論）。
37. `agrt_setup.py:226`：`BETA_MAX_DIVISOR = 2.3107` 只在 `lapse = 0.08` 時成立（`agrt_setup.py:225`）；它是寫死的數字，不會跟著 `GRTv3_ada_EN.py:904` 的 `LAPSE` 變（推論）。
