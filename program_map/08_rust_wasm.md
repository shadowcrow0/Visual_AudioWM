# 08　Rust 模組（編譯成 WebAssembly）：Psi 與 SFT 校準擬合的細部結構

上一層的清單在 `PROGRAM_MAP.md` 第 3 節（`PROGRAM_MAP.md:237`）。那一節列的行號這次逐一對過，全部仍然正確。本檔往下再細一到兩層：每個結構、每個函式收什麼、回什麼、一步一步做什麼。

**標記**

- 沒有標記的句子：直接從程式碼讀到的，後面附 `檔名:行號`。
- 「（推論）」：從程式碼推出來的，程式碼沒有直接寫。
- 這份文件只讀程式碼。沒有編譯，沒有跑任何測試。
- 第三方函式庫（nuts-rs、rand、libm、cargo）內部怎麼做，沒有讀；提到時會寫明「函式庫的行為，未讀」。

**檔名簡寫**

| 簡寫 | 完整路徑（從儲存庫根目錄算） |
|---|---|
| `psi/lib.rs` | `online/grt_calib_psi_wasm/src/lib.rs`（371 行） |
| `psi/Cargo.toml` | `online/grt_calib_psi_wasm/Cargo.toml`（20 行） |
| `fit/lib.rs` | `online/sft_fit_wasm/src/lib.rs`（427 行） |
| `fit/Cargo.toml` | `online/sft_fit_wasm/Cargo.toml`（24 行） |
| `psi.js` | `online/grt_calib/psi.js`（140 行） |
| `sft_fit.js` | `online/sft_calib/js/sft_fit.js`（137 行；和 `online/sft_fit_wasm/sft_fit.js` 逐位元組相同，這次用 `cmp` 對過） |
| `models_v2.py`、`models.py`、`salience.py` | 隔壁儲存庫 `../adaptiveSFT/adaptivesft/` 底下的同名檔 |

---

## 總覽

1. 這裡有兩個用 Rust 寫的計算模組。兩個都編譯成 WebAssembly（瀏覽器能直接執行的一種編譯後程式格式），線上頁面的 JavaScript 只負責把數字送進去、把結果拿出來。
2. `psi/lib.rs`：GRT 校準用的 Psi 適應性程序（每題依照到目前為止的答案，挑下一題的刺激水準）。它是實驗室 `AGRT.py` 的移植（`psi/lib.rs:3`）。呼叫它的是 `psi.js`，`psi.js` 再被線上 GRT 頁面使用（`online/grt_calib/experiment.js:152`）。
3. `fit/lib.rs`：SFT 校準題做完後的貝氏擬合，算出每個人的兩個水準。它是實驗室 PyMC 模型的手寫版，取樣器用同一個函式庫（`fit/lib.rs:7-8`）。呼叫它的是 `sft_fit.js`，頁面在 `online/sft_calib/experiment.js:498` 使用。
4. 為什麼存在：記錄上的定位是把實驗室 Python 的計算搬進瀏覽器，而且結果要和實驗室相同（`tests/test_grt_calib_psi.py:1`、`tests/test_sft_fit_wasm.py:1`）。Psi 這邊，`exp`、`log`、`log10` 改用模組自己的程式，所以每個瀏覽器算出同樣的位元（`psi/lib.rs:6-8`）。擬合這邊，PyMC 不能在瀏覽器裡跑（`fit/lib.rs:7`）。兩處記錄都寫明數值精度本身沒有變（`psi.js:17-18`、`DECISIONS.md:424`）；它不是為了修正浮點精度而做的。
5. 編譯：`online/build_wasm.py`。Psi 模組的編譯結果寫進 `psi.js` 的兩行；擬合模組寫成 `online/sft_fit_wasm/sft_fit.wasm` 和它的檢查碼檔（`online/build_wasm.py:6-7`）。
6. 測試：`tests/test_grt_calib_psi.py`（Psi 對 `AGRT.py`）、`tests/test_sft_fit_wasm.py`（擬合對獨立公式與對 PyMC）。見第 5 節。

---

## 1. `psi/lib.rs`：Psi 適應性程序

### 1.1 檔頭與常數

- 檔頭註解（`psi/lib.rs:1-15`）說三件事：
  - 這是 `AGRT.py` 裡兩個校準區段會用到的部分的移植（`psi/lib.rs:3-4`）。
  - 題目表第 4 版以前這段計算是 JavaScript；這個檔是把那份 JavaScript 一句一句搬成 Rust，運算元與順序相同（`psi/lib.rs:4-6`）。
  - 五個對應關係，各附 `AGRT.py` 的行號（`psi/lib.rs:11-15`）。
- 常數：
  - `TIE_TOL = 1e-12`：兩個候選水準的期望熵差在這個範圍內就算「平手」（`psi/lib.rs:17`）。
  - `INV_SQRT_2PI`：1 ÷ √(2π)（`psi/lib.rs:18`）。
  - `TWO_OVER_SQRT_PI`：2 ÷ √π（`psi/lib.rs:19`）。
  - `SQRT2`：√2（`psi/lib.rs:20`）。

### 1.2 數學小函式（`psi/lib.rs:23-106`）

這一段全部是「一個數進、一個數出」的函式，單位都是無單位的純數。

**`centre(a)`**（`psi/lib.rs:23-37`）

- 收：`a`，`f64`（64 位元浮點數），用在 0 ≤ a < 5.5（`psi/lib.rs:22`）。
- 回：標準常態累積機率減去一半，也就是 Φ(a) − ½。
- 步驟：
  1. 算 a²（`psi/lib.rs:24`）。
  2. `term` 與 `sum` 都從 a 開始，`n` 從 3 開始（`psi/lib.rs:25-26`）。
  3. 迴圈（`n < 2000` 才繼續，`psi/lib.rs:27`）：`term` 乘上 a² ÷ n（`psi/lib.rs:28`）；加進 `sum`；如果加了之後 `sum` 沒有變，就跳出（`psi/lib.rs:29-32`）；否則 `n` 加 2（`psi/lib.rs:34`）。
  4. 回傳 `INV_SQRT_2PI · exp(−a²/2) · sum`（`psi/lib.rs:36`）。
- 公式（`psi/lib.rs:25-36`）：

```
Φ(a) − ½  =  φ(a) · ( a + a³/3 + a⁵/(3·5) + a⁷/(3·5·7) + … )
φ(a)      =  exp(−a²/2) / √(2π)
```

**`tail(a)`**（`psi/lib.rs:40-48`）

- 收：`a`，用在 a ≥ 5.5（`psi/lib.rs:39`）。
- 回：右尾機率 P(Z > a)。
- 步驟：`f` 從 a 開始（`psi/lib.rs:41`）；`k` 從 60 往下數到 1，每次 `f = a + k / f`（`psi/lib.rs:42-46`）；回傳 `INV_SQRT_2PI · exp(−a²/2) / f`（`psi/lib.rs:47`）。
- 公式（連分數，固定 60 層；`psi/lib.rs:41-47`）：

```
P(Z > a)  =  φ(a) / ( a + 1/( a + 2/( a + 3/( a + … + 60/a ))))
```

**`norm_cdf(z)`**（`psi/lib.rs:50-57`）

- 收：`z`。回：標準常態累積機率 Φ(z)。
- 分支：
  - `z` 不是數（NaN）就回 NaN（`psi/lib.rs:51-53`）。
  - 取絕對值 a（`psi/lib.rs:54`）。a < 5.5 時 `upper = 0.5 − centre(a)`；否則 `upper = tail(a)`（`psi/lib.rs:55`）。
  - z > 0 回 `1 − upper`；其餘（含 0 與負數）回 `upper`（`psi/lib.rs:56`）。

**`erf(x)`**（`psi/lib.rs:59-63`）

- 收：`x`。回：誤差函數 erf(x)。
- 步驟：a = |x| · √2（`psi/lib.rs:60`）。a < 5.5 時 `v = 2 · centre(a)`；否則 `v = 1 − 2 · tail(a)`（`psi/lib.rs:61`）。x < 0 回 −v，否則回 v（`psi/lib.rs:62`）。

**`erfinv(y)`**（`psi/lib.rs:66-86`）

- 收：`y`。回：erf 的反函數值。
- 分支與步驟：
  - y 不在 (−1, 1) 之內：y = 1 回正無限大，y = −1 回負無限大，其餘回 NaN（`psi/lib.rs:67-69`）。
  - y = 0 直接回 0（`psi/lib.rs:70-72`）。
  - 先用一個封閉近似式當起點（近似式的出處名稱寫在 `psi/lib.rs:65`；係數 0.147 在 `psi/lib.rs:73`；算式在 `psi/lib.rs:74-77`）。
  - 再做牛頓法修正，最多 6 步（`psi/lib.rs:78`）：每步算 `dx`（`psi/lib.rs:79`），`x` 減掉它（`psi/lib.rs:80`）；`|dx| ≤ 1e-16 · |x|` 就提早停（`psi/lib.rs:81-83`）。
- 公式（`psi/lib.rs:73-80`）：

```
起點   ln1 = ln(1 − y²)        t = 2 / (π · 0.147) + ln1 / 2
       x0  = sign(y) · √( √( t² − ln1 / 0.147 ) − t )
每步   dx  = ( erf(x) − y ) / ( (2/√π) · exp(−x²) )        x ← x − dx
```

**`linspace(start, stop, num)`**（`psi/lib.rs:89-94`）

- 收：起點、終點（`f64`）、點數（`usize`，無號整數）。回：長度 `num` 的 `Vec<f64>`（可變長度的浮點數陣列）。
- 步驟：`step = (stop − start) / (num − 1)`（`psi/lib.rs:90`）；第 i 點 = `i · step + start`（`psi/lib.rs:91`）；最後一點直接設成 `stop`（`psi/lib.rs:92`）。
- 註解說這是照 `np.linspace` 的算法寫的（`psi/lib.rs:88`）。

**`marginal_lapse(lapse)`**（`psi/lib.rs:96-98`）

- 收：整體的亂答率 `lapse`（lapse＝不看刺激亂答的比例）。回：單一維度的亂答率。
- 公式（`psi/lib.rs:97`）：

```
δ  =  1 − √(1 − lapse)
```

**`beta_range(lo, hi, steps, lapse)`**（`psi/lib.rs:101-106`）

- 收：刺激範圍的下限 `lo`、上限 `hi`（刺激單位）、格點數 `steps`（這裡是 `f64`）、整體亂答率。
- 回：長度 2 的陣列 `[β 最小值, β 最大值]`。
- 步驟：算 δ（`psi/lib.rs:102`）；算範圍中點（`psi/lib.rs:103`）；算 `top`（`psi/lib.rs:104`）；回 `[top / steps, top]`（`psi/lib.rs:105`）。
- 公式（`psi/lib.rs:102-105`）：

```
m    =  1 − √(1 − lapse)
top  =  ( (lo + hi)/2 − lo ) / ( √2 · erfinv( (2·(0.99 − m/2) − m) / (1 − m) − 1 ) )
回傳    [ top / steps ,  top ]
```

### 1.3 `struct Psi`：一個維度的 Psi 物件（`psi/lib.rs:108-122`）

下表的 A、B、X 分別是 α 格點數、β 格點數、刺激格點數。

| 欄位 | 型別／長度 | 意思 | 行 |
|---|---|---|---|
| `x` | `Vec<f64>`，X 個 | 刺激格點：所有可以出的候選水準（刺激單位） | `psi/lib.rs:109` |
| `alpha` | `Vec<f64>`，A 個 | α 格點。α 是心理計量曲線的位置（`AGRT.py:124` 的註解稱它為判斷門檻） | `psi/lib.rs:110` |
| `beta` | `Vec<f64>`，B 個 | β 格點。β 是曲線的寬度（`AGRT.py:125` 的註解稱它為知覺分布的標準差） | `psi/lib.rs:111` |
| `delta` | `f64` | 單一維度的亂答率 δ | `psi/lib.rs:112` |
| `prior` | `Vec<f64>`，A·B 個 | 目前對每一組 (α, β) 的機率。一開始是先驗（還沒看資料時的信念）；每收一個答案就換成後驗（看了資料之後的信念）。索引是 `a · B + b`（`psi/lib.rs:219`） | `psi/lib.rs:113` |
| `lik0` | `Vec<f64>`，A·B·X 個 | 概似表：在某組 (α, β) 與某個水準 x 之下，答 0 的機率。索引是 `(a · B + b) · X + k`（`psi/lib.rs:114`） | `psi/lib.rs:115` |
| `pr0`、`pr1` | `Vec<f64>`，各 X 個 | 以目前的 `prior` 加權後，每個水準答 0／答 1 的機率。只在模組內部用（沒有 `pub`） | `psi/lib.rs:116-117` |
| `expected_entropy` | `Vec<f64>`，X 個 | 每個候選水準的期望熵（熵＝不確定程度；愈小代表出這一題之後對 (α, β) 愈確定） | `psi/lib.rs:118` |
| `next_index` | `usize` | 下一題要出的水準在 `x` 裡的索引 | `psi/lib.rs:119` |
| `n_ties` | `u32` | 有幾次是靠「平手規則」決定的 | `psi/lib.rs:120` |
| `n_updates` | `u32` | 收過幾個答案 | `psi/lib.rs:121` |

### 1.4 `Psi::new`：建立物件（`psi/lib.rs:126-147`）

- 收：`x`、`alpha`、`beta` 各一對 `[下限, 上限]`（`[f64; 2]`）；三個格點數 `x_steps`、`a_steps`、`b_steps`（`usize`）；`delta`（`f64`）（`psi/lib.rs:126`）。
- 回：一個 `Psi`。
- 步驟：
  1. 三個格點都用 `linspace` 做成等距（`psi/lib.rs:127-129`）。
  2. `prior` 設成均勻：每格 1 ÷ (A·B)（`psi/lib.rs:131`）。
  3. 配出 A·B·X 個位置的 `lik0`（`psi/lib.rs:132`）。
  4. 三層迴圈（α、β、x；`psi/lib.rs:134-142`）填概似表，每格一個 `norm_cdf`（`psi/lib.rs:139`）。
  5. 組出結構，`pr0`、`pr1`、`expected_entropy` 先填 0，三個計數器為 0（`psi/lib.rs:143-144`）。
  6. 最後呼叫一次 `update(None, None)`（`psi/lib.rs:145`）。所以物件一建好，`next_index` 就已經是第一題的水準（推論）。
- 模型（`psi/lib.rs:139`；`AGRT.py:133` 是同一條式子）：

```
P(r = 0 | α, β, x)  =  δ/2 + (1 − δ) · Φ( (α − x) / β )
P(r = 1 | α, β, x)  =  1 − P(r = 0 | α, β, x)
```

- 從這條式子看，x 愈大，答 1 的機率愈高，範圍在 δ/2 到 1 − δ/2 之間（推論）。
- 表的大小：格點數都是 100 時（檔內測試用的數字，`psi/lib.rs:362`），表有 100 × 100 × 100 = 一百萬個數（推論：乘法）。

### 1.5 `Psi::update`：收一個答案、算後驗、挑下一題（`psi/lib.rs:151-210`）

- 收：
  - `response`：`Some(0)`、`Some(1)`，或 `None`（只在物件剛建立時；`psi/lib.rs:149-150`）。
  - `forced`：實際出的水準的索引。重播一場已記錄的資料時用；`None` 表示就是物件自己提的那一題（`psi/lib.rs:150`）。
- 回：沒有回傳值；結果寫在物件的欄位裡。
- 步驟一，更新後驗（只有 `response` 有值時才做；`psi/lib.rs:153-161`）：
  1. 決定這一題的水準索引 k：有 `forced` 用它，否則用 `next_index`（`psi/lib.rs:154`）。
  2. 取出上一輪算好的 P(r | x_k)：答 0 取 `pr0[k]`，否則取 `pr1[k]`（`psi/lib.rs:155`）。
  3. 對每一組 (α, β)：`prior` 乘上這個答案的概似，再除以 P(r | x_k)（`psi/lib.rs:156-159`）。
  4. `n_updates` 加 1（`psi/lib.rs:160`）。
  - 程式只分「等於 0」與「其他」：不是 0 的值一律當成答 1（`psi/lib.rs:155`、`psi/lib.rs:158`）。
- 步驟二，重算每個水準的答題機率（`psi/lib.rs:163-172`）：`pr0`、`pr1` 清成 0（`psi/lib.rs:163-164`），再對所有 (α, β) 與所有 x 累加（`psi/lib.rs:165-172`）。
- 步驟三，算「假如出 x、得到答案 r」之後的熵（`psi/lib.rs:174-190`）：
  - 機率為 0 的 (α, β) 整組跳過（`psi/lib.rs:177-179`）。
  - 對每個 x 算兩個假想後驗 `q0`、`q1`（`psi/lib.rs:182`）。
  - 只有 q > 0 才把 `q · log10(q)` 加進去（`psi/lib.rs:183-188`）；q = 0 的項當作 0（`psi/lib.rs:173`）。
- 步驟四，期望熵與最小值（`psi/lib.rs:192-198`）：每個 x 算一個期望熵（`psi/lib.rs:194`），同時記下最小值（`psi/lib.rs:195-197`）。
- 步驟五，挑下一題（`psi/lib.rs:199-209`）：
  - 從頭掃到尾，凡是期望熵 ≤ 最小值 + `TIE_TOL` 的都算候選，`best` 一路被後面的蓋掉，所以最後留下的是索引最大的那個（`psi/lib.rs:200-205`）。
  - 候選超過一個，`n_ties` 加 1（`psi/lib.rs:206-208`）。
  - `next_index = best`（`psi/lib.rs:209`）。
- 公式（`psi/lib.rs:158`、`psi/lib.rs:169-170`、`psi/lib.rs:182-187`、`psi/lib.rs:194`、`psi/lib.rs:201`）：

```
後驗        p(α,β)  ←  p(α,β) · P(r | α,β,x_k) / P(r | x_k)
答題機率    P(r | x)  =  ∑ over (α,β) of  P(r | α,β,x) · p(α,β)
假想後驗    q_r(α,β; x)  =  p(α,β) · P(r | α,β,x) / P(r | x)
熵          H(x, r)  =  − ∑ over (α,β) of  q_r · log10(q_r)
期望熵      E[H(x)]  =  H(x,0) · P(0 | x) + H(x,1) · P(1 | x)
下一題      k*  =  滿足 E[H(x_k)] ≤ min E[H] + 1e-12 的最大 k
```

- 和 `AGRT.py` 唯一刻意不同的地方就是最後一行：`AGRT.py:157` 用 `np.argmin`；這裡在平手時取索引最大的（`psi.js:31-33`、`psi/lib.rs:191`）。

### 1.6 `Psi::estimate_lambda`：讀出 α 與 β 的估計（`psi/lib.rs:213-227`）

- 收：沒有參數。回：`[α 的後驗平均, β 的後驗平均]`（`[f64; 2]`，刺激單位）。
- 步驟：外層對 α 迴圈、內層對 β 迴圈（`psi/lib.rs:216-218`）；內層把 `alpha[a] · p` 與 `beta[b] · p` 各自加起來（`psi/lib.rs:219-221`）；內層的和再加進外層的總和（`psi/lib.rs:223-224`）。
- 公式（`psi/lib.rs:219-224`）：

```
α 估計  =  ∑ over a ( ∑ over b  α[a] · p(a,b) )
β 估計  =  ∑ over a ( ∑ over b  β[b] · p(a,b) )
```

- 「lambda」是程式裡對 (α, β) 這一對的稱呼（`psi/lib.rs:212`）。

### 1.7 `Psi::estimate_threshold`：讀出兩個水準（`psi/lib.rs:230-234`）

- 收：`thresh`（目標正確率，0 到 1）、`lam`（`[α, β]`）。回：`[低水準, 高水準]`（刺激單位；`psi/lib.rs:229`）。
- 步驟：先取 `s = √thresh`（`psi/lib.rs:231`），再各算一次 `erfinv`（`psi/lib.rs:232-233`）。
- 公式（`psi/lib.rs:231-233`；`AGRT.py:170-171` 是同一條式子）：

```
s     =  √thresh
low   =  α − β · √2 · erfinv( (2·s − δ) / (1 − δ) − 1 )
high  =  α − β · √2 · erfinv( (2·(1 − s) − δ) / (1 − δ) − 1 )
```

- 把 1.4 的模型反過來解：`low` 是「答 0 的機率 = s」的水準，`high` 是「答 0 的機率 = 1 − s」的水準（推論）。
- 開根號在函式「裡面」。呼叫端已經先開過一次根號（`psi.js:124`；實驗室是 `AGRT.py:406`），所以每個維度實際的目標是整體正確率的四次方根。這是照實驗室程式原樣重現，沒有更正（`psi.js:86-88`）。

### 1.8 給 JavaScript 呼叫的入口（`psi/lib.rs:237-342`）

先說三個名詞：

- 匯出函式：加了 `#[unsafe(no_mangle)]` 與 `extern "C"` 的函式，名字原樣出現在編好的模組裡，JavaScript 可以直接呼叫（例：`psi/lib.rs:251-252`）。
- 指標（pointer）：模組記憶體裡的一個位置，就是一個整數（從記憶體開頭算起的位元組數）。
- 代號（handle）：這裡是物件在清單裡的編號。

模組內的兩個全域變數：

- `OBJECTS`：存放所有 `Psi` 物件的清單（`psi/lib.rs:239`）。
- `SCRATCH`：兩個 `f64` 的暫存格，用來一次回傳兩個數（`psi/lib.rs:240`）。

兩個內部小函式：

- `objects()`：取得 `OBJECTS`（`psi/lib.rs:242-245`）。註解說明只有一個執行緒，模組不會同時被進入兩次（`psi/lib.rs:243`）。
- `obj(h)`：用代號取出一個物件（`psi/lib.rs:247-249`）。

匯出函式一覽：

| 名稱 | 收 | 回 | 做什麼 | 行 |
|---|---|---|---|---|
| `psi_new` | 六個 `f64`（x、α、β 的下限與上限）、三個 `u32`（三個格點數）、一個 `f64`（δ） | `u32` 代號 | 呼叫 `Psi::new`，放進 `OBJECTS`，回它的編號 | `psi/lib.rs:252-257` |
| `psi_update` | 代號、`response`（`i32`）、`forced`（`i32`） | 無 | 負數換成 `None`，其餘換成 `Some`，再呼叫 `update`（`psi/lib.rs:259`、`psi/lib.rs:262`） | `psi/lib.rs:261-263` |
| `psi_next_index` | 代號 | `u32` | 回 `next_index` | `psi/lib.rs:266-268` |
| `psi_n_ties` | 代號 | `u32` | 回 `n_ties` | `psi/lib.rs:271-273` |
| `psi_n_updates` | 代號 | `u32` | 回 `n_updates` | `psi/lib.rs:276-278` |
| `psi_delta` | 代號 | `f64` | 回 `delta` | `psi/lib.rs:281-283` |
| `psi_array_ptr` | 代號、`which`（`u32`） | 指標 | 回某個陣列的位置。0 = `x`，1 = `alpha`，2 = `beta`，3 = `prior`，4 = `expected_entropy`，其他數字 = `lik0`（`psi/lib.rs:285`、`psi/lib.rs:289`） | `psi/lib.rs:287-290` |
| `psi_array_len` | 代號、`which` | `u32` | 回同一個陣列的長度（幾個 `f64`） | `psi/lib.rs:293-296` |
| `psi_pair_ptr` | 無 | 指標 | 回 `SCRATCH` 的位置 | `psi/lib.rs:300-302` |
| `psi_estimate_lambda` | 代號 | 無 | 把 `estimate_lambda` 的兩個數寫進 `SCRATCH` | `psi/lib.rs:305-307` |
| `psi_estimate_threshold` | 代號、`thresh`、`alpha`、`beta`（`f64`） | 無 | 把 `estimate_threshold` 的兩個數寫進 `SCRATCH` | `psi/lib.rs:310-312` |
| `psi_beta_range` | `lo`、`hi`、`steps`、`lapse`（`f64`） | 無 | 把 `beta_range` 的兩個數寫進 `SCRATCH` | `psi/lib.rs:315-317` |
| `psi_norm_cdf`、`psi_erf`、`psi_erfinv`、`psi_marginal_lapse` | 一個 `f64` | `f64` | 直接轉呼叫 1.2 的同名函式 | `psi/lib.rs:320-322`、`psi/lib.rs:325-327`、`psi/lib.rs:330-332`、`psi/lib.rs:335-337` |
| `psi_sqrt` | 一個 `f64` | `f64` | 模組自己的開根號 | `psi/lib.rs:340-342` |

- 沒有任何匯出函式會把物件從 `OBJECTS` 移走；整個檔只有 `psi/lib.rs:255` 一處往清單加東西。所以物件會一直留到頁面關掉（推論）。

### 1.9 檔內的單元測試（`psi/lib.rs:344-371`）

用 `cargo test` 才會跑；這次沒有跑。

- `normal_cdf_and_its_inverse`（`psi/lib.rs:349-356`）：Φ(0) = 0.5；Φ(1.96…) 與 0.975 的差小於 2e-15；Φ(−6) 與已知值的相對差小於 1e-12；五個 y 值的 `erf(erfinv(y))` 回到 y（差小於 1e-15）。
- `the_first_proposal_is_the_tie_rule_and_the_posterior_stays_a_distribution`（`psi/lib.rs:359-370`）：範圍 ±24、格點各 100 時，第一題索引是 50、`n_ties` 是 1（`psi/lib.rs:363`）；收 7 個答案後 `prior` 加總仍是 1、`n_updates` 是 7（`psi/lib.rs:367`）；估計值落在格點範圍內（`psi/lib.rs:369`）。

### 1.10 和 `AGRT.py` 的對應

| Rust | Python 原版 |
|---|---|
| `Psi::new` 的格點（`psi/lib.rs:127-129`） | `agrtPsiObject.__init__` 的 `np.linspace`（`AGRT.py:86`、`AGRT.py:91-92`） |
| 均勻先驗（`psi/lib.rs:131`） | `AGRT.py:109-110` |
| 概似表（`psi/lib.rs:134-142`） | `AGRT.py:133` |
| `Psi::update`（`psi/lib.rs:151-210`） | `agrtPsiObject.update`（`AGRT.py:140-158`） |
| `Psi::estimate_lambda`（`psi/lib.rs:213-227`） | `estimateLambda`（`AGRT.py:160-161`） |
| `Psi::estimate_threshold`（`psi/lib.rs:230-234`） | `estimateThreshold`（`AGRT.py:163-171`） |
| `marginal_lapse`（`psi/lib.rs:96-98`） | `AGRTHandler.__init__` 的 `AGRT.py:288` |
| `beta_range`（`psi/lib.rs:101-106`） | `AGRT.py:295`（上限）、`AGRT.py:298`（下限 = 上限 ÷ 格點數） |
| 建好後先 `update(None)`（`psi/lib.rs:145`） | `AGRT.py:311`、`AGRT.py:316` |

- Rust 只做了等距格點；`AGRT.py:87-88` 的對數格點（`stepType='log'`）沒有移植。`psi.js:59-60` 寫明對應的是 `'lin'`、沒有給先驗（均勻）的情形。

### 1.11 `psi/Cargo.toml`

- 套件名 `grt_psi`（`psi/Cargo.toml:2`）；編出來的檔名因此是 `grt_psi.wasm`（`online/build_wasm.py:25`）。
- 產出兩種：`cdylib`（給 WebAssembly）與 `rlib`（一般 Rust 函式庫）（`psi/Cargo.toml:10`）。
- 唯一的相依套件是 `libm`（`psi/Cargo.toml:14`）；註解說明用途是讓 `exp`、`log`、`log10` 在每個瀏覽器都是同一份程式（`psi/Cargo.toml:13`）。
- 發行版設定：最高最佳化、整體連結最佳化、單一編譯單元、出錯時直接中止（`psi/Cargo.toml:17-20`）。

---

## 2. `fit/lib.rs`：SFT 校準擬合

### 2.1 檔頭與常數

- 檔頭註解（`fit/lib.rs:1-30`）寫了：
  - 實驗室在校準題之後做什麼：擬合對數常態賽跑模型，再從後驗讀出兩個點（`fit/lib.rs:3-6`）。
  - 這個檔是同一個模型手寫成「對數機率與梯度」，加上同一個取樣器函式庫（`fit/lib.rs:7-8`）。
  - 模型（`fit/lib.rs:12-16`）、先驗（`fit/lib.rs:20-23`）、取樣器實際處理的七個數（`fit/lib.rs:25-26`）。
  - 一個刻意和 PyMC 不同的地方：存活機率極小時，這裡的對數值仍是有限數（`fit/lib.rs:28-30`）。
- 名詞：
  - 取樣器（sampler）：從後驗分布抽出很多組參數值的程式。這裡用的是 NUTS 這一種。
  - 梯度（gradient）：對數機率對每個參數的斜率；NUTS 每一步都要用。
- 常數：
  - `DIM = 7`：參數個數（`fit/lib.rs:38`）。
  - `LN_2PI`：ln(2π)（`fit/lib.rs:39`）。
  - `SQRT_2`：√2（`fit/lib.rs:40`）。
  - `TAIL = 25.0`：標準化值超過這個數，就改用級數算尾端（`fit/lib.rs:41-43`）。

### 2.2 `struct Model`：資料（`fit/lib.rs:47-52`）

| 欄位 | 型別／長度 | 意思 | 行 |
|---|---|---|---|
| `x` | `Vec<f64>`，n 題 | 每一題的刺激強度，模型單位（`fit/lib.rs:10`） | `fit/lib.rs:48` |
| `rt` | `Vec<f64>`，n 題 | 反應時間，秒（`fit/lib.rs:10`） | `fit/lib.rs:49` |
| `k` | `Vec<f64>`，n 題 | 2 · 答對與否 − 1：答對是 +1，答錯是 −1 | `fit/lib.rs:50` |
| `min_rt` | `f64` | 這批資料裡最短的反應時間 | `fit/lib.rs:51` |

- 模型單位怎麼來：由 JavaScript 那邊先換算，顏色除以 10，聲音不變（`sft_fit.js:27`、`sft_fit.js:33`）。Rust 這邊不做單位換算。

### 2.3 `NotFinite`：錯誤型別（`fit/lib.rs:54-66`）

- 一個沒有內容的結構，代表「這個點的對數機率不是有限數」（`fit/lib.rs:55-60`）。
- `is_recoverable` 回 `true`（`fit/lib.rs:63-65`）。註解說取樣器會把那一步當成一次發散然後繼續（`fit/lib.rs:64`）；取樣器實際怎麼處理是函式庫的行為，未讀。

### 2.4 兩個小函式

**`ln_q_and_hazard(w)`**（`fit/lib.rs:69-80`）

- 收：`w`，標準化後的值。回：兩個數 `(ln Q(w), h(w))`。Q 是標準常態的右尾機率；h 是 φ ÷ Q（`fit/lib.rs:68`）。
- 分支：
  - `w < 25`：用互補誤差函數算 Q（`fit/lib.rs:71`），算 φ（`fit/lib.rs:72`），回 `(ln Q, φ / Q)`（`fit/lib.rs:73`）。
  - 其餘：用四項的漸近級數（`fit/lib.rs:76-78`）。
- 公式（`fit/lib.rs:71-78`）：

```
w < 25 :   Q(w)  =  ½ · erfc( w / √2 )           φ(w)  =  exp( −w²/2 − ½·ln(2π) )
           回傳  ( ln Q ,  φ / Q )
w ≥ 25 :   ser   =  1 − 1/w² + 3/w⁴ − 15/w⁶
           回傳  ( −w²/2 − ½·ln(2π) − ln w + ln ser ,   w / ser )
```

**`sigmoid(u)`**（`fit/lib.rs:82-84`）

- 收一個數，回 1 ÷ (1 + exp(−u))，值在 0 到 1 之間。
- 分兩種寫法：u ≥ 0 用 `1 / (1 + exp(−u))`；u < 0 用 `exp(u) / (1 + exp(u))`（`fit/lib.rs:83`）。

### 2.5 `impl Model`

**`Model::new(x, rt, correct)`**（`fit/lib.rs:87-90`）

- 收：三個等長的 `f64` 切片（切片＝一段連續的陣列）。`correct` 的值是 0 或 1。
- 步驟：找出 `rt` 的最小值（`fit/lib.rs:88`）；複製 `x` 與 `rt`；把 `correct` 換成 `2c − 1`（`fit/lib.rs:89`）。

**`Model::constrain(th)`**（`fit/lib.rs:93-95`）

- 取樣器處理的是「不受限制」的七個數 `th`（任何實數都可以；`fit/lib.rs:25-26`）。這個函式把它們換回有意義範圍內的參數。
- 收：`th`，7 個 `f64`。回：`[mu, varZ, psi, slope, midpoint, L, b0]`（`fit/lib.rs:92`）。
- 換算（`fit/lib.rs:94`）：

| 位置 | 參數 | 換算 | 範圍（推論） | 意思 |
|---|---|---|---|---|
| 0 | `mu` | `th[0]` 原樣 | 任何實數 | 對數時間的平均位置 |
| 1 | `varZ` | exp(`th[1]`) | 大於 0 | 對數時間的標準差（`fit/lib.rs:18`） |
| 2 | `psi` | `min_rt` · sigmoid(`th[2]`) | 0 到最短反應時間之間 | 不屬於決策的固定時間，秒 |
| 3 | `slope` | exp(`th[3]`) | 大於 0 | 曲線的斜率 |
| 4 | `midpoint` | `th[4]` 原樣 | 任何實數 | 曲線的中點，模型單位 |
| 5 | `L` | exp(`th[5]`) | 大於 0 | 上限（`fit/lib.rs:4`） |
| 6 | `b0` | `th[6]` 原樣 | 任何實數 | 「一樣／不一樣」的判斷基準（`fit/lib.rs:4`） |

- 「意思」一欄裡沒有附行號的四列（mu、psi、slope、midpoint）是從 2.5 後面的模型式子讀出來的（推論）。

**`Model::init()`**（`fit/lib.rs:98-101`）

- 回：取樣的起點，7 個不受限制的數。
- 內容（`fit/lib.rs:99-100`）：`[1.0, ln 0.5, ln(0.3 / 0.7), 0.0, x 的平均, ln 10, −0.5]`。
- 換回參數就是 mu = 1、varZ = 0.5、psi = 0.3 · 最短反應時間、slope = 1、midpoint = x 的平均、L = 10、b0 = −0.5（推論：把上一行代進 `constrain`）。這些數和 `models_v2.py:98-100`、`models_v2.py:107`、`models_v2.py:110`、`models_v2.py:112`、`models_v2.py:115` 的起始值相同；L 的 10 來自 `models.py:43`。

**`Model::logp_grad(th, g)`**（`fit/lib.rs:104-154`）

- 收：`th`（7 個不受限制的數）、`g`（7 格的輸出陣列）。
- 回：對數後驗機率（`f64`）；同時把梯度寫進 `g`（`fit/lib.rs:103`）。
- 第一段，先驗與換變數的補償項（`fit/lib.rs:108-123`）。「換變數的補償項」是因為取樣器看的是 `th` 而不是參數本身，機率密度要多加一項（數學上叫 Jacobian 的對數）。

| 參數 | 先驗 | 加進對數機率的式子 | 梯度（對 `th` 的那一格） | 行 |
|---|---|---|---|---|
| `mu` | N(0, 1) | −½·ln(2π) − ½·mu² | −mu | `fit/lib.rs:109-110` |
| `varZ` | InvGamma(1, 0.1) | ln 0.1 − 2·`th[1]` − 0.1/varZ，再加 `th[1]` | −1 + 0.1/varZ | `fit/lib.rs:111-112` |
| `psi` | U(0, 最短反應時間) | ln(sg) + ln(1 − sg)，sg = sigmoid(`th[2]`) | 1 − 2·sg | `fit/lib.rs:113-114` |
| `slope` | HalfNormal(2) | ½·ln(2/π) − ln 2 − ½·slope²/4，再加 `th[3]` | −slope²/4 + 1 | `fit/lib.rs:115-117` |
| `midpoint` | N(0, 2) | −½·ln(2π) − ln 2 − ½·mid²/4 | −mid/4 | `fit/lib.rs:118-119` |
| `L` | HalfNormal(10) | ½·ln(2/π) − ln 10 − ½·L²/100，再加 `th[5]` | −L²/100 + 1 | `fit/lib.rs:120-121` |
| `b0` | N(0, 2) | −½·ln(2π) − ln 2 − ½·b0²/4 | −b0/4 | `fit/lib.rs:122-123` |

  - `psi` 那一列：均勻先驗的 −ln m 和補償項的 +ln m 互相抵消，只剩兩個 ln（`fit/lib.rs:113` 的註解）。
  - `half_normal(v, sd)` 是函式裡面定義的小算式（`fit/lib.rs:115`）。
- 第二段，逐題的概似（`fit/lib.rs:126-145`）。先備好七個累加器（`fit/lib.rs:126`），然後對每一題（`fit/lib.rs:127`）：
  1. 取出這一題的 x 與 k（`fit/lib.rs:128`）。
  2. `t = rt − psi`，`lt = ln t`（`fit/lib.rs:129-130`）。
  3. `gl = sigmoid(slope · (x − mid))`（`fit/lib.rs:131`）。
  4. `d = b0 + 0.5 · L · gl`（`fit/lib.rs:132`）。
  5. 贏的累積器的標準化值 `a`（`fit/lib.rs:133`）；輸的累積器的標準化值 `w`（`fit/lib.rs:134`）。
  6. 用 `ln_q_and_hazard(w)` 取 `ln_q` 與 `h`（`fit/lib.rs:135`）。
  7. 把這一題的對數概似加進總和（`fit/lib.rs:136`）。
  8. 累加七個導數（`fit/lib.rs:137-144`）。
- 模型（`fit/lib.rs:129-136`；s 就是 varZ）：

```
t    =  rt − psi                          lt  =  ln t
gl   =  logistic( slope · (x − midpoint) )
d    =  b0 + ½ · L · gl
a    =  ( lt − (mu − d·k) ) / s           贏的累積器
w    =  ( lt − (mu + d·k) ) / s           輸的累積器
這一題的對數概似  =  − lt − ln s − ½·ln(2π) − ½·a²  +  ln Q(w)
```

  - 前四項是對數常態的密度（贏的那個在時間 t 到達）；最後一項是輸的那個到時間 t 還沒到達的機率（`fit/lib.rs:15`）。
  - 「賽跑」的意思：兩個累積器各自往門檻累積，先到的決定答案。答對（k = +1）時贏的那個平均位置是 mu − d，答錯時是 mu + d（推論：把 k 代進 `fit/lib.rs:133-134`）。
- 每一題的導數（先對參數本身；`fit/lib.rs:137-144`）：

| 對誰 | 式子 | 行 |
|---|---|---|
| d（中間量） | `d_d` = k · (h − a) / s | `fit/lib.rs:137` |
| mu | (a + h) / s | `fit/lib.rs:138` |
| s（varZ） | (−1 + a² + h·w) / s | `fit/lib.rs:139` |
| psi | (1 + (a + h)/s) / t | `fit/lib.rs:140` |
| b0 | `d_d` | `fit/lib.rs:141` |
| L | `d_d` · ½ · gl | `fit/lib.rs:142` |
| slope | `d_d` · ½ · L · gl · (1 − gl) · (x − mid) | `fit/lib.rs:143` |
| midpoint | −`d_d` · ½ · L · gl · (1 − gl) · slope | `fit/lib.rs:144` |

- 第三段，換成對 `th` 的梯度並加到 `g`（`fit/lib.rs:146-152`）：
  - `mu`、`midpoint`、`b0` 直接加（`fit/lib.rs:146`、`fit/lib.rs:150`、`fit/lib.rs:152`）。
  - `varZ`、`slope`、`L` 各乘上自己（指數換算的導數；`fit/lib.rs:147`、`fit/lib.rs:149`、`fit/lib.rs:151`）。
  - `psi` 乘上 `min_rt · sg · (1 − sg)`（`fit/lib.rs:148`）。
- 最後回傳 `lp`（`fit/lib.rs:153`）。
- 程式沒有另外檢查 t 是否大於 0。`psi` 由 `constrain` 保證小於最短反應時間（推論）；萬一結果不是有限數，由 2.6 的 `logp` 擋下。

### 2.6 接取樣器的兩個介面（`fit/lib.rs:157-180`）

nuts-rs 要求使用者提供幾個固定名字的函式（Rust 稱為 trait）。這兩段就是在提供它們；函式庫拿到之後怎麼用，未讀。

- `HasDims`（`fit/lib.rs:157-161`）：回一個對照表，只有一筆 `"unconstrained_parameter" → 7`（`fit/lib.rs:159`）。
- `CpuLogpFunc`（`fit/lib.rs:163-180`）：
  - 三個型別設定：錯誤型別是 `NotFinite`，另外兩個是空型別與 `Vec<f64>`（`fit/lib.rs:164-166`）。
  - `dim()` 回 7（`fit/lib.rs:168-170`）。
  - `logp(position, gradient)`（`fit/lib.rs:172-175`）：呼叫 `logp_grad`；對數機率與七個梯度都是有限數才回 `Ok`，否則回 `Err(NotFinite)`（`fit/lib.rs:174`）。
  - `expand_vector`（`fit/lib.rs:177-179`）：把收到的陣列原樣複製後回傳。

### 2.7 `FitSettings`、`Fit` 與 `sample`

**`struct FitSettings`**（`fit/lib.rs:184-190`）

| 欄位 | 型別 | 意思 |
|---|---|---|
| `tune` | `u64` | 暖身步數（取樣器用來調整步長，不保留） |
| `draws` | `u64` | 每條鏈保留幾筆抽樣 |
| `chains` | `u64` | 幾條鏈（鏈＝一次獨立的取樣過程） |
| `target_accept` | `f64` | 目標接受率 |
| `seed` | `u64` | 亂數種子 |

**`struct Fit`**（`fit/lib.rs:192-199`）

| 欄位 | 型別 | 意思 | 行 |
|---|---|---|---|
| `draws` | `Vec<f64>` | 抽樣結果，已換回參數本身。每筆 7 個數，順序同 `constrain`；一條鏈接著一條鏈排 | `fit/lib.rs:193-194` |
| `chains` | `usize` | 鏈數 | `fit/lib.rs:195` |
| `draws_per_chain` | `usize` | 每條鏈保留的筆數 | `fit/lib.rs:196` |
| `divergences` | `u64` | 發散次數（取樣器在某一步走壞的次數） | `fit/lib.rs:197` |
| `gradient_evals` | `u64` | 累計的步數 | `fit/lib.rs:198` |

**`sample(model, cfg)`**（`fit/lib.rs:203-240`）

- 收：`Model` 與 `FitSettings`。回：成功是 `Fit`，失敗是一段錯誤文字（`fit/lib.rs:203`）。
- 步驟：
  1. 建立取樣器設定 `DiagNutsSettings`：填入暖身步數、保留筆數、鏈數、種子；其餘用函式庫的預設值（`fit/lib.rs:204`）。預設值是什麼，未讀。
  2. 把目標接受率設成 `cfg.target_accept`（`fit/lib.rs:205`）。
  3. 準備空的 `Fit`，先配好 `chains · draws · 7` 個數的空間（`fit/lib.rs:206-207`）。
  4. 一條鏈接著一條鏈跑（`fit/lib.rs:208`）；註解說瀏覽器分頁在這裡只有一個執行緒（`fit/lib.rs:201`）。每條鏈：
     - 建立這條鏈自己的亂數產生器，種子是 `seed + 1000003 · (鏈的編號 + 1)`（`fit/lib.rs:209`）。
     - 找起點（`fit/lib.rs:210-227`）：從 `init()` 出發（`fit/lib.rs:210`）；七個數各加一個 −1 到 1 之間的均勻亂數（`fit/lib.rs:214-217`）；算一次對數機率與梯度（`fit/lib.rs:218`）；全部是有限數就採用並跳出（`fit/lib.rs:219-222`）；否則再試（`fit/lib.rs:223`）；失敗超過 100 次就回錯誤「找不到對數機率有限的起點」（`fit/lib.rs:224-226`）。
     - 用設定建立一條鏈（`fit/lib.rs:228`），把起點交給它（`fit/lib.rs:229`）。
     - 抽 `tune + draws` 次（`fit/lib.rs:230`）。每次：取回位置與進度資訊（`fit/lib.rs:231`）；把這次的步數加進 `gradient_evals`（`fit/lib.rs:232`）；如果不是暖身階段（`fit/lib.rs:233`），把發散記進 `divergences`（`fit/lib.rs:234`），並把位置用 `constrain` 換回參數後接到 `draws` 後面（`fit/lib.rs:235`）。
  5. 回傳 `Fit`（`fit/lib.rs:239`）。
- 讀得到的兩個細節：
  - `gradient_evals` 暖身與保留階段都算；`divergences` 只算保留階段（`fit/lib.rs:232-234`）。
  - 建立鏈或抽樣時函式庫回報錯誤，整個函式就回那段錯誤文字（`fit/lib.rs:228-231` 的三個 `map_err`）。

### 2.8 從抽樣讀出結果

**`percentile(sorted, q)`**（`fit/lib.rs:245-253`）

- 收：已排序的切片、百分位 `q`（0 到 100）。回：一個數；切片是空的就回 NaN（`fit/lib.rs:246-248`）。
- 公式（線性內插；`fit/lib.rs:249-252`）：

```
pos  =  q/100 · (N − 1)        lo  =  floor(pos)        hi  =  min(lo + 1, N − 1)
值   =  v[lo] + ( v[hi] − v[lo] ) · ( pos − lo )
```

**`finite_sorted(v)`**（`fit/lib.rs:255-259`）：只留有限數（`fit/lib.rs:256`），由小到大排序（`fit/lib.rs:257`）。

**`median(v)`**（`fit/lib.rs:261-263`）：先 `finite_sorted`，再取第 50 百分位。

**`split_rhat(draws, col, chains, per_chain)`**（`fit/lib.rs:266-285`）

- R-hat 是檢查「幾條鏈有沒有抽到同一個分布」的指標，愈接近 1 愈好。這裡是把每條鏈切成前後兩半來比的簡單版，沒有做名次轉換（`fit/lib.rs:265`）。
- 收：全部抽樣、要算第幾個參數（`col`）、鏈數、每條鏈筆數。回：一個數。
- 步驟：
  1. `half = per_chain ÷ 2`（整數除法；`fit/lib.rs:267`）。`half < 2` 就回 NaN（`fit/lib.rs:268-270`）。
  2. 對每條鏈的前半與後半（`fit/lib.rs:272-273`）：取出那一段的值（`fit/lib.rs:274`），算平均（`fit/lib.rs:275-276`）與變異數（`fit/lib.rs:277`）。
  3. 算組間變異 B（`fit/lib.rs:281-282`）、組內變異 W（`fit/lib.rs:283`），回 R-hat（`fit/lib.rs:284`）。
- 公式（`fit/lib.rs:275-284`）：

```
n = half          組數 m = 2 · chains
每組    mean_g  =  平均        var_g  =  ∑ (v − mean_g)² / (n − 1)
B       =  n · ∑ (mean_g − 所有 mean_g 的平均)² / (m − 1)
W       =  所有 var_g 的平均
R-hat   =  √( ( (n − 1)/n · W + B/n ) / W )
```

- 每條鏈筆數是奇數時，最後一筆不會被用到（推論：整數除法）。

**`summarise(fit, plateau, min_rt)`**（`fit/lib.rs:290-312`）

- 收：`Fit`、`plateau`（高原比例，0 到 1）、`min_rt`。回：24 個數（`N_OUT = 24`，`fit/lib.rs:287`），全部是模型單位（`fit/lib.rs:289`）。
- 步驟：
  1. 筆數 n = `draws` 長度 ÷ 7（`fit/lib.rs:291`）；把七個參數各自抽成一欄（`fit/lib.rs:292-293`）。
  2. 每筆算 `A = ½ · L`（`fit/lib.rs:295`）。
  3. 每筆算 50% 點 `x50`（`fit/lib.rs:296-299`）：條件不成立就記 NaN（`fit/lib.rs:298`）。
  4. 每筆算高原點 `xpl`（`fit/lib.rs:300`）。
  5. `pack`：把一欄做成四個數 `[中位數, 第 5 百分位, 第 95 百分位, 無解比例]`（`fit/lib.rs:301-304`）。無解比例 = 1 − 有限的筆數 ÷ n（`fit/lib.rs:303`）。
  6. 對 `x50` 與 `xpl` 各做一次 `pack`（`fit/lib.rs:305`）。
  7. `frac_b0_ge0`：b0 ≥ 0 的筆數比例（`fit/lib.rs:306`）。
  8. `frac_never`：−b0 ≥ A 的筆數比例（`fit/lib.rs:307`）。
  9. `rhat`：七個參數各算 `split_rhat`，取最大（`fit/lib.rs:308`）。累計的起始值是 NaN；遇到 NaN 時 `f64::max` 怎麼取，是 Rust 標準函式庫的行為，這裡不展開。
  10. 依固定順序排成 24 個數（`fit/lib.rs:309-311`）。
- 公式（`fit/lib.rs:294-300`）：

```
A      =  ½ · L
frac   =  − b0 / A
x50    =  midpoint + ln( frac / (1 − frac) ) / slope            只在 0 < frac < 1 且 slope > 0；否則 NaN
xpl    =  midpoint + ln( plateau / (1 − plateau) ) / slope      只在 slope > 0；否則 NaN
```

  - `x50` 是 d = 0 的地方（推論：把 `fit/lib.rs:132` 的 d 設成 0 解 x）。`xpl` 是曲線到達上限的 `plateau` 比例的地方（推論）。
- 回傳的 24 格（`fit/lib.rs:309-311`），名稱取自 `sft_fit.js:29-31`：

| 位置 | 名稱 | 內容 |
|---|---|---|
| 0 | `status` | 固定 0 |
| 1 | `n_draws` | 抽樣筆數 n |
| 2 | `divergences` | 發散次數 |
| 3–6 | `x50_median`、`x50_q05`、`x50_q95`、`x50_unsolved` | 50% 點的中位數、第 5、第 95 百分位、無解比例 |
| 7–10 | `plateau_median`、`plateau_q05`、`plateau_q95`、`plateau_unsolved` | 高原點的同樣四個數 |
| 11–14 | `b0`、`slope`、`midpoint`、`A` | 各自的中位數 |
| 15–17 | `varZ`、`mu`、`psi` | 各自的中位數 |
| 18 | `frac_b0_ge0` | b0 ≥ 0 的比例 |
| 19 | `frac_never_50` | −b0 ≥ A 的比例 |
| 20 | `rhat_max` | 七個 R-hat 的最大值 |
| 21 | `min_rt` | 最短反應時間 |
| 22 | `gradient_evals` | 累計步數 |
| 23 | `dim` | 固定 7（參數個數） |

### 2.9 給 JavaScript 呼叫的入口（`fit/lib.rs:314-377`）

- 全域變數 `LAST_DRAWS`：最近一次成功擬合的全部抽樣（`fit/lib.rs:316`）。

| 名稱 | 收 | 回 | 做什麼 | 行 |
|---|---|---|---|---|
| `sft_alloc` | `n_f64`：要幾個 `f64` 的空間 | 指標 | 在模組記憶體裡配一塊空間，交給呼叫端管理（`fit/lib.rs:320-323`） | `fit/lib.rs:319-324` |
| `sft_free` | 指標、當初要的個數 | 無 | 把那塊空間還回去。指標必須來自 `sft_alloc`，個數要相同（`fit/lib.rs:326-327`） | `fit/lib.rs:329-331` |
| `sft_fit` | 三個輸入指標 `x`、`rt`、`correct`（各 n 個 `f64`）；`n`；`tune`、`draws`、`chains`（`u32`）；`target_accept`（`f64`）；`seed`（`u32`）；`plateau`（`f64`）；輸出指標 `out`（24 個 `f64`） | `i32`：0 成功，1 失敗 | 見下 | `fit/lib.rs:338-356` |
| `sft_draws_ptr` | 無 | 指標 | `LAST_DRAWS` 的位置 | `fit/lib.rs:360-362` |
| `sft_draws_len` | 無 | `usize` | `LAST_DRAWS` 有幾個 `f64`（不是幾筆抽樣；每筆 7 個，`fit/lib.rs:358`） | `fit/lib.rs:365-367` |
| `sft_logp` | `x`、`rt`、`correct` 指標與 `n`；`theta`（7 個）；`grad`（7 格輸出） | `f64` 對數機率 | 建一個 `Model`，呼叫 `logp_grad`；給比對用（`fit/lib.rs:369`） | `fit/lib.rs:373-377` |

`sft_fit` 的步驟：

1. 把指標與長度看成切片（`fit/lib.rs:340-341`）。
2. 建 `Model`（`fit/lib.rs:342`）與 `FitSettings`（`fit/lib.rs:343`）。
3. 呼叫 `sample`（`fit/lib.rs:344`）。
   - 成功：把 `summarise` 的 24 個數複製到 `out`（`fit/lib.rs:346`）；把抽樣存進 `LAST_DRAWS`（`fit/lib.rs:347`）；回 0（`fit/lib.rs:348`）。
   - 失敗：`out` 全部填 NaN（`fit/lib.rs:351`），第 0 格填 1（`fit/lib.rs:352`），回 1（`fit/lib.rs:353`）。這時 `LAST_DRAWS` 沒有被動到，仍是上一次成功的抽樣（推論）。

### 2.10 檔內的單元測試（`fit/lib.rs:379-427`）

用 `cargo test` 才會跑；這次沒有跑。

- `toy()`：12 題的小資料（`fit/lib.rs:383-388`）。
- `gradient_is_the_derivative_of_the_log_density`（`fit/lib.rs:391-406`）：三個點、七個參數，手寫梯度對數值差分（`fit/lib.rs:402-403`）。
- `the_tail_series_joins_the_exact_value`（`fit/lib.rs:409-417`）：w = 24.9、25.0、25.1、30.0 時，級數與精確值相接（`fit/lib.rs:410-415`）。
- `a_short_fit_runs_and_finds_finite_points`（`fit/lib.rs:420-426`）：2 條鏈各 300 + 300，抽樣長度是 2 · 300 · 7（`fit/lib.rs:423`），摘要的幾格是合理的有限數（`fit/lib.rs:425`）。

### 2.11 和 Python 原版的對應

| Rust | Python 原版 |
|---|---|
| 整體流程 | `adaptive_vawm_EN.py:345` 的 `fit_points`：`adaptive_vawm_EN.py:362` 擬合、`adaptive_vawm_EN.py:363` 找兩個點 |
| 先驗（`fit/lib.rs:109-123`） | `build_model`（`models_v2.py:76`）：`models_v2.py:98-100`、`models_v2.py:107`、`models_v2.py:110`、`models_v2.py:112`、`models_v2.py:115` |
| d 的式子（`fit/lib.rs:131-132`） | `models.py:67`（½·L·logistic）、`models_v2.py:120`、`models_v2.py:122`（加 b0） |
| 每題的對數概似（`fit/lib.rs:133-136`） | `race_logp`（`models_v2.py:27-38`） |
| 尾端的算法（`fit/lib.rs:69-80`） | `models_v2.py:37` 用 `log1mexp(logcdf)`；這裡刻意不同（`fit/lib.rs:28-30`） |
| 起點（`fit/lib.rs:98-101`） | `build_model` 的 `initvals`（`models_v2.py:88`、`models_v2.py:96`） |
| `sample`（`fit/lib.rs:203-240`） | `fit_lnrm_v2` 裡的 `pm.sample`（`models_v2.py:68`）；設定值是 `SFT_WM_nochange_EN.py:41` 的 `FIT_KW` |
| `x50`、`xpl`（`fit/lib.rs:296-300`） | `find_points`（`salience.py:194`）：`salience.py:218-220` |
| `pack`（`fit/lib.rs:301-304`） | `_pack`（`salience.py:69`）：`salience.py:71`、`salience.py:77-78` |
| `frac_b0_ge0`、`frac_never`（`fit/lib.rs:306-307`） | `salience.py:221`、`salience.py:223` |
| 四個參數的中位數（`fit/lib.rs:310`） | `salience.py:227` |
| `varZ` 的中位數（`fit/lib.rs:310`） | `adaptive_vawm_EN.py:384` |
| `split_rhat`（`fit/lib.rs:266-285`） | `fit_points` 的回傳內容裡沒有 R-hat（`adaptive_vawm_EN.py:381-386`）；這是線上版多出來的檢查 |

- 「兩個中位數怎麼變成最後的 L 與 H」不在 Rust 裡，在 `sft_fit.js:40-69`，對應 `adaptive_vawm_EN.py:364-386`。

### 2.12 `fit/Cargo.toml`

- 套件名 `sft_fit`（`fit/Cargo.toml:2`）。
- 相依套件：`nuts-rs` 0.19.1，關掉預設功能（註解：瀏覽器裡沒有多執行緒；`fit/Cargo.toml:13-14`）；`nuts-storable` 0.3.0（`fit/Cargo.toml:15`）；`rand` 0.10（`fit/Cargo.toml:16`）；`libm` 0.2（`fit/Cargo.toml:18`）。
- 發行版設定和 Psi 模組相同（`fit/Cargo.toml:21-24`）。

---

## 3. `online/build_wasm.py`：怎麼編譯

- 用法兩種（`online/build_wasm.py:3-4`）：不加參數＝編譯並寫出結果；加 `--check`＝編譯後只和儲存庫裡的檔比對。
- 兩個工作寫在 `JOBS`（`online/build_wasm.py:25`）：

| 資料夾 | 編譯目標 | 產出檔名 | 為什麼用這個目標 |
|---|---|---|---|
| `grt_calib_psi_wasm` | `wasm32-unknown-unknown` | `grt_psi.wasm` | 只相依 libm，模組不需要外界提供任何函式（`online/build_wasm.py:10`） |
| `sft_fit_wasm` | `wasm32-wasip1` | `sft_fit.wasm` | 取樣器函式庫要用時鐘；用這個目標只需要外界提供四個小函式，由 `sft_fit.js` 給（`online/build_wasm.py:10-12`） |

- `build(crate, target, name)`（`online/build_wasm.py:28-32`）：在該資料夾執行 `cargo build --release --locked --target <目標>`（`online/build_wasm.py:30`），然後讀回 `target/<目標>/release/<檔名>` 的位元組（`online/build_wasm.py:31-32`）。`--locked` 表示相依版本照 `Cargo.lock`（`online/build_wasm.py:13`）。
- `psi_js_with(wasm)`（`online/build_wasm.py:35-42`）：
  1. 讀進 `psi.js` 全文（`online/build_wasm.py:36`）。
  2. 算模組的 SHA-256 檢查碼與 base64 文字（base64＝把位元組寫成一般文字的編碼；`online/build_wasm.py:37`）。
  3. 把 `const WASM_SHA256 = "…";` 與 `const WASM_B64 = "…";` 兩行換成新的（`online/build_wasm.py:38-39`）。
  4. 兩行不是各剛好出現一次，就中止並報錯（`online/build_wasm.py:40-41`）。
  5. 回傳新的全文（不寫檔；`online/build_wasm.py:42`）。
- 主程式（`online/build_wasm.py:45-66`）：
  1. 看有沒有 `--check`（`online/build_wasm.py:46`）；記下 `rustc` 版本（`online/build_wasm.py:47`）。
  2. 兩個模組都編譯（`online/build_wasm.py:48`）。
  3. 準備新的 `psi.js` 全文（`online/build_wasm.py:49`）與擬合模組的檢查碼文字（`online/build_wasm.py:51`）。
  4. `--check` 分支（`online/build_wasm.py:52-56`）：比對新的 `psi.js` 全文和現有的是否一字不差（`online/build_wasm.py:53`）；比對 `sft_fit.wasm` 是否存在且位元組相同（`online/build_wasm.py:54`）；印出兩個結果（`online/build_wasm.py:55`）；有任一個不同就記為失敗（`online/build_wasm.py:56`）。
  5. 一般分支（`online/build_wasm.py:57-65`）：寫 `psi.js`（`online/build_wasm.py:58-59`）、寫 `sft_fit.wasm`（`online/build_wasm.py:60-61`）、寫 `sft_fit.wasm.sha256`（`online/build_wasm.py:62-63`）、印出大小與檢查碼（`online/build_wasm.py:64-65`）。
  6. 結束碼：失敗是 1，其餘是 0（`online/build_wasm.py:66`）。
- 這支程式只寫三個檔：`online/grt_calib/psi.js`、`online/sft_fit_wasm/sft_fit.wasm`、`online/sft_fit_wasm/sft_fit.wasm.sha256`（`online/build_wasm.py:24`、`online/build_wasm.py:50`、`online/build_wasm.py:58-63`）。頁面實際載入的 `js/sft_fit_wasm.js` 是另一支產生器從 `sft_fit.wasm` 轉出來的（`online/make_sft_calib_stimuli.py:356`、`online/make_sft_calib_stimuli.py:366-370`）。
- 另一台機器編出來的位元組會不會相同，看它的 Rust 版本；`--check` 會告訴你（`online/build_wasm.py:13-14`）。

---

## 4. JavaScript 這一側：只看介面

### 4.1 `psi.js`

**載入**

- 模組的位元組以 base64 放在 `WASM_B64` 這一行（`psi.js:44`），檢查碼在 `psi.js:43`。
- `bytesOf` 把 base64 解回位元組（`psi.js:46-51`）。
- 先試同步建立模組（`psi.js:133`）；被瀏覽器拒絕時改用非同步（`psi.js:136`）。兩種都不給模組任何外部函式（第二個參數是空物件）。
- `GrtPsi.ready` 是一個 Promise（完成時才能繼續的約定）；模組還沒好就呼叫會丟錯（`psi.js:54`）。
- 沒有 WebAssembly 的瀏覽器：`ready` 直接是失敗（`psi.js:130`）。

**哪個 JS 函式呼叫哪個匯出函式**

| JS | 呼叫的匯出函式 | 資料怎麼傳 | 行 |
|---|---|---|---|
| `new Psi(cfg)` | `psi_new` | 只傳數字；回來的代號存在 `this.h` | `psi.js:61-66` |
| `psi.x`、`.alpha`、`.beta`、`.prior`、`.expectedEntropy`、`.lik0` | `psi_array_ptr`、`psi_array_len` | 用指標與長度，在模組記憶體上開一個 `Float64Array` 視窗；不複製 | `psi.js:56`、`psi.js:67`、`psi.js:95` |
| `psi.nextIntensityIndex` | `psi_next_index` | 回一個整數 | `psi.js:68` |
| `psi.nextIntensity` | `psi_next_index` | 再從 `x` 的視窗取那一格 | `psi.js:69` |
| `psi.nTies`、`psi.nUpdates` | `psi_n_ties`、`psi_n_updates` | 回一個整數 | `psi.js:70-71` |
| `psi.update(response, forcedIndex)` | `psi_update` | `null` 或沒給就傳 −1 | `psi.js:76-81` |
| `psi.estimateLambda()` | `psi_estimate_lambda`，再 `psi_pair_ptr` | 結果在模組的兩格暫存；JS 讀出後複製成一般陣列 | `psi.js:84`、`psi.js:55` |
| `psi.estimateThreshold(thresh, lam)` | `psi_estimate_threshold`，再 `psi_pair_ptr` | 同上；沒給 `lam` 就先呼叫 `estimateLambda` | `psi.js:89-93` |
| `GrtPsi.marginalLapse` | `psi_marginal_lapse` | 數字進、數字出 | `psi.js:105` |
| `GrtPsi.betaRange` | `psi_beta_range`，再 `psi_pair_ptr` | 同暫存兩格 | `psi.js:106` |
| `GrtPsi.grtIntensities` | `psi_sqrt`，再走 `estimateThreshold` | 數字 | `psi.js:124` |
| `GrtPsi.normCdf`、`.erf`、`.erfinv` | `psi_norm_cdf`、`psi_erf`、`psi_erfinv` | 數字 | `psi.js:127` |

- `Float64Array` 是 JavaScript 裡「一串 64 位元浮點數」的陣列型別；這裡當作看模組記憶體的視窗用。
- 視窗每次讀取都重新開一個（`psi.js:67`）。檔頭提醒「讀就好，不要留著」（`psi.js:26`）。
- JS 在呼叫前先擋掉不合法的輸入：`response` 只能是 0 或 1（`psi.js:78`）；`forcedIndex` 必須是格點範圍內的整數（`psi.js:79`）。
- `makeDimension`（`psi.js:111-121`）：先讓模組自己算 β 範圍（`psi.js:112`）；如果題目表有帶 β 範圍，兩者相對差超過 1e-12 就丟錯（`psi.js:114-117`），否則採用題目表的（`psi.js:118`）；最後建立 `Psi`，刺激範圍與 α 範圍相同、三個格點數相同（`psi.js:120`）。
- 記憶體誰釋放：沒有人釋放。JS 從不在模組記憶體裡配空間；模組也沒有提供釋放的函式（見 1.8）。

### 4.2 `sft_fit.js`

**載入：`load(source)`**（`sft_fit.js:71-134`）

- `source` 是網址就先下載（`sft_fit.js:73-77`）；否則當成位元組直接用。
- 提供模組需要的四個 WASI 函式（WASI＝讓 WebAssembly 模組向外界要環境變數、寫檔等服務的一套標準介面；`sft_fit.js:80-85`）：
  - `environ_sizes_get`：回報沒有環境變數（`sft_fit.js:81`）。
  - `environ_get`：不做事（`sft_fit.js:82`）。
  - `fd_write`：把要寫的長度加總後回報「已寫」，內容丟掉（`sft_fit.js:83`）。
  - `proc_exit`：丟出錯誤（`sft_fit.js:84`）。
- 建立模組（`sft_fit.js:86`），記下它的記憶體（`sft_fit.js:88`）；模組若有 `_initialize` 就呼叫一次（`sft_fit.js:89`）。
- 兩個小工具：
  - `f64()`：每次重新在模組記憶體上開一個 `Float64Array` 視窗（`sft_fit.js:90`）。
  - `put(values)`：向模組要一塊空間（`sft_alloc`），把數值複製進去，回傳指標（`sft_fit.js:91`）。指標是位元組位置，除以 8（`>> 3`）才是第幾個 `f64`。

**哪個 JS 函式呼叫哪個匯出函式**

| JS | 呼叫的匯出函式 | 資料怎麼傳、誰釋放 | 行 |
|---|---|---|---|
| `fitRaw(x, rt, correct, opt)` | `sft_alloc` ×4、`sft_fit`、`sft_free` ×4；要抽樣時再加 `sft_draws_ptr`、`sft_draws_len` | 三個輸入各 `put` 一次，輸出另要 24 格（`sft_fit.js:99`）；呼叫 `sft_fit`（`sft_fit.js:101`）；把 24 格複製出來（`sft_fit.js:103`）；JS 把四塊空間都用 `sft_free` 還回去，長度和要的時候相同（`sft_fit.js:104`） | `sft_fit.js:94-110` |
| `logp(x, rt, correct, theta)` | `sft_alloc` ×5、`sft_logp`、`sft_free` ×5 | 四個輸入各 `put` 一次，梯度另要 7 格（`sft_fit.js:114`）；讀出梯度（`sft_fit.js:116`）；五塊都還回去（`sft_fit.js:117`） | `sft_fit.js:113-119` |
| `fitPoints(args)` | 不直接呼叫模組；走 `fitRaw` | 先把 `xs` 換成模組單位（`sft_fit.js:125`），再交給 `pointsFromSummary`（`sft_fit.js:126`） | `sft_fit.js:122-131` |
| `pointsFromSummary(s, dim, levels, nUsed)` | 不呼叫模組 | 純 JavaScript 的規則 | `sft_fit.js:40-69` |

- `fitRaw` 在呼叫模組前的檢查：三個陣列等長且至少 2 題（`sft_fit.js:97`）；`rt` 全為正、`correct` 只有 0 或 1（`sft_fit.js:98`）。
- 種子用 `>>> 0` 轉成 32 位元無號整數後傳入（`sft_fit.js:101`）。
- `sft_fit` 回傳值不是 0 就丟錯（`sft_fit.js:105`）；丟錯之前四塊空間已經還回去（`sft_fit.js:104`）。
- 24 個數依 `OUT` 的名字放進物件（`sft_fit.js:106`）；另外加上花了幾秒與用的設定（`sft_fit.js:107`）。
- `opt.keepDraws` 為真時，才把全部抽樣從模組記憶體複製出來（`sft_fit.js:108`）。這塊記憶體屬於模組的 `LAST_DRAWS`，JS 不釋放；下次擬合成功時由模組換掉（`fit/lib.rs:347`）。
- 預設值寫在 `DEFAULTS`（`sft_fit.js:26`）：暖身 1000、保留 1000、4 條鏈、目標接受率 0.95、高原 0.9、種子 42。

**頁面怎麼拿到模組**（只列位置，細節屬於頁面那一份文件）

- 產生器把 `sft_fit.wasm` 轉成 base64，寫成 `js/sft_fit_wasm.js`（`online/make_sft_calib_stimuli.py:366-370`）。
- 頁面先比對檢查碼，再把位元組交給 `SftFit.load`（`online/sft_calib/experiment.js:188-189`）。

---

## 5. 測試：哪一個比對什麼

沒有執行；以下只是讀測試程式碼。

### 5.1 `tests/test_grt_calib_psi.py`（Psi）

- 比對的兩邊：Python 這邊是實驗室自己的 `AGRTHandler` 建出來的兩個 Psi 物件（`tests/test_grt_calib_psi.py:120-122`）；JavaScript 這邊是頁面載入的同一個 `psi.js`，用 node 執行（`tests/test_grt_calib_psi.py:133`）。因為 `psi.js` 的計算在模組裡，所以被比的是 WebAssembly 模組（`tests/test_grt_calib_psi.py:3-5`）。
- 餵的資料：每個維度四種 0/1 答案序列，各 72 題（`tests/test_grt_calib_psi.py:43`、`tests/test_grt_calib_psi.py:99-102`）。
- `compare()` 裡直接斷言的（`tests/test_grt_calib_psi.py:116-159`）：
  - δ 完全相等（`tests/test_grt_calib_psi.py:139`）。
  - 三個格點逐位元相等（`tests/test_grt_calib_psi.py:140`）。
  - 模組自己算的 β 範圍，相對差小於 1e-12（`tests/test_grt_calib_psi.py:141-143`）。
  - 每一題提出的格點索引相同（`tests/test_grt_calib_psi.py:146`），水準值是同一個浮點數（`tests/test_grt_calib_psi.py:147`）。
- Python 那邊在平手時套用同一條平手規則（`tests/test_grt_calib_psi.py:73-75`、`tests/test_grt_calib_psi.py:81-85`）。
- 各個測試：

| 測試 | 比什麼 | 行 |
|---|---|---|
| `test_every_sequence_proposes_the_same_stimulus_on_every_trial` | 8 組（4 序列 × 2 維度）都跑滿 72 題 | `tests/test_grt_calib_psi.py:167-169` |
| `test_estimates_agree_to_rounding` | 期望熵、α、β（相對）、最後兩個水準，差都小於 1e-11 | `tests/test_grt_calib_psi.py:172-178` |
| `test_the_first_trial_is_the_only_tie` | 只有第一題平手；模組的 `n_ties` 是 1 | `tests/test_grt_calib_psi.py:181-186` |
| `test_normal_cdf_and_erfinv_against_scipy` | `normCdf` 對 scipy 差小於 2e-15；`erfinv` 相對差小於 1e-13 | `tests/test_grt_calib_psi.py:189-199` |
| `test_the_webassembly_module_gives_what_the_javascript_of_versions_1_to_4_gave` | `psi.js`（模組）對 `psi_reference.js`（純 JavaScript）：216 題格點相同、格點逐位元相同、其餘差小於 1e-12 | `tests/test_grt_calib_psi.py:214-246` |
| `test_psi_js_carries_the_module_its_checksum_and_the_plan_name` | `psi.js` 裡的位元組和檢查碼相符；題目表記的檢查碼相同；模組不需要任何外部函式 | `tests/test_grt_calib_psi.py:249-265` |

### 5.2 `tests/test_sft_fit_wasm.py`（擬合）

- 執行方式：透過 `online/sft_fit_wasm/run_node.js` 在 node 裡呼叫模組（`tests/test_sft_fit_wasm.py:37-40`）。

| 測試 | 比什麼 | 行 |
|---|---|---|
| `test_the_module_in_the_repository_is_the_one_its_checksum_names_and_needs_nothing_else` | `sft_fit.wasm` 和檢查碼檔相符；模組只需要四個 WASI 函式；六個匯出函式都在 | `tests/test_sft_fit_wasm.py:59-69` |
| `test_the_defaults_are_the_labs_settings` | `sft_fit.js` 的 `DEFAULTS`、單位換算，和實驗室的設定一致；`fit/Cargo.toml` 的 nuts-rs 版本 | `tests/test_sft_fit_wasm.py:72-84` |
| `test_log_density_is_the_models_to_rounding` | 模組的對數機率對一條用 scipy 寫的獨立公式（`online/sft_fit_compare.py:93-104`）：每組資料 40 個點，差不超過 1e-11 · (1 + 參考值的絕對值)；梯度對數值差分 | `tests/test_sft_fit_wasm.py:87-106` |
| `test_same_seed_same_numbers_and_a_simulated_observer_is_recovered` | 同種子結果相同；不同種子略有不同；模擬受試者的兩個點找得回來 | `tests/test_sft_fit_wasm.py:109-119` |
| `test_node_and_chromium_give_the_same_bits` | node 與無頭 Chromium 的結果相同（去掉時間等欄位後） | `tests/test_sft_fit_wasm.py:122-134` |
| `test_the_rules_for_the_levels_are_the_labs_lines` | `pointsFromSummary` 對實驗室 `fit_points` 的後半段，8 種情況 | `tests/test_sft_fit_wasm.py:143-194` |
| `test_pymc_on_the_same_trials_gives_the_same_levels` | 同一批題目，PyMC 與模組各兩個種子，L 與 H 的差在容許範圍內 | `tests/test_sft_fit_wasm.py:197-215` |
| `test_the_committed_modules_are_what_the_sources_build` | 執行 `build_wasm.py --check`；沒有 cargo 或沒有兩個編譯目標時跳過 | `tests/test_sft_fit_wasm.py:218-226` |

- 測試檔自己說明：PyMC 的對數機率不當參考值，因為它在尾端會掉位數（`tests/test_sft_fit_wasm.py:88-89`）。

### 5.3 其他用到這兩個模組的測試

- `tests/test_sft_calib_browser.py:80`：整頁跑完後，用 `run_node.js` 把同一批題目再擬合一次，和頁面的結果比。
- Rust 檔內的單元測試見 1.9 與 2.10。

---

## 看到但沒有動的地方

以下只是記錄，沒有修改任何檔案。

1. `psi/lib.rs:8-9` 說「每條公式為什麼這樣寫」的說明在 `psi.js`。但 `psi.js:14` 說這些說明留在 `online/grt_calib_psi_wasm/psi_reference.js`。兩處指的地方不一樣。
2. `psi/lib.rs:145` 與 `psi.js:60` 都寫「建構函式以 `update(None)` 結束，和 `AGRT.py:311` 一樣」。`AGRT.py:311` 其實是 `AGRTHandler` 在建好物件「之後」呼叫 `update(None)`；`agrtPsiObject.__init__`（`AGRT.py:81`）自己沒有呼叫。結果相同（推論），說法不精確。
3. `psi_delta` 有匯出（`psi/lib.rs:281`），但 `psi.js` 沒有呼叫它；`psi.js:63` 是直接存下傳進來的 `cfg.delta`。
4. `psi.js:26` 列出的視窗沒有 `lik0`，但 `psi.js:56` 與 `psi.js:95` 實際上也提供 `psi.lik0`。
5. `psi/lib.rs:6` 與 `psi/Cargo.toml:13` 只提到 `exp`、`log`、`log10` 改用模組自己的程式；程式裡開根號也用模組自己的（`psi/lib.rs:97`、`psi/lib.rs:231`、`psi/lib.rs:341`）。
6. `online/grt_calib_psi_wasm/README.md:25` 引用 `online/grt_calib/experiment.js:123` 當作「等 `GrtPsi.ready`」的位置；現在那一行在 `online/grt_calib/experiment.js:136`。
7. `sft_fit.js:13` 寫顏色的刺激單位是 dE00。實驗室程式的顏色距離是 ΔE76（`adaptive_vawm_EN.py:165`）。
8. `sft_fit.js:121` 的註解說 `pointsFromSummary` 在「下面」；它其實在上面（`sft_fit.js:40`）。
9. 同一個名字兩個意思：`OUT` 的最後一格叫 `dim`（`sft_fit.js:31`），內容是參數個數 7（`fit/lib.rs:311`）；`fitPoints` 的 `args.dim` 則是 `"colour"` 或 `"audio"`（`sft_fit.js:123`）。
10. `fit/lib.rs:244` 的說明寫 `percentile` 是「有限值的百分位」，但濾掉非有限值的是另一個函式 `finite_sorted`（`fit/lib.rs:256`）；`percentile` 自己不濾。
11. 中位數的算法略有不同：Rust 的 `median` 先丟掉非有限值（`fit/lib.rs:261-263`），用在 b0、slope 等七個參數（`fit/lib.rs:310`）；Python 用的是不丟的 `np.median`（`salience.py:227`、`adaptive_vawm_EN.py:384`）。只有抽樣裡出現非有限值時才會有差別（推論）。
12. `online/build_wasm.py:4` 說 `--check`「不改任何東西」。但編譯在分支之前就做了（`online/build_wasm.py:48` 在 `online/build_wasm.py:52` 之前），所以 cargo 仍會寫各自的 `target/` 資料夾（推論：cargo 的行為，未讀）。
13. `--check` 只比 `psi.js` 全文與 `sft_fit.wasm` 的位元組（`online/build_wasm.py:53-54`）；不比 `sft_fit.wasm.sha256` 的內容，也不比頁面資料夾裡的複製品。檢查碼檔另外由 `tests/test_sft_fit_wasm.py:61` 與 `online/make_sft_calib_stimuli.py:358` 檢查。
14. `sft_fit` 失敗時不會清掉 `LAST_DRAWS`（`fit/lib.rs:350-354`），所以 `sft_draws_ptr` 仍指向上一次成功的抽樣（推論）。JS 這邊失敗就丟錯（`sft_fit.js:105`），走不到讀抽樣那一行（`sft_fit.js:108`）。
