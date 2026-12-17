# SFT 校準擬合的 WebAssembly 版

實驗室在校準題做完後當場做的那一步計算（`adaptive_vawm_EN.py:345` 的 `fit_points`：用 PyMC 擬合、解出每個人的 L 與 H），
改寫成可以在瀏覽器裡跑的模組。研究者 2026-12-17 指定用 WebAssembly（DECISIONS 41）。

**現況（12-17 稍晚，DECISIONS 42）：已經接到線上 SFT 頁面。** 研究者指定「把擬合接到線上 SFT 頁面」。兩個線上專案
（`online/sft_calib/` 只有校準、`online/sft_main/` 含主作業）在每一段校準題之後都用這個模組擬合；`sft_main` 的主作業用算出來的 H / L。
頁面載入的是 `js/sft_fit.js`（本資料夾 `sft_fit.js` 的複製品）與 `js/sft_fit_wasm.js`（`sft_fit.wasm` 的 base64），兩者由 `online/make_sft_calib_stimuli.py` 寫入；
題目表記著模組的檢查碼，頁面發現不符就不擬合。改了這裡的模組之後要重跑那支產生器。

標記：【碼】＝程式碼直接寫的；〔推論〕＝推出來的、沒有執行驗證。

## 為什麼是 WebAssembly

不是因為 JavaScript 的浮點數比較不準：JS、Python、WebAssembly 用的都是同一種 64 位元雙精度數，加減乘除的結果逐位相同。差別在三件事：

| | JavaScript | WebAssembly |
|---|---|---|
| `exp`、`log` 這類函式 | 用瀏覽器自己的，規格允許不同瀏覽器最後一位不同 | 編進模組裡，每個瀏覽器執行同一份程式，結果逐位相同 |
| 取樣器 | 要自己重寫一個 | 直接用實驗室那個取樣器（nutpie）底層的函式庫 nuts-rs |
| 速度 | 較慢 | 一次擬合約 1 秒 |

## 檔案

| 檔案 | 作用 |
|---|---|
| `src/lib.rs` | 模型（對數機率與梯度，`:104`）、呼叫取樣器（`:203`）、從抽樣算出兩個點（`:290`）、對外的函式（`:338`）。Rust |
| `Cargo.toml`、`Cargo.lock` | 相依套件與鎖定的版本：nuts-rs 0.19.1（取樣器）、libm（數學函式） |
| `sft_fit.wasm`、`sft_fit.wasm.sha256` | 編好的模組（316 kB）與它的檢查碼。由 `online/build_wasm.py` 產生，**不要手改** |
| `sft_fit.js` | 載入模組、把資料送進去、把結果拿出來；另外把兩個中位數換成 L / H 的規則（`pointsFromSummary`，`:40`）。瀏覽器與 node 都能用 |
| `run_node.js` | 從命令列跑模組（比對與測試用） |
| `../sft_fit_compare.py` | 和實驗室 PyMC 擬合的比對 |
| `../sft_fit_browser_test.js` | 在無頭 Chromium 裡跑一次擬合 |
| `../build_wasm.py` | 從 Rust 原始碼重新編譯兩個模組（這一個和 GRT 的 Psi） |
| `../../tests/test_sft_fit_wasm.py` | 測試 |
| `comparison_2026-12-17.json`、`_8seeds.json`、`pymc_vs_wasm.png` | 比對的結果與圖 |

## 模型

和實驗室的 PyMC 模型是同一個（`adaptivesft/models_v2.py:76` 的 `build_model(link="ogival", L="estimate", bias=True)`），先驗相同，只是用手寫成公式：

```
    d(x)   = b0 + ½·L·logistic(slope·(x − midpoint))
    z_win  = mu − d·(2c − 1)        z_lose = mu + d·(2c − 1)        t = rt − psi
    ln L   = ln f(t; z_win, σ) + ln S(t; z_lose, σ)

    mu ~ N(0, 1)    σ ~ InvGamma(1, 0.1)    psi ~ U(0, 最短 rt)    slope ~ HalfNormal(2)
    midpoint ~ N(0, 2)    L ~ HalfNormal(10)    b0 ~ N(0, 2)
```

c = 這一題答對沒有（0 / 1），f、S = 對數常態的密度與存活函數，σ 就是 PyMC 裡叫 `varZ` 的那個參數（當標準差用，和 `lnrm2.stan` 一樣）。
兩個點（`adaptivesft/salience.py:194` 的 `find_points`）：

```
    50% 點   x50     = midpoint + logit(−b0 / (½L)) / slope       d(x) = 0 的地方
    高原     plateau = midpoint + logit(0.9) / slope              d 到頂 90% 的地方
```

每一筆抽樣算一次，取**中位數**。之後的規則（單位換算、點不存在或超出測試層級時怎麼辦、警告文字）是 `fit_points` 後半段的移植。

**和 PyMC 故意不同的一個地方**【碼】`src/lib.rs:69`：PyMC 把存活函數的對數算成 `log1mexp(logcdf)`，
在輸家那個累積器的存活機率很小時會掉位數，小於約 1e-16 時直接變成負無限大。這裡用互補誤差函數直接算，尾端再接漸近級數，一路都是有限值。
這些位置在後驗裡沒有質量，對結果沒有影響；影響的是「對數機率比對」時要拿誰當標準（見下）。

## 用法

```js
const fit = await SftFit.load("sft_fit.wasm");                    // 網址，或位元組
const res = fit.fitPoints({ xs, rts, corrects, dim: "colour", levels: [8, 14, 20, 28, 45, 70], seed: 42 });
res.low, res.high, res.in_range, res.warnings, res.extra          // 和實驗室寫進 <編號>_simple_calib.json 的欄位相同
```

- `xs` 是刺激單位（顏色 ΔE76，也就是 CIELAB 裡的直線距離，`adaptive_vawm_EN.py:164`；聲音 d′），`rts` 是秒，`corrects` 是 0 / 1。**要先照實驗室的規則篩過題目**
  （另一個維度是目標、不是相符題、有作答、0.15 ≤ rt ≤ 3 秒；`SFT_WM_nochange_EN.py:349`）。
- 預設值就是實驗室的設定（`SFT_WM_nochange_EN.py:41` 的 `FIT_KW`）：4 條鏈、各 1000 次調整 + 1000 次保留、目標接受率 0.95、高原 0.9。測試檢查這幾個數字和實驗室程式一致。
- 給定 `seed` 結果就固定。`res.extra` 另外有 `rhat_max`（收斂指標，接近 1 才好）、`divergences`、`fit_seconds`。

```
python online/build_wasm.py            # 從 Rust 原始碼重編（要先 rustup target add wasm32-unknown-unknown wasm32-wasip1）
python online/build_wasm.py --check    # 重編並和儲存庫裡的檔比對，不寫入
python online/sft_fit_compare.py --logp
python online/sft_fit_compare.py --fit --out 結果.json
python -m pytest -q tests/test_sft_fit_wasm.py
```

## 驗證了什麼（2026-12-17，開發容器）

![和 PyMC 的比對](pymc_vs_wasm.png)

圖的三格：**A**、**B** 是 13 組資料的兩個點，橫軸是實驗室的 PyMC 擬合、縱軸是這個模組，落在虛線上＝相同；每個點的橫豎短線是換亂數種子的變動範圍（PyMC 2 個種子、模組 5 個）。
**C** 是一次擬合的時間。資料：5 場實驗室的校準資料（各有顏色與聲音）和 3 個模擬受試者。

| 檢查 | 結果 |
|---|---|
| 對數機率，對獨立寫的參考公式（scipy 的 `norm.logsf`），每組資料 40 個隨機點 | 相對差最大 4.1e-13（捨入誤差） |
| 對數機率，對 PyMC | 相對差最大 2.0e-8，梯度 3.5e-7。不是捨入等級，原因在上面說的 PyMC 公式；而且那 40 個隨機點裡 PyMC 只有約三成算得出有限值 |
| 梯度，對數值微分 | 相符（Rust 的單元測試與 pytest 各驗一次） |
| L / H，對 PyMC，13 組資料 | 兩個引擎平均值的差：顏色 50% 點最大 0.14 ΔE、高原最大 0.54 ΔE；聲音最大 0.11 與 0.13 d′。都在同一個引擎換種子的變動範圍附近 |
| 上面差最大的兩組，改用每邊 8 個種子重跑 | 差距縮到 0.04–0.13 ΔE，原先的差是亂數造成的。四個數字裡有一個（一組資料的 50% 點，差 0.07 ΔE）仍在 3 個標準誤以上；這個量比任何一級刺激的間距小兩個數量級 |
| 模擬受試者（600 題） | 兩個點都找回來：真值落在 90% 區間內，L 差 < 1.5 ΔE、H 差 < 5 ΔE |
| 同一個種子跑兩次 | 每個數字相同 |
| node 與無頭 Chromium | 每個數字逐位相同；Chromium 裡一次擬合 1.15 秒，載入模組 9 毫秒 |
| 規則的移植（8 種情況：都在範圍內、沒有 50% 點、沒有高原、超出範圍、順序顛倒等） | L、H、`in_range`、警告文字都和實驗室那幾行相同 |
| 儲存庫裡的模組 = 原始碼編出來的 | 相同（`build_wasm.py --check`） |

時間：PyMC 平均 5.4 秒，模組平均 1.5 秒（30 題約 1 秒，118 題 4.5 秒）。

**沒驗證的**：

- Chromium 以外的瀏覽器（Firefox、Safari）。〔推論〕WebAssembly 的規格保證相同結果，但我沒有在那兩個瀏覽器上跑過。
- 受試者的機器比開發容器慢多少。
- 聲音那一維有幾組資料，兩個引擎都出現幾十次發散、收斂指標到 1.1–1.2（PyMC 也一樣）。那是模型在那幾組資料上本身不好抽（多數抽樣的 b0 ≥ 0、沒有 50% 點），不是模組的問題；但表示單一種子的結果在那種資料上會晃動，圖 B 的短線就是這個。

## 還沒做、要研究者決定的

1. ~~要不要接到線上 SFT 頁面~~ → 12-17 接上了（DECISIONS 42；做法在 `../sft_calib/README.md`「場中的擬合」與 `../sft_main/README.md`）。
2. **擬合品質不好時怎麼辦**（`rhat_max` 太高、發散太多、L / H 超出範圍被截到邊界）。實驗室現在是照截過的值繼續做，線上目前照做（只有「算不了」時才退回暫定值）。
   也可以換種子重跑一次、或請受試者重做；還沒定。
3. 線上的校準題目數與層級和實驗室是否維持相同（擬合吃的是同樣的資料格式，這部分不用改模組）。
