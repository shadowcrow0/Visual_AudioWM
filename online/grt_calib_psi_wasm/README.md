# GRT 線上校準的 Psi：WebAssembly 的原始碼

`online/grt_calib/psi.js` 從題目表第 5 版起，計算在 WebAssembly 裡做（研究者 2026-12-17 指定，DECISIONS 41）。這個資料夾是它的原始碼。

| 檔案 | 作用 |
|---|---|
| `src/lib.rs` | 兩個 Psi 程序（`AGRT.py` 的移植）。Rust，只相依 libm |
| `Cargo.toml`、`Cargo.lock` | 套件設定與鎖定的版本 |
| `psi_reference.js` | 第 1–4 版的 `psi.js`（純 JavaScript）。**網頁不再載入它**；留著當比對的基準，每個公式為什麼這樣寫的說明也在這裡 |

編好的模組（33 kB）**放在 `online/grt_calib/psi.js` 裡面**（base64，`WASM_B64` 那一行），所以網頁要載入的檔案數沒變。
重編：`python online/build_wasm.py`（會改寫 `psi.js` 裡 `WASM_SHA256` 與 `WASM_B64` 兩行）。**這兩行不要手改**。
改完要重跑 `python online/make_grt_calib_stimuli.py`：題目表記著模組的檢查碼，網頁發現 `psi.js` 裡的模組不是題目表說的那一個就不會開始。

`src/lib.rs` 是把 `psi_reference.js` 一句一句搬過去的，運算元與順序都相同。差別只有 `exp`、`log`、`log10` 改用模組自己的程式（libm），不再用瀏覽器的 `Math.exp` 等。
JavaScript 的這幾個函式在不同瀏覽器之間最後一位可以不同；WebAssembly 裡每個瀏覽器執行同一份程式。精度本身沒有變（都是 64 位元雙精度）。

驗證（`tests/test_grt_calib_psi.py`）：

- 對實驗室的 `AGRT.py`：四種反應序列 × 兩個維度共 576 題，每一題提出的刺激格點相同；α 最大差 3.6e-14，β 相對差 3.7e-15，最後的水準差 1.4e-14。
- 對 `psi_reference.js`：三組設定各 72 題，每題格點相同，估計值在 node 裡完全相同（node 的 `Math.exp`、`Math.log10` 剛好和模組的結果一致；別的瀏覽器不保證）。
- 無頭 Chromium 裡整個網頁跑過，校準結果用 `AGRT.py` 重算相同。
- 沒有在 Firefox、Safari 上跑過。

Chrome 不允許網頁同步編譯這個大小的模組，所以 `psi.js` 多了一個 `GrtPsi.ready`（Promise），網頁等它完成才建立 Psi 物件（`online/grt_calib/experiment.js:123`）。
