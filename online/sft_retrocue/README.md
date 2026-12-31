# online/sft_retrocue：SFT 的 retro-cue 版本（線上）

2026-12-31。`DECISIONS.md` 第 54、55 條。實驗室對應的程式是 `SFT_WM_retrocue_EN.py`。
標記：【碼】= 程式碼字面寫的；【量】= 這次在開發容器裡量到的；【推】= 從程式碼推出來的。

## 這是什麼

第三個線上 SFT 專案。`online/sft_calib/`（只有校準）與 `online/sft_main/`（校準＋主作業，沒有提示）沒有動。
這裡是 `sft_main` 加上提示：兩段校準完全相同，第三部分（主作業）的每個探測前多一段 1 秒的提示。

| | `sft_main` | `sft_retrocue`（這裡） |
|---|---|---|
| 兩段校準、頁面上的擬合 | 相同 | 相同。【量】七個校準聲音包和 `sft_main` 的逐位元相同（`tests/test_sft_retrocue_online.py`） |
| 主作業的組數 | 1 組練習 + 4 組，每組 16 個探測 | 相同 |
| 學習 | 兩個顏色（方塊）、兩個音節（平穩噪音） | 兩對各有一個形狀（方 / 圓）與一個噪音種類（平穩 / 起伏）：顏色用那一對的形狀畫，音節混那一對的噪音 |
| 探測前 | 凝視點 | 凝視點，再 **1 秒的提示時段**：灰色形狀＋只有噪音的聲音（有效 / 無效），或凝視十字、沒有聲音（沒有提示） |
| 作答 | Y / N | 相同 |

## 規則從哪裡來

【碼】`../make_sft_retrocue_stimuli.py` 從 `SFT_WM_retrocue_EN.py` 讀 `CUE_DUR`、`CUE_MIX`、`PROBE_FORM`、`SHAPES`、`CUE_COLOUR`、`CUE_NOISE_SR`，
並用和實驗室程式相同的三個規則函式排題：每組兩對的形狀與噪音種類各抽一次、互相獨立（`:101` `pair_features`）；提示的種類在每一種探測條件裡各自發牌，
比例 2 : 1 : 1（`:106` `next_cue_type`）；有效 = 被探測那一對的形狀與噪音，無效 = 另一對的（`:114` `cue_for`）。

**題目表對每個人都一樣**（和其他線上 SFT 專案相同）：哪一對是什麼形狀、什麼噪音、每個探測是哪一種提示，都寫在 `conditions.json`。
瀏覽器只打亂每組 16 個探測的順序。

【量】現在這份題目表（讀 `conditions.json`）：

- 4 組主作業共 64 個探測：有效 32、無效 16、沒有提示 16。每種條件剛好 2 : 1 : 1：同 8 / 4 / 4，單一改變每種 4 / 2 / 2，兩者都變每格 2 / 1 / 1。
- **4 組裡第一對的音節都是平穩噪音**，第一對的顏色有 3 組是方塊。這是隨機抽出來的結果，沒有刻意平衡（見「還沒決定的」）。

## 頁面

【碼】`experiment.js` 是這個專案自己的原始檔（一開始是 `sft_calib/experiment.js` 的複本）；`index.html` 與 `js/` 是建置時從 `sft_calib/` 複製的。

- 講提示的文字：`experiment.js:90` `RETRO_TEXT`（草稿，等研究者定）。
- 提示時段的長度不受測試用的 `?speed=` 影響（`:79`）。
- 頁面自己記下提示時段實際畫了什麼、多長：`cue_drawn`、`cue_ms`（`:629`）。
- 探測的樣子（照學習時 / 中性）在線上是**建置時的選項**，不是頁面上的開關：`python online/make_sft_retrocue_stimuli.py --out <資料夾> --probe-form neutral`。

## 建置與轉檔

```bash
python online/make_sft_retrocue_stimuli.py        # 一個指令：聲音、題目表、聲音包、MANIFEST 都寫好（不要跑 pack_stimuli.py）
python online/pavlovia_to_sft_retrocue_csv.py <檔案> --id <代號>
#   -> data/<代號>_retrocue_calib_trials.csv、_retrocue_calib_browser.json、_retrocue_main_online.csv
pytest -q tests/test_sft_retrocue_lab.py tests/test_sft_retrocue_online.py tests/test_sft_retrocue_browser.py     # 33 項，約 8 分鐘
```

【量】聲音包 50 MB（其中提示的噪音 60 個檔、2.6 MB；約 26 MB 和 `sft_main` 的校準聲音包相同）。上傳清單 25 個檔。

## 測過什麼

- 【量】`tests/test_sft_retrocue_online.py` 12 項、`tests/test_sft_retrocue_browser.py` 6 項（無頭 Chromium 四場縮短的場次，7 分 31 秒）：
  兩種探測樣子各一場，從頁面外面讀畫面確認提示時段中央是灰色的方或圓（100 px）、沒有提示時只有凝視十字；兩段擬合都在頁面上跑完；
  離開全螢幕的探測作廢、每個探測後上傳、沒有完成碼時不會把人送回 Prolific。
- 【量】完整長度的一場（原有的驅動程式 `--dir=sft_retrocue`、模擬受試者、`order_seed=11`）：284 個探測、26.0 分鐘、頁面沒有錯誤；
  主作業 80 個探測（含練習組）的 `cue_ms` 都在 1000–1001 毫秒；檔案可以轉檔，兩段擬合的水準都在範圍內（後兩項是建置時的回報，我只重看了 `cue_ms`）。

**沒有測的**：提示的噪音有沒有真的被聽到（頁面被要求播檔案，沒有東西在聽）；形狀與兩種噪音對人來說分不分得出來；離線的 PyMC 擬合
（`../fit_sft_calib.py` 讀的是 `<代號>_simple_calib_trials.csv`，還找不到這個專案的校準檔）；沒有放上 Pavlovia；完成碼是空的。

## 還沒決定的（都照預設值做的）

1. 每個人看到同一份分配（哪一對配什麼形狀與噪音）；現在抽到的 4 組裡第一對都是平穩噪音。要不要改成平衡、或每個人各抽一次。
2. 主作業 1 + 4 組（`sft_main` 現在的長度），不是實驗室的 2 + 84 組；歡迎頁寫的 30 分鐘是 `sft_main` 的數字（`../make_sft_retrocue_stimuli.py:60`）。
3. 比例 2 : 1 : 1、提示 1 秒、沒有提示時放凝視十字、提示的灰色、圓的大小、探測照學習時的樣子畫。
4. 講提示的說明文字。
5. 要不要建 Pavlovia 專案；Prolific 完成碼。
