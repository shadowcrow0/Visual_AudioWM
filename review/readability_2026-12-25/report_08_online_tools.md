# 易讀性評分 08：online/ 的 Python 工具（產生線上頁面、讀回資料）

讀者：平常用 PsychoPy Builder、會寫 Code Component 的心理學研究者（依 RUBRIC.md）。
範圍：`online/` 下九個檔，共 1841 行程式碼（m8.json 的 `code_lines`）。

## 整組總分

| criterion | max | score |
|---|---|---|
| A 找得到東西 | 20 | 16.0 |
| B 符合 Builder 的想法 | 20 | 10.8 |
| C 安全地改一個值 | 15 | 10.2 |
| D 每一塊的大小 | 15 | 8.5 |
| E 命名 | 10 | 5.2 |
| F 註解 | 10 | 6.4 |
| G 殘留物 | 10 | 7.0 |
| **合計** | **100** | **64.2** |

區間：59–68。最沒把握的是 B（工具不是實驗，Builder 的錨點要換算），其次是 A 的 T2、T3（在 2 分與 3.33 分之間，照規則取低）。

### 算法（照程式碼行數加權）

- A 依 RUBRIC 定義，是六個找東西任務的總和，不加權：3.33 + 2 + 2 + 3.33 + 2 + 3.33 = 15.99，記 16.0。
- B 到 G：每個檔的分數乘上它的程式碼行數，除以 1841。

權重（程式碼行數）：`make_grt_calib_stimuli.py` 444、`make_grt_nocue_stimuli.py` 165、`make_sft_calib_stimuli.py` 353、`pavlovia_to_grt_calib_csv.py` 338、`pavlovia_to_sft_calib_csv.py` 223、`fit_sft_calib.py` 90、`pack_stimuli.py` 52、`check_pavlovia_deploy.py` 120、`build_wasm.py` 56。

| 項 | 各檔分數（依上面順序） | 加權和 | 除以 1841 |
|---|---|---|---|
| B | 10, 6, 11, 11, 14, 12, 12, 13, 9 | 19921 | 10.82 |
| C | 11, 10, 8, 9, 12, 12, 9, 12, 12 | 18736 | 10.18 |
| D | 8, 8, 9, 6, 9, 11, 8, 12, 12 | 15602 | 8.47 |
| E | 5, 6, 5, 4, 6, 6, 6, 6, 7 | 9629 | 5.23 |
| F | 5, 7, 7, 6, 7, 8, 7, 8, 7 | 11871 | 6.45 |
| G | 7, 5, 7, 6, 7, 9, 9, 9, 10 | 12911 | 7.01 |

B 到 G 合計 48.16；加 A 15.99 = 64.2。

---

## 每個檔的分數表（五個大檔）

單檔的 A：把屬於這個檔的任務得分換算成 20 分（得分 ÷ 該檔任務滿分 × 20）。整組的 A 仍用六個任務的總和。

### 1. `make_grt_calib_stimuli.py`（444 行）

| criterion | max | score | 主要扣分 |
|---|---|---|---|
| A | 20 | 16.0 | T1 3.33、T2 2（5.33 ÷ 6.67 × 20） |
| B | 20 | 10 | 從實驗室程式取值靠 `ast` 加 `exec`（:150），不是 Builder 的模型 |
| C | 15 | 11 | 三個時間與一句「30 分鐘」寫在函式裡；註解寫的數字和常數不一致 |
| D | 15 | 8 | `main` 90 行、`plan_static` 78 行；17.8 % 的行超過 120 字元 |
| E | 10 | 5 | `C`、`ns`、`col` / `snd`（其實是 Psi 物件）、`text`（其實是歡迎頁） |
| F | 10 | 5 | 四處今天已不對的註解 |
| G | 10 | 7 | 重複 import、`main` 裡沒用到的 `col`、四次 `sys.path.insert` |
| 合計 | 100 | 62.0 | |

### 2. `make_grt_nocue_stimuli.py`（165 行）

| criterion | max | score | 主要扣分 |
|---|---|---|---|
| A | 20 | 16.0（補充測試，不計入整組 A） | 同樣問 T1、T2：噪音樣本數不在這個檔（要從 docstring 得知在另一檔）記 2；說明文字 `adapt_text`（:59）一搜就到，記 3.33 |
| B | 20 | 6 | 主要流程靠「執行時把另一個模組的全域變數換掉」（:157–172） |
| C | 15 | 10 | 這個頁面的大部分值不在這個檔；歡迎頁文字是第二份 |
| D | 15 | 8 | 每塊都短（最長 33 行），但 20 % 的行超過 120 字元，取低 |
| E | 10 | 6 | `G`、`_p`、`sq`、`_plan_static_calib` |
| F | 10 | 7 | docstring 把「共用什麼、怎麼共用」說得清楚；術語多 |
| G | 10 | 5 | `adapt_text`、`timeline_figure` 與另一檔幾乎整段重複 |
| 合計 | 100 | 58.0 | |

### 3. `make_sft_calib_stimuli.py`（353 行）

| criterion | max | score | 主要扣分 |
|---|---|---|---|
| A | 20 | 12.0 | T5 2 分（2 ÷ 3.33 × 20） |
| B | 20 | 11 | 函式對照實驗室程式的函式，並標出行號；但輸出是在 `main` 裡一個大 `dict` 組出來 |
| C | 15 | 8 | 版本號、日期、五個時間長度是 `main` 裡的裸數字；探測配對表有三份 |
| D | 15 | 9 | `main` 108 行（有四個分段註解）；巢狀 4；13.3 % 長行 |
| E | 10 | 5 | `K`、`lv` 指三種東西、`plan` 指兩種東西、檔名說 calib 卻也產生 main |
| F | 10 | 7 | 說明「為什麼」很完整，六個行號引用全部正確；術語與外部文件編號 |
| G | 10 | 7 | 清資料夾、量音檔長度各寫兩次；`DFP_PLAN_LINE` 只是給測試用的字串副本 |
| 合計 | 100 | 59.0 | |

### 4. `pavlovia_to_grt_calib_csv.py`（338 行）

| criterion | max | score | 主要扣分 |
|---|---|---|---|
| A | 20 | 12.0 | T3 2 分 |
| B | 20 | 11 | 進什麼、出什麼 docstring 寫得很清楚；但 `convert` 一個函式包了全部 |
| C | 15 | 9 | 三個沒用到的常數看起來像「該改的地方」；50 ms、0.002、1e-9 是裸數字 |
| D | 15 | 6 | `convert` 186 行只有一個分段註解；24 % 的行超過 120 字元，22 行超過 160 |
| E | 10 | 4 | `rel` 在同一個函式指兩種東西；`out` 在三個函式指三種東西；大量一兩個字母的名字 |
| F | 10 | 6 | docstring 引用的實驗室行號全部過期 |
| G | 10 | 6 | `PLAN`、`EXP_NAME`、`SUFFIX` 沒人用 |
| 合計 | 100 | 54.0 | |

### 5. `pavlovia_to_sft_calib_csv.py`（223 行）

| criterion | max | score | 主要扣分 |
|---|---|---|---|
| A | 20 | 20.0 | T4 3.33 |
| B | 20 | 14 | 三個函式各寫一個輸出檔，由上往下；沒有閉包 |
| C | 15 | 12 | 欄位清單在最上面；輸出檔名分散在三個函式裡 |
| D | 15 | 9 | 兩個函式 62–64 行；巢狀 2；19.8 % 長行 |
| E | 10 | 6 | `plan`（索引）對 `whole_plan`；`R`、`q`、`st`、`lv` |
| F | 10 | 7 | docstring 的欄位清單少了 `void` |
| G | 10 | 7 | 「檔案已存在且內容不同就停」寫了三次；同一個 CSV 讀三次 |
| 合計 | 100 | 75.0 | |

### 四個小檔（各一行；B–G 共 80 分）

- `fit_sft_calib.py`（90 行）：B 12、C 12、D 11、E 6、F 8、G 9 = 58/80。主程式直接寫在 `if __name__` 底下、由上往下，好讀；`lab_header`（:39–54）用 `ast` 讀常數，巢狀 4。
- `pack_stimuli.py`（52 行）：B 12、C 9、D 8、E 6、F 7、G 9 = 51/80。`PILOT` 其實是專案資料夾名；SFT 的「6 份」是裸數字（:30–31），旁邊的 `ROWS_PER_PART`（:22）卻有名字；docstring 沒提它也處理 GRT 兩個專案（:38）。
- `check_pavlovia_deploy.py`（120 行）：B 13、C 12、D 12、E 6、F 8、G 9 = 60/80；T6 3.33。函式都短，docstring 說了為什麼有這個工具。
- `build_wasm.py`（56 行）：B 9、C 12、D 12、E 7、F 7、G 10 = 57/80。短而直，但 Rust 與 WebAssembly 對這位讀者是陌生領域，沒有一行行內註解。

---

## A. 找得到東西（16.0 / 20）

| 任務 | 搜尋的字 | 命中行數 | 要讀幾行才確定 | 位置 | 分 |
|---|---|---|---|---|---|
| T1 每個噪音等級準備幾個噪音樣本 | `sample`（14 行命中），第一個命中就是 docstring :20「N_PER_LEVEL = 3 noise samples per signed level」；再搜 `N_PER_LEVEL`（7 行） | 14 / 7 | 約 10 | `make_grt_calib_stimuli.py:72` | 3.33 |
| T2 線上 GRT 說明文字從哪來、怎麼改寫 | `instruction`（15 行命中）；第 2 個命中 :165 是 `lab_strings` 的 docstring，第 4 個 :308 是 `adapt_text` | 15 | 約 80 | 來源 `:164–184`；改寫 `:307–336`；只有線上才有的句子 `:387–416` | 2 |
| T3 GRT 轉檔程式寫出哪些欄位 | `column`（6 行）→ docstring :9–12 指到 `LAB_COLS`、`ONLINE_COLS`；再搜 `COLS`（10 行） | 6 / 10 | 約 35 | `pavlovia_to_grt_calib_csv.py:50–77`，另有 `:49`、`:45–46`、`:327` | 2 |
| T4 SFT 轉檔時 void 的 trial 怎麼處理 | `void`（12 行命中），第一個命中 :39 的註解就說明了 | 12 | 12 | `pavlovia_to_sft_calib_csv.py:39`、`:203`、`:234–235`、`:147`、`:163–166` | 3.33 |
| T5 SFT 計畫檔的版本號在哪設定 | `version`（7 行命中），前 6 個都是說明文字，第 7 個才是 | 7 | 7 | `make_sft_calib_stimuli.py:377`（`common = dict(version=7, built="2026-12-23", ...`） | 2 |
| T6 部署檢查比的是什麼 | `compare`（:8、:109）；docstring :8–9 直接回答 | 2 | 約 15 | `check_pavlovia_deploy.py:8–9`、`:127–135`，檔案清單 `:35–40` | 3.33 |

說明：

- T2 記 2：一搜就到，但答案分在三處，而且「從哪來」那一段（`:168–171`）是在語法樹裡找名叫 `text` 與 `instruction_normal_text` 的元件，讀者只能相信 docstring。在 2 與 3.33 之間不能決定，取低。另外，無提示版頁面的改寫在另一個檔（`make_grt_nocue_stimuli.py:59–85`），是幾乎相同的第二份。
- T3 記 2：清單被拆成四段。`LAB_COLS` 中間夾了 `+ MT_COLS +`（:58），而 `MT_COLS`（:49）是呼叫 `mouse_measures.columns(...)` 算出來的，這些欄名在本檔看不到；另外 `D["extra_cols"]`（:45–46）到 :327 才接上。讀者拿不到完整清單。同樣取低。
- T5 記 2：值不是有名字的常數，藏在 `main` 裡一行 200 多字元的 `dict(...)` 當中；同一組的 GRT 產生器卻是最上面的 `VERSION = 7`（`make_grt_calib_stimuli.py:64`），兩個產生器做法不一致。
- T1 的提醒（不扣分）：改 `N_PER_LEVEL` 會同時改到無提示版頁面，因為那個建置直接跑這個檔的 `main`（`make_grt_nocue_stimuli.py:186–187`）；常數旁邊沒說。
- T6 的提醒（不扣分）：docstring 說比「大小與 SHA-256」，程式實際是直接比整個位元組內容（`:130`、`:135`），大小與雜湊只是印出來與存檔（`:136–137`）。結果相同。

## B. 符合 Builder 的想法（加權 10.8 / 20）

對工具的問法：讀者能不能看出「進什麼、出什麼、實驗室程式的哪個值最後到哪裡」，像理解「條件檔餵給迴圈」那樣。

做得到的部分：

- 每個檔的 docstring 都先寫執行指令與寫出哪些檔（例：`make_grt_calib_stimuli.py:4–6`、`pavlovia_to_grt_calib_csv.py:8–17`）。
- 兩個產生器把「從實驗室程式讀哪些名字」列成清單（`make_grt_calib_stimuli.py:107–117` 的 `CONSTANTS` 等；`make_sft_calib_stimuli.py:118–119` 的 `WANTED`）。
- `plan_static`（`make_grt_calib_stimuli.py:339–416`）幾乎就是一張「實驗室常數 → conditions.json 的鍵」對照表，例如 `:368` `timing = dict(fix_dur=C["Fix_Dur"], ...)`。
- SFT 產生器的每個函式第一行註明對應的實驗室函式與行號（`:149`、`:158`、`:253`、`:261`、`:285`），六個行號都核對過，正確。

扣分的構造（每種只列讀者第一次遇到的那一行）：

| 構造 | 第一次出現 | 為什麼讀者接不上 |
|---|---|---|
| 讀語法樹再 `exec` 執行片段 | `make_grt_calib_stimuli.py:150` | RUBRIC 明列的「exec / AST 技巧」；值怎麼進來無法用眼睛跟 |
| 函式裡再定義函式（閉包） | `make_grt_calib_stimuli.py:210`（`mod`），另 `:351`、`:443` | `make`（:443）用到外層的 `mixer`；`dim`（:351）是函式，別處 `dim` 是字串 |
| 臨時假類別塞進 `sys.modules` | `make_grt_calib_stimuli.py:213–229` | 為了在沒有 PsychoPy 時 import `AGRT`；必須讀類別才懂 |
| 帶 `__getattr__` 的包裝類別 | `make_grt_calib_stimuli.py:257–267` | 把模組包起來只換掉一個函式 |
| 用另一組全域變數重建函式 | `make_grt_calib_stimuli.py:276` | `types.FunctionType(...__code__, run_ns)`，旁邊沒有註解 |
| 裝飾器 + 產生器 + 執行時換掉另一模組的全域變數 | `make_grt_nocue_stimuli.py:157–172` | RUBRIC 明列的三項同時出現，而且它就是這個檔的主流程（`:186–187`） |
| 名字在使用之後才定義 | `make_grt_nocue_stimuli.py:99` 用 `FRAME_COMPONENT`、`component_kwargs`，定義在 `:110`、`:115` | 由上往下讀會以為漏了東西 |
| 一個函式包全部、內含巢狀 `def` 與多個 `lambda` | `pavlovia_to_grt_calib_csv.py:206`（`summary`），另 `:222`、`:269–270`、`:272`、`:277`、`:289`、`:296`、`:346` | 讀、檢查、換算、摘要、寫檔、印出都在 `convert` 裡 |
| `for ... else` | `make_sft_calib_stimuli.py:218–224` | 少見的語法，沒有註解 |
| 迴圈裡定義 `lambda` | `make_sft_calib_stimuli.py:277` | 有註解說明目的，但寫法擠在一行 |

各檔落點：`make_grt_calib_stimuli.py` 10（7–12 段：流程靠函式互叫，但 `main` 有分段註解、由上往下）；`make_grt_nocue_stimuli.py` 6（0–6 段：執行時替換承載主流程；docstring `:15–24` 是唯一的橋）；`make_sft_calib_stimuli.py` 11；`pavlovia_to_grt_calib_csv.py` 11；`pavlovia_to_sft_calib_csv.py` 14（結構在，但哪段是哪段要自己推）。

## C. 安全地改一個值（加權 10.2 / 15）

做得好的：兩個產生器最上面的常數有名字、有單位、有理由（`make_grt_calib_stimuli.py:72–100`，例 `RESP_LIMIT_S`、`GUARD_POLL_MS`、`MOUSE_MIN_INTERVAL_MS`；`make_sft_calib_stimuli.py:73–116`）。轉檔程式的欄位清單集中在最上面。

### 數字抽樣（從 m8.json 的「非 0/1/2、不在全大寫賦值內」清單出發，五個大檔合計 126 個）

讀了 56 個（另加一張 16 個數字的配對表，單獨算）：

| 檔 | 讀的數字（行號） | 真的是邏輯裡的裸數字或第二份 | 無害 |
|---|---|---|---|
| `make_grt_calib_stimuli.py` | `6`(:333)、`0.3`(:371)、`0.609`×2(:524)、`1e6`(:498)、`160`(:516)、`11, 3.3`(:526)、`0.62, 0.8`(:529)、`0.55`(:530)、`6.6`(:531)、`0.04, 2.52, 7.8`(:534) | 4 | 11（畫圖、單位） |
| `make_grt_nocue_stimuli.py` | `50`(:81)、`6`(:82)、`0.5`(:130)、`0.609`×2(:137)、`0.45`(:143)、`6.4`(:144)、`2.78`(:147) | 3 | 5 |
| `make_sft_calib_stimuli.py` | `200`(:218)、`83`(:244)、`30.0, 10.0`(:245)、`150.0, 100.0`(:311)、`[5]`(:347)、`42`(:372)、`7`(:377)、`300, 1000, 1000, 1000, 800`(:380)、`* 1000`(:380)、`1e6`(:406) | 14 | 2 |
| `pavlovia_to_grt_calib_csv.py` | `1e-12`(:120)、`1e-9`×3(:142–143)、`0.002`(:249)、`1000.0`(:249)、`50`(:285)、`50`(:319)、`60000.0`(:320)、`1000.0`(:227)、`11, 4.9`(:157)、`16`(:168) | 7 | 6 |
| `pavlovia_to_sft_calib_csv.py` | `[5]`(:131)、`1000.0`×3(:93、:149、:201) | 1 | 3 |

抽樣內：29 個是真的裸數字或第二份（52 %），27 個無害（48 %）。這個抽樣偏向邏輯行（畫圖函式只抽了一部分）；估計整份清單的比例是：GRT 產生器約 15 %、無提示版約 12 %、SFT 產生器約 60 %、GRT 轉檔約 25 %、SFT 轉檔 1/4。這幾個百分比是估計，不是逐一數出來的。

### 要改兩處以上才一致的值

1. 探測配對表：`make_sft_calib_stimuli.py:254`（清單）、`:99`（同內容的字串 `DFP_PLAN_LINE`）、以及實驗室程式 `SFT_WM_nochange_EN.py:414`。
2. SFT 線上時間：`make_sft_calib_stimuli.py:380` 的 `fix=300`、`feedback=800` 是實驗室程式裡裸數字 `0.3`、`0.8`（`SFT_WM_nochange_EN.py:126`、`:169`）的第二份，改實驗室那邊不會帶過來。
3. GRT 的 `cue_frame=1.0`、`cue_item=1.0`、`feedback_blank=0.3`：`make_grt_calib_stimuli.py:369–371` 手寫，是實驗室程式（`GRTv3_ada_EN.py:1948`、`:2613`）的第二份；註解說有測試核對，讀者手上沒有那個測試。
4. 全螢幕與縮放三個值：`make_grt_calib_stimuli.py:88–90` 與 `make_sft_calib_stimuli.py:108–110` 各寫一次（後者註解說明是同三個值）。
5. 歡迎頁文字（含「about 30 minutes」）：`make_grt_calib_stimuli.py:311–315` 與 `make_grt_nocue_stimuli.py:63–67` 一字不差兩份；SFT 的分鐘數則在 `MINUTES`（`make_sft_calib_stimuli.py:105`），與實際 trial 數無連動。
6. 頁面檔案清單三份：`make_grt_nocue_stimuli.py:49–50`（`COPIED`）、`make_sft_calib_stimuli.py:103–104`（`PAGE_FILES`）、`check_pavlovia_deploy.py:28–29`（`FIXED`）。
7. 專案名稱：`pack_stimuli.py:29`、`:38`；`check_pavlovia_deploy.py:30–32`；`pavlovia_to_grt_calib_csv.py:45–46`；`pavlovia_to_sft_calib_csv.py:36`；`make_sft_calib_stimuli.py:105`、`:116`、`:388–390`。加一個專案要改這些全部。
8. 音節長度 `0.609`：`make_grt_calib_stimuli.py:524` 與 `make_grt_nocue_stimuli.py:137`（只影響圖）。
9. 練習題數「six」：文字在實驗室程式，`:333` 與 `make_grt_nocue_stimuli.py:82` 用 `!= 6` 把關（會停下來提醒，算是有防護）。

### 會改錯地方的例子

- `pavlovia_to_grt_calib_csv.py:78` `EXP_NAME`、`:79` `SUFFIX`、`:47` `PLAN` 看起來是設定，其實沒有任何地方用到；真正生效的是 `:45–46` 的 `DESIGNS`。讀者改了前者，什麼都不會變。
- `make_grt_calib_stimuli.py:34–35` 的 docstring 寫滑鼠作答是 2.5 秒，常數 `:75` 是 `3.0`。讀者若只看說明會以為現值是 2.5。

## D. 每一塊的大小（加權 8.5 / 15）

- 最長的三塊：`convert`（`pavlovia_to_grt_calib_csv.py:183`，186 行，內部只有一個 `# ----` 分段註解 `:233`，還包了兩個巢狀 `def`）；`main`（`make_sft_calib_stimuli.py:310`，108 行，分段註解 `:330`、`:353`、`:376`、`:393`）；`main`（`make_grt_calib_stimuli.py:419`，90 行，分段註解 `:439`、`:461`、`:468`、`:473`）。其次 `plan_static`（`make_grt_calib_stimuli.py:339`，78 行，一個大 `dict`）。
- 最深巢狀：m8.json 記 `pack_stimuli.py` 的 `main` 為 5（`:32`，`if` 裡的 `for` 裡一個含兩層 `for` 的串列生成式）；五個大檔最深是 4（`pavlovia_to_grt_calib_csv.py:120–123`、`make_grt_calib_stimuli.py:455–456`、`make_sft_calib_stimuli.py:298–300`）。
- 超過 120 字元的行：九個檔合計 375 / 2192 = 17.1 %；超過 160 字元 71 行（3.2 %）。各檔：GRT 轉檔 93/385（24 %）、無提示版 39/195（20 %）、SFT 轉檔 50/253（19.8 %）、GRT 產生器 98/552（17.8 %）、SFT 產生器 56/422（13.3 %）。最長的行：267 字元（`make_grt_calib_stimuli.py:415`）、240（`pavlovia_to_grt_calib_csv.py:71`）、223（`pavlovia_to_sft_calib_csv.py:82`）。

長行是這一組在 D 上最大的扣分來源：函式大多不長，但很多行要橫向捲動兩三個螢幕寬，一行裡放了好幾個鍵或好幾句陳述（例：`make_grt_calib_stimuli.py:535–536` 一行五個以 `;` 相連的呼叫）。

## E. 命名（加權 5.2 / 10）

抽樣 40 個名字。沒問題的：`N_PER_LEVEL`、`N_FIXED`、`N_MASK`、`RESP_LIMIT_S`、`ZOOM_TOLERANCE`、`GUARD_POLL_MS`、`LAB_SCRIPT`、`LAB_COLS`、`ONLINE_COLS`、`MAIN_COLS`、`SET_KEYS`、`N_WARMUP_ONLINE`、`N_DFP_SETS`、`DE_GRID_STEP`、`level_name`、`upload_list`、`write_manifest`、`check_local`、`describe`、`resolve_set`、`nearest`、`block_summary`（22 個）。

有問題的（18 個）：

| 名字 | 位置 | 問題 |
|---|---|---|
| `PILOT` / `--pilot` | `pack_stimuli.py:19`；`check_pavlovia_deploy.py:111` | 名字說「前導實驗」，裝的是任何專案的資料夾名（`grt_calib`、`sft_main`） |
| `make_sft_calib_stimuli.py`、`pavlovia_to_sft_calib_csv.py`（檔名） | 檔頭 `:1–8`；`:1–3` | 名字說 calib，實際也處理 `sft_main`；`make_*_stimuli` 也寫 conditions.json 與複製頁面檔 |
| `strings["text"]` | `make_grt_calib_stimuli.py:170`、`:336` | 裝的是歡迎頁；名字沿用實驗室元件名 `text`，什麼都沒說 |
| `col`、`snd` | `make_grt_calib_stimuli.py:343`、`:433` | 是兩個 Psi 物件，不是顏色或聲音 |
| `C`、`K`、`ns` | `make_grt_calib_stimuli.py:342`、`:239`；`make_sft_calib_stimuli.py:143`；`fit_sft_calib.py:84` | 同一件事（從實驗室讀來的常數）三個名字，都只有一兩個字母，全檔通用 |
| `N_PER_LEVEL` | `make_grt_calib_stimuli.py:72` 對 `make_sft_calib_stimuli.py:74` | GRT 是「每個等級幾個噪音樣本」，SFT 是「每個等級幾個 trial」：一個名字兩件事 |
| `lv` | `make_sft_calib_stimuli.py:265`（四個水準的 dict）、`:402`（排序後的清單）；`make_grt_calib_stimuli.py:453`（一個等級的 dict） | 一個名字三種東西 |
| `plan` | `make_sft_calib_stimuli.py:254`（條件配對）、`:289`（trial 清單）；`pavlovia_to_sft_calib_csv.py:188`（索引，真正的計畫叫 `whole_plan`）、`:110`（整份計畫） | 一個名字多種東西 |
| `rel` | `pavlovia_to_grt_calib_csv.py:242`（放開按鍵的時間）、`:339`（相對路徑） | 同一個函式裡兩種意思 |
| `out` | `pavlovia_to_grt_calib_csv.py:111`（dict）、`:210`（列的清單）、`:148`（參數） | 三個函式三種東西 |
| `dim` | `make_grt_calib_stimuli.py:351`（函式）對其他檔的 `dim`（字串） | 兩種東西 |
| `fixed` | `make_grt_calib_stimuli.py:458`（樣本清單）對 `make_sft_calib_stimuli.py:294`（目標的 tuple） | 兩種東西 |
| `G`、`N`、`D`、`P`、`E`、`R`、`T`、`S` | `pavlovia_to_grt_calib_csv.py:103`、`:105`、`:193`、`:202`、`:119`；`pavlovia_to_sft_calib_csv.py:130`；`make_grt_calib_stimuli.py:517`；`pavlovia_to_grt_calib_csv.py:93` | 單一大寫字母，作用範圍遠超過 5 行（`P`、`D` 貫穿 186 行的 `convert`） |
| `mm`、`mx`、`my`、`mt`、`xd`、`yd`、`ts`、`ppd` | `pavlovia_to_grt_calib_csv.py:234–243` | 一串兩個字母的名字擠在十行內 |
| `fl`、`f3`、`fnum`、`med`、`num` | `pavlovia_to_grt_calib_csv.py:289`、`:346`、`:296`、`:270`、`:277` | 五個小 `lambda`，名字看不出差別 |
| `st`、`q`、`wi`、`de`、`dp` | `make_sft_calib_stimuli.py:225`、`:346`、`:297`、`:298`、`:244` | 一兩個字母，活過一個螢幕 |
| `_plan_static_calib`、`_component_kwargs_calib` | `make_grt_nocue_stimuli.py:88`、`:112` | 底線開頭的暫存名，放在模組層、隔很遠才用 |
| `bad_seed` | `pavlovia_to_sft_calib_csv.py:189` | 也計入「檔案不符」（`:194`），不只是種子 |

## F. 註解（加權 6.4 / 10）

該給分的：每個檔的 docstring 都說「為什麼」，而且是研究上的理由（為什麼三個噪音樣本 `make_grt_calib_stimuli.py:20–28`；為什麼線上版 trial 數不同 `make_sft_calib_stimuli.py:34–46`；為什麼有部署檢查 `check_pavlovia_deploy.py:11–14`；為什麼不能覆蓋舊檔 `fit_sft_calib.py:103–104`）。錯誤訊息用白話寫（`make_grt_calib_stimuli.py:332`）。

核對後確定今天已不對的註解：7 處。

| 位置 | 註解說 | 程式實際 |
|---|---|---|
| `make_grt_calib_stimuli.py:34–35` | 滑鼠作答的限制是 2.5 秒 | `RESP_LIMIT_S = 3.0`（:75） |
| `make_grt_calib_stimuli.py:100` | 「x 6 samples = 60 files」 | `N_PER_LEVEL = 3`（:72），是 30 個檔 |
| `make_grt_calib_stimuli.py:320` | 線上「options take a key」 | 線上只接受滑鼠（:326–327 不是滑鼠就停） |
| `make_grt_calib_stimuli.py:468` | 複製「說明頁的按鍵圖」與方框圖 | `IMAGES` 只有方框圖（:103，且該行註解自己說按鍵圖已不顯示） |
| `pavlovia_to_grt_calib_csv.py:10–11` | 實驗室程式在 `:1594-1607` 等六段行號寫出這些欄位 | 這六段現在沒有任何一行 `addData`（都是元件狀態的程式碼） |
| `pavlovia_to_grt_calib_csv.py:16` | `savePosterior` 在 `:2409` | 在 `GRTv3_ada_EN.py:2559`；:2409 是暫停實驗的參數 |
| `pavlovia_to_sft_calib_csv.py:7–9` | 欄位是實驗室那 15 欄「加 `row`」 | `COLS` 還有 `void`（:39） |

核對後正確的引用（不扣分，列出以示有查）：`make_sft_calib_stimuli.py` 的六個實驗室函式行號（:238、:248、:299、:373、:409、:420）；`make_grt_calib_stimuli.py` 引的 `GRTv3_ada_EN.py:220`、`:997`、`:1213`、`:1221`、`:1850`、`:1948`、`:2552`、`:2604`、`:2613`，`AGRT.py:86`；`pavlovia_to_grt_calib_csv.py` 引的 `:55`、`:958`、`:2550`，`AGRT.py:422`，`snr_runtime.py:149`；`fit_sft_calib.py:12` 的 QUICK 設定。

其他扣分：

- 這位讀者跟不上的用語：語法樹、namespace、stand-in、WASI、「DECISIONS 39 / 42 / 46」這類讀者手上沒有的文件編號（例 `make_grt_calib_stimuli.py:79`、`make_grt_nocue_stimuli.py:8`、`build_wasm.py:10–12`）。
- 難的地方沒有就地的說明：`make_grt_calib_stimuli.py:276`（重建函式）沒有註解；`pavlovia_to_grt_calib_csv.py:297–321`（25 個鍵的摘要）只有兩行註解；`build_wasm.py` 沒有任何行內註解。
- 很多註解掛在 150 字元以後的行尾（例 `pavlovia_to_sft_calib_csv.py:39`），不捲動看不到。
- 幾乎沒有「重述程式」的註解，這點不扣分。

## G. 殘留物（加權 7.0 / 10）

「沒人用」都用整個儲存庫的程式檔（不含 `archive/`）搜尋確認過。

- 沒人用的常數：`pavlovia_to_grt_calib_csv.py:47` `PLAN`、`:78` `EXP_NAME`、`:79` `SUFFIX`（只有定義那一行）。
- 沒用到的變數：`make_grt_calib_stimuli.py:433` 的 `col`（`main` 裡只用 `snd`）；`:527` 與 `make_grt_nocue_stimuli.py:140` 迴圈的 `name`。
- 重複 import：`make_grt_calib_stimuli.py:43` 與 `:298` 的 `hashlib`；`pavlovia_to_grt_calib_csv.py:102` 與 `:331` 的 `numpy`。
- `sys.path.insert` 在同一檔四處：`make_grt_calib_stimuli.py:56`、`:231`、`:247`、`:421`。
- 多餘的成對寫法：`pavlovia_to_grt_calib_csv.py:342` `(("colour", "colour"), ("sound", "sound"))`。
- 空白殘行：`make_grt_calib_stimuli.py:357`（`dict(` 中間一行只有空格）。
- 只為測試存在的字串副本：`make_sft_calib_stimuli.py:99` `DFP_PLAN_LINE`（唯一使用者是測試檔）。
- 重複的區塊：
  - `adapt_text`：`make_grt_calib_stimuli.py:307–336` 對 `make_grt_nocue_stimuli.py:59–85`（只差三個詞）。
  - `timeline_figure`：`make_grt_calib_stimuli.py:511–539` 對 `make_grt_nocue_stimuli.py:122–154`。
  - 「已存在且內容不同就停」：`pavlovia_to_sft_calib_csv.py:103–106`、`:159–162`、`:214–218`（GRT 轉檔改用匯入的 `write_if_same_or_new`，`:40`）。
  - `val`：`pavlovia_to_sft_calib_csv.py:174–176` 自己定義一份，GRT 轉檔則從 `pavlovia_to_perception_csv` 匯入同名函式。
  - 清空資料夾：`make_sft_calib_stimuli.py:316–318` 對 `:395–397`；量音檔長度：`:328–329` 對 `:338–339`。
  - 用語法樹讀實驗室常數寫了三套：`make_grt_calib_stimuli.py:143–161`、`make_sft_calib_stimuli.py:122–140`、`fit_sft_calib.py:39–54`。
- 沒有找到走不到的分支，也沒有「設了卻沒人讀」的開關（`REQUIRE_FULLSCREEN`、`SAVE_EVERY_TRIAL` 都寫進計畫檔）。

---

## 不計分的項目

### 卡關點（讀者會停下來、自己走不下去的地方）

1. `make_grt_calib_stimuli.py:143–161`（`lab_exec`）：走語法樹、把單一陳述編譯後 `exec`。實驗室程式的某個新常數沒被帶進來時，讀者無從查起。
2. `make_grt_nocue_stimuli.py:157–172`（`configured`）：裝飾器、`yield`、`setattr` 換掉另一個模組的十多個名字。讀者不會明白為什麼改這個檔的 `plan_static` 會影響另一個檔的 `main`。
3. `make_grt_calib_stimuli.py:257–282`（`_FixedSeed` 與 `mask_file`）：包裝類別加上用新全域變數重建函式；`:276` 沒有註解。
4. `make_grt_calib_stimuli.py:201–233`（`load_agrt`）：在函式裡定義假的 `StairHandler`、`TrialHandler` 並塞進 `sys.modules`。
5. `pavlovia_to_grt_calib_csv.py:272–321`：`convert` 裡的巢狀函式加一個 25 個鍵、每行 200 字元上下的摘要 `dict`；想加一個摘要欄位的人找不到下手處。

### 最有幫助的三點

1. 每個檔的 docstring 都先給「執行指令 → 寫出什麼檔 → 為什麼這樣做」，而且理由是研究上的理由。
2. 產生器最上面的具名常數（附單位與來由），以及明列「從實驗室程式讀哪些名字」的清單；轉檔程式的欄位清單集中在檔頭。
3. 出錯時用白話停下來並說該看哪裡（例 `make_grt_calib_stimuli.py:156`、`:332`；`pavlovia_to_sft_calib_csv.py:205–206`），讀者不必懂內部也知道下一步。

### 最省力的改進（只描述，未更動任何檔案）

1. SFT 產生器把 `version`、`built` 與五個時間長度（`:377`、`:380`）提到檔頭成為具名常數，與 GRT 產生器一致。影響 A（T5 約 +1.3）與 C（約 +0.4）。
2. 改正七處過期的註解（F 節的表）。影響 F，約 +1.0 到 +1.2；順帶降低 C 的誤改風險。
3. 刪掉 `PLAN`、`EXP_NAME`、`SUFFIX`、重複的 import、沒用到的 `col`。影響 G（約 +0.4）與 C（約 +0.2）。
4. 在兩個產生器與 GRT 轉檔的檔頭加十行左右的「地圖」，用 Builder 的話說：哪一段相當於設定、哪一段相當於條件檔、哪一段可以完全不讀；並在 `convert` 裡加五六個分段註解（讀檔、對照計畫、換算、摘要、寫檔、印出）。影響 B（約 +1.5 到 +2）與 D（約 +0.5）。
5. 把最長的 `dict` 行拆成一鍵一行（`make_grt_calib_stimuli.py:387–416`、`pavlovia_to_grt_calib_csv.py:297–321`、`make_sft_calib_stimuli.py:377–389`），並在 `LAB_COLS` 旁用註解寫出 `MT_COLS` 展開後的欄名。影響 D（約 +1 到 +1.5）與 A（T3 約 +1.3）。

### 把握程度

總分 64.2，區間 59–68。

- 最沒把握：B。工具沒有 routine 與 component，我把錨點換成「進什麼、出什麼、哪個值到哪裡」來判；另一位評分者對兩個產生器可能給 8 到 13 之間的任何值，整組約差 ±2。
- 其次：A 的 T2 與 T3 若都判 3.33，A 會是 18.7，總分約 66.9；C 的比例是抽樣加估計，不是全數。
- 比較有把握：D（來自量測檔）、F 的錯誤註解數（逐一對過程式）、G 的未使用名稱（搜尋確認）。

### Builder 產出檔的扣分來源

不適用：這九個檔都是手寫的工具，沒有 Builder 產生的樣板；扣分 100 % 來自手寫程式。

### 評分時的限制說明

只讀了任務指定的九個檔與 m8.json。為核對註解裡的行號與名稱是否存在，另外以單行查看的方式看過 `GRTv3_ada_EN.py`、`SFT_WM_nochange_EN.py`、`AGRT.py`、`snr_runtime.py`、`snr_audio.py`、`pavlovia_to_perception_csv.py` 的個別行。沒有執行任何程式、測試或連線，沒有更動儲存庫。讀 `online/` 的檔案時，工作環境自動附上了該資料夾的專案說明檔；評分沒有採用其中任何內容，所有證據都來自程式檔本身。
