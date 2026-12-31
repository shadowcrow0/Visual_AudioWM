# DECISIONS —— 自適應校準的每個決定：決定了什麼、為什麼、在哪裡生效

**這是什麼。** 這份文件記錄校準程式裡每一個「本來可以選別的做法、但我們選了這個」的決定，以及選錯會出什麼事。

**一個比喻。** 像房子的裝修紀錄：牆裡的管線為什麼這樣走、哪面牆是承重牆不能拆。三年後要改東西，先讀這個，
就不會拆錯牆。

三年後回來先讀這個。每條三段：**決定**（選了什麼）、**為什麼**（不這樣選會出什麼事）、**在哪**（程式裡哪一行）。
行號是 2026-10-04 核對過的；行號飄了就用 grep 找那個名字。
更長的推導在 `adaptive_vawm.md`、`adaptiveSFT/decisions_for_author.md`、`adaptiveSFT/issue.md`。

幾個會反覆出現的詞（詳細版在 `adaptive_vawm.md` 開頭）：
**salience** = 刺激有多容易分辨，**H / L** = 容易 / 困難兩個等級；**ΔE** = 顏色距離；**foil** = 探測時播放的
干擾子音；**AA 試** = 探測跟目標一樣的題；**假警報率** = AA 試裡按「不同」的比例；**lnrm2** = 兩個跑者賽跑的
反應時間模型；**漂移差** = 兩個跑者的速度差；**後驗** = 擬合後每個參數的可信分布，抽出來的每一筆叫 draw；
**PyMC** = 做貝氏擬合的 Python 套件；**Psi** = 逐試挑刺激的自適應程序；**SIC / MIC** = 從主實驗四格反應時間
算出的架構指標。

```
   VAWM_calibrate.py ──► data/<subj>_calib.json ──► make_adaptive_blocks.py ──► stimuli/block*.csv ──► VAWM_nobox.py
          │                                                                                                 │
   adaptive_vawm.py（校準邏輯）                                   analyze_vawm()（事後：SIC / MIC → 架構） ◄──┘
          │
   ../adaptiveSFT/adaptivesft/（Psi、lnrm2 擬合、反解、SIC）
```

讀法：上面一排是受試者會經過的四個步驟（校準 → 存檔 → 產生題本 → 主實驗）。`VAWM_calibrate.py` 只負責畫面，
真正的校準邏輯在 `adaptive_vawm.py`，它再去隔壁的 adaptiveSFT 借模型。

## 1. 校準方法：原始 adaptiveSFT（LNRM），不是 Psi
- **決定**：`METHOD = "lnrm"`。固定 6 個強度各 8 試 + 1/3 AA 試，收正確率 + RT，區塊結束擬合 lnrm2，反解漂移差。
- **為什麼**：老闆要的是 Houpt 2018–2019 的方法（RT 也進模型）。選 Psi 就只用對錯、丟掉反應時間，
  跟 Houpt 的做法不一樣，結果不能直接比。Psi 版（只用正確率）保留當備案，不需要 PyMC。
- **在哪**：`VAWM_calibrate.py:73`；`adaptive_vawm.py` 的 `LNRMCalibrator` / `PsiCalibrator`。

## 2. 目標是「漂移差」，不是「正確率」（adaptiveSFT 決定 B）
- **決定**：H / L 由 `2·(α·u + α₂·u²) = H_TARG / L_TARG` 反解，單位是兩個累積器的漂移差 z₂ − z₁。
- **為什麼**：主實驗（SFT）看的是反應時間能不能拉開，而「兩個跑者的速度差」直接決定反應時間；
  瞄準正確率是繞一圈。`decisions_for_author.md` A.6 第 3 點：正確率目標和漂移差目標只差一個 varZ，SFT 要的是 RT 拉得開，
  漂移差直接對應 RT。老闆 2026-10-02 選 B。
- **在哪**：`VAWM_calibrate.py:77`；反解公式 `adaptiveSFT/adaptivesft/salience.py:84`（`adaptiveSFT_functions.R:229-232` 逐字）。

## 3. 目標值 8.0 / 1.3（Houpt 原設定）；2026-11-03 從 2.0 / 0.5 改回
- **決定**：`H_TARG, L_TARG = 8.0, 1.3`（配 `LINK = "quadratic"`），顏色層級同時開到 ΔE 90（決定 7）。
- **為什麼**：研究目標是 coactive，它要 D+、D−、MIC 三個檢定同時顯著，H 和 L 的差距越大越容易。
  `adaptiveSFT/results/power_scan_fine.txt`（Arc，每目標 50 位 DDM 模擬受試者，a = 3, v = 2）的 coactive 判對率：

  ```
     每格 n          84     100    150    250
     2.0 / 0.5      0.18   0.28   0.36   0.56
     8.0 / 1.3      0.60   0.72   0.86   0.88
  ```

  2.0 / 0.5 是 2026-10 的決定，理由是「8.0 的 H 會超出顏色能呈現的範圍」——那是以 `LEVELS_COLOUR` 的上限 45 當範圍。
  2026-11-03 實際算過：隨機目標色往任何方向推到 ΔE 100 仍在 sRGB 色域內（150 個目標 100% 可達），
  所以範圍是層級表自己設的，不是刺激的限制。改回 8.0 / 1.3，層級開到 90。
  仍要注意：(1) 聲音軸的上限是混淆表最不像的那一對（x = −0.3），8.0 的 H 可能超出，校準的 `in_range` 會告訴你；
  (2) 真人的 α（pilot ≈ 0.2）比模擬受試者鈍很多，H 要多大 ΔE 得等校準資料。
  ogival 的 L = 10 上限下 8.0 / 1.3 = 80% / 13%，所以 `LINK = "ogival"` 也配這組。
- **在哪**：`SFT_WM_change.py` / `SFT_WM_nochange.py`（含 `_EN`）、`make_simple_psyexp.py`、`VAWM_calibrate.py` 檔頭；預設值 `adaptive_vawm.py` 的 `H_TARG_DEFAULT` / `L_TARG_DEFAULT`。

## 4. 模型用 lnrm2（quadratic），ogival 是備案
- **決定**：`LINK = "quadratic"`。
- **為什麼**：quadratic 的原始 Stan 檔還在，Python 版算出來的答案跟它對過，所以可以相信；ogival 的原檔遺失，
  現在的版本是照文件猜著重建的，沒有東西可以對。`lnrm2.stan` 是 repo 裡唯一還在的原檔，Python 版對過 Stan（Arc、cmdstanr 2.40.0，五個參數後驗平均差
  ≤ 0.01 SD，`adaptiveSFT/tests/test_lnrm_vs_stan.py`）。ogival 的 `lnrm2a.stan` 已遺失，是重建（½L·inv_logit、L = 10）。
- **在哪**：`VAWM_calibrate.py:78`；`adaptiveSFT/adaptivesft/models.py:118`。

## 5. 反解只用 α₂ < 0 的後驗 draw
- **決定**：`alpha2_rule = "filter"`。
- **為什麼**：反解是解一條開口向下的二次方程式；後驗裡有些 draw 的 α₂ 是正的（開口向上），公式在那些 draw
  會給出負的顏色差，一起平均就把答案拉成負數。WM 資料下約三成 draw 的 α₂ > 0，R 的公式在那些 draw 給負根，全部平均會得到 −49 之類的值
  （`tests/test_adaptive_vawm.py` 第一版就撞到）。中位數與 filter 後的平均一致。`"all_draws"` 是 R 字面。
- **在哪**：`adaptive_vawm.py:415`；規則實作 `adaptiveSFT/adaptivesft/salience.py:96-125`。

## 6. 強度進模型前先縮放
- **決定**：顏色 `u = ΔE / 10`；聲音 `u = x + 2.7`。
- **為什麼**：模型的先驗是為「幾個單位」的強度設計的；ΔE 直接塞到 45，參數會被擠到很小的尺度。聲音軸的數字
  是負的，而反解公式固定取「較小的根」，負數會讓它取錯邊。lnrm2.stan 的先驗是 α ~ N(0, 2)、α₂ ~ N(0, 1)，ΔE 到 45 會讓 α 掉到 0.05 的尺度。聲音 x 是負的
  （−2.66…−0.3），R 的反解公式取「較小根」，x 為負時會取錯根，平移到 ≥ 0 才對。
- **在哪**：`adaptive_vawm.py:101`、`to_model_units` `adaptive_vawm.py:301`。

## 7. 強度層級
- **決定**：顏色 ΔE [2, 6, 12, 25, 50, 90]（2026-11-03 從上限 45 開到 90，配目標 8.0，決定 3）；聲音 x [−2.6, −2.1, −1.6, −1.1, −0.7, −0.3]。
- **為什麼**：層級要蓋住受試者可能落的範圍，否則校出來的 H 或 L 會掉在我們沒測過的地方。現有手工 csv 的 L 在 ΔE 20–30、H 在 25–50，層級要蓋住它們；最低 2 是因為模擬受試者的 L 反解到 3。
  聲音層級是整個混淆表的範圍，每試貼到目標子音實際有的 foil（`foil_for`）。
- **在哪**：`adaptive_vawm.py:97-98`、`adaptive_vawm.py:212`。

## 8. 兩個軸的定義
- **決定**：顏色 = CIELAB 歐氏距離（ΔE76）；聲音 = −log10(混淆次數 + 1)，次數少 = 好分 = H。**（聲音軸 2026-11-10 改為 d′，見第 21 條。）**
- **為什麼**：校準量出來的數字要能直接填進主實驗的題本。用現有題本同樣的單位，主實驗程式一行都不用改；
  換單位就要改 `VAWM_nobox.py`。與現有 `block*.csv` 的 `*_deltaE` 和 `*_count` 同單位，`VAWM_nobox.py` 不用改。
  ΔE76 是 `colorpool.py:9-10` 的定義（不是 ΔE00）；混淆表是 `generate_trials.py` 的 Miller & Nicely 1955。
- **在哪**：`adaptive_vawm.py` 的 `delta_e`、`audio_x`。

## 9. AA 試佔 1/3，用來估假警報率
- **決定**：`P_MATCH = 1/3`；AA 試不進模型，只算「答不同」的比例當 FA。
- **為什麼**：在「相同／不同」作業裡，受試者就算什麼都沒看出來也會有一定比例按「不同」，曲線的底不是 0；
  沒有 AA 試就量不到這個底線，也看不出受試者有沒有亂按。yes/no 作業的心理計量函數下漸近線不是 0，Psi 版要 FA 當 lower；lnrm 版拿它檢查受試者有沒有亂按。
  不到 5 筆 AA 試就用 `floor_guess = 0.10`。
- **在哪**：`VAWM_calibrate.py:74`；`false_alarm_rate` `adaptive_vawm.py:293`。

## 10. 校準試次的作業 = 主實驗的作業
- **決定**：校準試次完整跑 study（兩色兩音）→ probe → y/n，不是單純的辨別作業。
- **為什麼**：用單純的「兩個顏色比一比」校出來的差距，拿到要記東西的主實驗會變得太難——校到的值要反映工作記憶負荷下的極限，不是裸知覺。代價是每試 ~8 s，所以每區塊只 72 試。
- **在哪**：`VAWM_calibrate.py` 的 `run_trial`；`make_colour_trial` / `make_audio_trial`。

## 11. 實驗機器需要 PyMC；分析在 Arc
- **決定**：lnrm 版在實驗中即時擬合，所以實驗機器要 Python ≥ 3.10 + PsychoPy + adaptiveSFT 同一環境。
- **為什麼**：校完才能出主實驗的題本，所以擬合一定要在受試者還坐在那裡的時候做完。擬合 20–40 s，受試者等得起；分開兩次跑受試者要回來兩趟。Arc 沒螢幕沒聲卡只能跑測試與分析。
  Arc 上那個 `psychopy-env` 是 Python 3.6，裝不了 adaptiveSFT，別用。
- **在哪**：`adaptive_vawm.md` 的「一次性」；鎖定的套件版本在 `adaptiveSFT/requirements-lock.txt`。

## 12. 順手修的 bug：練習回饋永遠 Incorrect
- **決定**：鍵盤的 `'y'` / `'n'` 對到 `rule.csv` 的 Cedrus 代碼 `'4'` / `'3'`。
- **為什麼**：答案表是為 Cedrus 按鍵盒寫的，鍵盤送來的是字母，兩邊對不上，練習階段不管怎麼按都說你錯。`rule.csv` 的 `ResponseBox` 欄是 Cedrus 按鍵碼，鍵盤版收到的是字母，查表永遠失敗。主實驗不算 Acc，不受影響。
- **在哪**：`VAWM_nobox.py:2132`。

## 13. GRTv3_ada：study 後加 0.3 s 視聽遮蔽
- **決定**：`MASK_DUR = 0.3`，視覺 = 四角亮度像素噪音，聽覺 = 語音形狀噪音（0 dB SNR 的噪音位準）。
- **為什麼**：老闆要求。遮蔽會讓作業變難，所以加了之後之前沒遮蔽時量到的校準值不能沿用，要重校；亮度噪音遮不遮得掉色度記憶是開放問題。
- **在哪**：`GRTv3_ada.py` 的 `MASK_*` 參數區與 `mask` routine。

## 14. 擬合改走 `fit_lnrm_v2`：似然用 PyMC 內建的 `LogNormal`
- **決定**：校準（`LNRMCalibrator.finish`、`SFT_WM_*` 的 `fit_calibration`）呼叫 `adaptivesft.models_v2.fit_lnrm_v2`，不再是 `models.fit_lnrm`。
- **為什麼**：v1 的 lognormal 密度與存活函數是手寫的；v2 用 `pm.logp(pm.LogNormal.dist(...))` 和 `pm.logcdf(...)` 拼出賽跑似然，再包進 `pm.CustomDist`，比較好對照教科書、也比較好讓後人（和老闆）檢查。兩版 logp 差 < 1e−7，後驗與 Stan 一致（`scripts/proof_pymc_lognormal.py`）；回傳格式相同，`find_salience` 不用改。PyMC 本身沒有「lognormal race」分布，所以 race 仍然要自己組。
- **在哪**：`adaptive_vawm.py` 的 `finish`；`SFT_WM_change.py` / `SFT_WM_nochange.py` / `make_simple_psyexp.py` 的 `fit_calibration`；模型在 `adaptiveSFT/adaptivesft/models_v2.py:36-37`。

## 15. 主實驗每組 16 個探測 = Houpt Table 3 的 1/16 配比，target 併成一個水準
- **決定**：`set_probes()` 每組抽 AA ×4、HA / LA / AH / AL 各 ×2、HH / LH / HL / LL 各 ×1（各自隨機探測目標 1 或 2），打散；`SETS_PER_BLOCK` 24 → 14，6 × 14 × 16 = 1344 個探測（與舊的 1296 相當）。
- **為什麼**：Houpt, Blaha, McIntire, Havig & Townsend (2014) Table 3 是兩個來源各 {H target, L target, H distractor, L distractor}，16 格各 1/16。本實驗 target（相同）只有一個水準，把 target 的兩列兩欄併起來：A×A = 4/16、單 distractor 各 2/16、雙 distractor 各 1/16，分母是 16；「相同」佔 25%。
  曾短暫改成 3 × 3 各 1/9（等刺激率）：SIC 每格較多（144 / 場次）但「相同」只剩 11%，反應偏誤大，而且不是 Table 3 的配比，改回。
  代價：雙因子四格只拿到 1/4 的探測，每場次每格 84（power scan 建議 250，約需 4000 個探測）。更早的原版是 2 AA + 3 個雙通道隨機（每格 108）。
- **怎麼對到 Houpt et al. (2014) 的術語**（p. 322：target / distractor 由實驗者指定，對 redundant target 做 AND 決定 = 對 redundant distractor 做 OR 決定）：
  target = 與學習項目相同（A），**只有一個水準**（刻意把 target 的難易度拿掉）；distractor = 不同，H（差很多，快）/ L（差一點，慢）。
  作業是「兩個都 match 才按 y」（AND 作業：規則由反應對應定義，p. 321-322）；SIC / MIC 用 H/L × H/L 四格（redundant distractors）**按 n 的 RT**。
  邏輯上一個 mismatch 就足以按 n，但受試者實際是第一個就停還是兩個都看完才按，是 SIC 要診斷的事：`sicGroup` 在
  parallel-OR / parallel-AND / serial-OR / serial-AND / coactive 五類裡判，**不要事先限定成 AND 或 OR 的預測**。
  target 側（A × A 只有一格）沒有顯著度因子，算不出 target 側的 SIC——這是只留一個 target 水準的代價。
  `vawm_to_dfp_rows` 已照這樣做：HH / HL / LH / LL 的 correct = 按 n；AA 的 correct = 按 y。
- **在哪**：`SFT_WM_change.py` / `SFT_WM_nochange.py`（含 `_EN`）與 `make_simple_psyexp.py` 的 `nine_probes`；`VAWM_nobox.py` 的 `generate_stratified_conditions`；圖說 `figures/experiment_procedure.md` (C)；分析 `adaptive_vawm.py` 的 `vawm_to_dfp_rows`。

## 16. 校準縮短：每個維度 58 試（約 8 分鐘），兩個維度約 17 分鐘
- **決定**：`N_PER_LEVEL` 8 → 5、`P_MATCH` 1/3 → 1/4、`N_FILLER` 24 → 8；層級維持 6 個；`N_WARMUP` 8 → 10（先改 4，再改 16 讓第一次做的人先學會規則，11-03 受試者回報 16 太長，定 10）。
  每個維度：10 暖機 + 30「不同」+ 10 AA + 8 填充 = 58 試 ≈ 8 分鐘，其中 40 試進擬合；兩個維度 ≈ 17 分鐘。原本是 8 + 48 + 24 + 24 = 104 試（約 15 分鐘 / 維度）。
  指導語加了「每一題都要按 Y 或 N，沒作答的題不能用」——pilot 72 試有 7 試無作答，那些題從擬合裡消失。
- **為什麼**：每試約 8.5 s，大半是 4.3 s 的學習段（校準要在 WM 負荷下量，不能砍），只能砍試數。暖機、AA、填充不進擬合，砍了不影響 H / L；
  每層 8 → 5 讓 α / α₂ 的後驗區間寬約 20–25%。原本想改成 5 層 × 6（拿掉 ΔE 2，pilot 在那層的正確率 .38 ≈ 猜），但敏感的受試者
  （模擬 α = 1）反解出的 L 會落在 ΔE 2.8，低於 6 就變成外插（`in_range` 失敗），所以留 ΔE 2 當低端的錨，改成 6 層 × 5。
  前提：受試者要有作答——pilot 72 試有 7 試無作答，擬合只剩 41 試；試數少了之後無作答率要壓低（指導語強調一定要按）。
- **在哪**：`SFT_WM_change.py` / `SFT_WM_nochange.py`（含 `_EN`）檔頭、`make_simple_psyexp.py`、`VAWM_calibrate.py`、`adaptive_vawm.py` 的 `LEVELS_*` 與 `LNRMCalibrator` 預設值；圖 1 (A)(D) 與圖說。

## 17. 探測一出現就收按鍵；已放開的鍵也要收
- **決定**：`probe_trial` 從探測出現那一幀開始每幀收 y / n（RT 從探測出現算），探測畫面仍固定 1 s；收鍵同時查 `waitRelease=False`（還按著）和 `waitRelease=True`（已放開）。
- **為什麼**：2026-11-03 真人回報按了 n 卻被記成沒作答。原本探測那 1 秒不收鍵，結束後才查 `getKeys(waitRelease=False)`；PsychoPy 2026 的這個呼叫只回傳「還按著」的鍵，快按快放的在查之前已放開，就不見了。pilot（10-19）的 7 試無作答可能就是這個。
- **在哪**：`SFT_WM_change.py` / `SFT_WM_nochange.py`（含 `_EN`）的 `resp_keys` / `probe_trial`。

## 18. 用 nochange 版，change 版封存
- **決定**：正式實驗跑 `SFT_WM_nochange.py`（`_EN`）：校準時另一個維度的靶整區塊固定。`SFT_WM_change*.py` 移到 `archive/`，打包（`make_run_bundle.py`）只放 nochange。
- **為什麼**：2026-11-03 定案。校準要量的是「正在校的維度」的敏感度，另一維度固定可以少一個每試都在變的來源。
- **在哪**：`archive/SFT_WM_change.py`、`archive/SFT_WM_change_EN.py`；`SFT_WM_nochange.py` 的 `OTHER_TARGETS_CHANGE = False`。

## 19. 聲音軸的候選：Miller & Nicely 的特徵距離，不是噪音混淆次數（2026-11-09，待純知覺測試驗證）
- **發現**：`generate_trials.py` 的混淆次數是 M&N 在三個 SNR 的噪音混淆加總。噪音蓋不掉 voicing，所以 p–b、k–g 這種只差 voicing 的對次數 = 1，被當成「最不像」；
  現在校準「最不像」那層（x = −0.3）的配對平均只差 2.4 個特徵，最像那層 1.1 個，整條軸只從 1.1 走到 2.4。在記憶裡（Wickelgren 1966）和對非母語者，只差 voicing 的對反而最難。
  而且表只收每個子音 6 個 foil（96 對），差 4–5 個特徵的對（s–m、ʃ–m、ʃ–n、f–n、θ–m…）大多沒用上。
- **候選做法**：以「差幾個 M&N 特徵」（1–5）當不相似度，用全部 120 對。`adaptive_vawm.py` 已加 `MN_FEATURES` / `feature_distance` / `foils_at_distance`；
  `sound_perception_EN.py --axis features` 先在純知覺下驗證差 5 個特徵的 d′ 是否明顯高於差 1 個。驗證過了再換實驗裡的聲音軸（`audio_x` / `foil_for` / `LEVELS_AUDIO` / 模型單位）。
- **在哪**：`adaptive_vawm.py`（特徵表）、`sound_perception_EN.py`（`--axis features`）。

## 20. 聲音配對改成固定表 `stimuli/sound_pairs.csv`，不再每次隨機抽
- **決定**：`make_sound_pairs.py` 從 Luce 距離（`consonant_distance.py`，−12/−6/0 dB 平均）一次產生 80 對：5 個距離層級 × 16 個目標子音各一個 foil，說話者 12 位輪流指派，目標與 foil 同一位說話者。`sound_perception_EN.py` 預設跑這張表（80 不同 + 40 相同 = 120 試，約 7 分鐘），只有呈現順序隨參與者打散。
- **為什麼**：11-09 受試者要求刺激固定、可檢視；Luce 只在離線算距離時用，實驗程式只讀表。表裡每一列都有 x（Luce 距離）、差了哪些特徵、是否貼齊（2 列：t 第 3 層、z 第 5 層）。
- **在哪**：`make_sound_pairs.py`、`stimuli/sound_pairs.csv`、`sound_perception_EN.py`（`--axis pairs|dprime|features`）。主實驗的聲音軸 11-10 改成同一來源的 d′（第 21 條）。

## 21. 主實驗與校準的聲音軸改成 d′（Miller & Nicely 的 Luce 距離 × 0.911），不再用 −log10(混淆次數)（2026-11-10）
- **決定**：`stimuli/consonant_dprime.csv`（240 個有序對，`make_sound_pairs.py` 產生）是唯一的聲音軸來源。`adaptive_vawm.load_dprime()` 讀它，`foil_for` 在 d′ 上找最接近的干擾子音，`audio_x(d′) = d′`。`LEVELS_AUDIO = [0.4, 0.9, 1.5, 2.3, 3.3, 4.5]`，`AUDIO_SHIFT = 0`（d′ 已是正數，進 lnrm 不平移）。校準結果的 `extra` 改存 `dprime_high / dprime_low`；block csv 與 `practice.csv` 的欄位 `audio*_H_count / _L_count` 改名 `_dprime`（`VAWM_nobox.py` 不讀這兩欄）。校準期間另一維度的暫定 H / L：d′ 4.3 / 1.0。目標數（2 色 + 2 音）、探測比例、試次數都不動。
- **為什麼**：(1) 舊軸是三個 SNR 的混淆次數加總的對數，不是知覺單位，而且把只差 voicing 的對排到最遠端；(2) 用 mdsdt 對 M&N 的 14 個 2×2 子設計做 GRT 擬合，28 個單特徵對的 d′（−6 dB）對 Luce 距離是過原點直線 d′ = 0.911·luce（Pearson .98），所以 Luce 距離就是 d′；(3) 擬合也顯示「差幾個特徵」不能當尺——同樣差一個 place，p–t 是 0.46、b–d 是 2.5——所以尺必須按對查表，這正是 d′ 表的形式；(4) 11-03 純知覺資料的命中率隨這個尺單調上升（.71 → 1.00）。全部在 `review/GRT擬合MN_B路線_D2.md`。
- **代價**：d′ 在純知覺上 ≳ 2 就是天花板，所以層級 2.3 / 3.3 / 4.5 之間的差只會在記憶負荷下出現；11-03 在負荷下連 4 以上的對都在猜測率。換尺不解決負荷問題，那是另一個決定（還沒決定的）。
- **在哪**：`adaptive_vawm.py` / `_EN`（`load_dprime`、`foil_for`、`LEVELS_AUDIO`、`AUDIO_SHIFT`、`make_result`、`write_blocks`、`CSV_COLUMNS`）；`SFT_WM_nochange.py` / `_EN`（`DPRIME`、`foil_near`、`PROV_DPRIME_*`、`fit_calibration`、`make_study_set`）；`sound_perception_EN.py --axis dprime`；`make_simple_psyexp.py`；`stimuli/consonant_dprime.csv`、`stimuli/practice.csv`；測試 `tests/test_adaptive_vawm.py`（`test_dprime_table_and_axis`、psi/lnrm 聲音觀察者的參數改到 d′ 單位）。

## 22. 一份程式只留一份：zh 版與舊流程移到 archive/，常數單一來源，規則寫進 ARCHITECTURE.md（2026-11-17）
- **決定**：每支腳本只留 `*_EN.py`（實驗機跑的那份）；中文註解的孿生檔（`adaptive_vawm.py`、`SFT_WM_nochange.py`、`debug_adaptivesft.py`、`GRTv3.py`、`GRTv3_ada.py`）凍結到 `archive/zh_comments/`；舊流程 `VAWM_nobox.py`、`VAWM_calibrate(_EN).py`、`make_adaptive_blocks(_EN).py`、`make_simple_psyexp.py`、三個 `.psyexp`、`generate_trials.py` 凍結到 `archive/legacy_vawm_nobox/`。`SFT_WM_nochange_EN.py` 改成從 `adaptive_vawm_EN.py` import `LEVELS_*` 與 `H_TARG / L_TARG`，不再自己定義。VAWM_run 的 .bat 全部經 `_env.bat` 取 PsychoPy 路徑。`debug_adaptivesft_EN.py` 有 ✘ 就 exit 1。受試者看到的任何東西（文字、按鍵、時序、回饋）沒有改。
- **為什麼**：AST 比對證實 zh/EN 只差 print/raise 的語言，每個修改卻要做兩次；舊流程 7000+ 行留在根目錄會被當成現行程式讀掉 token；同一常數兩處定義已經造成過不一致。
- **在哪**：`ARCHITECTURE.md`（§3 唯一來源表、§6 更新流程、§7 寫法、§8 做什麼任務讀哪些檔）；`archive/*/README.md`。**本檔第 1–21 條引用的 `adaptive_vawm.py` / `VAWM_calibrate.py` 等檔名是當時的檔名，照舊不改；現行對應是 `adaptive_vawm_EN.py`，`VAWM_calibrate.py` 的參數現在在 `adaptive_vawm_EN.py` 檔頭（見 ARCHITECTURE §3）。**

## 23. 顏色校準層級改成 ΔE [8, 14, 20, 28, 40, 90]（2026-11-18）
- **決定**：`LEVELS_COLOUR = [8, 14, 20, 28, 40, 90]`，取代 [2, 6, 12, 25, 50, 90]。四級落在 12–30 的斜面上，90 留一級確認天花板。目標值、試次數、每級 5 試都不動。
- **為什麼**：三位受試者（yycy 11-03、yyc1110 11-10、EN01 11-18）在 2 與 6 的正確率都是 .0–.2，等於「一樣」試的誤報率，是地板；50 與 90 三人 15 試只錯 2 次，是天花板；七八成正確率（L 目標 1.3 對應約 .78）全部落在 12 與 25 之間。舊層級六級只有兩級在斜面上，α 的後驗跨零（EN01 P(α<0)=.5），反解 H 時少數 α<0 的 draw 給出 −10⁴ 量級的負根，平均翻負，再被 `SFT_WM_nochange_EN.py:350-353` 的 clip 與 `low >= high → low = lo_lim` 兩條規則改寫成 H = L = 2，EN01 的 576 試主實驗就這樣用兩個看不出差別的顏色跑完（AH/AL 正確率 .11/.14）。舊的下緣 2 是依模擬受試者的 L=3 定的（決定 7），真人在 WM 負荷下 L 是 39–45。
- **沒一起改的**：(1) 負根的平均與 clip 規則（見「還沒決定的」）；(2) `PROV_DE_L = 6`（聲音校準期間暫用的顏色 L）照三人資料是看不見的，要不要跟著搬到 20–30 待定；(3) 聲音層級——兩位英語 OK 的受試者六級幾乎全在天花板，斜面在 d′ 0.8 以下而 d′ 表沒有那一段，搬層級無解，是刺激對的問題。
- **在哪**：`adaptive_vawm_EN.py:109`；`figures/make_procedure_figure_en.py:210`（示意圖）；`SFT_WM_nochange_EN.py` 由 import 取得。`debug_adaptivesft_EN.py:230` 與 `tests/test_adaptive_vawm.py:116,146` 的 [2,6,12,20,30,45] 是模擬觀察者自己的層級，與實驗無關，不改。

## 24. SFT 的聲音加語音形噪音：整場一個 SNR，噪音種子 = hash(試次, 位置)，探測另一個種子（2026-11-18，SNR 值待 pilot）
- **決定**：`SFT_WM_nochange_EN.py` 新增 `SND_SNR_DB`（預設 `None` = 乾淨，行為與之前完全相同）。設定後每一個語音呈現都由 `sft_noise.py` 即時混進語音形噪音，整場同一個 SNR；H / L 的差異仍然只有子音對。噪音種子 = `sft_noise.seed_for(<phase>, <試次識別>, <slot>)`（blake2b，跨機器穩定），學習項目 s1 / s2 與探測各一個種子；種子不含受試者編號，所以每個人在同一試同一位置聽到相同的噪音（固定刺激集，跟決定 20 把聲音對釘成表同一個精神）。每列資料寫 `snd_snr_db`、`snd_seed_s1 / s2 / probe`，`sft_noise.rebuild(wav, db, seed, path)` 逐位元重建。`sound_perception_EN.py --snr <dB>` 用同一套做 pilot。
- **為什麼**：(1) d′ 表 240 對裡只有 14 對 < 0.8，兩位英語 OK 的受試者（yyc1110、EN01）六級幾乎全在天花板，L 校出來 0.93 / 1.57 仍是天花板，（→ 第 37 條更正：下面這組數字是顏色的分組，聲音的是 p = .19 / .85、正確率 .97 / .85）EN01 主實驗聲音 H / L 的存活函數分不開（單尾 KS，預期方向 H 較快 p = .39、違反方向 p = .55；正確率 .92 / .90。**更正 2026-11-24**：原文只寫「KS p = .55」，那是違反方向的檢定；結論不變）；斜面在尺的左邊外面，搬層級無解。(2) 噪音把所有對的 d′ 一起往 0 壓，整把尺左移；這正是 Miller & Nicely 產生那些矩陣的操弄，d′ 表要用 M&N 同一 SNR 的矩陣重算（`consonant_distance.confusion_distance(snrs=(x,))`），不是乘係數——噪音對 place 線索壓得比 voicing / nasality 重，排序會變。(3) SNR 是環境常數不是層級，不進變異來源；種子綁試次與位置、不綁條件、更不綁顏色（綁顏色會讓兩個通道不獨立）。(4) 探測必須換種子：同一段噪音重播的「一樣」是波形相同，受試者可以配噪音紋路；不同噪音的「一樣」才是同一個子音。
- **技術**：噪音前導 150 ms、尾 100 ms（起始不確定性，同 snr_audio），最長檔 0.93 s < 播放的 1 s；SNR 以 token 有效段（起始到結尾，−40 dB re 峰值）的 RMS 定義，混後整段正規化到 `snr_audio.OUTPUT_RMS`；LTAS 由 192 個 token 合併估計——token 的取樣率是說話者別的（15000–17000 Hz，5 種），所以 LTAS 在共同頻率軸上平均、噪音按各檔取樣率生成。乾淨模式播原檔（未正規化），所以乾淨與混音兩種模式的音量不同，pilot 比較 SNR 條件時不要混用乾淨條件當基準。
- **還沒定**：~~SNR 的值~~ → 第 27 條定為 +3 dB（2026-11-26）。以下是當時的 pilot 計畫：pilot：`sound_perception_EN.py --axis dprime --snr -6`（和 −12、0）各一位聽者，看 (a) 哪個 SNR 讓 d′ ≤ 1.5 那幾級掉到七成、d′ ≥ 3 還在天花板附近，(b) 12 位說話者在該 SNR 的排序跟 M&N 一致；然後重算 `stimuli/consonant_dprime.csv`（決定 21 的流程、換 SNR 參數），再把 `SND_SNR_DB` 設上去。
- **在哪**：`sft_noise.py`（純 numpy，`python sft_noise.py` 自檢；`tests/test_sft_noise.py`）；`SFT_WM_nochange_EN.py`（`SND_SNR_DB`、`snd_path`、`run_calib_trial(..., tag)`、`run_sets`）；`sound_perception_EN.py --snr`；`debug_adaptivesft_EN.py` 第 8 項；`make_run_bundle.py` FILES。

## 25. 校準改成「L = 50% 點、H = 到頂 90%」，模型 = Houpt 的 ogival（lnrm2a）+ 判準 b₀，顏色層級上端改 45 / 70（2026-11-18）
- **決定**：`SFT_WM_nochange_EN.py` 的校準擬合改走 `adaptive_vawm_EN.fit_points`：`fit_lnrm_v2(link="ogival", L="estimate", bias=True)`（adaptiveSFT 新增 `bias` 參數：d_eff = b₀ + ½L·logistic(slope·(x − mid))，b₀ ~ Normal(0, 2)），再用 `adaptivesft.salience.find_points` 取兩個點：**L = 50% 點**（d_eff = 0，兩個累積器同時到）、**H = 到頂點**（logistic = `CALIB_PLATEAU` = .9，d 到天花板九成，之後再加強度 RT 不再變快）。點估計用後驗**中位數**。Houpt 的漂移差目標 8.0 / 1.3 不再用來定刺激，只留給 `LNRMCalibrator`（R 對齊測試）。`LEVELS_COLOUR = [8, 14, 20, 28, 45, 70]`（第 23 條的 40 / 90 改成 45 / 70：到頂的轉彎處要有點，90 只是天花板確認、兩位受試者在 50 已全對 + RT 變平）。出界規則改成：沒有 50% 點 → L = 最低級；沒有到頂點 → H = 最高級；clip 之後 L ≥ H → **H 推到最高級**（不再砍 L）；每一步都寫進 warnings、印出、螢幕提示實驗者。
- **為什麼**（EN01 11-18 + yyc1110 11-10 的 30 試重擬合，全部在 `review/` 可重跑）：
  1. lnrm2 假設強度 0 時兩個累積器一樣快（答對率 50%）。那是 Houpt 對稱二選一的情形；same/different 作業裡強度 0 的正確答案是「一樣」，答「不一樣」的比例掉到誤報率（EN01 .1），不是 50%。沒有 b₀ 的模型只能用負斜率去模仿地板，α 後驗跨零（EN01 P(α<0) = .48 → 負根 → 第 23 條那次 H = L = 2）。加 b₀ 後 α 確定為正（0.70，P(α<0) = 0），兩位都如此。
  2. 50% 點對連結函數不敏感（EN01：二次式 23、飽和指數 27、ogival 27；yyc1110：13 / 13 / 16），因為它只需要曲線在哪裡穿過 0。
  3. 「90% 正確率」不能當 H：LNRM 的正確率 Φ(√2·d/σ) 與 RT 離散共用 σ，WM 負荷下 σ ≈ 1.0–1.2，模型認為 90% 要 d_eff ≈ 1.1 而天花板只到 0.7–0.9，於是「永遠到不了」，資料卻在 50 以上全對。這是 LNRM 的結構，換曲線救不了。到頂點與 σ 無關。
  4. 直線試過：解掉符號問題（P(α<0) .07）但不會「先陡後平」，把 90% 點推到 ΔE 78–95，跟 25 就 5/5 的 yyc1110 對不上。ogival 是 Houpt 自己的另一版（`lnrm2a.stan`、`simulateLNRM_ogival.R`），論文可直接引；他固定 L = 10，我們的天花板 d ≈ 0.7–1.0，所以 L 改估計。
  5. 用中位數：根是 α/α₂ 型的比值分布，α₂ 蓋到 0 時平均不存在（同一筆資料 8 個 seed 平均 +500 ~ −8498，中位數 431–498）。
- **結果**：EN01 顏色 L 25.2 [15, 42]、H 36.3 [18, 81]；yyc1110 L 15.2 [9, 21]、H 26.9 [18, 48]；都在範圍內、0–2 發散。聲音兩位 50% 點都在尺外（x50 中位數 −1.1 / −0.8，b₀ 負但 ogival 在 0 不為 0）→ L = 0.4 並警告，H ≈ 3.2；跟第 24 條一致：聲音要噪音。H 的可信區間寬是因為舊層級 40 以上只有兩級，新層級 45 / 70 就是為它放的。
- **沒一起改的**：Psi 版（`PsiCalibrator`）仍可當替代，它只用對錯、沒有 σ 耦合，40–50 試能定 50% / 90% 點；目前先用 LNRM 版以保留 RT 資訊，兩位以上資料後比較。`LNRMCalibrator`、`find_salience`、`alpha2_rule` 全部保留，`bias=False` 時與 Houpt 逐字相同，對照測試不動。
- **在哪**：adaptiveSFT `models_v2.build_model(bias=)`、`salience.find_points`、`tests/test_models_v2.py::test_bias_ogival_recovers_points`；Visual_AudioWM `adaptive_vawm_EN.py`（`CALIB_LINK / CALIB_BIAS / CALIB_PLATEAU`、`LEVELS_COLOUR`、`fit_points`）、`SFT_WM_nochange_EN.py`（`fit_calibration` 改呼叫 `fit_points`；機器人觀察者加 b₀ = −1）、`tests/test_adaptive_vawm.py::test_fit_points_same_different_observer`；json 的 `extra` 多了 `x50_*`、`plateau_*`、`params`（b₀、slope、midpoint、A）、`varZ`、`divergences`。

## 26. SFT 的色塊不畫框（2026-11-24）
- **決定**：`SFT_WM_nochange_EN.py` 三個色塊（左、右、探測）的 `lineColor` 從灰色 `#808080` 改成 `black`，與背景同色，等於沒有框。
- **為什麼**：使用者 11-24 指定。灰框是 Builder 時代留下的預設，對顏色判斷是多餘的邊界線索（框與色塊的對比會隨色塊亮度變，小色差時可能成為額外訊號）。
- **在哪**：`SFT_WM_nochange_EN.py` 建立 `patch_l / patch_r / patch_c` 的三行。受試者看到的畫面因此改變：11-24 之前的資料是有框的。

## 27. SFT 的 SNR 定為 +3 dB（2026-11-26）（→ 第 38 條：2026-12-09 改成 0 dB）
- **決定**：`SND_SNR_DB = 3.0`（`SFT_WM_nochange_EN.py:51`）。整場每一個語音（聲音校準、練習、主實驗的學習項目與探測）都混進 +3 dB 的語音形噪音；機制照第 24 條，沒有改。
- **為什麼**：使用者 11-26 指定，並指定不再調整前測。資料上的依據：兩位英語母語者在 +6 dB 偏簡單（CAL01 依頻譜圖差別分八組，命中 .63 / .85 / .96 / .96 / .96 / 1.00 / 1.00 / 1.00，`review/pilot_2026-11-26_CAL01_calib_pilot.md`），0 dB 對 yyc1116 太難（誤報 .47，`review/pilot_2026-11-18_snr_pilot.md`）；+3 dB 落在兩者之間。
- **沒量過的**：(1) **沒有任何聽者實際聽過 +3 dB**，量過的是 0 / +6 / +12 dB，+3 是內插。(2) 聲音軸的尺仍是 M&N 的 d′ 表（`stimuli/consonant_dprime.csv`），它在這種噪音下對三位聽者都排不出難易（第 24 條之後的 pilot 與 `review/proposal_2026-11-24_language_independent_sound_scale.md`）；這一條只定 SNR，沒有換尺、沒有重算表。(3) H / L 仍由每位受試者在同一個 SNR 下的校準決定，所以 +3 dB 太易或太難會先在校準結果看到（L 貼地板或 H 貼天花板）。
- **資料上的後果**：之後每列 `snd_snr_db` = 3.0，`data/<id>_snr/` 會產生混好的音檔（可由種子重建，已 gitignore）。11-26 之前的 SFT 資料是乾淨語音，不能和之後的合併。
- **驗證**：212 個音檔在 3.0 dB 的實際 SNR 全部是 3.000；`python sft_noise.py` 自檢與 `pytest tests/`（36 項）通過。PsychoPy 不在開發容器裡，實驗本身沒有在這裡跑過。
- **在哪**：`SFT_WM_nochange_EN.py:51`。實驗機要重新打包（`make_run_bundle.py`）才會生效。

## 28. 每場結束後把資料推到私有 repo：`push_data.py`（2026-12-02）
- **決定**：新增 `push_data.py`（只用標準函式庫和 git）。操作指引裡每一條受試者指令後面接 `; python push_data.py`，`VAWM_run` 的 `4_`、`4c_`、`5_run_experiment`、`6_run_grt` 四個 .bat 結尾也呼叫它，另有 `7_push_data.bat` 只做推送。資料只會到 `shadowcrow0/Visual_AudioWM`。
- **為什麼不是在指引裡寫三行 git 指令**：(1) 實驗機用的 `VAWM_run` 是**公開**的，在錯的資料夾打 `git add data/` 就會把受試者資料公開；腳本在提交前讀目標 repo 的 origin，不是 Visual_AudioWM 就停（`push_data.py:92` `must_be_private`）。(2) 用檔名逐一加入，不用 `git add .`，機器上其他東西不會被帶上去。(3) 場次結束時沒網路不能讓資料遺失或卡住受試者：每個 git 呼叫限時 180 秒（`:50`），推不上去就留在本機，下次執行一併推。
- **兩種位置**：(A) 腳本在私有 repo 的 checkout 裡：直接在那裡提交 `data/` 的檔並推目前的分支。checkout 裡若有不是資料的未推提交，只提交資料、不推（`:190` `foreign_commits`），免得場次一結束就把寫到一半的程式推上去。(B) 腳本在公開的 bundle 裡：把檔案複製到 bundle 旁邊的 `Visual_AudioWM_data/`（私有 repo 的 sparse、blobless clone，只取 `data/`，第一次執行時建立，`:122` `make_data_repo`），從那裡推。
- **推什麼**：`data/` 最上層的 `.csv .json .psydat .log .npy`（`:48`）。不推：資料夾（`<id>_snr/` 每場約 130 MB，可由種子重建）、`robot_*`、`BROWSERTEST_*`（`:49`）。
- **同一個編號做第二次**：`<id>_simple_calib.json`、`<id>_simple_main.csv` 檔名沒有日期，會被新的一場蓋掉。腳本把它當成修改推上去並印 `CHANGED`；舊版留在 git 歷史裡。沒有擋下來，因為擋下來等於這場資料上不去。
- **驗證**：`tests/test_push_data.py` 9 項，用本機的替身 repo（資料夾名稱 `Visual_AudioWM.git` / `VAWM_run.git`）測新增、修改、公開 repo 被拒、推不上去後下次補推、遠端有較新提交、未推的程式提交不被帶上去。對真的 GitHub 只跑過 `--setup` 與 `--dry-run`（兩種位置各一次），沒有推任何東西。
- **沒驗證的**：實驗機上真的推一次受試者資料；Windows 的 Git Credential Manager 登入、Mac / Linux 的 `gh auth login`；在 PsychoPy 獨立版的 Python 底下執行（腳本沒有用到 PsychoPy，推論可行）。
- **登入的風險**：實驗機上會存一組能寫入私有 repo 的 GitHub 登入。登入的帳號不必是 repo 的擁有者，被加為 collaborator、能推送的帳號也可以（2026-12-02 補）。共用的機器有兩種只限這一個 repo 的做法：擁有者加一把有寫入權的 deploy key（機器上不存任何人的帳號），或擁有者做一個只限這個 repo、Contents 讀寫的 fine-grained token。collaborator 通常沒辦法替別人個人帳號下的 repo 做 fine-grained token，所以 collaborator 的機器用 deploy key；這一句是憑記憶寫的（寫的時候連不到 GitHub 文件），deploy key 的步驟也沒有在任何機器上跑過。指引裡有步驟。
- **線上前測**：Pavlovia 那邊的資料不經過這支腳本自動回來；下載檔案、轉檔之後同樣執行 `python push_data.py`（`online/calib_pilot/README.md`「轉檔與分析」）。
- **在哪**：`push_data.py`；`tests/test_push_data.py`；`RUN_ON_LINUX.md` §5b、`RUN_ON_MAC.md` §6b、`RUN_ON_WINDOWS_CLI.md` step 6b；`make_run_bundle.py` 的 `FILES`。

## 29. 192 個子音音檔預先混成 +3 dB 放進 repo：`stimuli/snr3/`（2026-12-02）
- **決定**：新增 `make_premixed_stimuli.py`，把 12 位說話者 × 16 個子音 = 192 個音檔各混一份 +3 dB 的語音形噪音，存成 `stimuli/snr3/<原檔名>.wav`，連同 `manifest.csv`（來源檔、SNR、種子、實際 SNR、長度、sha256）一起進版控。使用者 12-02 指定。
- **做法和實驗完全相同**：直接呼叫 `sft_noise.rebuild`（`make_premixed_stimuli.py:75`），所以噪音頻譜、SNR 的定義、前導 150 ms / 尾 100 ms、輸出音量都是實驗用的那一套。種子 = `sft_noise.seed_for("premix", 來源檔, SNR, 版本)`（`:73`），每台機器產生的檔相同。
- **實驗沒有改成播這些檔**：`SFT_WM_nochange_EN.py` 仍然在執行時即時混音，每一次呈現用不同的種子（第 24 條）。原因：每個音檔只有一份固定噪音的話，探測音和學過的那個音會是**同一段波形**，「有沒有出現過」可以靠噪音的紋路回答，不必聽子音。要拿這些檔去跑實驗，至少要兩個版本（`--versions 2`），而且學習項目和它的探測不能用同一個版本。這一點寫在腳本檔頭和資料夾裡的 README。
- **用途**：不必跑 PsychoPy 或混音程式就能聽、能檢查、能放進網頁或簡報；「+3 dB 聽起來是什麼樣」從此是一個檔，不是一句描述。
- **大小**：192 個檔共 5.4 MB（乾淨的原檔 5.0 MB）。
- **驗證**：192 個檔的實際 SNR 都是 3.000 dB，長度 0.81–0.93 秒（都小於實驗播放的 1 秒）；`python make_premixed_stimuli.py --check` 逐檔重混、比對 sha256，全部逐位元相同；`tests/test_premixed_stimuli.py` 2 項。沒有人實際聽過這批檔來確認聽感。
- **圖**：`review/figures/fig46_premixed_snr3_before_after.png`（`analyze/premixed_stimuli_fig.py`）：同一個音節加噪前後的波形和頻譜圖。
- **在哪**：`make_premixed_stimuli.py`；`stimuli/snr3/`；其他 SNR 用 `--snr`（寫到 `stimuli/snr<dB>/`）。`make_run_bundle.py` 會把整個 `stimuli/` 複製到公開的 bundle，所以這批檔也會在那裡。

## 30. 線上校準前測第 3 版：0 dB 與 −3 dB 在同一場裡隨機交錯；SFT 的 SNR 等量完再定（2026-12-02）
- **決定**：使用者 12-02 指定線上前測改量 0 dB 與 −3 dB，兩個 SNR 的題目隨機排在一起。每個 SNR 108 題「不同」+ 54 題「相同」，整場仍是 324 題。`SFT_WM_nochange_EN.py` 的 `SND_SNR_DB` **沒有動，仍是 3.0**：SFT 整場只能有一個 SNR，等第 3 版量到資料再定。
- **當天的經過**：先指定「只留 +6 dB」；同一天 CAL02 在 +3 dB 的資料進來（`review/pilot_2026-12-01_CAL02_calib_pilot_snr3.md`），加上「噪音太容易過濾、要更靠近、可能要負的」的意見（`review/noise_2026-12-02_is_it_speech_shaped.md`），改成量 0 與 −3 dB。+6 dB 的改動沒有提交、沒有部署。
- **為什麼量 0 與 −3**：用 CAL01、CAL02 的曲線算，1440 個音檔對裡比曲線中點難的，+6 dB 是 1%、+3 dB 是 7%、0 dB 是 20%、−3 dB 是 34%；到頂九成以上的分別是 80%、67%、57%、46%。實驗的 L 要中點附近的材料、H 要到頂的材料，0 到 −3 dB 兩邊都有。0 dB 以下這兩位聽者沒有實測，是外推；這一版就是在量它。
- **為什麼交錯而不是分 block**：
  - 一場只做一次，分 block 的話「第二個 block 比較難」和「做久了累了或學會了」分不開。11-18 的 pilot 在同一個 block 裡誤報就從 .35 降到 .21。交錯之後兩個 SNR 平均分到前段和後段（三個示範種子下，四段裡 0 dB 的題數是 35–44，期望 40.5）。
  - 目前的資料支持「曲線在頻譜圖差別這把尺上不隨 SNR 移動」（WEB01、yyc1116 各跨三個 SNR 都不否決共用一條；CAL02 在 +3 dB 與 CAL01 在 +6 dB 幾乎重疊）。若成立，兩個 SNR 的題目可以併在同一條曲線上擬合，交錯沒有損失；若不成立，同一場、同樣的疲勞狀態下的兩個 SNR 正好可以檢驗它。
  - 代價：聽者不能針對一個固定的噪音量調整判準。所以「相同」題也按 SNR 各半（各 54 題），誤報分開量；SFT 實驗本身是整場固定一個 SNR，這一點前測和實驗不一樣。
  - 分 block 比較像 SFT 的情境，這是它唯一的優點；要量的是「哪個 SNR 合用」，順序混淆的代價比較大。
- **同時改的**（不只是 SNR）：
  - 分格在曲線上升的地方變細：0–3 dB 每 0.5 dB 一格、3–6 dB 每 1 dB 一格，共 9 格，每格每個 SNR 12 題（`online/make_calib_pilot_stimuli.py:71`）。前兩版 8 格裡有 5–6 格落在兩位聽者都已到頂的地方，而且 0.5 dB 以下完全沒取。
  - 七個只差清濁的對子：每個 SNR、每組聲音各一題，一個方向在 0 dB、另一個方向在 −3 dB（`:159`），整場仍是 42 題。
  - 每一題自己帶 `snr_db`（`:219`）；頁面把它寫在每一題的資料裡，不再當成整場的屬性（`online/calib_pilot/experiment.js:104`、`:163`）。
- **做不到的地方**（程式產生的實際結果，`online/calib_pilot/design.csv`）：0 dB 最低一格（0–0.5 dB）只有 5 個不同的對子，以 b、v 為主，沒有第三組聲音；−3 dB 最高一格（5–6 dB）12 題全部含 /ʃ/。材料在兩端就是這些。
- **驗證**：第 1、2 版用新的產生器重建，`conditions.json` 與原本逐位元相同；第 3 版 648 個音檔的實際 SNR 都等於該題的設定值、長度平均 0.87 秒；無頭瀏覽器跑 60 題，資料檔每一題有自己的 `snr_db`；轉檔程式分成 `…_snr0` 與 `…_snr-3` 兩個檔。**沒有人實際做過第 3 版。**
- **在哪**：`online/make_calib_pilot_stimuli.py`（預設 `--snr 0,-3`；`--snr 6`、`--snr 3` 重建舊版）；`online/calib_pilot/`；Pavlovia `LoraC/choose`。

## 31. 把兩個校準階段單獨搬到線上，各收約十人：先做 SFT 的（`online/sft_calib/`）（2026-12-06）
- **決定**：使用者 12-06 指定。向學校申請 Pavlovia 的經費，只收校準（adaptive）階段，GRT 與 SFT 分開，各約十人，目的是確認校準模型找得到合用的數值，再投入實驗室時間做完整實驗。一場約 30 分鐘，受試者得兩個研究參與學分。
- **SFT 線上版**：`online/sft_calib/`（jsPsych 7，和線上前測同一套）。只有顏色校準與聲音校準，做完就結束。模型擬合不在瀏覽器裡做：頁面收反應，`online/pavlovia_to_sft_calib_csv.py` 轉成實驗室的 `_simple_calib_trials.csv`，`online/fit_sft_calib.py` 用實驗室同一個篩選與 `fit_points` 離線擬合。
- **題數和實驗室不同**（使用者指定「練習 30 題就夠，校準要的量比較多」）：每個維度練習 30 題（實驗室 10）、每個層級 8 題（實驗室 5）共 48 題「不同」、相符 16 題、填充 8 題，校準 72 題；整場 204 題，估 24–27 分鐘。每層 8 題是我在 30 分鐘內選的數字（`online/make_sft_calib_stimuli.py:58-59`）；資料可以事後抽成每層 5 題來對照實驗室的題數。
- **其他和實驗室不同的地方**（詳見 `online/sft_calib/README.md`）：所有人用同一份題目（聲音要事先混好）；螢幕顏色沒有校正，所以線上的顏色數值不是實驗室的，能回答的是「找不找得到」；反應時間比 PsychToolbox 粗；場中不擬合。
- **和實驗室相同的**：層級、相符比例、填充題、一題怎麼由層級產生、時間結構、SNR、噪音種子。實驗室程式不能 import（載入就開視窗），常數是從檔案讀出來的，不是另抄一份。
- **驗證**：實驗室的模擬受試者在無頭瀏覽器做完整一場（22.1 分鐘），轉檔、擬合後顏色 L 9.93 / H 17.98、聲音 L 1.32 / H 3.80，都在範圍內；同一批答案不經過瀏覽器直接擬合是 9.90 / 18.25 與 1.33 / 3.81。離線擬合另用 EN01 11-24 的實驗室資料核對過（選到的題數、誤報率相同，顏色 L 18.6 / H 41.5 對先前重算的 18.7 / 41.7）。
- **沒驗證的**：真人；Pavlovia 上的存檔與 credit；聲音啟動延遲。還沒有建立 Pavlovia 專案，沒有部署。
- **GRT 線上版**：`online/grt_calib/`，Psi 要在瀏覽器裡逐題計算；見第 32 條。
- **在哪**：`online/make_sft_calib_stimuli.py`、`online/sft_calib/`、`online/pavlovia_to_sft_calib_csv.py`、`online/fit_sft_calib.py`、`online/sft_calib_browser_test.js`、`online/sft_calib_robot.py`、`tests/test_sft_calib_online.py`。

## 32. GRT 校準階段的線上版：Psi 在瀏覽器裡逐題算，聲音預先混好（`online/grt_calib/`）（2026-12-06）
- **決定**：第 31 條的另一半。`GRTv3_ada_EN.py` 的顏色校準 72 題 + 聲音校準 72 題搬到 jsPsych 頁面，每題是完整的工作記憶試次（四個項目 → 提示 → 四角選擇 → 框出正確選項）。練習 15 題與主實驗不在線上。
- **Psi 怎麼搬**：`online/grt_calib/psi.js` 移植 `AGRT.py` 校準用到的部分（格點、概似表、後驗更新、下一個刺激、α β 估計、最後兩個水準）。格點、先驗、lapse 與實驗室相同（100 點、均勻、0.08）。和 SFT 不同：SFT 的題目可以事先排好、事後擬合；Psi 的下一題取決於上一題的答案，只能在頁面裡算。
- **聲音**：Psi 的 100 個水準（-18 到 +18 dB）全部用實驗室的混音器預先混好，每個水準 6 個噪音樣本輪用，連同固定水準、遮蔽音、耳機檢查音共 51.1 MB。格點沒有變粗；代價是噪音不是每次新抽（實驗室是）。6 是子代理選的數字：3 個保證同一題不重複（29.6 MB），6 個讓最常出現的水準每個波形重複 4–11 次。（→ 第 33 條：研究者 12-07 定為 3 個、隨機播。）
- **驗證**（開發容器，無頭 Chromium，模擬受試者）：
  - `psi.js` 對 `AGRT.py`：576 題提出的刺激全部相同，α 估計最大差 3.6e-14。第一題是數學上的平手（x 與 -x），`psi.js` 固定取編號大的，與開發機上 numpy 的選擇相同；換機器時 numpy 可能選另一個〔推論〕。
  - 完整兩場，各 144 題、21.9 分鐘：頁面的 Psi 用 `AGRT.py` 重跑 144 / 144 題相同。72 題後的估計對模擬受試者的真值：聲音 α -1.35（真 -1.5）、1.03（真 1.0）；顏色 α 1.70（真 2.0）、-4.51（真 -3.0，這位的曲線平）。
  - 轉檔程式對**每一位**受試者都會用 `AGRT.py` 重跑一次比對。
- **一場多久**：每題固定 8.4 秒 + 反應時間。反應 1.5 秒約 27–28 分鐘，2.5 秒約 30 分鐘，4 秒約 33–34 分鐘。壓在 30 分鐘的上限。（→ 第 33 條加了 2 秒的作答時限，一場不超過約 29 分鐘。）
- **和實驗室不同的地方**（22 項，`online/grt_calib/README.md`「與實驗室程式的差異」）。影響解讀的三項：視角換成像素（假設 testMonitor 沒被改過，33.96 px/deg，實驗機的實際值沒看到）；螢幕顏色沒有校正；聲音比畫面晚一個輸出裝置的延遲（藍牙可到 150–300 ms），頁面不補償。
- **沒驗證的**：真人；Pavlovia 上的存檔；真的聲音輸出；Chromium 以外的瀏覽器。`GRTv3_ada_EN.py` 整支沒有執行過（容器沒有 PsychoPy），常數是用 `ast` 從檔案取出來的。還沒有 Pavlovia 專案，沒有部署。
- **在哪**：`online/grt_calib/`、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`、`online/grt_calib_browser_test.js`、`tests/test_grt_calib_psi.py`、`tests/test_grt_calib_plan.py`、`tests/test_grt_calib_browser.py`；`online/pack_stimuli.py` 與 `online/check_pavlovia_deploy.py` 各加一個 `grt_calib` 分支。

## 33. 線上校準第 2 版：GRT 每水準 3 段噪音隨機播、2 秒內作答；兩頁都要求有線耳機與英語母語（2026-12-07）
- **決定**：使用者 12-07 指定四件事。(1) GRT 線上版每個水準的噪音樣本從 6 個減到 3 個，隨機播放；(2) 作答要在 2 秒內，刺激一出現就開始收，不是等刺激消失才收；(3) 要求有線耳機；(4) 要求英語母語。
- **(1) 噪音**：`N_PER_LEVEL = 3`（`online/make_grt_calib_stimuli.py:64`）。頁面每題把該水準的 3 個樣本洗牌後依序取（`online/grt_calib/experiment.js:154`），同一題裡不重複（一題同一水準最多用 3 個），題與題之間獨立。下載量 51.1 → 29.6 MB。代價：Psi 常回到同幾個水準，最常出現的水準每個波形一段裡會聽 8–22 次（6 個時是 4–11 次），可能被記住。
- **(2) 作答時限**：我的解讀是「四個選項一出現就開始收按鍵，2 秒內有效」（`experiment.js:301`）。選項的位置每題重排，選項出現之前受試者不知道該按哪個鍵，所以起算點放在選項出現。沒作答的題記 `noresp`，不更新 Psi，下一題同一個水準再出一次，題數不補（每段仍是 72 題）。說明頁把「speed is not important」換成 2 秒的規則。**如果要的是提示項目一出現就能作答，選項得和提示項目同時出現，那會改掉試次結構，還沒做。** 有了時限，一場不超過約 29 分鐘（第 32 條的「壓線」解決）。
- **(3)(4) 兩個條件**：GRT 與 SFT 兩頁都加。歡迎頁寫明，並各問一個是非題（Y / N），答「否」就結束、一題都不做、不送資料；答案記在每一列的 `native_english`、`wired_headphones`。是自我報告，頁面查不出來。
- **SFT 沒有改的**：作答時間。SFT 本來就是探測刺激一出現就收按鍵，時限 3 秒（實驗室擬合的篩選範圍 `RT_MAX`）；噪音本來就是每次呈現各一段。
- **實驗室程式沒有改**：`GRTv3_ada_EN.py` 仍然不限時、每次新混噪音。線上與實驗室的校準值在比對之前不是同一個東西。
- **驗證**（開發容器）：線上校準的 65 項測試通過，其中新增兩項——模擬受試者故意一半的題不按鍵（那些題記 `noresp`、Psi 不動、下一題同一格點、用 `AGRT.py` 重跑仍相同）、兩個是非題的答案有記進資料。手動確認兩頁任一題答「否」都在 0 題時結束。SFT 短場次走完、沒有頁面錯誤。GRT 第 2 版完整一場的模擬（144 題、23.4 分鐘、5% 的題故意不按）：頁面的 Psi 估出顏色 α 2.01（真值 2.0）、聲音 α -1.37（真值 -1.5）；沒作答的 8 題正好是沒按的 8 題；用 `AGRT.py` 重跑 144 / 144 題相同；最常出現的水準每個波形播 9 次。
- **Pavlovia**：專案用 git 推檔建立（GitLab API 用這組帳密進不去，回 401；推到不存在的路徑會自動建專案）。`LoraC/sft_calib`（15 個檔）與 `LoraC/grt_calib`（23 個檔）已建立，重新 clone 後逐檔與 repo 相同。兩個執行網址（`run.pavlovia.org/LoraC/<名稱>/`）都還回 404，要在 Pavlovia 後台把狀態改成 PILOTING 或 RUNNING 才會上線，這一步只能在網頁上做；改完用 `online/check_pavlovia_deploy.py` 逐檔比對。**12-08 補**：研究者在後台操作 `sft_calib` 時 Pavlovia 回 500（伺服器上已有一份沒被 git 追蹤的檔，`git pull` 被擋）；連推三次解開（拿掉檔案只留 `.gitignore` → 加回來 → 清掉暫時檔，細節在 `online/sft_calib/README.md`），之後線上 15 / 15 個檔相同、推送 20 秒內生效。之後研究者回報兩個專案都更新了：`grt_calib` 也上線，23 / 23 個檔相同，推送 20 秒內生效（沒有遇到同樣的錯誤）。兩個專案的狀態是 PILOTING 還是 RUNNING 從開發容器看不到；能不能存檔還沒驗證，沒有人在 Pavlovia 上開過這兩頁。
- **在哪**：`online/grt_calib/experiment.js`、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`、`online/grt_calib_browser_test.js`、`online/sft_calib/experiment.js`、`tests/test_grt_calib_browser.py`、`tests/test_grt_calib_plan.py`；兩個資料夾的 `README.md`。

## 34. 實驗室的播放音量固定在 65 dB，用分貝計設一次；線上版做不到（2026-12-08）
- **決定**：使用者 12-08 指定「音量固定 65 分貝」。
- **程式本來就做到的**：每個聲音刺激混完噪音後都正規化到同一個數位位準（`snr_audio.OUTPUT_RMS` = 0.05；GRT 在 `snr_audio.py:272`，SFT 在 `sft_noise.py:100`），所以刺激之間一樣大聲。
- **程式做不到的**：這個數位位準在耳朵邊是幾分貝，取決於那台機器的系統音量和那副耳機，程式讀不到也設不了。「65 dB」只能用分貝計量出來。
- **做法**：`python audio_pick.py --level` 用和實驗相同的播放路徑放 60 秒穩定的噪音，位準正好是刺激的位準、頻譜是 SFT 遮蔽噪音的頻譜（`audio_pick.py:314` `write_level_noise`、`:336` `level`）。分貝計貼著耳機墊量（A 加權、slow），調系統音量到 65 dB，記下音量數字，之後不動。換耳機、音效卡或機器要重做。四份操作指引都加了這一步。
- **我自己定的**：A 加權、slow（使用者只說「65 分貝」）；用 SFT 噪音的頻譜（GRT 只用一個 [bi]，頻譜略不同，A 加權的讀數可能差一點，沒有量）。
- **線上版做不到**：瀏覽器裡受試者的音量和耳機都不在我們手上，頁面只能固定數位位準並請受試者設到舒適後不要動。線上的校準值因此是在未知音量下得到的；SNR 不受音量影響，但整體音量太小時聽得到的部分會變少。
- **驗證**：`tests/test_audio_pick.py` 檢查這段噪音的 RMS 等於 `OUTPUT_RMS`、取樣率與刺激相同、沒有被限幅，並且和一個混好的 SFT 刺激、一個混好的 GRT 刺激的整檔 RMS 相同。**沒有在真的機器上放過**（開發容器沒有 PsychoPy），也沒有人拿分貝計量過；手持分貝計貼耳機墊的誤差有幾 dB，正規做法要用人工耳。
- **在哪**：`audio_pick.py`（`LEVEL_TARGET_DB`、`--level`）、`RUN_ON_LINUX.md` §3、`RUN_ON_WINDOWS_CLI.md` §4、`RUN_ON_MAC.md`、`RUN_GRTv3_ON_LINUX.md`、`tests/test_audio_pick.py`。

## 35. 聲音的干擾音不可以是學過的子音（修正一個計分錯誤，實驗室與線上都改）（2026-12-08）
- **發現**：合作者 12-08 試做線上 SFT 約 10 題，說「聲音每次都是學過的那兩個」。查題目表：他做的 10 題都在顏色段，顏色段的設計就是兩個聲音固定（這份題目是 `T08_v3` 與 `T02_t3`）、探測音一定是其中之一、只有顏色會變，所以他聽到的和呈現的一致（他把 /v/ 聽成 /b/）。他沒有做到聲音段。
- **查證時另外發現的錯誤**：聲音題選干擾音時，只看「離目標子音的 d′ 最接近指定層級的是誰」（`adaptive_vawm_EN.py:228` `foil_for`），沒有排除**另一個學過的子音**。線上 204 題裡有 4 題中了：3 題探測音是另一個學過的子音（不同說話者），1 題兩個說話者相同、探測音就是學過的那個檔。四題的答案都記成「不同」，但依作業規則（顏色和聲音都出現過就按 Y）受試者按 Y 才對。4 題裡 3 題在校準、落在最容易的兩個層級，會被當成「最容易的層級也答錯」，壓低模型估的高原。
- **實驗室程式有同樣的寫法**：校準（`SFT_WM_nochange_EN.py:278`）、填充題（`:273`）、主實驗每組的 H / L 干擾音（`:388-391`）、`adaptive_vawm_EN.py` 的 `make_audio_trial`（`:296`）與 `write_blocks`（`:631-634`）。兩個子音是 16 個裡隨機抽的，機率約每 15 題 1 題。主實驗裡一組的目標與干擾音是固定的，中了的話那一組的那個條件每一題都錯。
- **修法**：`foil_for(table, cons, x, avoid=())` 多一個參數，上面每一處都把兩個學過的子音傳進去；干擾音改選剩下 14 個裡最接近的。不多用亂數，所以其他題目不變：線上題目表只有那 4 題的探測音換了（d′ 4.41→4.36、3.22→3.18、4.46→3.91、3.26→3.17）。線上題目表版本 1 → 2，頁面把版本記進資料，轉檔程式改成連檔名一起核對（版本 1 的資料不會被當成版本 2 轉）。
- **已經收的實驗室資料受不受影響**：校準的資料檔沒有記學過的兩個聲音（只記探測音），無法回頭數；主實驗的 block 檔有記目標與干擾音的檔名，可以數（→ 第 37 條：兩場各約 3% 的題）。
- **顏色有一個類似但較輕的情況，沒有改**：線上 79 題「顏色不同」裡有 1 題，探測色離它的目標 20 ΔE，但離另一個學過的顏色只有 7.3 ΔE，所以實際比標的層級難。答案的記法沒有錯。要修就得在抽顏色時多加一個條件，會改動亂數順序（整份題目重抽），等研究者決定。
- **驗證**：`tests/test_sft_calib_online.py`（每一題的答案等於「探測的顏色與聲音是否都學過」；干擾音的子音不在學過的兩個裡）、`tests/test_adaptive_vawm.py`（`foil_for` 的排除、`make_audio_trial` 400 題、`write_blocks` 6 個 block）。整套 115 項通過。`SFT_WM_nochange_EN.py` 只編譯過，沒有執行（容器沒有 PsychoPy）。
- **在哪**：`adaptive_vawm_EN.py`、`SFT_WM_nochange_EN.py`、`online/make_sft_calib_stimuli.py`、`online/sft_calib/`（`conditions.json` 與 6 個 bundle）、`online/pavlovia_to_sft_calib_csv.py`、兩個測試檔。

## 36. 線上 SFT 加第 3 段：主實驗的九種配對，用暫定層級；`cond_name` 的字母順序不一致（2026-12-09）
- **決定**：使用者 12-08 指定「線上的測試階段也要跟隨 DFP，有九種不同的情境要做配對」。起因：合作者試做線上版只遇到顏色段（聲音不變），那不是 SFT 的作業（第 35 條）。
- **做了什麼**：線上 SFT 在兩段校準之後接第 3 段 = 實驗室主實驗的作業（`SFT_WM_nochange_EN.py:409` `set_probes`、`:420` `run_sets`）。一組學一次、問 16 題：探測的顏色與聲音各有三種（學過的 A、差很多的 H、差一點的 L），九種配對的題數是 AA 4、單變四種各 2、雙變四種各 1。
- **我定的兩件事**（使用者沒有指定）：
  - **組數**：1 組練習 + 4 組（`online/make_sft_calib_stimuli.py:67-68`），約 3 分鐘，整場約 27–30 分鐘。雙變四格各只有 4 題，不夠算 SIC / MIC；目的是讓人做到真正的作業、確認資料格式。
  - **H / L 的來源**：實驗室檔頭的暫定值（顏色 ΔE 30 / 6，聲音 d′ 4.3 / 1.0），所有人相同。實驗室用個人校準值，但那個擬合是離線的，頁面算不了。所以線上這一段的難度沒有個人化，轉出的檔名帶 `_online`，不和實驗室主實驗合併。
- **順便發現：`cond_name` 不是同一條規則**。`COND` 表（`SFT_WM_nochange_EN.py:396-406`）裡 `HA`、`LA`、`AH`、`AL` 的第一個字母是聲音，`LH`、`HL` 的第一個字母卻是顏色（`LH` = 顏色 L + 聲音 H）。這是原始程式就有的（`archive/legacy_vawm_nobox/VAWM_nobox.py:1779`、`:1791`），現行程式照抄。
  - SIC / MIC 對 `LH`、`HL` 對稱，**不受影響**。
  - `analyze/main_task_summary.py:54-55` 假設「第一個字母 = 聲音」，把雙變格分成聲音 H / L 與顏色 H / L 兩組做存活函數序的檢查——照實際呈現的刺激，**它標成「聲音」的那一組其實是顏色的分組，反之亦然**。用過這支程式的筆記裡「雙變格合併」那兩列的維度標籤要對調；「單變 HA vs LA」「AH vs AL」那兩列沒有問題。當時沒有改；**第 37 條改了分析程式的讀法（`COND` 表與標籤不動）。**
  - `figures/make_procedure_figure.py:106` 寫的是「第一個字母 = 顏色」，和分析程式的假設相反；兩者對單變與雙變各只對一半。
  - 線上資料另外記 `col_level`、`snd_level`，直接從刺激欄位讀出來，不靠字母順序。
- **驗證**：題目表的測試（每組 16 題的組成、每題的顏色與聲音等於 `COND` 表指的欄位、干擾音不是學過的子音、同一組 18 個聲音的噪音都不同、種子等於實驗室的 `seed_for`）；無頭瀏覽器跑完第 3 段 80 題，九種配對的題數正確、順序有洗牌、沒有頁面錯誤；轉檔寫出實驗室主實驗的欄位。整套 118 項通過。沒有真人做過。
- **在哪**：`online/make_sft_calib_stimuli.py`、`online/sft_calib/`（`experiment.js`、`conditions.json`、`bundles/stim_d1.json`）、`online/pack_stimuli.py`、`online/pavlovia_to_sft_calib_csv.py`、`tests/test_sft_calib_online.py`。

## 37. 雙變格按維度分組的更正：分析改看實際呈現的刺激；已收資料裡干擾音的錯誤數了（2026-12-09）
- **決定**：使用者 12-09 指定修正第 36 條發現的問題並更新。
- **問題**（第 36 條）：`cond_name` 在單變格是「聲音在前」（`HA` = 聲音 H），在 `LH`、`HL` 是「顏色在前」（`LH` = 顏色 L + 聲音 H）。`analyze/main_task_summary.py` 當成「第一個字母 = 聲音」，雙變格按維度分組的兩列因此聲音、顏色對調。
- **修法（不改標籤，改讀法）**：
  - 標籤與條件編號**沒有改**（改了會讓新舊資料檔對不起來）。
  - 分析：`analyze/_common.py` 的 `probe_levels` 用條件編號查實驗程式的 `COND` 表，得到每個探測的顏色層級與聲音層級（A / H / L），並逐列核對呈現的刺激就是那一欄；`main_task_summary.py` 改用這兩欄分組。
  - 實驗室程式：主實驗的資料檔多寫 `col_level`、`snd_level` 兩欄（`SFT_WM_nochange_EN.py:437`，同一行內加的，行號沒有變）。只編譯過，沒有執行。
  - `figures/make_procedure_figure.py`：圖 C 把 `HA / LA` 寫成「顏色不同」、`AH / AL` 寫成「聲音不同」，寫反了；已改並重畫。
- **哪些數字變了**（EN01 兩場重跑；各條件的表、單變的兩列、Houpt 八個檢定、SIC 逐位相同，只有「雙變格合併」的四列對調）：

  | | 中位數 H / L | H 較快（預期） | L 較快（違反） | 雙變格正確率 H / L |
  |---|---|---|---|---|
  | s001 聲音（HH+LH vs HL+LL） | .730 / .760 | p = .19 | p = .85 | .970 / .850 |
  | s001 顏色（HH+HL vs LH+LL） | .726 / .745 | p = .39 | p = .55 | .923 / .898 |
  | s002 聲音 | .609 / .584 | p = .95 | p = .42 | 1.000 / .982 |
  | s002 顏色 | .578 / .605 | p = .074 | p = .44 | .994 / .988 |

- **對先前結論的影響**：
  - **第 24 條「為什麼 (1)」** 引用 s001「聲音 H / L 的存活函數分不開（p = .39 / .55）、正確率 .92 / .90」——那是顏色的分組（那一場顏色 H 與 L 是同一個值，沒有差別是應該的）。聲音的分組是 p = .19 / .85，RT 仍然沒有顯著的序，但**正確率是 .97 對 .85**：聲音的 L 在 s001 其實讓人多錯了 12 個百分點。「聲音操弄對 RT 無效」仍成立；「聲音 H / L 完全分不開」不成立。第 24 條的其他理由（d′ 表缺低層級、校準在天花板）不受影響。這條理由要不要重新衡量加噪音的決定，由研究者判斷；**我沒有改任何實驗設定。**
  - **s002 筆記 §3**：「聲音雙變 p = .074」其實是顏色的。聲音 H 較快的證據只剩單變條件（p = .011）。已在筆記裡加更正說明並改表。「SIC 不能解讀」不變。
  - **論文附錄** Selective-influence 段：數字改成聲音分組的（p = .19 / .85、正確率 .97 / .85、中位數 0.73 / 0.76 s），結論句從「操弄無效」改成「降低了 L 的正確率，但沒有產生反應時間分布的序」；圖 `fig16` 用新增的 `analyze/paper_fig16_survivor.py` 重畫。**PDF 沒有重編**（容器沒有 LaTeX）。這句結論的措辭是我改的，請研究者過目。
- **第 35 條留下的「還沒數」：數了。** 主實驗資料裡，干擾音的子音是另一個學過的子音的探測：s001 84 組裡 17 組、41 題（其中 6 題就是學過的那個檔），占 1344 題的 3.1%；s002 16 組、44 題（3 題同檔），3.3%。這些題受試者有作答的 40 與 44 題裡，按「相同」的只有 8 與 4 題——大多數仍被判成「不同」，所以對正確率的影響不到 1 個百分點。這些題仍留在資料裡，沒有剔除。
- **驗證**：`tests/test_main_task_levels.py`（`COND` 表每個編號的層級、兩種字母順序、實驗室程式寫欄位用的式子、EN01 s002 的分組、檔內欄位與表不符時拒絕）。整套 121 項通過。
- **在哪**：`analyze/_common.py`、`analyze/main_task_summary.py`、`analyze/paper_fig16_survivor.py`、`analyze/README.md`「與筆記對不上的地方」第 4 點、`SFT_WM_nochange_EN.py:437`、`figures/make_procedure_figure.py`、`review/pilot_2026-11-24_EN01_s002.md` §3、`review/paper/appendix_calibration.tex`、`review/figures/fig22`、`fig23`、`review/paper/figures/fig16`。

## 38. SFT 整場的 SNR 從 +3 dB 改成 0 dB（2026-12-09）
- **決定**：使用者 12-09 同意（「SFT 可以動，GRT 先不要動」）。起因：合作者 12-08 建議把噪音相對加強一點、不要加太多；我提議 0 dB。
- **改了什麼**：`SFT_WM_nochange_EN.py:51` `SND_SNR_DB = 0.0`（實驗室；只編譯過，沒有執行）。線上 SFT 的題目表第 4 版：702 個聲音全部用 0 dB 重混，題目本身（顏色、子音、說話者、種子、順序）與第 3 版相同。另外產生 `stimuli/snr0/`（192 個音各一份 0 dB 的檔，供試聽；實驗不播它，同 `stimuli/snr3/`）。**GRT 沒有動**（線上每水準 3 段噪音維持）。
- **0 dB 已有的資料（更正我 12-09 對使用者說的「沒有資料」）**：`review/pilot_2026-11-24_WEB01_snr_pilot.md`。WEB01（英語母語者，線上，兩個音節聽異同、沒有記憶負荷）在 0 dB：72 題「不同」命中 .58，誤報 .03；+6 dB 是 .82，+12 dB 是 .94。M&N d′ 六個層級在 0 dB 的命中是 .58 .83 .50 .58 .50 .50——最容易的那一級也只有一半。yyc1116（非母語）0 dB 誤報 .47。限制：0 dB 是他的第一個 block（SNR 順序固定 0 → +6 → +12，同一組題目做三次），所以 0 dB 的低分有一部分可能是還沒練熟。
- **風險（量到的，單人）**：SFT 需要一個「明顯聽得出不同」的 H。WEB01 在 0 dB、純知覺下，現行 d′ 尺上沒有任何一級的命中超過 .83；加上記憶負荷只會更低。如果校準在 0 dB 找不到高原（`in_range: false` 或「no plateau」的警告），就是噪音太強，要退回 +1.5 或 +3 dB。線上前測第 3 版（0 與 -3 dB 交錯，`LoraC/choose`）仍然沒有人做過；那一版用的是聲學尺，比這裡的資料更能回答這個問題。
- **+3 dB 的資料**：CAL02（+3 dB，聲學尺）命中 .54 → 1.00，中點在最低一格附近（第 30 條）。也就是 +3 dB 偏容易、0 dB 對 WEB01 偏難；兩筆是不同的人、不同的尺、不同的題目，不能直接內插。
- **已經收的資料**：EN01 兩場是乾淨語音（沒有噪音），沒有 +3 dB 的實驗室場次，所以沒有新舊 SNR 混在一起的問題。
- **驗證**：線上題目表與 bundle 重新產生，校準題與第 3 版逐題相同（只有 SNR 不同）；`stimuli/snr0/` 192 個檔實際 SNR 0.000 dB、可由種子逐位元重建。
- **在哪**：`SFT_WM_nochange_EN.py:51`、`online/sft_calib/`（`conditions.json`、8 個 bundle）、`online/make_sft_calib_stimuli.py`、`stimuli/snr0/`、`tests/test_premixed_stimuli.py`、三份操作指引、`CLAUDE.md`。公開的執行包 `VAWM_run` **還沒有更新**，實驗機要重新取得才會是 0 dB。

## 39. GRT 改用滑鼠作答，記錄軌跡，算猶豫時間（實驗室與線上都改）（2026-12-17）
- **決定**：使用者 12-17 指定。(1) GRT 的作答從按鍵改成滑鼠：從畫面中心 (0, 0) 出發，到按下左鍵確認為止的軌跡都記下來；(2) 實驗室與線上兩個都改；(3) 線上每題先點中心的起始鈕（瀏覽器不能移動游標），實驗室由 PsychoPy 直接把游標放到中心；(4) 線上要強制用滑鼠，檢查不到就不開始；(5) 加起動時限、算猶豫時間。
- **程序**：
  - 實驗室（`GRTv3_ada_EN.py`，`RESPONSE_MODE = 'mouse'`，`:480`）：四個選項出現的那一格把游標放到中心（`:2308`），之後每一格記一次位置（`:2311`），左鍵在某個選項的框內按下就是作答。不限作答時間。保留 `'keys'` 當開關，因為滑鼠這段沒有在 PsychoPy 上執行過。
  - 線上（`online/grt_calib/`，題目表第 3 版）：空框出現時中心同時出現起始圈，受試者按住左鍵不放；提示項目只在按著的時候出現，1 秒後選項出現、開始記軌跡；繼續按著拖到選項、在那裡放開、再點一下確認（使用者 12-17 指定），3 秒內完成。作答 = 確認的點擊；放開的位置與時間另外記（`mt_release_slot`、`mt_release_ms`）。選項出現前放開或離開圈的題照常進行、標記 `hold_ok = 0`；還沒到選項就放開的題標記 `drag_ok = 0`。
    （當天先做的是「提示項目消失後點一下起始圈」；使用者指出這樣受試者會想好才點，改成按住。按住發生在提示項目之前，所以擋得住「想好才點」；擋不住的是在按住的那 1 秒裡先決定——提示項目先於選項出現，實驗室版也一樣。）
  - **兩邊目前不同的地方**：線上要按住、拖、放開、再點；實驗室不用按住也不用拖（游標被放到中心，移過去點一下）。實驗室要不要改成同一套還沒定。（→ 同一天定案，見第 40 條：實驗室改成同一套，以下關於 `setPos` 與行號的敘述是改之前的狀態。）
  - 兩邊相同：選項的框 = 回饋畫的外框 7.0 × 9.5 度；起動時限 1 秒，超過只在答完後提醒一句、資料照留並標記 `init_late`。
- **猶豫時間怎麼算**（`mouse_measures.py`，兩邊共用同一個函式）：`init_time` = 選項出現到游標離開起點超過 0.3 度；`pause_time` = 開始移動之後停住的總時間（0.1 秒內移動不到 0.05 度算停住）；**`hesitation` = 兩者相加**。另外算最大偏離 MAD、平均偏離 AD、面積 AUC（相對於起點到終點的直線）、方向反轉次數、最高速度、一開始往哪個選項走（`init_slot`）、和最後選的是不是同一個（`changed_mind`）、離每個選項最近到多少。
- **線上能不能強制用滑鼠**：只能做到一半。頁面只接受指標類型是 `mouse` 的事件，所以觸控螢幕和手寫筆點不了、場次不會開始；沒有可懸停指標的裝置一開始就停。但筆電觸控板回報的類型也是 `mouse`，頁面分不出來，只能問一題（答「否」就結束）並記下答案。游標速度與加速度是作業系統的設定，頁面讀不到。
- **我定的數字**（使用者沒有指定，都是一個常數）：起動時限 1 秒；線上作答時限從 2 秒放寬到 3 秒；起始圈半徑 0.6 度；每秒最多留 250 個取樣點；停頓與起動的門檻。理由與出處見 `online/grt_calib/README.md`「需要研究者決定的事」。
- **文獻依據**（使用者提供的 Kieslich, Schoemann, Grage, Hepp & Scherbaum 2020，Behavior Research Methods 52:317–341，全文已讀）：他們的做法是點起始鈕 → 游標重設到鈕的中心 → 每 10 ms 記一次；用點擊作答的效果比「碰到就算」大；要求早點起動（0.6 秒內，超過在答完後提醒）的效果最大，他們試過 0.4 秒做不到；限制總作答時間 2.5 秒沒有顯著影響；游標速度與加速度會改變軌跡形狀。他們的建議表對「複雜的作業」建議靜止起始、不加起動時限——我們的作答畫面有四個每題換位置的選項，算不算複雜是判斷問題，所以起動時限設成可以關掉（`None`）。
- **驗證**（開發容器）：
  - `mouse_measures`：六組人造軌跡（直線、中途停住、繞向別的選項、小抖動、完全不動；事件式與逐格式取樣同一個動作）算出來的值等於設定的值。
  - 線上頁面：無頭瀏覽器用真的滑鼠事件做完場次；模擬受試者故意繞路的題 MAD 都在 3.5–4.5 度之間（設定是往別的選項走 4 度）、`changed_mind = 1`；故意停 250 ms 的題 `pause_time` 在 0.2–0.35 秒；頁面算的起動時間與 `mouse_measures` 算的相差不到 2 ms；Psi 用 `AGRT.py` 重跑仍相同。另外兩項測試：模擬受試者故意提早放開的題都被標記、故意晚按的題提示項目都有延後。完整一場（144 題、原速，24.6 分鐘）：模擬受試者故意做的每一種動作在資料裡的題數都對得上（不作答 9、繞路 31、提示項目期間放開 5、晚按 4、半路放開 10），繞路的題最大偏離中位數 4.01 度，Psi 用 `AGRT.py` 重跑 144 / 144 題相同。線上的指標算到「在選項上放開」為止，放開到確認點擊另記 `mt_confirm_time`。
  - 實驗室程式：只編譯過。它判斷「哪一下點擊算作答」的那段程式被原樣取出來，用假的滑鼠逐格執行（`tests/test_grt_mouse_lab.py`）：點在選項上算作答、選項出現時已經按著的鍵不算、拖進選項不算、點在選項外只計數。**PsychoPy 本身的行為（`setPos` 會不會真的移動游標、`getPressed` 的時間精度）沒有驗證過**；反應時間的精度是一格（60 Hz 時 16.7 ms）。
- **對照兩篇文獻後的缺口（12-17）**：使用者提供 Frame, Houpt & Johnson (2021)「Functional analysis of trajectories from multiple devices during a preferential choice task」（全文已讀），另查到線上做法的 Mathur & Reichling (2019, Behavior Research Methods，Qualtrics 上的滑鼠軌跡；讀到前六成原文，其餘是轉述）。
  - 已經有的：原始位置加時間（他們是 60 Hz 的像素）；以起點為原點；MAD、最大偏離的時刻；方向反轉；速度；記錄裝置、瀏覽器、視窗大小、像素比；「太晚起動」「超時」「提早動」三種提醒（Mathur & Reichling 是 700 ms / 5000 ms，我們 1 s / 3 s）；滑鼠與觸控板不混用（Frame 等的實驗 2 顯示三種裝置的軌跡形狀與時間都不同）。
  - 這次補上的：整條軌跡分析的前處理三步——固定時間間隔重取樣、101 點時間正規化、把每一題轉成「朝向所選選項」的座標（`mouse_measures.py` 的 `resample`、`time_normalise`、`to_target_frame`、`side_of`）。他們是兩個選項所以「鏡射左邊的」，我們四個角落改用旋轉，偏離的正負號代表偏左或偏右，`side_of` 告訴你左右各是哪個選項。函數型 ANOVA 本身沒有做（他們的 R 程式在 github.com/jhoupt/mouseANOVA）。
  - **沒做到、要研究者決定的**：(a) Frame 等強調選項在開始前是空白的，「讓決策只發生在滑鼠開始移動之後」——我們的提示項目先於選項出現，決策可以先完成（上面已記）。(b) 線上版**沒有滑鼠操作的練習題**：受試者第一題就是正式的校準題，而「按住、拖、放、再點」不是常見的操作；Mathur & Reichling 有 6 題不記錄的練習，文獻回顧裡練習題是必報項目。(c) 線上的「視角度」是名義上的（依視窗大小換算，不知道實際螢幕與距離）；Mathur & Reichling 發現縮放比例不標準的受試者，軌跡指標系統性偏大。我們有記 `device_pixel_ratio` 與 `px_per_deg`，但沒有據此排除或校正。(d) 加速度沒有算成指標（原始軌跡可以事後算）。
- **沒驗證的**：真人；實驗機；觸控板的軌跡長什麼樣；Chromium 以外的瀏覽器的事件取樣率。
- **在哪**：`mouse_measures.py`、`GRTv3_ada_EN.py`、`online/grt_calib/`（`experiment.js`、`conditions.json`）、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`、`online/grt_calib_browser_test.js`、`make_run_bundle.py`（把 `mouse_measures.py` 加進實驗機的包）、`tests/test_mouse_measures.py`、`tests/test_grt_mouse_lab.py`、`tests/test_grt_calib_browser.py`、`tests/test_grt_calib_plan.py`。

## 40. GRT：滑鼠練習題、全螢幕與禁止縮放、每題存檔／上傳；實驗室改成和線上同一套滑鼠操作（2026-12-17）
- **決定**：使用者 12-17 指定四件事：(1) 加滑鼠操作的練習；(2) 線上要求全螢幕做實驗、不允許縮放；(3) 線上原本整場結束才送資料，改成每個嘗試次都送；(4)「實驗版一樣」——實驗室版也照做。另外使用者問「probe 的內容、滑鼠點到的是哪個顏色與文字配對有沒有記」：有（`cue_color`、`probe_*` / `snd_probe`、`target_item`、`opt_perm`、`chosen_slot`、`chosen_item`），這次再加三欄直接可讀的 `chosen_color`、`chosen_label`、`target_label`（`GRTv3_ada_EN.py:2480`、`online/grt_calib/experiment.js:606`）。
- **實驗室改成同一套滑鼠操作**（第 39 條留下的未定事項）：空框出現時中心出現起始圈，按住左鍵；提示項目只在按著時出現；選項出現後按著拖到選項、放開、再點一下確認。程式不再自己移動游標（`setPos` 拿掉了，那是之前唯一沒把握的呼叫）。
  - 每一格的判斷寫在 `mouse_measures.py` 的 `HoldTracker`（`:231`）與 `DragAnswer`（`:277`），實驗室程式只負責每格讀滑鼠、把值餵進去（`GRTv3_ada_EN.py:1860`、`:2145`、`:2384`）。這樣判斷邏輯可以不靠 PsychoPy 測試。
  - 提示項目該出現（1.0 秒）而左鍵還沒按在圈上時，cue 這一段的時鐘停住、畫面維持空框與起始圈，3 秒後顯示一行提示；按住之後時鐘從 1.0 秒接著走（`:1906`–`:1917`）。停多久記在 `hold_wait_ms`。
  - 指標和線上一樣算到「在選項上放開」為止（`measures_to_release`，`mouse_measures.py:324`；`GRTv3_ada_EN.py:2494`），放開到確認點擊另記 `mt_confirm_time`。實驗室現在也寫 `hold_ok`、`hold_broken`、`hold_press_ms`、`hold_wait_ms`、`hold_ignored`、`drag_ok`、`mt_release_ms`、`mt_release_slot`、`mt_releases`、`mt_end`。
  - 說明文字 `MOUSE_INSTRUCTION` 改成按住／拖／放／點的寫法；線上不再自己改寫，直接用實驗室的字（`online/make_grt_calib_stimuli.py` 的 `adapt_text`）。起始圈半徑、提示出現的秒數、三句提醒也從線上的產生器搬到實驗室程式當唯一出處（`:492`–`:496`）。
  - 休息畫面裡「i = upper left…」的按鍵提醒，滑鼠模式下不再顯示。
- **練習題**（兩邊相同）：`N_MOUSE_PRACTICE = 6`（`GRTv3_ada_EN.py:497`），排在顏色校準之前。內容是顏色校準那一種題（四個方塊同一個清楚的 /bi/），顏色差用校準格點的最大值，答完有回饋與滑鼠操作的提醒。**不給 Psi、不計分**（`phase = practice_mouse`）。題號是負的（`trial_i` −6 … −1，`:522`），所以之後所有題號、區段界線、遮蔽音檔編號都沒變。6 題是 Mathur & Reichling (2019) 的題數。
- **線上：全螢幕與縮放**（題目表第 4 版，`experiment.js:158`–`:232`、`:670`）。瀏覽器能做到的和做不到的：
  - 全螢幕只能在使用者點擊時進入，而且隨時可以按 Esc 離開，頁面擋不住。所以：一開始有一頁要點按鈕進全螢幕才往下；之後只要離開全螢幕，整個畫面被蓋住，只剩一個「回到全螢幕」的按鈕，鍵盤與滑鼠都進不到作業裡。
  - 縮放**關不掉**。頁面做三件事：吃掉它能吃掉的快捷鍵（Ctrl/⌘ 加 + −、Ctrl 加滾輪、觸控板雙指縮放；Ctrl+0 留著，那是回到 100%）；進全螢幕前請受試者先按 Ctrl+0；之後持續檢查（視窗大小與像素比要和進全螢幕時一樣、雙指縮放要是 1、Chrome / Edge / Safari 還能從視窗外框與內框的比值直接看出縮放比例）。偵測到就蓋住畫面，直到恢復。
  - **Firefox 看不到絕對的縮放比例**（它的外框尺寸會跟著縮放變）：Firefox 上只偵測得到「開始之後的改變」，一開始就不是 100% 的話抓不到。
  - 蓋住畫面時正在進行的那一題照常做完、記下點了什麼，但標記 `void`（`fullscreen` 或 `zoom`）、`outcome = void`，**不給 Psi**，下一題同一個水準再出一次；下一題要等蓋板消失才開始。每題另記 `fs_exits`、`zoom_events`（整場累計）、`zoom_seen`、`fullscreen`。
- **線上：每題上傳**（`experiment.js:234`–`:268`）。
  - 每做完一題工作記憶題（練習題也算），把到目前為止的全部資料送到 Pavlovia，**每次都用同一個檔名**（`grt_calib_<代號>_SESSION_<開始時間>_trials.csv`）。送出的請求和 Pavlovia 自己的外掛最後存檔時送的一模一樣（`tests/fixtures/jspsych-7-pavlovia-2022.1.1.js` 的 `_uploadData`，`:497`–`:543`），條件也一樣：專案是 RUNNING 而且不是 pilot 連結。
  - 最後外掛仍然照原樣送一次完整檔（檔名現在帶受試者代號而不是 `PARTICIPANT`）。所以做完的人有兩個檔，中途離開的人有 `_trials.csv` 一個。轉檔程式兩種都吃（`file_kind` 欄會標）；同一場兩個都有時用完整檔。
  - 一次只送一個；上一個還沒送完時又做完一題，就在送完後補送最新的。送失敗只計數（`save_fail`），下一題再送一次全部，不會中斷實驗。每列記著「這一題之前」成功與失敗的次數。
  - 篩選階段就結束的人（母語、耳機、滑鼠答「否」）沒有任何工作記憶題，所以什麼都不送，畫面上「Nothing has been recorded」仍然成立。
  - **為什麼是同一個檔名、不是每題一個檔**：〔推論〕網路上查到「用額度時每個資料檔算一個額度」的說法（PsychoPy 論壇使用者的話，不是官方文件）；官方的說法是每場保留一個額度。同一個檔名在兩種算法下都是一場一個檔。代價是每次上傳都是全部資料，檔案愈來愈大（軌跡佔大部分；模擬的完整一場最後一次 314 kB、累計 25.3 MB，但模擬的軌跡每秒只有約 20 點，推估真人的完整檔約 0.5–1 MB、累計數十 MB 以上）。
  - **伺服器端沒驗證過的三件事**：同一個檔名重複上傳是不是覆蓋（還是被拒絕、或另存新檔）；一場上傳一百多次會不會被限速；額度是不是只扣一個。這三件從開發容器查不到（Pavlovia 的伺服器程式不公開），**正式收資料前一定要用 RUNNING 狀態跑一場短的（網址加 `?maxtrials=2`）看資料夾裡出現幾個檔、額度扣幾個**。要關掉每題上傳：`online/make_grt_calib_stimuli.py` 的 `SAVE_EVERY_TRIAL = False`。
  - Pavlovia 後台的「Save incomplete results」建議**不要開**：那是外掛在關頁面時用 `sendBeacon` 送一次全部資料（外掛 `:144`–`:158`、`:511`–`:514`，`sendBeacon` 在 `:513`）；〔未測〕瀏覽器對這種請求有大小上限（Chromium 是 64 KiB），我們的資料會超過，而且開了之後未完成的場次也會扣額度。每題上傳已經取代它的用途。
- **實驗室：每題存檔**。PsychoPy 是場次結束才寫資料檔。現在每做完一題，把目前為止的每一列寫到 `data/<檔名>_partial.csv`（`savePartial`，`GRTv3_ada_EN.py:2830`；先寫暫存檔再改名，寫到一半當機不會留下半個檔）；場次正常結束、完整檔寫好之後刪掉它（`:2876`）。所以資料夾裡看到 `_partial.csv` = 那一場沒有正常結束。寫檔失敗只印訊息，不會中斷實驗。
- **驗證**（開發容器；整套測試 145 項通過）：
  - 實驗室：`HoldTracker` / `DragAnswer` 直接測（按在圈外不算、離開圈或放開會計數、按著進選項不算作答、放開再點才算、半路放開、點在選項外）；cue 那段等待按住的程式從原始檔取出來，用假的視窗、滑鼠、時鐘逐格執行：按住時提示項目準時、沒按住時時鐘停住而 cue 自己的 2 秒不變、3 秒後出現提示；`savePartial` 取出來執行，每題之後檔案多一列。**程式本身沒有在 PsychoPy 上跑過**。
  - 線上：無頭 Chromium 真的進全螢幕做完場次。練習 3 題 + 顏色 3 題 + 聲音 3 題；第 2 題時離開全螢幕、第 5 題時改變像素比（縮放的效果）：兩次都出現蓋板，兩題都標成 void，Psi 沒有更新、同一個水準再出一次，`AGRT.py` 重跑仍相同。
  - 完整長度一場（6 + 72 + 72 題、原速 25.6 分鐘，真外掛 + 假伺服器）：150 次每題上傳全部同一個檔名、故意拒絕的 2 次都補齊、最後 1 個完整檔；第 40 題離開全螢幕、第 100 題縮放，2 題 void；`AGRT.py` 重跑 144 / 144 題相同；網頁沒有錯誤。
  - 上傳：載入 Pavlovia 的**真外掛**，伺服器用假的（記下每一個請求）。9 題 → 9 次每題上傳，全部同一個檔名；故意拒絕第 2、3 次，第 4 次補齊；最後外掛送完整檔並關閉場次；`_trials.csv` 轉出來的每一列和完整檔相同。pilot 模式下一次都不送。
- **沒驗證的**：Pavlovia 真伺服器對重複上傳的處理與額度（見上）；真人；Chromium 以外的瀏覽器的全螢幕與縮放偵測（Firefox 的限制是從它的行為推論的，沒有在 Firefox 上跑）；實驗室程式在 PsychoPy 上的行為（`getPressed` 每格讀一次，兩格之間放開又按下會漏掉；反應時間精度一格）。
- **在哪**：`GRTv3_ada_EN.py`、`mouse_measures.py`、`online/grt_calib/`（`experiment.js`、`index.html`、`conditions.json`）、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`、`online/grt_calib_browser_test.js`、`tests/fixtures/jspsych-7-pavlovia-2022.1.1.js`（Pavlovia 外掛的副本，MIT 授權，只給測試用）、`tests/test_grt_mouse_lab.py`、`tests/test_grt_calib_browser.py`、`tests/test_grt_calib_plan.py`。

## 41. 線上的兩個計算改用 WebAssembly：SFT 的校準擬合（新做）、GRT 的 Psi（從 JavaScript 改寫）（2026-12-17）
- **決定**：使用者 12-17 問「Adaptive SFT 的部分沒有線上可以處理計算的嗎」，我列了四條路，使用者指定「用 WebAssembly 寫」，接著指定「Psi.js 也是改寫成 web assembly」。使用者的理由是「js 計算浮點很爛」。
- **先講清楚的一點**：JavaScript 的浮點精度並不比較差。JS、Python、WebAssembly 都是 64 位元雙精度，加減乘除逐位相同；之前 `psi.js`（純 JS）對 `AGRT.py` 的差就是 1e-14 等級。WebAssembly 實際帶來的是：(1) `exp`、`log` 等函式編在模組裡，每個瀏覽器的結果逐位相同（JS 的 `Math.exp` 等在規格上允許最後一位不同）；(2) 可以直接用實驗室取樣器底層的函式庫，不用重寫取樣器；(3) 比較快。
- **SFT 校準擬合**（`online/sft_fit_wasm/`，新做）：
  - 實驗室當場做的是 `adaptive_vawm_EN.py:345` 的 `fit_points`：PyMC 擬合對數常態賽跑模型（ogival link、估 L、加判準 b0），取 50% 點與高原的後驗中位數當 L 與 H。PyMC 不能在瀏覽器裡跑。
  - 做法：同一個模型用 Rust 手寫成對數機率與梯度（`src/lib.rs:104`），取樣器用 nuts-rs 0.19.1——實驗室的 `nuts_sampler="nutpie"` 就是包這個函式庫——編成 WebAssembly（316 kB）。`sft_fit.js` 負責載入，並移植 `fit_points` 後半段把中位數換成 L / H 的規則與警告。
  - 編譯目標用 wasm32-wasip1 而不是 wasm32-unknown-unknown：nuts-rs 要用時鐘，後者會拉進一整套要另外產生膠水程式的 JS 綁定；前者只需要四個小函式，`sft_fit.js` 自己提供。
  - **驗證**：對數機率對獨立的參考公式差 4.1e-13；對 PyMC 差 2e-8，原因是 PyMC 把存活函數算成 `log1mexp(logcdf)`，尾端會掉位數（模組用互補誤差函數直接算）。13 組資料（5 場實驗室資料的兩個維度 + 3 個模擬受試者）的 L / H 和 PyMC 的差都在換亂數種子的變動範圍附近（顏色最大 0.54 ΔE、聲音最大 0.13 d′）；差最大的兩組用 8 個種子重跑後縮到 0.13 ΔE 以內。node 與無頭 Chromium 逐位相同；一次擬合約 1 秒（PyMC 在同一台機器約 5 秒）。規則的移植在 8 種情況下與實驗室那幾行結果相同。細節與圖在 `online/sft_fit_wasm/README.md`。
  - ~~還沒做：沒有接到線上 SFT 頁面。`online/sft_calib/` 第 3 段仍用所有人相同的暫定 H / L。接上去會改變線上實驗（每人用自己的 H / L、題目表要當場產生），而且擬合品質不好時怎麼處理要先定，所以留給研究者決定。~~ → 同一天接上了，見第 42 條。
- **GRT 的 Psi**（`online/grt_calib_psi_wasm/` → `online/grt_calib/psi.js`，題目表第 5 版）：
  - 原本的 `psi.js`（純 JS）一句一句搬成 Rust，運算元與順序相同，只有 `exp`、`log`、`log10` 改用模組自己的（libm）。編好的模組 33 kB，以 base64 放在 `psi.js` 裡面，所以網頁載入的檔案數不變、Pavlovia 上不用多放檔案。原本的 JS 留作 `psi_reference.js`，網頁不再載入。
  - `psi.js` 的介面不變，多一個 `GrtPsi.ready`：Chrome 不允許網頁同步編譯這個大小的模組，要等它完成（`experiment.js:123`）。題目表記著模組的檢查碼，網頁發現不符就不開始（`:138`）；每列資料記 `psi_engine`。
  - **驗證**：對 `AGRT.py` 576 題每題提出的格點相同，α 最大差 3.6e-14（和改寫前同一個等級）；對原本的 JS 版 216 題格點相同、估計值在 node 裡完全相同；無頭 Chromium 裡整頁跑過，`AGRT.py` 重算相同。
- **重編與一致性**：`python online/build_wasm.py` 從 Rust 原始碼編兩個模組並寫回 `psi.js` 與 `sft_fit.wasm`；`--check` 只比對不寫入（測試會跑）。相依版本由兩個 `Cargo.lock` 鎖住。編出來的位元組會不會在另一台機器上相同，取決於那台的 Rust 版本（這裡是 1.97.0），所以編好的模組一起放進版控。
- **沒驗證的**：Firefox、Safari；受試者機器上的擬合時間；Pavlovia 上的執行（第 5 版已推上去，但沒有人開過）。
- **在哪**：`online/sft_fit_wasm/`、`online/grt_calib_psi_wasm/`、`online/grt_calib/psi.js`、`online/build_wasm.py`、`online/sft_fit_compare.py`、`online/sft_fit_browser_test.js`、`tests/test_sft_fit_wasm.py`、`tests/test_grt_calib_psi.py`。

## 42. 線上 SFT：頁面自己擬合、每人用自己的 H / L；「只有校準」與「正式」分成兩個專案；請受試者關夜光；SFT 的顏色是 ΔE76（2026-12-17）
- **決定**（使用者 12-17 的四句話）：「把擬合接到線上 SFT 頁面」；「加關掉夜光」；「把正式跟只有 adaptive procedure 在 pavlovia 分開實驗專案，在 Gitlab 也是」；以及問 ΔE76 與 ΔE00 哪個準（「lab 是一開始預定」）。
- **擬合接上頁面**（題目表第 5 版）：
  - 每一段校準題做完，頁面用第 41 條的模組擬合（`online/sft_calib/experiment.js:488` `runFit`）。用哪些題和實驗室同一個篩選（`SFT_WM_nochange_EN.py:349-350`）；設定是實驗室的 `FIT_KW`，由產生器讀出來寫進題目表（`online/make_sft_calib_stimuli.py:372`）；種子固定 42（`fit_lnrm_v2` 的預設），所有人相同。結果每個維度一列 `task = sft_fit`。
  - 主作業的聲音要事先混好、學的項目所有人相同，但每個人的 H / L 不同。做法是題目表替每一組帶著任何 H / L 都選得到的材料：顏色是每個學過的顏色一張表（6–70 ΔE、每 0.5 一格、129 格；`make_sft_calib_stimuli.py:213` `study_set`），頁面取最近的一格；聲音照實驗室的規則取 d′ 最近的干擾子音（`adaptive_vawm_EN.py:228` `foil_for`），所以每個出現聲音干擾的探測對 14 個可能的子音各混一個檔（同一個噪音種子）。主作業的聲音檔從 90 個變成 610 個（約 23 MB）。
  - 「層級 → 刺激」的規則寫在三處並互相核對：頁面 `experiment.js:537` `resolveSet`；轉檔 `online/pavlovia_to_sft_calib_csv.py:60` `resolve_set`，資料的每一列都用它重算，不符就拒絕；產生器 `make_sft_calib_stimuli.py:235` `check_resolve` 拿它和 `foil_for` 比。
  - **算不了**（可用的題少於 6、全部答一樣、模組載不進來）→ 那個維度用實驗室的暫定值，資料寫 `provisional: 原因`（`experiment.js:497`）。**算得了但不好**（警告、超出範圍）→ 照實驗室：用夾過的值繼續，警告記在資料裡。後面這條是照搬實驗室，不是另外決定的；要不要改（換種子重算、請受試者重做、直接結束）**還沒定**。
- **分成兩個專案**：
  - `LoraC/sft_calib`（`online/sft_calib/`）：只有 adaptive procedure。兩段校準，各自做完就擬合並記下 L / H，然後結束，約 25 分鐘。`LoraC/sft_main`（`online/sft_main/`）：正式。同樣的兩段校準與擬合，再接主作業，用這個人自己的 L / H。
  - 網頁程式只有一份。原始檔在 `online/sft_calib/`，產生器複製到 `online/sft_main/`（`make_sft_calib_stimuli.py:103` `PAGE_FILES`、`:361`）。兩邊的差別只在題目表：`sft_main` 的有 `dfp`（主作業），`sft_calib` 的沒有，頁面看到沒有就不做第 3 段（`experiment.js:207`）。校準的題目、聲音檔、噪音兩邊逐位相同。為什麼不寫兩份程式：兩份會各自改、慢慢不一樣，而「正式」的校準必須就是「只有校準」那個專案量的那個東西。
  - 資料的 `design` 欄（`sft_calib` / `sft_main`）分辨兩者，轉檔依它讀對應的題目表（`pavlovia_to_sft_calib_csv.py:185`）。
  - **主作業的組數沒有因為叫「正式」而改**：仍是 12-09 定的 1 組練習 + 4 組（`make_sft_calib_stimuli.py:95-96`），只夠看作業與資料對不對，不夠算 SIC / MIC（實驗室是 2 組練習 + 6 × 14 組）。要改成正式的題數得先定兩件事：聲音每組約 4.5 MB，84 組約 380 MB，不能再開始前一次載完；時間約一小時再加校準 25 分鐘。**還沒定。**
  - 線上的 GRT 只有校準（`LoraC/grt_calib`），沒有正式作業的線上版，所以沒有東西可分。
- **夜光**：
  - 夜光濾鏡（Windows 的 Night light、Mac 的 Night Shift 與 True Tone、f.lux）是作業系統在網頁畫好之後才套上的，**網頁偵測不到**。
  - 做法：線上頁面在「有線耳機」那一題之後多問一題，請受試者關掉並回答，答 N 就結束（SFT 兩個專案：`online/sft_calib/experiment.js:436`；GRT 校準第 6 版：`online/grt_calib/experiment.js:743`）。答案記在 `night_light_off`。自我報告，無法查證。
  - SFT 頁面另外記下它看得到的東西，不因此擋人（`experiment.js:227-234`）：當地時間、高對比／反相模式、深色偏好、色域、頁面設的顏色讀回來有沒有被改。
  - 為什麼值得問（**模擬，不是量測**；通道增益模型，色溫 3400 K）：名目 ΔE 20 的一對顏色，套上夜光後平均仍約 19.6，但第 10–90 百分位從 20–20 變成 13.8–25.4。也就是平均差不多、每一對的差距變得不齊。
- **SFT 的顏色距離是 ΔE76，不是 ΔE00**：
  - 程式一直是 ΔE76（CIELAB 裡的直線距離，`adaptive_vawm_EN.py:164` `delta_e`）；`:109` 的註解原本寫 ΔE00，是註解錯，這次只改註解，程式沒動。GRT 的顏色軸才是 ΔE00（`agrt_setup.py`）。
  - ΔE76 不是比較準。ΔE00 是後來為了讓「數字一樣、看起來差一樣多」而修正的公式。模擬這個作業的顏色：ΔE00 平均約是 ΔE76 的 0.65 倍，而且同一個 ΔE76 依方向不同差到兩倍（ΔE76 = 20 → ΔE00 的第 10–90 百分位 8.7–17.2）。
  - 要不要把 SFT 的干擾色改成用 ΔE00 選：會讓同一個層級看起來比較一致，但改的是實驗室的設計，已收的 pilot 是 ΔE76，新舊不能直接比。**還沒定**，程式沒有改。
- **驗證**：整套測試 173 項通過。無頭 Chromium 裡：兩個專案的短場次都走完（`sft_calib` 在兩次擬合後結束、沒有主作業；`sft_main` 的主作業每一列都是擬合結果對應的刺激）；頁面的擬合和 node 裡同一個模組逐位相同。`sft_main` 完整一場（模擬受試者，284 個探測，24.7 分鐘，沒有頁面錯誤）：頁面算的顏色 L / H 9.89 / 18.10、聲音 1.32 / 3.59，離線 PyMC 對同一批資料 9.93 / 18.04、1.32 / 3.60；每次擬合約 2.3 秒。同一批按鍵再跑一場，頁面記到的反應時間每題差幾毫秒，結果差約 0.1 ΔE、0.09 d′。（→ 第 43 條：第三場顏色 H 差到 0.56 ΔE，是取樣的隨機誤差，H 的標準差約 0.14–0.34。）GRT 第 6 版只跑了測試裡的短場次，沒有重跑完整一場（改動只有多一題是非題）。上線：`LoraC/grt_calib`（第 6 版）`23 of 23 files identical.`、`LoraC/sft_calib` `17 of 17 files identical.`；`LoraC/sft_main` 的 GitLab 專案已用推檔建立，執行網址在研究者於後台設狀態之前是 404。
- **沒驗證的**：真人；Firefox、Safari；受試者機器上擬合要多久；Pavlovia 上的執行與存檔；夜光與 ΔE 的數字是模型算的，沒有用色度計量過螢幕。
- **在哪**：`online/sft_calib/`、`online/sft_main/`、`online/make_sft_calib_stimuli.py`、`online/pavlovia_to_sft_calib_csv.py`、`online/pack_stimuli.py`、`online/check_pavlovia_deploy.py`、`online/sft_calib_browser_test.js`、`tests/test_sft_calib_online.py`、`tests/test_sft_calib_browser.py`；GRT：`online/grt_calib/experiment.js`、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`。

## 43. 線上 SFT 也要全螢幕、禁止縮放、每題上傳；三個線上專案接上 Prolific（2026-12-17）
- **決定**（使用者 12-17）：「線上 SFT 也加全螢幕、禁止縮放、每題上傳」，接著「你可以加上整合到 prolific 嗎」。前者是第 40 條替 GRT 做的那三件事搬到 SFT（題目表第 6 版，兩個專案都有，因為是同一份程式）；後者 SFT 兩個專案與 GRT 校準（第 7 版）都加。
- **全螢幕與縮放**（`online/sft_calib/experiment.js:248` 起；做法與限制和第 40 條相同，不重寫）：歡迎頁之後有全螢幕頁（`:399`）；離開全螢幕或看到縮放就出現蓋板，按鍵到不了作業。網頁關不掉縮放，只能擋快捷鍵與「看」；Firefox 一開始就縮放著進來的人偵測不到。
- **SFT 和 GRT 不一樣的地方：一題是好幾個畫面串起來的**（凝視點、兩個顏色、兩個聲音、探測，各是 jsPsych 的一個項目，時間由 jsPsych 排）。所以：
  - 被打斷的那一題不停下來，在蓋板底下照時間跑完，記進資料並標 `void`（`:320`）；下一題開頭有一個等待點，蓋板消失才開始（`:321`、`:143` `SftWaitPlugin`）。
  - **作廢的校準題不進擬合**：頁面的擬合（`:490`）、離線的 `online/fit_sft_calib.py:64`、分析的 `analyze/_common.py:76` 都跳過。這是 GRT「作廢的題不給 Psi」的對應。
  - 主作業：探測進行中被打斷 → 那個探測作廢；一組的學習階段被打斷 → 那一組 16 個探測全部作廢（`:564`，`void_study`）。
  - 作廢的不補做（題目與聲音是事先排好的）。作廢太多、可用的題少於 6 題時，那個維度退回暫定值（第 42 條的規則）。
- **每題上傳**（`:337`–`:357`）：每答完一個探測、每次擬合之後，把到目前為止的資料用同一個檔名送出；條件與請求和 Pavlovia 外掛自己的相同（第 40 條）。
  - 和 GRT 不同：**每題上傳的檔只放有 `task` 的列**（`:348`）。SFT 一題有七、八列（每個畫面一列），整場約 1700 列、1.1 MB；全部都送的話 284 次上傳合計約 160 MB。只送有 `task` 的列（約 300 列）就剩六分之一。完整檔不變。
  - 完整檔的檔名改成帶頁面編號（`command: "finish", participantId: PID`，`:611`），和 GRT 一致。
- **Prolific**（SFT `:74`、`:372`、`:377`；GRT `online/grt_calib/experiment.js:42`、`:297`、`:302`；步驟在 `online/PROLIFIC.md`）：
  - 連結帶 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID` 時記進每一列。做完、資料存好（外掛送出完整檔並關閉場次）之後才顯示結束頁，3 秒後導到 `https://app.prolific.com/submissions/complete?cc=<完成碼>`。
  - 中途結束（是非題答 N、耳機檢查沒過、不能全螢幕、GRT 沒有滑鼠）：多一行請他回 Prolific 退回這次參加，不給完成碼。要不要改用 Prolific 的「篩掉（screen-out）」付一小筆錢，是研究者的決定，沒有做。
  - **完成碼目前是空的**（`online/make_sft_calib_stimuli.py:116`、`online/make_grt_calib_stimuli.py:93`）：每個 Prolific 研究有自己的碼，要研究者建了研究才有。空的時候做完只顯示「Prolific ID 已記錄」，不導去任何地方。
  - 受試者編號仍然不用 Prolific ID（頁面自己產生、轉檔時給研究編號）；Prolific ID 只多記三欄，轉檔時印出並寫進摘要。
  - Pavlovia 外掛在離開頁面時會讓瀏覽器問「要離開嗎」，結束後沒有收回（它移除的是一個沒存起來的函式）。頁面在自己要導走時把這個詢問關掉（SFT `:81`）。拿掉這一行重跑，瀏覽器問了 1 次；有這一行 0 次。
  - 母語篩選：Prolific 的預篩有 First language，研究者在後台選；頁面的母語題留著當第二道。用程式（API）建研究沒有做：這個環境連不到 Prolific，而且發佈會扣款。
- **驗證**：整套測試 181 項通過（無頭 Chromium；Pavlovia 用它真的外掛對一個假的伺服器，Prolific 用假的參數與假的網頁）。`sft_main` 第 6 版完整一場（模擬受試者，284 個探測，24.7 分鐘，沒有頁面錯誤）：故意離開全螢幕 3 次、縮放 1 次，作廢 19 題（校準 2、主作業 17，其中 16 題是學習階段被打斷的那一組）；每題上傳 286 次都在同一個檔名下，單次 8–285 kB，合計 37.6 MB，故意拒絕的 2 次由下一次補上；最後一次每題上傳的檔與完整檔轉出來的校準 144 題、主作業 80 題逐欄相同；場次關閉後導到 Prolific 並帶測試用的完成碼，瀏覽器沒有詢問。GRT 第 7 版只跑了測試裡的短場次。上線：`LoraC/grt_calib`（第 7 版）`23 of 23 files identical.`、`LoraC/sft_calib`（第 6 版）`17 of 17 files identical.`；`LoraC/sft_main` 已推到 GitLab，執行網址仍是 404（等後台設狀態）。
- **順帶量到的：頁面算的 H 有取樣的隨機誤差**。這一場頁面的顏色 H 是 18.66，離線 PyMC 是 18.04；同一批按鍵的前兩場（第 42 條）是 18.10、18.20。用 8 個種子重算同一批資料：H 的標準差 0.14–0.34 ΔE，L 的標準差 0.02–0.03。所以第 42 條寫的「同一批按鍵再跑一場差約 0.1 ΔE」低估了 H 的變動；L 沒有問題。要縮小可以加取樣數，會和實驗室的 `FIT_KW` 不同，**還沒定**。
- **沒驗證的**：真的 Prolific（後台步驟是憑記憶寫的，沒有對照它現在的說明文件）；真的 Pavlovia 伺服器怎麼處理同名重複上傳、一場扣幾個額度；真人；Firefox、Safari 的全螢幕與縮放行為（只跑了 Chromium）。
- **在哪**：`online/sft_calib/experiment.js`、`online/sft_calib/index.html`（蓋板的樣式）、`online/make_sft_calib_stimuli.py`、`online/pavlovia_to_sft_calib_csv.py`、`online/fit_sft_calib.py`、`analyze/_common.py`、`online/sft_calib_browser_test.js`、`tests/test_sft_calib_browser.py`、`tests/test_sft_calib_online.py`；GRT：`online/grt_calib/experiment.js`、`online/make_grt_calib_stimuli.py`、`online/pavlovia_to_grt_calib_csv.py`、`online/grt_calib_browser_test.js`、`tests/test_grt_calib_browser.py`；`online/PROLIFIC.md`。

## 44. 實驗室 SFT 主作業的指導語改成「又快又準」（2026-12-23）
- **決定**（使用者 12-23：「把指導語改成又快又準」）：`SFT_WM_nochange_EN.py:465` 每個主作業區塊開頭那一頁的句子，從 "Answer as accurately as you can; speed is not important." 改成 "Answer as quickly and as accurately as you can."。英文句子是我照「又快又準」直譯的。
- **為什麼**：SFT 的分析（SIC / MIC、校準的競賽模型）用反應時間，原本的句子卻告訴受試者速度不重要。這是寫論文流程段落、對照程式時發現的。
- **只改了這一句**。沒有動的：
  - 校準的說明頁（`SFT_WM_nochange_EN.py:310-319`）和主作業開頭的說明頁（`:457-461`）本來就沒有提到速度，現在也沒有。校準的擬合同樣用反應時間。（校準說明頁 → 第 45 條已加。）
  - 線上 SFT 的頁面（`online/sft_calib/experiment.js:603`，`sft_main` 是它的複本）還是舊句子。線上與實驗室的修改互不照抄，要改請另外說。（→ 第 45 條已改。）
  - GRT（`GRTv3_ada_EN.py`、`GRTv3_EN.py`）不在範圍內。
- **驗證**：`python -m py_compile SFT_WM_nochange_EN.py` 通過；不需要瀏覽器的三個快速測試檔通過。**編譯過，沒有在 PsychoPy 裡跑過。**
- **資料**：這一天之前收的實驗室 SFT 資料是在舊指導語下收的，反應時間不能和之後的直接合併比較。

## 45. 「又快又準」也放進實驗室 SFT 的校準說明頁與線上 SFT（題目表第 7 版）（2026-12-23）
- **決定**（使用者 12-23：「線上 SFT 和校準說明頁也改成又快又準」）：第 44 條留下的兩處都改，句子同一句 "Answer as quickly and as accurately as you can."。
- **改了三個地方**：
  - 實驗室校準說明頁：`SFT_WM_nochange_EN.py:317`，在「Please press Y or N on EVERY trial…」之前加一段。顏色與聲音兩段校準用同一頁，所以兩段都有。
  - 線上校準說明頁：`online/sft_calib/experiment.js:518`，同樣的位置加一段。
  - 線上主作業開始前那一頁：`online/sft_calib/experiment.js:603`，"Answer as accurately as you can; speed is not important." 換成新句子。這一頁只有 `sft_main` 會出現（`sft_calib` 沒有主作業）。
- **題目表第 7 版**（`online/make_sft_calib_stimuli.py:377`）：受試者看到的字變了，所以版本加一。題目、聲音檔、打包檔都沒變：重建後兩個專案各只有 `conditions.json`（`version`、`built` 兩行）和 `experiment.js` 不同。
- **新句子都加在原有的那一行程式上**，兩個檔的行數不變，所以文件裡舊的 `檔名:行號` 不用移。
- **沒有動的**：實驗室主作業開頭的說明頁（`SFT_WM_nochange_EN.py:457-461`）和線上對應的那一頁仍然沒提速度；每個區塊開頭那一頁有（第 44 條）。GRT 不在範圍內。
- **驗證**：見 `online/sft_calib/README.md`「第 7 版」。實驗室腳本只編譯過，沒有在 PsychoPy 裡跑過；說明頁多了兩行字，在實驗室螢幕上會不會超出畫面沒有看過。
- **資料**：線上第 6 版以前、實驗室 12-23 以前收的資料是在舊指導語下收的；每一列有 `version` 可以分。

## 46. GRT 加一個「沒有提示」的做法：學習完直接出現探測與四個空框，受試者點項目出現過的角落；原本的保留；另存新程式（2026-12-24）
- **決定**（使用者 12-23：「GRT 實驗要變動，保留原本，增加 no_cue，然後在 studying list 結束直接出現 probe，受試者要根據他們先前出現的地方移動滑鼠，然後按下代表正確答案，probe 跟選項同一個畫面」）。我再問了三件事，回答是：
  - 作答畫面的四個角落放**四個空的位置框**；受試者點的是探測項目學習時出現的角落（答案是位置）。
  - 原本和 no_cue **另存一支新程式**並存（不是開關，也不是同一場混合）。
  - **實驗室和線上都做**。
- **做了什麼**：
  - 實驗室：新檔 `GRTv3_nocue_EN.py`（`expName = 'GRTv3_nocue'`，`:68`）。由 `GRTv3_ada_EN.py` 改寫而來，之後兩支分開維護。
  - 線上：新專案 `online/grt_nocue/`（自己的 `experiment.js`、題目表、聲音），產生器 `online/make_grt_nocue_stimuli.py`。只有兩段校準，和 `grt_calib` 一樣不含練習與主實驗。
  - **原本的沒有動**：`GRTv3_ada_EN.py`、`mouse_measures.py`、`online/grt_calib/` 要上傳的檔案（`MANIFEST.sha256` 列的 23 個）和上一個提交逐位元相同（`git diff --quiet HEAD` 驗過）。`online/grt_calib/README.md` 只改了幾個行號（它引用的兩支工具程式多了幾行）。
- **一題的流程**（兩邊相同）：學習（不變）→ 遮蔽（不變）→ 螢幕中央出現起始圈，按住左鍵 → 一按住就出現作答畫面：探測的顏色在中央（4 × 4 度方塊）、探測的聲音播一次、四個角落各一個空框 → 按著拖到一個框、放開、點一下確認。
  - 實驗室：`GRTv3_nocue_EN.py:1811-1891`（`ready`：等按住）、`:1897`（作答畫面的元件）、`:1988`（探測的聲音）。
  - 線上：`online/grt_nocue/experiment.js:441`（起始圈）、`:539`（按住就開始）、`:550`（作答畫面）。
- **計分沒有重寫**：`opt_perm` 原本是「選項位置 → 項目」（每題隨機），這裡設成 `quad_content`，也就是「角落 → 學習時在那裡的項目」（實驗室 `:1913`，線上 `:385`）。之後的 `chosen_item`、`outcome`、Psi 的更新（顏色段看顏色位元、聲音段看音節位元）都是原來那幾行。校準題有兩個角落在被校準的維度上是對的，點哪個都算對，和原本「兩個選項內容相同」一樣。
- **資料欄位**：原本的欄位全部留著，多一欄 `procedure = 'no_cue'`（實驗室 `:1875`，線上 `:635`）。沒有提示，提示的欄位填「提示和探測一致」的值（`cue_valid = 1`、`relation = 0`、`cued_item = target_item`），讓原本的分析程式讀得了。**`cue_valid = 1` 在這個做法裡不代表有提示，要看 `procedure`。** 實驗室檔少了 `cue.*`、`Cue.*`、`BOX.*`、`UL.*`、`vUL.*` 這些時間戳欄位（那些元件不存在了），多了 `ready.*`、`frameUR.*` 等；`analyze/`、`push_data.py`、`online/*.py` 都沒有讀前者（grep）。
- **沒有人指定、我照原本的值或自己定的**（都列在「還沒決定的」）：
  - 主實驗題數：沒有提示就沒有「提示錯誤」的題，我把 576 題改成每個（項目 × 序位）格 36 題，總數和區塊數（4 × 144）不變（`GRTv3_nocue_EN.py:456`）。練習 15 題、校準 72 + 72、滑鼠練習 6 題不變。
  - 「太晚開始移動」的提醒關掉（`MOUSE_INIT_LIMIT = None`，`:504`）：原本選項出現前探測已經看過，1 秒內該動；這裡探測和框同時出現，得先看先聽。起動時間照樣記錄。
  - 點擊範圍 = 看得到的框（4 × 4 度，`:511`）；回饋的粗框同一個大小。
  - 探測的方塊留到作答為止；回饋時收掉（回饋的字在中央）。
  - 線上的作答時限照 `grt_calib` 的 3 秒，但這裡探測的聲音是在這 3 秒裡播的。實驗室沒有時限（和原本一樣）。
  - 遮蔽保留。「學習結束直接出現探測」我解讀成拿掉提示那一段，不是拿掉遮蔽。
  - 說明文字是我寫的草稿（`:426`、`:522`、`:523`、`:515`、`:516`、`:2245`、`:2298`）。實驗室 GRT 的「speed is not important」那句沒有動（第 44、45 條只改了 SFT）。
- **共用與分開**：線上的建置共用 `make_grt_calib_stimuli.py`（`online/make_grt_nocue_stimuli.py:158` `configured()` 換設定、跑完還原）；`psi.js`、`index.html`、`js/` 是從 `grt_calib/` 複製的；`experiment.js` 各自一份。為了共用，原本的產生器多了兩個具名常數（`online/make_grt_calib_stimuli.py:103-104`）和兩處不改變輸出的寫法；`grt_calib` 的題目表測試照過，表示它的輸出沒有變。轉檔程式看 `design` 選題目表（`online/pavlovia_to_grt_calib_csv.py:45`），瀏覽器驅動程式多了 `--dir=`（`online/grt_calib_browser_test.js:53`）。
- **一個要知道的差別**：實驗室裡如果起始圈出現時左鍵已經按在中央，會直接通過（`HoldTracker` 原本的規則）；線上要有一次新的按下。兩邊原本就是這樣。
- **驗證**：見 `online/grt_nocue/README.md`「驗證」。**實驗室程式只編譯過、邏輯用替身測過（`tests/test_grt_nocue_lab.py`），沒有在 PsychoPy 裡跑過**；畫面長什麼樣、探測的聲音和框是不是同一幀開始，要在實驗機上看。
- **12-25 獨立檢查後的更正** → 第 47 條（`POS_cue` 的值、少掉的時間戳欄位清單、練習題的組成、實驗室與線上的差異）。
- **沒做的**：`make_run_bundle.py` 沒有把 `GRTv3_nocue_EN.py` 加進實驗機用的公開包（沒有要求更新 VAWM_run）；Pavlovia 上還沒有 `grt_nocue` 專案（新專案的名稱與建立等研究者說）。

## 47. no_cue 的獨立檢查：沒有找到會讓資料出錯的問題；一個欄位改了，文件補上沒寫的差異（2026-12-25）
- **做了什麼**（使用者 12-25 要試用量報告的建議，其中兩項是用獨立的代理人檢查）：兩個只能讀、不能改檔的代理人，一個逐項比對實驗室與線上（原本與 no_cue 各一組），一個逐段比對 no_cue 與原本（實驗室 855 行差異、線上 246 行），並用替身把實驗室 no_cue 的 `:1811-2267`（等按住、作答畫面、計分、Psi、回饋）實際跑了 31 題。
- **結論**：只有預期的地方不同；沒有用到卻沒定義的名稱，沒有還在引用已拿掉的元件。原本的 `GRTv3_ada_EN.py` 在第 985 行之前、和學習、遮蔽那幾段與 no_cue 逐字相同。
- **改了一個欄位**：實驗室 no_cue 的 `POS_cue` 原本寫螢幕中央 `(0.0, 0.0)`，而線上轉檔後寫的是目標的角落（`online/pavlovia_to_grt_calib_csv.py:228`），同一欄兩種意思。現在實驗室也寫目標的角落（`GRTv3_nocue_EN.py:1825`），和第 46 條說的「提示欄位填提示正確時的值」一致；探測仍然畫在中央（`PROBE_POS`）。`analyze/` 沒有讀這一欄。線上題目表因為記了實驗室腳本的指紋而重建，內容只有那一行不同。
- **第 46 條要補的**：
  - 實驗室 no_cue 少掉的時間戳欄位完整清單是 `cue.started/stopped`、`Cue.started/stopped`、`targetC.stopped`、`BOX.started`、`UL/UR/BL/BR.started`、`vUL/vUR/vBL/vBR.started`；多的是 `procedure`、`ready.started/stopped`、`frameUR/UL/BL/BR.started`。
  - 練習 15 題的組成變了：原本 10 題提示正確 + 5 題提示錯誤，現在是 16 個（項目 × 序位）格裡抽 15 格各一題（`GRTv3_nocue_EN.py:527-529`）。題數沒變。
  - 實驗室的 `hold_ok` 永遠是 1、`hold_broken` 永遠是 0（等到按住才往下），所以「請按住」那句提醒在實驗室不會出現。
- **實驗室與線上的差異，之前沒寫下來的**（程式沒有改，寫進兩個 README）：線上把「speed is not important」換成 3 秒時限的句子；起始圈出現時左鍵已按著，實驗室直接通過、線上要重按；很快作答時實驗室會把探測的聲音停掉、線上讓它播完；線上的時間零點比畫面早約一次更新【推】；線上聲音排在畫面後 20 毫秒。清單在 `online/grt_calib/README.md` 第 31–37 項與 `online/grt_nocue/README.md`「和實驗室程式不同的地方」。
- **順便更正 `online/grt_calib/README.md` 四處過時的說明**：作答時限現在是 3 秒（原寫第 3 版 2.5 秒）；全螢幕是按鈕頁（原寫第一次按空白鍵）；回饋後空白的行號 `:2606`（原寫 `:2613`）；滑鼠作答的行號 `:2381-2389`（原寫按鍵那一支的 `:2391`）。
- **測試的缺口**（檢查的人指出的）：`tests/test_grt_nocue_lab.py` 真的從原始碼執行的是題目計畫、等按住、角落對項目與計分、Psi 更新、回饋；**作答畫面那個逐幀迴圈（`GRTv3_nocue_EN.py:1949-2075`）只檢查了字串在不在**，滑鼠練習的計分、滑鼠欄位、提醒文字也沒有測試。檢查的人用臨時的替身跑過一次沒有錯，但那不是 repo 裡的測試。
- **驗證**：`python -m py_compile GRTv3_nocue_EN.py` 通過；`pytest -q tests/test_grt_nocue_plan.py tests/test_grt_nocue_lab.py tests/test_grt_nocue_browser.py tests/test_grt_calib_plan.py tests/test_online_manifest.py` 通過（數字見提交訊息）。兩份檢查都沒有跑 PsychoPy，也沒有跑瀏覽器。

## 48. 程式結構的文字說明：一份索引加八份細部；程式沒有改（2026-12-25）

- **決定**（研究者要求）：程式的結構用文字寫、不畫圖；按程式語言分開；要寫到函式裡面，不只列大函式；不同程式分開寫。
- **做了什麼**：`PROGRAM_MAP.md`（索引：每支程式的段落與行號，Python / JavaScript / Rust / R 分開）；`program_map/01`–`08`（細部，每支程式一份，共 7216 行：每個函式或段落收什麼、逐步做什麼、每個分支、設的變數、畫什麼播什麼多久、寫哪些欄位）。`ARCHITECTURE.md` §8 加一句指到這裡。
- **在哪**：`PROGRAM_MAP.md`、`program_map/`。
- **驗證過的**：八份各自回報把自己的引用逐一對過原始碼。放進來之前另外用腳本對過 5413 個引用：沒有行號超出檔案範圍；隨機抽 17 句和被引用的程式行並排讀過，都相符。沒有提到工具或模型名稱、沒有人名與電子郵件、沒有圖。
- **沒有驗證的**：沒有逐句人工核對八份的全部內容；標「（推論）」的句子是從程式推出來的，沒有用資料檔或實際執行確認。這八份是當天的紀錄，程式改了之後行號會移，不逐次更新。
- **寫的過程中看到、沒有動的**（每份最後一節有完整清單與行號；多數是過時的註解。下面是可能影響資料或公開內容的，要不要處理等研究者決定）：
  1. 兩支實驗室 GRT 與 `GRTv3_EN.py` 的 `originPath`（`GRTv3_ada_EN.py:149`、`GRTv3_nocue_EN.py:162`）是 Builder 留下的另一台電腦的絕對路徑，裡面有一個使用者帳號名稱和一個機構名。`GRTv3_ada_EN.py` 在公開包的檔案清單裡（`make_run_bundle.py:25`）。
  2. 實驗室 SFT 顏色校準：找不到指定距離的顏色時探測色改用目標色（`SFT_WM_nochange_EN.py:266-267`），這一題仍算「不一樣」、距離記成 0，而且符合進擬合的條件（`SFT_WM_nochange_EN.py:349-350`）。多常發生沒有量過（推論）。
  3. 實驗室 SFT 的反應時間時鐘在聲音開始與第一次翻頁之前歸零（`SFT_WM_nochange_EN.py:144-150`），零點比探測真正出現早一點；差多少沒有量。
  4. GRT 校準與滑鼠練習的題：`outcome` / `is_correct` 改成只看被校準的維度（`GRTv3_ada_EN.py:2525-2528`、`:2537-2541`），`err_rel` 沒有跟著改（`GRTv3_ada_EN.py:2473`），同一列可能 `outcome = 'correct'` 而 `err_rel` 有值。兩支實驗室程式與兩個線上頁面相同（推論）。
  5. GRT 主實驗選項上的音節標籤看 SNR 的正負號（`GRTv3_ada_EN.py:2104`）；校準出來的兩個 SNR 若同號，四個標籤會相同（推論；沒有檢查校準結果會不會同號）。
  6. 線上 GRT 頁面寫的 `psi_ties`、`save_last_error`、`fs_gate_clicks` 三欄不在轉檔的欄位清單裡（`online/pavlovia_to_grt_calib_csv.py:50-77`），轉出的 CSV 沒有。
  7. `online/sft_calib/js/sft_fit.js` 每次建置都從 `online/sft_fit_wasm/` 重寫（`online/make_sft_calib_stimuli.py:363-370`）；直接改專案資料夾裡那一份會被蓋掉。
  8. `audio_pick.py:314-325` 的校正噪音用 SFT 語音檔的取樣率；GRT 的聲音是 44100 Hz。

## 49. 程式易讀程度評分；研究者想藉這個專案練程式能力（2026-12-25）

- **研究者說的**：平常用 Builder、會寫 Code Component；想透過這個實驗提升程式能力（函式、for 迴圈、也許物件導向），但前提是自己讀得懂，不要太難、能多點練習。
- **做了什麼**：只評分，程式沒有改。八支（組）程式各由一位評分者照同一份評分表評，結果與方法在 `review/readability_2026-12-25/README.md`：實驗程式 48–57 分，模組與工具 64–70 分；兩對內容相近的程式分數差 3.8 與 4.3，誤差約正負 4 分。
- **向研究者提的練習順序**（建議，還沒做）：拿 `SFT_WM_nochange_EN.py` 當練習場，因為短、全手寫、`--robot --quick` 可以不開視窗跑完。(1) 給數字取名字：學習 1 秒（`SFT_WM_nochange_EN.py:128-132`）、凝視點 0.3 秒（`:126`、`:141`）、讓 `PROBES_PER_SET`（`:45`）真的被用到（`:414`、`:459`）；(2) for 迴圈：`study`（`:124-132`）；(3) 抽成函式：按鍵變對錯寫了兩次（`:293`、`:433`）；(4) 物件：真人與機器人兩組同名函式（`:70`、`:176`）改成兩個類別，動手前先讀 `mouse_measures.py:231` 的 `HoldTracker`。GRT 的「作答之後」（`GRTv3_ada_EN.py:2434-2623`）放在後面；線上頁面、`AGRT.py`、Builder 產生的段落先不動。
- **要小心的**：線上產生器按名字讀實驗室程式（`online/make_sft_calib_stimuli.py:118-119`），改名會讓線上版建不起來，`tests/test_sft_calib_online.py` 會抓到；機器人的亂數沒有固定種子（`SFT_WM_nochange_EN.py:66`），不能用「前後輸出一模一樣」驗證；這裡不能在 PsychoPy 底下跑，畫面與時間要在實驗機上確認。
- **沒有驗證的**：分數是照文字描述的讀者判斷的，不是真的使用者測出來的；八份報告的扣分理由沒有逐條核對，只用腳本對過 1549 個行號都在檔案範圍內。

## 50. 練習場 `practice/`：在複本上一次改一題，用評分表的七項當搜尋分類（2026-12-25）

- **決定**（研究者）：做一個平台，把評分的標準當成搜尋的分類，讓研究者每次自己修改程式來練習；不要一次全部改，一次改一點。（第 49 條留下的問題「誰來改」到這裡有了答案：研究者自己改，工具負責出題與檢查。）
- **做了什麼**：`practice/practice.py`（只用標準函式庫的指令列工具）、`practice/exercises.json`（27 題，全部在 `SFT_WM_nochange_EN.py`，出自 `review/readability_2026-12-25/report_01_lab_SFT.md` 的扣分點）、`practice/index.html`（同一份清單的網頁，可用七個評分項目、技巧、難度、狀態篩選）。題目分四級：熱身、小改、拆開重組、物件。
- **我定的、研究者沒有指定的**：(1) 練習改的是 `practice/work/` 裡的**複本**，不是實驗真正用的檔案。理由：正在收資料；線上產生器按名字讀實驗室程式（`online/make_sft_calib_stimuli.py:118-119`）；改壞了不能影響實驗。(2) 每次檢查先過四項保護：語法、全大寫設定的值、原本的長字串（受試者看到的字）、產生器要讀的名字。(3) 先只出 SFT 的題。(4) 參考解答放在 `practice/_reference/solutions.py`，只給測試用。
- **在哪**：`practice/README.md`（用法）；檢查的種類在 `practice/practice.py` 的 `chk_*` 函式；保護在 `guards`。
- **驗證過的**：`tests/test_practice.py` 9 個測試通過：題庫格式；沒動過的檔案 0 題完成；26 題各有參考改法，依序套用後該題通過、保護不響、不弄壞前面的題；保護會抓到改設定值、刪掉產生器要讀的名字、改受試者的字、語法錯誤；指令列不會寫實驗的檔案。全部套用後的版本用 `--robot --quick` 跑完整場（結束碼 0）。網頁在無頭瀏覽器裡 820 與 400 像素寬各開一次，沒有錯誤、沒有橫向捲動。
- **沒有驗證的**：還沒有人實際做過，提示夠不夠、難度分級準不準、每題的分鐘數都是估的；任何一版在 PsychoPy 底下的行為；做完之後 100 分的評分會變多少（要重新請人評）。

## 51. GRT 的位置問題：研究者提的「只提示位置」做法與「約 1000 題」；目前只有圖，程式沒有改（2026-12-29）

- **背景**：沒有提示的版本（第 46 條）答案是位置，所以錯誤可能來自顏色、聲音或位置，單看一個錯誤分不出來。
- **研究者說的**：(1) 維持原本的設計，不另外設計新作業；從排列組合或位置的擺法處理。(2) 新的做法：提示一個位置（不顯示內容），四個選項重排到不同位置，顯示約 300 毫秒；之後若要寫程式，先做線上版。(3) 分析用 GRT 架構。(4) 題數要到約 1000 題。
- **做了什麼**：三張討論用的圖與各自的畫圖程式，都在 `review/paper/figures/`：`fig20_grt_nocue_procedure.png`（沒有提示版現在的流程，數字讀自 `GRTv3_nocue_EN.py`）、`fig21_grt_location_cue_proposal.png`（研究者提的做法；沒決定的地方標問號）、`fig22_grt_location_in_decision.png`（GRT 模型裡位置可以放在哪裡：同一組知覺分佈、各位置條件各自的決策界線）。後來再加 `fig23_grt_target_precue_proposal.png`：研究者提的另一個做法，學習之前先呈現目標（內容，不是位置），最後從位置打亂的四個選項裡找出目標；位置既不是提示也不是答案，但作答只需要一開始那個項目。再加 `fig24_grt_target_first_place_answer.png`：研究者選的讀法，先呈現目標，學習四個項目，最後在學習的位置出現四個空框（不打亂），回答目標出現過的角落；等於沒有提示版把探測搬到學習之前，受試者要逐一比對四個項目、只記一個位置。
- **向研究者提過、還沒採用的**：主實驗把「目標項目 × 學習角落 × 其他三個項目的排法」排成 96 種各若干題；有選項重排的版本另外把「正確選項和學習位置的關係」四種排平均。兩者都只是建議。
- **驗證過的**：fig20 的時間、大小、題數由程式讀出；fig22 裡分佈的距離由校準目標算出（每維 0.894），其餘是示意值，圖上有註明。
- **沒有驗證的**：位置的影響實際多大沒有資料；fig21 的做法沒有程式；GRT 模型加位置條件或加「答成別的項目」參數都還沒寫，也沒試過配不配得起來。

## 52. SFT 的兩份說明文件（比照 GRT 的 retro-cue 那兩份）與圖；程式沒有改（2026-12-31）

- **研究者要的**：(1) SFT 作業畫成和 retro-cue 圖同樣的樣式（學習階段、測驗階段各一張）；(2) 圖改成 PDF、字體 Times New Roman；(3) 比照 GRT 那兩份文件替 SFT 寫一份，要 `.tex`。
- **做了什麼**：
  - `review/paper/figures/sft_fig_a_study_phase.pdf`、`sft_fig_b_test_phase.pdf`（`make_fig25_sft_task_phases.py`）；fig20-fig24 也另存 PDF。
  - `review/paper/sft_task_design/sft_task_design.tex`（SFT 的邏輯與 Houpt 等人 2014 的原文引句、流程、三種探測、SIC / MIC、選擇性影響的檢查、還沒決定的）與 `sft_double_change_trials.tex`（顏色與聲音都換的四格：各格的意思、怎麼比、各種結果代表什麼），各附排好的 PDF；四張新圖由同一資料夾的 `make_figures.py` 畫。
- **數字的來源**（讀自程式）：時間 `SFT_WM_nochange_EN.py:126-132`、`:141`、`:148`；作答時限 `:47`；噪音 `:51`；6 × 14 組與 2 組練習 `:43-46`；16 個探測 `:414`；四格的定義 `:401-405`。每個數字在 `.tex` 裡都有一行註解寫出處。寫的是**實驗室版**（線上主作業現在只有 1 + 4 組）。
- **驗證過的**：引句逐句和 `review/papers/Houpt_etal_2014_SFT_tutorial.pdf` 的文字比對相同，頁碼由該檔的頁序算出（第一頁 = 307）；兩份 `.tex` 在這裡用 pdflatex 排過，沒有超出版面的行；引用的程式行逐行印出來看過。
- **示意、不是資料的**：`fig_logic` 的 SIC 曲線是用指數分佈的通道算出來的形狀；`fig_sic_example` 的反應時間是編的（圖上與圖說都寫明），它呈現的是「同時檢查、找到一個就答」的樣子，不代表預期結果。
- **推論、程式裡沒有寫的**：「答 N 只要找到一個改變就夠，所以作業允許但不強迫在第一個改變就停」是從作答規則推出來的。
- **用詞（研究者指定，同一天）**：H / L 寫成 high salience / low salience，不寫 large / small change。兩份 `.tex`、`make_figures.py` 的兩張圖、測驗階段那張圖的表格與註腳都已改。
- **沒有驗證的**：這台機器沒有 Times New Roman 字型檔：PDF 圖用的是 PDF 內建的 Times（沒有嵌入），PNG 用的是字寬相同的 Liberation Serif；文件本文用 `mathptmx`（Times）。圖裡的顏色、畫面底色（實際是黑底）都是示意。

## 53. SFT 的五個決定：負荷 2 色 2 音、限英語母語、線上組數照實驗室、擬合超出範圍用最接近的值、顏色用 ΔE76（2026-12-31）

- **研究者說的**（逐項回答 `sft_task_design.tex` 第 5 節列的五項）：(1) 記憶負荷維持兩色兩音；(2) 受試者限母語；(3) 線上的組數「照你說的」；(4) 校準的結果不好就用最接近的；(5) 還是用 ΔE76。
- **各項對程式的意思**：
  1. 兩色兩音：就是現在的做法（`SFT_WM_nochange_EN.py:238-239`），不改。
  2. 限英語母語者：線上頁面開頭本來就有英語母語的是非題（`online/sft_main/README.md:26`），Prolific 的篩選條件本來就建議 First language = English（`online/PROLIFIC.md:45`）。實驗室的程式不問母語，靠招募時篩。不改程式。
  3. 線上組數：**我的理解**是「和實驗室一樣，2 組練習 + 6 × 14 = 84 組」（`SFT_WM_nochange_EN.py:43-46`），因為 1 + 4 組不夠算 SIC / MIC。研究者的原話沒有說數字，等確認。**程式還沒改**：照做要先定聲音怎麼載（約 380 MB）、一場多長、要不要分次（第 42 條）。
  4. 用最接近的值：就是現在的做法。擬合出來的 L / H 超出層級範圍時夾到範圍內最近的值，並記下警告（`adaptive_vawm_EN.py:374-377`；順序見 `:349-354`）。不改。
  5. ΔE76：就是現在的做法（`adaptive_vawm_EN.py:164`），不改。
- **改了什麼**：`review/paper/sft_task_design/sft_task_design.tex` 第 5 節改成「Design choices」列這五項，「Not decided yet」只剩線上 84 組怎麼送；`online/PROLIFIC.md` 篩選條件那一列註明已定。
- **沒有改的**：任何實驗程式、線上頁面、刺激。
- **沒有驗證的**：第 3 項的理解。

## 54. retro-cue 版的 GRT 與 SFT：研究者已定的幾點、提示聲音的比較；程式還沒寫（2026-12-31）

- **研究者說的**（用選項問到的）：
  - **GRT**：對象是 retro-cue 的新設計（之前只有文件與圖，repo 裡沒有程式）。作答時不顯示四個選項，只留四個空框，用滑鼠；答案是「探測的那個項目在學習時出現的位置」。實驗室版與線上版都要。
  - **SFT**：探測出現前也加提示；提示的形式和 GRT 一樣；有效、無效、沒有提示三種題都要；保留現有程式，另存新程式，實驗室版與線上版都要。
  - **提示的聲音**：不要用大小聲（兩個 SNR）；問能不能用不同波形的噪音，要我比較兩者。哪兩種波形**還沒定**。
- **比較**（`review/paper/figures/fig26_cue_noise_kinds.png` / `.pdf`，`make_fig26_cue_noise_kinds.py`；用 `snr_audio` 與實際的 /bi/ 算，沒有人聽過）：
  - 這個 /bi/ 長 0.209 秒，能量 91.5% 在 500 Hz 以下、7.9% 在 2-4 kHz。
  - 同樣整體 0 dB：語音形噪音（現在用的）各頻段的 SNR 都在 0 附近（-0.6 到 +1.2 dB）；同頻譜但音量每秒起伏 16 次的版本也是（-1.3 到 +0.5 dB）；白噪音在 0-0.5 kHz 是 +15.9 dB、在 1-2 kHz 是 -17.8 dB；低通 / 高通噪音各有幾個頻段完全沒被遮。
  - 大小聲的做法：以 +6 / -6 dB 為例，單獨播噪音時兩者只差 3.5 dB（輸出位準固定之後）；實際差多少跟著每個人的校準走。
- **推論、沒有量的**：白噪音與語音形噪音在同一個 SNR 下難度不同（頻段差到 16-18 dB），所以噪音種類會和聲音維度混在一起，除非兩種各自校準；起伏的噪音頻譜相同，但低谷可能讓語音比較容易聽到（沒有量）；3.5 dB 的音量差能不能不靠對照就認出來，沒有量。
- **做了什麼**：只有上面那張圖。**沒有寫任何 retro-cue 的程式**，等提示的聲音定下來。
- **還沒決定、寫程式前要定的**：見「還沒決定的」。

## 55. retro-cue 版的 GRT 與 SFT 寫好了：實驗室與線上各一支；提示的聲音用「同頻譜的平穩與起伏」（2026-12-31）

- **研究者定的**（接第 54 條）：提示的聲音用**同頻譜的平穩與起伏**（不用大小聲）。其餘照第 54 條：GRT 作答只留四個空框、答學習時的位置、用滑鼠；
  SFT 在每個探測前加同樣形式的提示，有效、無效、沒有提示三種都有；兩個都另存新程式，實驗室與線上都做。
- **做了什麼**（四支新程式，原有的程式沒有改流程）：
  - **噪音種類**：`snr_audio.py:67` `NOISE_KINDS = ("steady", "pulsing")`。起伏 = 同一段噪音乘上每秒 16 次的正弦起伏（`:68-69`、`:260`），
    SNR 的算法兩種相同；`noise_alone`（`:263`）做只有噪音的提示聲。`sft_noise.py:125`、`snr_runtime.py:161`（`make_cue`）轉用。
    沒有指定種類時是平穩的，輸出和以前逐位元相同。
  - **實驗室 GRT**：`GRTv3_retrocue_EN.py`（由 `GRTv3_nocue_EN.py` 改寫，之後分開維護）。每題四個項目各有形狀（方 / 圓）與噪音種類，
    四種組合每題重新分配（`:1316-1318`）。遮蔽後按住起始圈 → 提示時段 1 秒（`:470`；灰色形狀＋只有噪音；沒有提示的題放凝視十字）→ 作答畫面
    （探測在中央＋四個空框，`:2083`）。三種題 2 : 1 : 1（`:469`）；主實驗每格（項目 × 學習順序）有效 18、無效 9、沒有提示 9（`:489`），
    共 576 題、4 個區段，每個區段每格 9 題、有效 72 / 無效 36 / 沒有提示 36。無效題每格差顏色、差聲音、都差各 3 題。
    練習 15 題（7 / 4 / 4）。校準與滑鼠練習沒有提示、探測用中性的樣子（`:484`），但提示時段的 1 秒照樣有。
  - **實驗室 SFT**：`SFT_WM_retrocue_EN.py`（由 `SFT_WM_nochange_EN.py` 改寫）。每組兩對各抽一個形狀與一個噪音種類，兩個抽法獨立（`:299-303`）；
    顏色用那一對的形狀畫，音節混那一對的噪音。每個探測前有提示時段 1 秒（`:77`、`:201-208`）。提示的種類在每一種探測條件裡各自發牌
    （`:309-317`），所以每個條件都剛好 2 : 1 : 1：同 336 題 = 168 / 84 / 84；單一改變每種 168 題 = 84 / 42 / 42；兩者都變每格 84 題 = 42 / 21 / 21。
    校準不變、沒有提示。
  - **線上 GRT**：`online/grt_retrocue/`（`online/make_grt_retrocue_stimuli.py`，掛在共用建置程式的 `EXTRA_SOUNDS`，
    `online/make_grt_calib_stimuli.py:108`、`:463`）。和另外兩個線上 GRT 不同，校準之後**接著做練習與主實驗**。細節在 `online/grt_retrocue/README.md`。
    驅動程式與轉檔程式加了這個專案（`online/grt_calib_browser_test.js:74`、`online/pavlovia_to_grt_calib_csv.py:50`、`:316`）。
  - **線上 SFT**：`online/sft_retrocue/`（`online/make_sft_retrocue_stimuli.py`、`online/pavlovia_to_sft_retrocue_csv.py`）。校準和 `sft_main` 逐檔相同；
    主作業照 `sft_main` 現在的長度（1 組練習 + 4 組），加上提示。
    題目表對每個人都一樣（哪一對配什麼形狀與噪音、每個探測是哪一種提示都寫在 `conditions.json`）；現在抽到的 4 組裡第一對的音節都是平穩噪音、
    顏色有 3 組是方塊，沒有刻意平衡。一個指令建好全部（`pack_stimuli.py sft_retrocue` 會拒絕）；上傳清單登記在 `online/check_pavlovia_deploy.py:33`。
    說明在 `online/sft_retrocue/README.md`。
  - **介紹文件**（研究者要的）：`review/paper/retrocue_programs/retrocue_programs.tex` / `.pdf`（英文，4 頁，三張圖）。第一版 6 頁；研究者看過後要求從「The cue.」開始，刪掉「提示的兩個特徵」「線上版」「測過什麼」三節。
- **為什麼提示時段在校準題也有**：【推】這樣學習到作答之間的時間在整場都一樣，校準量到的水準才是主實驗那個保留時間下的水準。這是預設，研究者沒有定。
- **驗證過的**（都在開發容器，沒有人做過）：
  - 兩支實驗室程式 `py_compile` 通過；**沒有在 PsychoPy 跑過**。題目表與提示規則用替身跑：`tests/test_grt_retrocue_lab.py` 11 項、`tests/test_sft_retrocue_lab.py` 15 項（模擬一整場，每個條件的三種提示題數如上）。
  - 線上 GRT：`tests/test_grt_retrocue_plan.py` 10 項（題目表 = 實驗室程式現在的值；起伏與提示的聲音檔用記錄的種子重做後和實驗室的混音程式一致；
    提示的兩種噪音音量相差不到 5%、16 Hz 的起伏只有起伏的那種有）；`tests/test_grt_retrocue_browser.py` 6 項（無頭 Chromium 的縮短場：
    頁面排出的整份題目表每個區段每格 9 題、72 / 36 / 36；提示時段的長度和設定差不到一格畫面；計分；提示時段放開按鍵會記錄；頁面的 Psi 和 `AGRT.py` 重播一致）。
  - 線上 SFT：`tests/test_sft_retrocue_online.py` 12 項（題目表、校準的檔案和 `sft_main` 逐位元相同、轉檔）；`tests/test_sft_retrocue_browser.py` 6 項
    （無頭 Chromium 的縮短場，7 分 31 秒：每個探測前畫面上是灰色形狀或凝視十字、探測與學習的形狀、資料欄位、每題上傳）。
  - 線上 SFT 完整長度的一場（原有的驅動程式 `--dir=sft_retrocue`、模擬受試者、`order_seed=11`）：284 個探測、26.0 分鐘、頁面沒有錯誤；
    主作業 80 個探測（含練習組）有效 40 / 無效 20 / 沒有提示 20，提示時段實際長度 1000–1001 毫秒（我重看了輸出檔）；可以轉檔、兩段擬合的水準在範圍內
    （這兩項是建置時的回報，我沒有重跑）。
  - 另外兩個線上 GRT 沒有被影響：重建後題目表只有 `built_from` 的檢查碼變了（`snr_audio.py`、`snr_runtime.py` 改過）；
    `tests/test_grt_calib_browser.py`、`tests/test_grt_nocue_browser.py` 連同新的一共 26 項通過（6 分 37 秒）。
  - 不開瀏覽器的整套測試：229 項通過、1 項略過。第一次跑有 15 項失敗（`tests/test_adaptive_vawm.py`、`tests/test_sft_fit_wasm.py`），
    原因是測試環境重建後裝到 arviz 1.4，PyMC 5.26 匯入就失敗，又少了 numba；改裝 `arviz<1` 與 numba 後這兩個檔 27 項通過。和這次的程式無關
    （把這次的修改暫時收起來，同一項一樣失敗）。安裝指令已寫進 `CLAUDE.md`。
- **沒有驗證的**：
  - 起伏的噪音聽起來和平穩的分不分得出來、起伏會不會讓音節比較容易聽到：**沒有人聽過、沒有量**。
  - 完整長度的一場線上 GRT（約 110 分鐘）沒有模擬過；兩個新專案都沒有放上 Pavlovia；Prolific 完成碼是空的。
  - 線上 SFT retro-cue 的離線 PyMC 擬合沒有跑：`online/fit_sft_calib.py:85` 讀的是 `<代號>_simple_calib_trials.csv`，這個專案的轉檔寫的是
    `<代號>_retrocue_calib_trials.csv`，還接不上。`make_run_bundle.py` 的檔案清單沒有加 `SFT_WM_retrocue_EN.py`（沒有被要求更新 `VAWM_run`）。
  - `program_map/` 還沒有這四支新程式的細部說明（舊文件引用被改過的共用檔的行號已經對齊過一次）。
- **最需要研究者看的一點**：GRT 的答案是位置，提示用形狀＋噪音指一個項目。記得「哪個形狀＋噪音在哪個角落」的人，**有效提示的題不用看探測的顏色和聲音就能答**。
  探測照學習時的樣子畫（`PROBE_FORM = 'as_studied'`，研究者的圖是這樣畫的）時，三種題都可以只靠探測的形狀＋噪音作答。
  改成 `'neutral'`（菱形、平穩噪音）只擋得掉後者。SFT 的答案是 Y / N（顏色與音節有沒有變），提示不會直接給出答案。

## 還沒決定的
- ~~反解負根與 clip 規則~~ → 第 25 條定案（中位數、50% 點、L ≥ H 時推 H）。
- ~~記憶負荷（2 色 + 2 音時聲音在猜測率；要不要只記聲音、縮短保留時間或降項目數）~~ → 第 53 條：維持 2 色 + 2 音。
- ~~受試者的母語（正式受試者是否限定英語母語者）~~ → 第 53 條：限英語母語者。
- adaptiveSFT 決定 A（DDM 的 `a` 是邊界距離還是分離）：只影響 DDM 模擬與 power scan 的數字，不影響實驗程式。
- 聲音 lnrm 的層級貼到 foil 後 u 是散的（測試裡 29 個不同值），擬合沒問題，但「層級」這個概念在聲音軸上是近似。

線上版（2026-12-17 起；每一項目前都照「實驗室原本的做法」或原本的數字在跑，等研究者決定）：
- ~~`sft_main` 主作業的組數（現在 1 組練習 + 4 組；實驗室 2 + 84 組）~~ → 第 53 條：和實驗室一樣，2 + 84 組（**我對「照你說的」的理解，等研究者確認**）。程式還沒改。
- **線上主作業改成 2 + 84 組要先定的**（第 42、53 條）：聲音約 380 MB，要改成邊做邊載；主作業約一小時再加校準約 25 分鐘，要不要分成兩次、中間休息怎麼排；Prolific 的時間與報酬跟著變。
- ~~擬合結果不好時怎麼辦（有警告、超出範圍）~~ → 第 53 條：用最接近的值，也就是現在的做法（夾到層級範圍內最近的值），不改程式。
- **擬合的取樣數要不要加**：頁面算的顏色 H 在同一批資料上有約 ±0.3 ΔE 的隨機變動（L 沒有）。加倍取樣可以縮小，但會和實驗室的 `FIT_KW` 不同（第 43 條）。
- ~~SFT 的干擾色要不要改用 ΔE00 選~~ → 第 53 條：維持 ΔE76。
- ~~線上 SFT 的指導語要不要也改成「又快又準」~~ → 第 45 條已改。
- ~~SFT 校準的說明頁要不要也提速度~~ → 第 45 條已加。
- **GRT no_cue（第 46 條）等研究者決定的**：主實驗題數（現在 16 格 × 36 = 576）；要不要設新的起動時限（現在關掉）；線上作答時限（現在 3 秒，含探測聲音的時間）；探測方塊留多久（現在留到作答）；很快作答時探測的聲音要不要停（實驗室停、線上不停，第 47 條）；遮蔽要不要留（現在留）；說明文字（我寫的草稿）；要不要建 Pavlovia 專案 `grt_nocue`、要不要放進 VAWM_run。
- **Prolific 上中途被篩掉的人**：現在請他退回這次參加、不付款。可以改用 Prolific 的篩掉（screen-out）付一小筆（第 43 條）。
- ~~程式練習怎麼進行（第 49 條）~~ → 第 50 條：研究者自己改，工具出題與檢查。
- **GRT 位置問題（第 51 條）還沒決定的**：採用哪一種做法（沒有提示版照舊、只提示位置、或其他）；只提示位置的做法裡：提示顯示多久、選項消失後畫面留什麼、怎麼作答、有沒有時限、要不要起始圈、選項放哪裡；題數的確切數字（約 1000；960 與 1152 可以被各種排法整除）與要不要分次做；排列要不要改成平均分配。
- **練習場（第 50 條）還沒決定的**：練好的改法要不要、什麼時候搬進實驗真正用的程式（要先在實驗機上跑過；收資料期間不換）；要不要替 GRT 與線上頁面出題；做完一批後要不要重新評分。
- **寫結構說明時看到、沒有動的八點（第 48 條）**：要不要處理、哪幾點處理，等研究者決定（逐項的待辦在 `TODO.md`）；第 1 點（`originPath` 裡的帳號名稱在公開包的檔案裡）和隱私有關。
- **retro-cue 版（第 54、55 條）還沒決定的**（程式都照預設值寫好了）：~~提示的聲音用哪兩種~~ → 第 55 條：同頻譜的平穩與起伏。**(1) 探測的樣子**：照學習時的樣子（現在）還是中性；以及 GRT 有效提示的題可以只靠提示作答這件事要不要處理（第 55 條最後一點）。(2) 三種題的比例（現在 2 : 1 : 1）與每格題數（GRT 每格 18 / 9 / 9、共 576；SFT 兩者都變每格 42 / 21 / 21）。(3) 提示顯示多久（現在 1 秒、之後沒有空檔）；沒有提示的題那段時間放什麼（現在凝視十字）；校準題要不要也有那 1 秒（現在有）。(4) 校準不放提示（現在這樣；GRT 校準的探測用中性的樣子）。(5) 圓形與菱形的大小、提示的灰色；講提示的說明文字（我寫的草稿）。(6) GRT 的聲音刺激照現有的一個 /bi/（研究者的文件寫「子音對每題換」，程式做不到，沒有改）。(7) 線上 GRT retro-cue 一場做完校準、練習和 4 個主實驗區段，約 110 分鐘：要不要減少區段或分兩次；主實驗也用 3 秒作答時限。(8) 線上 SFT retro-cue 照 `sft_main` 現在的 1 + 4 組；改成 2 + 84 組時一起改。(9) 要不要建 Pavlovia 專案 `grt_retrocue`、`sft_retrocue`。(10) 線上 SFT retro-cue 每個人看到同一份分配（哪一對配什麼形狀與噪音），現在 4 組裡第一對都是平穩噪音：要不要改成平衡、或每個人各抽一次。
- **等研究者提供或確認的**（不是設計決定，但卡著收資料）：三個 Prolific 研究的完成碼；Pavlovia 上 `sft_main` 的狀態；用 RUNNING 跑一場 `?maxtrials=2`，看同名重複上傳在伺服器上是一個檔還是很多個、一場扣幾個額度（第 40、43 條，`online/PROLIFIC.md`）。

## 三年後要改東西，從哪裡下手
| 想改 | 先跑 | 再改 |
|---|---|---|
| 目標值、層級、試次數 | `pytest tests/test_adaptive_vawm.py -k lnrm` | `adaptive_vawm_EN.py` 的 `LEVELS_*` / `H_TARG_DEFAULT`；試次結構在 `SFT_WM_nochange_EN.py` 檔頭 |
| 一試長什麼樣 | `-k psi_colour`、`-k psi_audio` | `make_colour_trial` / `make_audio_trial` |
| block csv 的欄位 | `-k write_blocks` | `write_blocks`、`CSV_COLUMNS` |
| 分析（SIC / MIC） | `-k dfp_analysis` | `vawm_to_dfp_rows`、`adaptiveSFT/adaptivesft/sic.py` |
| 擬合模型本身 | `adaptiveSFT: pytest tests/test_models.py tests/test_lnrm_vs_stan.py` | `adaptiveSFT/adaptivesft/models_v2.py`（實驗用 v2；`models.py` 是 v1，只給模擬） |

表的讀法：「先跑」那一欄是改之前要先確認會過的測試（改完再跑一次，過了才算改好）；「再改」是要動的地方。

## 所以你要做什麼
1. 不要動的：第 2、3、4 條綁在一起（模型曲線 ↔ 目標值）。改一個就要改另一個。
2. 想改任何數字：先讀對應那一條的「為什麼」，再照最後那張表先跑測試、再改、再跑測試。
3. 改了遮蔽（第 13 條）或作業形式（第 10 條）之後，之前校過的受試者要重校。
4. 行號對不上時，用 grep 搜「在哪」裡的名字（例如 `grep -n alpha2_rule adaptive_vawm_EN.py`），不要猜。
5. 「還沒決定的」如果有一天要定案，接著第 43 條往下加，格式照舊。
6. 改檔案結構、搬檔案、加常數之前先讀 `ARCHITECTURE.md`。
