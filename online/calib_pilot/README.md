# 線上「聲音校準前測」試作（jsPsych 7，Pavlovia）

子音同 / 異判斷，**現行版本（第 3 版）：0 dB 與 −3 dB 兩個 SNR 的題目隨機排在一起**，216 題不同 + 108 題相同，題目依「頻譜圖上的差別」鋪開。
目的：看一位受試者做一場，能不能定出他自己的 L（曲線中點附近）與 H（到頂點），以及哪個 SNR 讓兩者都有材料。
這是提案的試作（`review/evaluation_2026-11-24_current_vs_proposed_sound_scale.md` §7 第 1 步），不是實驗的一部分；實驗主程式沒有因它改動。

## 版本

| | 第 1 版 | 第 2 版 | 第 3 版（這個資料夾現在的內容） |
|---|---|---|---|
| SNR | +6 dB | +3 dB | **0 dB 與 −3 dB，同一場、隨機交錯** |
| 每個 SNR 的題數 | 216 不同 + 108 相同 | 同左 | 108 不同 + 54 相同 |
| 分格 | 0.5–8.5 dB，每 1 dB 一格，8 格 × 27 題 | 同左 | 0–3 dB 每 0.5 dB、3–6 dB 每 1 dB，9 格 × 每個 SNR 12 題 |
| 產生日期（`conditions.json` 的 `built`） | 2026-11-25 | 2026-11-26 | 2026-12-02 |
| 在 Pavlovia 上 | 11-25 到 11-26 | 11-26 到 12-02 | 12-02 起 |
| 做過的人 | CAL01（對他偏簡單，八格裡六格在天花板） | CAL02（量到了曲線中點，但只有最低兩格在上升段） | 還沒有人 |
| 重新產生 | `--snr 6 --out <別的資料夾>` | `--snr 3 --out <別的資料夾>` | `python online/make_calib_pilot_stimuli.py`（預設） |
| 資料檔怎麼分辨 | 每題 `snr_db` = 6 | 每題 `snr_db` = 3 | 每題 `snr_db` = 0 或 −3 |

- 第 1、2 版用現在的產生器重建，`conditions.json` 和當時的逐位元相同（12-02 驗證）。兩版之間只差 SNR。
- 第 3 版為什麼交錯、為什麼換分格：`DECISIONS.md` 第 30 條；產生器檔頭也有（`online/make_calib_pilot_stimuli.py:16-27`）。
- 頁面程式這一版有改：`snr_db` 改成寫在每一題的資料裡（`experiment.js:104`、`:163`），所以**換到 Pavlovia 上的是 9 個檔**：
  `index.html`、`experiment.js`、`conditions.json`、`bundles/stim_p1.json`–`stim_p6.json`。`bundles/stim_hp.json`（耳機檢查）和 `js/` 沒有變。
  新的 `experiment.js` 讀舊版的 `conditions.json` 也可以（沒有每題的 `snr_db` 時用整場的值）。
- 噪音種子只跟題號有關（`:217`），三版同一題號的種子相同。
- 轉檔程式三版都能讀；第 3 版會寫出兩組檔：`…_dprime_snr0.csv/.json` 和 `…_dprime_snr-3.csv/.json`。

## 與 `online/snr_pilot/` 的差別

| | `snr_pilot/`（WEB01 用的，保持原樣） | `calib_pilot/`（這裡） |
|---|---|---|
| SNR | 0 / +6 / +12 dB 三段，各 108 題 | 第 1、2 版一個，第 3 版兩個交錯（見上表），都是 324 題（`online/make_calib_pilot_stimuli.py:66-70`） |
| 題目的軸 | d′ 表的六個層級 | 頻譜圖差別，分格見上表（`:71`） |
| 題目的單位 | 子音對，說話者隨機 | 子音對 × 說話者；x 用該說話者兩個音檔的值 |
| 只差清濁的對子 | 碰巧抽到（WEB01 只有 f–v 3 題） | 7 對全放，每對 6 題（`:82`、`:151-160`） |
| 說話者 | 12 個編號隨機 | 三組聲音之間平衡，組別記進資料（`:79`） |
| 題目順序 | 三段各自洗牌，種子沒記 | 整場洗一次，`order_seed` 記進資料，可重建（`experiment.js:21`、`:48`） |
| 開頭 | 只有網址帶的受試者編號 | 不問任何問題。編號來自網址；沒帶或是 `test` 這類佔位字，就用當下的日期時間產生一個（`experiment.js:60`）。母語等背景由研究者另外記錄 |
| 噪音種子 | 數字（被瀏覽器四捨五入過） | 字串（`make_calib_pilot_stimuli.py:217`、`experiment.js:164`） |

試次的時間結構、按鍵（Y 相同 / N 不同）、回饋、耳機檢查都沿用。

## 題目組成（第 3 版；程式產生的實際結果，`design.csv`、`design.png`）

「不同」216 題（每個 SNR 108 題）。x = 該說話者兩個音檔在**那一題的 SNR** 下的頻譜圖差別（算法同 `analyze/acoustic_scale_compute.py` 的 `ex_T??` 欄；
0 dB 的表在 `analyze/out/acoustic_scale_pairs.csv`，−3 dB 的在 `acoustic_scale_pairs_snr-3.csv`），範圍 0.00–5.86 dB，97 個不同的子音對。

**0 dB**

| x (dB) | 題數 | 其中清濁對 | 不同的對 | 塞–塞 | 塞–擦 | 塞–鼻 | 擦–擦 | 擦–鼻 | 鼻–鼻 | G1 / G2 / G3 | 最常出現的子音 | 含 ʃ 的比例 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0–0.5 | 12 | 0 | 5 | 4 | 6 | 0 | 2 | 0 | 0 | 9 / 3 / 0 | b 8、v 6、ð 4 | 0 |
| 0.5–1.0 | 12 | 5 | 11 | 3 | 3 | 2 | 2 | 2 | 0 | 5 / 4 / 3 | v 4、b 3、k 3 | 0 |
| 1.0–1.5 | 12 | 5 | 10 | 3 | 2 | 2 | 2 | 2 | 1 | 4 / 4 / 4 | m 5、f 4、p 3 | 0 |
| 1.5–2.0 | 12 | 2 | 11 | 2 | 3 | 2 | 2 | 2 | 1 | 4 / 4 / 4 | ð 4、g 4、m 4 | 0 |
| 2.0–2.5 | 12 | 0 | 12 | 2 | 2 | 2 | 3 | 2 | 1 | 4 / 3 / 5 | n 4、f 3、d 2 | 0 |
| 2.5–3.0 | 12 | 3 | 12 | 2 | 3 | 2 | 3 | 2 | 0 | 4 / 4 / 4 | z 6、t 4、n 3 | .08 |
| 3.0–4.0 | 12 | 5 | 10 | 2 | 2 | 2 | 4 | 2 | 0 | 4 / 4 / 4 | t 5、ʒ 5、n 3 | .17 |
| 4.0–5.0 | 12 | 1 | 12 | 2 | 3 | 2 | 3 | 2 | 0 | 4 / 4 / 4 | t 5、ʒ 5、m 2 | .17 |
| 5.0–6.0 | 12 | 0 | 12 | 0 | 4 | 0 | 4 | 4 | 0 | 4 / 4 / 4 | s 7、ʃ 6、d 2 | .50 |

**−3 dB**

| x (dB) | 題數 | 其中清濁對 | 不同的對 | 塞–塞 | 塞–擦 | 塞–鼻 | 擦–擦 | 擦–鼻 | 鼻–鼻 | G1 / G2 / G3 | 最常出現的子音 | 含 ʃ 的比例 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0–0.5 | 12 | 1 | 12 | 3 | 3 | 3 | 1 | 2 | 0 | 6 / 5 / 1 | v 5、m 4、b 3 | 0 |
| 0.5–1.0 | 12 | 10 | 6 | 5 | 1 | 1 | 5 | 0 | 0 | 4 / 4 / 4 | f 4、b 3、g 3 | 0 |
| 1.0–1.5 | 12 | 1 | 12 | 2 | 3 | 2 | 2 | 2 | 1 | 4 / 4 / 4 | m 5、ð 3、θ 3 | 0 |
| 1.5–2.0 | 12 | 0 | 12 | 2 | 3 | 2 | 2 | 2 | 1 | 4 / 4 / 4 | n 5、b 2、d 2 | 0 |
| 2.0–2.5 | 12 | 4 | 11 | 2 | 3 | 2 | 3 | 2 | 0 | 4 / 4 / 4 | z 4、d 3、n 3 | .08 |
| 2.5–3.0 | 12 | 1 | 12 | 2 | 3 | 2 | 3 | 2 | 0 | 4 / 4 / 4 | t 6、ʒ 5、z 3 | .08 |
| 3.0–4.0 | 12 | 4 | 11 | 2 | 3 | 2 | 3 | 2 | 0 | 5 / 3 / 4 | s 5、t 4、ʒ 3 | .08 |
| 4.0–5.0 | 12 | 0 | 12 | 0 | 4 | 0 | 4 | 4 | 0 | 5 / 3 / 4 | ʃ 7、s 6、m 2 | .58 |
| 5.0–6.0 | 12 | 0 | 11 | 0 | 5 | 0 | 4 | 3 | 0 | 3 / 0 / 9 | ʃ 12、m 2、d 1 | 1.00 |

![題目組成](design.png)

- **鋪法**：每個 SNR 各自把 9 格補到一樣高（各 12 題）。清濁對先放進去，其餘用「補到一樣高」的方式填（`make_calib_pilot_stimuli.py:162-186`）。
- **清濁對**（每對 6 題 = 三組聲音 × 兩個 SNR，方向在兩個 SNR 之間對調，共 42 題）：g–k 0.20–1.47、f–v 0.66–1.31、b–p 0.72–1.02、ð–θ 0.89–1.66、ʃ–ʒ 2.09–3.70、s–z 2.18–3.96、d–t 2.39–4.50 dB（兩個 SNR 合起來的範圍）。
- **三組聲音**：G1 81 題、G2 65 題、G3 70 題。
- **做不到的地方**（材料的限制）：
  - 0 dB 最低一格（0–0.5 dB）只有 5 個不同的對子，以 b、v 為主，沒有 G3：在 0 dB，差別這麼小的音檔對全部只有 12 個左右。
  - −3 dB 最高一格（5–6 dB）12 題全部含 /ʃ/，沒有 G2；4–5 dB 那格 58% 含 /ʃ/。0 dB 最高一格 50% 含 /ʃ/。
  - 5 dB 以上沒有塞–塞的對，也沒有塞–鼻。中間幾格六種類別大致平均。
- 「相同」108 題：每個 SNR 54 題 = 16 個子音 × 三組聲音（48 題）+ 另外 6 題（`:189-197`）。兩個音節是同一個音檔配不同的噪音，SNR 相同。
- **順序**：瀏覽器把 324 題整場洗一次（`experiment.js:107`），兩個 SNR 不分段。三個示範種子下，四段（各 81 題）裡 0 dB 的題數是 35–44 題（期望 40.5）。

第 1 版（+6 dB）和第 2 版（+3 dB）的組成表在這個檔案的 git 歷史裡（提交 `b341bf6` 與 `796f2a8` 的版本）。

## 檔案

```
online/calib_pilot/                 上傳這個資料夾裡的 15 個檔（每個 < 5 MB）
   index.html、experiment.js        實驗本體
   conditions.json                  固定的 324 題：對子、說話者、組別、x、種子、檔名
   js/（5 個檔）                    jsPsych 與三個 plugin、css（與 snr_pilot 相同的檔）
   bundles/（7 個檔）               聲音：stim_hp.json（耳機檢查）、stim_p1..p6.json（各 54 題的兩個音節，約 4 MB）
   design.csv、design.png           題目組成（不用上傳）
   stim/                            產生 bundles 用的 666 個 wav（不用上傳；不進 git）
online/make_calib_pilot_stimuli.py  產生 stim/、conditions.json、design.*（固定的 PLAN_SEED，結果可重現）
online/pack_stimuli.py calib_pilot  stim/ → bundles/
online/pavlovia_to_perception_csv.py   資料檔 → data/<id>_sound_perception_dprime_snr<dB>.csv + .json（之後 `python push_data.py` 推到私有 repo）
online/calib_pilot_browser_test.js  用無頭瀏覽器把整場跑一遍的測試程式（不用上傳）
online/calib_pilot_failure_test.js  檔案壞掉時頁面會怎樣：六種損壞各跑一次（不用上傳）
online/check_pavlovia_deploy.py     上傳後的驗證：把 Pavlovia 上的 15 個檔和這個資料夾逐一比對
online/calib_pilot/MANIFEST.sha256  15 個檔的 SHA-256 與大小（不用上傳）；改過任何一個檔後用 --write-manifest 重寫
```

重新產生（結果應與 repo 裡的相同）：

```bash
python analyze/acoustic_scale_compute.py          # 產生 analyze/out/acoustic_scale_pairs.csv（約 25 秒）
python online/make_calib_pilot_stimuli.py
python online/pack_stimuli.py calib_pilot
```

## 放上 Pavlovia

**檔案一律「上傳」或用 git 推，不要用貼上文字的方式建立。** 2026-11-26 的事故就是這樣來的（見下一節）。

1. pavlovia.org → Dashboard → **Experiments** → New：選 *jsPsych*，取名。Pavlovia 會建一個 GitLab repo。
2. 把 15 個檔放上去，兩種做法擇一：
   - **用 git（建議，一次全部、不會截斷）**。在有這個 repo 的電腦上：
     ```bash
     git clone https://gitlab.pavlovia.org/<帳號>/<實驗名>.git pav     # 會問 Pavlovia 的帳號密碼
     cd pav
     cp ../Visual_AudioWM/online/calib_pilot/{index.html,experiment.js,conditions.json} .
     mkdir -p js bundles
     cp ../Visual_AudioWM/online/calib_pilot/js/* js/
     cp ../Visual_AudioWM/online/calib_pilot/bundles/stim_*.json bundles/
     git add . && git commit -m "calibration pilot" && git push
     ```
   - **用 GitLab 網頁**：在 gitlab.pavlovia.org 打開那個 repo，`+` → **Upload file**，選電腦上的檔案。
     要換掉已經存在的檔：點進那個檔 → **Replace** → 選檔案 → *Replace file*。
     根目錄 3 個（`index.html`、`experiment.js`、`conditions.json`）；`+` → *New directory* 建 `js` 放 5 個；建 `bundles` 放 7 個（`stim_hp.json`、`stim_p1.json` … `stim_p6.json`）。
     **不要用 `+` → New file 再把內容貼進去**，也不要在終端機的編輯器裡貼：`js/jspsych.js` 是一行九萬多字的檔，貼上會被截斷。
   - 路徑必須正好是 `js/...` 和 `bundles/...`。**不要建 `lib/`**：Pavlovia 保留這個名字，有它就會拒絕同步。
3. **驗證（每次上傳後都做）**：
   ```bash
   python online/check_pavlovia_deploy.py <帳號> <實驗名>
   ```
   它把 Pavlovia 上的 15 個檔逐一下載，和這個資料夾比大小與 SHA-256（`online/check_pavlovia_deploy.py:124-135`）。全部 `OK`、最後一行是 `15 of 15 files identical.` 才算好。
   不一致時會說是哪一種：被截斷（部署的是本機檔的前 N 位元組）、只有縮排不同（貼進會自動縮排的編輯器）、或內容不同（舊版）。
   手邊沒有 Python 時，下載回來的資料夾可以用 `sha256sum -c MANIFEST.sha256` 檢查。
4. 實驗狀態設成 **Piloting** 可以免費試跑；**Running** 才能正式收（要點數或授權）。
5. 給受試者的連結：`https://run.pavlovia.org/<帳號>/<實驗名>/`（**不帶任何參數**；2026-12-02 起不在連結裡放受試者編號）
   - 頁面不會問受試者任何問題，會自己產生 `P年月日_時分秒` 當編號（資料的 `id_source` 欄寫 `generated`）。
   - 編號在轉檔時才給：研究者從 Pavlovia 下載資料檔後，依完成時間對出是誰，用 `--id` 指定（例如 `--id CAL03`，見「轉檔與分析」）。CAL02 就是這樣處理的。
   - **母語等背景頁面不記錄**，請在發連結時自己記下「誰、什麼時候做、母語是什麼」，之後才對得上。兩個人如果在同一時段做，要靠他們回報的完成時間分辨。
   - 頁面仍然認得 `?participant=`（`experiment.js:23`），但不再使用。
   - 測試用（接在 `?` 後面）：`skipcheck=1` 跳過耳機檢查；`maxtrials=12` 只跑前 12 題；`order_seed=數字` 固定題目順序。
6. 資料：Dashboard → 該實驗 → Download results，每位受試者一個 CSV。

Pavlovia 的橋接程式沿用 `snr_pilot` 的寫法（`index.html` 載入 `https://lib.pavlovia.org/jspsych-7-pavlovia-2022.1.1.js`）；WEB01 那一場用它存到了資料。

## 2026-11-26 的事故：`js/jspsych.js` 在 Pavlovia 上只有前 20000 位元組

第一位受試者用連結打不開，回報 `js/jspsych.js` 不完整；他在本機把那個檔換成完整的 jsPsych 7.3.4 才跑完。

**量到的**（`python online/check_pavlovia_deploy.py`，2026-11-26，對當時的 repo 版）：

| 檔 | Pavlovia 上 | repo | 差在哪 |
|---|---|---|---|
| `js/jspsych.js` | 20000 位元組 | 98520 | 部署的是 repo 檔的前 20000 位元組，一個位元組都不差，然後就沒了 |
| `index.html` | 2276 | 1349 | 文字相同，每一行比上一行多縮排（共 30 行，最深 68 格） |
| `experiment.js` | 49030 | 11618 | 文字相同（就是沒有開頭表單的那一版），每一行比上一行多縮排（共 154 行，最深 826 格） |
| 其餘 12 個（`conditions.json`、css、三個 plugin、七個 bundle） | | | 逐位元相同 |

- 瀏覽器裡的直接原因：`js/jspsych.js` 讀到一半結束（`Unexpected end of input`），`jsPsychModule` 沒有定義，三個 plugin 跟著失敗，`initJsPsych is not defined`，畫面全黑、沒有任何訊息。
- `index.html` 和 `experiment.js` 的階梯狀縮排不影響執行：JavaScript 與 HTML 不看行首空白，去掉行首空白後和 repo 版逐行相同。受試者流程與資料欄位都跟 repo 版一樣（沒有開頭的四題、種子是字串、整場洗一次並記下 `order_seed`）。
- repo 裡的四個函式庫檔與 npm 上公布的套件逐位元相同（`jspsych@7.3.4`、三個 plugin 都是 `1.1.3`），所以 repo 這一側沒有壞。

**推論**（沒有上傳紀錄可查，Pavlovia 的 GitLab repo 要登入才讀得到）：這三個檔是用「貼上文字」建立的，其餘是上傳的檔案。
階梯狀縮排是把多行文字貼進會自動縮排的編輯器的典型結果；`jspsych.js` 整個檔幾乎只有一行，貼上時在剛好 20000 個字元的地方被切掉（某個剪貼簿、終端機或輸入框的長度上限）。

**之後做的**：

- 頁面會說哪裡壞了，不再全黑：函式庫沒載入（`experiment.js:29-38`）、`conditions.json` 或 bundle 抓不到或不完整（`:41-45`）、題目要用的聲音不在 bundle 裡（`:95-99`）。
- 函式庫有備援：四個函式庫檔照舊從 `js/` 載入；哪一個沒有成功定義出它的全域物件，就改從 npm 的 CDN（unpkg）抓**同一版**，而且瀏覽器只在雜湊值和 repo 那份相同時才接受（`index.html:10-17` 的 `integrity`）。上傳完整時不會連 CDN。備援只涵蓋函式庫；`conditions.json`、bundle、`experiment.js` 壞了沒有備援，只有訊息。
- `check_pavlovia_deploy.py` 與 `MANIFEST.sha256`（上面第 3 步）。

**備援的利弊**（要不要乾脆全部改從 CDN 載入，沒有決定，維持本機檔為主）：

| | 本機檔為主 + CDN 備援（現在） | 全部改 CDN |
|---|---|---|
| 上傳壞掉時 | 函式庫壞了仍然跑得起來 | 沒有函式庫可以傳壞 |
| 受試者連不到 CDN 時（公司或學校網路、很慢的連線） | 不受影響，除非本機檔也壞 | 跑不起來 |
| 版本 | 固定在 repo 的檔；CDN 那份用雜湊值鎖死 | 靠網址裡的版本號，加 `integrity` 才鎖得死 |
| 要上傳的檔 | 15 個 | 11 個 |
| 沒驗證到的 | 真的 CDN（開發環境連不到 unpkg，測試是把 CDN 的網址改由 repo 的同一份檔回應）；Pavlovia 有沒有擋外部腳本（它自己的橋接程式就是外部腳本，推測不擋） | 同左 |

## 轉檔與分析

```bash
cp <下載的檔>.csv data/                                                  # 原始檔也留一份在 data/（CAL01 的是 data/CAL01_calib_pilot_2026-11-26_04h10.csv）
python online/pavlovia_to_perception_csv.py data/<下載的檔>.csv --id <編號>   # 寫 data/<編號>_sound_perception_dprime_snr<dB>.csv 與 .json（第 3 版寫 snr0 和 snr-3 兩組）
python push_data.py                                                      # 每做完一位就推到私有 repo（DECISIONS 28）；原始檔和轉好的檔一起上去
python analyze/acoustic_scale_validate.py --participant <id> --snrs 6    # 三把尺的排序力；寫 analyze/out/acoustic_scale_trials_<id>.csv
python analyze/acoustic_scale_listener_curve.py --participant <id>       # 換算曲線：x50、x90、區間
python analyze/acoustic_scale_criteria.py --participants <id> --fit-points   # C1、C5（含實驗自己的校準擬合，需要 PyMC）
```

- 檔名沿用實驗室版的樣式，所以 `analyze/` 的程式直接讀得到；`axis` 欄寫 `acoustic`，`x` / `count` 欄放的是該對在 d′ 表上的值（給「現在的尺」那一欄的比較用），聲學差別在新增的 `x_acoustic` 欄。
- json 會保留 `order_seed`、耳機檢查結果（`pavlovia_to_perception_csv.py:102-108`）。母語等欄位頁面不再收集，json 裡會是空的。
- **同一個人做過 `snr_pilot` 的 +6 dB 再做這個，檔名會撞**。轉檔程式遇到「檔案已存在而內容不同」會停下來（`:44`），請用 `--id 新編號` 存成另一個編號（例如 `WEB01C`）。
- 資料檔若帶的是佔位字編號，轉檔會拒絕，要用 `--id` 指定（`:64`）。
- 單一 SNR 的場次，判準 C2（加 SNR 有沒有幫助）不適用，程式會印「不適用」（`analyze/acoustic_scale_criteria.py:45`）；`acoustic_scale_validate.py` 的迴歸不放 SNR（`:139`）。這三支程式對 WEB01、yyc1116 印出的結果改動前後逐字相同（json 的數值相同）。

## 驗證

**瀏覽器實跑**（`node online/calib_pilot_browser_test.js`；無頭 Chromium，本機靜態伺服器，沒有 Pavlovia）：

- 耳機檢查 6 題跑完並通過。（2026-11-24 拿掉開頭表單後重測：網址帶 `test` 時頁面改用自動產生的編號、頁面上沒有任何表單；含耳機檢查跑 14 題通過。整場 324 題的實跑是拿掉表單之前做的，題目迴圈沒有改。）
- 324 題全部跑到，題目清單的每一列各出現一次；216 不同 + 108 相同。
- 資料檔欄位齊全；種子是 17–19 位數的完整字串，324 題與題目清單逐位相同。
- 題目順序可以從記下的 `order_seed` 重建，與資料一致。
- 計分正確：測試程式每 7 題故意答錯、每 50 題不作答，記錄的對錯與預期 324 / 324 相符。
- 轉檔後 324 列、26 欄，json 帶著問卷與 `order_seed`。

**模擬聽者**（`analyze/calib_pilot_design_check.py`；**模擬，不是資料**。聽者 = WEB01 的換算曲線：x50 1.98、s 0.57、λ .017、誤報 .08，真值 x90 = 3.23 dB）：

| | 估回來的中位數 | 中間 90% | 寬度 |
|---|---|---|---|
| 曲線中點 x50（200 場） | 1.98 dB | 1.68–2.26 | 0.58 dB |
| 到頂九成 x90（200 場） | 3.15 dB | 2.63–3.77 | 1.14 dB |
| 逐題排序力 AUC（200 場） | .90 | .85–.94 | |

- x90 落在真值 ±1 dB 內的比例 .99。x50 到 x90 的距離是 1.25 dB，x90 的不確定範圍（1.14 dB）跟它差不多寬：L 和 H 分得開，但不寬裕。
- 三場模擬資料走完整條管線（轉檔 → validate → listener_curve → criteria `--fit-points`）：實驗自己的校準擬合三場都在範圍內、0 發散。

  | 場 | L（50% 點）[90% 區間] | H（到頂點）[90% 區間] | in_range | 發散 |
  |---|---|---|---|---|
  | 1 | 1.70 [1.40, 1.94] | 4.14 [2.81, 5.53] | 是 | 0 |
  | 2 | 1.67 [1.45, 1.87] | 3.53 [2.02, 4.82] | 是 | 0 |
  | 3 | 1.59 [1.17, 1.88] | 4.14 [2.79, 6.17] | 是 | 0 |

  `fit_points` 的 x 傳入前除以 2 再乘回來，這是 `analyze/acoustic_scale_criteria.py` 的做法，不是實驗的設定。它的 H 定義（ogival 到頂九成）與換算曲線的 x90 不是同一個量，所以數值不同。

**時間**：WEB01 做 `snr_pilot` 的 324 題含說明與耳機檢查是 19.7 分鐘（實測）；這裡題數相同，多一次休息，估計約 20 分鐘。瀏覽器測試（每題 0.3 秒就作答、不讀說明）跑完是 14.9 分鐘，這是下限。

**沒有驗證到的**：

- **Pavlovia 上傳與存檔**這一段在這裡測不了；頁面在沒有 Pavlovia 時走的是「結束後提供下載」的分支。
- 真人的作答速度、頁面在手機或其他瀏覽器上的樣子、實際耳機上的音量。
- 模擬假設聽者就是那條曲線、每題獨立、沒有練習效果。斜率更平或誤報更高的聽者（例如 yyc1116：誤報 .23–.47、x90 約 5.7 dB）區間會更寬；可以用 `--x50 --s --lam --fa` 重跑。
- 題目的 x 來自 `analyze/acoustic_scale_compute.py`（每個音檔 6 個噪音種子的平均），不是每一題實際播放那兩段噪音的值。先前的檢查顯示兩者相關 1.00（那份檢查還沒進 repo）。

**檔案壞掉時**（`node online/calib_pilot_failure_test.js`；2026-11-26）：六種損壞各跑一次，行為都如預期。

| 損壞 | 受試者看到的 |
|---|---|
| `js/jspsych.js` 截成 20000 位元組，CDN 連得到 | 測驗照常開始（函式庫改從 CDN 來） |
| 同上，CDN 連不到 | 「The test could not start… missing or incomplete on the server: js/jspsych.js」 |
| 一個 plugin 被截斷，CDN 連不到 | 同樣的訊息，點名那個 plugin |
| 少一個 bundle | 「This file could not be loaded: bundles/stim_p3.json (the server answered 404)」 |
| `conditions.json` 被截斷 | 「…conditions.json (incomplete: 20000 characters arrived)」 |
| 一個 bundle 被換成另一個 | 「108 of the 648 sounds are not in the uploaded bundles/ files…」 |
| 沒有損壞 | 測驗照常開始，沒有任何對 CDN 的請求 |

## 線上版控制得到與控制不到的

- SNR 在檔案裡（語音和噪音混好了），不受播放音量影響。絕對音量控制不到；耳機檢查（Woods et al., 2017；6 題，答對 5 題以上才通過）擋掉喇叭。
- 瀏覽器的 RT 精度約 ±10–20 ms。這個前測以對錯為主；`fit_points` 會用到 RT，線上的 RT 能不能直接拿來校準還沒有比較過。
- 題目清單固定（`PLAN_SEED`），每位受試者只有順序不同。
