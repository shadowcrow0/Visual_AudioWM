# 用 Prolific 招募線上受試者：三個專案怎麼接

2026-12-17 加（`DECISIONS.md` 第 43 條）。適用的專案：`LoraC/sft_calib`、`LoraC/sft_main`（題目表第 6 版）、`LoraC/grt_calib`（第 7 版）。

標記：**【碼】** 程式碼字面寫的；**【量】** 在開發容器裡實際跑出來的；**【憑記憶】** 我對 Prolific 的了解，這個開發環境連不到 Prolific 的網站，沒有對照它現在的說明文件。

**沒有驗證的一件事先講**：沒有用真的 Prolific 帳號跑過。下面「頁面做什麼」是在開發容器裡用假的 Prolific 參數與假的 Prolific 網頁測的；Prolific 後台那一邊的步驟是【憑記憶】。正式收之前請用 Prolific 的預覽（Preview）自己走一遍。

## 頁面做什麼【碼】

| 時機 | 頁面的動作 | 在哪 |
|---|---|---|
| 開頁 | 讀連結裡的 `PROLIFIC_PID`、`STUDY_ID`、`SESSION_ID`，記在每一列的 `prolific_pid`、`prolific_study_id`、`prolific_session_id` | SFT `online/sft_calib/experiment.js:74`；GRT `online/grt_calib/experiment.js:42` |
| 做完、資料存好之後 | 顯示結束頁 3 秒，然後把瀏覽器導到 `https://app.prolific.com/submissions/complete?cc=<完成碼>` | SFT `:372`；GRT `:297` |
| 中途結束（是非題答 N、耳機檢查沒過、瀏覽器不能全螢幕、GRT 沒有滑鼠） | 原本的說明之後多一行，請受試者回 Prolific「return your submission」；**不給完成碼** | SFT `:377`；GRT `:302` |
| 題目表裡還沒有完成碼 | 結束頁只說「Prolific ID 已記錄，可以關掉視窗回 Prolific」，不導去任何地方 | 同上 |

連結裡沒有 `PROLIFIC_PID` 的人（自己找來的受試者、您自己測試）完全不受影響。

- **「存好之後」的順序**：最後一題的上傳完成 → Pavlovia 的外掛送出完整檔並關閉場次 → 才顯示結束頁、才導回 Prolific。所以拿到完成碼的人一定有資料。
- **離開頁面時不會再跳「要離開嗎」**：Pavlovia 的外掛在每次離開頁面時都會讓瀏覽器問這一句，而且結束後沒有收回。頁面在資料存好、自己要導走的那一刻把這個詢問關掉（SFT `experiment.js:81`）。
  【量】把這一行拿掉重跑，瀏覽器在導向 Prolific 前問了 1 次；有這一行是 0 次。
- **受試者編號仍然不用 Prolific ID**：頁面自己的編號還是 `P年月日_時分秒`，研究用的編號轉檔時用 `--id` 給。Prolific ID 只是多記的三個欄位，轉檔會印出來，並寫進摘要檔（SFT：`<編號>_simple_calib_browser.json` 的 `info.prolific`；GRT：摘要的 `prolific`），核對與核准付款時用。
  Prolific ID 是可以連回個人的代號，資料檔只放在私有的資料庫（`push_data.py`），不要放進公開的地方。

## 您要做的

### 1. 在 Prolific 建研究【截圖 + 憑記憶】

每個專案各建一個研究（各有各的完成碼）。下表的欄位名稱取自研究者 2026-12-17 傳來的建立研究頁面截圖；截圖沒拍到的部分（完成碼那一格的下半、篩選條件的畫面）是【憑記憶】。

| 欄位（頁面上的英文） | 怎麼填 |
|---|---|
| Study name | 受試者看得到。例：`Colour and sound memory test (wired headphones, about 30 min)` |
| Internal study name | 只有研究者看得到，填專案名：`sft_calib`、`sft_main`、`grt_calib` |
| Study description | 見下面的英文稿 |
| Study label | Decision making 或 None 都可以，不影響資料 |
| Device requirements | 只選 Desktop |
| Does your study require any of the following? | 只選 Audio |
| Content warning | None |
| What's the URL of your study? | `https://run.pavlovia.org/LoraC/sft_calib/`（另外兩個是 `…/sft_main/`、`…/grt_calib/`） |
| How do you want to record IDs? | **URL parameters**。Prolific 會在網址後面加上 `?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}}`；三個參數的名字不要改，頁面認的就是這三個（大寫） |
| Completion paths | 保留 Manually review（看過資料再核准）。選「用網址把受試者導回 Prolific」，頁面會顯示這個研究的完成碼：**把它放進題目表（第 2 步）** |
| How do you want to distribute your sample? | **Standard sample**（Quota sample 要另外定配額並加收費用，這裡用不到） |
| 篩選條件（Filter participants / 預篩）【憑記憶】 | First language = English（已定：受試者限英語母語者，DECISIONS 53）。可再考慮：色覺正常、聽力正常、核准率門檻；做過 `sft_calib` 的人要不要排除在 `sft_main` 之外，用「排除做過某研究的人」 |
| Credentials | No |
| Reject exceptionally fast submissions | No（已經是人工審核；作答時間本來就有人快有人慢） |
| How long will your study take to complete? | `sft_calib` 30 分鐘、`sft_main` 35、`grt_calib` 35（估計值，見下） |
| How much do you want to pay them? | 研究者決定。頁面顯示的 competitive rate 是建議，不是必填 |

**時間是估的**：模擬受試者做完一場是 `sft_calib` 約 22 分鐘、`sft_main` 約 25 分鐘、`grt_calib` 約 26 分鐘，不含載入聲音（SFT 26–48 MB）與讀說明；真人沒有量過。
Prolific 在這一欄寫明：實際完成時間的中位數超過填的時間，會要求補款。建議先開 2–3 個名額，看實際時間再調整，再開其餘名額。

Study description（SFT 兩個專案；GRT 把「Y or N on the keyboard」那句換成用滑鼠作答、需要滑鼠而不是觸控板）：

```
In this study you will do a memory task with colours and speech sounds. On each trial
you see two coloured squares and hear two speech sounds in background noise, and then
decide whether a colour-and-sound pair was among them (Y or N on the keyboard).
It takes about 30 minutes.

You need: a desktop or laptop computer with a keyboard (no phone or tablet), WIRED
headphones (not Bluetooth), a quiet room, and Chrome, Edge or Firefox. English must be
your first language. The task runs in full screen; please switch off any night-light or
blue-light filter. There is a short headphone check at the start. If it is not passed,
or you do not meet the requirements, you will be asked to return your submission.
```

### 2. 把完成碼放進題目表【碼】

| 專案 | 改哪一行 |
|---|---|
| `sft_calib`、`sft_main` | `online/make_sft_calib_stimuli.py:116` 的 `PROLIFIC_COMPLETION_CODE = dict(sft_calib="", sft_main="")` |
| `grt_calib` | `online/make_grt_calib_stimuli.py:93` 的 `PROLIFIC_COMPLETION_CODE = ""` |
| `grt_nocue`（12-24 加的第四個專案，沒有提示的 GRT，`DECISIONS.md` 第 46 條；Pavlovia 上還沒建） | `online/make_grt_nocue_stimuli.py:53` 的 `PROLIFIC_COMPLETION_CODE = ""`；重建用 `python online/make_grt_nocue_stimuli.py && python online/pack_stimuli.py grt_nocue`、`--pilot grt_nocue` |

然後重新產生並推上去（或把完成碼給我，我來做）：

```bash
# SFT（兩個專案一起）
python online/make_sft_calib_stimuli.py
python online/pack_stimuli.py sft_calib && python online/pack_stimuli.py sft_main
python online/check_pavlovia_deploy.py --pilot sft_calib --write-manifest
python online/check_pavlovia_deploy.py --pilot sft_main --write-manifest
# GRT
python online/make_grt_calib_stimuli.py && python online/pack_stimuli.py grt_calib
python online/check_pavlovia_deploy.py --pilot grt_calib --write-manifest
```

完成碼只能是英數字（產生器會檢查）。它寫在 `conditions.json` 裡，受試者做完時也會在網址上看到，所以不是機密；但它是「這個人做完了」的憑據，核准前仍請對照資料檔裡有沒有這個 `prolific_pid` 的完整資料。

### 3. Pavlovia 那一邊

專案狀態要是 **RUNNING** 才會存檔、才會每題上傳；PILOTING 時外掛不上傳，只在結束時讓瀏覽器下載檔案（對 Prolific 的受試者沒有用）。RUNNING 要有 Pavlovia 的額度。

### 4. 先自己走一遍

用 Prolific 的 Preview 開連結（它會帶測試用的參數），加上 `&maxtrials=2` 可以很快做完。要確認的：

1. 資料檔出現在 Pavlovia，裡面 `prolific_pid` 有值。
2. 做完後瀏覽器回到 Prolific，Prolific 顯示已完成。
3. `..._trials.csv`（每題上傳的檔）在 Pavlovia 上是一個檔還是很多個、一場扣幾個額度（`DECISIONS.md` 第 40、43 條都還沒有驗證這一點）。

## 核准付款時怎麼對

```bash
python online/pavlovia_to_sft_calib_csv.py data/<下載的檔>.csv --id <編號>     # 會印出 from Prolific: participant ... study ... session ...
python online/pavlovia_to_grt_calib_csv.py data/<下載的檔>.csv --id <編號>     # 摘要裡有 prolific
```

- 有完整檔、`prolific_pid` 對得上 → 做完了。
- 只有 `..._trials.csv`（沒有完整檔）→ 做到一半離開；這個檔照樣可以轉，裡面有離開前的每一題。這種人不會拿到完成碼。
- Prolific 上顯示完成、資料裡卻找不到這個 ID → 完成碼是從別處拿到的，不要核准。

## 用程式設定 Prolific（沒有做）【憑記憶】

Prolific 有 API，可以用程式建立研究草稿、設定連結與篩選條件、發佈。需要您帳號的 API token。這裡沒有做，原因：這個開發環境連不到 Prolific 的主機；發佈會從您的帳戶扣款，那一步應該由您按。研究只有兩三個，在後台手動建大約十分鐘。
