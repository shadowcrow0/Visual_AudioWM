# practice/ — 程式練習場

在實驗程式的**複本**上一次改一點，練函式、for 迴圈、類別。題目出自易讀程度評分裡被扣分的地方
（`review/readability_2026-12-25/`），所以每做一題，程式就照評分表的某一項好讀一點。

## 三件事先知道

1. **只改 `practice/work/` 裡的複本。** 工具從不寫實驗真正用的檔案（`tests/test_practice.py` 有一條測試在看這件事），所以在這裡怎麼改都不會影響收資料、線上版的建置或其他測試。
2. **只改寫法，不改實驗。** 每次檢查都先確認四件事：程式讀得進去；全大寫設定的值和原本一樣；原本給受試者看的字都還在；線上產生器按名字讀的設定還在。有一件不對，這一題就不算過。
3. **一次一題。** 每題 5 到 45 分鐘。卡住有兩層提示；改壞了可以看差異，或整份重來。

## 怎麼用

只需要 Python 3.8 以上（PsychoPy 附的也可以），不用裝任何套件。在專案資料夾下：

```
python practice/practice.py                現在做到哪裡、下一題是什麼
python practice/practice.py list           全部題目（✓ 做完、空白可以做、· 要先做完別題）
python practice/practice.py list -c C      只看評分表的某一項（A–G）
python practice/practice.py list -s 函式    只看某一種技巧（常數命名、for 迴圈、函式、類別、命名、註解、清理）
python practice/practice.py list -l 2      只看某一級（1 熱身、2 小改、3 拆開重組、4 物件）
python practice/practice.py search 秒       題目文字裡有這個字的
python practice/practice.py show S10       看一題；卡住時加 --hint
python practice/practice.py check S10      改完後檢查；通過會記下來
python practice/practice.py diff           你到目前為止改了什麼（和原始檔比）
python practice/practice.py score          數得出來的數字：原本和現在
python practice/practice.py run            用機器人跑你的版本（不開視窗，幾分鐘；要有擬合用的套件）
python practice/practice.py page           更新 practice/index.html（同一份清單的網頁版，用瀏覽器打開）
python practice/practice.py reset SFT_WM_nochange_EN.py --yes    整份重來
```

## 評分表的七項，就是搜尋的分類

| 代號 | 項目 | 這一批有幾題 |
|---|---|---|
| A | 找得到東西 | 0（這一項靠 C、F 的題目間接改善） |
| B | 對得上 Builder 的想法 | 5 |
| C | 改數字安不安全 | 8 |
| D | 每一塊多大 | 3 |
| E | 命名 | 2 |
| F | 註解 | 6 |
| G | 殘留與重複 | 3 |

現在的題庫是 27 題，全部在 `SFT_WM_nochange_EN.py`（最短、全手寫、機器人模式可以不開視窗跑完）。GRT 和線上頁面還沒有出題。

## 檔案

| 檔案 | 是什麼 | 誰改 |
|---|---|---|
| `work/SFT_WM_nochange_EN.py` | 你的練習複本 | 你 |
| `progress.json` | 哪幾題過了、各檢查了幾次 | 工具 |
| `exercises.json` | 題庫：每題的原因、要做的事、提示、自動檢查的條件 | 出題的人 |
| `practice.py` | 工具本身 | 出題的人 |
| `page_template.html`、`index.html` | 網頁版的樣板與產生出來的頁面 | 樣板：出題的人；頁面：`page` 指令 |
| `_reference/solutions.py` | 參考解答。只給測試用，證明每題做得出來。**練習前不要看。** | 出題的人 |

## 分數會不會變

`score` 顯示的是數得出來的部分（沒有名字的數字、最長的函式、太長的行、有說明的函式…）。
100 分的評分要有人把程式讀過才給得出來；做完一批之後可以再評一次，和 2026-12-25 的 57 分比。評分的誤差約正負 4 分，所以只做兩三題看不出差別。

## 練好的改法要不要搬回真的程式

不會自動搬。複本裡的改動要不要、什麼時候搬進實驗真正用的 `SFT_WM_nochange_EN.py`，是另外的決定：
搬之前要在實驗機上用 PsychoPy 實際跑過，而且正在收資料的時候不適合換程式。

## 驗證過什麼（2026-12-25）

- 27 題在沒動過的檔案上都是「未完成」，沒有一題一開始就過。
- 26 題有自動檢查，每一題都有一份參考改法；依序套用後該題通過、四項保護都沒有響、前面做過的題沒有被弄壞（`tests/test_practice.py`，9 個測試通過）。第 27 題的前置題 S26 是閱讀題，自己記完成。
- 把 26 份參考改法全部套用後的版本，用機器人快速模式跑完整場，沒有出錯；沒動過的複本用 `run` 指令也跑完。
- 沒有驗證：任何一版在 PsychoPy 底下的畫面與時間；提示對真人夠不夠清楚、難度分級準不準（還沒有人做過）。
