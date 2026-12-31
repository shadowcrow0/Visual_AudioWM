# Retro-cue 程式的介紹（英文，LaTeX）

研究者 2026-12-31 要的介紹文件：新做的兩支 retro-cue 程式（GRT 與 SFT，各有實驗室版與線上版）是什麼、一題怎麼走、三種題各幾題、
測過什麼、還沒決定什麼。格式比照 `../sft_task_design/` 的兩份說明。DECISIONS 第 54、55 條。

| 檔案 | 內容 |
|---|---|
| `retrocue_programs.tex` / `.pdf` | 4 頁：提示與三種題的定義、GRT 的流程與題數、SFT 的流程與題數、還沒決定的。研究者 12-31 要求從「The cue.」開始，並刪掉「提示的兩個特徵」「線上版」「測過什麼」三節（那些內容在 DECISIONS 55 與 `online/grt_retrocue/README.md`） |
| `make_figures.py` | 畫 `fig_grt_sequence`、`fig_grt_trial_types`、`fig_sft_sequence`（各有 PDF 與 PNG）；時間與比例從兩支實驗室程式的文字讀出來 |

噪音種類的比較圖（`../figures/fig26_cue_noise_kinds.pdf`）原本在被刪掉的那一節，現在這份文件沒有用到。

```bash
python review/paper/retrocue_programs/make_figures.py          # 需要 matplotlib
cd review/paper/retrocue_programs && pdflatex retrocue_programs.tex && pdflatex retrocue_programs.tex
```

每個數字的出處寫在 `.tex` 裡該句旁邊的註解（`檔名:行號`，2026-12-31 對過）。圖裡的顏色、哪個項目配哪個形狀與噪音，是例子。
