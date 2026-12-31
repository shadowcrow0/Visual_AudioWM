# SFT 作業設計的兩份說明（英文，LaTeX）

比照 GRT 的「Retro-cue task design」與「Invalid trials where the cued item and the probe differ on both features」寫的 SFT 版（DECISIONS 52）。寫的是實驗室版 `SFT_WM_nochange_EN.py`。

| 檔案 | 內容 |
|---|---|
| `sft_task_design.tex` / `.pdf` | SFT 的邏輯與引句、學習與測驗流程、三種探測與數量、SIC / MIC、選擇性影響的檢查、已定的五項（DECISIONS 53）、還沒決定的 |
| `sft_double_change_trials.tex` / `.pdf` | 顏色與聲音都換的四格（HH、HL、LH、LL）：各格的意思、怎麼比、各種結果代表什麼 |
| `make_figures.py` | 畫 `fig_logic`、`fig_trial_types`、`fig_four_cells`、`fig_sic_example`（各有 PDF 與 PNG） |

流程的兩張圖在 `../figures/sft_fig_a_study_phase.pdf`、`sft_fig_b_test_phase.pdf`（`../figures/make_fig25_sft_task_phases.py`）。

```bash
python review/paper/sft_task_design/make_figures.py          # 需要 numpy、matplotlib
cd review/paper/sft_task_design && pdflatex sft_task_design.tex && pdflatex sft_task_design.tex
```

放到 Overleaf：兩份 `.tex` 和六個圖的 PDF 放在同一層即可（`.tex` 會在自己的資料夾和 `../figures/` 兩處找圖）。

每個數字的出處寫在 `.tex` 裡該句旁邊的註解（`SFT_WM_nochange_EN.py:行號`）。`fig_logic` 的曲線與 `fig_sic_example` 的數字是示意，不是資料。
