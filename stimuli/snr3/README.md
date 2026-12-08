# stimuli/snr3/：192 個子音音檔，已混進 +3 dB 的語音形噪音

+3 dB 是實驗 2026-11-26 到 12-09 的整場 SNR；12-09 起是 0 dB，對應的檔在 `stimuli/snr0/`（`DECISIONS.md` 第 38 條）。

- 檔名和 `stimuli/` 裡的乾淨原檔相同（`T01_b3.wav` …），12 位說話者 × 16 個子音。
- 由 `make_premixed_stimuli.py` 產生，混音用的是實驗的 `sft_noise.py`：語音形噪音、SNR +3 dB、語音前 150 ms 與後 100 ms 也有噪音、固定輸出音量。
- `manifest.csv` 每個檔一列：來源檔、SNR、種子、實際 SNR、長度、sha256。任何一個檔都能重建：`sft_noise.rebuild(來源檔, 3.0, 種子, 輸出路徑)`。
- 檢查整個資料夾：`python make_premixed_stimuli.py --check`。

**實驗不播這些檔。** 實驗在執行時即時混音，每一次呈現用不同的噪音（`DECISIONS.md` 第 24、29 條）。
這裡每個音只有一份固定的噪音，直接拿去當學習項目和探測，受試者可以靠噪音的紋路認出「同一個檔」，不必聽子音。
要拿去跑實驗，先產生兩個以上的版本：`python make_premixed_stimuli.py --versions 2`。
