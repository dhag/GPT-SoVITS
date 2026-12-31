# GPT-SoVITS 日本語実習用

ブランチ `japanese-lesson` は、[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) を日本語のColab教材で使うために整えたものです。声を作る・学習する計算の方法は、元のGPT-SoVITSから変えていません。

教材（[colab_ai_sandbox](https://github.com/dhag/colab_ai_sandbox)）

| 番号 | 内容 | GPU |
|---|---|---|
| ai_12_03_04A 利用編 | 数秒の声をまねさせ、追加学習の有無で聞き比べる | なしでよい |
| ai_12_03_04B 学習編 | 声と文章の組で追加学習する | 必要 |
| ai_12_03_04C 付録 | 自分の声のデータを作る | なしでよい |

## 元のGPT-SoVITSから変えたところ

| ファイル | 内容 |
|---|---|
| `requirements-lesson-ja.txt` | 日本語のv2に必要なライブラリだけの一覧。`torch` と `torchaudio` の版をそろえ、不足していた `resampy` を加えた |
| `tools/lesson/lesson_colab.py` | 準備、プログラムの起動、ログの表示、ZIPの読み書き |
| `tools/lesson/worker.py` | モデルを読み込んだまま待ち、文章を次々に読み上げる。中国語用のBERTは使わない |
| `tools/lesson/prepare_text_ja.py` | 学習用の文章を音の並びに直す。公式の `1-get-text.py` と同じ形式で、BERTを使わない |
| `tools/my_utils.py` | `gradio` を、WebUIの確認処理でだけ読み込む |
| `GPT_SoVITS/s1_train.py` | PyTorch 2.6以降で、学習の途中経過を読み戻せるようにした |
| `webui.py` ほか | 日本語の説明、初期設定、共有時のログイン（この教材では使わない） |

教材は、このブランチの最新版を取ってきます。ここを変えると、配布済みのノートブックの動きも変わります。

利用編で使う見本のモデル（`voice_model_jvnv_f1.zip`）は、Release `lesson-1` に置きます。

## 注意
- 自分の声、または本人の許可をもらった声だけを使ってください。
- 出どころのわからない `.ckpt` と `.pth` は開かないでください。開くだけでプログラムが動くことがあります。
