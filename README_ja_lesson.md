# GPT-SoVITS 日本語教育版

本ブランチ `japanese-lesson` は [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) のフォークである。元の学習・合成アルゴリズムは変更していない。日本語翻訳、初学者向け操作説明、v2と日本語音声認識の初期設定を追加した。

- [学習編](https://github.com/dhag/colab_ai_sandbox/blob/main/ai_12_03_04A_GPT_SoVITS_学習.ipynb)
- [利用編](https://github.com/dhag/colab_ai_sandbox/blob/main/ai_12_03_04B_GPT_SoVITS_利用.ipynb)

公式のインストール手順で環境を準備し、リポジトリのルートで `python webui.py ja_JP`（学習）または `python GPT_SoVITS/inference_webui.py ja_JP`（合成）を実行する。ローカルはループバックにのみバインドする。共有URLを有効にする場合は教材の認証付き起動手順を使用する。

## 注意
- 本人の声、または本人から明示的な許可を得た声のみ使用する。なりすましや無断公開をしない。
- 不明な配布元の .ckpt/.pth を読み込まない。
- 無料ColabのWebUI利用制限を回避するために使用しない。有料Colabでもサービスの利用条件に従う。
- 学習したGPTとSoVITSの重みを両方保存する。参照音声も別途保存する。
- Colabでの動作試験は未実施。上流のMITライセンスと依存モデルの条件を尊重する。
