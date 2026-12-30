"""日本語教育版の説明とWebUI共有時の認証設定。"""
import os
from pathlib import Path

TRAIN_HELP = """# GPT-SoVITS 日本語実習：モデルの学習
**最初に読むこと**：本人の音声、または本人から明示的な許可を得た音声だけを使う。URLやパスワードを他人に教えない。個人情報の入った音声を入力しない。

1. タブ0：音声の分割 → 日本語の文字起こし → 文字起こしの確認と修正。BGMのない録音を1～3分程度、数秒の文ごとに用意する。
2. タブ1：実験名を入力し、モデルのバージョンを **v2** にする。音声ファイルのフォルダと文字起こしの .list を指定し、データのフォーマットを一括処理する。
3. SoVITSとGPTの両方を学習する。初回はエポック数を少なくし、メモリ不足ならバッチサイズを減らす。
4. 学習した .pth と .ckpt を保存する。Colabのランタイムを終了すると作業データは消える。
"""
INFER_HELP = """# GPT-SoVITS 日本語実習：音声合成
**最初に読むこと**：本人の音声、または本人から明示的な許可を得た音声だけを使う。URLやパスワードを他人に教えない。

1. GPTとSoVITSのモデルを選ぶ。学習なしならv2のベースモデル、学習済みなら対応する .ckpt と .pth の組を選ぶ。
2. 3～10秒の参照音声をアップロードし、実際に話している文章を入力する。参照音声の言語は日本語を選ぶ。
3. 合成したい文章を入力し、合成対象の言語も日本語にする。その他の設定は最初は初期値のままでよい。
4. 合成ボタンを押して試聴し、音声プレーヤーからWAVを保存する。参照文章と合成文章は別物である。
"""

def launch_auth(share):
    user = os.environ.get("GSV_LESSON_USER", "")
    password = os.environ.get("GSV_LESSON_PASS", "")
    if share and (not user or len(password) < 12):
        raise RuntimeError("共有URLの起動には認証情報が必要である。教材の起動セルを使用する。")
    return (user, password) if user and len(password) >= 12 else None

def lesson_path(name):
    return str(Path(os.environ.get("GSV_LESSON_WORK", "output")) / name)
