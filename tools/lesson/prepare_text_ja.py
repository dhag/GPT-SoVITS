"""学習用の文章を、音の並び（音素）に直して保存する。日本語専用。

公式の 1-get-text.py と同じ形式で書き出す。公式版は日本語でも中国語用のBERTを
読み込むため、日本語だけを扱うこの教材ではこちらを使う。
使い方: prepare_text_ja.py 一覧ファイル 出力ファイル
"""
import os
import sys

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "GPT_SoVITS")]
from text.cleaner import clean_text

source, target = sys.argv[1:3]
rows = []
with open(source, encoding="utf-8") as file:
    for line in file.read().strip().split("\n"):
        path, _, _, text = line.split("|")
        phones, word2ph, norm_text = clean_text(text.replace("%", "-").replace("￥", ","), "ja", "v2")
        rows.append(f"{os.path.basename(path)}\t{' '.join(phones)}\t{word2ph}\t{norm_text}")
        print(os.path.basename(path), text, "→", " ".join(phones))
with open(target, "w", encoding="utf-8") as file:
    file.write("\n".join(rows) + "\n")
