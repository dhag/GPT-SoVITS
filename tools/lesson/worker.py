"""モデルを読み込んだまま待機し、頼まれた文章を次々に読み上げる係。

lesson_colab.py の Voice から起動される。1行に1つのJSONで頼まれ、1行のJSONで答える。
文章ごとにモデルを読み直さないので、2回目からは短い時間で音声ができる。
"""
import json
import os
import sys
import traceback

# 答えを返す通り道だけを分けておき、ライブラリの表示はすべてログへ流す。
answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)

ROOT = os.getcwd()
sys.path[:0] = [ROOT, os.path.join(ROOT, "GPT_SoVITS")]

import numpy as np
import soundfile as sf
import torch
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
from TTS_infer_pack.TextPreprocessor import TextPreprocessor


class JapanesePreprocessor(TextPreprocessor):
    """日本語だけを扱う。学習データを作るときと同じ方法で、文章を音の並びに直す。"""

    def get_phones_and_bert(self, text, language, version, final=False):
        phones, _, norm_text = self.clean_text_inf(text, "ja", version)
        if not final and len(phones) < 6:
            return self.get_phones_and_bert("." + text, language, version, final=True)
        # BERTの特徴は中国語でだけ使う。日本語では公式の処理でも全部0になる。
        return phones, torch.zeros(1024, len(phones), device=self.device), norm_text


class JapaneseTTS(TTS):
    def __init__(self, config):
        super().__init__(config)
        self.text_preprocessor = JapanesePreprocessor(None, None, self.configs.device)

    def init_bert_weights(self, base_path):
        """中国語用のBERTは使わないので読み込まない。"""


def reply(**message):
    answers.write(json.dumps(message, ensure_ascii=False) + "\n")
    answers.flush()


def main():
    base = "GPT_SoVITS/pretrained_models/"
    first = json.loads(sys.argv[1])
    cuda = torch.cuda.is_available()
    loaded = dict(first)
    tts = JapaneseTTS(TTS_Config({"custom": {
        "version": "v2", "device": "cuda" if cuda else "cpu", "is_half": cuda,
        "t2s_weights_path": first["gpt"], "vits_weights_path": first["sovits"],
        "cnhuhbert_base_path": base + "chinese-hubert-base",
        "bert_base_path": base + "chinese-roberta-wwm-ext-large",
    }}))
    reply(ok=True, device="GPU" if cuda else "CPU")

    for line in sys.stdin:
        try:
            job = json.loads(line)
            if job["gpt"] != loaded["gpt"]:
                tts.init_t2s_weights(job["gpt"])
                loaded["gpt"] = job["gpt"]
            if job["sovits"] != loaded["sovits"]:
                tts.init_vits_weights(job["sovits"])
                loaded["sovits"] = job["sovits"]
            # 同じ名前の別の録音に入れ替わっていても、必ず聞き直す。
            tts.prompt_cache["ref_audio_path"] = None
            tts.prompt_cache["prompt_text"] = None
            parts = list(tts.run({
                "text": job["text"], "text_lang": "ja",
                "ref_audio_path": job["sample"], "prompt_text": job["sample_text"], "prompt_lang": "ja",
                "seed": job["seed"], "speed_factor": job["speed"],
                "top_k": job["top_k"], "temperature": job["temperature"],
                "text_split_method": "cut5", "batch_size": 1, "parallel_infer": False,
                "use_cuda_graph": False, "use_flash_attention": False,
            }))
            rate = parts[0][0]
            audio = np.concatenate([np.asarray(a).reshape(-1) for _, a in parts])
            if not np.any(audio):
                raise RuntimeError("音のない音声ができた。")
            sf.write(job["output"], audio, rate, subtype="PCM_16")
            reply(ok=True, seconds=len(audio) / rate)
        except Exception as error:
            traceback.print_exc()
            reply(ok=False, error=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
