"""日本語実習用の文字起こし。Faster WhisperのみをCPUで実行する。"""
import argparse
from pathlib import Path

from faster_whisper import WhisperModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_list", type=Path)
    parser.add_argument("--model", default="small", choices=["tiny", "base", "small", "medium"])
    args = parser.parse_args()
    clips = sorted(args.input_dir.glob("*.wav"))
    if not clips:
        raise RuntimeError("分割済み音声が存在しない。")
    print(f"Faster Whisper {args.model}: CPU / int8 / 日本語", flush=True)
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=2)
    rows = []
    for index, clip in enumerate(clips, 1):
        segments, _ = model.transcribe(
            str(clip), language="ja", beam_size=3,
            condition_on_previous_text=False, vad_filter=False,
        )
        text = "".join(s.text for s in segments).strip().replace("|", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
        print(f"[{index}/{len(clips)}] {clip.name}: {text or '（認識できなかった。手動で入力する）'}", flush=True)
        rows.append(f"{clip.resolve()}|lesson_voice|JA|{text}")
    args.output_list.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_list.with_suffix(".tmp")
    temporary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temporary.replace(args.output_list)
    print(f"文字起こし結果: {args.output_list}", flush=True)


if __name__ == "__main__":
    main()
