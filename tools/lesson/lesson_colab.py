"""GPT-SoVITS 日本語実習の裏方。

ここにあるのは、次の「準備と後片づけ」だけ。
  setup()      … 必要なライブラリとモデルをそろえる
  run()        … GPT-SoVITSのプログラムを動かし、失敗したときだけログを見せる
  Voice        … モデルを読み込んだまま待つ、読み上げ係
  load_data()  … 学習データのZIPを開く
学習の設定や、何をどの順に行うかは、すべてノートブックのセルに書いてある。
"""
import collections
import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # GPT-SoVITS のフォルダ
WORK = Path(os.environ.get("GSV_LESSON_WORK", "/content/gpt_sovits_lesson"))
VENV = WORK / "env"                                  # GPT-SoVITS 専用のPython環境
PYTHON = VENV / "bin/python"
LOGS = WORK / "logs"
OUTPUT = WORK / "outputs"
PRETRAINED = ROOT / "GPT_SoVITS/pretrained_models"
BASE = PRETRAINED / "gsv-v2final-pretrained"

# 追加学習をしていない、もとのモデル
BASE_GPT = BASE / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE_SOVITS = BASE / "s2G2333k.pth"
BASE_SOVITS_D = BASE / "s2D2333k.pth"                # 学習のときだけ使う「見分ける役」
HUBERT = PRETRAINED / "chinese-hubert-base"
MODEL_URL = "https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/"


def has_gpu():
    return shutil.which("nvidia-smi") is not None and \
        subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0


def environment(extra=None):
    """専用のPython環境で動かすための設定。Colab側の設定は持ち込まない。"""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PATH=f"{VENV / 'bin'}:{env['PATH']}", PYTHONPATH=f"{ROOT}:{ROOT / 'GPT_SoVITS'}",
               VIRTUAL_ENV=str(VENV), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               MPLBACKEND="Agg", language="ja_JP", version="v2")
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def show(text):
    """同じ行に上書きして表示する。前の表示が長くても、残りが消えるように空白を足す。"""
    print(f"\r{text:<40}", end="", flush=True)


def execute(command, title, log_name, env=None, cwd=None, progress=None):
    """コマンドを動かす。ふだんは経過だけを1行で見せ、失敗したらログの終わりを見せる。"""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{log_name}.log"
    tail, start, shown, note = collections.deque(maxlen=30), time.time(), 0.0, ""
    show(f"{title} …")
    with log.open("w", encoding="utf-8", buffering=1) as file:
        with subprocess.Popen([str(x) for x in command], cwd=cwd, env=env, text=True, encoding="utf-8",
                              errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                file.write(line)
                tail.append(line)
                found = progress and progress[0].search(line)
                if found:
                    note = f"  {int(found.group(1)) + progress[1]}エポック終了"
                if time.time() - shown > 2:
                    shown = time.time()
                    show(f"{title} … {shown - start:.0f}秒{note}")
    seconds = time.time() - start
    if process.returncode:
        show(f"{title} … 失敗しました（{seconds:.0f}秒）")
        print()
        print("---- ログの終わりの部分 ----")
        print("".join(tail))
        raise RuntimeError(f"「{title}」が失敗しました。上のログを確認してください。全文: {log}")
    show(f"{title} … 完了（{seconds:.0f}秒）{note}")
    print()


def run(script, *args, title, env=None, progress=None):
    """GPT-SoVITSのプログラムを、専用のPython環境で動かす。"""
    execute([PYTHON, "-s", script, *args], title, Path(str(script)).stem,
            env=environment(env), cwd=ROOT, progress=progress)


def setup(train=False):
    """実行環境をそろえる。2回目からは、足りないものだけを用意する。"""
    if train and not has_gpu():
        raise RuntimeError("学習にはGPUが必要です。「ランタイム」→「ランタイムのタイプを変更」で"
                           "T4 GPU を選んで保存し、もう一度このセルを実行してください。")
    start = time.time()
    for folder in (WORK, OUTPUT, PRETRAINED):
        folder.mkdir(parents=True, exist_ok=True)

    ready = WORK / ".libraries_ready"
    if not ready.exists():
        uv = shutil.which("uv")
        if uv is None:
            execute(["python3", "-m", "pip", "install", "-q", "uv"], "準備の道具 uv", "uv")
            uv = shutil.which("uv") or "uv"
        # Colab本体のPythonは新しすぎるため、専用のPython 3.10を別に用意する。
        execute([uv, "venv", "--clear", "--python", "3.10", VENV], "Python 3.10", "python")
        index = "cu126" if has_gpu() else "cpu"
        execute([uv, "pip", "install", "--python", PYTHON, "-r", ROOT / "requirements-lesson-ja.txt",
                 "--index-strategy", "unsafe-best-match",
                 "--extra-index-url", f"https://download.pytorch.org/whl/{index}"],
                "ライブラリ", "libraries", env={**os.environ, "UV_HTTP_TIMEOUT": "300"})
        ready.touch()

    files = [HUBERT / "config.json", HUBERT / "preprocessor_config.json", HUBERT / "pytorch_model.bin",
             BASE_GPT, BASE_SOVITS] + ([BASE_SOVITS_D] if train else [])
    missing = [f for f in files if not f.exists()]
    for number, file in enumerate(missing, 1):
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(file.name + ".part")   # 途中で切れたファイルを本物と間違えないため
        execute(["curl", "-fL", "--retry", "5", "--retry-all-errors", "-o", part,
                 MODEL_URL + str(file.relative_to(PRETRAINED))],
                f"学習済みモデル {number}/{len(missing)}", "download")
        part.rename(file)
    print(f"準備ができました（全部で{time.time() - start:.0f}秒）。計算には{'GPU' if has_gpu() else 'CPU'}を使います。")


def to_wav(source, target):
    """どんな形式の録音も、GPT-SoVITSが扱う形（1チャンネル、32,000 Hz）にそろえる。"""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-ac", "1", "-ar", "32000",
                    "-c:a", "pcm_s16le", str(target)], check=True)
    return Path(target)


def seconds_of(path):
    import wave
    with wave.open(str(path)) as file:
        return file.getnframes() / file.getframerate()


class Voice:
    """モデルを読み込んだまま待つ、読み上げ係。"""

    def __init__(self):
        self.process = None

    def _start(self, gpt, sovits):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log = LOGS / "voice.log"
        show("モデルを読み込んでいます …")
        start = time.time()
        with self.log.open("w", encoding="utf-8") as file:
            self.process = subprocess.Popen(
                [str(PYTHON), "-s", "tools/lesson/worker.py", json.dumps({"gpt": str(gpt), "sovits": str(sovits)})],
                cwd=ROOT, env=environment(), text=True, encoding="utf-8",
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=file)
        self._answer()
        show(f"モデルを読み込みました（{time.time() - start:.0f}秒）。")
        print()

    def _answer(self):
        line = self.process.stdout.readline()
        if not line:
            self.process.wait()
            self.process = None
            print("\n---- ログの終わりの部分 ----")
            print("".join(self.log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-30:]))
            raise RuntimeError(f"読み上げ係が止まりました。上のログを確認してください。全文: {self.log}")
        answer = json.loads(line)
        if not answer["ok"]:
            raise RuntimeError(f"音声を作れませんでした。{answer['error']}　全文: {self.log}")
        return answer

    def speak(self, text, sample, sample_text, model=None, seed=1234, speed=1.0,
              top_k=15, temperature=1.0, filename="voice.wav"):
        """sample（声の見本）の声で text を読み上げ、できたWAVファイルの場所を返す。

        model を省くと、追加学習をしていない、もとのモデルを使う。
        """
        if not text.strip() or not sample_text.strip():
            raise ValueError("読み上げる文章と、声の見本の文章を入力してください。")
        length = seconds_of(sample)
        if not 3 <= length <= 10:
            raise ValueError(f"声の見本は3～10秒にしてください。今の長さは{length:.1f}秒です。")
        gpt, sovits = (model["gpt"], model["sovits"]) if model else (BASE_GPT, BASE_SOVITS)
        if self.process is None or self.process.poll() is not None:
            self._start(gpt, sovits)
        output = OUTPUT / filename
        job = dict(text=text, sample=str(sample), sample_text=sample_text, gpt=str(gpt), sovits=str(sovits),
                   seed=int(seed), speed=float(speed), top_k=int(top_k), temperature=float(temperature),
                   output=str(output))
        try:
            self.process.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            self._answer()
        except KeyboardInterrupt:
            self.close()      # 途中で止めた読み上げの答えが、次の答えに混ざらないようにする
            raise
        return output

    def close(self):
        """読み上げ係を終わらせ、使っていたメモリを空ける。"""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None


def _open_zip(source, required, what):
    """ZIPの中の、必要なファイルがあるフォルダを探す。"""
    archive = zipfile.ZipFile(io.BytesIO(source) if isinstance(source, bytes) else source)
    for name in archive.namelist():
        if name.rsplit("/", 1)[-1] == required:
            return archive, name[:-len(required)]
    hint = "録音と文章が入った別の形のZIPは、付録（ai_12_03_04C）のBで読み込むと、使える形に直せます。" \
        if required == "texts.csv" else ""
    raise ValueError(f"{what}のZIPではありません（{required} が入っていません）。{hint}")


def _extract(archive, name, target):
    with archive.open(name) as source, open(target, "wb") as file:
        shutil.copyfileobj(source, file)
    return Path(target)


def load_data(source):
    """声のデータのZIPを開く。戻り値は {file, text, role} の一覧。

    role は「学習」「見本」「本物」のどれか。
    """
    archive, top = _open_zip(source, "texts.csv", "声のデータ")
    folder = WORK / "data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rows = []
    for row in csv.DictReader(io.StringIO(archive.read(top + "texts.csv").decode("utf-8-sig"))):
        name, text = Path(row["file"]).name, " ".join(row["text"].split()).replace("|", " ")
        if row["role"] not in ("学習", "見本", "本物"):
            continue                                 # 付録で「使わない」にした録音
        if not text:
            raise ValueError(f"{name} の文章が空です。付録で入力してください。")
        rows.append(dict(file=_extract(archive, top + name, folder / name), text=text, role=row["role"]))
    roles = collections.Counter(row["role"] for row in rows)
    if roles["見本"] != 1 or roles["本物"] != 1 or not roles["学習"]:
        raise ValueError("「見本」1本、「本物」1本と、「学習」用の録音が必要です。"
                         f"今は、見本{roles['見本']}本、本物{roles['本物']}本、学習{roles['学習']}本です。")
    credit = top + "README.txt"
    note = archive.read(credit).decode("utf-8") if credit in archive.namelist() else ""
    return rows, note


def save_model(path, *, gpt, sovits, sample, real, note=""):
    """追加学習したモデルを、聞き比べに必要な見本・本物の録音と一緒にZIPへまとめる。"""
    top = "ai_12_03_04_voice_model/"
    info = dict(version="v2", sample_text=sample["text"], real_text=real["text"])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.write(gpt, top + "gpt.ckpt")
        archive.write(sovits, top + "sovits.pth")
        archive.write(sample["file"], top + "sample.wav")
        archive.write(real["file"], top + "real.wav")
        archive.writestr(top + "model.json", json.dumps(info, ensure_ascii=False, indent=2))
        archive.writestr(top + "README.txt", note)
    return Path(path)


def load_model(source):
    """save_model で作ったZIPを開く。speak() の model にそのまま渡せる。"""
    archive, top = _open_zip(source, "model.json", "追加学習したモデル")
    info = json.loads(archive.read(top + "model.json"))
    if info.get("version") != "v2":
        raise ValueError("この教材で使えるのは v2 のモデルだけです。")
    # 毎回別の場所に置き、読み込み済みの別のモデルと取り違えないようにする。
    (WORK / "models").mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=WORK / "models"))
    names = dict(gpt="gpt.ckpt", sovits="sovits.pth", sample="sample.wav", real="real.wav")
    model = {key: _extract(archive, top + name, folder / name) for key, name in names.items()}
    return dict(model, sample_text=info["sample_text"], real_text=info["real_text"])


def epoch_pattern(kind):
    """学習の表示から「何エポック終わったか」を読み取るための目印と、数え始めのずれ。"""
    return {"sovits": (re.compile(r"====> Epoch: (\d+)"), 0),
            "gpt": (re.compile(r"Epoch (\d+):.*100%"), 1)}[kind]      # GPTの表示は0から数える
