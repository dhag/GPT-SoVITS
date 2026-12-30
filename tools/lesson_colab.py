"""GPT-SoVITS 日本語実習用の起動補助。公式の学習・推論処理は変更しない。"""
import os
import shutil
import subprocess
from pathlib import Path

WORK = Path("/content/gpt_sovits_lesson")
ROOT = WORK / "GPT-SoVITS"
CONDA = WORK / "miniforge"
ENV = CONDA / "envs" / "gsv"
PYTHON = ENV / "bin/python"
REV = "japanese-lesson"
FORK = "https://github.com/dhag/GPT-SoVITS.git"

def run(*args, cwd=None, env=None):
    subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True)

def runtime_env(extra=None):
    e = os.environ.copy()
    e.update({"PATH": str(ENV/"bin")+":"+str(CONDA/"bin")+":"+e["PATH"],
              "PYTHONPATH": str(ROOT)+":"+str(ROOT/"GPT_SoVITS"),
              "language":"ja_JP", "TERM":"xterm", "version":"v2",
              "NLTK_DATA":str(ENV/"nltk_data"), "GSV_LESSON_WORK":str(WORK)})
    e.update(extra or {})
    return e

def setup(revision=None):
    global REV
    if revision:
        REV = revision
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("GPUランタイムを選択する。")
    run("nvidia-smi")
    WORK.mkdir(exist_ok=True)
    source=FORK
    if not ROOT.exists():
        run("git","clone","--branch","japanese-lesson",source,ROOT)
    else:
        current=subprocess.check_output(["git","-C",str(ROOT),"remote","get-url","origin"],text=True).strip()
        if current!=source:
            raise RuntimeError("既存のclone元が異なる。モデルを保存してから削除セルを実行し、再度準備する。")
    if subprocess.run(["git","-C",str(ROOT),"cat-file","-e",REV+"^{commit}"],capture_output=True).returncode:
        run("git","-C",ROOT,"fetch","origin","japanese-lesson")
    run("git","-C",ROOT,"cat-file","-e",REV+"^{commit}")
    REV=subprocess.check_output(["git","-C",str(ROOT),"rev-parse",REV],text=True).strip()
    # 作業中の変更は維持する。異なる版を混在させない。
    current=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    if current!=REV:
        run("git","-C",ROOT,"checkout","--detach",REV)
    ready=WORK/(".installed_"+REV)
    if not (CONDA/"bin/conda").exists():
        installer=WORK/"miniforge.sh"
        run("wget","-q","-O",installer,"https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh")
        run("bash",installer,"-b","-p",CONDA)
        installer.unlink()
    if not PYTHON.exists():
        run(CONDA/"bin/conda","create","-y","-n","gsv","python=3.10","pip")
    if not ready.exists():
        print("公式インストーラーでライブラリと事前学習モデルを取得する。")
        # 公式のColabと同じCUDA 12.6用インストーラーを使用する。
        run(CONDA/"bin/conda","run","--no-capture-output","-n","gsv","bash","install.sh","--device","CU126","--source","HF",
            cwd=ROOT,env=runtime_env())
        run(PYTHON,"-c","import torch, gradio, pyopenjtalk; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0)); print(pyopenjtalk.g2p('こんにちは'))",cwd=ROOT,env=runtime_env())
        ready.touch()
    print("実行環境の準備が完了した。")

def launch(mode, user, password):
    if not (WORK/(".installed_"+REV)).is_file():
        raise RuntimeError("先に環境を準備する。")
    if not user or len(password)<12:
        raise ValueError("12文字以上のパスワードを指定する。")
    script={"train":"webui.py","infer":"GPT_SoVITS/inference_webui.py"}[mode]
    print("生成された共有URLを開き、表示された認証画面でログインする。URLとパスワードは共有しない。")
    print("終了するにはセル左の停止ボタンを押す。")
    run(PYTHON,"-u",script,"ja_JP",cwd=ROOT,env=runtime_env({"is_share":"True","GSV_LESSON_USER":user,"GSV_LESSON_PASS":password}))
