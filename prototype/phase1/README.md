# Phase 1 — motion / audio probe 0.1

2026-12-09 JST. 製品版ではなく、身体認識・開始合図・直接発音の検証用プロトタイプ。Mac先行、Windows移植性を考慮。C++/JUCE採用は別途検証する。

## 起動（Mac）

Python 3.11（Apple Siliconではarm64版）を準備する。macOS 13以降を想定。ターミナルで以下を実行する。

```sh
git clone https://github.com/Ozakinico/movato.git
cd movato/prototype/phase1
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

既にclone済みなら git pull から始める。カメラ利用を許可する。最初はスピーカー音量を低めにする。Bluetooth機器は遅延測定に不向きなので内蔵スピーカーまたは有線を推奨。

Windows x64の場合は Python 3.11 で `py -3.11 -m venv .venv`、PowerShellで ` .\.venv\Scripts\Activate.ps1`、以降は同じ。実機確認は未実施。

## 操作

- 起動時は無音。上半身・両手が映る位置に立つ。
- 両手を肩より上に約0.45秒構えると ARMED。
- 右手で4回、等間隔に空中を叩く。振り下ろし後に減速・反転する動きを認識する。4打中は無音。次の予測拍で検証用の短い和音が鳴る。
- PERFORMING 中は右手がキック、左手がスネア。打撃の速度を強さに反映する。
- Rで無音待機に戻る。QまたはEscで終了する。キーボード入力はウィンドウにフォーカスして行う。
- `python app.py --keyboard` でカメラを使わず、Aで準備、スペース4回で開始、スペースでキック、Sでスネアを検証する。
- 音声デバイスが48000Hzに対応しない場合、`python app.py --rate 44100` を試す。途切れる場合は `--block 256` または `--block 512` で比較する。

## この段階で見ること

1. 起動中や通常動作で勝手に音が鳴らないか。
2. 4打の認識・初期BPM・次拍の開始が自然か。
3. 打撃に対する反応、強さ、誤発音・未検出。
4. カメラ認識時間、表示上の audio flags、コンソールに出る開始指令の遅れ。
5. Rで無音待機に戻れるか。

表示される推論時間や音声デバイスの報告遅延、開始指令の遅れは総遅延ではない。実際の動きからスピーカー発音までを測るには別途映像・音声の同期測定が必要。開始は現在メインループで通知するためフレーム処理の遅れが乗る。製品版のサンプル精度のスケジューリングではない。

## 検証状況

- ハードウェア非依存の core.py と test_core.py はローカルLinuxのPythonで11件成功。
- 実機カメラ、音声、macOS/Windowsインストール、パッケージの組合せ、総遅延は未検証。
- 両手の構え、0.45秒、4打の許容幅18%、打撃速度閾値などは仮の数値。誤検出・使い心地を見て調整する。
- 直接発音と開始合図のみ。生成された伴奏、メロディー、指揮開始・曲調制御、AI、録音保存は未実装。和音は開始確認用の単発テスト音であり、movatoの生成音楽を評価する段階ではない。
- Pythonオーディオコールバックは検証用であり、製品版のリアルタイム安全性・性能を保証しない。カメラ映像は保存・送信しない。

## 依存関係

既知の旧Pose APIを使うため MediaPipe 0.10.21、Python 3.11を固定。最新版へ移行する際はTasks APIを検討する。macOS universal2/Windows x64 wheelの配布情報はPyPIで確認したが、組合せの実機インストールは未確認。直接依存の版のみ固定、推移依存の完全ロックは未実施。

- https://pypi.org/project/mediapipe/0.10.21/ （Apache 2.0）
- https://pypi.org/project/opencv-contrib-python/4.11.0.86/ （パッケージ・OpenCV・同梱物のライセンスを配布前に確認）
- https://pypi.org/project/sounddevice/0.5.1/ （MIT、PortAudio同梱物を配布前に確認）
- https://pypi.org/project/numpy/1.26.4/ （BSD系、同梱物を確認）

外部音源は使用せず、NumPyで短いテスト音を生成する。第三者ライセンスの最終確認は配布前に実施。
