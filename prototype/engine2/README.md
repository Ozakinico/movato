# movato embedded music engine — experiment 0.2

既存の Phase 1 / music v0.1 はそのまま保持。本ディレクトリは音楽生成品質を独立に評価するためのローカルエンジン試作。外部APIへ音楽生成を丸投げしない。学習済み重みは初回に取得し、推論はMac/PC内で行う。

## Macでのセットアップ（Python 3.11）

```sh
cd ~/movato
git pull --ff-only
cd prototype/engine2
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python audition.py --seconds 8 --output auditions/first
```

最初はCPUを指定する（デフォルト）。初回モデルダウンロードが必要。モデルファイルはGitHubに置かずHugging Faceのキャッシュに保存される。取得後は `--offline` でローカルのみを使う。MPSは実測後に比較する。

AnticipatoryのSmallモデル（128M、モデルカードApache 2.0）を使う。公式リビジョン `290d400b909bdea061c4f364826c5dadb5ad95ba` を固定。公式の重みはPyTorch `.bin` 形式のため、PyTorch 2.6の `weights_only=True` と `trust_remote_code=False` で読み込む。任意の未確認重みを自動取得・実行しない。演奏データ・生成物の権利関係は別途確認。出力は秒単位の音符であり、`--bpm` はMIDIテンポメタデータで、Anticipatoryへの厳密なBPM指示ではない。ただし現在は `--profile` に応じて生成時のlogitに拍グリッド、音価、音域のsoft weightを加えるため、BPMに近い拍感を誘導する。`--profile raw` は誘導なし。モデルはベロシティを学習表現しないので初期値72とする。

## 聴く

MIDIを既存のDAWで再生するか、FluidSynthと利用許諾を確認したGM SoundFont (.sf2) を用意する。

```sh
brew install fluidsynth
python audition.py --soundfont /path/to/your.sf2 --output auditions/first
open auditions
```

first.raw.mid/.raw.wavはモデル出力の軽い重複・チャンネル整理版。first.mid/.wavはmovatoの編曲フィルタを適用したもの。JSONには実行時間・音符・seed・モデルに加え、rawと編曲後の最大同時発音、低音域の衝突秒数、背景音の持続比率、音密度などを記録。主旋律を優先し、伴奏を補助的な音量にする。指標は音楽の良し悪しを保証しない。SoundFontはユーザーが用意する（例: [GeneralUser GS公式](https://www.schristiancollins.com/generaluser.php)から取得し、同梱ライセンスを確認）。ライセンス未確認素材を配布しない。

```sh
python audition.py --seed 43 --seconds 8 --profile calm --output auditions/calm
python audition.py --seed 43 --seconds 8 --profile drive --output auditions/drive
```

同一seed・同一モデルで、生成時のsoft guidanceと編曲処理による違いを比較する。`--programs 0 32 48 128` で楽器を限定し、`--scale dorian --root 2` で音階を明示指定できる（指定しなければ制限しない）。テンションの完全な制御はまだ未実現。生成されたタイミングを原則保持し、フレーズ単位の強弱とアクセントを付ける。明示的に `--swing .12` を指定した場合だけ裏拍を遅らせる。確定入力には適用しない。

## 3音源の一括比較（推奨）

```sh
python compare.py --seconds 8 --soundfont /path/to/your.sf2
open auditions/compare
```

calm / balanced / drive の同一seed・同一BPM・同一音源による比較を作る。各profileのモデル生成時から誘導を変える。 `--same-source` を付けると、同一の元音符を使い、編曲と演奏表現だけの効果を比較できる。summary.jsonに共通指標、生成時間、音声peak/RMS/クリッピング率を保存する。SoundFontを省略すればMIDIとJSONだけを生成する。モデルは1回だけ読み込む。

## 指定した演奏の補完

```sh
python audition.py --locked-midi /path/to/your_melody.mid --seconds 12 --output auditions/infill
```

MIDIの音をモデルのcontrol tokenにして条件付けし、元の音高・時刻・強さ・長さを独立イベントとして保持する。MIDI書き出し時にはtick分解能へ量子化する。元MIDIの複数チャンネルに同一program・同一pitchが重なる場合は現在の出力形式では区別できないため、誤って変換せずエラーにする。入力MIDIの全イベントを保持するので、生成時間より長い入力でも切り捨てない。入力の録音・演奏はユーザーが権利を持つものを使う。

## MIDI-GPT（別系統の研究用、任意）

学習済み重みは非商用研究ライセンス。https://huggingface.co/Metacreation/MIDI-GPT で本人がライセンスを確認・承認し、ローカルで `hf auth login` を行う。秘密トークンをGitHub・チャットに書かない。

```sh
python -m pip install -r requirements-midigpt.txt
hf auth login
python audition.py --backend midigpt --bars 4 --output auditions/midigpt
```

同一プロセスのC++/Pythonライブラリを使う。既存のHTTP/OSCサーバは使わない。初期設定はピアノ・ベース・ストリングスの3トラックを順次生成し、前のトラックを文脈として利用する。`--tracks 0 32 48` で変更可能。`--locked-midi` を指定すると、元の演奏を固定した文脈として別の楽器を生成する。`--backend hybrid` はAnticipatoryが生成した一つの旋律系トラックを文脈としてMIDI-GPTが別楽器を補完する実験モード。どちらもMIDI-GPT重みの本人承認が必要。ライセンス承認・チェックポイント取得・実機互換性は未検証。承認を迂回しない。ローカル重みは `--checkpoint path/to/model.safetensors`。

## 何を取り込んだか

- Anticipatory: 上流の推論・トークン化コードをライセンス付きで vendor/anticipation に取り込んだ。最大生成イベント数と冒頭controlの保持をmovato向けに改変。
- MIDI-GPT: MITのpitch/rhythm control関数を実コードとして抽出。音域のsoft weightを編曲評価に利用。別途、モデル本体をローカルライブラリとして直接実行する経路を用意。
- MusicLang: fixed voiceを保護し、候補音を評価して調整するcounterpointの考え方をMIDI半音・実時間の重なりに適応して独自実装。ソースはコピーしていない。厳格対位法を全ジャンルへ強制しない。
- movato独自: 共通イベント、確定入力の保護、編曲、MIDI、ログ、モデル選択。SoundFontは音源を切り離すための選択。

## 現時点の限界

Linux CPUで学習済みモデル推論に成功。新しいカメラ連動版は [README_LIVE.md](README_LIVE.md) を参照。Mac実機推論・音声試聴は未実施。実時間速度、長期構成、テンポ制御、生成音楽の質は未検証。生成結果を実際に評価してから接続する。既存 v0.1 は比較用に保持する。

参照・ライセンス: [THIRD_PARTY.md](THIRD_PARTY.md)。

### Iteration 10 / validation status
A prior real-checkpoint Linux CI generated 3 seconds of music in 172.47 seconds of CPU inference (34.60 seconds load), with 99 raw notes and 22 arranged notes. See [run 48143393604](https://github.com/Ozakinico/movato/actions/runs/48143393604). Current code adds exact-prefix KV caching (disable with `--no-cache`) and generation-time congestion controls. The follow-up [run 48145024049](https://github.com/Ozakinico/movato/actions/runs/48145024049) measured 4.975 seconds for 3 seconds of music, 51 raw / 43 arranged notes. Mac inference, MIDI-GPT gated checkpoint and auditory quality remain unverified. The old Phase 1 app remains unchanged.
