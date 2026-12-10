# Integrated live experiment (Phase 1–4)

2026-12-09. 既存の v0.1 とオフライン engine2 を維持。新しい live.py は Anticipatory の内部推論、身体認識、SoundFont 発音を接続する研究用実装。リアルタイム性能・操作感・音質はMac実機で検証する必要がある。

## Mac 起動

Python 3.11、Homebrew、使用許諾を確認済みのGM SoundFont (.sf2) を用意する。既存 engine2 の venv を利用可能。

```sh
cd ~/movato
git pull --ff-only
cd prototype/engine2
python3.11 -m venv .venv
source .venv/bin/activate
brew install fluid-synth
python -m pip install -r requirements-live.txt
python -m unittest -v
python live.py --soundfont "/path/to/your.sf2"
```

実ファイルのパスを指定。最初は低音量にする。カメラを使わない場合は `--keyboard`。モデルをダウンロード済みなら `--offline`。MPSを試す場合 `--device mps`（速度・互換性未確認）。モデルなしの動作検証は `--fallback-only`。WindowsはPython/FluidSynth/PortAudioの実機セットアップが別途必要。

## 操作

- 無音待機。両手を肩より上で構えるとARMED。右手4打→次拍開始、または左手の下向き打点→開始（後者は初期BPM、デフォルト108、--bpmで変更）。カウント中の音はなし。
- 演奏中は右キック、左スネア。左手を上・外側に一定時間構えると、右手の拍をテンポ制御と解釈する仮の役割ゲート。Cで auto / conduct / drums を切り替え可能。
- 両手の広がり→エネルギー、手の高さ→音域。打撃直後の連続制御は抑制。認識喪失時は新規ジェスチャーを止め、演奏中の曲は保持。
- キーボード: Aで準備、SPACEで右打撃、Sで左打撃、1/2/3でエネルギー。+/- BPM、H/J 音域、U/I 緊張、O/P アーティキュレーション、G スウィング、C 役割、R 停止、Q/Esc 終了。カメラ時の音域は動きで上書きされる。
- モデルは起動時に別スレッドでロード。開始合図で音楽を開始し、AIが間に合わなければ従来v0.1をSoundFontで発音する。画面とログに model / fallback を区別して明示。生成結果は次の小節境界で採用し、大きな条件変化・リセット後の古い結果は破棄する。1小節単位がデフォルト。--bars 2 または 4 で比較できる。
- モデルには最大6秒の直前フレーズと直接打撃を文脈として渡す。生成ドラムは許可しない。直接音は生成を待たず、次のオーディオブロックで発音。モデルのBPMは誘導であり厳密な拍子保証はない。テンポ変更は将来のフレーズ境界に反映し、確定音を巻き戻さない。

## 評価

画面に認識状態、BPM、エネルギー、音域、モデル状態、AI/fallback小節数、音声フラグ・遅延イベント数を表示。終了時 auditions/live.json に状態・直接打撃・フレーズの出所を保存。映像は記録しない。音源、テンポ追従、指揮／打撃の誤判定、生成比率、音の連続性を確認する。Pythonのオーディオコールバックは製品版のリアルタイム安全性を保証しない。FluidSynthの内部バッファもあるため、イベント配置はサンプル位置指定だが実際の発音遅延・精度は別途測定する。終了時に実行中の推論が完了するまでPythonプロセスが残ることがある。

外部依存: pyFluidSynth 1.4.0 (LGPL系、配布時に原文と同梱物を確認) / FluidSynth。SoundFont自体は同梱・配布しない。参照 https://pypi.org/project/pyfluidsynth/1.4.0/ 、https://formulae.brew.sh/formula/fluid-synth 。他のライセンスはTHIRD_PARTY.md参照。

## 残る課題

実機の動作確認、リアルタイム推論、遅延と誤認識測定、フレーズ間の和声の連続性、制御軸の聴覚的独立性、旋律直接入力、自然な終了合図、完全な保存・再生、研究評価。モデル準備が間に合わない場合はフォールバックであり、学習済みモデルのみで常時生成できるとは主張しない。

## 音源の軽量・高品質モード

標準は `--quality light`。従来の `--soundfont` 単独起動も可能。高品質SFZを利用するときは、sfizz 1.2.3 の共有ライブラリを別途ビルドまたは用意する。公式ビルド手順: https://www.sfz.tools/sfizz/development/build/ 。

```sh
git clone --recursive --branch 1.2.3 https://github.com/sfztools/sfizz.git
cmake -S sfizz -B sfizz/build -DCMAKE_BUILD_TYPE=Release -DSFIZZ_SHARED=ON -DSFIZZ_JACK=OFF -DSFIZZ_RENDER=OFF
cmake --build sfizz/build --config Release -j 2
find sfizz/build -name 'libsfizz*.dylib'
```

`bank.example.json` を別名でコピーし、実際のSFZへのパスを設定する（例は架空パスであり音源同梱ではない）。GM program 48の弦などを指定して実験する。

```sh
python live.py --soundfont /path/to/gm.sf2 --bank /path/to/my-bank.json --sfizz-lib /path/to/libsfizz.dylib --programs 48 32 60 --quality balanced
python smoke_audio_bank.py --sfizz-lib /path/to/libsfizz.dylib
```

--programs の選択楽器だけを読み込む。未指定プログラム（ドラム含む）はSF2を使用。全音色にSFZがあればSF2不要。--max-sfz は既定3。コールバック負荷・クリッピング回数を確認。sfizzビルドと音声出力は未実機検証。詳細は [音響設計](../../docs/AUDIO_QUALITY.md)。

## 自動奏法・演奏表現

bank.example.json の keyswitches は説明用の仮番号であり、特定の実音源に対応しない。実際のSFZを確認して sw_last（ラッチ式）キーと playable 範囲、default_style を指定する。CC1/11 の対応を確認した音源だけ expression_cc に設定する。未指定SFZは通常奏法、SF2は音価・アクセントによる近似。対応する実音源では長さ・前後の旋律・エネルギー・アーティキュレーションから staccato/pizzicato/legato 等を選択。チャンネルに別の音が鳴っている間は切り替えを保留。ドラム・確定音の音符データは変更しない。表現CCは最大10Hzで平滑化する。balanced/cinematic は共有の短いステレオルーム（映画音楽のホールを保証しない）を使う。Lightは共有ルームなし。ログに要求奏法・切替実績・保留数を記録。実サンプルでの聴感・ネイティブ動作は要検証。

## 楽器編成と直接旋律

--ensemble compact/chamber/orchestral/electronic、または --programs で3〜8楽器を選択。先頭3つは補助生成のlead/bass/comp、それ以降はAIが生成した時だけ鳴る。重ねて厚みを偽装しない。大編成は負荷評価用で、標準はcompact。--direct-program 73 等を明示した場合のみMキーで旋律モード。右手の水平位置が半音単位の音高、右打点が発音、左手はスネア。カメラ無しでは[/]で音高、SPACEで発音。生成器と別の楽器番号・チャンネルを使用し、明示入力を伴奏生成と競合させない。過去の直接音は文脈へ含める。調性の推定は行わず、直接音はクロマチック。持続・鼻歌・自然な旋律描画は未実装。

同じMIDIを音源だけ変えて比較（モデルやカメラ不要）:

```sh
python render_playing.py auditions/first.mid --soundfont /path/to/gm.sf2 --bank /path/to/bank.json --sfizz-lib /path/to/libsfizz.dylib --compare --quality balanced
```

同じ音符時刻・音高・音価・velocityでSF2/SFZを逐次レンダリング。実音域に入らない場合はエラーを報告し、勝手に変更しない。--adapt（比較なし）で生成音の音域・奏法近似を許可する。WAVとJSONにロード時間、レンダー時間、処理速度、音声ピーク、奏法要求と実切替数を記録。オフライン速度はライブ負荷を保証しない。

## 身体認識と終結

--motion full（標準）/lite/heavy、--camera-height 720（標準）/480/1080、--no-hands。身体33点と両手各21点、手首対応付け、指の開き具合の適応平滑化。手が認識できる場合は旋律入力に人差し指先を使用。両手を開き胸付近で内側に収めて終結準備、両手を閉じてカットオフ。手が消えるだけでは終わらない。E準備/取消、Xカットオフ、R即時リセット。Composition Directorは長さを固定せず主題記憶と変奏を行う。操作閾値、推論負荷、実際の自然さは要実機検証。[仕様](../../docs/MOTION_COMPOSITION.md)。

## 統合機能版の確認

Sessionによる終了・取消・再開の状態遷移、次小節の先読みと演奏済み記憶を分離。補助エンジンは推定調性と直前旋律に合わせる。認識、実際の音質、負荷の評価は別工程。設計レビューと受入項目は [REVIEW_PHASE1_4.md](../../docs/REVIEW_PHASE1_4.md)。

## 追加の演奏表現・試聴

--direct-program を明示した場合、auto中に右手の親指と人差し指を一定時間つまみ、右打点を行うと旋律入力に切り替わる。手を離すと元の指揮/ドラムへ戻る。C/Mによる明示モードが優先。しきい値は実機で調整する。モデルと補助生成に主旋律・低音・和声・色彩の役割別オーケストレーションを適用。楽器に応じた音域と同時発音上限、旋律の保護、低エネルギーでの装飾抑制を行う。追加の音符を複製して厚みを出すことはしない。

```sh
python audition_form.py --bars 16 --seed 42 --ensemble orchestral --output auditions/form16 --soundfont /path/to/gm.sf2
```
SoundFont指定なしでMIDI/JSONのみ。これは補助生成の長期構成確認で、学習済みモデルの音楽品質とは区別する。

## カメラ選択・Motion Expression

`python live.py --list-cameras` は音源なしで、読み取り可能なカメラ番号と取得解像度を表示する。通常起動では --camera を省略するとプレビュー選択画面（N/P切替、Enter決定、Esc取消）が表示される。--camera 0 等で直接指定できる。--camera-scan で探索する番号の範囲を変えられる。OS/バックエンドによって番号が変わる。機器名はmacOS AVFoundation、Windows MSMF、Linux V4L2で取得し、対応バックエンドを指定して開く。名前取得不能時は番号のみ。永続IDは未対応。演奏中のカメラ変更は行わない。

新しいMotion Expressionは肩の位置・幅・傾きを基準に手の相対軌跡を読み取り、速度、動きの活発さ、鋭さ、開き、位置を別々の指標にする。energy/register/density/flow/articulation/tensionへ時間平滑化して反映。BPMは指揮・カウントのまま、swingも明示指定のまま。直接打撃の直後は短時間だけ意図の更新を保留する（軌跡の観測は継続）。通常の指揮の打点では表現推定を停止しない。旋律ピンチ・終結動作・追跡欠落時は推定を保留し、再認識後も短時間待つ。打撃検出にも身体相対の下方向軸を利用する。--basic-expressionで旧マッピングと比較可能。D/F密度、B/N滑らかさをデバッグ調整。実機ではジェスチャー閾値やフィルタ、音楽的な印象との対応を評価する。カメラ映像を保存しない。

### カメラ名の表示

既存venvでは `python -m pip install -r requirements-live.txt` を再実行。起動時の選択画面・ターミナル一覧・演奏中HUDに機器名を表示する。非ASCII名はOpenCV描画フォント制約のためウィンドウタイトルとターミナルに原文を表示し、映像内では案内を表示。ウィンドウタイトルはバックエンド依存。macOSはOpenCV 4.11のAVFoundation列挙（video+muxed、uniqueID順）に合わせ、Windows/Linuxはcv2-enumerate-camerasで同じバックエンドを指定する。カメラの実際の対応は実機確認が必要。名前が取れない場合は数値表示へ戻る。演奏中切替は未実装。機器のuniqueIDは保存しない。

## 拍追従の試作
通常の指揮打点を拍グリッドと比較し、連続した妥当な打点から位相誤差と拍間隔を推定。65ms先より後の予約済み生成音とフレーズ境界を最大0.88–1.14倍の時間伸縮で追従させる。直接音の発音・解放は動かさない。終了着地も更新済み拍を参照。--fixed-phrase-tempo で従来比較。4/4のまま、拍子認識・フェルマータ・実機遅延測定は未実装。
## 片手・感度・主題・編成
肩が認識できていれば片手の打撃と一部表現軸を維持。両手が必要な開始・終了準備はそのまま。片手時は広がりを推測せずenergyを保持、認識手数の変化時は軌跡をリセット。--motion-sensitivity .5〜2 は手動の個人感度。主題候補を旋律間隔・リズム・音域・直接音に基づいて評価。補助生成時も既存の和声の音名を利用し、強い表現のとき追加楽器へ独立した短い声部を入れる。新規音源のロードは演奏中に行わない。自動キャリブレーション、奥行き・回転、完全な和声計画は未実装。
## 任意の演奏記録
`python live.py --soundfont /path/to/gm.sf2 --record auditions/take01` で実際にスケジューラから送出されたnote on/offを記録し、終了時にMIDIとJSONを保存する。直接演奏はJSON上でlocked、生成音はfalse。カットオフや再打撃で短くなった音価を反映し、未発音予約は含めない。音符時刻はPortAudioの予定DAC時刻であって実測音声ではない。意図値も5Hzで別クロックに記録。MIDIは実時間を固定120BPMで符号化、実際のテンポマップ、SFZキー切替・CC・WAV・カメラ映像、完全な再現は対象外。JSONはread_recordingで再読込可能。--recordなしでは記録しない。
## 自動可動域調整・和声先読み
STANDBY中にKを押して3秒間、無理のない範囲で両手を動かす。十分なサンプルから90パーセンタイルの動作半径に応じた感度を算出。不足時は既存値維持。校正中は開始・打撃を抑止し、両手を下ろして再準備。映像・個人座標は保存しない。和声計画は調性推定が安定した場合のみ、最大8個の2拍区間の候補を直近の和声・主題・意図から選択、モデルの低音・和声音高に弱い確率誘導。固定進行・強制和音ではない。実機・聴感未確認。
## Tempo Assist（標準 .75）
テンポ判断をController内のTempoAssistに一本化。デッドバンド・連続同方向の変化・中央値・変化幅制限で不規則な打点を吸収。単発の早い打点や抜けを倍速/半速の指示にしない。打点がなくなっても最後の確定BPMを維持。画面のlocked/listening/following/holdingで状態を表示。--tempo-assist 0〜1で補助強度（0でも安全上の最小補助あり）。位相誤差をそのままテンポに積分せず、未来の拍を確定BPMへ合わせる。数値・反応性は実機調整対象。
## 空間表現の試作
MediaPipeの相対zから手の前後方向の代理量（presence）、肘の伸びと肩幅、手ランドマークから手のひら法線の見え方を取得。前後はCC11の小さな補助、肘の伸びはenergy、手の向きは奏法の弱い誘導に利用。単眼カメラによる絶対距離/回転角は保証しない。欠落した軸を捏造せず、テンポには反映しない。
## Fermata（試作）
演奏中Vで保持/再開。65ms先から生成音の新規発音と解放の予約を保留し、再開時に音楽時間をずらす。直接演奏は通常どおり、カットオフで保留予約も破棄。発音中のサンプルが実際に持続するかは音源・奏法に依存。--gesture-fermata は任意の試験設定。胸付近で左指pinchを0.45秒、右手を開いて保持、左指を明示的に開いて再開。通常の静止/遮蔽だけで保持・解除しない。開始/終結が優先。フレーズ末尾65ms以内は誤動作防止のため保持要求を受けない。実機操作感未検証。
Tempo Assistの追加レビュー: 確定BPMが同一なら短くなった最終拍を繰り返し伸縮しない。3回連続した周期整合・同方向の位相ずれのみ、最大拍長4%の位相補正を2拍に分散し、それ以降の周期を変えない。後の主題再現は、音域が収まる追加楽器に受け渡し、同時に主旋律が競合する発音を抑える。
## 実機フィードバック対応：共通リズムとガイドUI（最新版優先）

標準は `--tempo-mode fixed`。4打の中央値から整数BPMを確定し、その周期で次拍に開始。演奏中の指揮・+/-では変更しない。 `--tempo-mode follow` または待機中Tで従来のTempo Assistを有効化（整数BPM）。待機中Yで drums auto/manual/off を変更、起動時 `--drums auto` が標準。autoは4/4の基礎キック・スネア・ハイハットをエネルギーと密度に応じて鳴らす。手動打撃は次の発音可能な16分グリッド位置へ補助し、同じ楽器・同じ拍位置の自動打撃を置換。旋律直接入力は即時のまま。Fermata中のグリッド打撃は保留時間中に新規発音させない。生成音の開始時刻も16分グリッドに合わせる（--free-generated-timingで比較）。Gのスウィングは明示設定。打撃時刻は検出直後ではなく次の位置へ待つため遅延が発生する。カメラ映像上の構え・打撃の円は目安であり、判定は既存の下向き速度・減速を利用する。下部パネルに4拍・カウント・BPM・状態・操作を表示、Zで詳細を切替。カメラの骨格を覆わない。実際の操作感、画面サイズ、打撃遅延、音楽のグルーヴは再試験が必要。

レビュー追補: Fixedのautoでは左手姿勢による指揮役割への自動切替を無効化（右打撃はキック）。標準は4打開始のみ、旧左手開始は --left-cue で有効化。現在の演奏役割に応じたガイド表示、再準備指示、拍内進行、カウント点灯、出力バッファを考慮した手動打撃の先読みを追加。音源再生の正確さは実機要確認。

## カメラ起動エラー対策（実機報告）
名前列挙可能な環境では選択前に全カメラを開閉しない。起動直後の空フレームは最大8回読み取り、要求解像度で失敗したら解像度未指定で再接続する。選択画面で失敗してもRで再試行、N/Pで他の機器へ、Escで中止できる。`--camera 0 --camera-height 480` で選択画面を省略して診断可能。OS側のカメラ権限や他アプリの利用状況は実機で確認する。読み取り自体のブロックはOS/バックエンドに依存するため厳密なタイムアウトは保証しない。

## 開始操作の簡略化（実機フィードバック）
両手をREADYの円へ入れて約0.25秒保持。以降は左手を楽にしてよい。右手をLIFT線より上へ上げ、TAP線より下へ下ろす往復を4回。速度や急停止を要求しない。中央値で整数BPMを決定し次拍開始。短い追跡欠落は1秒の猶予、準備は20秒、2.5秒以上間が空いたカウントは準備完了へ戻してやり直せる。4打確定後は手を下ろしても開始。円は肩幅比例で距離に応じて拡縮し、線も同じ身体座標を使用。Aで準備、Spaceでテンポ入力（カメラありでも利用可）。開始用のみに適用し、演奏中打撃やリズム量子化は変更なし。実機閾値は再検証が必要。

## 開始操作の再改善（最新）
READY後は手を任意の高さで軽く4回上下。相対変位（肩幅の8.5%下降、6.5%上昇）を判定し、詳細手認識があるときは手首と人差し指の中点、なければ姿勢手首を使う。認識ソース変更・座標ジャンプは再基準化する。タイムアウトによるARMED/COUNT_INの解除を廃止、Rで明示取消。認識できたカウントは追跡途絶や長い間隔でも維持し、BPMは有効間隔の中央値（有効値なしの場合は設定値）。カウント中は動く点と次の相対閾値、認識状態、進捗を表示。Space4回は待機から直接、Enterは設定BPMで次拍から開始。起動前無音は維持。身体操作の実機精度は再評価対象。
## Coherent Composer（実機での音楽品質フィードバック後）
標準は統一作曲器。1演奏の調性、和声、低音、伴奏、主旋律の履歴を一つのComposerが管理し、AI出力は主旋律のリズムと音程輪郭の提案として再構成する。AIの遅延・欠落時も同じ作曲器が継続する。自動ドラムは共通拍グリッドを維持。--legacy-composer は旧方式との比較。--seed で再現可能、未指定時は演奏ごとに新しいseedをログへ記録。音楽的品質・遅延は実機試聴対象。
試聴: `python audition_coherent.py --bars 8 --seed 42 --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/coherent-rule` と、同じ設定に `--ai --output auditions/coherent-ai` を加えたものを比較。WAV・MIDI・JSONを出力。オフラインAIではリアルタイム締切を課さない。ライブは発音予約を240–320ms先読みし、CPU推論のスレッド数を標準2へ制限（--ai-threads）。実測による最適化は別途。
## Adaptive Composerの聴感評価（カメラ不要）
`python audition_adaptive.py --bars 24 --curve expansive --seed 42 --ai --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/adaptive-ai`。`--ai`なしで作曲器単体、`--baseline`で旧Coherent。`--curve intimate/rhythmic/suspended`で独立した入力軌跡を比較。`--open-ended`で試聴用の明示終結を無効化。ライブ標準はまだ変更しない。

AIの既定生成窓は2小節（--ai-window 1/2/4）、--static-mixでCC11/パンを無効にできる。旧baselineは従来の静的ミックス。
旋律接続改善版は同じ audition_adaptive.py で標準有効。`--fragmented` で直前のAdaptiveと同一条件比較。出力JSONにmelody_metricsを保存。まず16小節程度で評価し、楽曲の長期構成は24小節以上で評価。

旋律単体の試聴は `python audition_melody.py --bars 12 --phrase-bars 6 --seed 42 --ai --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/melody-ai`。ライブ版の変更なし。詳細は ../../docs/MELODY_PHRASE.md。

## 低遅延Neural Live（比較モード）
`python live.py --neural-live --bars 2 --soundfont ~/movato-sounds/generaluser.sf2 --ensemble chamber`。品質Directorではなく1回の多楽器推論、次境界までの締切を守る。ログにneural_inferenceとphrase source（model/bridge/fallback）。bridgeは前の生成素材を再使用、直接音は繰り返さない。実機性能未確認。
性能計測: `python benchmark_inference.py --device cpu --threads 2` と `python benchmark_live_neural.py --device cpu --threads 2 --bpm 108 --windows 6`。後者は同じworkerで履歴付きdeadlineを計測（実音声/カメラなし）。MPS比較可能。