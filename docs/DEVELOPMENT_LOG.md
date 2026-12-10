# Embedded engine development log

2026-12-09 JST

ユーザー評価: v0.1の3音源はテンション差が小さい。持続する背景音が強く、energeticで声部が混雑する。

## 実装→レビュー→修正の記録

このログは実際の作業だけを記録する。10回を目標とするが、未実施の反復を完了扱いにしない。

1. 上流API・ライセンスの確認。MIDI-GPTのコードと重みを区別し、重みは本人承認後にのみ使用。MusicLangのライセンスは対象commitのBSD 2-Clauseを採用。
2. Anticipatoryのサンプリングソースを取り込み。無限に近い反復を防ぐため生成イベント数の上限を追加し、最初の制御音がクリップされる処理を修正。学習済み重みは取得していない。
3. MIDI-GPTのpitch/rhythm制御関数の抽出。モデル本体は任意のローカルライブラリとして別経路にし、非商用重みを必須依存にしない。
4. 共通音符表現と編曲を設計。明示入力のコピーを除外し、長い背景音・低音域の衝突・過剰な同時発音を抑える。MusicLangを参考にした独自の半音ベース評価。
5. MIDI I/OとSoundFontレンダリングを分離。生のモデル出力と編曲後の比較、JSONログを実装。モデルのテンポとMIDIメタデータの違いを記録。

以上は初回のコード実装・静的レビューの作業記録であり、独立した10サイクルの完了を意味しない。次回以降は実行・テスト・修正の結果を追記する。

## 2回目のレビューと修正

- 入力がgeneratorだと編曲時の2回目の走査で消える不具合を修正。
- 元の音と移調後の音の重複を再チェック。8ms以下の重複もMIDI同音判定では除去。
- MIDIの同program・同pitch重複は曖昧に変換せず拒否。元のチャンネル構成を失う制約を明記。
- Eventの整数型、BPMの有限性、seed範囲を検証。モデルの実際のrevisionをログに残す。
- 入力の長いフレーズが初期コンテキストを圧迫するため上限を設定。追加4テストを登録。

実行結果はまだ未確認。これは1回の静的レビュー・修正サイクルとして記録する。

## 3回目のレビューと修正（自動検証）

- Mac/Linuxの単体テスト・構文検査をGitHub Actionsに分離。推論の検証は明示トリガーのスモークテストのみとし、毎回モデルを取得しない。
- CI権限をcontents:readに限定。実行結果は別途確認する。

## 4回目のレビューと修正（生成時の制御）

- 3回目のCI: Mac/Linuxのunit-tests成功。ローカルLinux Pythonでも同一blobの15テスト成功。モデルsmokeはまだskip。
- Anticipatoryの元コードで時間・音価slotにRESTが残る問題を修正。不正な全マスク時は明示エラーにする。
- MIDI-GPTのpitch shapeとrhythm gridを実際のモデルlogitへ導入。時間、音価、音域のsoft guidanceを生成過程に適用し、任意で楽器・音階のhard maskを指定できる。rawは誘導を無効にする。
- 音符を増やすことだけをテンション制御とせず、発音位置・音価・音域を別の軸に分ける。音質そのものは要試聴。
- 追加3テスト。実モデルsmokeをこのコミットで起動する。

## 5回目のレビューと修正（複数モデルの共通音楽データ）

- 単一トラックだけでは目的を満たさないため、MIDI-GPTのScore/Track/Bar/NoteとTrackPromptに合わせ、複数楽器を順次生成して既存トラックを文脈にする処理を追加。
- Anticipatoryの生成声部を固定文脈としてMIDI-GPTが伴奏を補うhybrid実験経路を追加。学習済み重みはライセンス承認後のみ。モデルAPIの実機検証は未完了。
- 生成トラックだけを回収し元の確定入力とは独立して保持。秒→小節内tick変換はモデル向けコピーのみ、ドラム文脈は今回は対象外。追加3テスト。

## 6回目のレビューと修正（実モデル読み込み）

- [4回目の実モデルCI](https://github.com/Ozakinico/movato/actions/runs/48142754815) は依存導入成功、Mac/Linux単体テスト成功、モデル取得に失敗。公式Smallリポジトリにsafetensorsがないことを確認。
- Stanford公式モデルのcommit 290d400b909bdea061c4f364826c5dadb5ad95ba に固定し、torch 2.6 weights_only=True / trust_remote_code=False で公式PyTorch重みを読み込む。モデル変換サービスへ依存しない。ログにrevisionを保存。
- 実モデルの再テストを起動する。

## 7回目のレビューと修正（主旋律と伴奏の整理）

- 時系列順だけで音を採用すると先に長い背景音が入り、主旋律が削られ得るため、旋律候補→ベース→その他→背景音の優先順に変更。元の確定入力は常に最優先。
- 同時発音数の過大評価（時間が異なる交差音も一律に数えていた）をsweep lineによる実際のピークに修正。背景音の音量・最大同時数を抑える。
- 原音と編曲後の診断指標をJSONに追加。意図的な不協和を一律禁止せず、生成された伴奏のみを調整する。
- 追加3テスト。音質改善の判断は試聴待ち。

## 8回目のレビューと修正（演奏表現・グルーヴ）

- 密度を増やすだけのenergy制御を避け、独立した演奏表現層で拍アクセント・フレーズの強弱を生成。モデルが持つ発音タイミングをデフォルトで保存する。
- swingを明示した時だけ、裏拍の微細な遅れを付加。同音重複や低音域の衝突を増やす移動を拒否し、確定入力には一切変更を加えない。
- 追加5テスト。実際のテンション差、音楽としての自然さは試聴が必要。

## 9回目のレビューと修正（一括比較・音響診断）

- 試聴比較のたびに同じモデルを読み込む非効率を解消。compare.pyで同一seedの3種類を一括出力し、same-sourceモードで編曲効果だけも切り分ける。
- MIDI/JSON/WAV出力を共通化。一定のSoundFontゲインでWAVを比較し、PCM16のpeak・RMS・クリッピング率を記録する。音量を個別に正規化して差を消さない。
- 音声レンダリング失敗時もMIDI/JSONを保存する。追加2テスト。

### 10. Real inference review: cache and density controls
- The actual pinned Stanford model completed the Linux smoke test ([run 48143393604](https://github.com/Ozakinico/movato/actions/runs/48143393604)): 3 seconds of music, 172.47 seconds CPU generation, 34.60 seconds load, 99 raw notes -> 22 arranged notes. This was a real checkpoint, not a heuristic substitute.
- Review: generation is not realtime-ready, and removing that many notes after sampling suggests controlling congestion inside decoding instead. Added exact-prefix KV reuse with invalidation on history rebase, optional --no-cache, active duplicate/pitched-polyphony and onset limits for non-raw profiles, and four optional torch tests. These are hypotheses, not yet listening-validated improvements.
- The tenth pass includes code and a static review; a new model smoke and regression run must establish its measured latency and output quality. Prior nine passes and successful prior inference are recorded separately; ten auditory evaluations were not performed.

## Phase 1–4 横断実装（ユーザー依頼）

- 直前のrun 48145024049: Linux/macOS 31件成功、各4件torch依存テストskip。実モデル3秒生成4.975秒、51 raw →43 arranged、モデルロード24.266秒。以前の172.47秒と比べ約34.7倍だが密度制御も変わっており同一生成速度比較ではない。
- 指揮の準備＋左打点、右4打、演奏中のテンポ推定、役割ゲート、追跡喪失時の扱いを追加。
- engine2内蔵モデルとSoundFont/PortAudioを接続。生成をワーカーに分離し、遅延時のfallbackを明示。過去のフレーズと直接打撃を最大6秒の文脈として生成に渡す。
- レビュー: 過去音符の時刻がoriginへ誤加算されていたため修正、直接音の即時発音と再打撃のnote-off、古いモデル結果の破棄、長い履歴の上限、キーボードの独立制御、推論エラー時の再試行間隔を整備。
- 15件のライブ制御・スケジューラのテストコードと実モデル継続生成スモークを追加。実行結果はGitHub Actionsで確認する。Mac実機・試聴・連続演奏は未検証。

## 音源アーキテクチャ更新

軽量性を第一優先、映画音楽の厚み・質感を音響目標とするユーザー指示を反映。FluidSynth維持、sfizz 1.2.3 C APIを利用する任意SFZバンク、選択楽器だけロード、発音数・preload予算、stereo gain/pan、float混合、callback計測を追加。SFZの実行はネイティブライブラリを別途用意する必要がある。音源サンプルは取得・同梱していない。4件の単体テストと、合成テストWAVを使用する任意ネイティブsmokeを追加。音質・CPU/RAM実測は未検証。

## 自動奏法と共有音響

SFZのキー番号を固定せず、manifestにラッチ式sw_last・演奏音域・対応CCを宣言する方式に決定。音符長・前後関係・楽器特性・意図から奏法を選択、ポリフォニー中の切替を保留、確定入力保護。SF2は近似、SFZは対応音源が必要。10Hz平滑化CC、選択音域へのオクターブ適応、共有の軽量ステレオ反射を追加。Lightでは共有ルーム無効。単体テストコード12件を追加。実音源・ネイティブ実行・音質・負荷の実測は未確認。

## 編成・直接旋律・同一音符の試聴

3〜8楽器の編成選択と4つの任意プリセット、別programの直接旋律入力（クロマチック水平位置＋打点）、音域適応後の実スケジュール音を生成文脈へ反映する処理、同一音符のSF2/SFZ逐次WAVレンダリングと計測を追加。Light標準維持。直接旋律はオプションであり、確定音の補完精度・操作感は未実測。5件のテストとCIでのNumPyルームテスト実行を追加。

## Motion & open-ended composition

Pose Full、両手詳細認識、720p要求、適応フィルタ、推論時間表示。Composition Directorに固定長なしの主題記憶・変奏・再現・調性推定を実装し、モデルの未来条件とfallbackに利用。両手の開き・内側への収束・閉じによる終結準備/カットオフ、E/X操作、準備取消・リリース処理を追加。9件のテストコード。実機精度・負荷・聴感は未検証。詳細 docs/MOTION_COMPOSITION.md。

Review follow-up: require sustained open posture before gathering; schedule transition at next beat (not an immediate reset); allow quick cutoff to cancel even pending landing. Add soft tonal prior, model smoke with actual thematic control notes, and 2 scheduler regression tests. Model smoke and hardware verification are separate.

## 初期機能の正式化（機能実装・レビュー）

Sessionを独立させ、終了準備/カットオフ/取消/無音復帰を状態管理。Plannerの演奏済みコミット、モデル世代無効化、直接入力の記憶、Directorの最大2主題・調性ヒステリシス、GM楽器分類の修正を追加。7件のセッション回帰テスト。負荷最適化・実機品質判定は行わない。

横断レビュー修正: 次フレーズ先読みを保持しつつ演奏済み記憶を分離。終結の拍位相を現在音から取得。取消時の直接入力保持、古い生成結果の有効期限、補助生成の調性・直前旋律への同期、再開時CC初期化、回帰テストを追加。設計レビューは REVIEW_PHASE1_4.md。負荷最適化は保留。

## Phase 1–4 改善・再レビュー

役割別のオーケストレーションと音域・旋律保護、主題のリズム変奏、低信頼キーの解除、pinchによる任意直接旋律ゲート、先読み境界での終結文脈修正、長期構成試聴用MIDI/JSONを追加。実機聴感・モデル連続速度は未評価。再レビューは REVIEW_PHASE1_4.md に追記。

再レビュー追補: スウィング後の生成音の境界保護、確定音の範囲エラー、明示モード優先のHUD表示、2件の回帰テストを追加。直前CIで96成功/4skip（各OS）とMIDI出力成功を確認。
## Motion Expression・カメラ選択
身体相対軌跡、速度、鋭さ、活動量と姿勢から複数表現軸を推定し、モデル・補助生成・編曲・奏法に接続。カメラ探索・プレビュー選択・直接番号指定。明示操作と認識欠落時は保留。10件の単体テストコード。実機精度・カメラ一覧・音質は未確認。
レビュー修正: 頻繁な通常指揮で表現推定が停止し続ける問題を解消する設計に変更。直接音のみ短い更新保留、打撃軸の身体相対化、選択画面の取消・取得失敗処理、4件のテストを追加。実機での調整は未実施。
## カメラ名表示
macOS/Windows/Linuxのカメラメタデータをバックエンドに対応させて取得するコード、プレビュー/一覧/HUD/ログの表示、5件のモックテストを追加。名前が不明の場合は番号で利用可。実機未検証。今回のコード変更はカメラ名表示関連のみ。
## 指揮拍追従
位相と周期の推定、未発音生成イベントの有界時間伸縮、直接音の保護、Plannerと終了着地の拍グリッド連携、比較フラグ、keyboardの未定義tracked修正。5回帰テスト。実機同期精度は未確認。
片手認識継続・個人感度CLI、主題候補評価、補助生成の追加楽器（和声に基づく色彩声部）の試作と3件のテスト。
任意の演奏記録を追加。callback送出note on/off、直接入力フラグ、終了時MIDI/JSON、制御値5Hz。未発音予約を記録しない。3件の回帰テスト。
可動域校正（K、3秒、STANDBY専用）、遮蔽中の指揮役割保持、和声候補の短い先読みと低音/和声へのソフト誘導、実モデルsmokeへの和声条件、4件の回帰テスト。
Tempo Assist: 二重のテンポ推定を統合し、デッドバンド、方向の一致、中央値、変化幅制限、停止時の保持を実装。カウントインも一部の不規則さを許容。6回帰テスト。前回最終CIはMac/Linux/実モデル成功確認。
Tempo Assist初回CIの失敗1件は旧仕様の「打点欠落でperiodを消す」期待値。確定周期保持に変更し、打点証拠は消えることも検証。空間表現の相対深度・肘伸展・手のひらの向き、presence CC11接続、4件のテスト追加。
空間表現・Tempo Assist修正後のMac/Linux CI成功。Fermataを任意の明示操作として実装、生成イベントとPlannerの一時停止・再開時刻移動・直接音保護・cutoff取消、5件の回帰テスト。
追加レビュー: 安定BPM時の再伸縮抑制、信頼できる位相ズレの有限補正、主題の楽器受け渡し・競合抑制。4件の回帰テスト。FermataコミットのMac/Linux単体テスト成功を確認。
実機のリズム不一致・UIに関するフィードバック対応: 固定整数BPM標準、任意追従設定、共通16分グリッド、自動ドラム、手動打撃との重複抑制、映像上の構え・打撃ガイドと独立ステータスパネル。6件の回帰テスト。
初回変更のMac/Linux CIは各161件中157成功・4skip。追加レビュー: Fixed時の右打撃の役割保護、4打開始標準化、役割別UIと拍内進行、出力バッファを考慮した量子化先読み、3件の回帰テスト。

実機報告 Camera 0 opened but returned no frame: 名前列挙時の全機器事前開閉を省略、起動空フレーム再試行、ネイティブ解像度フォールバック、選択画面の失敗・再試行・他機器切替を追加。5件のモック回帰テスト。物理カメラの再検証は未実施。

画面収録（約22秒、ARMED→STANDBY、COUNT_IN 2/4→STANDBY）を受け、専用CountStroke、ガイド座標の共有・円の肩幅比例、準備時間/遮蔽猶予、4打中央値、A/Space代替操作を実装。7件の回帰テストと既存開始確定テスト更新。映像はコミットしない。実機再検証未実施。

2回目の実機画面収録では1–2打からARMEDへの復帰が繰り返された。相対変位・手ランドマーク・認識ソース変更保護、カウント保持、動的ガイド/状態、Enter開始・Space直入力を実装。6件の追加回帰テストと既存テスト更新。実機再検証は未実施。
実機報告：AI有効時の音楽のばらつきと補助生成の単調さ。統一Composerと単旋律AI提案、調性・和声・低音・リズムの連続管理、seed変更、旧方式比較を追加。5件の構造回帰テスト。実機聴感は未評価。
追加レビュー：和声用乱数を旋律から分離し、AI提案の有無が以降の和声・低音・伴奏を変えないことを12小節で検証。複数小節の色彩時刻、先読みの拡張、CPU推論スレッド数、記録seed、オフラインA/B生成を改善。
2026-12-10: Adaptive Composition初期版、共通Form/Harmony、永続主題、動的役割、複数パートのAI素材、編成別打楽器、独立した表現曲線、オフラインA/B、8件の回帰テストを追加。聴感、Macライブ性能は未評価。

追加レビュー: 主題/応答の分離、密度に応じた主題の局所変形、補助声部の衝突・過密制約、和声解決優先、複数小節AI素材、MIDI CC11/パンと3件の回帰テストを追加。音響は試聴依存。
前半40秒の短音・旋律不足という試聴フィードバックを受け、lyric.py（主題の時間再配分、複数小節の音域目標、ビーム探索、共通音保持、タイ）、低音/内声接続、旧Adaptive比較と旋律診断を実装。4件の回帰テスト追加。音源の聴感は要評価。

D19: PhraseComposer、単旋律試聴、複数候補評価、複数AI素材、旧Adaptive主旋律抽出、MIDI/JSON/任意WAV、7回帰テスト。聴感評価と再編曲は未実施。

Phrase-first初期Linux検証（AIなし、seed42、12小節）: 旧主旋律の5半音以上23.8%/広いジグザグ35.0%に対し、新0%/0%。ただし初期新の中央値音価0.97拍、旧1.94拍で短音再発懸念。二小節のリズム配分と実際の応答音程の評価を強化し、長音比率のテストを追加。数値は魅力を保証しない。
D20: score_core, metrical_rhythm, score_export, audition_score と9件の構造テスト。整数tick、拍節、明示休符・タイ、演奏gate分離、MIDI tempo/meter、MusicXML、診断クリック、既存互換維持。実機聴感未評価。

D21: tonal_score.py、楽節単位和声候補と旋律の合同評価、弱拍非和声音の順次解決、半終止/V–I、低音＋内声2、同一旋律ソロ/和声比較。明示シンコペーションタイ、テンポ変更をまたぐ発音gate、MIDI key signature位置修正、7件のテスト。

D21検証修正: 230テスト中1件失敗（0.104msのtick丸め差）を検出。MIDI/秒イベントのnote-off計算を共通化し、1tick以内の許容差へ修正。可変テンポと調号位置のテストを追加。
D22: expectation.py / expectant_score.py、期待候補評価、関連リズム・実現音程、可変和声リズム、非和声音の解決、終止、AI音程prior比較、6テスト追加。
D23: 全体の3声ボイシング探索、共通グルーヴ写像、楽譜と演奏の分離、楽節単位の編曲・対旋律・色彩、5件の回帰テスト。
D24: 試聴suite CLI、AI小節窓、身体制御録音の各小節への試験入力、拍節に沿うタイ分割、MIDI CCとnote-on順序、楽器の音域検証、5回帰テスト。旧ライブの低遅延経路を維持。

D25: motif_score / score_character / score_interlock / audition_score_v3。合法リズムセル、主題回帰・応答、候補評価、主旋律を参照する伴奏、5テスト。
D25追加レビュー: flowをリズムセル評価に反映、冒頭動機から補完アクセント記憶、低音の内的運動、実際の楽譜を用いたv2/v3の比較診断と1回帰テスト。
D26: neural_score / score_mix / audition_neural、複数楽器生成・候補・履歴・固定旋律補完、音高保持・多声部記譜、独立CC7/10/91、ステム測定とゲイン、旧版比較、8回帰テスト。実音源と聴感は未検証。
D26追加: 固定旋律の小節窓境界を整数tickで厳密に選別、学習生成音価をgateで再短縮しない、同一譜面unmixed/mixed比較、役割別CC11、2回帰テスト。
D26追加実モデル初期検証: joint 29音/29音保持、4楽器、低音42不参加。conditioned 55音/55音保持（36音モデル）、5楽器。音高変更0。これを受け、弱い役割別音域誘導・候補の参加評価、学習済み主旋律を固定するlead-firstモードを追加。
D27: neural_director.py、役割別条件付き生成、実コミット済み音符履歴、長期主題記憶、1拍先読みと持続保持、段階別推論時間、4回帰テスト。
D27追加: 実コミット履歴は現在時刻で切り、持続は別controlとして渡す。楽器単位ステム、拍節/輪郭に基づくvelocity、locked保護、ネイティブSF2レンダー診断、2回帰テスト。
D27追加: 主旋律/低音との重複時間を用いた伴奏候補比較、役割密度・マスキング・音域のソフト評価、空低音の有界再試行、2回帰テスト。
D27追加: score JSONの復元と再ミックスCLI、楽器単位CC7/10/91編集、元ファイル保護、AIの再推論なしの制作反復、1回帰テスト。実モデルD27初回は6小節76音/76音保持、5楽器参加、CPU推論34.25秒（音楽13.33秒）。リアルタイム速度未達。
D28: GPT-2有効token限定の最後のhidden state投影、既存cache維持、compact sampling、終了時の2推論省略、deadline API、実モデルベンチと小型GPT-2同値性テスト。
D28追加: --neural-liveで単発多楽器推論、予約済み素材の条件付き予測と厳密なtarget、deadline/epoch取消、途中生成拒否、明示bridge、4テスト。
D28実測: CI 48439793658 実モデル、2小節5楽器、2seedで9.236→13.742 events/s、中央値RTF .938→.533。ネイティブSoundFontとステム検証成功。継続deadlineベンチとCI追加。