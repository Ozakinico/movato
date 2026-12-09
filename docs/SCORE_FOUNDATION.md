# 楽譜ベースの音楽生成基盤（2026-12-10）

実機試聴の拍節・音価・小節構造の指摘に対応。既存の秒ベースEventは音響スケジューラとの境界に残し、新規作曲は整数tick（960 PPQ）で行う。既存Coherent/Adaptive/Phrase/liveは比較用として維持。

## Phase 01 / Musical Time & Score Core
Score, Meter, TempoMap, Voice, Symbol。拍位置、強弱の階層、音価・休符・タイ・声部・発音意図を保持。小節ごとに完全な充足を検証。小節線を越える持続音は分割して同音の明示タイとして表現。音価と演奏gateを分離。現時点の拍子は2/4、3/4、4/4のみ。三連符、複合拍子、拍子変更、実時間入力の楽譜変換は未対応。

## Phase 02 / Metrical Rhythm
拍節階層に沿った小節内候補探索、音価・休符・反復・終止のリズム。標準では意図不明の小節またぎ・弱位置から強位置への持続を避け、任意のシンコペーションは明示。これは初期の規範的な生成プロファイルで、他ジャンルへ強制しない。タイは基盤実装、生成器からの小節をまたぐタイは後段。メトロノームは診断用でライブとは別。

## 試聴
`python audition_score.py --bars 8 --bpm 108 --seed 42 --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/score-rhythm`
通常MIDI/WAV、メトロノーム付きMIDI/WAV、MusicXML、JSONを出力。MusicXMLをMuseScore等で確認できる（表示確認は未実施）。--meter 2/3/4、--density、--flow、--rest、--syncopation 0–1。音楽性は試聴で評価する。自動テストは構造検証。

## Phase 03–05 / 調性・旋律・和声・楽節の初期試作
`tonal_score.py` は楽譜リズムを確定した上で、複数の機能和声候補を楽節単位で生成し、旋律候補と合わせて選択する。初期は1小節1和音、長調/短調、短調の長三和音V、前半の半終止・後半のV–Iと主音終結（全ての楽曲に強制しない評価用構成）。強位置・長音・終止は和声音を優先し、弱位置の経過音・刺繍音は前後和声音への順次進行を必須とする。低音と二つの内声は独立チャンネルで完全三和音・音域順・移動量を評価。高度な対位法、転回形、転調、掛留/倚音、可変和声リズム、複数楽節の主題記憶、AI、ライブ統合は未完了。Phase 03–05の受入ではなく初期実装。

`--stage melody` は旋律のみ、`--stage harmony` は同じ旋律＋三声伴奏。`--key C --mode major`、`--program 0`。同じseedと条件では両者の旋律は完全一致する。シンコペーションは明示タイで記譜し発音は一回。

調号は有効な長短調へ正規化し、MIDI/MusicXMLの両方で同じ調号を出力する。note-offは整数tickに丸めてからテンポマップを適用する。
## 期待と和声リズム（v2）
`expectation.py` は調性上の傾向、跳躍後の回復、拍節・和声・実現済み動機に基づく手設計の条件付き分布。期待度は聴取者の測定値ではない。`expectant_score.py` は小節リズムを先に確定し、複数の和声リズム（小節内の強拍境界に限る）と旋律を合同評価。明示的な終止と非和声音の準備・解決を保持。AIの実素材の音程遷移は弱い候補priorとして使用可能、採用による選択の変化を記録する。既存試聴を比較用に保持。

## 声部進行・グルーヴ・編曲（初期）
`score_voiceleading.py`: 実際の主旋律を考慮した3声の経路探索、完全三和音、声部交差回避、平行5/8度と導音解決の評価。`score_groove.py`: 楽譜を書き換えず共通スウィング写像、役割別の小さな発音偏差、アクセント、CC11。クリックは元の拍を保持。`score_arrangement.py`: 同一主旋律のまま、楽節の表現強度と推進力に応じた持続/分散/パルス、主旋律受け渡し、条件付き対旋律・色彩。これは対位法・全楽器の奏法を完成させたものではない。発音・音色・聴感は試聴で確認。

## v2 試聴セットとAI・身体表現の試験接続
`python audition_score_v2.py --bars 12 --seed 42 --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/score-v2` で melody/harmony/groove/ensemble を出力。同一楽譜の主旋律を全段階で保持（編成では楽器受け渡し）。--stage で単独出力、baselineで旧Score。--curve steady/gentle/expansive/rhythmic は評価用入力。--novelty, --tension, --drive, --depth, --swing, --push で独立比較。--ai は実Anticipatoryを小節窓で推論し、音程遷移の弱い提案priorを合同探索へ渡す。AIによる旋律選択の変化を比較記録するが、モデルの生成物や楽曲構成を丸ごと採用しない。--controls は既存--record JSONのPERFORMING制御軌跡を指定小節数へ正規化し、各小節の密度/flow/強弱/緊張に反映する。テンポ固定、直接入力再演奏・サンプル同期なし。ライブ標準は旧版のまま、次に低遅延先読み/記憶の実機検証が必要。

## Score v3 / 動機と楽節の個性
試聴でv2は拍節を維持できたが均質で面白みに乏しいと評価。拍節の合法な小さなリズムセルを候補生成し、主題の冒頭を再現、応答・展開・対比・終止を別々に設計する。複数の楽節候補を音価の対比、実現した音程動機、和声機能、輪郭で比較する。単純な密度増加を目的にしない。`score_interlock` は実際の主旋律の発音位置を参照し、低音の拍の支え、内声の持続、弱位置の応答を分担する。タイ・休符・楽譜は保持。`python audition_score_v3.py --bars 12 --seed 42 --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/score-v3`。`--previous`で同一入力のv2、`--character` 0–1、`--candidates` 1–6。JSONに候補/リズム診断を保存。新しい音楽的品質の聴感評価は未実施、ライブ標準は変更なし。