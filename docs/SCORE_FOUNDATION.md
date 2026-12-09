# 楽譜ベースの音楽生成基盤（2026-12-10）

実機試聴の拍節・音価・小節構造の指摘に対応。既存の秒ベースEventは音響スケジューラとの境界に残し、新規作曲は整数tick（960 PPQ）で行う。既存Coherent/Adaptive/Phrase/liveは比較用として維持。

## Phase 01 / Musical Time & Score Core
Score, Meter, TempoMap, Voice, Symbol。拍位置、強弱の階層、音価・休符・タイ・声部・発音意図を保持。小節ごとに完全な充足を検証。小節線を越える持続音は分割して同音の明示タイとして表現。音価と演奏gateを分離。現時点の拍子は2/4、3/4、4/4のみ。三連符、複合拍子、拍子変更、実時間入力の楽譜変換は未対応。

## Phase 02 / Metrical Rhythm
拍節階層に沿った小節内候補探索、音価・休符・反復・終止のリズム。標準では意図不明の小節またぎ・弱位置から強位置への持続を避け、任意のシンコペーションは明示。これは初期の規範的な生成プロファイルで、他ジャンルへ強制しない。タイは基盤実装、生成器からの小節をまたぐタイは後段。メトロノームは診断用でライブとは別。

## 試聴
`python audition_score.py --bars 8 --bpm 108 --seed 42 --soundfont ~/movato-sounds/generaluser.sf2 --output auditions/score-rhythm`
通常MIDI/WAV、メトロノーム付きMIDI/WAV、MusicXML、JSONを出力。MusicXMLをMuseScore等で確認できる（表示確認は未実施）。--meter 2/3/4、--density、--flow、--rest、--syncopation 0–1。音楽性は試聴で評価する。自動テストは構造検証。
