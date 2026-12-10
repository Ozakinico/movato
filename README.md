# movato

> Move as you feel. — 感じるままに、音楽をつくる。

**気持ちの良い音楽づくり**を基本とする、身体動作を用いたリアルタイム音楽創作ソフトウェア（仮称）。2026年度後期研究を起点とする新規プロジェクト。

楽器や音楽理論に詳しくない人も、指揮をする、空中でリズムを叩く、旋律を描く、自由に身体を動かすといった行為を通じて、頭の中にある音楽のイメージを形にできることを目指す。

## 基本方針

- 人間が創作の主役であり、システムは明示された意図を尊重し、指定されていない部分を補完する。
- 直接演奏・指揮・自由な身体表現を融合する。操作の意味や競合解消は検証対象とする。
- 旋律、和声、リズム、グルーヴ、編成、構成を柔軟に扱い、特定の曲調・固定パターンに閉じない。
- meloの既存エンジンは使用しない。新しい音楽生成・演奏基盤を一から設計する。
- Mac First, Cross-platform by Design. macOSを先行開発・検証環境とし、Windows対応を最初から設計に含める。
- 完成した音楽だけでなく、作る過程の心地よさ・反応性・創作主体感を重視する。

- 起動後は無音で待機し、人間の身体による開始合図で演奏を始める。

## ドキュメント

| ファイル | 内容 |
|---|---|
| [UX](docs/UX.md) | 無音待機・開始合図・制作体験 |
| [ENGINE_V0](docs/ENGINE_V0.md) | 音楽生成エンジンの初期実装仕様 |
| [CONCEPT](docs/CONCEPT.md) | 背景・コンセプト・体験原則 |
| [REQUIREMENTS](docs/REQUIREMENTS.md) | 機能要件・品質要件・初期範囲 |
| [INTERACTION](docs/INTERACTION.md) | 身体動作・操作レイヤー・競合処理 |
| [MUSIC_ENGINE](docs/MUSIC_ENGINE.md) | 独自音楽生成エンジン・AI・時間処理 |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | システム構成・技術候補・OS方針 |
| [RESEARCH](docs/RESEARCH.md) | 研究目的・仮説・評価方法・関連研究候補 |
| [ROADMAP](docs/ROADMAP.md) | 開発計画・検証ゲート |
| [DECISIONS](docs/DECISIONS.md) | 決定事項と未決事項・議論の経緯 |
| [MOTION_COMPOSITION](docs/MOTION_COMPOSITION.md) | 身体認識・楽曲構成・終結 |
| [AUDIO_QUALITY](docs/AUDIO_QUALITY.md) | 軽量性優先・映画音楽相当の音響目標・音源設計 |
| [AGENTS](AGENTS.md) | AI開発エージェントへの指示 |

## Phase 1 プロトタイプ

[実行手順・検証状況](prototype/phase1/README.md) — 無音待機、4打カウントイン、空中ドラムの技術検証用。製品版ではない。

## Phase 2 音楽生成プロトタイプ

[音楽生成v0.1の実行・試聴手順](prototype/phase1/README_music.md) — 4打で生成音楽を開始。カメラ無しのWAV/JSON試聴も可能。製品版ではない。

## Phase 2 — embedded model experiment

[実行・試聴手順](prototype/engine2/README.md): Anticipatoryの推論ソースを内蔵し、MIDI-GPTの制御処理とMusicLangの考え方を取り込んだ新しい試聴基盤。既存v0.1も維持。Linux CPUで実モデル推論成功（3秒の音楽を4.98秒で生成、最新統合版の性能は別途確認）。音質・Macの実機推論は未検証。

## Phase 1–4 統合試作

[ライブ統合版の実行手順](prototype/engine2/README_LIVE.md) — 指揮開始、カウントイン、直接演奏、SoundFont、学習済みモデルの非同期生成とフォールバック。実機試用前の実装。

## 状態

2026-12-09 JST: Phase 1のMac試用（ユーザー報告）を受けPhase 2を並行開始。生成アルゴリズム・身体連動の試作を追加。製品版エンジン、実機性能検証、先行研究との差分確定は未実施。技術候補・数値目標・評価計画は仮案であり、実測や研究指導に基づき更新する。名称・商標・ライセンスも未確定。

## Adaptive Composition 試作
[設計・評価方法](docs/ADAPTIVE_COMPOSITION.md) — 階層的構成・主題発展・機能和声・動的編曲のオフライン比較。ライブ標準は従来のCoherentのまま。

## Phrase-first melody 試作
[設計・試聴](docs/MELODY_PHRASE.md) — 4–8小節全体の旋律探索と単旋律試聴。既存Adaptive/ライブは維持。

## Score Foundation（新規楽譜基盤）
[設計・試聴](docs/SCORE_FOUNDATION.md) — 音楽時間・音価・休符・タイ・拍節に基づく生成。既存ライブは変更しない。

## Score v2（期待・グルーヴ・編曲）
`python audition_score_v2.py --bars 12 --seed 42 --output auditions/score-v2` — prototype/engine2内で実行。--soundfontでWAV、--aiでローカルAI、--controlsで記録済みの身体表現を試験入力。詳しくは[設計・試聴](docs/SCORE_FOUNDATION.md)。

## Score v3
`python audition_score_v3.py --bars 12 --seed 42 --output auditions/score-v3` — 動機・楽節候補・リズムの相互作用。--previousでv2と比較。

## Neural Score
[設計と比較試聴](docs/NEURAL_SCORE.md) — 学習済みモデル主導の複数声部生成、固定旋律補完、独立ミックス、ステム。
Neural Scoreの発展版: `python audition_neural.py --directed --bars 12 --block-bars 4 --candidates 2 --ensemble chamber --soundfont ~/movato-sounds/generaluser.sf2 --stems --output auditions/directed`。学習主旋律・低音・伴奏の条件付き生成、主題の回帰、楽器単位ステム。