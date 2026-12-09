# システムアーキテクチャ

状態: Mac先行・クロスプラットフォーム方針は決定済み。具体的なフレームワークは候補。

## 全体構成

```mermaid
flowchart TD
  Camera["カメラ・身体認識"] --> Motion["特徴量・時系列解析"]
  Motion --> Event["直接演奏イベント"]
  Motion --> Beat["ビート・指揮"]
  Motion --> Express["自由な身体表現"]
  Event --> Arbiter["意図統合・競合解消"]
  Beat --> Arbiter
  Express --> Arbiter
  Arbiter --> Gen["音楽生成コア・理論・AI"]
  Arbiter --> Sched["発音スケジューラ"]
  Gen --> Sched
  Sched --> Audio["音源・DSP・オーディオ出力"]
  Sched --> Session["演奏記録・楽曲保存"]
  Audio -. "聴いて身体動作を修正" .-> Camera
```

## コンポーネント候補

| 部分 | 技術候補 | 検証事項 |
|---|---|---|
| UI・オーディオ基盤 | C++ / JUCE | 低遅延、GUI、ライセンス、両OS |
| ビルド | CMake | 依存管理、再現性、両OS |
| 身体認識 | MediaPipe Pose / Hands | macOS arm64、Windows、推論速度、配布 |
| カメラ | OpenCVまたはプラットフォームアダプタ | FPS、遅延、許可、追跡 |
| 音楽生成 | 新規C++コア | 音符データ、モジュール性、テスト性 |
| AI試作 | Python | モデル探索、実行負荷、統合方法 |
| 音源 | MIDI、SoundFont、シンセサイザ等 | 品質、音源ライセンス、ポリフォニー |
| 保存 | 独自セッション形式、MIDI/WAV | 編集可能性、互換性、再現性 |
| 管理 | GitHub | 設計・コード・課題・履歴 |

MediaPipeのC++統合や依存ビルドを当然に成立すると仮定しない。初期検証では認識プロセスの分離も候補とし、通信・遅延を測定して統合方法を決める。Pythonは試作に用いてもリアルタイム音声コールバックには置かない。

## OS方針

Mac First, Cross-platform by Design.

macOS (Apple Silicon、Core Audio) を先行開発・研究検証環境にする。Windows (WASAPI、必要に応じASIO) は初期からコードの移植性とビルドを確認し、本格最適化・配布は後段。SwiftやAVFoundation等への不可避な依存はアダプタ内に隔離する。

音楽モデル・動作特徴量・意図統合・生成器・セッション形式をOS非依存にする。カメラ・オーディオデバイス・権限・ファイルパス・配布のみ必要な差異を扱う。macOS/WindowsのCIは早期に導入を検討する。CIでのビルド成功を実機性能の検証と混同しない。

## 実行モデル

- カメラ取得と推論: フレーム時刻を保持し、古いフレームが蓄積しない仕組みを検討。
- 動作解析: 確定・推定イベントと連続制御を出力。
- 生成ワーカー: 先読み、キャンセル可能な補完処理。
- オーディオ: リアルタイム安全なイベントキューから発音。
- UI: 認識状態、入力、生成結果、停止や音量の操作。
- セッション: イベント、生成設定、必要なログの保持。

## リポジトリ構成（将来案）

src/core, src/motion, src/interaction, src/music, src/audio, src/platform, src/ui, tests, assets を候補とする。まだコード・空ディレクトリは作成しない。外部依存の版固定、モデル・音源ライセンス記録、秘密情報の非コミットを徹底する。

## 現行統合実装（engine2）

MotionTracker → Controller/EndingGesture → Session/Planner/Director → Anticipatory生成ワーカー・fallback → arrangement/playing → Scheduler → Bank（SF2/SFZ）→ PortAudio。直接演奏は生成ワーカーを経由しない。Composition Directorは演奏時間を決めず、過去の音符を小さな主題・調性状態へ要約する。セッション状態と楽曲構成を別コンポーネントに置く。現行はPython研究版であり、ネイティブ製品版のリアルタイム保証はまだない。
