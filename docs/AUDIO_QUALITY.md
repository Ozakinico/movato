# Audio design — lightweight first, cinematic quality target

2026-12-09 JST. ユーザーの要求: 軽量化を第一優先にしながら、楽器の種類・厚み・実演に近い質感を重視する。映画音楽相当の質感は長期の音響目標であり、映画音楽ジャンルに固定しない。

## 採用方針

- 標準は FluidSynth + SF2。既存のサンプル音源を利用でき、SFZを使わないときはsfizzをロードしない。
- 高品質楽器は sfizz 1.2.3 のネイティブ共有ライブラリを任意追加し、SFZサンプルをストリーミング再生。音源は外部パックとして選択、全音源の一括ロードを避ける。
- 同一セッションで両者を混在可能。音符表現・生成器・モーション処理は音源と分離する。
- 高級感を同時発音数・音量だけで作らない。楽器の音域、各声部の役割、休符、奏法、ベロシティレイヤー、ラウンドロビン、空間配置を活用する。実現には対応SFZ音源と制御実装が必要。
- 将来はC++側からsfizz/FluidSynthを直接呼ぶ。Python版のctypesは実験用。VST/AUホストは重量と配布・依存が増えるため今は採用しない。

## 初期予算（測定前の仮設定）

| Profile | SF2 voices | SFZ voices / patch | SFZ preload (samples) |
|---|---:|---:|---:|
| light (default) | 48 | 16 | 4096 |
| balanced | 80 | 24 | 8192 |
| cinematic | 112 | 32 | 16384 |

voicesはサンプル声部の上限で、発音可能音符数ではない。SFZインスタンスは既定最大3、選択したプログラムだけロード。先読み量はサンプルごとの設定であり総RAM上限ではない。FluidSynthは1 CPU core、chorus off、reverb設定を抑える。SFZの音場は選んだ素材・patchのpan/gainから始め、共通ホールリバーブは未実装。サンプルロード・音源選択は発音開始前。音源データはリポジトリに同梱しない。

## 素材候補

- VSCO 2 Community Edition: CC0と公式に明記。オーケストラの初期候補。https://versilian-studios.com/vsco-community/
- Versilian Community Sample Library: CC0。実楽器追加候補。https://versilian-studios.com/vcsl/
- Virtual Playing Orchestra: 複数ソース由来のため個別ライセンス・帰属・再配布条件を確認してから採用。https://virtualplaying.com/virtual-playing-orchestra/
- 商用の映画音楽ライブラリは素材・プラグインの再配布条件が異なる。無断同梱しない。

sfizz: https://github.com/sfztools/sfizz/tree/1.2.3 (BSD 2-Clause)、https://sfz.tools/sfizz/api/sfizz.h/ 。FluidSynth: https://www.fluidsynth.org/api/settings_synth.html 。pyFluidSynth 1.4.0: https://pypi.org/project/pyfluidsynth/1.4.0/ 。ライセンスは配布時にネイティブ同梱依存を含めて確認。

## 評価ゲート

MacBook Air M2を主対象に、同一フレーズ・同一BPMで軽量/高品質を比較する。起動時RAM・安定時RAM・CPU・callback負荷・音声underflow・総遅延・音源容量を計測し、実測を見て予算を決める。最大同時発音制御、ミックスのピーク、背景音と主旋律のバランスを確認。音質は実際の録音・試聴で評価する。大きなRAMやCPU消費が出る場合は音色・声部数を見直し、反応速度を優先する。映画音楽相当の音質達成、ネイティブ実機動作、RAM削減、GPU推論との同時動作はいずれも未確認。

## 次に実装する範囲

SFZパッチごとの奏法・CC1/CC11・発音レイヤー切替、リリース/レガート、ステレオ空間・共通ホール、オーケストラ各声部の独立生成、同一生成音符のSF2/SFZ A/B、音源パック選択UIと容量管理、ネイティブC++移行。今は基本の音源ルーティングと資源予算の初期実装まで。

## 追加決定: 演奏表現 v0.2

奏法は音源依存なので、SFZ manifestに実際のラッチ式 sw_last キースイッチ、既定奏法、演奏可能音域、対応CC1/11を宣言する。momentary、CCによる奏法切替、複数パッチの同時ロードは初期版では採用しない。音符の長さ・前後のつながり・楽器ファミリー・意図に基づき選択、同時発音グループで統一し、他音が鳴っている間は変更を保留する。範囲外生成音は同じ音名のオクターブ移動を試み、確定音は変更せず不適合を報告。SF2は音価とアクセントの近似であり実録音の奏法変更ではない。連続強弱CCは10Hz上限・平滑化。SFZは対応宣言があるときだけ送信、SF2はCC11。Lightの共有ルームは無効、他プロファイルは短い3タップの軽量ステレオ反射＋フィードバックを共通適用、FluidSynthの二重リバーブは避ける。実ホールIR・長い畳み込みは軽量性を優先し保留。ライセンスを確認した実音源で初めて奏法・音響品質を評価可能。

仕様根拠: https://sfzformat.com/opcodes/sw_last/ と https://sfzformat.com/opcodes/xfin_loccN/ 。

## 編成と評価の決定

音源品質とジャンルを切り離し、compact（3楽器）を標準、chamber（5）、orchestral（8）、electronic（5）を任意に選択。モデルは許可された楽器から生成するが全楽器が必ず演奏するわけではない。生成結果をそのまま複製して音を厚くしない。SF2/SFZ比較は同一音符を逐次ロードして描画し、RAMの二重消費を避ける。共通サンプルスケジューラを使う。ネイティブ音源実行・音質・速度の実測は別途必要。
