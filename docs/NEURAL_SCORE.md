# Neural Score / 学習済みモデル主導の比較実験

D26: Score v3の試聴で曲らしさは向上したが楽器交替・音量バランス・学習モデル活用が課題。既存のAnticipatory 128M（固定リビジョン、ローカル推論）を音程頻度抽出ではなく複数楽器のイベント列生成に使用。研究原著: https://arxiv.org/abs/2306.08620 と https://crfm.stanford.edu/2023/06/16/anticipatory-music-transformer.html 。先行研究が示す補完能力はこの実装の品質を保証しない。

- joint: 複数楽器を同時生成し、最大8小節の窓、8秒以下の選択済み履歴、候補比較。意図の密度等は既存のsoft sampling guidance。モデルはBPM/拍子をネイティブに厳密制御しない。
- conditioned: Score v3の完成済み主旋律を固定イベントとして入力、他楽器を補完。固定素材の音高/書いた音価を変更しない。これはオフラインの機械生成旋律であり、任意のオフグリッド人間入力には未対応（拒否）。
- raw: 選択済みモデルの時刻/長さ/音高/楽器を保持、MIDIの同一音重複のみ明示的な修復。JSONに選択/修復記録。
- hybrid: 16分グリッドへ最小の時間量子化、合法記譜・休符・タイ・複数単旋律レーン（15 MIDIチャンネル制約）。音高は書き換えない。和声再作曲なし。音符保持率/時間ずれを記録。キーはヒント/表示で、推定調性ではない。
- baseline: 旧Score v3の作曲と既存編曲、主旋律の楽器を全曲固定、役割別mixを適用。rawとhybridは同じ選択モデル素材。rawはミックス前、hybridはミックス後なので純粋な量子化A/Bではない。
- Mix: CC7/10/91、役割別音量・定位・残響、同役割レーン数補正。初期patch補正は仮値。任意ステムを同じSF2でレンダーし、active RMSに基づく±約6dBの補正とサンプルピーク余裕。LUFSやラウドネス規格準拠とは主張しない。楽器の表現/音質はSoundFont依存。
- 旧liveは変更しない。開始/終了/低遅延/確定人間入力は別の検証対象。モデルの実行時間、聴感、音量の妥当性は実機で評価。別モデルや音源の追加ライセンスは採用前に確認する。

試聴: python audition_neural.py --bars 8 --seed 42 --ensemble chamber --soundfont ~/movato-sounds/generaluser.sf2 --stems --output auditions/neural
--conditioned で主旋律固定の伴奏補完、--profile raw で弱い音楽的誘導を外す（選択楽器制限は保持）、--programs 40,42,48,73,60 で指定編成、--offline はキャッシュ済み重みのみ。比較する際は別出力名を使う。
