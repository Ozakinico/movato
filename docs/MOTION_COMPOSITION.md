# Motion and open-ended composition — 2026-12-09

## Decisions
MediaPipe is the first implementation, not a measured winner. Keep pinned 0.10.21 for compatibility, switch Pose Lite to Full by default, add two-hand 21-point tracking (Full), request 720p. Lite/Heavy and no-hands options remain. Association uses pose wrists, rejects ambiguous assignments, adapts openness smoothing to motion speed. No absolute depth claims or invented confidence. Measure camera FPS, pose/hand inference time, gesture error, audio underflow, end-to-end latency on M2. Tasks API/Apple Vision are later candidates if needed.

Composition Director is duration-free. No automatic ending after N bars. Keep a bounded pitch-class histogram, one observed melodic motif (3–6 onsets), last scheduled phrase and energy state. State reflects expression rather than a timeline. Reintroduce the motif after sufficient distance when expression allows, use its relative rhythm and contour with register/articulation variation. Give recalled notes to local Anticipatory as future controls and preserve them in the arranger; fallback uses the same recall logic. No new model or large long-term context. Tonal estimate is heuristic, not a guaranteed key; when confidence is sufficient, pass a soft pitch-class prior to the model's sampling distribution, never a hard key restriction. Full harmony planning, multiple motifs and modulation remain future work.

## Ending interaction
A + B fusion: open hands near chest, gather inward, then close both. Preparation requests a short tonal landing, final closure releases all active notes and cancels scheduled onsets without killing room/sample release tails. The user chooses the cutoff; no compulsory extra measure after cutoff. Reopen outward or lose tracking while preparing: resume; timeout also resumes, never ends. E toggles preparation/cancel, X explicit cutoff even without preparation, R emergency reset. After cutoff, allow 1.5s for release then reset; lower hands before rearming. These are provisional gestures, not standardized conducting signs. Landing is scheduled at the next available beat on the current phrase clock; future ordinary notes at/after that beat are cancelled, currently active notes are released at the landing. Cutoff cancels even an unplayed landing. Musical smoothness and fast gesture recognition still require real trials. If the first phrase contains no material, skip landing. Direct input suppressed during ending to avoid confusing cutoff with a drum stroke.

## Validation
Unit tests use synthetic landmarks/geometry, 500-bar memory simulation, theme recall, note release and queue cancellation. Camera/hand accuracy, model runtime, natural musical closure and timing must be tested on hardware. No audio/frames saved by tracker. Detailed hand inference is synchronous in this prototype; profile and separate worker if it harms responsiveness.

## 機能実装の整備

セッション管理を session.py に分離。終結準備は次拍への着地予約、切断で予約取消と発音解放、取り消しで演奏済み文脈を保持して再開。楽曲記憶は小節終了までに発音予定時刻を通過した音符のみをコミットする（DAC実測の発音証明ではない）。最大2主題、主題交替、ユーザー直接旋律を主題候補に含める、調性推定は連続2回の一致を必要とする。負荷最適化は別工程。実機・聴感・長期運転は未確認。

先読みは維持し、発音予定時刻を通過した前フレーズのみを記憶にコミットする。終結準備時の拍位相は現在演奏中のフレーズから取得。取消後は直接入力を含む文脈を保存する。補助生成は推定調性・直前旋律・ベースから状態を合わせる。推定調がない場合は独自の状態を保持。音声の自然さは試聴が必要。

追加: 主題の相対リズムを条件に応じて伸縮する。調性推定が8小節分不明瞭なら固定した事前分布を解除。直接旋律は任意のpinchゲートを利用可能（明示モード優先）。本格的な転調・拍子認識は未実装。

## Motion Expression v2（2026-12-09）

肩幅/傾きで正規化した相対手軌跡にOne Euro平滑化。速度・加速度の代理量・活動量・姿勢・手の開閉を別軸で扱い、energy/register/density/flow/articulation/tensionを独立に追従させる。雰囲気は感情認識ではなく、音楽的ジェスチャーの推定。推定の品質と主観的意図との一致は未測定。静止や遮蔽で停止しない。明示演奏と終結動作は優先。密度とflowをモデルの確率誘導、補助生成、編曲、奏法に反映。テンポ・拍子・スウィングは自由動作から勝手に決定しない。プレビューでカメラ番号を選択可能。新規依存なし、負荷最適化は別工程。

レビュー追補: 通常の指揮の打点や終了準備可能な開いた手だけで表現推定を止めない。直接打撃は短い更新保留とし軌跡は継続。打撃の下方向軸を肩の傾きで補正。プレビューの連続取得失敗は明示エラー、閉じる操作は取消。カメラ切替と通常指揮の回帰テストを追加。