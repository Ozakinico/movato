"""Simple local product launcher. Use the current Python environment.
No account, network upload, installation, or camera recording is performed here.
"""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

def build_command(*,soundfont,base,guided=False,record=False,bpm=108,seed=None,language='ja',block=1024,metronome=False,no_hands=False,beat_grid=False,responsive=False,conduct=False,camera_height=None,preview_width=960):
    command=[sys.executable,'live.py','--preset','embodied-m2','--performance-ui','--ui-language',language,
             '--manual-transport','--protect-output','--bpm',str(bpm),'--block',str(block),
             '--soundfont',str(soundfont),'--log',str(base.with_name(base.name+'-perf.json'))]
    if metronome:command+=['--metronome']
    if no_hands or responsive or conduct:command+=['--no-hands']
    if responsive or conduct:command+=['--motion','lite','--stroke-sync','--role-continuity']
    if conduct:command+=['--pulse-follow']
    height=camera_height if camera_height is not None else (480 if responsive or conduct else None)
    if height is not None:command+=['--camera-height',str(height)]
    if preview_width is not None:command+=['--preview-width',str(preview_width)]
    if beat_grid:command+=['--no-free-generated-timing']
    if guided:command+=['--guided-trial','--trial-windows','48']
    if seed is not None:command+=['--seed',str(seed)]
    if guided or record:command+=['--record',str(base)]
    return command

def main():
    p=argparse.ArgumentParser(description='movato — 身体で演奏するAI楽器')
    p.add_argument('--metronome',action='store_true',help='メトロノームをオンで開始（Lで切替）')
    p.add_argument('--no-hands',action='store_true',help='手指推定を省き、肩・手首で演奏する低負荷モード')
    p.add_argument('--beat-grid',action='store_true',help='AI音符の発音を16分音符グリッドへ揃え、打点による前倒しを抑止する')
    p.add_argument('--responsive',action='store_true',help='軽量姿勢推定と打点同期（実験版）')
    p.add_argument('--conduct',action='store_true',help='右手の拍に合わせて小節ごとにテンポ追従（自由演奏のみ）')
    p.add_argument('--guided',action='store_true',help='約2分の日本語ガイド付き診断')
    p.add_argument('--record',action='store_true',help='自由演奏のMIDIとJSONも保存')
    p.add_argument('--soundfont',type=Path,default=Path.home()/'movato-sounds'/'generaluser.sf2')
    p.add_argument('--output-dir',type=Path,default=Path('auditions/performances'))
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int)
    p.add_argument('--language',choices=('ja','en'),default='ja')
    p.add_argument('--preview-width',type=int,choices=(640,960,1280),default=960,help='カメラ表示の横幅（認識解像度とは独立）')
    p.add_argument('--camera-height',type=int,choices=(480,720,1080),help='カメラ解像度（応答優先モードは480p）')
    p.add_argument('--block',type=int,choices=(256,512,1024),default=1024)
    a=p.parse_args()
    if a.guided and a.conduct:p.error('--conduct is free performance only')
    if not 43<=a.bpm<=210:p.error('BPM must be 43–210')
    if a.seed is not None and not 0<=a.seed<2**32:p.error('seed must be 0–4294967295')
    sf=a.soundfont.expanduser().resolve()
    if not sf.is_file():p.error(f'SoundFont not found: {sf} (use --soundfont PATH)')
    output=a.output_dir.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    base=output/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8])
    root=Path(__file__).resolve().parent
    print('演奏ログの保存先:',base,flush=True)
    args=build_command(soundfont=sf,base=base,guided=a.guided,record=a.record,bpm=a.bpm,
                       seed=a.seed,language=a.language,block=a.block,metronome=a.metronome,no_hands=a.no_hands,beat_grid=a.beat_grid,responsive=a.responsive,conduct=a.conduct,camera_height=a.camera_height,preview_width=a.preview_width)
    result=subprocess.run(args,cwd=root)
    perf=base.with_name(base.name+'-perf.json')
    if a.guided and result.returncode==0 and perf.is_file():
        summary=base.with_name(base.name+'-summary.json')
        result=subprocess.run([sys.executable,'summarize_live_perf.py',str(perf),'--output',str(summary)],cwd=root)
        if result.returncode==0:print('診断結果:',summary)
    return result.returncode
if __name__=='__main__':sys.exit(main())
