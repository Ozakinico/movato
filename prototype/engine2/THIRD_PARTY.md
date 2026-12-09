# Third-party source and model provenance

| Component | Revision | License / use |
|---|---|---|
| [Anticipatory Music Transformer](https://github.com/jthickstun/anticipation) | af37397922665a0fb8d474d7988b0f3755a38d45 | Apache 2.0; vendor/anticipation includes selected source modules. Changes to sample.py are marked. |
| [Stanford music-small-800k](https://huggingface.co/stanford-crfm/music-small-800k) | 290d400b909bdea061c4f364826c5dadb5ad95ba (default; full revision override) | model card Apache 2.0; not redistributed. Training on Lakh MIDI; check output rights separately. |
| [MIDI-GPT](https://github.com/Metacreation-Lab/MIDI-GPT) | e8516c280c002e924479ffc099c910e2679a9a75 | MIT; extracted pitch/rhythm functions from src/python/midigpt/inference/config.py. Optional released library 0.4.2. |
| [MIDI-GPT weights](https://huggingface.co/Metacreation/MIDI-GPT) | user-authorized checkpoint | Metacreation Non-Commercial Research License. No redistribution or approval bypass. |
| [MusicLang](https://github.com/MusicLang/musiclang/blob/6d1f4afc88cdbc7be3635862cafd980e41e77f67/musiclang/transform/composing/counterpoint.py) | 6d1f4afc88cdbc7be3635862cafd980e41e77f67 | BSD 2-Clause per upstream LICENSE.md. Referenced algorithm; independently implemented chromatic/time-overlap adaptation, no copied source. |
| FluidSynth | locally installed | LGPL; separate CLI; SoundFont assets have separate licenses. |

Upstream license texts retained in vendor/licenses/. No third-party pretrained weights, music corpus, or sample assets in this repository. Dependencies and weights remain subject to their own terms. Research use and commercial distribution require separate assessment.

Research citation: Thickstun, Hall, Donahue, Liang (2023), Anticipatory Music Transformer, arXiv:2306.08620. MIDI-GPT: arXiv:2501.17011. No claims of originality for incorporated source.

- Optional sfizz library: https://github.com/sfztools/sfizz/tree/1.2.3 (BSD 2-Clause). Only C API bindings implemented; no library binary or upstream source copied. Audit bundled dependencies before redistribution. Sample packs require independent license review.

- Camera name metadata (startup only): PyObjC AVFoundation 12.1 (MIT; https://pypi.org/project/pyobjc-framework-AVFoundation/12.1/), cv2-enumerate-cameras 1.4.0 (MIT; https://github.com/lukehugh/cv2_enumerate_cameras/tree/v1.4.0). macOS enumeration follows OpenCV 4.11 source ordering, no upstream code bundled. No persistent device identifiers saved.
