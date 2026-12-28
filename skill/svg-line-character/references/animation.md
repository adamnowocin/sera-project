# Motion

Contents: What each level costs · Alive while standing · Motion from a film · SHOW.json · Timing · What not to do

## What each level costs

| Level | Pictures | What for |
| --- | --- | --- |
| Alive | the reference and one with closed eyes | blink, breath, eyes on the pointer: a figure on a website |
| Poses | one sheet per four to six poses | switching between stand, wave, point, sit |
| Motion | a film and one sheet per five drawings | a walk (about 8 to 12 drawings for two steps), sitting down (10 to 15) |

Say the number of pictures and the sum before starting a level.

## Alive while standing

- **Blink**: open to shut to open, shut for 0.10 to 0.12 s, every 3 to 5 s, sometimes
  twice. No half-shut drawing is needed at that speed. Longer looks sleepy.
- **Breath**: `"breathe": 0.0025` lifts the figure by a quarter of a percent every 3.8 s
  from the soles up. Above 0.004 it looks like rubber.
- **Eyes**: the page moves the irises inside the opening of the lids, at most a third of
  a percent of the figure's height. More needs a turned head, so a new drawing.

## Motion from a film

1. Film: the reference on a flat colour, image to video, one motion, still camera
   (prompt 7). Watch it: feet must not slide, nothing may pop in or out.
2. Pick the frames:
   ```bash
   python3 $S/frames.py walk.mp4 guides --every 3 --per 5 --start 1.0 --end 2.4 --name walk
   ```
   Drawn animation shows a new drawing 8 to 12 times a second: every second or third
   frame of a 24-frame film. For a loop take exactly one cycle, from a foot landing to
   the same foot landing again.
3. Send `guide-1.png`, `guide-2.png` ... with the reference and the turnaround (prompt 6),
   8K, same ratio as the guide. Neighbouring frames share a sheet.
4. Cut and place:
   ```bash
   python3 $S/sheet.py sheet-1.png poses --layout guides/layout.json --number 1 --palette out/palette.json
   ```
   It prints how far each figure is from where the guide has it. A few film pixels are
   taken out by themselves; "LOOK AT THIS ONE" means the model changed the pose.
5. Draw (`draw.py poses/poses-sheet-1.json out`), then compare neighbours:
   ```bash
   python3 $S/check.py --clip steps.jpg out/walk-*.json
   ```
   Red marks what changes from one drawing to the next. Limbs and folds should; a
   collar, a button or a shadow on a still chest should not. Such a flicker is worse
   than a wrong line: copy the calm version into all of them with `edits`.

## SHOW.json

```json
{
  "title": "Mira",
  "back": "#dfe5ea",
  "drawings": "out",
  "clips": [
    {"name": "Stand", "frames": [["mira", 1000]], "breathe": 0.0025},
    {"name": "Walk", "frames": [["walk-024", 125], ["walk-027", 125], ["walk-030", 125]]},
    {"name": "Sit down", "loop": false, "frames": [["mira", 200], ["sit-01", 125], ["sit-02", 900]]}
  ]
}
```

A third value `true` in a frame mirrors it: only for characters that look the same from
both sides (no side parting, no breast pocket). `play.py show.json page.html` makes one
file with buttons for the clips, drag to move, wheel or pinch to zoom, `E` for the eyes.
`play.py show.json clip.mp4 --clip Walk --height 1080` makes a film; `--back green` for
cutting it out later, `--seconds 6` to let a loop run.

Drawings are laid on top of each other by their anchors. For poses made without a guide
set `anchor` in CHARACTER.json to the same spot of the body (the standing foot), or the
figure will jump sideways.

## Timing

- Movement starts and ends slowly: hold the first and last drawings longer.
- People do not turn on the spot like a plate; they turn while stepping, head first,
  then shoulders, then hips.
- People do not stop, stand to attention and then sit. The walk goes into the sitting
  down: the last step is already the turn.
- A foot on the ground stays where it is until it lifts.

## What not to do

Each of these was tried and thrown out:

- **Bending one drawing** (mesh warps, puppet joints): arms turn to noodles, knees fold,
  faces melt. Add a drawing instead.
- **Cross-fading** between poses: two ghosts of one person.
- **Switching the order of layers** in the middle of a motion: arms jump through the body.
- **Moving a head on a body** drawn for another angle: the neck and the hair break.
- **Tracing film frames** directly: at film size an eye has ten pixels.
