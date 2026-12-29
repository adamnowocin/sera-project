# Building the data

The page works as it is. You need this only if you want to change the drawings. The files in `web/sera/data` are made by scripts and are not edited by hand.

The scripts were written for this one character while the work went on, so they hold her coordinates, her colours and the numbers of her drawings. To draw another character, use the [skill](../skill/svg-line-character/SKILL.md) instead.

Needed: Python 3 with `opencv-python`, `scikit-image`, `scipy`, `numba`, `shapely` and `Pillow`, Node with Playwright, and `ffmpeg`. Times are for four processor cores. Run everything from the root of the repository. `WORK` stands for an empty folder of your own.

| File | What it holds |
| :--- | :--- |
| `head.js` | 119 head drawings and the ways between them |
| `talk.js` | mouth shapes and the timing of her lines |
| `lines.js` | standing Sera and the room |
| `moves*.js`, `rest.js` | her drawings in the drawn room |
| `poses.js`, `nap.js` | whole-figure poses and the nap |
| `walk.js`, `idle.js`, `front.js`, `sit.js`, `lie.js`, `desk.js`, `write.js`, `set.js`, `couch.js` | the tabs Room and Sofa, as pictures |

## Standing Sera and the room (tab Lines)

```bash
python3 tools/procedural/svg/lines.py sera assets/characters/sera_body/room/stand_front_8k.webp WORK
python3 tools/procedural/svg/lines.py room assets/locations/sera_room/room_8k.webp WORK
python3 tools/procedural/svg/lines.py page assets/characters/sera_body/room/stand_front_8k.webp assets/locations/sera_room/room_8k.webp WORK web/sera/data/lines.js
```

45 seconds for her, 3 minutes for the room. `trace.py` finds the flat colours and shadows and `ink.py` the lines. `eyes.py`, `brows.py`, `hands.py`, `knot.py` and `laces.py` add what is built by hand for her, `room.py` and `furniture.py` for the room.

## The drawn room

First the ways she takes, from the finished page:

```bash
node tools/procedural/svg/moves.cjs WORK
```

If only the ways change:

```bash
node tools/procedural/svg/passes.cjs WORK
python3 tools/procedural/svg/moves.py ways WORK web/sera/data WORK_REST
```

Then her drawings, read from the 8K pictures. Reading takes about a minute a drawing. The colours are a step of their own, so a colour rule can be changed without reading again.

```bash
python3 tools/procedural/svg/walk.py read WORK_WALK
python3 tools/procedural/svg/walk.py colour WORK_WALK
python3 tools/procedural/svg/bent.py read WORK_REST
python3 tools/procedural/svg/bent.py colour WORK_REST
python3 tools/procedural/svg/writing.py WORK_REST
python3 tools/procedural/svg/boots.py WORK_REST
python3 tools/procedural/svg/moves.py pack WORK web/sera/data WORK_WALK WORK_REST
```

`walk.json`, `bent.json` and `pass.json` say where each drawing lies on its sheet. The sofa drawings went through further passes that make neighbouring drawings agree (`keep.py`, `front.py`, `skirt.py`, `asleep.py`, `tail.py`, `pony.py`, `edge.py`, `clear.py`, `last.py`). Each of them explains itself in its first lines.

## The head (tab Gaze)

The drawings of each head film, then the ways between them:

```bash
python3 tools/procedural/film/build.py films/head_turn/film_1_turns.mp4 WORK/1
python3 tools/procedural/film/build.py films/head_turn/film_4_down.mp4 WORK/4
python3 tools/procedural/film/build.py films/head_turn/film_5_round.mp4 WORK/5
python3 tools/procedural/film/build.py films/head_turn/film_6_low.mp4 WORK/6 split
python3 tools/procedural/film/wipe.py WORK/6 films/head_turn/film6_mark.json
for step in read move keys; do python3 tools/procedural/film/build.py films/head_turn/film_6_low.mp4 WORK/6 $step; done
python3 tools/procedural/film/gaze.py WORK/1 WORK/4 WORK/5 WORK/6 WORK/gaze.js
```

Then every drawing is read again as even lines, flat colours and shadows (about 35 minutes):

```bash
cd tools/procedural/svg
python3 -B head.py open WORK/gaze.js WORK/head.json WORK/head.raw
for step in lids read colour parts; do python3 -B head.py $step WORK/out WORK/1 WORK/4 WORK/5 WORK/6 WORK/head.json; done
python3 -B torso.py WORK/out WORK/body.json
python3 -B head.py pack WORK/out WORK/head.json WORK/head.raw WORK/body.json WORK/head.js
python3 -B jaw.py WORK/head.js WORK/1 WORK/4 WORK/5 WORK/6 WORK/jaw.js
python3 -B settle.py WORK/jaw.js WORK/settled.js WORK/settle
python3 -B strands.py WORK/settled.js ../../../web/sera/gaze.js ../../../web/sera/data/head.js WORK/strands
```

`WORK` must be an absolute path here. `jaw.py` draws the jaw as one line and gives the chin its shadow. `settle.py` fits the ways to the lines and makes the ponytail a layer of its own. `strands.py` takes the head off the clothes: it turns the front locks into curves, draws what they covered, gives the neck two even sides that end in one place inside the collar, leads the hair at her nape to the neck, evens out the highlights and the strand at her temple, and works out how the neck gets from one drawing to the next (about 8 minutes on four cores). Each of the three runs once on a fresh file. `python3 -B seams.py ../../../web/sera/data/head.js 20` then lists the ways on which the lines of the head and of a side lock miss each other most.

Her voice, after every new `head.js` (needs `pocketsphinx`):

```bash
python3 tools/procedural/film/talk.py WORK/1 WORK/4 WORK/5 WORK/6
```

## Poses, nap and sofa

```bash
python3 tools/procedural/puppet/poses.py WORK
python3 tools/procedural/film/scene.py films/sofa_nap/film.mp4 WORK_NAP
python3 tools/procedural/puppet/poses.py WORK_NAP nap
python3 tools/procedural/room/couch.py films/sofa_nap/film.mp4 web/sera/data/couch.js
```

## The room as pictures (tab Room)

The walk:

```bash
python3 tools/procedural/room/films/round.py WORK/round.json
python3 tools/procedural/room/films/round.py WORK/slant.json slant
python3 tools/procedural/room/films/steps.py WORK/round.json WORK/slant.json WORK/plan.json
python3 tools/procedural/room/walk.py WORK/plan.json WORK
python3 tools/procedural/room/films/soles.py WORK/round.json WORK/slant.json WORK/feet.json WORK/feet.png
python3 tools/procedural/room/films/joins.py WORK/feet.json WORK/walk.js
```

Gestures and the standing picture with movable eyes:

```bash
python3 tools/procedural/room/films/idle.py films/room_idle WORK/plan.json
NAME=idle python3 tools/procedural/room/walk.py WORK/plan.json WORK
NAME=idle python3 tools/procedural/room/front.py films/room_idle WORK
```

Desk and sofa need one folder for each film (`sit`, `nap`, `desk`, `write`) with its plan from `films/room_films/plans` saved as `plan.json`:

```bash
python3 tools/procedural/room/film.py WORK/sit && python3 tools/procedural/room/cutout.py WORK/sit sofa
python3 tools/procedural/room/film.py WORK/nap && python3 tools/procedural/room/cutout.py WORK/nap sofa
python3 -I tools/procedural/room/picture.py fit assets/locations/sera_room/room.jpg WORK/room.png
python3 tools/procedural/room/reel.py WORK/room.png WORK/reel sit=WORK/sit lie=WORK/nap
python3 -I tools/procedural/room/picture.py pack WORK/reel web/sera/data/set.js

python3 tools/procedural/room/film.py WORK/desk draw
python3 tools/procedural/room/film.py WORK/write draw
python3 tools/procedural/room/near.py WORK/desk 730 230 74
python3 tools/procedural/room/near.py WORK/write 988 229 89
python3 tools/procedural/room/legs.py WORK/desk WORK/write
python3 tools/procedural/room/cutout.py WORK/desk chair
python3 tools/procedural/room/cutout.py WORK/write chair
python3 tools/procedural/room/desk.py web/sera/data desk=WORK/desk write=WORK/write
```

`LOOK=1` in front of `walk.py`, `front.py` or `desk.py` also saves every drawing as a PNG.

## The pictures of the README

```bash
node tools/showcase/capture.cjs gaze WORK/gaze
node tools/showcase/capture.cjs room WORK/room
NB3=standing.jpg node tools/showcase/sheets.cjs showcase steps zoom nb3_and_svg poses
```

## The very first version

`tools/procedural/index.html` with `scene.js`, `act.js`, `rig.js` and `sound.py` is a scene drawn only by code. It is kept as a record. `node tools/procedural/render.cjs` renders it.
