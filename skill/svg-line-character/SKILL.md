---
name: svg-line-character
description: >-
  Turns an anime character into a real vector drawing made of clean ink strokes,
  flat base colours and separate shadow shapes, with eyes built from ellipses,
  saved as a layered SVG that stays sharp at any zoom, and brings it to life
  (blinking, eyes that follow the pointer, breathing, walking or any motion drawn
  pose by pose) as one HTML page or a film. Makes the high-resolution reference
  pictures, traces them, corrects details by hand and checks the result against
  the picture. Trigger on: "line character", "vector character", "SVG character",
  "draw my character with lines", "character I can zoom into", "vectorize my
  anime character", "vtuber in SVG", "layered character for animation", "blinking
  character for my website", "sprite poses as SVG", or whenever someone wants a
  drawn character as vectors instead of a picture. Not for logos and icons, photos
  of real people, a plain character sheet picture (use character-sheet) or
  finished AI video.
allowed-tools:
  # Higgsfield MCP tools:
  - sandbox_exec
  - models_explore
  - estimate_image_cost
  - generate_image
  - generate_image_batch
  - estimate_video_cost
  - generate_video
  - jobs_wait
  - show_generation_by_ids
  - media_import_url
  - media_upload
  - media_confirm
  - balance
metadata:
  version: "1.2"
---

# SVG line character

You draw a character the way an animator does: **ink strokes on top, one flat
colour under them, shadows as shapes of their own between the two, eyes from
ellipses**. An image model makes the reference; the scripts read its lines and
rebuild them as curves. The result is a layered SVG with no picture inside.

Why this order matters: an outline traced around blots of ink has tiny bumps that
show as soon as someone zooms in. A stroke rebuilt from its centre line and its
thickness is smooth at any size. That is the whole difference between "traced" and
"drawn".

## Ground rules

- **Original characters only.** No real person's likeness, nobody else's
  characters, brands or logos.
- **Money first.** Every generation costs credits. Before each paid step call
  `estimate_image_cost` or `estimate_video_cost`, say the unit price, the number
  and the sum, and wait for a yes. A yes covers what was named, not retakes.
- **Everything after the pictures is free**: tracing, correcting, animating and
  checking run in the sandbox. Try those before paying for another picture.
- **Stop for the user's word** after the reference picture, after the first
  drawing, and after each pose sheet. A mistake in the reference is repeated in
  every later picture.
- **Look at everything you make**, close up, beside the picture it came from,
  before you show it. Numbers miss what an eye sees at once.
- Tell the user that the reference pictures are AI-made, so they can say so where
  they publish the character.

## Setup

The scripts run where Python, OpenCV and ffmpeg are: on Higgsfield, `sandbox_exec`.
Let `S` be this skill's `scripts` folder there. If the skill's files are not in
the sandbox, zip `scripts`, bring it in (`media_upload`, PUT, `media_confirm`, then
`curl` and `unzip` in the sandbox) and use that folder.

```bash
sh $S/setup.sh        # installs the two missing libraries, prints "ready"
```

Work in one folder, for example `~/character`. The sandbox keeps `/home/user` for
24 hours after the last use, so hand finished files over in the same session.
One drawing takes about a minute there. A foreground command may run 120 seconds, but
some assistants cut a call after 60 (the work goes on and only the answer is lost), so
draw with `background: true` and read the log. Run one
drawing job at a time: the sandbox has one processor.

## Steps

### 1. The character

Ask only for what is missing: a picture or a description, which poses or motions,
and where it will be used (file, page, film). With no picture, settle face, hair,
clothes and shoes in words first. Prefer designs with few, clear parts; every
buckle has to be drawn again in every pose.

### 2. The reference picture (paid)

One standing figure, seen from the front, whole, on a **transparent** background,
at **8K**. Read `references/prompts.md` for the prompt that works and why.

```
generate_image  model: auto (or nano_banana_3), use_case: characters
                resolution: 8k, aspect_ratio: 2:3, background: transparent, output_format: png
```

Size decides quality. The standing figure should be at least 5000 pixels tall;
under 3000 the lines turn soft and hands lose their fingers. A picture cut out of a
coloured background keeps a ragged rim, and the curves will faithfully repeat it.

Check before showing it: line thickness (thin compared with the head; image models
like to draw them too thick), five fingers on each hand, both eyes the same colour,
no light rim, nothing cropped. Fix the reference now, not the drawing later.
**Stop: the user approves the reference.**

### 3. The first drawing

```bash
python3 $S/draw.py reference.png out          # all settings at their defaults
python3 $S/look.py parts out/reference.json reference.png parts.jpg
```

Look at `parts.jpg` through `image_paths`. This first pass has no separate eyes yet;
it shows whether the picture is good enough.

### 4. Eyes and blink

Eyes carry the face, so they are not traced but built: rim, iris, darker upper
half, pupil and highlight are ellipses, cut by the opening of the lids. Read
`references/drawing.md` (section Eyes), then:

```bash
python3 $S/look.py ruler reference.png eyes.jpg x0 y0 x1 y1    # read the places off the grid
python3 $S/look.py spec CHARACTER.json spec.jpg                  # your ellipses and lids over the picture
```

Correct the numbers until the ellipses sit on the irises and the pupils. A pupil is
often not in the middle of its iris: `draw.py` and `check.py` measure it in the picture
and print the `"pupil": [x, y, width, height]` to add. `references/example.json` is
a whole CHARACTER.json of a finished figure, with eyes, blink and hand corrections. For the blink, order one
picture of the same head with closed eyes (4K, about a third of the 8K price) and
add it under `swaps`. Never draw a closed eye by squeezing the open one: the
lashes pile up and the character looks hurt. Then draw again with
`python3 $S/draw.py CHARACTER.json out`.

### 5. Correct by hand

Tracing gets the body right and leaves a few details that a person would draw
knowing what they are: laces, nails, buttons, the gap between two fingers, crumbs.
List them under `edits` and run `mend.py`; it takes a few seconds and never traces
again. `references/details.md` says what to look for and how to draw it.

```bash
python3 $S/mend.py CHARACTER.json out
```

### 6. Check, then show

```bash
python3 $S/check.py out/NAME.json reference.png check.jpg
```

Good: mean colour difference under 9, missing and overhanging area under 0.3 % each,
no PROBLEM lines. Look at the six worst places it prints. Then go through
`references/qa.md`. **Stop: the user approves the drawing.** Send the SVG and a
picture of it beside the reference.

### 7. More poses (paid)

New poses are new drawings, not a bent first one. Order them on sheets with the
approved reference attached, four to six figures side by side on one 8K picture:
one pose then costs a fifth of a picture. Turn the standing figure around first
(front three-quarter, profile, back), because poses drawn without a good profile
get a guessed one. Then cut and draw them with the **same palette**:

```bash
python3 $S/sheet.py sheet.png poses --names side,back,sit --palette out/palette.json --standing 5700
python3 $S/draw.py poses/poses-sheet.json out
python3 $S/look.py sheet all.jpg out/side.json out/back.json out/sit.json
```

`--standing` is how tall the character would be on that sheet when standing
straight. It keeps a sitting figure from being blown up to standing height, so give
the same measure for all figures of a sheet.

### 8. Motion

Read `references/animation.md` before promising any. In short: standing alive
(blink, breath, eyes on the pointer) needs only steps 1 to 6. Walking, sitting down
or waving needs real drawings for its poses: a short film gives the timing, the
image model redraws its frames as sheets, the scripts put every drawing back where
it was in the film.

```bash
python3 $S/play.py show.json character.html
python3 $S/play.py show.json walk.mp4 --clip walk --height 1080
python3 $S/check.py --clip steps.jpg out/walk-*.json
```

### 9. Hand over

Give what was asked for, and say what each file is: `NAME.svg` (layers:
silhouette, colours, shadows, eyes-open, iris, eyes-open-lines, eyes-shut (hidden),
lines; opens in Inkscape, Illustrator, Figma or a browser), `character.html` (one
file, works offline), films. Bring files out of the sandbox with `media_upload` and
a PUT in the same command. Mention what is not perfect; the user will zoom in.

## The scripts

| Script | What it does |
| --- | --- |
| `setup.sh` | installs missing libraries |
| `draw.py` | picture or CHARACTER.json to layered SVG and JSON |
| `look.py` | ruler over a picture, eye spec overlay, picture beside drawing, row of drawings |
| `mend.py` | hand corrections from the `edits` list |
| `check.py` | drawing against picture; `--clip` for the steps of a motion |
| `sheet.py` | cuts a pose sheet into figures at one scale |
| `frames.py` | film on a flat colour to layout guides for the image model |
| `play.py` | HTML page or film from drawings |
| `raster.py` | one drawing to a PNG, any size, box, eye state |

Every script prints its usage when called with `--help` or without arguments.

## References

Read one when you reach its step, not all at once.

- `references/prompts.md`: reference, thinner lines, closed eyes, turnaround, pose sheet, sheet over a guide, film
- `references/drawing.md`: the CHARACTER.json format, eyes, second states, palette, how the tracing works, what to change when it looks wrong
- `references/details.md`: hands, laces, nails, hair, buttons, the `edits` list
- `references/animation.md`: idle, motion from a film, timing, what never to do
- `references/qa.md`: the last look, by eye
- `references/example.json`: the complete CHARACTER.json of a finished figure
