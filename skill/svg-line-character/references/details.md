# Details by hand

Contents: The edits list · Hands · Laces, straps, belts · Buttons and round things · Nails · Hair · Straight things · Lying and sitting

Zoom in to where one hand fills the screen; the user will. Everything here is done with
the `edits` of CHARACTER.json and `mend.py`. It starts from the traced drawing every
time, so change the list freely and run it again. `draw.py` applies it too.

## The edits list

```json
"edits": [
  {"clear": [2190,5520,2250,5612], "group": "shadows"},
  {"drop": [1996,5440], "group": "lines"},
  {"line": [[2204,5592],[2206,5562],[2221,5546],[2236,5564],[2231,5594]], "width": 4, "colour": "#8a4a42"},
  {"shape": [[2207,5560,1],[2234,5562],[2210,5598]], "colour": "#f3bfae", "group": "shadows"},
  {"oval": [2160,5000,16,16], "colour": "#cfa15a"},
  {"oval": [2160,5000,16,16], "width": 5},
  {"gap": [[2156,5470,1],[2162,5550],[2150,5540],[2136,5500]]},
  {"recolour": "#aabbcc", "to": "#a0b0c0"}
]
```

Order counts: later edits lie on top. Curves pass through every point, so few points
give smooth lines; four or five are enough for a fold. A third value `1` makes a
corner. `taper`: `both` (default), `start`, `end`, `none`. For the ink take a colour
from `palette.json` (`inks`), for shadows one that the drawing already uses, so that
nothing looks pasted on. Measure the width of a neighbouring line with the ruler:
inner lines are usually a little thinner than the outline.

## Hands

The place where image models and tracing fail most, and where people look first.

- Count the fingers, also the ones half hidden.
- Each finger keeps a believable thickness from root to tip. After opening a gap check
  its neighbours: a gap that is too wide makes the next finger look starved. Take the
  room from the gap, not from the finger.
- **What goes behind something comes out on the other side.** Fingers that disappear
  behind a thumb continue beyond it, in the same direction and thickness.
- Finger edges bulge outwards between the joints. A finger that curves inwards looks
  broken.
- A gap shows what is really behind it. If that is background, open it with `gap`; do
  not paint it in the background colour, or it will be wrong on every other one.

## Laces, straps, belts

Laces are ribbons, not threads: two strokes with a light area between, crossing at
fixed points, the ends round. Corners of flaps and collars are two lines that meet at
an angle, not one bent line. Draw one crossing well, then repeat it.

## Buttons and round things

`oval`, filled, and a second one with `width` as its rim. Tilt it with the cloth it
sits on. Buttons traced from a picture are never round.

## Nails

A small lighter `shape` and, only on large hands, a thin `line` on two sides in a
darker skin tone. Full ink outlines around nails look like claws.

## Hair

Few long lines from root to tip. Take out short strokes that go nowhere, light drops
between two locks, and slits that show the background where hair is dense. Loose
strands end in a point.

## Straight things

Furniture, books, lamps, phones: do not trace them, draw them. Take only the corner
points from the picture and connect them with straight lines (two points, or corners
with a third value `1`). A traced table edge trembles, however much it is smoothed.

## Lying and sitting

Shadows multiply when cloth folds. Keep one shadow shape per part and take out the
rest with `clear`; the figure reads better with fewer. What is seen between an arm and
the body or under a knee must be a real opening.
