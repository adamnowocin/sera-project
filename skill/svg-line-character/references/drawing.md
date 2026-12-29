# CHARACTER.json and the tracing

Contents: Format · Eyes · Closed eyes and other states · Palette and scale · How a picture becomes a drawing · When it looks wrong

## Format

One drawing, or a list of them. Every place is in **pixels of the picture** (as
`look.py ruler` shows them), whatever size the drawing gets.

```json
{
  "name": "mira",
  "picture": "reference.png",
  "eyes": [
    {"name": "left",  "iris": [3089, 1173, 65, 67, 0],
     "lid": [[2972,1161],[3040,1143],[3090,1141],[3150,1160],[3184,1186]],
     "low": [[2985,1214],[3040,1250],[3095,1256],[3155,1246],[3184,1200]]}
  ],
  "swaps": [
    {"part": "eyes", "state": "shut", "picture": "shut.png",
     "covers": [2300, 249, 4300, 2249], "box": [2905, 1085, 3745, 1275]}
  ],
  "edits": []
}
```

| Key | Meaning |
| --- | --- |
| `name` | file name of the drawing |
| `picture` | path from the folder of this file |
| `box` | `[x0,y0,x1,y1]`, when only a part of the picture is meant |
| `standing` | how many pixels of this picture the character is tall when standing straight; needed for every pose that is not standing |
| `palette` | `palette.json` of the first drawing, for all later ones |
| `anchor` | `[x,y]`, the point that stands still in a motion; left out: the middle of the shoes, at the bottom |
| `eyes`, `swaps`, `edits` | see below and `details.md` |

## Eyes

`iris`: centre x, centre y, half width, half height, turn in degrees, measured to the
**outer** edge of the dark rim. In three-quarter view the far iris is narrower, in
profile much narrower and often leaning.

`pupil`: centre x, centre y, half width, half height. Leave it out only when the pupil
really lies in the middle of the iris. Often it does not: when the upper lid covers a
part of the iris, artists draw the pupil lower and smaller, so that it stays whole. The
dark upper half of the iris moves with it. `draw.py` measures the pupil in the picture
and, when the drawing puts it elsewhere, prints the line to add, for example
`"pupil": [3090.2, 1177.4, 16.9, 16.6]`. Two numbers move it and keep the usual size.

`lid`: three to seven points along the **lower edge of the upper lashes**, from one
corner to the other. `low`: the same along the **upper edge of the line under the
eye**. Together they are the opening through which the iris is seen. Give the points
from left to right. The curve runs through every point, so a wrong one makes a bump.

Read them off `look.py ruler PICTURE OUT.jpg x0 y0 x1 y1` over one eye at a time, a box
of about 300 pixels. Then `look.py spec CHARACTER.json OUT.jpg` and correct until the
ellipse hides the rim exactly; the yellow one is the pupil. Two pixels are visible in a face.

Colours are read from the picture. To set them by hand:
`"colours": {"ring": "#1b2233", "iris": "#6f8fb8", "shade": "#4a648c", "light": "#a9c2df", "pupil": "#10131c"}`.
`"ring": 9` sets the thickness of the rim, `"lash": [x0,y0,x1,y1]` the area in which
lashes are looked for when long ones are cut off.

The shadow the lid throws on the white of the eye is measured and drawn as one even
band. `"shadow": 0` leaves it out (cleaner on a small figure), a number sets its depth
in pixels, `"colours": {"shadow": "#c2c4c8"}` its colour. The line under the eye is
joined behind the iris by itself.

A shut eye (sleeping, looking down so far that no iris is seen) gets no `eyes` entry:
it is a line and is traced as one.

## Closed eyes and other states

`swaps` adds a second state of a part from a second picture. `covers` is the area of
the main picture that the second one shows (its crop box); leave it out when the
second picture shows the whole figure at the same place. `box` is the smallest area
that holds everything that changes: both eyes with lashes, without the brows if they
stay. The script lays the second picture on the first by its details and prints how
far off it is; above 9 the head has moved and the picture has to be made again.

Only shapes that really differ go into the states. The JSON gets the groups
`eyes-open`, `iris-NAME`, `eyes-open-lines` and `eyes-shut`; in the SVG the shut
state is a hidden layer. A mouth works the same: `"part": "mouth", "state": "a"`.

## Palette and scale

The first drawing writes `palette.json`: every fill and ink colour, measured in the
picture and merged where the eye sees no difference. Give it to **every** later
drawing. Without it the jacket has a slightly different white in each pose and
flickers in motion.

Every figure is read at one size (7200 units standing). `standing` is what makes a
sitting figure come out smaller and its lines as thick as the standing one's.

## How a picture becomes a drawing

1. The figure is cut out by its transparency and scaled to one size.
2. Eyes are measured and removed from the picture, so that lashes and iris are not
   mistaken for outlines.
3. Dark lines are found, thinned to their centre, joined at crossings into the
   longest smooth runs, and drawn as strokes with a slowly changing width.
4. The lines are erased from the picture (the colour beside them fills the place) and
   the areas they close in are filled with one colour each.
5. Darker and lighter patches inside an area become shadow and light shapes, clipped
   to that area.
6. A silhouette lies under everything, so no gap ever shows the background.

## When it looks wrong

| What you see | Likely cause | What helps |
| --- | --- | --- |
| wavy or soft lines everywhere | the picture is too small | an 8K picture, fewer figures per sheet |
| ragged outline, light rim | cut out of a coloured background | generate with a transparent background |
| small dark splinters by a line | leftover of a line in the shadows | `drop` or `clear` in `edits` |
| the tip of a hair lock over a brow is one thick stroke | the brow shows through the hair in the picture and its lines meet the lock's | redraw the tip with two `shape` edits: the dark point, then the hair colour inside it |
| a line inside an ear or a fold turns angular | it is only a few pixels long | `drop` it and put a `line` through four to six points |
| a small line has the colour of its surroundings | the picture itself draws it soft | `drop` it, `line` in the ink of its neighbours |
| two areas share one colour | the line between them is broken in the picture | a `line` in `edits`, or a cleaner picture |
| lashes merge with hair | dark hair touches the eye | `lash` box, smaller `box` in `swaps` |
| a bow, knot or lace is a black clump | lines lie closer than their thickness | crop it, have it redrawn alone at 4K, draw it as a second drawing, or draw it by hand with `edits` |
| colours differ between poses | no shared palette | `palette` in every pose |
| a pose is larger or its lines are thicker | wrong `standing` | measure the standing height on that sheet |
