# SVG line character

A skill that turns an anime character into a real vector drawing: ink strokes, flat
colours, separate shadow shapes, eyes from ellipses, layers. It also makes the
character blink, breathe, look at the pointer and move pose by pose.

Written for Higgsfield (Supercomputer, or Higgsfield tools inside another assistant).
The format is the open Agent Skills one (`SKILL.md` plus files), so other assistants
that read such skills can use it too; the parts that differ are the names of the
picture tools.

## Upload it to Higgsfield

1. Take `svg-line-character.zip`, or the same package as `svg-line-character.skill`. Both
   lie beside this folder.
2. Open Higgsfield, **Supercomputer**, then **Skills** in the sidebar, then **Create new**.
3. Upload the package. It appears under **My skills**.
4. In a chat type `/svg-line-character` and say what you want, for example:
   *"Make a line character from this picture and let her blink on a web page."*

Making pictures and films costs credits; tracing, correcting, checking and animating do
not call any paid model.

## What is in it

| Path | |
| --- | --- |
| `SKILL.md` | the steps, in order, with the stops for approval |
| `references/` | prompts, the file format, hand details, motion, the final check |
| `scripts/` | the tools (Python): draw, correct, check, cut sheets, play, film |

## Use the scripts without an assistant

```bash
sh scripts/setup.sh
python3 scripts/draw.py reference.png out
python3 scripts/check.py out/reference.json reference.png check.jpg
```

`reference.png` is one standing figure on a transparent background, best at 8K.

## Limits

- It is as good as the reference picture. A small or blurry one gives soft lines and
  poor hands.
- Made for clean cel-shaded characters with dark outlines. Painted looks, soft gradients
  and drawings without lines will not survive.
- A new pose needs a new picture. One drawing is never bent into another pose.
- Small details (laces, nails, gaps between fingers) usually need corrections by hand.
- For original characters only. The reference pictures are AI-made: say so where you
  publish the result.
