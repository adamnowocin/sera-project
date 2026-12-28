# Method

The short version. The [skill](../skill/svg-line-character/SKILL.md) has the full recipe with scripts that work for any character.

## 1. One large, clean picture

Everything starts from an 8K picture on a transparent background (NB3, 2:3). The larger the picture, the cleaner the curves: a line that is 12 pixels wide has a middle you can trust, a line that is 2 pixels wide does not. Cutting a character out of a small film frame never gave a good drawing.

The prompt asks for thin even lines, flat colours, one or two flat shadow shapes and no glow, grain or gradients. See [PROMPTS.md](PROMPTS.md).

## 2. Lines, colour, shadow

The drawing is built the way an animator paints a cel:

1. **Ink.** The script finds the middle of every dark line and writes it as a few long curves with a width that changes slowly (`tools/procedural/svg/ink.py`). It does not trace the outline of the dark patch: that gives small bumps, visible as soon as you zoom in.
2. **Flat colour.** Each area gets one colour from a fixed palette, so the same jacket has the same colour in every drawing.
3. **Shadows** are shapes on top of the flat colour, one step darker.
4. **Simple figures by hand** where a machine reads badly: eyes from ellipses, nails, laces, the knot of the ribbon, books and furniture edges with a ruler.

The standing figure has 465 shapes plus the eyes. The room has about 6,400.

## 3. Eyes

An iris is a few ellipses laid on each other: a dark rim, the colour, three lighter tones, a pupil and a highlight. The white is a shape between the upper and the lower lid. The lashes ride on the edge of the lid, so a blink only moves one curve. The iris never goes where the lid would hide the pupil, and each eye has its own reach, because the far eye has less room.

## 4. Movement from films

Generated films are used as a reference and as a source of drawings, not as the result.

- Kling 4.5 makes a new drawing every 3 frames, 8 a second, as in hand-drawn anime "on threes". The page needs only those.
- A camera that never moves and a flat background make a film readable.
- For walking, the start frame has a grid and a path on the floor, so every frame says where she stands in metres.
- Important moments are then drawn again by NB3 in 8K, with the film frames as poses, and read into curves like the standing figure.

## 5. From one drawing to the next

**Head.** 119 drawings are joined by 129 ways. On a way both drawings bend towards each other, line onto line, and one takes over from the other half way, where their lines lie on each other. At rest she always stops on a real drawing.

**Walking.** The boot that stands on the floor decides where the next drawing goes. The script looks for the cheapest row of drawings from where she is to where she is going: time, joins between films, turning on the spot and stops all have a price.

**Sitting and lying down** are scenes of their own. The walk runs into them before she comes to a stop, and getting up is the same scene backwards.

## 6. Checking

- Look at every drawing on a bright red background. On a light one, crumbs and holes stay hidden.
- Look at every drawing next to its picture, close up, one by one: eyes, hands, hair ends, hem.
- Play a movement at a tenth of its speed and count how many pixels change at once.
- Numbers show where to look. They do not tell whether it looks right: a version with better numbers looked worse and was thrown away.
