# Prompts that work

Contents: 1 Standing reference · 2 Thinner lines · 3 Closed eyes · 4 Turnaround · 5 Pose sheet · 6 Sheet over a guide · 7 Film of a motion

Replace the words in `{braces}`. Keep the rest: each sentence is there because
leaving it out went wrong once. Image order matters, the prompts speak of "image 1".
Name the clothes and hair of THIS character part by part; a model keeps what is
named and invents the rest.

All pictures: `background: transparent`, `output_format: png`, `use_case:
characters` (for 2 and 3: `edit`). Prices seen in December 2026: 8K 6.25 credits,
4K 2 credits. They change, so ask `estimate_image_cost` every time.

## 1. Standing reference (8K, 2:3)

Attach the character's sheet or picture if there is one (image 1), and a close-up of
the head (image 2) when the first is small.

```text
Redraw the character of image 1 as a very high resolution, perfectly clean anime character drawing on a fully transparent background: {who: age, build, hair with every lock and tie, eyes, clothes with every seam, button, pocket and trim, shoes}. One figure, standing upright and relaxed, seen straight from the front, arms hanging at the sides, legs slightly apart, looking at the viewer with a {calm} face and closed mouth. The whole figure is in the frame, from the top of the hair just under the upper edge to the soles of the shoes just above the lower edge. Image 2 shows the same character from closer: use it only for how the eyes, lashes, brows, nose, mouth and hair are drawn and coloured.
Drawing style: crisp professional TV anime line art. Fine dark ink lines, thin in proportion to the head, smooth confident curves of even width that taper only at their ends, every line continuous and sharp-edged with no breaks. Each area has one flat base colour plus one or two flat shadow shapes with clean smooth edges, no gradients. Eyes built from simple clean ovals: {light blue} iris with a dark rim, dark round pupil, small white highlight, dark upper lashes, only a few tiny lower lashes. Both irises have the same colour. Hands relaxed, five fingers of natural thickness, clearly separated by lines.
No dark circles under the eyes, no lines on the neck. No paper texture, no grain, no noise, no blur, no glow, no light rim around the lines. The background is completely transparent, also in the gaps between the arms and the body, between the legs and between loose strands of hair. No text, no floor, no shadow on the floor.
```

**No picture yet, only an idea:** begin with "Draw an original anime character as a very
high resolution, perfectly clean drawing on a fully transparent background: {who}" and
leave out the sentence about image 2. The rest stays. Example of {who} that came out
right at the first try: "a calm 24-year-old man, keeper of a small mountain weather
station, slim, natural adult proportions, about seven heads tall; light brown skin;
short tousled copper-red hair with a parted fringe of five large pointed locks, ears
visible, short hair at the nape; amber eyes; an open dark teal rain jacket reaching the
hips, with a hood lying flat on the shoulders, a cream lining, two flap pockets and four
round brass buttons along its left edge; under it a plain mustard-yellow knitted sweater
with a round ribbed collar and a ribbed hem; straight dark grey trousers rolled up once
at the ankles; brown leather ankle boots with cream laces". Add "the fringe ends above
the brows" when the design allows it: brows that show through hair have to be mended
by hand.

Two hands that hang freely, legs apart and hair away from the shoulders make every
later step easier. A figure with crossed arms cannot be reused for much.

## 2. Thinner lines (8K, same ratio)

Measure first: on a TV anime figure the outline is about 1 to 1.5 % of the head's
height. If the reference is far above that, edit it once instead of hoping.

```text
Edit image 1: make the ink lines thinner and change nothing else. Every outline and every inner line becomes a fine, elegant line about HALF as thick as in image 1, thin in proportion to the head. Lines keep their smooth curves, taper to a fine point, stay continuous and sharp-edged, and keep their dark colour. Where a line gets thinner, the colour of the patch beside it fills the place, with no gap and no light rim. Keep EXACTLY the same character, pose, proportions, size and position in the frame, face, eyes, lashes, mouth, hair, clothes, folds, shadow shapes and colours. No texture, no grain, no blur. The background is completely transparent, also in every gap. No text, no shadow.
```

## 3. Closed eyes (4K, 1:1)

Crop a square around the head from the reference (note the box in picture pixels:
it becomes `covers`), put it on a plain light grey background and attach it as image 1.

```text
Edit image 1 WITHOUT moving anything: it is a finished hand-drawn anime drawing. Redraw the very same picture with ONE change: the eyes are now closed, as in the middle of a calm blink.
1. Each upper eyelid has come down over the whole eye. The upper lash line is now one single smooth thick dark curve that sags gently downwards, thickest in its middle and towards the outer corner, tapering to a fine point at the inner corner. It lies in the lower part of the place where the eye was and has the same width as the open eye.
2. At the outer end a few short lashes point down and outwards.
3. Above it only smooth plain skin of the eyelid and one thin soft crease line. No white of the eye, no iris, no pupil, no second line under the lash line, no lower lashes, no shadow under the eyes.
Both eyes match each other. The brows, nose, mouth, face outline, every strand of hair, ears, neck and collar stay exactly the same, at the same place and size to the pixel. Relaxed neutral face, no frown, no smile. The same even dark outlines, the same flat colours, the same plain light background. No text, no frame.
```

A mouth for speech is made the same way: one picture per mouth shape, everything
else unchanged.

## 4. Turnaround (8K, 16:9)

Images: 1 the approved reference, 2 its head close up.

```text
Turn the character of image 1 around. Image 1 is a finished, perfect anime drawing seen from the front; image 2 is the head from the same drawing, close up. Draw a professional animation turnaround sheet: exactly FOUR full-length figures of this same character side by side on a fully transparent background, all the same height, all standing on the same ground line, filling the height of the picture, with a clear empty gap between the figures. Upright and relaxed in every view, arms hanging, head level, looking straight ahead in the direction the body faces. From left to right, as if turned on a turntable towards the LEFT edge of the picture:
1. three-quarter front view, turned 45 degrees to the left;
2. exact side view, a true profile facing left;
3. three-quarter back view, turned 135 degrees, only the edge of the cheek seen;
4. full back view.
It must look like the very same drawing as image 1, only turned: the same face, proportions and head size, the same fine even ink lines, the same flat colours and flat shadow shapes. {What the back looks like: hair, seams, trims.}
The head is the most important part and must be drawn with as much care as in image 2. Side view of the face: elegant, delicate profile; a smooth line from the forehead under the fringe, a small straight nose with a crisp tip, two small softly shaped closed lips, a small rounded chin, a clean jaw line up to the ear; ONE narrow eye with a slim upright oval iris at its front edge and a clean thick upper lash.
Lines: smooth confident curves, sharp-edged, continuous, tapering only at their ends; crisp corners where two lines meet; never wobbly, never doubled, never sketchy. No texture, no grain, no blur, no glow, no light rim. The background is completely transparent, also in every gap. No floor, no shadow, no text, no labels, no frames.
```

## 5. Pose sheet (8K, 16:9, four to six figures)

Images: 1 the reference, 2 the turnaround.

```text
Draw a very high resolution, perfectly clean anime animation sheet on a fully transparent background: the character of images 1 and 2 {five} times side by side, every figure whole, all at the same scale, with a clear empty gap between them. From left to right:
1. {pose, seen from where, where each arm, hand and leg is, where the eyes look};
2. {...}
Images 1 and 2 are the finished model sheet: for every figure find the view with the nearest turn of the head and draw the head exactly as there. The same face, hair, clothes, colours, the same line. All figures share exactly the same colours and the same kind of shadows: {where the light comes from}, one flat shadow shape per area.
{The Lines and No... sentences of prompt 4.}
```

One pose costs a fifth of a picture this way. Put poses that follow each other on the
same sheet: figures drawn together agree with each other, figures from two sheets
differ a little. Someone sitting or lying is drawn **on nothing**: "sits on nothing,
the chair is not drawn".

## 6. Sheet over a guide (8K, the guide's ratio)

For motion. Image 1 is `guide-1.png` from `frames.py`, images 2 and 3 the reference
and the turnaround.

```text
Draw a very high resolution, perfectly clean anime animation sheet on a fully transparent background: the same character {five} times side by side, {five} moments of {walking}.
Image 1 gives ONLY the poses. It is a rough, blurry layout: keep all figures in the same order, each at EXACTLY the same place and size in the frame, from the top of the hair to the soles of the shoes, with EXACTLY the same pose: the same turn of the body and of the head, the same place of each arm, hand, leg and shoe, the same swing of the skirt and the hair. Do not copy how anything in image 1 is drawn. Do not add, remove, move or mirror anything, do not make two figures alike.
Images 2 and 3 are the finished model sheet and give the DRAWING. For every figure find the view with the nearest turn of the head and draw the head exactly as there, with the same care: the same face, nose, lips and chin, the same eyes, brows and hair, the same clothes, the same colours, the same line.
{The Lines and No... sentences of prompt 4.} No light or {green} rim around the lines.
```

If the model copies blurred faces from the guide, blur the faces in the guide even
more and say so: "The faces in image 1 are blurred on purpose: they only show which
way the head is turned."

## 7. Film of a motion

Image to video, first frame = the reference on one flat colour that the character does
not wear (a flat green for most). Any model that keeps drawings steady will do; the
film gives the timing and the poses, its lines are never used.

```text
Anime. The camera does not move, the background stays one flat {green} with no shadow. The character {walks in place, seen from the front, two full calm steps; the hips and shoulders move against each other, the hair and the skirt follow a little later}. The whole figure stays in the frame. Same character, same clothes, same colours all the time. No cuts, no zoom, no text.
```

Ask for one motion per film and say what the body does, not what it should feel like.
