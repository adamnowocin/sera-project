# Prompts

The prompts for the films, word for word. `[...]` marks places that were left out in the notes. The picture prompts (standing figure, thinner lines, closed eyes, turnaround, pose sheets) are in the skill: [prompts.md](../skill/svg-line-character/references/prompts.md).

All films: Kling 4.5, image to video, 1080p, 24 frames a second. In December 2026 a second cost about $0.23, and an 8K picture from NanoBanana 3 about $0.32.

## What made the prompts work

- **Start and end on finished pictures.** The film then only has to find the way between them.
- **One shot, locked camera, flat background.** Say it plainly, and name everything that must not move.
- **Times.** "0-0.6 s she stands. 0.6-2.2 s she sits down." The model follows them closely.
- **Name what goes wrong otherwise**: hair that splits into strands, boots that slide, a figure that spins like on a turntable, a point in the air that gets drawn.
- **Hair hangs still** if the movement is slow and even and the prompt says so.
- **A path on the floor beats a description of a walk.** Draw it into the start frame.

## Turning the head, one slow loop

`films/head_turn/film_5_round.mp4`, 10 s

```text
Animator's head-rotation reference, fully animated on ones: every frame is a new drawing. One single continuous shot, locked static camera, no zoom, no cuts, the same framing from the first to the last frame. Plain flat light warm-grey background that never changes. Her shoulders and jacket stay perfectly still; only her head and neck turn. She never speaks, her mouth stays closed, her expression stays calm and neutral. She never blinks; her eyes stay open and always look exactly where her head points. The neck is clean smooth skin without any extra lines.

Her head turns very slowly along one big smooth loop at one constant, even speed, like a slow security camera. It never stops, never holds a pose, never speeds up. Because the motion is so slow, the ponytail and the long front locks hang straight down and simply turn together with the head; they never swing, bounce or fly.
0-1.5 s: from the starting three-quarter view to the left, she slowly raises her chin until she looks up to the upper left corner. 1.5-3.5 s: keeping her chin raised just as high, she turns until she faces the camera, looking up above it. 3.5-5.5 s: she keeps turning to the three-quarter view to the right, looking up to the upper right corner. 5.5-6.5 s: she slowly lowers her chin until her head is level. 6.5-8.3 s: with her head level she turns back to the full front view. 8.3-10 s: she keeps turning to exactly the three-quarter pose of the last frame.
```

## Looking down, following a point

`films/head_turn/film_6_low.mp4`, 10 s. The model drew the invisible point as a small dash; `tools/procedural/film/wipe.py` removes it. Better add: nothing is drawn in the air.

```text
Hand-drawn 2D TV anime in exactly the style of @image_1: clean dark ink outlines, flat cel colours, one soft shadow tone. Keep the girl's face, proportions, hairstyle, costume and every line from @image_1 in every frame. No 3D, no CGI, no live action, no text, no music.

Animator's head-rotation reference, fully animated on ones: every frame is a new drawing. (go on with the first paragraph of the prompt above)

Sera keeps looking at one invisible point that travels slowly along the edges of the lower half of the picture, and her whole head turns and tilts to follow it, with her nose always pointing at it. The point moves at one constant, even, slow speed, never stops and never speeds up. It starts at the right edge at the height of her eyes, slides straight down the right edge to the bottom right corner (she is now in three-quarter view to the right with her chin lowered to her chest), travels along the bottom edge to the bottom left corner with her chin kept just as low (she passes a front view looking down and arrives in three-quarter view to the left, still looking down), climbs straight up the left edge to the height of her eyes (three-quarter view to the left, head level), then dips a little and returns in one shallow curve half-way between eye height and the bottom edge, through a front view with the chin slightly lowered, back to exactly the pose of @image_2 on the right.

Her fringe is stiff and keeps exactly the shape of @image_1 in every frame: the same few broad pointed locks swept to one side, the same number of tips, never splitting into thin separate strands. Because the motion is so slow, the ponytail and the long front locks hang straight down and simply turn together with the head; they never swing, bounce or fly.

Sound: quiet room tone only.
```

## Films for the room

A prompt below that has no opening of its own begins with this:

```text
Hand-drawn 2D TV anime in exactly the style of @image_1: clean dark ink outlines, flat cel colours, one soft shadow tone. Keep the woman's face, proportions, hairstyle, costume and every line from @image_1 in every frame. No 3D, no CGI, no live action, no text, no music. The background is one perfectly flat green colour that never changes: no wall, no floor line, no shadow.
```

### Walking along a path

`films/room_round/film.mp4`, 15 s. This one gave the walk that was kept.

```text
Hand-drawn 2D TV anime in exactly the style of @image_1 [...]. One single continuous shot. The camera is completely locked [...]. The flat green background, the thin lines on the green floor and the dark green path stay exactly as in @image_1 and never move. [...]

The young woman with the navy ponytail walks round and round along the dark green path on the floor, the way a real person walks at home when she is thinking about something: relaxed, loose, natural, at a normal everyday speed, about two steps in every second, always the same speed. Real human body mechanics: weight falls into every step, the knees give, the hips sway a little, the shoulders turn against the hips, both arms swing loosely from the shoulders with soft elbows and relaxed hands, the head bobs lightly and looks where she is going. The long ponytail swings from side to side with every step and flies out a little in the corners, the pleated skirt and the loose strands of hair follow with a delay. She is never stiff, never like a robot, never like a mannequin, never in slow motion.

She never stops and never turns round on the spot: every corner is a smooth curve made of normal walking steps, she leans a little into it. 0-1 s: she looks to the left of the picture and walks off right away, her body turns into the walk during the first step. 1-2.5 s: along the front side of the path to the left [...]. 8-15 s: she walks the whole round once more in the same direction, at the same speed [...].

She keeps her real size on the floor: smaller when she is far, bigger when she is near, her whole body with both boots and all of her hair always inside the picture. The boots stand firmly on the floor and never slide. [...]
```

### Walking along the diagonals

`films/room_slant/film.mp4`, 15 s. `start.py` makes the start frame with the grid and the path.

```text
Hand-drawn 2D TV anime in exactly the style of @image_1: clean dark ink outlines, flat cel colours, one soft shadow tone. Keep the woman's face, proportions, hairstyle, costume and every line from @image_1 in every frame. Her face stays sharp and carefully drawn in every frame, with clear blue-grey eyes, also when she is small. No 3D, no CGI, no live action, no text, no music.

One single continuous shot. The camera is completely locked: no pan, no zoom, no cut. The flat green background, the thin lines on the green floor and the dark green path stay exactly as in @image_1 and never move. Nothing else appears: no furniture, no walls, no horizon, no dust, no speed lines. The light on her never changes.

The young woman with the navy ponytail walks round and round along the dark green path on the floor, the way a real person walks at home when she is thinking about something: relaxed, loose, natural, at a normal everyday speed, about two steps in every second, always the same speed. Real human body mechanics: weight falls into every step, the knees give, the hips sway a little, the shoulders turn against the hips, both arms swing loosely from the shoulders with soft elbows and relaxed hands, the head bobs lightly and looks where she is going. The long ponytail swings from side to side with every step and flies out a little in the corners, the pleated skirt and the loose strands of hair follow with a delay. She is never stiff, never like a robot, never like a mannequin, never in slow motion.

The path is a square standing on its corner, so on its four straight sides she always walks diagonally, never straight at the viewer and never straight away. She never stops and never turns round on the spot: every corner is a smooth curve made of normal walking steps, she leans a little into it.
0-1.2 s: she walks off right away along the near right side of the path, diagonally towards the viewer and to the left, seen in three-quarter view from the front.
1.2-2.8 s: round the corner closest to the viewer and along the near left side, diagonally away from the viewer and to the left, seen in three-quarter view from behind.
2.8-4.4 s: round the left corner and along the far left side, diagonally away from the viewer and to the right, seen in three-quarter view from behind, from her other side.
4.4-6 s: round the farthest corner and along the far right side, diagonally towards the viewer and to the right, seen in three-quarter view from the front.
6-6.8 s: round the right corner, for a moment with her face to the viewer, back to where she began.
6.8-15 s: she walks the whole round once more in the same direction, at the same speed, exactly along the path.

She keeps her real size on the floor: smaller when she is far, bigger when she is near, her whole body with both boots and all of her hair always inside the picture. The boots stand firmly on the floor and never slide. Left and right boot always take turns, never the same boot twice. The back of her jacket is plain with one straight seam in the middle, without a slit. Her neck is clean without extra lines. She never speaks, her mouth stays closed, calm neutral expression, both eyes open.

Sound: soft boot steps, quiet room tone.
```

### Walking on the spot, five directions

`films/room_films/walk.mp4`, 15 s. Good for a first set of directions, but it has no real turns.

```text
Animator's walk cycle reference, like walking on a treadmill that slowly turns. [...] She walks on the spot: she stays exactly in the middle of the picture at the same size [...]. She never stops walking: a calm, natural, even walk at two steps per second, a perfectly repeating cycle [...]. While she walks, her walking direction turns step by step, always towards the left side of the picture, and she holds each direction for several steps: 0-2.2 s: she walks straight towards the viewer, seen exactly from the front. 2.2-3.2 s: she turns while walking. 3.2-5.4 s: three-quarter front view [...]. 6.4-8.6 s: exact side view [...]. 9.6-11.8 s: three-quarter back view [...]. 12.8-15 s: she walks straight away from the viewer [...], ending as in @image_2.
```

### Turning round with steps

`films/room_walk/turn.mp4`, 5 s

```text
Animator's reference of a person turning round on the spot, in even SLOW MOTION with many careful in-between drawings. [...] by STEPPING with her feet like a real person: her boots never slide and she never spins like a figure on a turntable. The turn has four small calm steps, each one turns her by one eighth of a turn. In each step she shifts her weight, lifts one boot a few centimetres, sets it down pointing in the new direction, and the other boot follows and is set down next to it; at the end of each step both boots stand flat side by side [...]. The hips, shoulders and head turn together softly with the steps, the knees bend a little [...].
```

### Sitting down on the sofa

`films/room_films/sit.mp4`, 4 s

```text
The sofa and the pillow never move and never change. ACTION, calm, a little tired, natural weight: 0-0.6 s she stands in front of the sofa and glances back at the seat. 0.6-2.2 s she takes one small step back, [...] smooths the skirt under her thighs with one hand and sits down [...]. 2.2-3.4 s she leans forward over her knees and reaches with both hands down to the boot on the left. 3.4-4 s both hands take the ends of the lace, exactly as in @image_2.
```

### Boots off, lying down

`films/room_films/nap.mp4`, 15 s

```text
0-2 s she unties the lace of the boot on the left. 2-4 s she holds the boot by the heel with both hands and pulls it off her foot, then stands it upright on the ground [...]. 4-6 s she pulls off the second boot the same way [...]. 7-10 s she turns on the seat, puts one hand on the seat for support, lifts both legs onto the sofa [...] and lowers her back slowly until her head rests on the pillow [...]. 10-12 s one leg stays stretched out along the seat, the other knee bends up [...]. 12-13 s she lifts her forearm and lays the back of her hand over her closed eyes [...]. 13-15 s she lies still as in @image_2 and only breathes slowly.
```

### Sitting down at the desk

`films/room_films/desk.mp4`, 4 s. The desk is flat magenta, because the page has its own desk.

```text
The magenta desk and the wooden chair never move and never change: the desk stays one flat magenta shape with its thin dark outlines, without texture, reflections or shadows. ACTION: 0-1.2 s she takes one small step away from the viewer into the gap between the desk and the chair [...]. 1.2-2.4 s she [...] sits down on the chair, [...] her knees and boots under the desk; the near part of the desk hides them. 2.4-3.4 s she puts both forearms on the desk top and takes the pen from the paper with the hand that is farther from the viewer. 3.4-4 s she looks down at the paper and sets the pen on it, exactly as in @image_2.
```

### Writing, a loop

`films/room_films/write.mp4`, 5 s

```text
A seamless loop: the last frame is identical to the first. [...] Only the hand with the pen moves in small, quick, natural writing strokes from left to right along the line, then goes back to the start of the next line; her eyes follow the tip of the pen. The other hand holds the paper still. [...] At the end her hand is back at exactly the same place as at the beginning.
```

### Small gestures while she stands

`films/room_idle`, 5 s each. All three begin with this:

```text
Hand-drawn 2D TV anime in exactly the style of @image_1: clean dark ink outlines, flat cel colours, one soft shadow tone. Keep the woman's face, proportions, hairstyle, costume and every line from @image_1 in every frame. No 3D, no CGI, no live action, no text, no music.

One single continuous shot. The camera is completely locked: no pan, no zoom, no cut. The background is one perfectly flat green colour that never changes: no wall, no floor line, no shadow, nothing else appears. The light on her never changes.

The young woman stands facing the viewer. Both boots stay flat on the ground in exactly the same place from the first frame to the last. A small idle gesture of a real, slightly tired person: soft, unhurried, with natural weight, never stiff, never theatrical. Her expression stays calm and neutral, no smile. There is always exactly one sharp drawing of her, never two poses on top of each other, never a transparent arm. Hands are carefully drawn with five fingers. A seamless loop: the last frame @image_2 is identical to the first frame @image_1.
```

Tucks a strand of hair behind her ear (`hair.mp4`):

```text
ACTION: 0-0.5 s she stands as in @image_1. 0.5-1.6 s she calmly lifts the hand on the right side of the picture and with two fingers tucks the loose strand of hair on that side back behind her ear; her head tilts a few degrees towards the hand and her eyes glance down for a moment. 1.6-2.4 s the fingers leave the ear and the hand glides down in a soft arc. 2.4-3.2 s the arm hangs at her side again, the head straightens, the strand falls softly back to its place beside her cheek. 3.2-5 s she stands completely still, exactly as in @image_1. The other arm hangs relaxed all the time.
```

Yawns (`yawn.mp4`):

```text
ACTION: 0-0.4 s she stands as in @image_1. 0.4-1.3 s a small tired yawn that she tries to hide: she breathes in, her shoulders rise a little, and she lifts the hand on the left side of the picture and covers her mouth with the back of her loosely closed hand; her eyes close. 1.3-2.4 s she yawns politely behind the hand, her head goes back only a few degrees; her mouth stays hidden behind the hand all the time. 2.4-3.4 s she breathes out, the shoulders sink, the hand glides down, the mouth is already closed when the hand leaves it, the eyes open. 3.4-5 s she stands completely still, exactly as in @image_1. The other arm hangs relaxed all the time.
```

Straightens her jacket (`jacket.mp4`):

```text
ACTION: 0-0.4 s she stands as in @image_1. 0.4-1.4 s she shifts her weight onto the leg on the left side of the picture: the hip moves a few centimetres to that side, the shoulders tilt the other way, the knee on the right side loosens; her boots do not move. 1.4-2.6 s she looks down at her jacket, takes the front hem with both hands and straightens it with one short, soft tug. 2.6-3.6 s she lets go, both arms sink back to her sides, she looks up again and her weight comes back to the middle. 3.6-5 s she stands completely still, exactly as in @image_1. The jacket stays buttoned and does not change.
```

### From one task to the next

`films/room_pass`. First and last frame are pictures of the page itself.

From the middle of the room to the sofa:

```text
She goes from where she stands in @image_1 to the blue sofa and sits down as in @image_2, all in one flowing movement.
0-0.5 s: she looks at the sofa and at once sets off, already turning in her first step.
0.5-3 s: three or four easy steps to the front of the sofa, a little to the right of the pillow.
3-4.5 s: in her last step she plants her foot close to the sofa, swings round on it with her back to the seat and, while she is still turning, bends her knees and lowers herself, one hand smoothing the skirt under her. There is no pause in front of the sofa and no look back over the shoulder.
4.5-6 s: she sinks into the cushion, leans forward a little and lets her hands come to rest exactly as in @image_2.
One continuous shot, no cuts. The camera is locked off and never moves or zooms. 2D anime, clean dark line art, flat colours with one tone of shadow, exactly the drawing style of @image_1. The room, the desk, the chair, the lamp, the papers, the sofa, the pillow, the rug and the wardrobe stay perfectly still and unchanged. The young woman keeps the same face, dark blue ponytail, cream jacket with gold edges, dark blue bow, pleated navy skirt, brown tights and black laced boots from the first to the last frame. She moves like a real, relaxed person alone in her own room: her weight shifts from foot to foot, her head leads each turn a moment before her shoulders and hips, her arms swing loosely, her ponytail and skirt follow a little late. Normal everyday tempo. Her feet never slide. She never turns on the spot, never stands to attention and never stops between two actions: every turn happens inside a step. Mouth closed, calm face, no speech, no music, only quiet footsteps.
```

From the sofa to the desk:

```text
She gets up from the sofa in @image_1, walks to the desk and sits down on the chair as in @image_2, all in one flowing movement.
0-1.2 s: she leans forward, pushes herself up with one hand and is already stepping off toward the desk on the left before she is fully upright.
1.2-4.8 s: she walks to the left across the floor behind the rug and past the chair, five or six easy steps.
4.8-6.5 s: in her last step she slips in between the chair and the desk from the front, one hand on the backrest or on the edge of the desk, and sits down in the same movement, sideways to us, facing left. The chair does not move.
6.5-8 s: she straightens her back and puts both hands on the desk exactly as in @image_2.
One continuous shot, no cuts. The camera is locked off and never moves or zooms. 2D anime, clean dark line art, flat colours with one tone of shadow, exactly the drawing style of @image_1. The room, the desk, the chair, the lamp, the papers, the sofa, the pillow, the rug and the wardrobe stay perfectly still and unchanged. The young woman keeps the same face, dark blue ponytail, cream jacket with gold edges, dark blue bow, pleated navy skirt, brown tights and black laced boots from the first to the last frame. She moves like a real, relaxed person alone in her own room: her weight shifts from foot to foot, her head leads each turn a moment before her shoulders and hips, her arms swing loosely, her ponytail and skirt follow a little late. Normal everyday tempo. Her feet never slide. She never turns on the spot, never stands to attention and never stops between two actions: every turn happens inside a step. Mouth closed, calm face, no speech, no music, only quiet footsteps.
```

From the desk back to the middle:

```text
She gets up from the chair in @image_1 and goes back to the middle of the room, where she stands as in @image_2.
0-1.5 s: she puts a hand on the edge of the desk, leans forward and rises, and while rising she already turns out toward us and takes her first step away from the chair. The chair does not move.
1.5-4.5 s: she walks to the right in a gentle curve, four or five easy steps.
4.5-6 s: the last two steps are shorter and turn her toward us; she draws the second foot up, her weight settles, and she stands relaxed exactly as in @image_2.
One continuous shot, no cuts. The camera is locked off and never moves or zooms. 2D anime, clean dark line art, flat colours with one tone of shadow, exactly the drawing style of @image_1. The room, the desk, the chair, the lamp, the papers, the sofa, the pillow, the rug and the wardrobe stay perfectly still and unchanged. The young woman keeps the same face, dark blue ponytail, cream jacket with gold edges, dark blue bow, pleated navy skirt, brown tights and black laced boots from the first to the last frame. She moves like a real, relaxed person alone in her own room: her weight shifts from foot to foot, her head leads each turn a moment before her shoulders and hips, her arms swing loosely, her ponytail and skirt follow a little late. Normal everyday tempo. Her feet never slide. She never turns on the spot, never stands to attention and never stops between two actions: every turn happens inside a step. Mouth closed, calm face, no speech, no music, only quiet footsteps.
```
