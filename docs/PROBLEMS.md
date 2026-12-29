# Problems and how they were solved

What went wrong while making Sera, why, and what helped. Sorted by topic, not by date.

[Drawing](#drawing) · [Eyes and face](#eyes-and-face) · [Turning the head](#turning-the-head) · [Whole figure](#whole-figure) · [Walking](#walking) · [Sofa and desk](#sofa-and-desk) · [Cutting out](#cutting-out) · [The page](#the-page) · [Tried and dropped](#tried-and-dropped) · [What is still not right](#what-is-still-not-right)

## Drawing

**Lines had small bumps when zoomed in.** The first tracer followed the outline of every dark patch, so each pixel of noise became part of the line.
→ Read the *middle* of the line, write it as a few long curves and let its width change slowly. A person draws a line in one stroke, so the file should hold one stroke.

**The drawing looked soft and poor.** It was read from a small cut-out of a film frame.
→ Order one 8K picture on a transparent background and read that. Nothing later in the process makes up for a small source.

**The same jacket had a slightly different cream in every pose** and flickered in motion.
→ One fixed palette for the whole character. The script picks the nearest colour of the *material*, not of the pixel.

**A nose shadow was pink in one drawing and grey in the next; bits of jacket turned up in her hair.** Small areas were given the wrong material.
→ Look for small patches with a material that differs from everything around them, in all drawings at once, and give them the colour of their surroundings.

**Shoelaces came out as blobs, nails as smudges, the lapel corners round.** Tiny things made of straight lines are more regular than any tracing.
→ Draw them by hand from simple figures: a lace is a band with round ends, a lapel corner is two lines that meet.

**Fingers too thin after a gap between them was opened.** The gap was cut out of the finger.
→ Count how many fingers have to fit behind the thumb and how wide each one is, then place the gap. Make the gap transparent instead of painting it in the colour of the wall.

**Books, lamp and wardrobe had ragged edges.** Straight furniture read from a picture is never quite straight.
→ Furniture edges, books, lamp, pen and mug are drawn with a ruler. Leaning books became upright ones and the titles on the spines were removed.

## Eyes and face

**Grey smudges on the whites of her eyes.** Leftovers of the old iris stayed when the iris became movable.
→ Paint clean whites first, then the shade of the upper lid as its own shape, then the iris.

**A second row of lashes appeared under her eye when she blinked.** The lid moved down together with its lashes, over lashes that were already there.
→ Split the closed eye into skin, lash line and hair on top. The skin covers, only one lash line moves.

**The blink looked wrong and too slow.** It was guessed.
→ Get a picture of the same face with closed eyes, and use it as the end of the movement. Closing takes 2 to 3 drawings, opening more.

**She looked empty when she looked down.** The upper lid hangs lower there and covered the pupil.
→ The pupil keeps a smallest distance to the upper lid. If there is no room, the iris sinks behind the *lower* lid.

**The pupil sat in the middle of the iris, and nobody noticed.** In the picture it lies lower and is smaller, because the upper lid covers a part of the iris. The skill always used the middle, and the mean colour difference of the whole figure cannot see 12 pixels in an eye.
→ The pupil has its own setting. `draw.py` and `check.py` find it in the picture and in the finished drawing with the same measure, name the distance and print the value to use.

**The far eye broke when her head was turned.** Its iris ran into the corner of the eye and lost its outline, and her eyes no longer looked in the same direction.
→ Each eye has its own reach, counted from the free space on each side. The near eye goes only a little further than the far one.

**Her face grew into her collar.** Where the chin touches the collar, the reader joined the jaw line with lines of the neck and the lapel.
→ Read the jaw on its own from the side of the face, where there is only skin. Draw it as one even stroke in front of the clothes and give it a shadow of its own.

**Her mouth looked pasted on when she spoke.** The shapes were invented by code.
→ A close-up film in which only her mouth moves gives real mouth shapes. The page picks one from the sound of the line.

## Turning the head

**One drawing cut into layers and bent by code looked like a paper puppet.** That is the usual way to do it, and it can only do small angles.
→ Many real drawings. Today there are 119.

**A grid that mixed three bent drawings all the time looked worse, although it measured better.**
→ At rest there is always one clean drawing. Bending happens only on the way between two neighbours.

**She could not look down in the middle or on the right.** The first film only had that movement on the left.
→ Every direction she should look in has to be in a film. The best film is one slow, even loop with no stops: her hair hangs still and she can stop on every drawing.

**Her ponytail stood on a stalk when she bowed her head.** In an early still picture (no longer in the repository, nor is the scene that used it) NB3 bent the head far down, but kept the ponytail as high as it was and filled the gap with a tube of hair.
→ Compare where the hair is tied in every picture: that point is fixed to the skull and moves with it. The drawings of today come from films, in which the head and the ponytail turn together.

**Fast turns spoiled the drawings.** Her hair was still flying when the head had stopped.
→ Slow, constant speed in the prompt, and a sentence that says the hair never swings.

**Her fringe changed its shape between films.** One film drew thin strands, another broad ones.
→ A paragraph about the fringe in the prompt: the same number of tips, never splitting. Films with another fringe are not mixed.

**Everything jumped a little while she looked around.** On every way there is a moment when one drawing replaces the other, and their lines were up to several pixels apart.
→ Five things together:
1. Fit the way to the *lines*, not to the film frames. Contours that were more than 1.2 px off half way fell from about 20 % to 10 % on the head.
2. Swap lines at once and blend flat shadows softly. A blended line is a double line, a swapped shadow is a flash.
3. The ponytail is one whole drawing that slides behind her neck. The film shows only parts of it, and other parts in each frame.
4. Layers overlap by some pixels, or the background shines through in motion.
5. The speed does not change at a drawing: she leaves it in the direction she came from.

**A still body with a turning head.** Bending the shoulders back did not work.
→ One torso, and from each drawing only the head, the neck and the ponytail, through masks. The neck goes on below the collar. The next entry took this further: the same clothes are used all the time.

**Her hair changed her clothes when her head moved.** In a film frame a lock and the jacket behind it are one patch of lines. The lock was cut out together with bits of lapel and collar, and every drawing brought other bits. Pale marks, dark crumbs and skin-coloured spots flickered beside the locks.
→ Clothes and head are drawn separately now:
1. There is one set of clothes for all 119 drawings. They drift sideways by a few pixels when her head turns, as in the film, where her body hardly moves: slightly against her head when she looks up, with it when she looks down. The collar also rises and tilts with her head by a few pixels, or it uncovers more of her neck on one side than the film does.
2. The front locks are no longer cut out of anything. Each side is three strands with smooth edges, fitted to all drawings with the same formula. The page draws them anew in every frame, and between two drawings it draws them from curves half way between. Nothing is swapped, so nothing jumps.
3. What a lock used to cover is drawn in: cheek, jaw, neck, collar. The patch has to be one closed area with its whole outline. A patch made of scattered pixels leaves little teeth along the lines. Inside the patch each colour goes on a little under the ones on top of it, but not at its rim: there it would stick out by a pixel or two.
4. The head ends exactly at the jaw line. Where a lock used to cover that line, it runs on as a curve of the same width until it is under the hair. Nothing of the old drawing stays outside it: crumbs of the old lock's outline and a sliver of cheek beside the hair are exactly the specks that flicker when she moves.
5. The strands of one lock part only towards their tips. Further up they overlap, or skin shows between them.
6. The neck is a layer of its own, skin between two even lines, from the jaw down behind the collar. Where the drawing of the head brings the first bit of such a line, the rest goes on from there, at the same width. The head ends in the row where the outline of the chin turns into the side of the neck. If it takes more of that side along, two lines run next to each other. The end of the collar goes behind the neck, because the neck is somewhere else in every drawing and the clothes are not.
7. A lock begins further up, behind the head. Half way between two drawings head and lock can come apart by a pixel or two, and the background flashed in the crack. A strip of hair behind the head, 44 pixels up and 5 pixels narrower on each side, closes it and cannot be seen at rest. Gaps narrower than about 5.5 pixels are closed softly in the last drawing step with the darkest line next to them: fully up to 3 pixels, then less and less. A hard limit would switch specks on and off in motion. Lonely faint traces with nothing around them are dropped.
8. On the outside of the hair everything above the lock stays as it was drawn. The rule that removes crumbs had shortened the thin curved ends of the small side locks. A thin part that grows out of the hair and ends in a point is not a crumb. Neither is an ear.
9. Torn places that no rule repairs are drawn by hand: a few points per curve, one line width (`HAND` in `strands.py`, 56 drawings).
10. Look for gaps in a mask in its shapes, not in its pixels. Filling a polygon on a bitmap also paints its rim, so a slit narrower than two pixels disappears there and still shines through on the page. Small holes in the outline of the head are closed in the polygon itself.
11. Clothes that stay in place uncover things. In the film her shoulder hid the end of the ponytail; now it showed beside the shoulder, cut off by a straight line. Every strand of it ends in its own point now (`tip()`).
12. The check is a sheet of close-ups of all 238 places where a lock begins, on pink. It shows holes in the cheek, leftovers of the collar in her hair, strands cut off flat and single thorns. A second sheet puts the old page above the new one, also for places the change was not meant to touch. That one showed teeth on her chin that nobody had looked for, and later the shortened side locks. At the end a script (`tools/procedural/svg/holes.cjs`) goes through all 129 ways in several positions and lists closed holes with background in them.

**Her neck stuck out beside her collar.** The clothes are the same in every drawing now, but each neck still went down where its own film frame had it. In 55 of 119 drawings it passed the collar, by up to 20 pixels, and on the side of the ear it looked 25 to 39 pixels longer than in the film.
→ The neck starts where the film has it and runs smoothly into one fixed place inside the collar (`HOME` in `strands.py`). The collar tilts with her head (`SWAY` and `SIDE` in `gaze.js`). A mask of the neck minus a mask of the collar is empty in all 119 drawings. The length on the side of the ear is within about 15 pixels of the film. In two places the neck stays 20 to 30 pixels shorter, because her body does not turn with her head: on the far side when she looks to the right of the picture, and on the side of the ear when she looks 22 to 33 degrees to the left.

**Her neck looked crooked.** One side stood almost upright and the other leaned inwards, most of all when she looked up and a little to the side.
→ The top of the neck was right, because it follows the jaw. The base was wrong: on the page the clothes always moved with her head by half a pixel per degree. In the film they go half a pixel per degree the other way when she looks up, and with her head only when she looks down. That difference became a slant. The rule now depends on how far her head is tilted (`ASIDE` in `gaze.js`, `drifted()` in `strands.py`), and the base has the width it has in the film (`HOME`). The slope of the sides of the neck was 12.5 percentage points off the film before and is 5.6 now (median of 86 sides).
→ The first try used one direction for all poses and made looking down worse. Measure her body in the film at the shoulders and seams. The opening of the collar changes shape when her head turns, so it says little about where her body is.
→ Patches drawn by hand beside a line stay where they are when the line moves. A short script lists every patch that covers the new line, and all 119 necks were looked at again up close.

**A corner of hair hung in the air behind her ear.** Taking the front locks out of the drawings also took the hair at her nape that lay under them.
→ The lower edge of that hair is read from the film where it shows (`hem()`), and a smooth curve leads it on to the neck or under the lock (`nape()`). Hair colour fills only what is empty above it. Where the film shows too little of the edge, a few points are typed in (`HEM`). The line of the neck starts in one line with the edge above it (`JOIN`).

**The side of her neck had no outline, and the black line began with a step.** Under the jaw the shaded skin bordered directly on the dark hair at her nape, stood out a few pixels, and the line of the neck started lower down with a flat end.
→ In these drawings the line and the hair behind it are typed in as a few points (`HAND` in `strands.py`): 72, 422 to 425, 430 to 435, and the corner under the ear in 609, 612, 613 and 626 to 629. Small patches of skin between two strands and one stray shadow went the same way. Half of those patches showed up in close-ups, the other half only in a search for small light areas with a dark line all round.

**A side lock did not carry on the lines of the head.** Where a lock begins, its outlines sat up to a few pixels beside those of the drawing above, and its shade began with a horizontal cut.
→ A lock now takes over position and width of the lines it meets and reaches its own shape further down (`crown()` in `strands.py`, `edges()` in `drawing.js`). Half way between two drawings the bending mesh leads the lines of the head to the lines of the lock (`led()`). `seams.py` measures how far the two miss each other on the way: the outer line is off by more than 6 pixels in 0 of 516 places, before in 7. The inner line still misses more often, mostly where the head hides it. At rest, bends of 2 to 3 pixels remain in places on the far side of the face.

**A grey rectangle flashed on her cheek half way between two drawings.** On ten ways a lock changes from behind the head to in front of it, and the edge that the cheek normally hides showed through.
→ On these ways the hidden edge runs along the outline of the cheek (`tucked()`).

**The shine in her hair came and went between neighbouring drawings.** The film shows a highlight brighter in one frame and darker in the next, so the tracing found it in one drawing and not in its neighbour.
→ Every highlight is carried to the neighbouring drawing through the mesh that bends one into the other, and those without a partner are listed. Two causes came out. In 617 and 433 to 439 large highlights had been read as plain hair; they have their colour back (`relit()`). At the edge of the hair a streak really does end; it now goes on for a few more drawings, narrower each time (`faded()`, `FADES`).
→ `faded()` first drew extra strokes beside her face. It only works on the strip along the edge of the hair now, 19 pixels wide, and only on the upper part of the head.
→ Shine without a partner went down from 79,000 to 60,000 square pixels over all ways. What is left is mostly the same streak with a different length.

**The thin strand at her temple disappeared from one drawing to the next.** It is one shape over a dozen drawings, but the tracing lost it or cut it off wherever it lay close to the rest of the hair.
→ It is typed in as two curves on 20 drawings (`STRAND`). Half way between two drawings both lead the outer edge of the hair to the same place (`met()`). At the worst spot the outline used to jump by 4,150 square pixels, now by 820.
→ Used on every way, `met()` made those worse on which the ponytail changes. It stays on the ten ways where the measurement improved (`MEET`).

**Her neck jumped when she looked down and turned her head.** The neck was bent with the same mesh as the face. When she looks down her chin travels far, and it took the neck along.
→ The neck has a mesh of its own (`upright()` in `gaze.js`). For every way `guided()` works out where its two sides lie half way in both drawings and leads them to one place. They are 0.2 pixels apart now (median of 258 sides, 4.6 at most); it was 4.6, and 58 at most.
→ The neck then no longer moved with the lock beside it, and on six ways a gap opened between the two. On ten drawings the dark hair behind the neck goes on a little way under the lock (`backed()`, `BACK`). When one part gets a movement of its own, compare the gaps on all ways before and after.
→ On the longest way down her chin jumped as well, by 18 pixels. The lower edge of the face now meets half way too (`dropped()`, `CHIN`), within 4 pixels. The quickest way to see such a jump: lay the frame just before the change of drawing and the one just after it over each other in two colours.

## Whole figure

**Her shoulder stretched like rubber when the mouse moved fast.** One drawing per pose was bent by a mesh.
→ No mesh. Every pose is a loop of real drawings with its own way in and out, and only the irises follow the pointer.

**A pose jumped back to its start with a cross-fade.**
→ The way back is made of drawings too. Nothing fades.

**Pulling her arms and legs (a rig) gave arms like noodles.** One drawing of an arm cannot be bent at the elbow.
→ Removed. A rig needs a set of drawings for each limb.

## Walking

**She walked like a robot.** Three causes, found by putting a film of the same route next to the page:
- She turned on the spot before she set off. → People turn while they walk. The first step already goes in the new direction.
- One drawing of the ten in a double step was missing, so she stood still for a tenth of a second in every cycle. → Check that every moment of the step has a drawing in every direction.
- The film had been in slow motion. That gives more drawings, but a stiff body. → Normal speed, a new drawing every 3 frames.

**Treadmill films had no turns.**
→ A film in which she walks along a path painted on a green floor with a grid. The grid gives her position in metres in every frame. A second film has the same square standing on its corner, for the diagonals.

**Her feet slid.** The figure moved by an average speed.
→ The boot on the floor stays exactly where it is, and the next drawing is placed by that boot.

**She floated, although each drawing was off by only 1 or 2 cm.** The distance still missing to the goal had been spread evenly over all drawings.
→ First change the row of steps so that little is missing. Then hide the rest only while a foot is being put down, at most 3 cm a drawing, and nothing while both boots stand.

**She walked a full circle to sit down on a sofa right beside her.** The rule "always turn while walking" was applied everywhere.
→ When the goal is within reach or behind her, she turns with a few small steps.

**The next drawing was chosen by the nearest angle,** which gave sudden changes and walking in circles.
→ Plan the whole way at once and look for the cheapest row of drawings. It takes about 0.02 s.

## Sofa and desk

**She stood to attention before she sat down.** The "robot" was in the joins, not in the walk: every way ended upright and every scene began upright.
→ The last step is already the turn, and the turn runs into sitting down. When she gets up, the first step starts before she is straight.

**Smoothing her skirt before sitting down got lost** when the standing was cut out.
→ List the gestures in a passage before shortening it, and decide on each one.

**Shadows flickered while she lay down.** Each 8K picture was drawn separately, so every shadow edge was somewhere else.
→ Fewer and simpler shadows, and shadows that travel with her body through neighbouring drawings.

**Buttons, pocket and hem changed from drawing to drawing.** Same cause.
→ The front of the jacket is drawn from curves once and carried through all poses. The same goes for the back of the skirt, the ponytail and the hands.

**There was no room for her legs under the desk.** The desk had drawers.
→ The drawers and the board under the top were removed, and the hidden knee and boot were drawn in.

**The room was too plain next to her.** It was made of boxes drawn by code.
→ Code draws a flat sketch with the camera of the room, NB3 paints over it without moving anything. This is how furniture and figure fit to the pixel.

## Cutting out

**Light crumbs around her hair, holes in her jacket.** The cream jacket is close to the colour of the wall.
→ The colour of one pixel does not decide. A closed area bordered by ink is background or figure as a whole. Check every drawing on red.

**White triangles between arm and body.** The script removed only the background that was connected to the outside.
→ Look for closed gaps separately, and look at all drawings near the hands, not at a sample.

**Green edges on hair, and entirely green flying strands.** Films keep colours at half the resolution of the brightness.
→ Take the edge from brightness and the colour from inside the strand.

**Hairlines on the white collar in the exported SVG files.** A browser cuts every shape of a clipped group on its own, so the dark shapes below shine through along the edge of the clip.
→ Masks instead of clips: the group is drawn whole and cut once.

**A light rim along her skirt when she sat on the chair.** Her shadow on the seat no longer had the colour of wood.
→ Compare with a film frame of the empty chair in the same place.

**The green mask still left traces** on single pictures.
→ NB3 can return a picture with a transparent background. That is better than any mask for stills. Hundreds of film frames are still cut by script.

## The page

**Zooming cut her in half, and the top of her head was missing at one moment of sitting down.** The sheet she is painted on was as large as the drawing before it.
→ The sheet takes the size of the drawing it is going to hold, with a margin.

**Holes appeared in her head when she lay down.** Shapes that only touched each other left hairline gaps.
→ One closed colour lies under all of her, and the shapes go a little beyond their edge.

**WebGL frames were empty when recorded.** The browser clears the canvas after it has been shown.
→ Draw and read in one call.

## Tried and dropped

| Idea | Why it was dropped |
| :--- | :--- |
| A scene drawn only by code, four versions | The face lost its shape in motion |
| One drawing in layers, bent by code | Looks like cut paper |
| A mesh over the whole body | Stretches shoulders |
| A rig to pull her limbs | Arms like noodles, skirt over legs |
| A 3D model flattened to look drawn | Did not look like her |
| Film frames enlarged by a neural network, then traced | Worse than new 8K pictures |
| A turntable film | Looks like a figurine |

## What is still not right

- The ponytail is one drawing that slides, so it does not swing when she looks around. On some ways its tip still jumps.
- The same highlight can be longer in one drawing of the head than in the next.
- Walking has a fixed set of directions. In the drawn room she takes six fixed ways between three places.
- The page data is 168 MB. It loads in parts, but a phone on a slow network has to wait.
- Kling adds a small vent to the back of her jacket, even when told not to.
- One frame of the gesture in which she tucks a strand of hair behind her ear is blurred.
