# Sera

An anime character drawn entirely with SVG curves. She looks at your cursor, talks, walks around her room, writes at her desk and takes a nap on the sofa, all in a plain web page with no libraries.

**[Live demo: sera.1ai.pl](https://sera.1ai.pl/)**

| Her head follows the pointer | Her room, every line of it a curve |
| :---: | :---: |
| <img src="showcase/gaze.gif" width="380" alt="Sera's head and eyes follow a red dot that moves around the picture"> | <img src="showcase/room.gif" width="560" alt="Sera walks to the sofa, sits down, takes off her boots and lies down"> |
| [Film](showcase/gaze.mp4) | [Film](showcase/room.mp4) |

## How she is drawn

Lines, a flat colour, one step of shadow on top. The eyes are ellipses. Nothing in the drawings is a picture.

![Lines, flat colour, shadows, and all of it together](showcase/steps.jpg)

Because they are curves, you can zoom in as far as you like:

![The same file at three sizes: face, eye, hand](showcase/zoom.jpg)

On the left is the 8K picture the standing figure was read from, on the right the SVG:

<img src="showcase/nb3_and_svg.jpg" width="620" alt="The NanoBanana 3 picture next to the SVG drawing">

### Next to automatic tracing

The same picture turned into SVG in four ways. "My Flow" is the method from this repository, the file is [`sera_stand.svg`](svg/poses/sera_stand.svg).

<img src="showcase/svg_comparison.gif" width="760" alt="One eye filling the screen: the original picture, then Adobe, Opus 5.5, Opus 5.6 and My Flow, then all five irises side by side">

[Film, 68 seconds](showcase/svg_comparison.mp4)

| | File size | Paths |
| :--- | ---: | ---: |
| My Flow | 296 KB | 484 |
| Adobe | 703 KB | 639 |
| Opus 5.5 | 2.7 MB | 4,891 |
| Opus 5.6 | 3.0 MB | 8,528 |

Opus 5.5 and Opus 5.6 are Claude models asked to make an SVG from the picture; both used the VTracer tracer. The Opus 5.5 file was traced from a small copy of the picture, 1333 x 2000 pixels, which costs it detail. The Adobe file came with a solid black background layer, hidden in the film.

### Poses and heads

Ten of her poses and 24 of the 119 drawings of her head:

![Ten poses](showcase/poses.jpg)

![Head drawings](showcase/heads.jpg)

## Run it

```bash
cd web/sera && python3 -m http.server 8000
```

Then open `http://localhost:8000/`. `room.html` shows only the drawn room, full screen.

| Tab | What it shows |
| :--- | :--- |
| Gaze | Head and eyes follow the pointer. `Look around` lets her choose by herself, `Body still` keeps her shoulders in place, `Talk` gives her a voice. |
| Poses | Whole figure: stands, waves, hands on hips, walks, sits, lies, naps |
| Room | A room you can walk her through, as pictures from the films |
| Sofa | The nap, straight from the film |
| Lines | Standing Sera and the room as curves, next to the pictures they came from, zoom up to 45 times |
| Drawn room | The living room made of curves only |

## What is in here

| Folder | Contents |
| :--- | :--- |
| [`web/sera`](web/sera) | The page: HTML, CSS, JavaScript and its data |
| [`svg`](svg) | Finished drawings to open in Inkscape, Illustrator or Figma: 10 poses, 119 heads, the room |
| [`skill`](skill) | A skill for AI agents that draws *your* character this way, with scripts, and an example made with it |
| [`tools`](tools) | The scripts that turned films and pictures into curves and movement |
| [`films`](films) | The Kling 4.5 films her movement comes from, and comparisons with the page |
| [`assets`](assets) | Character sheet, NanoBanana 3 pictures (up to 8K), voice lines |
| [`showcase`](showcase) | The pictures on this page |
| [`docs`](docs) | [Method](docs/METHOD.md) · [Problems and how they were solved](docs/PROBLEMS.md) · [Prompts](docs/PROMPTS.md) · [Building the data](docs/BUILD.md) |

The repository is about 700 MB because of the films and the 8K pictures. To get only the page:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/adamnowocin/sera-project && cd sera-project && git sparse-checkout set web/sera
```

## How it was made

1. **A character sheet**, then large clean pictures of single poses from NanoBanana 3 (NB3), on a transparent background.
2. **Short films from Kling 4.5** for movement: turning her head, walking along a path on the floor, sitting down. They start and end on the NB3 pictures.
3. **Scripts read the pictures into curves**: ink as strokes of even width, flat colours from one fixed palette, shadows as shapes. Eyes, nails, laces and the knot of the ribbon are built by hand from simple figures.
4. **The page plays the drawings** and works out the way from one to the next. At rest you always see one clean drawing, never a blend.

It took many wrong turns. The most useful file here is probably [docs/PROBLEMS.md](docs/PROBLEMS.md).

<details>
<summary>What the first versions looked like</summary>

![Four early versions of a scene drawn only by code](showcase/versions.jpg)

Everything written as code, without reading any drawing. The face fell apart as soon as it moved.
</details>

## Made with AI

- The pictures in `assets` and `films/*/nb3` were generated with NanoBanana 3, the films in `films` with Kling 4.5.
- Sera's voice was generated with ElevenLabs.
- The curves, the page and the tools were written together with Claude Code.

Sera Lindholm is an original character. If you publish something made with these files, please say that AI was used.

## Licence

[MIT](LICENSE)
