# SVG files

Open them in Inkscape, Illustrator, Figma or a browser. Every shape is separate, and the layers have names.

- `poses/`: ten poses, 2000 pixels to a metre. `sera_stand.svg` has the layers `colours`, `shadows`, `lines`, `details`, `eyes_open` and `eyes_shut` (hidden; swap the two for a blink).
- `heads/`: all 119 drawings of her head and shoulders. Layers from back to front: `pony_tail`, `collar_back`, `neck`, `clothes`, `chin_shadow`, `hair_behind`, `head`, `eyes`, `hair_over_eyes`, `hair_front`. The clothes are the same in every file. The number is the one in the page's data.
- `room.svg`: the room without her. Layers: `colours`, `lines`, `furniture`.

They are exported from the data of the page:

```bash
python3 tools/procedural/svg/single.py OUT stand room walk/12=walk lie/97=sleep
node tools/procedural/svg/heads.cjs OUT
```
