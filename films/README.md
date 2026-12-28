# Films

Generated with Kling 4.5 (image to video, 1080p, 24 frames a second) from NanoBanana 3 pictures. They are the source of Sera's movement. The prompts are in [docs/PROMPTS.md](../docs/PROMPTS.md).

| Folder | Films | What they gave |
| :--- | :--- | :--- |
| `head_turn` | `film_1_turns` 20 s, `film_4_down` 9 s, `film_5_round` 10 s, `film_6_low` 10 s | The 119 drawings of her head |
| `poses` | `kling_poses` 11 s, `kling_walk` 5 s, pictures in `nb3` | The tab Poses |
| `sofa_nap` | `film` 15 s | The tab Sofa |
| `room_films` | `walk` 15 s, `turn` 5 s, `sit` 4 s, `nap` 15 s, `desk` 4 s, `write` 5 s | The scenes in the room. `sheet.jpg` shows all six. |
| `room_walk` | `walk` 15 s (slow motion), `turn` 5 s (with steps) | The turn. The slow walk was too stiff. |
| `room_reference` | `film` 10 s | A walk through the room to compare the page with |
| `room_round`, `room_slant` | `film` 15 s each | The walk that was kept: along a path on the floor, straight and diagonal |
| `room_idle` | `hair`, `yawn`, `jacket`, 5 s each | Small gestures while she stands |
| `room_pass` | `film_home_sofa` 6 s, `film_sofa_desk` 8 s, `film_desk_home` 6 s | How she goes from one task into the next |

Comparisons:

- `head_turn/side_by_side.mp4`: film on the left, the same turn drawn by code on the right; `code_version.mp4` alone. `eyes_compared.jpg`, `poses_compared.jpg` and `hair_before_after.jpg` show stills.
- `sofa_nap/side_by_side.mp4`: film above, curves below.
- `poses/poses_compared.jpg`: one pose four ways.
- `room_reference/film_and_page.mp4`: the same route in the film and on the page.
- `room_pass/film_and_page.mp4`: film, page before, page after. `steps_before_after.mp4`: feet that float and feet that stay.

Other files: `*_plate.webp` are the empty sets, `plans/*.json` say which frames make one drawing, `film6_mark.json` says where a stray mark lies in film 6.
