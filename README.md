# 3d-videos

Animated 9:16 Shorts made in code with [animation-engine](https://github.com/nocodehack/animation-engine) (Apache 2.0).

- `stories/buried-tomatoes/`: "The Man Who Buried His Tomatoes". `scene.py` is the animation, `desert.glsl` the desert look and `words.json` the narration timing. The film runs 89.6 s in 35 shots, and scene time is narration time.
- `render.py`: renders a story in parallel on a machine without a GPU.

Put the narration at `stories/buried-tomatoes/voice.mp3` (not stored here), then:

```sh
LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 xvfb-run -a python render.py stories/buried-tomatoes --engine path/to/animation-engine
```

The video lands in `stories/buried-tomatoes/out/draft.mp4`. Use `--quality preview` for 1080x1920, which lands in `out/preview.mp4`. If a render is stopped, run the same command again and it carries on.

## The last step: SEO pack and Drive

After the owner approves the HD video, `finish.py` checks it and makes the channel folder: video, cover, English subtitles, SEO pack and post entry. The words come from the story's `seo.json`.

```sh
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a python finish.py stories/buried-tomatoes --engine path/to/animation-engine --number 6 --approved
```

Claude follows `.claude/skills/finish-video/SKILL.md` to do the research, write `seo.json`, run this and upload the folder to Google Drive.
