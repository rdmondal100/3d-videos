---
name: finish-video
description: The last step for every video in this repository. Use as soon as the owner approves the final HD video ("approved", "looks good", "final", "make the SEO pack", "put it in Drive"). Researches the topic, writes the SEO pack, makes the cover and subtitles, and uploads the folder to the channel's Google Drive folder.
---

# Finish a video

Talk to the owner in short plain sentences.

## 1. Approval
- The owner must have said that the final HD video is good. Asking for the HD render is not approval of the HD video. If it is unclear, ask once.
- After any change to the story, render HD again and get a new approval. `finish.py` refuses a video from an older story version.

## 2. Look at Drive first
- In Google Drive, find the channel folder by its name. Videos made here go to `Wonder in 60`. The owner said so, so do not choose by the story. Use the other channel, `Silly But Genius`, only if the owner asks for it.
- Read `START_HERE_seo-guide.md` and the newest `_seo-pack.md` there. If they changed, follow the newer style.
- List the numbered folders. Use the next free number. If this story already has a folder, use that one and never upload a file twice.
- Check who can open the channel folder, and tell the owner if it has a public link.

## 3. Research
- Search YouTube and the web for the same story. Note the closest videos, their titles, and views and age if you can really see them.
- Collect the search words people use. Check every fact in the script and find one good source page.
- Never invent a view count, a search phrase or a fact. Say in the pack what you could not check.

## 4. Write `stories/<name>/seo.json`
Copy the shape of `stories/buried-tomatoes/seo.json` and write new text for every field.
- Titles: under 70 characters, clear without the video, and they do not give away the ending.
- YouTube: search phrase in the first line, 3 hashtags, tags up to 500 characters, and the parts `True:`, `Made up:`, `Made simpler:` and the source link.
- Instagram and TikTok: 5 hashtags. Facebook: a small story and a question, with the source in the first comment.
- Set `channel`. Each channel has its own playlist and closing line, listed in `CHANNELS` in `finish.py`.
- Each platform gets its own text. No long dashes, simple English.
- Cover: a moment with both characters and a strong face, and at most five words.
- Answers for people who doubt the facts, using only facts you checked.

## 5. Make the folder
Run from the repository. `--out` must be inside the session's scratchpad or main working folder, because the Drive tool can only send files from there.

```sh
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a python finish.py stories/<name> --engine <engine> --number <N> --out <scratchpad>/pack --approved
```

If it stops, fix what it lists. Then look at the cover, and read the subtitles and the pack once.

## 6. Upload
- Create the folder it names inside the channel folder.
- Upload each line marked `upload` with the Drive `create_file` tool: `disableConversionToGoogleType` true, the printed type, and the printed `sha256:...` text as `base64Content`.
- The Drive connector takes files up to about 7 MB, so the video is marked `TOO BIG`. Send that file to the owner with its exact name and the link to the new Drive folder, and ask them to drop it in. Do not shrink it or split it.
- List the Drive folder and compare names and sizes with what `finish.py` printed.

## 7. Tell the owner
- Give the folder link, the title to use, and what is still open, such as the video.
- The guide in the channel folder usually cannot be changed from here. Give the owner the one line to add to its table.
- Only for `Silly But Genius`: the folder also gets a `_post.json`. Say that it still has to be added to `posts.json`.
- Posting is a separate job. Never post without a clear "go".
- Commit `seo.json`. Never commit the video or the voice.
