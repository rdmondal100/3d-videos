"""Turn an approved video into its Drive folder: video, cover, subtitles and SEO pack.

xvfb-run -a python finish.py stories/buried-tomatoes --engine path/to/animation-engine --number 14 --approved
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from render import SIZES, load, story_key

CONNECTOR_LIMIT = 7_000_000  # bytes, about what the Google Drive connector accepts

# Each channel has its own playlist and closing line. Only Silly But Genius keeps a posts.json.
CHANNELS = {
    "Wonder in 60": dict(playlist="Crazy ideas that worked", closing="Animated true ideas, about a minute each. Subscribe for the next one.", post_entry=False),
    "Silly But Genius": dict(playlist="Silly ideas that worked", closing="Silly But Genius: ideas that look ridiculous until they work. New stories every week.", post_entry=True),
}


def problems(seo, seconds):
    """Everything that breaks a platform limit or one of the channel's own rules."""
    yt, out = seo["youtube"], []

    def need(ok, text):
        if not ok:
            out.append(text)

    channel = CHANNELS.get(seo["channel"])
    if not channel:
        return [f"unknown channel '{seo['channel']}', use one of: {', '.join(CHANNELS)}"]
    need(yt["playlist"] == channel["playlist"], f"the playlist for {seo['channel']} is \"{channel['playlist']}\"")
    need(channel["closing"] in yt["description"], f"the YouTube description needs the {seo['channel']} closing line: {channel['closing']}")
    for other in CHANNELS.keys() - {seo["channel"]}:
        need(other.lower() not in json.dumps(seo).lower(), f"the text names the other channel, {other}")
    for t in [yt["title"], *yt["backup_titles"]]:
        need(len(t) < 70, f"title is {len(t)} characters, keep it under 70: {t}")
    need(len(yt["backup_titles"]) == 2, "give exactly two backup titles")
    need(len(yt["description"]) <= 5000, "YouTube description is over 5000 characters")
    need(len(yt["tags"]) <= 500, f"YouTube tags are {len(yt['tags'])} characters, the limit is 500")
    tags = lambda text: re.findall(r"(?<!\S)#\w+", text)
    need(len(tags(yt["description"])) == 3, "YouTube description needs exactly 3 hashtags")
    need(len(tags(seo["instagram"]["caption"])) == 5, "Instagram caption needs exactly 5 hashtags")
    need(len(tags(seo["tiktok"]["caption"])) == 5, "TikTok caption needs exactly 5 hashtags")
    for word in ("True:", "Made up:", "https://"):
        need(word in yt["description"], f"YouTube description is missing '{word}'")
    need("https://" in seo["facebook"]["first_comment"], "the Facebook first comment needs the source link")
    need(len(seo["cover"]["text"].split()) <= 5, "the cover text is over five words")
    need(seo["replies_if_challenged"], "add answers for people who doubt the facts")
    need(seconds <= 180, "over 3 minutes, so YouTube will not treat it as a Short")
    text = json.dumps(seo)
    need(not re.search(r"TODO|TBD|XXX", text), "there is unfinished text in seo.json")
    return out


def probe(video):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(video)]
    info = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    size = next((s["width"], s["height"]) for s in info["streams"] if s["codec_type"] == "video")
    return float(info["format"]["duration"]), size, any(s["codec_type"] == "audio" for s in info["streams"])


def subtitles(words, limit=40):
    """Readable lines that follow the recorded voice."""
    lines, line = [], []
    for i, w in enumerate(words):
        line.append(w)
        text = " ".join(x["w"] for x in line)
        after = words[i + 1] if i + 1 < len(words) else None
        stop = re.search(r'[.!?:]["\']?$', w["w"]) or (w["w"].endswith(",") and len(text) > limit * 0.55)
        if not after or stop or len(text) + len(after["w"]) >= limit or after["s"] - w["e"] > 0.6:
            lines.append([line[0]["s"], w["e"], text])
            line = []
    for a, b in zip(lines, lines[1:]):
        a[1] = min(b[0], max(a[1] + 0.25, a[0] + 0.7))

    def clock(t):
        ms = round(t * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"

    return "".join(f"{i}\n{clock(a)} --> {clock(b)}\n{text}\n\n" for i, (a, b, text) in enumerate(lines, 1))


def cover(folder, spec, dest):
    """One clean frame of the film, without the caption, with a few big words."""
    import cv2 as cv
    import numpy as np
    from engine.export import _label
    from engine.renderer import Renderer

    scene, _ = load(folder)
    frame = Renderer(scene, SIZES["preview"]).draw(round(spec["time"] * scene.fps))
    h, w = frame.shape[:2]
    lines = spec["text"].split("\n")
    for i, text in enumerate(lines):
        im = _label(text)
        scale = min(w * 0.88 / im.shape[1], 0.95)
        im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        y = round(spec.get("y", 0.72) * h + (i - (len(lines) - 1) / 2) * 220 - im.shape[0] / 2)
        x = (w - im.shape[1]) // 2
        roi = frame[y : y + im.shape[0], x : x + im.shape[1]]
        roi[:] = roi + im[:, :, 3:] / 255.0 * (im[:, :, 2::-1].astype(np.float64) - roi)
    if not cv.imwrite(str(dest), frame, [cv.IMWRITE_JPEG_QUALITY, 92]):
        raise SystemExit("The cover could not be saved")


def pack(seo, seconds, name):
    """The SEO pack, laid out like the other packs on the channel."""
    yt, fb, ig, tk, more, look = (seo[k] for k in ("youtube", "facebook", "instagram", "tiktok", "optional", "research"))
    box = lambda text: f"```\n{text}\n```\n"
    length = "Over one minute, so the length is fine for TikTok Creator Rewards." if seconds > 60.5 else "**Not over one minute, so do not count on TikTok Creator Rewards.** It is fine everywhere else."
    rows = "".join(f"| {a} | {b} |\n" for a, b in look["videos"])
    extra = {"threads_and_x": "threads and x", "pinterest_title": "pinterest title", "pinterest_description": "pinterest description", "snapchat_spotlight": "snapchat spotlight"}
    return "\n".join([
        f"# {seo['story']}: SEO pack\n",
        f"Video: {seconds:.1f} seconds, 1080x1920. {length}\n",
        f"## What the research showed (checked {look['checked']})\n",
        f"**Read this first:** {look['read_first']}\n",
        f"| {look['columns'][0]} | {look['columns'][1]} |\n|---|---|\n{rows}",
        f"**Our angle:** {look['angle']}\n",
        f"**The first two seconds:** {look['first_two_seconds']}\n",
        f"**Search words used:** {look['searches']}\n",
        "---\n\n## YouTube Shorts\n",
        "**Title (use this)**\n" + box(yt["title"]),
        "**Second title, if the first is weak after 72 hours**\n" + box(yt["backup_titles"][0]),
        "**Third title**\n" + box(yt["backup_titles"][1]),
        "**Description**\n" + box(yt["description"]),
        "**Tags**\n" + box(yt["tags"]),
        "**Pinned comment**\n" + box(yt["pinned_comment"]),
        f"**Settings:** Category {yt['category']}. Playlist: \"{yt['playlist']}\". Upload the .srt file as English subtitles. The choice \"made for kids\" or not is the owner's. {seo['voice_note']}\n",
        "---\n\n## Facebook Reels\n",
        box(fb["text"]) + "**First comment**\n" + box(fb["first_comment"]),
        "---\n\n## Instagram Reels\n",
        box(ig["caption"]) + "**Alt text**\n" + box(ig["alt_text"]),
        "---\n\n## TikTok\n",
        box(tk["caption"]),
        "---\n\n## Other places\n",
        *[f"**{label}**\n" + box(more[key]) for key, label in extra.items()],
        f"---\n\n## Cover\n`{name}_cover_1080x1920.jpg`\n",
        "## First hour\n" + "".join(f"{i}. {x}\n" for i, x in enumerate(seo["first_hour"], 1)),
        "## What to say if challenged\n" + "".join(f"- **{x['comment']}:** {x['answer_from_these_facts']}\n" for x in seo["replies_if_challenged"]),
    ])


def write_post(files, seo, number, drive):
    """The entry this video needs in the channel's posts.json."""
    post = {"post_number": number, "story": seo["story"], "planned_time": None, "files": {k: f"{drive}/{f.name}" for k, f in files.items() if k != "post"}}
    post |= {k: seo[k] for k in ("youtube", "facebook", "instagram", "tiktok", "optional", "replies_if_challenged")}
    files["post"].write_text(json.dumps(post, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--number", type=int, required=True, help="next free folder number in the channel's Drive folder")
    p.add_argument("--out", type=Path, help="where to put the finished folder (default: the story's out/pack)")
    p.add_argument("--approved", action="store_true", help="only after the owner has said the final video is good")
    a = p.parse_args()
    if not a.approved:
        raise SystemExit("Stopped: the final video needs the owner's approval first. Then run again with --approved.")
    sys.path.insert(0, str(a.engine.resolve()))

    seo = json.loads((a.folder / "seo.json").read_text(encoding="utf-8"))
    video = a.folder / "out" / "preview.mp4"
    if not video.exists():
        raise SystemExit("Stopped: render the HD video first (render.py --quality preview).")
    stamp = video.with_suffix(".key")
    if not stamp.exists() or stamp.read_text().strip() != story_key(a.folder):
        raise SystemExit("Stopped: the story changed after this HD video was rendered. Render it again.")
    seconds, size, sound = probe(video)
    wrong = problems(seo, seconds)
    if size != (1080, 1920) or not sound:
        wrong.append(f"the video is {size[0]}x{size[1]}, sound: {sound}")
    if wrong:
        raise SystemExit("Stopped, fix these first:\n- " + "\n- ".join(wrong))

    words = json.loads((a.folder / "words.json").read_text(encoding="utf-8"))
    slug = re.sub(r"[^a-z0-9]+", "-", seo["story"].lower()).strip("-")
    drive = f"{a.number:02}_{slug.replace('-', '_')}"
    dest = (a.out or a.folder / "out" / "pack") / drive
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    files = {k: dest / f"{slug}{end}" for k, end in dict(video="_1080x1920.mp4", cover="_cover_1080x1920.jpg", subtitles="_captions_en.srt", seo_pack="_seo-pack.md", post="_post.json").items()}
    if not CHANNELS[seo["channel"]]["post_entry"]:
        del files["post"]
    shutil.copyfile(video, files["video"])
    cover(a.folder, seo["cover"], files["cover"])
    files["subtitles"].write_text(subtitles(words), encoding="utf-8")
    files["seo_pack"].write_text(pack(seo, seconds, slug), encoding="utf-8")
    if "post" in files:
        write_post(files, seo, a.number, drive)

    print(f"Drive folder: {seo['channel']}/{drive}")
    mime = dict(video="video/mp4", cover="image/jpeg", subtitles="text/srt", seo_pack="text/markdown", post="application/json")
    for k, f in files.items():
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        size = f.stat().st_size
        how = "TOO BIG for the Drive connector: send it to the owner" if size > CONNECTOR_LIMIT else "upload"
        print(f"{how} | {f.name} | {mime[k]} | {size} bytes | sha256:{digest}:{f.resolve()}")


if __name__ == "__main__":
    main()
