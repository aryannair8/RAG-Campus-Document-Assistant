"""Render the demo output and result tables to PNG screenshots (reads results/)."""
import json
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont

font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 14)


def render(lines, path, width=130):
    out = []
    for raw in lines:
        out += textwrap.wrap(raw, width, subsequent_indent="    ") or [""]
    w = int(max(font.getlength(l) for l in out)) + 30
    img = Image.new("RGB", (w, len(out) * 17 + 20), "#1e1e1e")
    d = ImageDraw.Draw(img)
    for i, l in enumerate(out):
        d.text((15, 10 + i * 17), l, font=font, fill="#d4d4d4")
    img.save(path)


skip = re.compile(r"Warning|warn|symlink|HF_TOKEN|Loading weights|Developer|langchain_community|^$")
demo = [l.rstrip() for l in open("results/pipeline_demo.txt", encoding="utf-8") if not skip.search(l)]
render(demo, "screenshots/pipeline_demo.png")

cache = json.load(open("results.json", encoding="utf-8"))
import run_eval as E  # noqa: E402

base = cache["base (chunk 800, k=4, similarity)"]
lines = ["Evaluation: chunk 800, k=4, similarity search", ""]
for i, (q, exp, _) in enumerate(E.QUESTIONS):
    r = base[str(i)]
    lines += [f"Q{i + 1}: {q}", f"   expected: {exp}", f"   answer:   {r['answer'].strip()[:150]}", f"   correct:  {'Y' if r['ok'] else 'N'}", ""]
lines.append(f"Accuracy: {sum(r['ok'] for r in base.values())}/10")
render(lines, "screenshots/evaluation_base.png")
render([l.rstrip() for l in open("results/experiments.md", encoding="utf-8")], "screenshots/experiments_table.png", 150)
print("ok")
