"""Build every published form of the article, in four languages.

Hand-written sources: English, Traditional Chinese (written Chinese) and Cantonese.
Simplified Chinese is generated from the Traditional Chinese source by zh_cn.py on every build.

  python3 source/build_site.py            # GitHub READMEs + Hugging Face Space + Medium pages
  python3 source/build_site.py --no-tables   # skip re-rendering the Medium table images

Outputs
  README.md / .zh-TW.md / .zh-CN.md / .yue.md   GitHub does not play relative <video>, so these use the GIFs
  hf-space/index.html, zh.html, zh-cn.html, yue.html   static Space, MP4 videos
  medium/en.html, zh-TW.html, zh-CN.html, yue.html   paste-into-Medium pages: tables become PNG, videos become GIF,
                                                every image is an absolute URL so Medium can fetch it
Needs pandoc and opencc-python-reimplemented; table images also need agent-browser (headless Chromium) and Pillow.
"""
import html, os, re, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zh_cn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Pinned to the current commit so a browser, GitHub's CDN or Medium never serves a stale chart or table image.
# Build once, commit (so the images exist at that commit), build again, commit the pages.
REF = os.environ.get("ASSET_REF") or subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    capture_output=True, text=True).stdout.strip() or "main"
RAW = f"https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/{REF}/"
REPO = "https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On"
LANGS = {
    "en": dict(src="looped-transformers-en.md", readme="README.md", medium="en.html", page="index.html", html_lang="en", label="English"),
    "zh": dict(src="looped-transformers-繁體中文.md", readme="README.zh-TW.md", medium="zh-TW.html", page="zh.html", html_lang="zh-Hant", label="繁體中文"),
    "zh-CN": dict(src=zh_cn.DST, readme="README.zh-CN.md", medium="zh-CN.html", page="zh-cn.html", html_lang="zh-Hans", label="简体中文"),
    "yue": dict(src="looped-transformers-簡易版.md", readme="README.yue.md", medium="yue.html", page="yue.html", html_lang="yue-Hant", label="廣東話"),
}
VIDEO = re.compile(r'!\[([^\]]*)\]\(mp4/([^)]+)\.mp4\)')  # sources mark videos as ![title](mp4/x.mp4); editors strip raw <video>
CSS = """body{max-width:780px;margin:0 auto;padding:24px 18px 80px;font:17px/1.75 -apple-system,"Segoe UI","Noto Sans TC","PingFang TC","Noto Sans SC","PingFang SC",sans-serif;color:#212529;background:#fff}
h1{font-size:1.9em;line-height:1.25}h2{margin-top:2em;border-bottom:1px solid #dee2e6;padding-bottom:.25em}
img,video{max-width:100%;height:auto;border:1px solid #f1f3f5;border-radius:6px}
pre{background:#f6f8fa;padding:14px;border-radius:6px;overflow-x:auto;font-size:.85em;line-height:1.5}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.92em}:not(pre)>code{background:#f1f3f5;padding:1px 5px;border-radius:4px}
table{border-collapse:collapse;display:block;overflow-x:auto;margin:1.2em 0}th,td{border:1px solid #dee2e6;padding:7px 12px;text-align:left}th{background:#f8f9fa}
blockquote{border-left:4px solid #e8590c;margin:1.2em 0;padding:.2em 1em;background:#fff4e6}
a{color:#1c7ed6}.lang{text-align:right;font-size:.9em;margin-bottom:1em}
"""


def read(lang):
    s = open(os.path.join(ROOT, LANGS[lang]["src"]), encoding="utf-8").read()
    return s.replace("`file code/", "`code/").replace("`file source/", "`source/")


def pandoc(md, to="html", extra=()):
    return subprocess.run(["pandoc", "-f", "gfm", "-t", to, "--no-highlight", *extra], input=md, text=True,
                          capture_output=True, check=True).stdout


def with_gifs(md):
    return VIDEO.sub(lambda m: f"![{m.group(1)}](gif/{m.group(2)}.gif)", md)


def with_video_tags(md):
    return VIDEO.sub(lambda m: f'<video src="mp4/{m.group(2)}.mp4" autoplay loop muted playsinline controls width="100%" '
                               f'title="{html.escape(m.group(1))}"></video>', md)


def build_readmes():
    for lang, c in LANGS.items():
        switch = " · ".join(v["label"] if k == lang else f"[{v['label']}]({v['readme']})" for k, v in LANGS.items())
        md = with_gifs(read(lang))
        title, rest = md.split("\n", 1)
        foot = ("\n## Rebuilding\n\n`python3 source/build_site.py` regenerates the four READMEs, the Hugging Face Space in `hf-space/` "
                "and the paste-into-Medium pages in `medium/` from the `looped-transformers-*.md` sources (Simplified Chinese is generated from the Traditional Chinese one by `source/zh_cn.py`). "
                "Charts come from `source/make_*.py`. Text and figures are CC BY 4.0, with the original idea and data credited above.\n")
        open(os.path.join(ROOT, c["readme"]), "w", encoding="utf-8").write(f"{title}\n\n{switch}\n{rest.rstrip()}\n{foot}")
        print("wrote", c["readme"])


def build_hf():
    out = os.path.join(ROOT, "hf-space")
    open(os.path.join(out, "style.css"), "w").write(CSS)
    pages = {k: v["page"] for k, v in LANGS.items()}
    for kind in ("mp4", "img"):
        shutil.rmtree(os.path.join(out, kind), ignore_errors=True)
    for lang, page in pages.items():
        md = read(lang)
        title = md.split("\n", 1)[0].lstrip("# ").strip()
        body = pandoc(with_video_tags(md))
        switch = " · ".join(LANGS[k]["label"] if k == lang else f'<a href="{p}">{LANGS[k]["label"]}</a>' for k, p in pages.items())
        open(os.path.join(out, page), "w", encoding="utf-8").write(
            f'<!DOCTYPE html>\n<html lang="{LANGS[lang]["html_lang"]}">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{html.escape(title)}</title>\n'
            f'<link rel="stylesheet" href="style.css">\n</head>\n<body>\n<div class="lang">{switch} · '
            f'<a href="{REPO}">GitHub</a></div>\n{body}</body>\n</html>\n')
        for asset in sorted(set(re.findall(r"\]\(((?:mp4|img)/[^)]+)\)", md))):
            os.makedirs(os.path.dirname(os.path.join(out, asset)), exist_ok=True)
            shutil.copy(os.path.join(ROOT, asset), os.path.join(out, asset))
        print("wrote hf-space/" + page)
    for sub, keep in (("code", lambda f: f.endswith(".py")), ("source", lambda f: f.startswith(("result_", "run_")))):
        dst = os.path.join(out, sub)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for f in sorted(os.listdir(os.path.join(ROOT, sub))):
            if keep(f):
                shutil.copy(os.path.join(ROOT, sub, f), dst)


def split_tables(md):
    """Yield ('text', str) and ('table', str) chunks; fenced code is never treated as a table."""
    out, buf, table, fence = [], [], [], False
    for line in md.split("\n"):
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("|"):
            if buf:
                out.append(("text", "\n".join(buf)))
                buf = []
            table.append(line)
        else:
            if table:
                out.append(("table", "\n".join(table)))
                table = []
            buf.append(line)
    if table:
        out.append(("table", "\n".join(table)))
    if buf:
        out.append(("text", "\n".join(buf)))
    return out


def render_tables(lang, tables):
    from PIL import Image, ImageChops
    tmp = os.path.join(ROOT, "medium", f"_tables_{lang}.html")
    cells = "".join(f'<div class="t" id="t{i}">{pandoc(t)}</div>' for i, t in enumerate(tables, 1))
    open(tmp, "w", encoding="utf-8").write(
        '<!DOCTYPE html><meta charset="utf-8"><style>body{margin:0;background:#fff;font:19px/1.6 ' + ('"Noto Sans CJK SC"' if lang == "zh-CN" else '"Noto Sans CJK TC"') + ','
        'sans-serif;color:#212529}.t{display:inline-block;padding:14px;background:#fff;margin-bottom:30px}'
        'table{border-collapse:collapse;max-width:1080px}th,td{border:1px solid #ced4da;padding:9px 14px;text-align:left;vertical-align:top}'
        'th{background:#f1f3f5}code{font-family:"DejaVu Sans Mono",monospace;font-size:.88em;background:#f1f3f5;padding:1px 4px;border-radius:3px}'
        f'</style><body>{cells}</body>')
    ab = ["agent-browser", "--session", "tables"]
    subprocess.run(ab + ["set", "viewport", "1300", "1000"], check=True, capture_output=True)
    subprocess.run(ab + ["open", "file://" + tmp], check=True, capture_output=True)
    for i in range(1, len(tables) + 1):
        png = os.path.join(ROOT, "medium", "tables", f"{lang}-{i:02d}.png")
        subprocess.run(ab + ["screenshot", f"#t{i}", png], check=True, capture_output=True)
        im = Image.open(png).convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        if box:
            im.crop((max(box[0] - 12, 0), max(box[1] - 12, 0), min(box[2] + 12, im.width), min(box[3] + 12, im.height))).save(png)
    subprocess.run(ab + ["close"], capture_output=True)
    os.unlink(tmp)


def table_alt(table):
    head = [c.strip().replace("`", "") for c in table.split("\n")[0].strip("|").split("|")]
    return " / ".join(c for c in head if c) or "table"


def build_medium(tables_too=True):
    os.makedirs(os.path.join(ROOT, "medium", "tables"), exist_ok=True)
    ui = {"en": ("Copy the article", "Copied. Open a new Medium story and paste.", "How to use: press the button, open a new story on Medium, paste. Tables are images because Medium has no tables; animations are GIFs."),
          "zh": ("複製整篇文章", "已複製。到 Medium 開新文章後貼上。", "用法：按下按鈕，到 Medium 開一篇新文章，貼上。Medium 沒有表格，所以表格是圖片；動畫是 GIF。"),
          "zh-CN": ("复制整篇文章", "已复制。到 Medium 新建文章后粘贴。", "用法：点击按钮，到 Medium 新建一篇文章，粘贴。Medium 没有表格，所以表格是图片；动画是 GIF。"),
          "yue": ("Copy 成篇文", "Copy 咗。去 Medium 開新文章再貼上。", "用法：撳個掣，去 Medium 開篇新文章，貼上。Medium 冇表格，所以表格係圖；動畫係 GIF。")}
    for lang, c in LANGS.items():
        chunks = split_tables(with_gifs(read(lang)))
        tables = [t for kind, t in chunks if kind == "table"]
        if tables_too:
            render_tables(lang, tables)
        md, n = [], 0
        for kind, t in chunks:
            if kind == "table":
                n += 1
                md.append(f"\n![{table_alt(t)}]({RAW}medium/tables/{lang}-{n:02d}.png)\n")
            else:
                md.append(t)
        md = "\n".join(md)
        md = re.sub(r"\]\((gif|img)/", lambda m: f"]({RAW}{m.group(1)}/", md)
        md = re.sub(r"^### ", "#### ", md, flags=re.M)  # Medium has two heading sizes: h3 (large) and h4 (small)
        md = re.sub(r"^## ", "### ", md, flags=re.M)
        body = pandoc(md)
        body = re.sub(r"<pre[^>]*><code[^>]*>", "<pre>", body).replace("</code></pre>", "</pre>")
        title = md.split("\n", 1)[0].lstrip("# ").strip()
        btn, done, how = ui[lang]
        open(os.path.join(ROOT, "medium", c["medium"]), "w", encoding="utf-8").write(
            f'<!DOCTYPE html>\n<html lang="{c["html_lang"]}">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{html.escape(title)}</title>\n'
            '<style>body{max-width:700px;margin:0 auto;padding:90px 18px 80px;font:20px/1.6 Georgia,"Noto Serif TC",serif;color:#242424}'
            'h1{font:700 40px/1.2 -apple-system,"Segoe UI","Noto Sans TC",sans-serif}h3{font:700 26px/1.3 -apple-system,"Segoe UI","Noto Sans TC",sans-serif;margin-top:1.8em}'
            'h4{font:700 21px/1.3 -apple-system,"Segoe UI","Noto Sans TC",sans-serif}img{max-width:100%}pre{background:#f2f2f2;padding:18px;overflow-x:auto;font:14px/1.5 Menlo,Consolas,monospace}'
            'code{background:#f2f2f2;font:.8em Menlo,Consolas,monospace;padding:2px 4px}blockquote{border-left:3px solid #242424;margin-left:0;padding-left:20px;font-style:italic}'
            '#bar{position:fixed;top:0;left:0;right:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 18px;font:14px/1.4 -apple-system,"Segoe UI","Noto Sans TC",sans-serif;display:flex;gap:14px;align-items:center}'
            '#bar button{font:600 15px -apple-system,"Segoe UI","Noto Sans TC",sans-serif;padding:9px 16px;border:0;border-radius:20px;background:#1a8917;color:#fff;cursor:pointer;white-space:nowrap}</style>\n'
            f'</head>\n<body>\n<div id="bar"><button id="copy">{btn}</button><span id="msg">{how}</span></div>\n'
            f'<article id="post">\n{body}</article>\n'
            '<script>document.getElementById("copy").onclick=function(){var r=document.createRange();r.selectNodeContents(document.getElementById("post"));'
            'var s=getSelection();s.removeAllRanges();s.addRange(r);document.execCommand("copy");s.removeAllRanges();'
            f'document.getElementById("msg").textContent={done!r};}};</script>\n</body>\n</html>\n')
        print("wrote medium/" + c["medium"], f"({len(tables)} tables)")


if __name__ == "__main__":
    zh_cn.build()
    build_readmes()
    build_hf()
    build_medium("--no-tables" not in sys.argv)
