"""Maintain project/paper links without making publication metadata a code dependency."""

import argparse
from html import escape
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- publication-links:start -->"
END = "<!-- publication-links:end -->"


def block(metadata, chinese=False):
    repo = metadata["repository_url"]
    paper = metadata["paper"]["url"]
    links = [f"[{'项目代码' if chinese else 'Project'}]({repo})"]
    if paper:
        links.append(f"[{'论文' if chinese else 'Paper'}]({paper})")
    links.append(f"[{'引用信息' if chinese else 'Citation'}](CITATION.md)")
    return START + "\n" + " · ".join(links) + "\n" + END


def citation(metadata):
    paper = metadata["paper"]
    text = f"# Citation\n\n**{paper['title']}**\n\n[Project]({metadata['repository_url']})"
    if paper["url"]:
        text += f" · [Paper]({paper['url']})"
        if paper["url"].startswith("https://arxiv.org/abs/") and paper.get("authors"):
            identifier = paper["url"].rsplit("/", 1)[-1]
            text += f"""

```bibtex
@misc{{guo{paper['year']}directact,
  title = {{{{{paper['title']}}}}},
  author = {{{' and '.join(paper['authors'])}}},
  year = {{{paper['year']}}},
  eprint = {{{identifier}}},
  archivePrefix = {{arXiv}},
  primaryClass = {{{paper['primary_class']}}},
  url = {{{paper['url']}}}
}}
```"""
    else:
        text += "\n\nThe public paper link and bibliographic record will be added after publication."
    return text + "\n\nFor code reproducibility, record the source commit/tag and model revision used.\n"


def render(root, metadata, check=False):
    changes = {}
    for filename in ("README.md", "README_zh.md"):
        path = root / filename
        text = path.read_text()
        # Keep the first navigation link and citation footer in sync.
        label = "论文" if filename.endswith("_zh.md") else "Paper"
        url = metadata["paper"]["url"]
        nav = f'<a href="{escape(url, quote=True)}">{label}</a> · ' if url else ""
        left = text.index("<!-- paper-nav -->") + len("<!-- paper-nav -->")
        right = text.index("<!-- /paper-nav -->", left)
        text = text[:left] + nav + text[right:]
        start, end = text.index(START), text.index(END) + len(END)
        changes[path] = text[:start] + block(metadata, filename.endswith("_zh.md")) + text[end:]
    changes[root / "CITATION.md"] = citation(metadata)
    if check:
        stale = [str(p.relative_to(root)) for p, content in changes.items() if p.read_text() != content]
        if stale:
            raise SystemExit("Out-of-date project links: " + ", ".join(stale))
    else:
        for path, content in changes.items():
            path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-url", help="Actual public abstract page, once published")
    parser.add_argument("--repository-url", help="Actual canonical public GitHub repository")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and (args.paper_url or args.repository_url):
        parser.error("--check does not modify URLs")
    path = ROOT / "project.json"
    metadata = json.loads(path.read_text())
    if args.paper_url:
        url = urlparse(args.paper_url)
        if url.scheme != "https" or not url.netloc or "ACTUAL_ID" in args.paper_url:
            parser.error("Supply a real HTTPS paper URL")
        metadata["paper"]["url"] = args.paper_url
    if args.repository_url:
        url = urlparse(args.repository_url)
        if url.scheme != "https" or url.netloc != "github.com" or len(url.path.strip("/").split("/")) != 2:
            parser.error("Supply https://github.com/OWNER/REPOSITORY")
        old = metadata["repository_url"]
        new = args.repository_url.rstrip("/")
        for target in [
            *ROOT.glob("*.md"),
            *(ROOT / "docs").rglob("*.md"),
            *(ROOT / ".github").rglob("*.yml"),
        ]:
            target.write_text(target.read_text().replace(old, new))
        metadata["repository_url"] = new
    render(ROOT, metadata, args.check)
    if not args.check:
        path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Project links are current.")


if __name__ == "__main__":
    main()
