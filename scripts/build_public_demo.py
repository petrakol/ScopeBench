"""Build the public example from the same template as the local demonstration.

Only authored inputs enter this output. No private recordings or runtime paths
are included. Run manually after a public-example or verifier change.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile

from scopebench.handoffs.quickstart import quickstart
from scopebench.handoffs.example import inline_json


def build_public_demo(output: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="scopebench-public-") as temporary:
        with contextlib.redirect_stdout(io.StringIO()):
            run = quickstart(Path(temporary) / "runs", open_browser=False)
        page = (run / "index.html").read_text(encoding="utf-8")
        start = page.index("const data=") + len("const data=")
        end = page.index(";\n", start)
        data = json.loads(page[start:end])
        # Public evidence is available as downloads from this one self-contained page.
        artifacts = {}
        for folder in ("example", "evidence"):
            for path in sorted((run / folder).rglob("*")):
                if path.is_file():
                    artifacts[path.relative_to(run).as_posix()] = path.read_text(encoding="utf-8")
        data["publicArtifacts"] = artifacts
        data["commands"] = {
            "practice": "git clone https://github.com/petrakol/ScopeBench.git\ncd ScopeBench\n./start practice",
            "plan": "./start plan",
            "reference": "./start reference --help",
        }
        # The public example does not need a computer-specific replay command.
        data["accounting"] = data["accounting"].replace(
            data["accounting"][
                data["accounting"].index("<details><summary>Reproduce") : data["accounting"].index(
                    "<h2>Try a review yourself"
                )
            ],
            "<p>Generate this authored accounting bundle with <code>./start demo</code>. Its terminal output gives the replay command for that exact bundle.</p>",
        )
        # Practice text in this generated section was prepared from the installed Python path.
        first = data["accounting"].index("<h2>Try a review yourself")
        data["accounting"] = (
            data["accounting"][:first]
            + "<h2>Try a review yourself</h2><p>Choose “Open personal practice” for the local setup instructions.</p></section></section>"
        )
        page = page[:start] + inline_json(data) + page[end:]
        a, b = page.index("<noscript>"), page.index("</noscript>") + len("</noscript>")
        page = (
            page[:a]
            + '<noscript><h1>Did AI save your team work, or just move it?</h1><p>Counting preparation can reverse an apparent review saving. This illustrative example uses 10 person-minutes for a checklist and 13 for evidence links, with equal quality assumed.</p><p>Enable JavaScript for the guided example and saved evidence downloads, or <a href="https://github.com/petrakol/ScopeBench">read the project and run it locally</a>.</p></noscript>'
            + page[b:]
        )
        page = page.replace(
            "</head>", '<meta name="generator" content="scripts/build_public_demo.py"></head>'
        )
        if temporary in page or str(Path.cwd().resolve()) in page:
            raise ValueError("public example contains a local path")
        output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build_public_demo(Path(__file__).resolve().parents[1] / "index.html")
