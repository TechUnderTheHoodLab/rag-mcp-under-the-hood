"""Shared fixtures: a tiny HTML page written to a temp folder, parsed like the PostgreSQL docs."""

from __future__ import annotations

from pathlib import Path

import pytest

PAGE = """<html><head><title>Limits #</title></head><body>
<div class="navheader">nav</div>
<h1>Limits</h1>
<p>Some limits
of PostgreSQL.</p>
<table><tr><td>relation size</td><td>32 TB</td></tr></table>
<h2>Notes</h2>
<div class="note"><h3>Note</h3><p>Big tables need care.</p></div>
<pre>SELECT 1;
SELECT 2;</pre>
<div class="navfooter">footer</div>
</body></html>"""


@pytest.fixture
def html_dir(tmp_path: Path) -> Path:
    (tmp_path / "limits.html").write_text(PAGE, encoding="utf-8")
    return tmp_path
