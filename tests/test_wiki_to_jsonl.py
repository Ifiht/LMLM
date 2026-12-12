# CPU checks for sources/wiki_to_jsonl.py: HTML prose extraction and section-aware chunking.
# Run: python -m pytest tests/
import gc
import os
import sys

from lmlm.constants import ROOT_DIR

sys.path.insert(0, os.path.join(ROOT_DIR, "sources"))
from wiki_to_jsonl import SEP, chunk_article, sections  # noqa: E# Parsoid HTML as served in the Enterprise snapshot, reduced to the markup the rules act on.
HTML = """<!DOCTYPE html><html><head><title>Ada Lovelace</title></head><body>
<section data-mw-section-id="0">
<div class="shortdescription nomobile noexcerpt noprint searchaux">English mathematician</div>
<div class="hatnote navigation-not-searchable">For the film, see Ada (film).</div>
<table class="infobox biography vcard"><tr><th>Born</th><td>10 December 1815</td></tr></table>
<p class="mw-empty-elt"></p>
<p><b>Ada Lovelace</b> (born 10&nbsp;December 1815<span style="display:none">(1815-12-10)</span>) was a
  <a href="./Mathematician">mathematician</a>.<sup class="mw-ref reference" typeof="mw:Extension/ref"><a><span
  class="mw-reflink-text">[1]</span></a></sup><sup class="reference nowrap" typeof="mw:Transclusion"><span
  title="Page / location: 12">:&nbsp;12</span></sup> Her name is <i lang="de">Ada</i>.<sup class="noprint
  Inline-Template Template-Fact">[citation needed]</sup><!-- editor note --></p>
<figure class="mw-default-size"><img/><figcaption>Portrait of Ada</figcaption></figure>
<p>She wrote <span class="mwe-math-element"><span class="mwe-math-mathml-inline"><math alttext="{\\displaystyle B_{8}}"><mi>B</mi><mn>8</mn></math></span><img class="mwe-math-fallback-image-inline"/></span>.<link rel="mw:PageProp/Category"/></p>
</section>
<section data-mw-section-id="1"><h2>Works</h2>
<ul><li>Notes, 1843<ul><li>Note G</li></ul></li><li>Letters<br/>to Babbage</li></ul>
<ul class="gallery mw-gallery-traditional"><li>Gallery caption</li></ul>
<blockquote class="templatequote"><p>That brain of mine is something more than merely mortal.</p><div class="templatequotecite">— Ada Lovelace</div></blockquote>
<section data-mw-section-id="2"><h3>Death</h3>
<p>She died aged 36 <span class="noprint ForceAgeToShow">(age&nbsp;36)</span>.</p>
<div class="navbox">Navigation box</div>
</section>
</section>
<section data-mw-section-id="3"><h2>Notes and references</h2>
<p>Lead of an appendix.</p>
<section data-mw-section-id="4"><h3>Citations</h3><div class="reflist"><ol><li>Toole 1998.</li></ol></div></section>
</section>
</body></html>"""


def test_sections_keep_rendered_prose_only():
    assert sections(HTML) == [
        ["Ada Lovelace (born 10\xa0December 1815) was a mathematician. Her name is Ada.",
         "She wrote {\\displaystyle B_{8}}."],
        ["Notes, 1843\nNote G\nLetters\nto Babbage",
         "That brain of mine is something more than merely mortal.", "— Ada Lovelace"],
        ["She died aged 36 (age\xa036)."],
    ]


def test_sections_leave_no_reference_cycles():
    # Cyclic garbage holding lxml elements pins whole documents in native memory until a full GC.
    gc.collect()
    sections(HTML)
    assert gc.collect() == 0


def test_chunks_fit_and_keep_every_paragraph_in_order():
    words = lambda text: len(text.split())
    fits = lambda n: n <= 10
    article = [
        ["a1 a2 a3", "b1 b2 b3"],                     # section fits whole
        ["c1 c2 c3 c4 c5 c6", "d1 d2 d3 d4 d5 d6"],   # section too big whole: split at paragraphs
        [" ".join(f"e{i}" for i in range(11))],      # paragraph over the limit: dropped
        ["f1 f2"],
    ]
    chunks, dropped = chunk_article(article, words, fits)

    assert all(fits(words(c)) for c in chunks)
    assert [t for t, _ in dropped] == article[2]
    # Every paragraph appears once, in article order, and no chunk spans the dropped paragraph.
    kept = [p for c in chunks for p in c.split(SEP)]
    assert kept == [p for s in article if s is not article[2] for p in s]
    assert "f1 f2" in chunks and not any("d1" in c and "f1" in c for c in chunks)
