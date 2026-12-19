from app.sources.arxiv_client import build_query, normalize_id, parse_feed

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/0000.00001v3</id>
    <published>2020-01-02T00:00:00Z</published>
    <title>A  Made-up
      Title</title>
    <summary>  Line one.
      Line two. </summary>
    <author><name>Ada Example</name></author>
    <author><name>Bo Sample</name></author>
    <category term="cs.CL"/>
  </entry>
  <entry><id>http://arxiv.org/api/errors#bad</id><title>Error</title></entry>
</feed>"""


def test_parse_feed():
    [p] = parse_feed(FEED)
    assert p.id == "0000.00001"
    assert p.title == "A Made-up Title"
    assert p.abstract == "Line one. Line two."
    assert p.authors == ["Ada Example", "Bo Sample"]
    assert p.published == "2020-01-02"
    assert p.categories == ["cs.CL"]


def test_normalize_id():
    assert normalize_id("http://arxiv.org/abs/1706.03762v7") == "1706.03762"
    assert normalize_id("cs/0101001v1") == "cs/0101001"


def test_build_query():
    assert build_query("dense retrieval", phrase=True) == 'all:"dense retrieval"'
    assert build_query("Which paper introduced LoRA?") == "all:lora"
    assert build_query("low-rank adapters for LLMs") == "all:low-rank OR all:adapters OR all:llms"
