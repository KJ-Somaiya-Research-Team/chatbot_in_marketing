"""Split help-centre articles into passages along their HTML headings."""
from dataclasses import asdict, dataclass
from html.parser import HTMLParser

MAX_WORDS = 200
OVERLAP_WORDS = 30

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = {"p", "div", "li", "ul", "ol", "br", "tr", "table", "section", "summary", "details"}
SKIPPED = {"script", "style"}


@dataclass
class Chunk:
    article_id: str
    title: str
    heading: str
    url: str
    text: str

    @property
    def search_text(self) -> str:
        """Title and heading give a passage the context it loses when it is cut out."""
        header = f"{self.title} | {self.heading}" if self.heading else self.title
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


class _SectionParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[list[str]] = [["", ""]]  # [heading, body]
        self._in_heading = False
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED:
            self._skip_depth += 1
        elif tag in HEADINGS:
            self.sections.append(["", ""])
            self._in_heading = True
        elif tag in BLOCKS:
            self._append("\n")

    def handle_endtag(self, tag):
        if tag in SKIPPED:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in HEADINGS:
            self._in_heading = False
        elif tag in BLOCKS:
            self._append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self._append(data)

    def _append(self, text: str) -> None:
        self.sections[-1][0 if self._in_heading else 1] += text


def _clean(text: str) -> str:
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def parse_sections(html: str) -> list[tuple[str, str]]:
    parser = _SectionParser()
    parser.feed(html)
    parser.close()
    sections = [(" ".join(h.split()), _clean(b)) for h, b in parser.sections]
    return [(h, b) for h, b in sections if b]


def split_words(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Pack whole lines up to max_words. Only a line longer than that is cut, with overlap."""
    pieces, current, count = [], [], 0
    for line in text.split("\n"):
        words = line.split()
        if count + len(words) > max_words and current:
            pieces.append("\n".join(current))
            current, count = [], 0
        if len(words) > max_words:
            step = max_words - overlap
            for start in range(0, len(words) - overlap, step):
                pieces.append(" ".join(words[start : start + max_words]))
            continue
        current.append(line)
        count += len(words)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_article(article: dict) -> list[Chunk]:
    title = article["title"].strip()
    sections = parse_sections(article.get("html_content") or "")
    if not sections:
        body = article["contents"].removeprefix(article["title"]).strip()
        sections = [("", _clean(body) or title)]
    return [
        Chunk(article["id"], title, heading, article["url"], piece)
        for heading, body in sections
        for piece in split_words(body)
    ]
