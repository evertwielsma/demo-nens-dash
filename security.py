"""Validation of authenticated Lizard requests."""
from urllib.parse import urlsplit, urljoin, unquote

BASE = 'https://flevoland.lizard.net/api/v4'
MAX_PAGES = 1000


def api_url(path: str) -> str:
    """Only permit HTTPS to the configured API, including pagination links."""
    url = BASE + path if path.startswith('/') and not path.startswith(('/api/v4/', '//')) else urljoin(BASE+'/', path)
    p = urlsplit(url)
    if (p.scheme != 'https' or p.netloc != 'flevoland.lizard.net'
            or not p.path.startswith('/api/v4/') or p.fragment
            or any(x in ('.', '..') for x in unquote(p.path).split('/'))
            or '\\' in unquote(p.path)):
        raise ValueError('Ongeldige Lizard API URL')
    return url
