"""``xgg <link>``: a post of one of the supported sites, in Chinese, as a picture of a card.

The site's adapter reads it (``tools.web.read_post``), ``content`` picks what the card shows, ``translate`` asks the
model of the ``translate`` route for the Chinese, ``card`` lays it out for the render service, and ``run`` is the
command. The sent picture keeps what it says (``normalize.card_text``), so a chat or tldr request that quotes it can
read it.
"""
