"""``xgg <link>``: an X post, translated into Chinese, as a picture of a card.

``content`` picks what the card shows, ``translate`` asks the model of the ``translate`` route for it, ``card`` lays it
out for the render service, and ``run`` is the command. The sent picture keeps what it says (``normalize.card_text``),
so a chat or tldr request that quotes it can read it.
"""
