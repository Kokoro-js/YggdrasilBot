"""The pictures members sent, searchable by content: with words, or with another picture.

``collect`` (bot process) records which message carried which picture and downloads new ones while QQ still has them;
``index`` (worker) gives each a vector through the ``image_embedding`` route and keeps the cache under its limit;
``search`` finds them. Without that route nothing is recorded.

What is kept: the vector and the messages for good, a shrunk copy of the picture until the cache is full. After that
only QQ's link is left, and QQ deletes a picture about 30 days after it was sent (prod, 2026-12-22: links of pictures
up to 14 days old could all be renewed, half of those 30 days old, none past 45).
"""

TASK = "image_embedding"
