"""Compositional agent run execution kernel shared by ``pipeline`` (chat, tldr, report) and ``ops``.

Sits strictly below both ``ops`` and ``pipeline`` so every run kind shares tracing, live transcripts, recall
cancellation, input moderation, usage accounting, and finalisation without inheritance cycles.
"""
