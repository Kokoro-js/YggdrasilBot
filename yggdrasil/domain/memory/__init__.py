"""Long-term group memory: chunks, topics, digests, glossary, profiles and their search API.

Pipelines run in the taskiq worker (:mod:`yggdrasil.app.worker.tasks`); the bot only uses
:mod:`yggdrasil.domain.memory.search` and :mod:`yggdrasil.domain.memory.privacy`.
"""
