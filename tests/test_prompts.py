"""Prompt templates (``yggdrasil.core.prompts``): a body can be typed into the console, so it must not run code."""

import pytest
from jinja2 import TemplateError

from yggdrasil.core import prompts


@pytest.mark.parametrize(
    "body",
    [
        "{{ cycler.__init__.__globals__.os.environ }}",  # the route to ``os`` and the secret key it holds
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{% set _ = names.append('x') %}",  # nor change what it was given
    ],
)
def test_a_template_cannot_reach_into_the_process(body: str) -> None:
    with pytest.raises(TemplateError):  # what the preview route answers as a bad template
        prompts.compile_template(body).render(names=[])
