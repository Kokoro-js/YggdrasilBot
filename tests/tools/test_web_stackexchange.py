"""The Stack Exchange adapter of ``read_url``: a question with its answers and comments from one API request."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import stackexchange

API = "https://api.stackexchange.com/2.3"


def _answer(answer_id: int, score: int, body: str, **extra: object) -> dict:
    return {
        "answer_id": answer_id,
        "question_id": 10,
        "score": score,
        "is_accepted": False,
        "creation_date": 1392114448,
        "owner": {"display_name": f"answerer{answer_id}"},
        "body": body,
        "comment_count": 0,
        "comments": [],
        **extra,
    }


QUESTION = {
    "title": "How do I fold a long string &amp; keep it readable?",
    "link": "https://stackoverflow.com/questions/10/how-do-i-fold-a-long-string",
    "tags": ["yaml", "string"],
    "score": 42,
    "view_count": 123456,
    "answer_count": 3,
    "accepted_answer_id": 11,
    "creation_date": 1285357630,
    "last_activity_date": 1767476559,
    "owner": {"display_name": "asker"},
    "body": "<p>I have a long string:</p>\n<pre class=\"lang-yaml\"><code>key: 'very long'\n</code></pre>\n",
    "comment_count": 1,
    "comments": [
        {"owner": {"display_name": "helper"}, "score": 3, "body": 'See <a href="https://yaml-multiline.info/">this</a>'}
    ],
    "answers": [
        _answer(11, 5, "<p>Use the folded style.</p>", is_accepted=True),
        _answer(12, 50, "<p>There are nine ways.</p>"),
        _answer(13, 1, "<p>Use quotes.</p>"),
    ],
}


def _items(*items: dict) -> httpx.Response:
    return httpx.Response(200, json={"items": list(items)})


def test_site_parameter_for_each_host_shape() -> None:
    expected = {
        "stackoverflow.com": "stackoverflow",
        "www.stackoverflow.com": "stackoverflow",
        "StackOverflow.com": "stackoverflow",
        "meta.stackoverflow.com": "meta.stackoverflow",
        "ja.stackoverflow.com": "ja.stackoverflow",
        "ru.meta.stackoverflow.com": "ru.meta.stackoverflow",
        "superuser.com": "superuser",
        "meta.askubuntu.com": "meta.askubuntu",
        "space.stackexchange.com": "space",
        "space.meta.stackexchange.com": "space.meta",
        "meta.space.stackexchange.com": "space.meta",
        "meta.stackexchange.com": "meta",
        "mathoverflow.net": "mathoverflow.net",
        "meta.mathoverflow.net": "meta.mathoverflow.net",
    }
    assert {host: stackexchange.site_param(host) for host in expected} == expected


async def test_question_links_read_the_api_and_other_pages_fall_back() -> None:
    routes = Routes({f"{API}/questions/10": _items(QUESTION)})
    readable = [
        "https://stackoverflow.com/questions/10",
        "https://stackoverflow.com/questions/10/how-do-i-fold-a-long-string",
        "https://stackoverflow.com/q/10/99",
    ]
    others = [
        "https://stackoverflow.com/questions/tagged/yaml",
        "https://stackoverflow.com/questions",
        "https://stackoverflow.com/users/99/asker",
        "https://stackoverflow.com/questions/10/slug/extra/more",
        f"https://stackoverflow.com/questions/{'9' * 19}",  # longer than any id: not worth a request
        f"https://stackoverflow.com/questions/10/slug/{'9' * 19}",
        f"https://stackoverflow.com/a/{'9' * 19}",
    ]
    result, *_ = [await read(stackexchange.question, u, routes) for u in readable]
    assert [await ask(stackexchange.question, u, routes) for u in others] == [None] * len(others)
    assert len(routes.seen) == len(readable)  # one request per question; none for other pages
    assert {r.url.params["site"] for r in routes.seen} == {"stackoverflow"}
    assert (result.title, result.via) == ("How do I fold a long string & keep it readable?", "stackexchange")
    assert result.final_url == "https://stackoverflow.com/questions/10/how-do-i-fold-a-long-string"
    text = result.text
    assert text.startswith(
        "How do I fold a long string & keep it readable?\n"
        "42 分 · 浏览 12.3万 次 · 3 个回答 · 提问者 asker · 提问于 2010-09-25 03:47（北京时间）"
    )
    assert "标签：yaml、string" in text
    assert "问题：\nI have a long string:\n\n```\nkey: 'very long'\n```" in text
    assert "问题下的评论（1 条）：\n- helper（3 赞）：See [this](https://yaml-multiline.info/)" in text
    # By votes; the accepted answer is marked.
    assert text.index("【回答 1】50 分 · answerer12") < text.index("【回答 2 · 已采纳】5 分 · answerer11")
    assert text.index("【回答 2 · 已采纳】") < text.index("【回答 3】1 分 · answerer13")


async def test_answer_links_put_the_linked_answer_first() -> None:
    routes = Routes(
        {
            f"{API}/answers/13": _items({"answer_id": 13, "question_id": 10}),
            f"{API}/questions/10": _items(QUESTION),
        }
    )
    short = await read(stackexchange.question, "https://stackoverflow.com/a/13/99", routes)
    long = await read(stackexchange.question, "https://stackoverflow.com/questions/10/slug/13", routes)
    assert [r.url.path for r in routes.seen] == ["/2.3/answers/13", "/2.3/questions/10", "/2.3/questions/10"]
    for result in (short, long):
        text = result.text
        assert "\n【链接指向的回答】1 分 · answerer13 · " in text
        assert text.index("【链接指向的回答】") < text.index("【回答 1】50 分") < text.index("【回答 2 · 已采纳】")


def test_answers_and_comments_are_capped_but_the_accepted_answer_stays() -> None:
    comments = [
        {"owner": {"display_name": f"c{i}"}, "score": score, "body": f"comment {i}"}
        for i, score in enumerate([0, 9, 1, 8, 7, 6, 5])
    ]
    answers = [_answer(100 + i, 100 - i, f"<p>answer {i}</p>") for i in range(20)]
    answers[0] |= {"comment_count": 7, "comments": comments}
    answers[19] |= {"is_accepted": True}
    question = QUESTION | {
        "answer_count": 20,
        "answers": answers,
        "accepted_answer_id": 119,
        "closed_date": 1674441600,
        "closed_reason": "Duplicate",
        "closed_details": {"original_questions": [{"question_id": 5, "title": "Folding &quot;strings&quot;"}]},
    }
    text = stackexchange.format_stack_exchange(question, None, "https://stackoverflow.com")
    assert "（问题已关闭：Duplicate，关闭于 2023-01-23 10:40（北京时间）；与下面的问题重复）" in text
    assert '- Folding "strings"：https://stackoverflow.com/questions/5' in text
    assert "回答（共 20 个，按得分显示其中 16 个）：" in text
    assert "【回答 15】86 分" in text
    assert "【回答 16 · 已采纳】81 分" in text
    assert "answer 15" not in text
    assert "answer 18" not in text
    # The five highest-voted comments, in their posting order.
    assert "评论（共 7 条，显示得分最高的 5 条）：\n- c1（9 赞）：comment 1\n- c3（8 赞）" in text
    assert "- c6（5 赞）：comment 6" in text
    assert "comment 0" not in text
    assert "comment 2" not in text


async def test_deleted_question_or_answer_is_an_error() -> None:
    routes = Routes({f"{API}/questions/10": _items(), f"{API}/answers/13": _items()})
    with pytest.raises(ToolError, match="没有这个问题"):
        await ask(stackexchange.question, "https://stackoverflow.com/questions/10", routes)
    with pytest.raises(ToolError, match="没有这个回答"):
        await ask(stackexchange.question, "https://stackoverflow.com/a/13", routes)


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(400, json={"error_id": 400, "error_name": "bad_parameter", "error_message": "site"}),
        httpx.Response(200, json={"error_id": 502, "error_name": "throttle_violation", "error_message": "too many"}),
        httpx.Response(200, text="<html>down for maintenance</html>"),
    ],
)
async def test_api_errors_take_the_generic_path(answer: httpx.Response) -> None:
    routes = Routes({"api.stackexchange.com": answer})
    assert await ask(stackexchange.question, "https://stackoverflow.com/questions/10", routes) is None
    assert await ask(stackexchange.question, "https://stackoverflow.com/a/13", routes) is None


async def test_network_failure_takes_the_generic_path() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    routes = Routes({"api.stackexchange.com": fail})
    assert await ask(stackexchange.question, "https://space.stackexchange.com/questions/1", routes) is None
