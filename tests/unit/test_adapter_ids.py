"""IDs come from MCP clients and instrumented apps, so they must not be able to
steer an adapter's credentials to a different resource."""

from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

import httpx
import pytest

from docket.adapters.trace.langfuse import LangfuseAdapter
from docket.adapters.trace.langsmith import LangsmithAdapter
from docket.adapters.tracker.github import GitHubAdapter
from docket.adapters.tracker.jira import JiraAdapter
from docket.errors import BackendError, TrackerError
from docket.models.issue import IssueDraft, IssuePatch

_HOSTILE_ISSUE_IDS = [
    "../../../victim-org/prod/issues/1",
    "1/../../../victim/issues/1",
    "%2e%2e/1",
    "1?x=1",
    "1#x",
    "1\n",
    "..",
    "",
]


class _Recorder:
    def __init__(self) -> None:
        self.paths: list[str] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle), base_url="https://api.test"
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/public/health":  # a Langfuse 3 server
            return httpx.Response(200, json={"status": "OK", "version": "3.0.0"})
        self.paths.append(request.url.raw_path.decode())
        return httpx.Response(404, json={"message": "not found"})


def _github(client: httpx.AsyncClient) -> GitHubAdapter:
    return GitHubAdapter(owner="acme", repo="app", token="t", client=client)  # noqa: S106


def _jira(client: httpx.AsyncClient) -> JiraAdapter:
    return JiraAdapter("https://jira.test", project="ACME", pat="p", client=client)


_ISSUE_CALLS: dict[str, Callable[[Any, str], Awaitable[Any]]] = {
    "update": lambda t, i: t.update_issue(i, IssuePatch(title="x")),
    "refetch": lambda t, i: t.update_issue(i, IssuePatch()),
    "comment": lambda t, i: t.comment_on_issue(i, "hi"),
}


@pytest.mark.parametrize("issue_id", _HOSTILE_ISSUE_IDS)
@pytest.mark.parametrize("call", _ISSUE_CALLS.values(), ids=_ISSUE_CALLS.keys())
@pytest.mark.parametrize("make", [_github, _jira])
async def test_tracker_rejects_hostile_issue_id(
    make: Callable[[httpx.AsyncClient], Any],
    call: Callable[[Any, str], Awaitable[Any]],
    issue_id: str,
) -> None:
    recorder = _Recorder()
    async with recorder.client() as client:
        with pytest.raises(TrackerError, match="Invalid .* issue"):
            await call(make(client), issue_id)
    assert recorder.paths == []


@pytest.mark.parametrize(("issue_id"), ["10042", "ACME-7", "MY_PROJ2-15"])
async def test_jira_accepts_ids_and_keys(issue_id: str) -> None:
    recorder = _Recorder()
    async with recorder.client() as client:
        with pytest.raises(TrackerError, match="404"):
            await _jira(client).comment_on_issue(issue_id, "hi")
    assert recorder.paths == [f"/rest/api/2/issue/{issue_id}/comment"]


@pytest.mark.parametrize(
    ("adapter", "path"),
    [
        (lambda c: LangfuseAdapter("https://lf.test", client=c), "/api/public/traces/{}"),
        (
            lambda c: LangsmithAdapter("https://ls.test", project=str(UUID(int=1)), client=c),
            "/api/v2/traces/{}/runs",
        ),
    ],
    ids=["langfuse", "langsmith"],
)
async def test_trace_id_stays_one_path_segment(
    adapter: Callable[[httpx.AsyncClient], Any], path: str
) -> None:
    recorder = _Recorder()
    async with recorder.client() as client:
        with pytest.raises(BackendError, match="404"):
            await adapter(client).get_trace("../projects?x=1#y")
        with pytest.raises(BackendError, match="Invalid"):
            await adapter(client).get_trace("..")
    assert [p.partition("?")[0] for p in recorder.paths] == [
        path.format("..%2Fprojects%3Fx%3D1%23y")
    ]


async def test_github_draft_to_a_moved_repo_is_not_reported_as_posted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            307,
            headers={"Location": "https://api.github.com/repositories/9/issues"},
            json={"message": "Moved Permanently"},
        )

    draft = IssueDraft(
        cluster_id="c",
        mode_id="m",
        rubric_version="r@1",
        run_id="run",
        severity="high",
        representative_trace_id="t",
        member_trace_ids=["t"],
        title="A title",
        body="A body",
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://api.github.com"
    ) as client:
        with pytest.raises(TrackerError, match="redirected"):
            await _github(client).create_issue(draft)
