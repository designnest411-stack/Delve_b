import asyncio
import unittest
import uuid
from unittest.mock import AsyncMock, patch

from app.api.routes import research
from app.core import agents
from app.core.auth import AuthenticatedUser


class JobTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.sid = str(uuid.uuid4())
        self.session = dict(id=self.sid, status="queued", owner_id="owner", attempt_id="job",
                            topic="Research", uploaded_paper_ids=[], timeline=[], metrics={},
                            controls={"include_sources": ["arxiv"], "max_debate_rounds": 0})
        self.repo = AsyncMock()
        self.repo.claim_job.return_value = {"id": "job"}
        self.repo.get_session.return_value = self.session
        self.repo.write_attempt.return_value = True
        self.repo.enqueue.return_value = "job"
        self.enterContext(patch.object(research, "supabase_repository", self.repo))
        self.enterContext(patch.object(agents.llm_client, "generate_content", AsyncMock(return_value="{}")))

    async def test_cancel_during_retrieval(self):
        started = asyncio.Event()
        async def pause(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()
        with patch.object(agents, "fetch_arxiv", pause):
            await research._enqueue(self.sid, "owner")
            task = research._workers["job"]
            await asyncio.wait_for(started.wait(), 5)
            await research.cancel_session(self.sid, AuthenticatedUser("owner"))
            self.assertTrue(task.cancelled())
            self.assertNotIn(self.sid, research.active_sessions)
            self.assertNotIn("complete", [call.args[1] for call in self.repo.write_attempt.await_args_list])

    async def test_empty_retrieval_stops(self):
        with patch.object(agents, "fetch_arxiv", AsyncMock(return_value=[])), \
                self.assertLogs(research.logger, level="ERROR") as logs:
            await research._run_in_process_job("job", self.sid, "owner")
        self.assertEqual(self.repo.write_attempt.await_args.args[1], "error")
        self.assertRegex(logs.output[-1], r"ValueError.*agents\.py:\d+")
        self.assertNotIn("No sources found", logs.output[-1])

    async def test_resume_at_writer(self):
        self.session["checkpoint"] = {"next": "paper_architect", "state": {
            "topic": "Research", "paper_format": "ieee", "paper_summaries": {
                "A": {"title": "Paper", "authors": "A Smith", "year": "2020"}
            }}}
        draft = "# Review\n" + "".join(f"## {n}. Results\n\nFinding [@smith2020].\n" for n in range(1, 10))
        with patch.object(agents, "_generate_final_paper", AsyncMock(return_value=draft)):
            await research._run_in_process_job("job", self.sid, "owner")
        self.assertEqual(self.repo.write_attempt.await_args.args[1], "complete")
        self.assertNotIn(self.sid, research.active_sessions)

    async def test_full_graph_uses_each_stage_with_synthetic_sources(self):
        source = {"paper_id": "x", "title": "Research data systems and evidence",
                  "authors": "A Smith", "year": "2020", "abstract": "Research systems" * 40,
                  "source": "arxiv", "url": "https://example.org", "citation_count": 10}
        async def model(prompt, **kwargs):
            for part, numbers in [(1, range(1, 4)), (2, range(4, 6)), (3, range(6, 10))]:
                if f"Write PART {part}" in prompt:
                    prefix = "# Review\n" if part == 1 else ""
                    return prefix + "".join(f"## {n}. Findings\n\nA supported statement [@smith2020].\n" for n in numbers)
            return '{"summary":"Evidence in the first study.","limitations":"Small sample."}'
        with patch.object(agents, "fetch_arxiv", AsyncMock(return_value=[source])), \
             patch.object(agents.llm_client, "generate_content", model):
            await research._run_in_process_job("job", self.sid, "owner")
        calls = self.repo.write_attempt.await_args_list
        self.assertEqual(calls[-1].args[1], "complete")
        self.assertEqual(calls[-1].args[2]["result"]["bibliography"][0]["citation_key"], "smith2020")
        self.assertTrue(any(c.args[2].get("checkpoint", {}).get("next") == "summarizer" for c in calls))
