"""Tests for true LLM streaming (Step 2)."""
import asyncio
import unittest

from langchain_core.messages import AIMessageChunk

from meeting_copilot.async_runtime import AsyncRuntime


async def _gen_tokens(tokens):
    for token in tokens:
        yield token


class TestRunStream(unittest.TestCase):
    def setUp(self):
        self.runtime = AsyncRuntime()

    def tearDown(self):
        self.runtime.stop()

    def test_run_stream_yields_all_tokens(self):
        tokens = ["hello", " ", "world"]
        result = list(self.runtime.run_stream(lambda: _gen_tokens(tokens)))
        self.assertEqual(result, tokens)

    def test_run_stream_empty_generator(self):
        result = list(self.runtime.run_stream(lambda: _gen_tokens([])))
        self.assertEqual(result, [])

    def test_run_stream_on_stopped_runtime_raises(self):
        self.runtime.stop()
        with self.assertRaises(RuntimeError):
            list(self.runtime.run_stream(lambda: _gen_tokens(["a"])))

    def test_run_stream_yields_strings(self):
        tokens = ["a", "b", "c"]
        for token in self.runtime.run_stream(lambda: _gen_tokens(tokens)):
            self.assertIsInstance(token, str)


class TestStreamAnswerQuestion(unittest.TestCase):
    def test_stream_answer_question_yields_strings(self):
        from meeting_copilot.llm import MeetingAgentGraph

        agent = MeetingAgentGraph()

        async def _fake_astream(*args, **kwargs):
            """Simulate stream_mode='messages' yielding (AIMessageChunk, metadata)."""
            for content in ["Hello", " ", "world"]:
                yield (AIMessageChunk(content=content), {"langgraph_node": "qa_node"})

        async def _collect():
            results = []
            # Replace astream with a fake async generator using new=
            import unittest.mock as mock
            with mock.patch.object(agent.graph, "astream", new=_fake_astream):
                async for token in agent.stream_answer_question("q", "ctx", "goal"):
                    results.append(token)
            return results

        results = asyncio.run(_collect())
        self.assertEqual(results, ["Hello", " ", "world"])
        for token in results:
            self.assertIsInstance(token, str)

    def test_non_ai_chunks_are_filtered(self):
        """Non-AIMessageChunk items in the stream are ignored."""
        from langchain_core.messages import HumanMessage
        from meeting_copilot.llm import MeetingAgentGraph

        agent = MeetingAgentGraph()

        async def _fake_astream(*args, **kwargs):
            yield (HumanMessage(content="You asked:"), {"langgraph_node": "qa_node"})
            yield (AIMessageChunk(content="answer"), {"langgraph_node": "qa_node"})

        async def _collect():
            import unittest.mock as mock
            results = []
            with mock.patch.object(agent.graph, "astream", new=_fake_astream):
                async for token in agent.stream_answer_question("q", "ctx", "goal"):
                    results.append(token)
            return results

        results = asyncio.run(_collect())
        self.assertEqual(results, ["answer"])


if __name__ == "__main__":
    unittest.main()
