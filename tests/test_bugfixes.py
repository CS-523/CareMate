# -*- coding: utf-8 -*-
"""针对代码审计 Bug 修复的回归单元测试（纯本地无网络/GPU 依赖）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from script import build_vector_store as bvs  # noqa: E402
from script import fastapi_server as fapi  # noqa: E402
from script import process_videos as pvid  # noqa: E402
from src.embedding_client import LocalImageEmbedder  # noqa: E402
from src.orchestrator import AgentRuntime, GRADIO_ENTRY  # noqa: E402
from src.orchestrator.schema import AgentResult  # noqa: E402
from src.rag_retriever import (  # noqa: E402
    RAGRetriever,
    RetrievalHit,
    _TextReranker,
    rewrite_retrieval_query,
)


class TestOrchestratorSafetyAndIterations(unittest.TestCase):
    def test_deterministic_high_risk_emits_safety_warnings_auto_and_explicit(self):
        rt = AgentRuntime(
            (lambda messages: "模拟回答"),
            config=GRADIO_ENTRY,
            enable_llm_router=False,
            max_history_messages=0,
        )
        fake_hit = RetrievalHit(
            score=0.88,
            text="金鱼白点病可用甲基蓝药浴。",
            metadata={"book": "养鱼大全", "chapter_path": "鱼病", "pages": "10"},
        )
        for dom in ("fish", None):
            with mock.patch(
                "src.orchestrator.rag_evidence.RAGRetriever.shared"
            ) as m_shared, mock.patch(
                "src.orchestrator.strategies.pick_image_query", return_value=None
            ):
                m_shared.return_value.hybrid_search_text.return_value = [fake_hit]
                events = list(
                    rt.run_deterministic_events(
                        text="金鱼白点病用甲基蓝剂量是多少？",
                        domain=dom,
                        allow_web=False,
                    )
                )
            res: AgentResult = next(e["result"] for e in events if e["kind"] == "result")
            self.assertTrue(res.safety_warnings, f"domain={dom} 时应返回高风险安全提示")
            self.assertTrue(any("用药" in w for w in res.safety_warnings))

    def test_web_agent_inherits_runtime_max_iterations(self):
        rt = AgentRuntime(
            (lambda messages: "x"),
            config=GRADIO_ENTRY,
            enable_llm_router=False,
            max_history_messages=0,
        )
        rt._react.max_iterations = 11
        agent = rt._get_web_agent(("fish",))
        self.assertEqual(agent.max_iterations, 11)


class TestRetrieverFixes(unittest.TestCase):
    def test_llm_query_rewrite_imports_react_agent_chatllm(self):
        called = []

        class _FakeChatLLM:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def __call__(self, messages):
                called.append(messages)
                return "小瓜虫 升温 海盐"

        with mock.patch("src.react_agent.ChatLLM", _FakeChatLLM):
            core, bm25_q = rewrite_retrieval_query("金鱼白点病怎么办", use_llm=True)

        self.assertEqual(len(called), 1)
        self.assertEqual(core, "金鱼白点病")
        self.assertIn("海盐", bm25_q)

    def test_bm25_only_hit_not_penalized_by_zero_dense_score(self):
        reranker = _TextReranker()
        bm25_only = RetrievalHit(
            score=0.0,
            text="孔雀鱼烂尾病可用亚甲基蓝溶液浸泡治疗。",
            metadata={"chapter_path": "烂尾病"},
            dense_score=0.0,
            bm25_score=8.5,
        )
        weak_dense = RetrievalHit(
            score=0.45,
            text="日常养鱼需要保持水体清洁。",
            metadata={"chapter_path": "水质"},
            dense_score=0.45,
            bm25_score=0.0,
        )
        ranked = reranker.rerank("亚甲基蓝 烂尾", "亚甲基蓝 烂尾", [weak_dense, bm25_only])
        self.assertIn("亚甲基蓝", ranked[0].text)
        self.assertGreater(ranked[0].score, 0.55)

    def test_retriever_refreshes_newly_created_video_collection(self):
        r = RAGRetriever()
        fake_video_coll = mock.MagicMock()
        fake_video_coll.count.return_value = 3
        fake_client = mock.MagicMock()
        fake_client.get_collection.return_value = fake_video_coll

        r._client = fake_client
        r._text_coll = mock.MagicMock()
        r._text_coll.count.return_value = 10
        r._video_coll = None

        counts = r.counts()
        self.assertEqual(counts.get("video_segments"), 3)
        self.assertIs(r._video_coll, fake_video_coll)


class TestDataPipelineAndEmbedderFixes(unittest.TestCase):
    def test_znds_domain_defaults_to_fish(self):
        with tempfile.TemporaryDirectory() as tmp:
            znds_dir = Path(tmp) / "znds"
            znds_dir.mkdir(parents=True)
            item = {
                "url": "https://yu.znds.com/thread-1-1-1.html",
                "title": "金鱼水温控制经验",
                "content": "金鱼养水要提前晾水三天，注意过滤系统稳定。" * 2,
            }
            (znds_dir / "items.jsonl").write_text(
                json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            chunks = bvs.collect_crawled_chunks(Path(tmp))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["domain"], "fish")

    def test_local_image_embedder_respects_cuda_visible_devices(self):
        emb = LocalImageEmbedder()
        with mock.patch("src.embedding_client._cuda_available", return_value=True), mock.patch.dict(
            "os.environ", {"CUDA_VISIBLE_DEVICES": "5"}
        ):
            self.assertEqual(emb.device, "cuda:0")


class TestFastapiHelpers(unittest.TestCase):
    def test_resolve_asr_models_root_empty_falls_back_to_default(self):
        orig = fapi.RUNTIME_SETTINGS.get("asrModelsRoot")
        try:
            fapi.RUNTIME_SETTINGS["asrModelsRoot"] = ""
            self.assertEqual(
                fapi._resolve_asr_models_root(),
                pvid.DEFAULT_MODELSCOPE_MODELS_DIR,
            )
        finally:
            fapi.RUNTIME_SETTINGS["asrModelsRoot"] = orig

    def test_bili_asr_cache_reused_between_preview_and_ingest(self):
        fapi._BILI_ASR_CACHE.clear()
        fake_subs = [{"start": 0.0, "end": 20.0, "text": "这是一段离线转写的完整教学视频字幕。"}]
        with mock.patch(
            "script.process_videos.transcribe_bilibili_with_funasr",
            return_value=fake_subs,
        ) as m_asr:
            subs1, used1 = fapi._get_bili_subtitles_with_asr("BV1testCache12", [])
            subs2, used2 = fapi._get_bili_subtitles_with_asr("BV1testCache12", [])
        self.assertTrue(used1)
        self.assertTrue(used2)
        self.assertEqual(subs1, fake_subs)
        self.assertEqual(subs2, fake_subs)
        self.assertEqual(m_asr.call_count, 1)


if __name__ == "__main__":
    unittest.main()
