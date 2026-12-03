# -*- coding: utf-8 -*-
"""混合检索/精排/查询改写/动态截断，以及爬虫与视频数据流水线单元测试。

运行：cd <repo> && python -m unittest tests.test_hybrid_and_data_pipeline -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from script.build_vector_store import collect_crawled_chunks  # noqa: E402
from script.process_videos import parse_srt, segment_subtitles  # noqa: E402
from src import agent_tools, vector_store as vs  # noqa: E402
from src.orchestrator import builtin_tools  # noqa: E402
from src.rag_retriever import (  # noqa: E402
    RAGRetriever,
    RetrievalHit,
    _BM25Index,
    is_confident_coverage,
    pack_evidence_hits,
    rewrite_retrieval_query,
)


class TestQueryRewriteAndBM25(unittest.TestCase):
    def test_rewrite_strips_noise_and_expands_synonyms(self):
        core, bm25_q = rewrite_retrieval_query("请问一下金鱼小瓜虫怎么办？", use_llm=False)
        self.assertEqual(core, "金鱼小瓜虫")
        self.assertIn("白点病", bm25_q)

    def test_pluggable_synonyms_file_via_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            syn_file = Path(tmp) / "custom_syns.json"
            syn_file.write_text(
                json.dumps({"groups": [["蝴蝶鲤", "龙凤锦鲤"]]}, ensure_ascii=False),
                encoding="utf-8",
            )
            with mock.patch.dict("os.environ", {"RETRIEVAL_SYNONYMS_PATH": str(syn_file)}):
                core, bm25_q = rewrite_retrieval_query("蝴蝶鲤怎么养", use_llm=False)
        self.assertEqual(core, "蝴蝶鲤怎么养")
        self.assertIn("龙凤锦鲤", bm25_q)

    def test_bm25_exact_drug_and_domain_filter(self):
        idx = _BM25Index(
            ids=["1", "2", "3"],
            docs=[
                "孔雀鱼烂尾可以使用亚甲基蓝药浴，注意控制浓度。",
                "绿萝叶片发黄可能是浇水过多导致烂根。",
                "金鱼白点病需要升温至28度并配合盐浴。",
            ],
            metadatas=[
                {"domain": "fish", "book": "养鱼", "chapter_path": "鱼病"},
                {"domain": "flower", "book": "养花", "chapter_path": "绿萝"},
                {"domain": "fish", "book": "养鱼", "chapter_path": "白点病"},
            ],
        )
        fish_hits = idx.search("亚甲基蓝 烂尾", k=5, domain="fish")
        self.assertEqual(fish_hits[0][0], 0)
        flower_hits = idx.search("亚甲基蓝", k=5, domain="flower")
        self.assertEqual(flower_hits, [])


class TestHybridSearchAndDynamicCoverage(unittest.TestCase):
    def test_hybrid_search_rrf_and_rerank_boosts_exact_match(self):
        r = RAGRetriever()
        r._client = object()
        r._text_coll = mock.MagicMock()
        r._text_coll.count.return_value = 2
        r._bm25 = _BM25Index(
            ids=["a", "b"],
            docs=[
                "热带鱼日常换水与过滤系统维护常识。",
                "孔雀鱼烂尾病可用亚甲基蓝溶液浸泡15分钟，每日一次。",
            ],
            metadatas=[
                {"domain": "fish", "book": "鱼书", "pages": "10"},
                {"domain": "fish", "book": "鱼书", "pages": "25"},
            ],
        )
        r._bm25_count = 2

        # 模拟稠密向量把泛泛的"换水"排在前面（0.70），而精准药名"亚甲基蓝"向量分略低（0.64）
        dense_hits = [
            RetrievalHit(score=0.70, text="热带鱼日常换水与过滤系统维护常识。", metadata={"domain": "fish", "book": "鱼书", "pages": "10"}),
            RetrievalHit(score=0.64, text="孔雀鱼烂尾病可用亚甲基蓝溶液浸泡15分钟，每日一次。", metadata={"domain": "fish", "book": "鱼书", "pages": "25"}),
        ]
        with mock.patch.object(r, "search_text", return_value=dense_hits):
            hits = r.hybrid_search_text("孔雀鱼烂尾用亚甲基蓝怎么治", k=2, domain="fish")

        self.assertEqual(len(hits), 2)
        self.assertIn("亚甲基蓝", hits[0].text)
        self.assertGreater(hits[0].bm25_score, 0.0)
        self.assertTrue(is_confident_coverage(hits, "孔雀鱼烂尾用亚甲基蓝怎么治"))

    def test_dynamic_coverage_rejects_low_overlap(self):
        hits = [RetrievalHit(score=0.62, text="这是完全不相关的龙鱼介绍", bm25_score=0.0, rerank_score=0.4)]
        self.assertFalse(is_confident_coverage(hits, "乌龟白眼病"))

    def test_pack_evidence_hits_respects_budget(self):
        h1 = RetrievalHit(score=0.9, text="第一段。" + "甲" * 300)
        h2 = RetrievalHit(score=0.8, text="第二段。" + "乙" * 300)
        h3 = RetrievalHit(score=0.7, text="第三段。" + "丙" * 300)
        packed = pack_evidence_hits([h1, h2, h3], max_chars=500)
        self.assertLessEqual(sum(len(h.text) for h in packed), 520)
        self.assertGreaterEqual(len(packed), 1)
        self.assertEqual(packed[0].text, h1.text)


class TestDataPipelinesAndHooks(unittest.TestCase):
    def test_web_deep_search_passes_image_describer(self):
        fake_res = mock.MagicMock()
        with mock.patch("script.web_search_pipeline.run_pipeline", return_value=fake_res) as m_run, \
             mock.patch("script.web_search_pipeline.format_for_agent", return_value="ok"):
            out = agent_tools.web_deep_search("金鱼白点病", max_pages=3)
        self.assertEqual(out, "ok")
        self.assertTrue(callable(m_run.call_args.kwargs.get("image_describer")))

    def test_collect_crawled_chunks_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "iyanghua"
            site_dir.mkdir(parents=True)
            item = {
                "url": "https://example.com/post/1",
                "title": "绿萝黄叶处理办法",
                "content": "绿萝叶片发黄通常是因为盆土长期积水或者强光直射，建议控水并移至散射光处。" * 2,
                "replies": [{"content": "剪掉发黄老叶，检查根系是否腐烂。"}],
                "quality_score": 42.5,
                "post_type": "knowledge",
            }
            (site_dir / "items.jsonl").write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
            chunks = collect_crawled_chunks(Path(tmp))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["domain"], "flower")
            meta = vs.clean_text_metadata(chunks[0])
            self.assertEqual(meta["url"], "https://example.com/post/1")
            self.assertEqual(meta["chapter_path"], "绿萝黄叶处理办法")

    def test_video_srt_segmentation_and_citation(self):
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "demo.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:10,000\n今天讲金鱼白点病的识别。\n\n"
                "2\n00:01:05,000 --> 00:01:20,000\n白点病可以使用升温到28度配合海盐。\n",
                encoding="utf-8",
            )
            subs = parse_srt(srt)
            self.assertEqual(len(subs), 2)
            segs = segment_subtitles(
                subs,
                bvid="BV1demo123",
                title="金鱼白点病教学",
                domain="fish",
                base_url="https://www.bilibili.com/video/BV1demo123",
                window_sec=50,
            )
            self.assertGreaterEqual(len(segs), 2)
            self.assertIn("?t=", segs[0]["url"])
            meta = vs.clean_video_metadata(segs[0])
            hit = RetrievalHit(score=0.82, text=segs[0]["text"], metadata=meta)
            self.assertIn("金鱼白点病教学", hit.citation())
            self.assertIn("?t=", hit.citation())

    def test_search_video_calls_rag_search_video(self):
        with mock.patch("src.rag_retriever.rag_search_video", return_value="视频命中") as m_vid:
            out = builtin_tools.search_video("白点病", domain="fish")
        self.assertIn("视频命中", out)
        m_vid.assert_called_once_with("白点病", domain="fish")


if __name__ == "__main__":
    unittest.main()
