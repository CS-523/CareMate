# -*- coding: utf-8 -*-
"""阶段二验收：DeterministicRAGStrategy 与迁移后的证据/配图辅助函数。

纯本地测试：不调用 LLM、GPU、网络与向量库。检索器与模型全部以桩件替换，
重点校验"检索 → 0.75 阈值判定 → 直答/联网/谨慎三分支 → 配图"的确定性行为，
以及事件（状态文案）顺序、联网 Agent 恰好调用一次、异常降级。

运行：cd <repo> && python -m unittest tests.test_deterministic_strategy -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.rag_retriever import RetrievalHit, VectorStoreUnavailable  # noqa: E402
from src.orchestrator import strategies as strat_mod  # noqa: E402
from src.orchestrator import rag_evidence, vision  # noqa: E402
from src.orchestrator.schema import (  # noqa: E402
    RequestContextData,
    bind_context,
    AgentRequest,
    RouteDecision,
    get_current_context,
)
from src.orchestrator.strategies import DeterministicRAGStrategy  # noqa: E402


def _text_hit(score: float, text: str = "一些书籍资料", book: str = "养鱼大全") -> RetrievalHit:
    return RetrievalHit(
        score=score, text=text, metadata={"book": book, "chapter_path": "第一章", "pages": "12"}
    )


def _image_hit(score: float, path: str, caption: str = "七彩神仙鱼") -> RetrievalHit:
    return RetrievalHit(
        score=score,
        text="",
        metadata={"caption": caption, "source_book": "养鱼图鉴", "page": 9, "file": "x.jpg"},
        image_path=path,
    )


class _FakeRetriever:
    """可配置文本/图片检索结果或异常的检索器桩件。"""

    def __init__(self, text_hits=None, image_hits=None, text_exc=None, image_exc=None):
        self._text_hits = text_hits or []
        self._image_hits = image_hits or []
        self._text_exc = text_exc
        self._image_exc = image_exc
        self.text_calls = []
        self.image_calls = []

    def search_text(self, question, k=4, domain=None):
        self.text_calls.append({"question": question, "k": k, "domain": domain})
        if self._text_exc:
            raise self._text_exc
        return list(self._text_hits)

    def search_images_by_text(self, query, k=3, domain=None):
        self.image_calls.append({"query": query, "k": k, "domain": domain})
        if self._image_exc:
            raise self._image_exc
        return list(self._image_hits)


def _fake_bundle(domain=None):
    spec = SimpleNamespace(id=domain or "general")
    return SimpleNamespace(
        specs=[spec],
        tools=[],
        search_domains=[domain] if domain else [],
        safety_rules={},
    )


class _FakeWebAgent:
    """记录 run 调用次数、入参，并在运行时读取绑定的请求上下文。"""

    def __init__(self, answer="联网答案"):
        self.answer = answer
        self.run_calls = []
        self.bound_domains = None
        self.bound_search = None
        self.trace = [{"type": "tool", "action": "web_search", "observation": "ok"}]

    def run(self, query, history=None):
        self.run_calls.append({"query": query, "history": history})
        ctx = get_current_context()
        self.bound_domains = ctx.domains if ctx else None
        self.bound_search = ctx.search_domains if ctx else None
        return self.answer


# --------------------------------------------------------------------------- #
# 文本证据：阈值判定 / 空结果 / 检索器不可用
# --------------------------------------------------------------------------- #


class TestGatherTextEvidence(unittest.TestCase):
    def _run(self, retriever, question="q", domain=None):
        with mock.patch.object(rag_evidence.RAGRetriever, "shared", return_value=retriever):
            return rag_evidence.gather_text_evidence(question, domain)

    def test_strong_hit_is_covered(self):
        retriever = _FakeRetriever(text_hits=[_text_hit(0.86), _text_hit(0.70)])
        evidence, cites, covered = self._run(retriever)
        self.assertTrue(covered)
        self.assertIn("已高置信命中", evidence)
        self.assertIn("0.86", evidence)
        # 只展示高置信片段（0.70 被过滤），但至少有 1 条引用
        self.assertEqual(len(cites), 1)
        self.assertEqual(retriever.text_calls[0]["k"], 4)

    def test_weak_hit_not_covered(self):
        retriever = _FakeRetriever(text_hits=[_text_hit(0.60), _text_hit(0.55)])
        evidence, cites, covered = self._run(retriever)
        self.assertFalse(covered)
        self.assertIn("未高置信命中", evidence)
        self.assertIn("请联网搜索", evidence)
        # 弱相关展示前 3 条（此处 2 条）
        self.assertEqual(len(cites), 2)

    def test_empty_hits(self):
        retriever = _FakeRetriever(text_hits=[])
        evidence, cites, covered = self._run(retriever)
        self.assertFalse(covered)
        self.assertEqual(cites, [])
        self.assertIn("未检索到相关内容", evidence)

    def test_retriever_unavailable_degrades(self):
        retriever = _FakeRetriever(text_exc=VectorStoreUnavailable("chroma down"))
        evidence, cites, covered = self._run(retriever)
        self.assertFalse(covered)
        self.assertIn("知识库暂不可用", evidence)
        self.assertIn("chroma down", evidence)

    def test_domain_passthrough(self):
        retriever = _FakeRetriever(text_hits=[_text_hit(0.9)])
        self._run(retriever, domain="fish")
        self.assertEqual(retriever.text_calls[0]["domain"], "fish")


# --------------------------------------------------------------------------- #
# 配图收集：阈值 / 去重 / 截断 / 文件存在性
# --------------------------------------------------------------------------- #


class TestCollectDisplayImages(unittest.TestCase):
    def test_threshold_dedup_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.jpg" for i in range(5)]
            for p in paths:
                p.write_bytes(b"x")
            hits = [
                _image_hit(0.90, str(paths[0])),
                _image_hit(0.20, str(paths[1])),            # 低于 0.35 丢弃
                _image_hit(0.80, str(paths[0])),            # 同路径去重
                _image_hit(0.75, str(paths[2])),
                _image_hit(0.70, str(paths[3])),
                _image_hit(0.66, str(paths[4])),            # 第 4 张，超出 K=3
                _image_hit(0.60, str(Path(tmp) / "missing.jpg")),  # 文件不存在
            ]
            display = rag_evidence.collect_display_images(hits)
        self.assertEqual([d["path"] for d in display],
                         [str(paths[0]), str(paths[2]), str(paths[3])])
        self.assertTrue(all(0.35 <= d["score"] for d in display))
        self.assertEqual(display[0]["caption"], "七彩神仙鱼")
        self.assertIn("养鱼图鉴", display[0]["cite"])


# --------------------------------------------------------------------------- #
# 策略三分支
# --------------------------------------------------------------------------- #


class _StrategyHarness:
    """组装策略运行所需桩件，返回 (事件列表, result, web_agent, retriever)。"""

    def __init__(self, *, text_hits=None, text_exc=None, allow_web=False,
                 image_path=None, domain=None, image_hits=None,
                 vlm_desc="一条缩鳍的鱼", pick=None, direct_text="直答正文",
                 web_answer="联网正文", web_factory_used=True):
        self.retriever = _FakeRetriever(
            text_hits=text_hits, text_exc=text_exc, image_hits=image_hits
        )
        self.allow_web = allow_web
        self.image_path = image_path
        self.domain = domain
        self.web_agent = _FakeWebAgent(web_answer)
        self.direct_calls = []

        def fake_direct_answer(question, evidence, low_confidence=False,
                               web_available=False, llm=None, history_text=""):
            self.direct_calls.append({
                "low_confidence": low_confidence,
                "web_available": web_available,
                "evidence": evidence,
                "history_text": history_text,
            })
            return direct_text

        self._patches = [
            mock.patch.object(rag_evidence.RAGRetriever, "shared",
                              return_value=self.retriever),
            # vision 模块也持有 RAGRetriever 引用
            mock.patch.object(vision.RAGRetriever, "shared",
                              return_value=self.retriever),
            mock.patch.object(strat_mod, "gather_text_evidence",
                              side_effect=lambda q, d: rag_evidence.gather_text_evidence(q, d)),
            mock.patch.object(strat_mod, "direct_answer", side_effect=fake_direct_answer),
            mock.patch.object(strat_mod, "pick_image_query", return_value=pick),
            mock.patch.object(strat_mod, "search_display_images",
                              side_effect=lambda q, d: vision.search_display_images(q, d)),
        ]
        if image_path is not None:
            self._patches.append(
                mock.patch.object(strat_mod, "vlm_describe_image", return_value=vlm_desc)
            )
            self._patches.append(
                mock.patch.object(strat_mod, "gather_image_evidence",
                                  side_effect=lambda desc, q, d:
                                  vision.gather_image_evidence(desc, q, d))
            )

    def run(self):
        for p in self._patches:
            p.start()
        try:
            factory = (lambda: self.web_agent) if self.allow_web else None
            gen = DeterministicRAGStrategy().run_events(
                request=AgentRequest(text="七彩神仙鱼发黑怎么办", session_id="gradio"),
                decision=RouteDecision(domains=[self.domain] if self.domain else []),
                bundle=_fake_bundle(self.domain),
                llm=lambda messages: "x",
                allow_web=self.allow_web,
                image_path=self.image_path,
                domain=self.domain,
                history_text="用户：上一轮\n助手：好的",
                web_agent_factory=factory,
            )
            # 阶段三起上下文由 Runtime（调用方）统一绑定，这里模拟之
            ctx = RequestContextData(
                session_id="gradio",
                domains=[self.domain] if self.domain else ["general"],
                search_domains=[self.domain] if self.domain else [],
            )
            with bind_context(ctx):
                events = list(gen)
        finally:
            for p in self._patches:
                p.stop()
        statuses = [e["text"] for e in events if e["kind"] == "status"]
        result = next(e["result"] for e in events if e["kind"] == "result")
        return statuses, result


class TestDirectBranch(unittest.TestCase):
    def test_covered_goes_direct_with_images_and_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "book.jpg"
            img.write_bytes(b"x")
            h = _StrategyHarness(
                text_hits=[_text_hit(0.86)],
                pick="七彩神仙鱼",
                image_hits=[_image_hit(0.77, str(img))],
            )
            statuses, result = h.run()

        self.assertEqual(result.steps[0]["mode"], "direct")
        self.assertTrue(result.steps[0]["covered"])
        self.assertEqual(result.answer, "直答正文")
        self.assertEqual(len(h.direct_calls), 1)
        self.assertFalse(h.direct_calls[0]["low_confidence"])
        self.assertIn("上一轮", h.direct_calls[0]["history_text"])
        # 覆盖分支：抽出品种名 → 配图检索一次
        self.assertEqual(len(h.retriever.image_calls), 1)
        self.assertEqual(len(result.display_images), 1)
        # 状态文案顺序与旧 gradio 逐字一致
        self.assertEqual(
            statuses,
            ["① 正在检索本地知识库 …", "③ 正在选取相关图鉴图片 …", "④ 正在基于知识库资料生成回答 …"],
        )

    def test_covered_no_pick_no_images(self):
        h = _StrategyHarness(text_hits=[_text_hit(0.9)], pick=None)
        _, result = h.run()
        self.assertEqual(result.display_images, [])
        self.assertEqual(h.retriever.image_calls, [])


class TestWebBranch(unittest.TestCase):
    def test_uncovered_with_web_uses_agent_once(self):
        h = _StrategyHarness(text_hits=[_text_hit(0.60)], allow_web=True, domain="fish")
        statuses, result = h.run()

        self.assertEqual(result.steps[0]["mode"], "web_react")
        self.assertEqual(result.answer, "联网正文")
        # 联网 Agent 恰好运行一次，direct_answer 不被调用
        self.assertEqual(len(h.web_agent.run_calls), 1)
        self.assertEqual(h.direct_calls, [])
        # Agent trace 被并入 steps
        self.assertTrue(any(s.get("action") == "web_search" for s in result.steps[1:]))
        # 绑定了领域上下文（search_domains=['fish']）
        self.assertEqual(h.web_agent.bound_search, ["fish"])
        # 联网查询含证据前言（弱相关标注）与历史
        query = h.web_agent.run_calls[0]["query"]
        self.assertIn("未高置信命中", query)
        self.assertIn("上一轮", query)
        self.assertEqual(statuses,
                         ["① 正在检索本地知识库 …", "③ 知识库未覆盖，Agent 正在联网检索 …"])

    def test_empty_hits_with_web_still_uses_agent(self):
        h = _StrategyHarness(text_hits=[], allow_web=True)
        _, result = h.run()
        self.assertEqual(result.steps[0]["mode"], "web_react")
        self.assertEqual(len(h.web_agent.run_calls), 1)
        query = h.web_agent.run_calls[0]["query"]
        self.assertIn("未检索到相关内容", query)


class TestCautiousBranch(unittest.TestCase):
    def test_uncovered_no_web_goes_cautious(self):
        h = _StrategyHarness(text_hits=[_text_hit(0.60)], allow_web=False)
        statuses, result = h.run()
        self.assertEqual(result.steps[0]["mode"], "cautious")
        self.assertEqual(len(h.direct_calls), 1)
        self.assertTrue(h.direct_calls[0]["low_confidence"])
        self.assertIn("上一轮", h.direct_calls[0]["history_text"])
        self.assertEqual(statuses,
                         ["① 正在检索本地知识库 …", "③ 知识库未覆盖，基于现有资料谨慎作答 …"])

    def test_direct_answer_injects_and_clips_history(self):
        from src.orchestrator.rag_answer import direct_answer

        captured = []

        def fake_llm(messages):
            captured.append(messages)
            return "好的，建议升温到30℃"

        long_history = "\n".join(f"用户：第{i}轮 " + ("x" * 200) for i in range(20))
        ans = direct_answer(
            "升温到多少度？",
            "【知识库】升温 30~32℃",
            history_text=long_history,
            llm=fake_llm,
        )
        self.assertEqual(ans, "好的，建议升温到30℃")
        user_msg = captured[0][1]["content"]
        self.assertIn("对话历史", user_msg)
        # 保留最近几轮，最早期轮次被截掉
        self.assertIn("第19轮", user_msg)
        self.assertNotIn("第0轮", user_msg)


class TestImageDegradation(unittest.TestCase):
    def test_vlm_failure_does_not_block_text_answer(self):
        # VLM 抛错：策略捕获后降级用原始文字检索并走直答，配图为空，不阻断文字问答
        retriever = _FakeRetriever(text_hits=[_text_hit(0.9)])
        with mock.patch.object(rag_evidence.RAGRetriever, "shared", return_value=retriever), \
             mock.patch.object(vision.RAGRetriever, "shared", return_value=retriever), \
             mock.patch.object(strat_mod, "vlm_describe_image",
                               side_effect=RuntimeError("vlm 500")), \
             mock.patch.object(strat_mod, "pick_image_query", return_value=None):
            events = list(DeterministicRAGStrategy().run_events(
                request=AgentRequest(text="看图", session_id="g"),
                decision=RouteDecision(domains=[]),
                bundle=_fake_bundle(None),
                llm=lambda m: "x",
                image_path="/tmp/x.jpg",
            ))
        statuses = [e["text"] for e in events if e["kind"] == "status"]
        result = next(e["result"] for e in events if e["kind"] == "result")
        self.assertEqual(result.steps[0]["mode"], "direct")
        self.assertEqual(result.display_images, [])
        self.assertIn("① 视觉模型正在识别图片 …", statuses)
        self.assertIn("② 正在检索本地知识库 …", statuses)
        self.assertEqual(retriever.text_calls[0]["question"], "看图")

    def test_uploaded_image_covered_skips_pick_query(self):
        # 带图且覆盖：先 VLM 再用描述+问题检索文本库与相似图；状态无③选图
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "a.jpg"
            img.write_bytes(b"x")
            h = _StrategyHarness(
                text_hits=[_text_hit(0.9)],
                image_path="/tmp/input.jpg",
                image_hits=[_image_hit(0.8, str(img), caption="病鱼图鉴")],
            )
            statuses, result = h.run()
        self.assertEqual(result.steps[0]["image"], True)
        self.assertEqual(len(result.display_images), 1)
        self.assertNotIn("③ 正在选取相关图鉴图片 …", statuses)
        self.assertIn("① 视觉模型正在识别图片 …", statuses)
        self.assertIn("② 正在检索本地知识库 …", statuses)
        self.assertIn("正在检索相似图片 …", statuses)
        # 顺序：VLM 识图必须在文本检索之前
        self.assertLess(
            statuses.index("① 视觉模型正在识别图片 …"),
            statuses.index("② 正在检索本地知识库 …"),
        )
        # 文本检索必须同时包含用户问题与 VLM 描述
        self.assertEqual(len(h.retriever.text_calls), 1)
        text_q = h.retriever.text_calls[0]["question"]
        self.assertIn("七彩神仙鱼发黑怎么办", text_q)
        self.assertIn("一条缩鳍的鱼", text_q)
        # 图片证据检索用的是 VLM 描述 + 问题，而非品种名抽取
        self.assertEqual(len(h.retriever.image_calls), 1)
        self.assertIn("一条缩鳍的鱼", h.retriever.image_calls[0]["query"])

    def test_image_only_generic_prompt_uses_vlm_desc_for_text_search(self):
        # 只传图不打字（入口自动填“请帮我诊断这张图片。”）时，直接用 VLM 描述检索 text_chunks
        retriever = _FakeRetriever(text_hits=[_text_hit(0.88)], image_hits=[])
        with mock.patch.object(rag_evidence.RAGRetriever, "shared", return_value=retriever), \
             mock.patch.object(vision.RAGRetriever, "shared", return_value=retriever), \
             mock.patch.object(strat_mod, "vlm_describe_image",
                               return_value="金鱼体表有白色小点，略微缩鳍"), \
             mock.patch.object(strat_mod, "direct_answer", return_value="诊断结果"):
            events = list(DeterministicRAGStrategy().run_events(
                request=AgentRequest(text="请帮我诊断这张图片。", session_id="g"),
                decision=RouteDecision(domains=["fish"]),
                bundle=_fake_bundle("fish"),
                llm=lambda m: "x",
                image_path="/tmp/white_spot.jpg",
                domain="fish",
            ))
        result = next(e["result"] for e in events if e["kind"] == "result")
        self.assertEqual(result.steps[0]["mode"], "direct")
        self.assertEqual(
            retriever.text_calls[0]["question"],
            "金鱼体表有白色小点，略微缩鳍",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)


def _drain_each_next_in_new_thread(gen):
    """模拟 Gradio/anyio：生成器每次 next() 都在独立线程（独立 Context）推进。"""
    import threading

    events = []
    while True:
        box = {}

        def _step():
            try:
                box["value"] = next(gen)
            except StopIteration:
                box["stop"] = True
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc

        t = threading.Thread(target=_step)
        t.start()
        t.join()
        if "error" in box:
            raise box["error"]
        if "stop" in box:
            return events
        events.append(box["value"])


class TestCrossContextDispatch(unittest.TestCase):
    def test_web_branch_context_bound_across_threads(self):
        # 回归：联网分支必须在单次 next() 内紧贴绑定上下文，不能跨 yield；
        # 否则 Gradio/anyio 跨线程驱动时 reset token 报 "different Context"
        h = _StrategyHarness(text_hits=[_text_hit(0.60)], allow_web=True, domain="fish")
        for patch in h._patches:
            patch.start()
        try:
            gen = DeterministicRAGStrategy().run_events(
                request=AgentRequest(text="未覆盖问题", session_id="g"),
                decision=RouteDecision(domains=["fish"]),
                bundle=_fake_bundle("fish"),
                llm=lambda m: "x",
                allow_web=True,
                domain="fish",
                history_text="",
                web_agent_factory=lambda: h.web_agent,
            )
            events = _drain_each_next_in_new_thread(gen)
        finally:
            for patch in h._patches:
                patch.stop()

        result = next(e["result"] for e in events if e["kind"] == "result")
        self.assertEqual(result.steps[0]["mode"], "web_react")
        self.assertEqual(len(h.web_agent.run_calls), 1)
        # 即便每次 next 换线程，agent.run 内仍能读到本次绑定的 search_domains
        self.assertEqual(h.web_agent.bound_search, ["fish"])
