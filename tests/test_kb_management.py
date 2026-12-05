# -*- coding: utf-8 -*-
"""前后端知识库管理全链路单元测试（真实 Chroma + mock Embedding，无网络/GPU 依赖）。"""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chromadb
from fastapi.testclient import TestClient

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from script import fastapi_server as fapi  # noqa: E402
from src import rag_retriever as rr  # noqa: E402
from src import vector_store as vs  # noqa: E402


class _DeterministicEmbedder:
    """按文本关键词映射固定 4 维向量的测试桩件。"""

    def __init__(self, base_url="http://localhost:8002/v1", model="Qwen3-Embedding-0.6B", **kwargs):
        self.base_url = base_url
        self.model = model

    def health_check(self) -> None:
        return None

    @property
    def dim(self) -> int:
        return 4

    @staticmethod
    def _vec(text: str):
        if "白点" in text or "亚甲基蓝" in text:
            return [0.9, 0.1, 0.0, 0.0]
        if "绿萝" in text or "黄叶" in text:
            return [0.0, 0.1, 0.9, 0.0]
        return [0.1, 0.9, 0.0, 0.0]

    def encode(self, texts, instruction=None, progress_every=200):
        return [self._vec(t) for t in texts]


class TestKnowledgeBaseManagement(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.store_dir = self.tmp_dir / "vector_store"
        self.chroma_dir = self.store_dir / "chroma"
        self.fp_path = self.store_dir / "embedding_fingerprint.json"
        self.data_root = self.tmp_dir / "data"
        self.data_root.mkdir(parents=True, exist_ok=True)

        # 预先创建一个独立的 PersistentClient 供所有模块共用
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        vs.get_collection(self.chroma_client, vs.TEXT_SPEC)

        self._saved_retriever = rr.RAGRetriever._shared
        rr.RAGRetriever._shared = None

        self._patches = [
            mock.patch.object(vs, "STORE_DIR", self.store_dir),
            mock.patch.object(vs, "CHROMA_DIR", self.chroma_dir),
            mock.patch.object(vs, "FINGERPRINT_PATH", self.fp_path),
            mock.patch.object(vs, "get_client", return_value=self.chroma_client),
            mock.patch.object(rr, "CHROMA_DIR", self.chroma_dir),
            mock.patch.object(fapi, "DATA_ROOT", self.data_root),
            mock.patch("src.embedding_client.RemoteTextEmbedder", _DeterministicEmbedder),
        ]
        for p in self._patches:
            p.start()

        # 给共享 retriever 注入测试 embedding 桩件
        retriever = rr.RAGRetriever.shared()
        retriever._text_embedder = _DeterministicEmbedder()
        self.client = TestClient(fapi.app)

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        rr.RAGRetriever._shared = self._saved_retriever
        self._tmp.cleanup()

    def test_create_toggle_and_delete_note_affects_rag_retrieval(self):
        # 1) 真入库
        resp = self.client.post(
            "/api/kb/notes",
            json={
                "title": "金鱼白点病护理归档",
                "content": "金鱼白点病需要升温至28度并配合亚甲基蓝药浴。",
                "domain": "fish",
                "collection": "crawled_notes",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["chunksCreated"], 1)
        item_id = data["items"][0]["id"]

        # 2) 立即可被向量检索与混合检索召回
        retriever = rr.RAGRetriever.shared()
        hits_dense = retriever.search_text("金鱼白点病", k=3, domain="fish")
        self.assertEqual(len(hits_dense), 1)
        self.assertIn("亚甲基蓝", hits_dense[0].text)

        hits_hybrid = retriever.hybrid_search_text("亚甲基蓝 白点病", k=3, domain="fish")
        self.assertEqual(len(hits_hybrid), 1)

        # 3) 停用后向量检索与混合检索（含 BM25）均跳过
        patch_resp = self.client.patch(
            f"/api/kb/items/crawled_notes/{item_id}",
            json={"enabled": False},
        )
        self.assertEqual(patch_resp.status_code, 200)
        self.assertFalse(patch_resp.json()["enabled"])

        self.assertEqual(retriever.search_text("金鱼白点病", k=3, domain="fish"), [])
        self.assertEqual(retriever.hybrid_search_text("亚甲基蓝 白点病", k=3, domain="fish"), [])

        # 列表接口反映真实 enabled=False
        list_resp = self.client.get("/api/kb/items?collection=crawled_notes")
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(len(list_resp.json()["items"]), 1)
        self.assertFalse(list_resp.json()["items"][0]["enabled"])

        # 4) 重新启用后恢复召回
        self.client.patch(
            f"/api/kb/items/crawled_notes/{item_id}",
            json={"enabled": True},
        )
        self.assertEqual(len(retriever.hybrid_search_text("亚甲基蓝", k=3, domain="fish")), 1)

        # 5) 真删除后列表与检索均消失
        del_resp = self.client.delete(f"/api/kb/items/crawled_notes/{item_id}")
        self.assertEqual(del_resp.status_code, 200)
        list_after = self.client.get("/api/kb/items?collection=crawled_notes")
        self.assertEqual(list_after.json()["total"], 0)
        self.assertEqual(retriever.hybrid_search_text("亚甲基蓝", k=3, domain="fish"), [])

    def test_upload_txt_sync_ingest_and_pdf_background_job(self):
        # 1) 上传 .txt 立即切分编码进 text_chunks
        txt_resp = self.client.post(
            "/api/kb/upload-book",
            data={"domain": "flower", "chunk_tokens": "512", "use_ocr": "false"},
            files={"file": ("绿萝养护手册.txt", "绿萝叶子发黄通常是盆土长期积水导致烂根。".encode("utf-8"), "text/plain")},
        )
        self.assertEqual(txt_resp.status_code, 200, txt_resp.text)
        txt_body = txt_resp.json()
        self.assertEqual(txt_body["status"], "completed")
        self.assertEqual(txt_body["chunksCreated"], 1)

        list_books = self.client.get("/api/kb/items?collection=text_chunks&domain=flower")
        self.assertEqual(list_books.status_code, 200)
        self.assertEqual(list_books.json()["total"], 1)
        self.assertIn("绿萝", list_books.json()["items"][0]["title"])

        # 2) 上传 .pdf 返回后台 processing 任务且可查询任务状态
        with mock.patch.object(fapi, "_run_book_ingest_job") as m_bg:
            pdf_resp = self.client.post(
                "/api/kb/upload-book",
                data={"domain": "fish", "chunk_tokens": "512", "use_ocr": "false"},
                files={"file": ("观赏鱼图鉴.pdf", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")},
            )
        self.assertEqual(pdf_resp.status_code, 200, pdf_resp.text)
        pdf_body = pdf_resp.json()
        self.assertEqual(pdf_body["status"], "processing")
        job_id = pdf_body["job"]["id"]
        self.assertEqual(m_bg.call_count, 1)

        job_resp = self.client.get(f"/api/kb/jobs/{job_id}")
        self.assertEqual(job_resp.status_code, 200)
        self.assertEqual(job_resp.json()["id"], job_id)


if __name__ == "__main__":
    unittest.main()
