# -*- coding: utf-8 -*-
"""
Unit Test Tuần 5: Kiểm thử tự động cho hàm đo khác biệt xếp hạng (Evaluator.compare_rankers)
và hàm đo thời gian truy vấn trung bình (Evaluator.measure_avg_query_time_ms),
kèm kiểm thử cho QueryExpander.

Đồ án Cơ sở ngành CNTT - Đề tài : Xây dựng chỉ mục ngược và xếp hạng TF-IDF / BM25
Sinh viên thực hiện: Phan Nguyễn Ngọc Thiện - 66133552
"""

import time
import unittest
from typing import Dict, List, Tuple, Any

from preprocessor import VietnamesePreprocessor
from inverted_index import InvertedIndex
from ranker import TFIDFRanker, BM25Ranker
from evaluator import Evaluator
from query_expander import QueryExpander


class _MockPreprocessor:
    """Bộ tiền xử lý giả lập đếm số lần gọi để kiểm thử tham số include_preprocessing."""

    def __init__(self) -> None:
        self.call_count: int = 0

    def preprocess(self, text: str) -> List[str]:
        self.call_count += 1
        return text.lower().split()


class _MockIndex:
    """Chỉ mục giả lập nhẹ phục vụ kiểm thử đơn vị độc lập."""

    def __init__(self, doc_ids: List[int]) -> None:
        self.documents: Dict[int, Dict[str, Any]] = {d: {"doc_id": d} for d in doc_ids}
        self.preprocessor = _MockPreprocessor()


class _MockRanker:
    """
    Bộ xếp hạng giả lập trả về danh sách thứ hạng định sẵn theo query_text,
    có tùy chọn chèn độ trễ (delay_sec) để kiểm chứng độ chính xác của phép đo thời gian.
    """

    def __init__(
        self,
        ranking_map: Dict[str, List[Tuple[int, float]]],
        doc_ids: List[int],
        delay_sec: float = 0.0
    ) -> None:
        self.ranking_map = ranking_map
        self.index = _MockIndex(doc_ids)
        self.delay_sec = delay_sec
        self.rank_call_count: int = 0

    def rank(self, query: Any, top_k: int = 5) -> List[Tuple[int, float]]:
        self.rank_call_count += 1
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        key = " ".join(query) if isinstance(query, list) else str(query)
        ranked = self.ranking_map.get(key, [])
        return ranked[:top_k]


class TestEvaluatorCompareRankers(unittest.TestCase):
    """Kiểm thử đơn vị cho Evaluator.compare_rankers()."""

    def test_identical_rankers_have_zero_differences(self) -> None:
        """Hai bộ xếp hạng trả về kết quả giống hệt nhau phải có mọi chỉ số khác biệt bằng 0."""
        ranking_map = {
            "q1": [(1, 2.0), (2, 1.5), (3, 1.0)],
            "q2": [(2, 3.0), (1, 1.0), (3, 0.5)],
        }
        ranker_a = _MockRanker(ranking_map, doc_ids=[1, 2, 3])
        ranker_b = _MockRanker(ranking_map, doc_ids=[1, 2, 3])
        queries = [
            {"query_id": 1, "query_text": "q1", "ground_truth_doc_id": 1},
            {"query_id": 2, "query_text": "q2", "ground_truth_doc_id": 2},
        ]

        res = Evaluator.compare_rankers(ranker_a, ranker_b, queries, top_k=3)
        self.assertEqual(res["total_queries"], 2)
        self.assertEqual(res["diff_top1_count"], 0)
        self.assertEqual(res["diff_topk_count"], 0)
        self.assertEqual(res["diff_gt_rank_count"], 0)
        self.assertEqual(res["b_better_than_a"], 0)
        self.assertEqual(res["a_better_than_b"], 0)
        self.assertEqual(res["diff_top1_details"], [])
        self.assertEqual(res["diff_gt_details"], [])

    def test_synthetic_wins_losses_ties_and_missing_ground_truth(self) -> None:
        """
        Kiểm tra đầy đủ các tình huống:
          - Q1: Ranker B thắng (GT=1: A hạng 2 -> B hạng 1; khác Top-1 & Top-3).
          - Q2: Ranker A thắng (GT=2: A hạng 1 -> B hạng 3; khác Top-1 & Top-3).
          - Q3: Cùng Top-1 và cùng hạng GT=3 (hạng 1), nhưng vị trí 2 & 3 đổi chỗ (khác Top-3, không khác Top-1 & GT).
          - Q4: GT=4 bị sót ở A (rank=0) nhưng tìm thấy ở B (rank=2) -> B phải được tính là thắng!
        """
        map_a = {
            "q1": [(2, 2.0), (1, 1.0), (3, 0.5)],
            "q2": [(2, 2.5), (3, 1.2), (1, 0.8)],
            "q3": [(3, 3.0), (1, 2.0), (2, 1.0)],
            "q4": [(1, 2.0), (2, 1.0)],
        }
        map_b = {
            "q1": [(1, 2.2), (2, 1.5), (3, 0.4)],
            "q2": [(3, 2.0), (1, 1.5), (2, 1.0)],
            "q3": [(3, 3.1), (2, 2.1), (1, 0.9)],
            "q4": [(1, 2.0), (4, 1.5), (2, 1.0)],
        }
        ranker_a = _MockRanker(map_a, doc_ids=[1, 2, 3, 4])
        ranker_b = _MockRanker(map_b, doc_ids=[1, 2, 3, 4])
        queries = [
            {"query_id": 1, "query_text": "q1", "ground_truth_doc_id": 1},
            {"query_id": 2, "query_text": "q2", "ground_truth_doc_id": 2},
            {"query_id": 3, "query_text": "q3", "ground_truth_doc_id": 3},
            {"query_id": 4, "query_text": "q4", "ground_truth_doc_id": 4},
        ]

        res = Evaluator.compare_rankers(
            ranker_a, ranker_b, queries, top_k=3, name_a="ModelA", name_b="ModelB"
        )
        self.assertEqual(res["total_queries"], 4)
        self.assertEqual(res["diff_top1_count"], 2)      # Q1, Q2
        self.assertEqual(res["diff_topk_count"], 4)      # Q1, Q2, Q3, Q4 đều khác danh sách Top-3
        self.assertEqual(res["diff_gt_rank_count"], 3)   # Q1, Q2, Q4
        self.assertEqual(res["b_better_than_a"], 2)      # Q1, Q4
        self.assertEqual(res["a_better_than_b"], 1)      # Q2

        winners_by_qid = {item["query_id"]: item["winner"] for item in res["diff_gt_details"]}
        self.assertEqual(winners_by_qid, {1: "ModelB", 2: "ModelA", 4: "ModelB"})

    def test_compare_rankers_on_real_chapter3_rank_reversal(self) -> None:
        """Kiểm chứng compare_rankers bắt chính xác pha đảo ngôi D3 -> D1 giữa TF-IDF và BM25 ở Chương 3."""
        prep = VietnamesePreprocessor(use_external_tokenizer=False)
        mini_corpus = [
            {"doc_id": 1, "text": "Mức học phí ngành công nghệ thông tin hệ đại trà."},
            {"doc_id": 2, "text": "Điểm chuẩn trúng tuyển ngành công nghệ thông tin."},
            {"doc_id": 3, "text": "Quy định đóng học phí, miễn giảm học phí và chính sách học phí cho sinh viên diện chính sách."}
        ]
        idx = InvertedIndex(preprocessor=prep)
        idx.build_index(mini_corpus)
        tfidf = TFIDFRanker(idx)
        bm25 = BM25Ranker(idx, k1=1.5, b=0.75)

        queries = [{"query_id": 1, "query_text": "Học phí công nghệ thông tin", "ground_truth_doc_id": 1}]
        res = Evaluator.compare_rankers(tfidf, bm25, queries, top_k=3)

        self.assertEqual(res["diff_top1_count"], 1)
        self.assertEqual(res["diff_topk_count"], 1)
        self.assertEqual(res["diff_gt_rank_count"], 1)
        self.assertEqual(res["b_better_than_a"], 1)
        self.assertEqual(res["a_better_than_b"], 0)
        self.assertEqual(res["diff_gt_details"][0]["rank_a"], 2)
        self.assertEqual(res["diff_gt_details"][0]["rank_b"], 1)
        self.assertEqual(res["diff_gt_details"][0]["winner"], "BM25")

    def test_compare_rankers_empty_queries(self) -> None:
        """Tập truy vấn rỗng phải trả về kết quả an toàn với các bộ đếm bằng 0."""
        ranker_a = _MockRanker({}, doc_ids=[1])
        ranker_b = _MockRanker({}, doc_ids=[1])
        res = Evaluator.compare_rankers(ranker_a, ranker_b, [], top_k=5)
        self.assertEqual(res["total_queries"], 0)
        self.assertEqual(res["diff_top1_count"], 0)
        self.assertEqual(res["diff_topk_count"], 0)
        self.assertEqual(res["diff_gt_rank_count"], 0)


class TestEvaluatorMeasureAvgQueryTime(unittest.TestCase):
    """Kiểm thử đơn vị cho Evaluator.measure_avg_query_time_ms()."""

    def test_empty_queries_or_non_positive_repeats_returns_zero(self) -> None:
        """Trả về 0.0 khi danh sách truy vấn rỗng hoặc repeats <= 0."""
        ranker = _MockRanker({}, doc_ids=[1])
        self.assertEqual(Evaluator.measure_avg_query_time_ms(ranker, [], repeats=5), 0.0)
        queries = [{"query_id": 1, "query_text": "học phí", "ground_truth_doc_id": 1}]
        self.assertEqual(Evaluator.measure_avg_query_time_ms(ranker, queries, repeats=0), 0.0)

    def test_controlled_latency_measurement_accuracy_and_call_counts(self) -> None:
        """
        Kiểm chứng độ chính xác phép đo ms với bộ xếp hạng giả lập có độ trễ cố định 5 ms/query:
          - Số lượt gọi rank() phải đúng bằng len(queries) * (1 warm-up + repeats).
          - Thời gian trung bình đo được phải >= 4.5 ms và hợp lý (< 30 ms).
        """
        delay_sec = 0.005  # 5 ms
        ranking_map = {"hoc phi": [(1, 1.0)], "diem chuan": [(2, 1.0)]}
        ranker = _MockRanker(ranking_map, doc_ids=[1, 2], delay_sec=delay_sec)
        queries = [
            {"query_id": 1, "query_text": "hoc phi", "ground_truth_doc_id": 1},
            {"query_id": 2, "query_text": "diem chuan", "ground_truth_doc_id": 2},
        ]

        repeats = 4
        avg_ms = Evaluator.measure_avg_query_time_ms(
            ranker, queries, top_k=2, repeats=repeats, include_preprocessing=False
        )

        # Kiểm tra số lần gọi: 2 queries * (1 warm-up + 4 repeats) = 10 lần gọi rank()
        self.assertEqual(ranker.rank_call_count, len(queries) * (1 + repeats))
        # Khi include_preprocessing=False, preprocess() chỉ chạy 1 lần mỗi câu trước vòng lặp đo
        self.assertEqual(ranker.index.preprocessor.call_count, len(queries))
        # Độ trễ đo được phải phản ánh đúng ~5 ms/truy vấn
        self.assertGreaterEqual(avg_ms, 4.5)
        self.assertLess(avg_ms, 30.0)

    def test_include_preprocessing_flag_behavior_on_real_rankers(self) -> None:
        """Kiểm chứng phép đo thời gian thực trên TFIDFRanker và BM25Ranker ở cả 2 chế độ."""
        prep = VietnamesePreprocessor(use_external_tokenizer=False)
        corpus = [
            {"doc_id": 1, "text": "Mức học phí ngành công nghệ thông tin hệ đại trà."},
            {"doc_id": 2, "text": "Điểm chuẩn trúng tuyển ngành công nghệ thông tin."},
            {"doc_id": 3, "text": "Quy định đóng học phí và chính sách miễn giảm học phí."}
        ]
        idx = InvertedIndex(preprocessor=prep)
        idx.build_index(corpus)
        bm25 = BM25Ranker(idx, k1=1.5, b=0.75)

        queries = [
            {"query_id": 1, "query_text": "Học phí công nghệ thông tin", "ground_truth_doc_id": 1},
            {"query_id": 2, "query_text": "Điểm chuẩn công nghệ thông tin", "ground_truth_doc_id": 2},
        ]

        ms_full = Evaluator.measure_avg_query_time_ms(
            bm25, queries, top_k=3, repeats=30, include_preprocessing=True
        )
        ms_rank = Evaluator.measure_avg_query_time_ms(
            bm25, queries, top_k=3, repeats=30, include_preprocessing=False
        )

        self.assertIsInstance(ms_full, float)
        self.assertIsInstance(ms_rank, float)
        self.assertGreater(ms_full, 0.0)
        self.assertGreater(ms_rank, 0.0)
        # Đo trọn gói gồm tiền xử lý phải lớn hơn đo thuần bước xếp hạng
        self.assertGreater(ms_full, ms_rank)


class TestQueryExpander(unittest.TestCase):
    """Kiểm thử bổ sung cho bộ mở rộng truy vấn đồng nghĩa QueryExpander (Nhiệm vụ 2)."""

    def test_bidirectional_and_abbreviation_expansion(self) -> None:
        expander = QueryExpander()

        exp1, added1 = expander.expand("Năm nay trường nhận theo mấy hình thức xét tuyển?")
        self.assertIn("phương thức", added1)
        self.assertIn("phương thức", exp1)

        exp2, added2 = expander.expand("Muốn thi ngành CNTT thì đăng ký khối thi nào?")
        self.assertIn("tổ hợp", added2)
        self.assertIn("công nghệ thông tin", added2)

        # Kiểm tra chiều ngược không bơm viết tắt 'cntt' vào câu đầy đủ
        exp3, added3 = expander.expand("Ngành công nghệ thông tin xét tổ hợp nào?")
        self.assertNotIn("cntt", added3)
        self.assertIn("khối thi", added3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
