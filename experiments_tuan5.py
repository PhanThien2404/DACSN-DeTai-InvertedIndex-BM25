# -*- coding: utf-8 -*-
"""
Thực nghiệm Tuần 5:
  1. Chia 120 truy vấn thành tập dev (60) và tập test (60): chọn (k1, b) tốt nhất trên dev,
     báo cáo kết quả trên tập test độc lập; lặp lại 3 lần chia ngẫu nhiên (seeds = 42, 123, 2026).
  2. Phân tích các truy vấn trượt Top-3 (Q17, Q39...): xác định lỗi lệch từ đồng nghĩa (Lexical Gap),
     thử mở rộng truy vấn bằng từ điển đồng nghĩa nhỏ (QueryExpander) và đo lại Recall@k, MRR.

Đồ án Cơ sở ngành CNTT - Đề tài : Xây dựng chỉ mục ngược và xếp hạng TF-IDF / BM25
Sinh viên thực hiện: Phan Nguyễn Ngọc Thiện - 66133552
"""

import json
import os
import random
from statistics import mean, stdev
from typing import Dict, Any, List, Tuple

from preprocessor import VietnamesePreprocessor, HAS_PYVI
from inverted_index import InvertedIndex
from ranker import TFIDFRanker, BM25Ranker
from evaluator import Evaluator
from query_expander import QueryExpander


DATA_FILE = "faq_data_Tuan4.json"
K1_GRID = [0.9, 1.2, 1.5, 2.0]
B_GRID = [0.25, 0.5, 0.75, 1.0]
RANDOM_SEEDS = [42, 123, 2026]


def load_dataset(filepath: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu '{filepath}'. "
            "Hãy đảm bảo faq_data_Tuan4.json nằm cùng thư mục với mã nguồn."
        )
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["corpus"], data["test_queries"]


def run_dev_test_splits(
    idx: InvertedIndex,
    queries: List[Dict[str, Any]],
    seeds: List[int] = RANDOM_SEEDS
) -> Dict[str, Any]:
    """
    Nhiệm vụ 1: Chia 120 truy vấn thành dev (60) và test (60),
    chọn (k1, b) tốt nhất trên dev (ưu tiên MRR, hòa xét Recall@1),
    sau đó đánh giá trên tập test độc lập và đối sánh với BM25 mặc định (1.5, 0.75) & TF-IDF.
    Lặp 3 lần chia ngẫu nhiên.
    """
    print("=" * 98)
    print("NHIỆM VỤ 1: CHIA DEV (60) / TEST (60) LẶP 3 LẦN NGẪU NHIÊN – CHỌN (k1, b) TRÊN DEV, ĐO TRÊN TEST")
    print("=" * 98)

    bm25_models: Dict[Tuple[float, float], BM25Ranker] = {
        (k1, b): BM25Ranker(idx, k1=k1, b=b)
        for k1 in K1_GRID
        for b in B_GRID
    }
    tfidf_model = TFIDFRanker(idx)

    splits_out: List[Dict[str, Any]] = []

    header = (
        f"{'Lần':<4} | {'Seed':<5} | {'Best Dev (k1,b)':<16} | {'Dev MRR':>7} | "
        f"{'Test Tuned R@1':>14} | {'Test Tuned MRR':>14} | "
        f"{'Test Def R@1':>12} | {'Test Def MRR':>12} | {'Delta MRR':>9}"
    )
    print(header)
    print("-" * len(header))

    tuned_r1s, tuned_r3s, tuned_r5s, tuned_mrrs = [], [], [], []
    def_r1s, def_r3s, def_r5s, def_mrrs = [], [], [], []
    tfidf_r1s, tfidf_mrrs = [], []

    for split_idx, seed in enumerate(seeds, start=1):
        rng = random.Random(seed)
        shuffled = list(queries)
        rng.shuffle(shuffled)
        dev_queries = shuffled[:60]
        test_queries = shuffled[60:]

        # 1. Chọn (k1, b) tối ưu trên tập dev (60 câu)
        best_params: Tuple[float, float] = (1.5, 0.75)
        best_dev_metrics: Dict[str, float] = {}
        best_key: Tuple[float, float] = (-1.0, -1.0)

        for k1 in K1_GRID:
            for b in B_GRID:
                m_dev = Evaluator.evaluate_ranker(bm25_models[(k1, b)], dev_queries, k_values=(1, 3, 5, 10))
                key = (round(m_dev["MRR"], 8), round(m_dev["Recall@1"], 8))
                if key > best_key:
                    best_key = key
                    best_params = (k1, b)
                    best_dev_metrics = m_dev

        # 2. Đánh giá trên tập test độc lập (60 câu)
        m_test_tuned = Evaluator.evaluate_ranker(bm25_models[best_params], test_queries, k_values=(1, 3, 5, 10))
        m_test_default = Evaluator.evaluate_ranker(bm25_models[(1.5, 0.75)], test_queries, k_values=(1, 3, 5, 10))
        m_test_tfidf = Evaluator.evaluate_ranker(tfidf_model, test_queries, k_values=(1, 3, 5, 10))

        delta_mrr = m_test_tuned["MRR"] - m_test_default["MRR"]

        tuned_r1s.append(m_test_tuned["Recall@1"] * 100)
        tuned_r3s.append(m_test_tuned["Recall@3"] * 100)
        tuned_r5s.append(m_test_tuned["Recall@5"] * 100)
        tuned_mrrs.append(m_test_tuned["MRR"])

        def_r1s.append(m_test_default["Recall@1"] * 100)
        def_r3s.append(m_test_default["Recall@3"] * 100)
        def_r5s.append(m_test_default["Recall@5"] * 100)
        def_mrrs.append(m_test_default["MRR"])

        tfidf_r1s.append(m_test_tfidf["Recall@1"] * 100)
        tfidf_mrrs.append(m_test_tfidf["MRR"])

        row = {
            "split_id": split_idx,
            "seed": seed,
            "dev_size": len(dev_queries),
            "test_size": len(test_queries),
            "selected_k1": best_params[0],
            "selected_b": best_params[1],
            "dev_best": {
                "Recall@1": round(best_dev_metrics["Recall@1"] * 100, 2),
                "Recall@3": round(best_dev_metrics["Recall@3"] * 100, 2),
                "Recall@5": round(best_dev_metrics["Recall@5"] * 100, 2),
                "Recall@10": round(best_dev_metrics["Recall@10"] * 100, 2),
                "MRR": round(best_dev_metrics["MRR"], 4),
            },
            "test_tuned": {
                "Recall@1": round(m_test_tuned["Recall@1"] * 100, 2),
                "Recall@3": round(m_test_tuned["Recall@3"] * 100, 2),
                "Recall@5": round(m_test_tuned["Recall@5"] * 100, 2),
                "Recall@10": round(m_test_tuned["Recall@10"] * 100, 2),
                "MRR": round(m_test_tuned["MRR"], 4),
            },
            "test_default_1.5_0.75": {
                "Recall@1": round(m_test_default["Recall@1"] * 100, 2),
                "Recall@3": round(m_test_default["Recall@3"] * 100, 2),
                "Recall@5": round(m_test_default["Recall@5"] * 100, 2),
                "Recall@10": round(m_test_default["Recall@10"] * 100, 2),
                "MRR": round(m_test_default["MRR"], 4),
            },
            "test_tfidf": {
                "Recall@1": round(m_test_tfidf["Recall@1"] * 100, 2),
                "Recall@3": round(m_test_tfidf["Recall@3"] * 100, 2),
                "Recall@5": round(m_test_tfidf["Recall@5"] * 100, 2),
                "Recall@10": round(m_test_tfidf["Recall@10"] * 100, 2),
                "MRR": round(m_test_tfidf["MRR"], 4),
            },
            "delta_test_mrr_tuned_vs_default": round(delta_mrr, 4),
        }
        splits_out.append(row)

        params_str = f"({best_params[0]:.1f}, {best_params[1]:.2f})"
        print(
            f"{split_idx:<4} | {seed:<5} | {params_str:<16} | {row['dev_best']['MRR']:>7.4f} | "
            f"{row['test_tuned']['Recall@1']:>13.2f}% | {row['test_tuned']['MRR']:>14.4f} | "
            f"{row['test_default_1.5_0.75']['Recall@1']:>11.2f}% | {row['test_default_1.5_0.75']['MRR']:>12.4f} | "
            f"{delta_mrr:>+9.4f}"
        )

    print("-" * len(header))
    summary = {
        "test_tuned_mean_R1": round(mean(tuned_r1s), 2),
        "test_tuned_std_R1": round(stdev(tuned_r1s), 2),
        "test_tuned_mean_R3": round(mean(tuned_r3s), 2),
        "test_tuned_mean_R5": round(mean(tuned_r5s), 2),
        "test_tuned_mean_MRR": round(mean(tuned_mrrs), 4),
        "test_tuned_std_MRR": round(stdev(tuned_mrrs), 4),
        "test_default_mean_R1": round(mean(def_r1s), 2),
        "test_default_std_R1": round(stdev(def_r1s), 2),
        "test_default_mean_R3": round(mean(def_r3s), 2),
        "test_default_mean_R5": round(mean(def_r5s), 2),
        "test_default_mean_MRR": round(mean(def_mrrs), 4),
        "test_default_std_MRR": round(stdev(def_mrrs), 4),
        "test_tfidf_mean_R1": round(mean(tfidf_r1s), 2),
        "test_tfidf_mean_MRR": round(mean(tfidf_mrrs), 4),
        "mean_delta_MRR_tuned_vs_default": round(mean(tuned_mrrs) - mean(def_mrrs), 4),
    }

    print(
        "Trung bình 3 lần chia trên Test (60 câu):\n"
        f"  - BM25 Tuned (chọn trên Dev) : Recall@1 = {summary['test_tuned_mean_R1']:.2f}% ± {summary['test_tuned_std_R1']:.2f}% | "
        f"MRR = {summary['test_tuned_mean_MRR']:.4f} ± {summary['test_tuned_std_MRR']:.4f}\n"
        f"  - BM25 Mặc định (1.5, 0.75)  : Recall@1 = {summary['test_default_mean_R1']:.2f}% ± {summary['test_default_std_R1']:.2f}% | "
        f"MRR = {summary['test_default_mean_MRR']:.4f} ± {summary['test_default_std_MRR']:.4f}\n"
        f"  - TF-IDF (Đối sánh nền)      : Recall@1 = {summary['test_tfidf_mean_R1']:.2f}% | MRR = {summary['test_tfidf_mean_MRR']:.4f}\n"
        f"  ==> Chênh lệch TB (Tuned - Mặc định) trên Test: {summary['mean_delta_MRR_tuned_vs_default']:+.4f} MRR."
    )

    return {"splits": splits_out, "summary": summary}


def run_error_analysis_and_synonym_expansion(
    idx: InvertedIndex,
    corpus: List[Dict[str, Any]],
    queries: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Nhiệm vụ 2:
      - Liệt kê và phân tích tất cả truy vấn trượt Top-3 (rank > 3 hoặc = 0) của BM25 (1.5, 0.75) và TF-IDF.
      - Áp dụng QueryExpander (từ điển đồng nghĩa nhỏ miền tuyển sinh) và đo lại toàn bộ 120 truy vấn.
      - Kiểm tra chi tiết từng truy vấn cải thiện / suy giảm (query drift).
    """
    print("\n" + "=" * 98)
    print("NHIỆM VỤ 2: PHÂN TÍCH TRUY VẤN TRƯỢT TOP-3 & MỞ RỘNG TRUY VẤN BẰNG TỪ ĐIỂN ĐỒNG NGHĨA NHỎ")
    print("=" * 98)

    tfidf = TFIDFRanker(idx)
    bm25 = BM25Ranker(idx, k1=1.5, b=0.75)
    expander = QueryExpander()
    expanded_queries = expander.expand_query_list(queries)

    corpus_map = {d["doc_id"]: d for d in corpus}
    max_k = len(corpus)

    # 1. Tìm toàn bộ truy vấn trượt Top-3 trước khi mở rộng
    missed_top3_before: List[Dict[str, Any]] = []
    for q_orig, q_exp in zip(queries, expanded_queries):
        qid = q_orig["query_id"]
        gt = int(q_orig["ground_truth_doc_id"])

        b_before = [d for d, _ in bm25.rank(q_orig["query_text"], top_k=max_k)]
        t_before = [d for d, _ in tfidf.rank(q_orig["query_text"], top_k=max_k)]
        rb_before = Evaluator.find_rank(b_before, gt)
        rt_before = Evaluator.find_rank(t_before, gt)

        if rb_before > 3 or rb_before == 0 or rt_before > 3 or rt_before == 0:
            b_after = [d for d, _ in bm25.rank(q_exp["query_text"], top_k=max_k)]
            t_after = [d for d, _ in tfidf.rank(q_exp["query_text"], top_k=max_k)]
            rb_after = Evaluator.find_rank(b_after, gt)
            rt_after = Evaluator.find_rank(t_after, gt)

            missed_top3_before.append({
                "query_id": qid,
                "ground_truth_doc_id": gt,
                "query_text": q_orig["query_text"],
                "gt_question": corpus_map[gt]["question"],
                "bm25_top1_before": b_before[0] if b_before else None,
                "bm25_rank_before": rb_before,
                "bm25_rank_after": rb_after,
                "tfidf_rank_before": rt_before,
                "tfidf_rank_after": rt_after,
                "added_synonyms": q_exp["added_synonyms"],
            })

    print(f"- Số truy vấn trượt Top-3 (ở BM25 hoặc TF-IDF) trước khi mở rộng: {len(missed_top3_before)} / {len(queries)}")
    print(f"\n{'QID':>4} | {'GT':>3} | {'BM25 Tr->Sau':>12} | {'TFIDF Tr->Sau':>13} | {'Từ đồng nghĩa mở rộng':<30} | {'Câu truy vấn'}")
    print("-" * 108)
    for item in missed_top3_before:
        syn_str = ", ".join(item["added_synonyms"]) if item["added_synonyms"] else "(không khớp)"
        if len(syn_str) > 29:
            syn_str = syn_str[:26] + "..."
        q_short = item["query_text"][:36] + ("..." if len(item["query_text"]) > 36 else "")
        print(
            f"Q{item['query_id']:<3} | D{item['ground_truth_doc_id']:<2} | "
            f"{item['bm25_rank_before']:>4} -> {item['bm25_rank_after']:<5} | "
            f"{item['tfidf_rank_before']:>4} -> {item['tfidf_rank_after']:<6} | "
            f"{syn_str:<30} | {q_short}"
        )

    # 2. Đánh giá tổng thể trước và sau mở rộng truy vấn trên toàn bộ 120 câu
    m_tfidf_before = Evaluator.evaluate_ranker(tfidf, queries, k_values=(1, 3, 5, 10))
    m_tfidf_after = Evaluator.evaluate_ranker(tfidf, expanded_queries, k_values=(1, 3, 5, 10))
    m_bm25_before = Evaluator.evaluate_ranker(bm25, queries, k_values=(1, 3, 5, 10))
    m_bm25_after = Evaluator.evaluate_ranker(bm25, expanded_queries, k_values=(1, 3, 5, 10))

    print("\n" + "-" * 98)
    print(f"{'Thuật toán & Chế độ':<30} | {'Recall@1':>9} | {'Recall@3':>9} | {'Recall@5':>9} | {'Recall@10':>9} | {'MRR':>8}")
    print("-" * 98)
    summary_rows = [
        ("TF-IDF (Gốc)", m_tfidf_before),
        ("TF-IDF (+ Từ điển đồng nghĩa)", m_tfidf_after),
        ("BM25 1.5/0.75 (Gốc)", m_bm25_before),
        ("BM25 1.5/0.75 (+ Đồng nghĩa)", m_bm25_after),
    ]
    for label, m in summary_rows:
        print(
            f"{label:<30} | {m['Recall@1']*100:>8.2f}% | {m['Recall@3']*100:>8.2f}% | "
            f"{m['Recall@5']*100:>8.2f}% | {m['Recall@10']*100:>8.2f}% | {m['MRR']:>8.4f}"
        )
    print("-" * 98)

    # 3. Kiểm tra query drift (có câu nào bị giảm hạng sau mở rộng không?)
    drift_stats: Dict[str, Any] = {}
    for algo_key, rnk in [("TF-IDF", tfidf), ("BM25", bm25)]:
        improved, degraded = [], []
        for qo, qn in zip(queries, expanded_queries):
            gt = int(qo["ground_truth_doc_id"])
            ro = Evaluator.find_rank([d for d, _ in rnk.rank(qo["query_text"], top_k=max_k)], gt)
            rn = Evaluator.find_rank([d for d, _ in rnk.rank(qn["query_text"], top_k=max_k)], gt)
            if rn != ro:
                rec = {
                    "query_id": qo["query_id"],
                    "ground_truth_doc_id": gt,
                    "rank_before": ro,
                    "rank_after": rn,
                    "added_synonyms": qn["added_synonyms"],
                    "query_text": qo["query_text"],
                }
                if rn > 0 and (ro == 0 or rn < ro):
                    improved.append(rec)
                else:
                    degraded.append(rec)
        drift_stats[algo_key] = {
            "improved_count": len(improved),
            "degraded_count": len(degraded),
            "improved": improved,
            "degraded": degraded,
        }
        print(f"  - Kiểm tra biến động thứ hạng ({algo_key}): +{len(improved)} câu cải thiện | -{len(degraded)} câu suy giảm (query drift).")

    def fmt_metrics(m: Dict[str, float]) -> Dict[str, float]:
        return {
            "Recall@1": round(m["Recall@1"] * 100, 2),
            "Recall@3": round(m["Recall@3"] * 100, 2),
            "Recall@5": round(m["Recall@5"] * 100, 2),
            "Recall@10": round(m["Recall@10"] * 100, 2),
            "MRR": round(m["MRR"], 4),
        }

    return {
        "synonym_dictionary": {
            "bidirectional_groups": [list(g) for g in expander.bidirectional_synonyms],
            "abbreviation_expansions": expander.abbreviation_expansions,
        },
        "missed_top3_before": missed_top3_before,
        "metrics_before_after": {
            "tfidf_before": fmt_metrics(m_tfidf_before),
            "tfidf_after": fmt_metrics(m_tfidf_after),
            "tfidf_delta_mrr": round(m_tfidf_after["MRR"] - m_tfidf_before["MRR"], 4),
            "bm25_before": fmt_metrics(m_bm25_before),
            "bm25_after": fmt_metrics(m_bm25_after),
            "bm25_delta_mrr": round(m_bm25_after["MRR"] - m_bm25_before["MRR"], 4),
        },
        "query_drift_check": drift_stats,
    }


def main() -> None:
    corpus, queries = load_dataset(DATA_FILE)
    prep = VietnamesePreprocessor()
    idx = InvertedIndex(preprocessor=prep, index_field="both")
    idx.build_index(corpus)

    print(
        f"Đã nạp bộ dữ liệu Tuần 5 ({DATA_FILE}): {len(corpus)} tài liệu, {len(queries)} truy vấn | "
        f"pyvi={'BẬT' if HAS_PYVI else 'TẮT'} | V={len(idx.vocab)} | avgdl={idx.avgdl:.2f}\n"
    )

    task1 = run_dev_test_splits(idx, queries, seeds=RANDOM_SEEDS)
    task2 = run_error_analysis_and_synonym_expansion(idx, corpus, queries)

    out_data = {
        "dataset": DATA_FILE,
        "has_pyvi": HAS_PYVI,
        "vocab_size": len(idx.vocab),
        "avgdl": round(idx.avgdl, 2),
        "task1_dev_test_splits": task1,
        "task2_error_analysis_and_expansion": task2,
    }
    with open("ket_qua_tuan5.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)
    print("\nĐã lưu toàn bộ kết quả thực nghiệm Tuần 5 ra tệp 'ket_qua_tuan5.json'.")


if __name__ == "__main__":
    main()
