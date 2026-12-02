# -*- coding: utf-8 -*-
"""
Module 6: Mở rộng truy vấn bằng từ điển đồng nghĩa nhỏ (Query Expansion)
Đồ án Cơ sở ngành CNTT - Đề tài : Xây dựng chỉ mục ngược và xếp hạng TF-IDF / BM25
Sinh viên thực hiện: Phan Nguyễn Ngọc Thiện - 66133552
"""

import re
from typing import List, Dict, Tuple, Optional


# Nhóm từ đồng nghĩa 2 chiều (Bidirectional) phổ biến trong miền FAQ Tuyển sinh NTU
DEFAULT_BIDIRECTIONAL_SYNONYMS: List[Tuple[str, ...]] = [
    ("hình thức", "phương thức"),
    ("khối thi", "tổ hợp", "tổ hợp môn"),
    ("cấp 3", "thpt"),
    ("năm ngoái", "năm trước"),
    ("công nghệ phần mềm", "kỹ thuật phần mềm"),
    ("ra trường", "tốt nghiệp"),
]

# Chuẩn hóa từ viết tắt 1 chiều (Abbreviation -> Cụm đầy đủ)
# Chỉ mở rộng từ viết tắt sang dạng đầy đủ để tránh bơm ngược từ viết tắt gây nhiễu (query drift)
DEFAULT_ABBREVIATION_EXPANSIONS: Dict[str, str] = {
    "cntt": "công nghệ thông tin",
    "csdl": "cơ sở dữ liệu",
}


class QueryExpander:
    """
    Bộ mở rộng truy vấn (Query Expander) dựa trên từ điển đồng nghĩa nhỏ miền tuyển sinh.
    Mở rộng trên câu truy vấn gốc trước bước tiền xử lý (preprocessor) để tương thích nhất quán
    với cả hai chế độ có pyvi và không có pyvi.
    """

    def __init__(
        self,
        bidirectional_synonyms: Optional[List[Tuple[str, ...]]] = None,
        abbreviation_expansions: Optional[Dict[str, str]] = None
    ):
        self.bidirectional_synonyms: List[Tuple[str, ...]] = (
            bidirectional_synonyms
            if bidirectional_synonyms is not None
            else list(DEFAULT_BIDIRECTIONAL_SYNONYMS)
        )
        self.abbreviation_expansions: Dict[str, str] = (
            abbreviation_expansions
            if abbreviation_expansions is not None
            else dict(DEFAULT_ABBREVIATION_EXPANSIONS)
        )

    @staticmethod
    def _contains_phrase(lower_text: str, phrase: str) -> bool:
        pattern = r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)"
        return re.search(pattern, lower_text) is not None

    def expand(self, query_text: str) -> Tuple[str, List[str]]:
        """
        Mở rộng câu truy vấn bằng cách nối thêm các từ/cụm đồng nghĩa chưa xuất hiện trong câu hỏi.
        Trả về: (expanded_query_text, list_of_added_phrases).
        """
        if not query_text:
            return "", []

        lower_q = query_text.lower()
        added: List[str] = []

        # 1. Mở rộng đồng nghĩa 2 chiều
        for group in self.bidirectional_synonyms:
            if any(self._contains_phrase(lower_q, phrase) for phrase in group):
                for phrase in group:
                    if not self._contains_phrase(lower_q, phrase) and phrase not in added:
                        added.append(phrase)

        # 2. Mở rộng từ viết tắt 1 chiều sang cụm đầy đủ
        for abbr, full_term in self.abbreviation_expansions.items():
            if self._contains_phrase(lower_q, abbr):
                if not self._contains_phrase(lower_q, full_term) and full_term not in added:
                    added.append(full_term)

        if not added:
            return query_text, []
        return f"{query_text} {' '.join(added)}", added

    def expand_query_list(self, queries: List[Dict]) -> List[Dict]:
        """Tạo bản sao danh sách truy vấn đã áp dụng mở rộng từ đồng nghĩa."""
        expanded_list: List[Dict] = []
        for q in queries:
            new_q = dict(q)
            exp_text, added = self.expand(q["query_text"])
            new_q["original_query_text"] = q["query_text"]
            new_q["query_text"] = exp_text
            new_q["added_synonyms"] = added
            expanded_list.append(new_q)
        return expanded_list
