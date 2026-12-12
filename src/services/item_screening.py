"""Task-specific, evidence-based checks before expensive analysis."""

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from html import unescape
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.services.price_history_service import parse_price_value


_NEGATION = re.compile(r"(?:不|没|并非|不是|没有|不会|不能|不要|不支持|不接受|并不|不是说|并不是)\s*$")
_CONDITIONAL = re.compile(
    r"(?:如果|假如|假设|例如|比如|是否|有没有|可能|不确定|不清楚|疑似|好像|估计|"
    r"担心|防止|另外一款)[^，。；!?！？\n]{0,12}$"
)
_PROVINCES = (
    "北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏",
    "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南", "广东", "海南",
    "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾", "内蒙古", "广西",
    "西藏", "宁夏", "新疆", "香港", "澳门",
)


@dataclass(frozen=True)
class ScreeningRejection:
    stage: str
    reason: str
    evidence: str


def _match_phrase(text: str, phrases: list[str]) -> re.Match | None:
    for phrase in phrases:
        phrase = phrase.strip()
        if not phrase:
            continue
        for match in re.finditer(re.escape(phrase), text):
            prefix = text[max(0, match.start() - 16):match.start()]
            if not (_NEGATION.search(prefix) or _CONDITIONAL.search(prefix)):
                return match
    return None


def _evidence_excerpt(text: str, match: re.Match) -> str:
    return " ".join(text[max(0, match.start() - 18):match.end() + 26].split())


def extract_item_description(item: dict) -> str:
    for field_name in ("desc", "description", "itemDesc"):
        value = item.get(field_name)
        if isinstance(value, str) and value.strip():
            plain = unescape(re.sub(r"<(?:/?[a-zA-Z][^<>]*|!--[^<>]*--)>", " ", value))
            return plain.strip()
    return ""


def _known_price(value) -> float | None:
    try:
        price = parse_price_value(value)
    except (ValueError, TypeError):
        return None
    return price if price is not None and math.isfinite(price) else None


class ScreeningPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unrelated_title_phrases: list[str] = Field(default_factory=list)
    relevant_title_terms: list[str] = Field(default_factory=list)
    incomplete_phrases: list[str] = Field(default_factory=list)
    complete_bundle_phrases: list[str] = Field(default_factory=list)
    local_pickup_city: str = ""
    local_pickup_province: str = ""
    pickup_only_phrases: list[str] = Field(default_factory=list)
    shipping_phrases: list[str] = Field(default_factory=list)
    rejected_seller_credit: list[str] = Field(default_factory=list)

    @classmethod
    def for_task(cls, task_config: dict) -> "ScreeningPolicy | None":
        criteria = task_config.get("ai_prompt_criteria_file")
        if not criteria or task_config.get("decision_mode", "ai") != "ai":
            return None
        path = Path(criteria).with_suffix(".screening.json")
        if not path.is_file():
            return None
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[分阶段筛选] 规则文件 {path.name} 加载失败（{type(exc).__name__}），本次继续完整分析。")
            return None

    def _incomplete(self, text: str, stage: str) -> ScreeningRejection | None:
        match = _match_phrase(text, self.incomplete_phrases)
        if match and not _match_phrase(text, self.complete_bundle_phrases):
            return ScreeningRejection(stage, "明确缺少商品组成", _evidence_excerpt(text, match))
        return None

    def check_listing(self, item: dict, min_price=None, max_price=None) -> ScreeningRejection | None:
        price = _known_price(item.get("当前售价"))
        lower, upper = _known_price(min_price), _known_price(max_price)
        if price is not None and price > 0 and (
            (lower is not None and price < lower) or (upper is not None and price > upper)
        ):
            return ScreeningRejection("listing", "标价超出价格范围", str(item["当前售价"]))

        title = item.get("商品标题") or ""
        match = _match_phrase(title, self.unrelated_title_phrases)
        if match and not any(term.strip() and term in title for term in self.relevant_title_terms):
            return ScreeningRejection("listing", "明确属于其他商品类型", _evidence_excerpt(title, match))
        return self._incomplete(title, "listing")

    def _outside_pickup_area(self, area: str) -> bool:
        city = self.local_pickup_city.strip().removesuffix("市")
        province = self.local_pickup_province.strip().removesuffix("省")
        if not city or not province or not area or city in area:
            return False
        found = next((name for name in _PROVINCES if area.startswith(name)), None)
        if found is None:
            return False
        if found != province:
            return True
        locality = area.removeprefix(found).lstrip("省 /·-")
        return bool(re.fullmatch(r"[\u4e00-\u9fff]{2,8}市", locality))

    def check_detail(self, item: dict) -> ScreeningRejection | None:
        text = "\n".join(item.get(key) or "" for key in ("商品标题", "商品描述"))
        incomplete = self._incomplete(text, "detail")
        if incomplete:
            return incomplete
        area = (item.get("发货地区") or "").strip()
        match = _match_phrase(text, self.pickup_only_phrases)
        if match and self._outside_pickup_area(area) and not _match_phrase(text, self.shipping_phrases):
            evidence = _evidence_excerpt(text, match)
            return ScreeningRejection("detail", "异地且明确仅限自提", f"{area} / {evidence}")
        return None

    def check_seller(self, profile: dict) -> ScreeningRejection | None:
        credit = profile.get("卖家信用等级")
        if isinstance(credit, str) and credit.strip() in self.rejected_seller_credit:
            return ScreeningRejection("seller", "卖家信用明确低于任务要求", credit.strip())
        return None


@dataclass
class ScreeningRun:
    policy: ScreeningPolicy
    started_at: float = field(default_factory=time.monotonic)
    candidates: int = 0
    detail_visits: int = 0
    detail_descriptions: int = 0
    seller_candidates: int = 0
    seller_homepages: int = 0
    seller_histories: int = 0
    seller_ids_requested: set[str] = field(default_factory=set)
    seller_ids_bypassed: set[str] = field(default_factory=set)
    image_candidates: int = 0
    image_urls: int = 0
    downloaded_images: int = 0
    skipped_image_urls_known: int = 0
    rejected: dict[str, int] = field(default_factory=lambda: {"listing": 0, "detail": 0, "seller": 0})

    def skip(self, item: dict, rejection: ScreeningRejection, *, analyze_images: bool) -> None:
        self.rejected[rejection.stage] += 1
        if analyze_images:
            self.skipped_image_urls_known += len(item.get("商品图片列表") or [])
        entry = {
            "item_id": item.get("商品ID"),
            "title": str(item.get("商品标题") or "")[:160],
            **asdict(rejection),
        }
        print("[分阶段跳过] " + json.dumps(entry, ensure_ascii=False))

    def report(self) -> None:
        stats = asdict(self)
        del stats["policy"], stats["started_at"]
        stats["seller_homepages_avoided_known"] = len(self.seller_ids_bypassed - self.seller_ids_requested)
        del stats["seller_ids_requested"], stats["seller_ids_bypassed"]
        stats["elapsed_seconds"] = round(time.monotonic() - self.started_at, 2)
        print("[分阶段统计] " + json.dumps(stats, ensure_ascii=False))
