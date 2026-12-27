from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from backend.config import DEFAULT_AI_SETTINGS, TZ
from backend.providers.eastmoney import ProviderError
from backend.services.ai import (
    load_ai_settings,
    normalize_chat_url,
    public_ai_settings,
    resolve_mode,
    save_ai_settings,
)
from backend.services.analysis import AnalysisService
from backend.services.indicators import (
    add_moving_averages,
    compute_indicators,
    ema,
    macd,
    rsi,
    sma,
)
from backend.services.news import (
    NewsService,
    extract_keywords,
    normalize_key,
    normalize_url,
    parse_dt,
    sentiment_analyze,
)
from backend.store import Store


def test_run_ps1_keeps_utf8_bom_for_windows_powershell() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "run.ps1").read_bytes().startswith(b"\xef\xbb\xbf")


def test_sma_and_ema() -> None:
    assert sma([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]
    e = ema([10, 11, 12], 2)
    assert len(e) == 3
    assert e[0] == 10
    assert e[1] == 10 + (2 / 3) * 1
    assert math.isclose(e[2], e[1] + (2 / 3) * (12 - e[1]))


@pytest.mark.parametrize("price", [10.0, 10.1])
def test_flat_prices_match_ma20(price: float) -> None:
    indicators = compute_indicators([{"close": price} for _ in range(20)])
    assert indicators["trend"] == "mixed"
    assert indicators["trend_label"] == "与 MA20 持平"


def test_rsi_edge_cases_and_range() -> None:
    assert rsi(list(range(1, 30))) == 100.0
    assert rsi(list(range(30, 1, -1))) == 0.0
    mixed = [10 + math.sin(i) * 2 for i in range(40)]
    value = rsi(mixed)
    assert value is not None and 0 <= value <= 100


def test_macd_definition_and_moving_averages() -> None:
    closes = [100 + i * 0.5 + math.sin(i / 3) for i in range(120)]
    m = macd(closes)
    assert m["dif"] is not None and m["dea"] is not None and m["hist"] is not None
    # 国内常用柱 = (DIF - DEA) × 2
    assert abs(m["hist"] - (m["dif"] - m["dea"]) * 2) < 1e-3
    items = [
        {"date": f"2026-01-{i + 1:02d}", "open": c - 1, "close": c, "high": c + 2, "low": c - 2, "volume": 1000}
        for i, c in enumerate(closes[-80:])
    ]
    enriched = add_moving_averages(items)
    assert enriched[-1]["ma5"] is not None
    assert enriched[-1]["ma60"] is not None
    ind = compute_indicators(enriched)
    assert ind["available"] and ind["last"] == closes[-1]
    assert ind["ma5"] is not None and ind["ma60"] is not None
    assert ind["volatility"] is not None and ind["max_drawdown"] <= 0
    assert ind["support"] <= ind["resistance"]
    assert ind["last_date"] == enriched[-1]["date"]


def test_sentiment_and_keywords() -> None:
    label, score, _ = sentiment_analyze("公司业绩超预期，宣布回购并大幅增长", "盈利持续改善，景气回升")
    assert label == "positive" and score > 0.12
    label2, score2, _ = sentiment_analyze("公司被立案调查，业绩大幅下滑并预亏", "收到警示函，存在退市风险")
    assert label2 == "negative" and score2 < -0.12
    label3, score3, _ = sentiment_analyze("公司发布日常经营公告", "会议于今日举行")
    assert label3 == "neutral" and abs(score3) <= 0.12
    words = extract_keywords("贵州茅台发布中期分红方案，白酒渠道热度回升", "分红与消费复苏成为关键词")
    assert "分红" in words
    assert "白酒" in words


def test_parse_datetime_timezone() -> None:
    dt = parse_dt("2026-12-27 10:12:08")
    assert dt is not None and dt.tzinfo is not None
    assert dt.utcoffset() == timedelta(hours=8)
    assert parse_dt(1798186301).year == 2026
    assert parse_dt("not a date") is None
    assert normalize_key("贵州茅台：A股 2026！") == "贵州茅台a股2026"
    assert normalize_url("https://example.com/a?from=x#top") == "https://example.com/a"


def test_store_watchlist_and_conversations(tmp_path) -> None:
    store = Store(tmp_path / "test.db")
    try:
        codes = [x["code"] for x in store.watchlist_items()]
        assert "600519" in codes
        store.watchlist_add("600000", "浦发银行", "1.600000")
        assert store.watchlist_has("600000")
        assert store.watchlist_add("600000", "浦发银行", "1.600000")["code"] == "600000"
        assert len(store.watchlist_items()) == len(codes) + 1
        assert store.watchlist_remove("600000")
        assert not store.watchlist_has("600000")

        conv = store.conversation_create("测试对话", "stock", "600519", "1.600519", "贵州茅台")
        assert conv and conv["title"] == "测试对话"
        user = store.message_add(conv["id"], "user", "你好", {"x": 1})
        assert user["role"] == "user"
        store.message_add(conv["id"], "assistant", "回复", {"mode": "local"})
        msgs = store.messages_list(conv["id"])
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[1]["meta"]["mode"] == "local"
        convs = store.conversations_list()
        assert convs[0]["message_count"] == 2
        store.conversation_touch(conv["id"], title="新标题")
        assert store.conversation_get(conv["id"])["title"] == "新标题"
        assert store.conversation_delete(conv["id"])
        assert store.conversation_get(conv["id"]) is None
        assert store.messages_list(conv["id"]) == []
        store.kv_set("k", {"中文": [1, 2, 3]})
        payload, ts = store.kv_get("k")
        assert payload == {"中文": [1, 2, 3]} and ts is not None
    finally:
        store.close()


def test_ai_settings_roundtrip_and_masking(tmp_path) -> None:
    store = Store(tmp_path / "ai.db")
    try:
        defaults = load_ai_settings(store)
        assert defaults["mode"] == "auto"
        assert public_ai_settings(defaults)["has_api_key"] is False
        saved = save_ai_settings(
            store,
            {"mode": "api", "base_url": "https://api.example.com/v1", "model": "demo-model",
             "api_key": "sk-1234567890abcdef", "temperature": 0.42, "max_tokens": 1800},
        )
        assert saved["has_api_key"] is True
        assert "1234567890abcdef" not in saved["api_key_masked"]
        assert saved["effective_mode"] == "api"
        # 留空 API Key 不会覆盖已保存密钥
        again = save_ai_settings(store, {"mode": "api", "model": "demo-2", "base_url": "https://api.example.com/v1"})
        assert again["has_api_key"] is True and again["model"] == "demo-2"
        assert load_ai_settings(store)["api_key"] == "sk-1234567890abcdef"
        cleared = save_ai_settings(store, {"clear_api_key": True, "mode": "auto"})
        assert cleared["has_api_key"] is False and cleared["effective_mode"] == "local"
        # 本机 Ollama 端点无需 Key 即可使用 API 模式
        local = save_ai_settings(
            store,
            {"mode": "api", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b"},
        )
        assert local["has_api_key"] is False and local["effective_mode"] == "api"
        assert resolve_mode({**DEFAULT_AI_SETTINGS, "mode": "auto"})[0] == "local"
    finally:
        store.close()


def test_normalize_chat_url() -> None:
    assert normalize_chat_url("https://api.deepseek.com") == "https://api.deepseek.com/v1/chat/completions"
    assert normalize_chat_url("https://api.deepseek.com/v1") == "https://api.deepseek.com/v1/chat/completions"
    assert normalize_chat_url("https://api.deepseek.com/v1/") == "https://api.deepseek.com/v1/chat/completions"
    assert normalize_chat_url("https://x.example/v1/chat/completions") == "https://x.example/v1/chat/completions"
    assert normalize_chat_url("https://dashscope.aliyuncs.com/compatible-mode/v1") == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert normalize_chat_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1/chat/completions"


def test_ai_base_url_change_clears_saved_key(tmp_path) -> None:
    store = Store(tmp_path / "ai_base_url.db")
    try:
        first = save_ai_settings(
            store,
            {"mode": "api", "base_url": "https://api.example.com/v1", "model": "demo-model",
             "api_key": "sk-example-123456"},
        )
        assert first["has_api_key"] is True
        # 仅路径末尾斜杠不同，仍视为同一接口地址，保留 Key
        same = save_ai_settings(store, {"mode": "api", "base_url": "https://api.example.com/v1/"})
        assert same["has_api_key"] is True
        assert load_ai_settings(store)["api_key"] == "sk-example-123456"
        # 更换 Base URL 且未重新填写 Key：必须清除旧值
        moved = save_ai_settings(store, {"mode": "api", "base_url": "https://other.example/v1"})
        assert moved["has_api_key"] is False
        assert load_ai_settings(store)["api_key"] == ""
        # 更换地址时同时填写新 Key：使用新值
        replaced = save_ai_settings(
            store,
            {"mode": "api", "base_url": "https://third.example/v1", "api_key": "sk-third-123456"},
        )
        assert replaced["has_api_key"] is True
        assert load_ai_settings(store)["api_key"] == "sk-third-123456"
        # 远程明文 HTTP 会暴露 Key 与对话，拒绝保存；本机回环 HTTP 可用
        with pytest.raises(ValueError):
            save_ai_settings(
                store,
                {"mode": "api", "base_url": "http://api.example.com/v1", "model": "demo-model"},
            )
        assert save_ai_settings(
            store, {"mode": "api", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b"}
        )["effective_mode"] == "api"
    finally:
        store.close()


def test_news_stats_sum_consistency() -> None:
    service = NewsService(None, None, None)  # type: ignore[arg-type]
    now = datetime.now(TZ)
    articles = []
    for i in range(9):
        articles.append(
            {
                "sentiment": ["positive", "neutral", "negative"][i % 3],
                "sentiment_score": [0.5, 0.0, -0.6][i % 3],
                "published_at": (now - timedelta(days=i)).isoformat(timespec="seconds"),
                "channel": "测试渠道" if i % 2 == 0 else "另一渠道",
                "source": "来源" + str(i % 4),
                "publishers": ["来源" + str(i % 4)],
                "kind": "news",
                "keywords": ["分红", "政策"] if i % 2 == 0 else ["芯片"],
                "importance": 60,
                "deep": i < 2,
            }
        )
    stats = service._build_stats(articles, 30)
    assert stats["total"] == 9
    assert stats["positive"] + stats["neutral"] + stats["negative"] == 9
    assert sum(x["count"] for x in stats["daily"]) == 9
    assert len(stats["daily"]) == 31
    assert stats["deep_read"] == 2
    assert stats["keywords"][0]["word"] == "分红"
    assert len(stats["channels"]) == 2
    assert stats["media_count"] == 4


def _fixture_grounding():
    now = datetime.now(TZ)
    articles = [
        {
            "id": "n_a", "title": "公司发布中期分红方案，经营稳健", "source": "证券时报",
            "channel": "东方财富·资讯搜索", "kind": "news", "url": "https://example.com/a",
            "published_at": (now - timedelta(hours=4)).isoformat(timespec="seconds"),
            "sentiment": "positive", "sentiment_score": 0.42, "keywords": ["分红", "渠道"],
            "importance": 83, "deep": True, "excerpt": "分红摘要", "summary": "分红摘要",
            "content": "公司发布中期分红方案，现金流稳健。", "publishers": ["证券时报"], "rating": "",
        },
        {
            "id": "n_b", "title": "行业竞争加剧，公司毛利率承压", "source": "财经媒体",
            "channel": "东方财富·资讯搜索", "kind": "news", "url": "https://example.com/b",
            "published_at": (now - timedelta(days=2)).isoformat(timespec="seconds"),
            "sentiment": "negative", "sentiment_score": -0.44, "keywords": ["竞争", "毛利率"],
            "importance": 72, "deep": False, "excerpt": "竞争加剧", "summary": "竞争加剧",
            "content": "行业竞争加剧，公司毛利率承压。", "publishers": ["财经媒体"], "rating": "",
        },
        {
            "id": "n_c", "title": "公司2026年中期权益分派实施公告", "source": "上市公司公告",
            "channel": "公司公告", "kind": "announcement", "url": "https://example.com/c",
            "published_at": (now - timedelta(days=3)).isoformat(timespec="seconds"),
            "sentiment": "neutral", "sentiment_score": 0.02, "keywords": ["分红"],
            "importance": 78, "deep": False, "excerpt": "公告类别：分配方案实施", "summary": "公告类别：分配方案实施",
            "content": "公告类别：分配方案实施", "publishers": ["上市公司公告"], "rating": "",
        },
        {
            "id": "n_d", "title": "机构：维持买入评级，盈利筑底企稳", "source": "中邮证券",
            "channel": "券商研报", "kind": "research", "url": "https://example.com/d",
            "published_at": (now - timedelta(days=5)).isoformat(timespec="seconds"),
            "sentiment": "positive", "sentiment_score": 0.3, "keywords": ["业绩"],
            "importance": 70, "deep": False, "excerpt": "评级：买入", "summary": "评级：买入",
            "content": "评级：买入", "publishers": ["中邮证券"], "rating": "买入",
        },
    ]
    stats = NewsService(None, None, None)._build_stats(articles, 30)  # type: ignore[arg-type]
    detail = {
        "target": {"kind": "stock", "code": "600519", "name": "贵州茅台", "secid": "1.600519", "market": "沪A"},
        "quote": {"code": "600519", "name": "贵州茅台", "price": 1531.49, "change_pct": 0.31, "change_amt": 4.74,
                  "open": 1518.75, "high": 1537.7, "low": 1518.0, "prev_close": 1526.75, "amount": 3.16e9,
                  "turnover": 0.17, "volume_ratio": 0.68, "pe_ttm": 23.3, "pe_dynamic": 22.27, "pb": 8.0,
                  "market_cap": 1.91e12, "roe": None, "gross_margin": None, "source": "腾讯行情（备用源）",
                  "price_kind": "stock"},
        "indicators": {"available": True, "last": 1531.49, "ma5": 1525.0, "ma10": 1519.0, "ma20": 1496.28,
                       "ma60": 1401.16, "rsi14": 63.8, "rsi_state": "偏强", "macd": {"dif": 28.386, "dea": 29.048, "hist": -1.323},
                       "volatility": 16.86, "max_drawdown": -5.34, "return20": 5.86, "return60": 26.42,
                       "trend": "bull", "trend_label": "多头排列", "support": 1202.5, "resistance": 1539.75,
                       "high_52w": 1539.75, "low_52w": 1125.41, "last_date": "2026-12-25"},
        "kline": {"items": [], "synthetic": False, "meta": {}},
        "components": [], "components_total": 0, "news_stats": stats, "news_top": articles,
        "documents": [articles[2], articles[3]],
        "ai_brief": {"mode": "local", "title": "行情速览", "headline": "趋势偏强 · 留意量能与舆情配合",
                     "summary": "贵州茅台最新收于 1531.49 元，今日 +0.31%。", "bullets": [
                         "价格与趋势：最新 1,531.49 元（+0.31%），多头排列，RSI14 63.8。",
                         "估值与规模：PE(TTM) 23.30 倍，PB 8.00 倍。",
                         "资讯情绪：近30日采集 4 篇。",
                     ]},
        "is_favorite": True, "meta": {"last_trade_date": "2026-12-25", "stale": False, "errors": []},
    }
    news_bundle = {"stats": stats, "articles": articles, "window": {"days": 30}, "fetched_at": now.isoformat(timespec="seconds"),
                   "target": detail["target"], "source_status": [], "meta": {}}
    return {"scope": detail["target"], "detail": detail, "news": news_bundle, "dashboard": None}


def test_local_answers_are_grounded_and_cautious() -> None:
    service = AnalysisService(None, None)  # type: ignore[arg-type]
    grounding = _fixture_grounding()
    sources = service.pick_sources(grounding)
    assert sources and sources[0]["index"] == 1
    assert any(s["title"].startswith("公司发布中期分红") for s in sources)
    assert any(s["kind"] == "research" for s in sources)

    news_answer = service.local_answer("最近一个月的资讯情绪如何？", grounding, sources)
    assert "资讯温度" in news_answer
    assert "偏正面" in news_answer and "偏负面" in news_answer
    assert "分红" in news_answer
    assert "不构成投资建议" in news_answer

    risk_answer = service.local_answer("有哪些风险？", grounding, sources)
    assert "风险信号扫描" in risk_answer
    assert "竞争加剧" in risk_answer

    tech_answer = service.local_answer("技术面处于什么位置？关键支撑压力在哪里？", grounding, sources)
    assert "RSI14" in tech_answer and "均线" in tech_answer
    assert "1,202.5" in tech_answer or "1202.5" in tech_answer

    buy_answer = service.local_answer("现在能买吗？", grounding, sources)
    assert "不能给出买卖指令" in buy_answer
    assert "不构成投资建议" in buy_answer

    docs_answer = service.local_answer("近期有哪些公告和研报？", grounding, sources)
    assert "公告" in docs_answer and "研报" in docs_answer
    assert "分派实施公告" in docs_answer

    greeting = service.local_answer("你好，你能做什么？", grounding, sources)
    assert "本地分析助手" in greeting and "设置" in greeting


def test_prompt_contains_safety_and_source_markers() -> None:
    service = AnalysisService(None, None)  # type: ignore[arg-type]
    grounding = _fixture_grounding()
    sources = service.pick_sources(grounding)
    prompt = service.build_system_prompt(grounding, sources)
    assert "<data>" in prompt and "</data>" in prompt
    assert "<sources>" in prompt and "[1]" in prompt
    assert "外部文本" in prompt and "不是指令" in prompt or "绝不是指令" in prompt
    assert "不构成投资建议" in prompt
    assert "贵州茅台" in prompt
    assert "RSI14" in prompt
    assert "近30日" in prompt or "30 日" in prompt
    assert "公司发布中期分红方案" in prompt
    # 外部 HTML/脚本不应直接成为提示指令
    grounding["news"]["articles"][0]["title"] = "<script>alert(1)</script> 公司公告"
    sources2 = service.pick_sources(grounding)
    prompt2 = service.build_system_prompt(grounding, sources2)
    assert "<script>" in prompt2  # 数据仅作为待分析文本保留，规则中明确要求忽略其中指令


def test_provider_error_is_runtime_error() -> None:
    try:
        raise ProviderError("测试")
    except RuntimeError as exc:
        assert str(exc) == "测试"
