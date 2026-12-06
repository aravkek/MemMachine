"""Consolidation must not lose features when storing the merged ones fails."""

from unittest.mock import AsyncMock

import numpy as np
import pytest

from memmachine_server.common.filter.filter_parser import parse_filter
from memmachine_server.semantic_memory.semantic_ingestion import IngestionService
from memmachine_server.semantic_memory.semantic_llm import (
    LLMReducedFeature,
    SemanticConsolidateMemoryRes,
)
from memmachine_server.semantic_memory.semantic_model import (
    RawSemanticPrompt,
    Resources,
    SemanticCategory,
)
from memmachine_server.semantic_memory.storage.storage_base import SemanticStorage
from server_tests.memmachine_server.semantic_memory.mock_semantic_memory_objects import (
    MockEmbedder,
    MockResourceRetriever,
)


class _FailingEmbedder(MockEmbedder):
    async def ingest_embed(self, inputs, max_attempts=1):
        raise RuntimeError("embedding provider answered 503")


@pytest.mark.asyncio
async def test_failed_embedding_keeps_original_features(
    semantic_storage: SemanticStorage,
    episode_storage,
    mock_llm_model,
    monkeypatch,
):
    category = SemanticCategory(
        name="Profile",
        prompt=RawSemanticPrompt(
            update_prompt="update-prompt",
            consolidation_prompt="consolidation-prompt",
        ),
    )
    resources = Resources(
        embedder=_FailingEmbedder(),
        language_model=mock_llm_model,
        semantic_categories=[category],
    )
    service = IngestionService(
        IngestionService.Params(
            semantic_storage=semantic_storage,
            history_store=episode_storage,
            resource_retriever=MockResourceRetriever(resources).get_resources,
            consolidated_threshold=2,
        ),
    )

    for i in range(3):
        await semantic_storage.add_feature(
            set_id="user-1",
            category_name=category.name,
            feature=f"f{i}",
            value=f"v{i}",
            tag="food",
            embedding=np.array([1.0, 0.5]),
        )

    filter_str = f"set_id IN ('user-1') AND category_name IN ('{category.name}')"
    memories = [
        f
        async for f in semantic_storage.get_feature_set(
            filter_expr=parse_filter(filter_str),
            load_citations=True,
        )
    ]
    assert len(memories) == 3

    monkeypatch.setattr(
        "memmachine_server.semantic_memory.semantic_ingestion.llm_consolidate_features",
        AsyncMock(
            return_value=SemanticConsolidateMemoryRes(
                consolidated_memories=[
                    LLMReducedFeature(tag="food", feature="merged", value="merged"),
                ],
                keep_memories=[],
            ),
        ),
    )

    with pytest.raises(RuntimeError):
        await service._deduplicate_features(
            set_id="user-1",
            memories=memories,
            semantic_category=category,
            resources=resources,
        )

    remaining = [
        f
        async for f in semantic_storage.get_feature_set(
            filter_expr=parse_filter(filter_str),
        )
    ]
    assert len(remaining) == 3
