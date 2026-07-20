from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.bridge.pydantic import Field
from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient


@dataclass(frozen=True)
class RetrieverMatch:
    """
    Represents a specific metadata criteria extracted from a natural language query.
    
    Attributes:
        field: The metadata payload key to filter against in the vector database.
        value: The explicit target value required for a match.
    """
    field: str
    value: str


class MetadataFirstRetriever(BaseRetriever):
    """
    A hybrid retriever that dynamically routes queries between vector and graph storage backends.
    
    This class enforces strict metadata pre-filtering on a semantic vector search footprint
    before evaluating user intent to execute either a localized semantic lookup or a targeted 
    neighborhood graph traversal using synchronized node identifiers.
    """
    qdrant_client: QdrantClient = Field(exclude=True)
    async_qdrant_client: AsyncQdrantClient | None = Field(default=None, exclude=True)
    graph_store: Neo4jPropertyGraphStore = Field(exclude=True)
    embed_model: object = Field(exclude=True)  
    collection_name: str
    top_k: int = 5
    metadata_catalog: Sequence[dict[str, str]] | None = Field(default=None, exclude=True)

    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        embed_model: object,
        graph_store: Neo4jPropertyGraphStore,
        collection_name: str,
        async_qdrant_client: AsyncQdrantClient | None = None,
        top_k: int = 5,
        metadata_catalog: Sequence[dict[str, str]] | None = None,
    ) -> None:
        """Initializes the retriever with unified database client handles and configurations."""
        # Initialize the base class first without passing unexpected child kwargs
        super().__init__()
        
        # Manually bind our custom clients and settings to the instance
        self.qdrant_client = qdrant_client
        self.async_qdrant_client = async_qdrant_client
        self.graph_store = graph_store
        self.embed_model = embed_model
        self.collection_name = collection_name
        self.top_k = top_k
        self.metadata_catalog = metadata_catalog

    def _build_vector_store(self) -> QdrantVectorStore:
        """Instantiates a vectorized storage interface wrapped around the Qdrant engine client."""
        return QdrantVectorStore(
            client=self.qdrant_client,
            aclient=self.async_qdrant_client,
            collection_name=self.collection_name,
        )

    def _node_id(self, node: object) -> str | None:
        """Extracts the underlying unique internal identification string from a node object."""
        return getattr(node, "node_id", None) or getattr(node, "id_", None)

    def _is_definition_query(self, query_text: str) -> bool:
        """
        Evaluates the natural language prompt to identify semantic definition intent.
        
        Args:
            query_text: The raw text prompt submitted by the user.
            
        Returns:
            A boolean flag indicating if the query is seeking a term definition.
        """
        normalized = query_text.lower()
        definition_keywords = [
            "definition", "define", "meaning", "means", "shall mean", 
            "interpreted as", "referred to as", "stands for"
        ]
        return any(keyword in normalized for keyword in definition_keywords)

    def _extract_matches(self, query_text: str) -> list[RetrieverMatch]:
        """
        Parses text patterns and matches tokens against a ledger to pull key contract markers.
        
        Args:
            query_text: The raw text query string.
            
        Returns:
            A list of validated match objects containing specific payload keys and targets.
        """
        normalized_query = query_text.lower()
        matches: list[RetrieverMatch] = []

        # if any(keyword in normalized_query for keyword in ("merger", "agreement", "transaction")):
        #     matches.append(RetrieverMatch("Document_Type", "Agreement and Plan of Merger"))

        if "maryland" in normalized_query:
            matches.append(RetrieverMatch("Governing_Law", "State of Maryland"))

        date_match = re.search(r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s+\d{4}", normalized_query)
        if date_match:
            matches.append(RetrieverMatch("Execution_Date", date_match.group(0).title()))

        if self.metadata_catalog:
            query_tokens = set(re.findall(r"[a-z0-9]+", normalized_query))
            scored_entries: list[tuple[int, dict[str, str]]] = []
            for entry in self.metadata_catalog:
                score = 0
                for value in entry.values():
                    value_tokens = set(re.findall(r"[a-z0-9]+", value.lower()))
                    score += len(query_tokens & value_tokens)
                if score:
                    scored_entries.append((score, entry))

            if scored_entries:
                scored_entries.sort(key=lambda item: item[0], reverse=True)
                best_entry = scored_entries[0][1]
                for key in ("Document_Type", "Governing_Law", "Execution_Date", "Target_Company", "Acquiring_Company"):
                    if key in best_entry:
                        matches.append(RetrieverMatch(key, best_entry[key]))

        unique_matches: list[RetrieverMatch] = []
        seen_pairs: set[tuple[str, str]] = set()
        for match in matches:
            pair = (match.field, match.value)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            unique_matches.append(match)
        return unique_matches

    def _build_filters(self, query_text: str) -> MetadataFilters | None:
        """Constructs a structured boolean filter schema based on extracted contract landmarks."""
        matches = self._extract_matches(query_text)
        if not matches:
            return None

        return MetadataFilters(
            filters=[
                MetadataFilter(key=match.field, value=match.value, operator=FilterOperator.EQ)
                for match in matches
            ],
            condition=FilterCondition.OR,
        )

    def _build_graph_summary_nodes(self, anchor_ids: list[str], vector_scores: list[float]) -> list[NodeWithScore]:
        """
        Queries Neo4j using an exact array of target identifiers to fetch localized path neighborhoods.
        
        Args:
            anchor_ids: Unique node identifiers acting as starting coordinates in the graph.
            vector_scores: Floating point similarity values used to normalize the resulting nodes.
            
        Returns:
            A list of score-wrapped text nodes representing retrieved graph triplets.
        """
        if not anchor_ids:
            return []

        triplets = self.graph_store.get_triplets(ids=anchor_ids)
        if not triplets:
            return []

        graph_score = 0.5
        if vector_scores:
            graph_score = max(0.1, sum(vector_scores) / len(vector_scores) * 0.85)

        summary_nodes: list[NodeWithScore] = []
        for index, (source, relation, target) in enumerate(triplets):
            source_name = source.label
            target_name = target.label
            summary_text = (
                f"Neo4j neighborhood: {source_name}({relation.source_id}) "
                f"-[{relation.label}]-> {target_name}({relation.target_id})"
            )
            node = TextNode(
                id_=f"neo4j:{relation.source_id}:{relation.label}:{relation.target_id}:{index}",
                text=summary_text,
                extra_info={
                    "source": "neo4j",
                    "anchor_ids": anchor_ids,
                    "source_label": source_name,
                    "relation": relation.label,
                    "target_label": target_name,
                    "source_id": relation.source_id,
                    "target_id": relation.target_id,
                },
            )
            summary_nodes.append(NodeWithScore(node=node, score=graph_score))

        return summary_nodes

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """
        Executes an intent-routed, scoped retrieval strategy over the vector and graph stores.
        
        This method narrows down the document lookup scope by applying strict payload filtering on 
        an expanded vector search window. It then determines user intent: either returning localized
        vector data chunks for definitions, or executing highly targeted neighbor lookups in Neo4j
        anchored by the scoped vector identifiers.
        
        Args:
            query_bundle: The packed query state containing the prompt text and embeddings.
            
        Returns:
            A ranked list of nodes synthesized from the target databases matching the prompt.
        """
        query_text = query_bundle.query_str or ""
        query_embedding = self.embed_model.get_text_embedding(query_text)
        vector_store = self._build_vector_store()
        query_filters = self._build_filters(query_text)

        scope_query = VectorStoreQuery(
            query_embedding=query_embedding,
            similarity_top_k=40, 
            filters=query_filters,
            query_str=query_text,
        )
        scope_result = vector_store.query(scope_query)
        
        if not scope_result.nodes:
            return []

        vector_nodes: list[NodeWithScore] = []
        similarities = scope_result.similarities or []
        anchor_ids: list[str] = []
        
        for index, node in enumerate(scope_result.nodes):
            score = similarities[index] if index < len(similarities) else None
            vector_nodes.append(NodeWithScore(node=node, score=score))
            node_id = self._node_id(node)
            if node_id:
                anchor_ids.append(node_id)

        if self._is_definition_query(query_text):
            print(f"🎯 Definition intent detected. Routing exclusively to Qdrant vector context.")
            vector_nodes = vector_nodes[:self.top_k]
            vector_nodes.sort(key=lambda item: item.score or 0.0, reverse=True)
            return vector_nodes
        else:
            print(f"🕸️ Multi-hop intent detected. Harnessing scoped anchors for Neo4j traversal.")
            graph_nodes = self._build_graph_summary_nodes(anchor_ids, [s for s in similarities if s is not None])
            
            vector_nodes = vector_nodes[:self.top_k]
            
            merged_results = vector_nodes + graph_nodes
            merged_results.sort(key=lambda item: item.score or 0.0, reverse=True)
            return merged_results