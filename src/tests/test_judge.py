import json
import os
import pytest
from unittest.mock import MagicMock, patch
from llama_index.core.schema import NodeWithScore, TextNode
from langgraph.checkpoint.memory import MemorySaver

from src.eval.judge import EvaluationResult, LLMJudge
from src.agent.graph import build_agent_graph

@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    sample_node = TextNode(
        text="Section 8.3 Termination Fees. Beta LLC is obligated to pay $66,000,000 to Acme Corp upon regulatory failure.",
        metadata={"Section": "ARTICLE VIII - TERMINATION"}
    )
    retriever.retrieve.return_value = [NodeWithScore(node=sample_node, score=0.95)]
    return retriever

def test_evaluation_result_serialization():
    """Validates EvaluationResult data conversion and schema."""
    res = EvaluationResult(
        faithfulness_score=1.0,
        faithfulness_reasoning="Directly supported by Section 8.3.",
        relevance_score=0.95,
        relevance_reasoning="Directly answers the user question.",
        hallucination_detected=False,
        hallucination_details="None",
        overall_verdict="PASS"
    )
    d = res.to_dict()
    assert d["faithfulness_score"] == 1.0
    assert d["overall_verdict"] == "PASS"
    assert d["hallucination_detected"] is False

def test_judge_evaluate_faithful_answer():
    """Validates that a faithful answer receives a PASS verdict and high scores."""
    mock_llm = MagicMock()
    judge = LLMJudge(api_key="test_key", model_name="gemini-2.5-flash", log_file="logs/test_eval.jsonl", llm=mock_llm)
    
    mock_json_response = json.dumps({
        "faithfulness_score": 1.0,
        "faithfulness_reasoning": "Every claim is found in Section 8.3.",
        "relevance_score": 1.0,
        "relevance_reasoning": "Explicitly states the required fee.",
        "hallucination_detected": False,
        "hallucination_details": "None",
        "overall_verdict": "PASS"
    })
    mock_llm.complete.return_value = MagicMock(text=mock_json_response)
    
    res = judge.evaluate_answer(
        query="What is the termination fee?",
        retrieved_context="Beta LLC is obligated to pay $66,000,000 to Acme Corp.",
        generated_answer="The termination fee is $66,000,000 payable by Beta LLC to Acme Corp."
    )
    assert res.overall_verdict == "PASS"
    assert res.faithfulness_score == 1.0
    assert res.hallucination_detected is False

def test_judge_evaluate_hallucinated_answer():
    """Validates that an answer with unsupported assertions is flagged as FAIL with hallucination detected."""
    mock_llm = MagicMock()
    judge = LLMJudge(api_key="test_key", model_name="gemini-2.5-flash", log_file="logs/test_eval.jsonl", llm=mock_llm)
    
    mock_json_response = json.dumps({
        "faithfulness_score": 0.2,
        "faithfulness_reasoning": "Claims $500M fee which does not exist in context.",
        "relevance_score": 0.8,
        "relevance_reasoning": "Answers question with fabricated figures.",
        "hallucination_detected": True,
        "hallucination_details": "Fabricated fee of $500,000,000.",
        "overall_verdict": "FAIL"
    })
    mock_llm.complete.return_value = MagicMock(text=mock_json_response)
    
    res = judge.evaluate_answer(
        query="What is the termination fee?",
        retrieved_context="Beta LLC is obligated to pay $66,000,000 to Acme Corp.",
        generated_answer="The termination fee is $500,000,000 payable by Delta Corp."
    )
    assert res.overall_verdict == "FAIL"
    assert res.faithfulness_score == 0.2
    assert res.hallucination_detected is True

def test_judge_log_trace_appends_jsonl(tmp_path):
    """Validates that log_trace writes valid append-only JSON lines to disk."""
    log_file = tmp_path / "eval_traces.jsonl"
    mock_llm = MagicMock()
    judge = LLMJudge(api_key="test_key", model_name="gemini-2.5-flash", log_file=str(log_file), llm=mock_llm)
    
    res = EvaluationResult(
        faithfulness_score=0.9,
        faithfulness_reasoning="Accurate.",
        relevance_score=0.95,
        relevance_reasoning="Very relevant.",
        hallucination_detected=False,
        hallucination_details="None",
        overall_verdict="PASS"
    )
    
    judge.log_trace(
        query="Test legal query",
        retrieved_context="Test context block",
        generated_answer="Test generated legal response",
        eval_result=res,
        thread_id="test-session-123"
    )
    
    assert os.path.exists(log_file)
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["thread_id"] == "test-session-123"
        assert data["query"] == "Test legal query"
        assert data["metrics"]["overall_verdict"] == "PASS"

def test_end_to_end_graph_with_judge_audit(mock_retriever, tmp_path):
    """Validates the end-to-end LangGraph flow running from verify -> retrieve -> evaluate -> generate -> evaluate_answer -> END."""
    log_file = tmp_path / "eval_audit.jsonl"
    mock_judge_llm = MagicMock()
    judge = LLMJudge(api_key="test_key", model_name="gemini-2.5-flash", log_file=str(log_file), llm=mock_judge_llm)
    checkpointer = MemorySaver()
    app = build_agent_graph(mock_retriever, checkpointer=checkpointer, judge=judge)
    
    mock_judge_response = json.dumps({
        "faithfulness_score": 1.0,
        "faithfulness_reasoning": "Direct quote from Section 8.3.",
        "relevance_score": 1.0,
        "relevance_reasoning": "Accurate response.",
        "hallucination_detected": False,
        "hallucination_details": "None",
        "overall_verdict": "PASS"
    })
    mock_judge_llm.complete.return_value = MagicMock(text=mock_judge_response)

    with patch("src.agent.graph.Settings") as mock_settings:
        mock_settings.llm.complete.side_effect = [
            MagicMock(text="SAFE"),  # verify
            MagicMock(text="DECISION: YES"),  # evaluate context
            MagicMock(text="The termination fee is $66,000,000.")  # generate answer
        ]

        state = {
            "query": "What is the termination fee in Article VIII?",
            "is_safe": True,
            "retrieved_context": "",
            "context_sufficient": False,
            "evaluation_reasoning": "",
            "final_response": "",
            "messages": [{"role": "user", "content": "What is the termination fee in Article VIII?"}],
            "eval_result": None
        }

        final_state = app.invoke(state, config={"configurable": {"thread_id": "audit-test-thread"}})
        
        assert final_state["final_response"] == "The termination fee is $66,000,000."
        assert final_state["eval_result"] is not None
        assert final_state["eval_result"]["overall_verdict"] == "PASS"
        assert final_state["eval_result"]["faithfulness_score"] == 1.0
        assert os.path.exists(log_file)
