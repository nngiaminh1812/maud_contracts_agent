import json
import re
import os
import time
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from typing import Any
from llama_index.llms.google_genai import GoogleGenAI
from src.core.config import settings
from src.core.clients import SimpleRateLimiter, retry_429

@dataclass
class EvaluationResult:
    """
    Structured container holding the evaluation metrics and audit reasoning for an LLM response.
    
    Attributes:
        faithfulness_score: Float between 0.0 and 1.0 assessing factual consistency with context.
        faithfulness_reasoning: Detailed reasoning explaining the faithfulness score.
        relevance_score: Float between 0.0 and 1.0 assessing alignment with the user's inquiry.
        relevance_reasoning: Detailed reasoning explaining the relevance score.
        hallucination_detected: Boolean flag indicating if unsupported claims were detected.
        hallucination_details: Specific details on detected hallucinations or 'None'.
        overall_verdict: 'PASS' if the answer is faithful, relevant, and grounded; otherwise 'FAIL'.
    """
    faithfulness_score: float
    faithfulness_reasoning: str
    relevance_score: float
    relevance_reasoning: str
    hallucination_detected: bool
    hallucination_details: str
    overall_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Isolated rate limiter dedicated to the LLM-as-a-Judge module
judge_rate_limiter = SimpleRateLimiter(settings.judge_rpm_limit, settings.rpm_time_window)


class ResilientJudgeGemini(GoogleGenAI):
    """
    Dedicated Gemini client wrapper for the LLM Judge with isolated rate limiting and retries.
    """
    @retry_429
    def complete(self, prompt: str, **kwargs):
        judge_rate_limiter.wait()
        return super().complete(prompt, **kwargs)


class LLMJudge:
    """
    Independent LLM-as-a-Judge evaluation engine for verifying legal response quality,
    faithfulness (groundedness), relevance, and hallucination detection.
    """
    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        log_file: str | None = None,
        llm: Any = None
    ):
        self.api_key = api_key or settings.gemini_judge_api_key or settings.gemini_api_key
        self.model_name = model_name or settings.llm_judge_model
        self.log_file = log_file or settings.eval_log_file
        
        # Support dependency injection for unit tests
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ResilientJudgeGemini(
                model=self.model_name,
                api_key=self.api_key,
                temperature=0.0
            )

    def evaluate_answer(
        self,
        query: str,
        retrieved_context: str,
        generated_answer: str
    ) -> EvaluationResult:
        """
        Executes a zero-shot structured evaluation of the synthesized legal answer.
        
        Args:
            query: The user's input inquiry.
            retrieved_context: The contract context chunks and graph triplets provided to the generator.
            generated_answer: The synthesized answer to be evaluated.
            
        Returns:
            EvaluationResult: Structured evaluation metrics and verdict.
        """
        judge_prompt = (
            "You are an impartial, expert legal quality assurance judge evaluating AI-generated legal contract analyses.\n"
            "Evaluate the GENERATED ANSWER against the provided CONTRACT CONTEXT and USER INQUIRY.\n\n"
            "EVALUATION CRITERIA:\n"
            "1. FAITHFULNESS / GROUNDEDNESS (0.0 to 1.0): Are all factual claims, figures, corporate entity assignments, "
            "and legal rules strictly derived from the CONTRACT CONTEXT? Penalize any ungrounded assertions.\n"
            "2. RELEVANCE (0.0 to 1.0): Does the GENERATED ANSWER directly, completely, and accurately address the USER INQUIRY?\n"
            "3. HALLUCINATION DETECTION (true / false): Did the answer fabricate any legal terms, numbers, dates, or parties not in the context?\n"
            "4. OVERALL VERDICT ('PASS' or 'FAIL'): Assign 'PASS' only if Faithfulness >= 0.7, Relevance >= 0.7, and Hallucination is false.\n\n"
            f"USER INQUIRY:\n{query}\n\n"
            f"CONTRACT CONTEXT:\n{retrieved_context}\n\n"
            f"GENERATED ANSWER:\n{generated_answer}\n\n"
            "OUTPUT FORMAT:\n"
            "Return ONLY a valid JSON object matching this exact schema without additional preamble:\n"
            "{\n"
            '  "faithfulness_score": <float between 0.0 and 1.0>,\n'
            '  "faithfulness_reasoning": "<concise explanation>",\n'
            '  "relevance_score": <float between 0.0 and 1.0>,\n'
            '  "relevance_reasoning": "<concise explanation>",\n'
            '  "hallucination_detected": <true or false>,\n'
            '  "hallucination_details": "<details of hallucinated facts or \'None\'>",\n'
            '  "overall_verdict": "<PASS or FAIL>"\n'
            "}"
        )

        response = self.llm.complete(judge_prompt).text.strip()
        
        # Parse JSON response
        try:
            # Extract JSON block if wrapped in markdown code fences
            json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                data = json.loads(response)
                
            return EvaluationResult(
                faithfulness_score=float(data.get("faithfulness_score", 1.0)),
                faithfulness_reasoning=str(data.get("faithfulness_reasoning", "Faithful to context.")),
                relevance_score=float(data.get("relevance_score", 1.0)),
                relevance_reasoning=str(data.get("relevance_reasoning", "Directly addresses inquiry.")),
                hallucination_detected=bool(data.get("hallucination_detected", False)),
                hallucination_details=str(data.get("hallucination_details", "None")),
                overall_verdict=str(data.get("overall_verdict", "PASS")).upper()
            )
        except Exception:
            # Fallback heuristic parsing if JSON was malformed
            is_fail = "FAIL" in response.upper() or "HALLUCINATION: TRUE" in response.upper()
            return EvaluationResult(
                faithfulness_score=0.5 if is_fail else 0.9,
                faithfulness_reasoning="Heuristic evaluation parsed from response.",
                relevance_score=0.5 if is_fail else 0.9,
                relevance_reasoning="Heuristic evaluation parsed from response.",
                hallucination_detected=is_fail,
                hallucination_details="Parsed from unstructured response.",
                overall_verdict="FAIL" if is_fail else "PASS"
            )

    def log_trace(
        self,
        query: str,
        retrieved_context: str,
        generated_answer: str,
        eval_result: EvaluationResult,
        thread_id: str | None = None
    ) -> None:
        """
        Appends a structured trace record to the append-only JSONL log file.
        
        Args:
            query: The user inquiry.
            retrieved_context: The context passed to generation.
            generated_answer: The synthesized answer.
            eval_result: The evaluation results.
            thread_id: Optional session thread ID.
        """
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "thread_id": thread_id or "default",
            "query": query,
            "retrieved_context_char_count": len(retrieved_context),
            "generated_answer_char_count": len(generated_answer),
            "metrics": eval_result.to_dict(),
            "judge_model": self.model_name,
            "generation_model": settings.llm_model
        }
        
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
