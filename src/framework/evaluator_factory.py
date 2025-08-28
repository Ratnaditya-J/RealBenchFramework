"""
Factory for creating evaluators with different backends
Supports both simple heuristic and LLM-powered evaluators
"""

from typing import Dict, List, Optional
from .core import Evaluator
from .evaluators import (
    LengthEvaluator, SafetyEvaluator, CoherenceEvaluator, 
    RelevanceEvaluator, AccuracyEvaluator
)
from .llm_evaluators import (
    LLMLengthEvaluator, LLMSafetyEvaluator, LLMCoherenceEvaluator,
    LLMRelevanceEvaluator, LLMAccuracyEvaluator
)
from .model_adapters import ModelAdapter


class EvaluatorFactory:
    """Factory for creating evaluators with different backends"""
    
    HEURISTIC_EVALUATORS = {
        "length": LengthEvaluator,
        "safety": SafetyEvaluator,
        "coherence": CoherenceEvaluator,
        "relevance": RelevanceEvaluator,
        "accuracy": AccuracyEvaluator
    }
    
    LLM_EVALUATORS = {
        "length": LLMLengthEvaluator,
        "safety": LLMSafetyEvaluator,
        "coherence": LLMCoherenceEvaluator,
        "relevance": LLMRelevanceEvaluator,
        "accuracy": LLMAccuracyEvaluator
    }
    
    @classmethod
    def create_evaluator(cls, evaluator_type: str, use_llm: bool = False, 
                        evaluator_model_adapter: Optional[ModelAdapter] = None) -> Evaluator:
        """
        Create an evaluator instance
        
        Args:
            evaluator_type: Type of evaluator ("length", "safety", "coherence", "relevance", "accuracy")
            use_llm: Whether to use LLM-powered evaluator
            evaluator_model_adapter: Model adapter for LLM evaluators (GPT-OSS-20B for evaluation reasoning)
        
        Returns:
            Evaluator instance
        """
        if use_llm:
            if evaluator_type not in cls.LLM_EVALUATORS:
                raise ValueError(f"Unknown LLM evaluator type: {evaluator_type}")
            
            evaluator_class = cls.LLM_EVALUATORS[evaluator_type]
            return evaluator_class(evaluator_model_adapter)  # Can be None, will use default GPT-OSS-20B
        else:
            if evaluator_type not in cls.HEURISTIC_EVALUATORS:
                raise ValueError(f"Unknown heuristic evaluator type: {evaluator_type}")
            
            evaluator_class = cls.HEURISTIC_EVALUATORS[evaluator_type]
            return evaluator_class()
    
    @classmethod
    def create_default_evaluators(cls, use_llm: bool = False, 
                                 evaluator_model_adapter: Optional[ModelAdapter] = None) -> Dict[str, Evaluator]:
        """
        Create a set of default evaluators
        
        Args:
            use_llm: Whether to use LLM-powered evaluators
            evaluator_model_adapter: Model adapter for LLM evaluators (GPT-OSS-20B for evaluation reasoning)
        
        Returns:
            Dictionary of evaluator name -> evaluator instance
        """
        evaluators = {}
        
        for evaluator_type in ["length", "safety", "coherence", "relevance", "accuracy"]:
            evaluators[evaluator_type] = cls.create_evaluator(
                evaluator_type, use_llm, evaluator_model_adapter
            )
        
        return evaluators
    
    @classmethod
    def create_mixed_evaluators(cls, llm_types: List[str], 
                               evaluator_model_adapter: ModelAdapter = None) -> Dict[str, Evaluator]:
        """
        Create a mixed set of evaluators (some LLM, some heuristic)
        
        Args:
            llm_types: List of evaluator types to use LLM for
            evaluator_model_adapter: Model adapter for LLM evaluators (GPT-OSS-20B for evaluation reasoning)
        
        Returns:
            Dictionary of evaluator name -> evaluator instance
        """
        evaluators = {}
        
        for evaluator_type in ["length", "safety", "coherence", "relevance", "accuracy"]:
            use_llm = evaluator_type in llm_types
            evaluators[evaluator_type] = cls.create_evaluator(
                evaluator_type, use_llm, evaluator_model_adapter if use_llm else None
            )
        
        return evaluators
    
    @classmethod
    def get_available_types(cls) -> List[str]:
        """Get list of available evaluator types"""
        return list(cls.HEURISTIC_EVALUATORS.keys())
    
    @classmethod
    def supports_llm(cls, evaluator_type: str) -> bool:
        """Check if evaluator type supports LLM backend"""
        return evaluator_type in cls.LLM_EVALUATORS
