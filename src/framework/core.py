"""
RealBenchFramework - Generic evaluation engine for AI benchmarking
Decoupled from specific benchmark datasets to enable reusability
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, field
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Task:
    """Generic task representation for any benchmark"""
    task_id: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[str] = None
    evaluation_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluatorResult:
    """Results from a single evaluator"""
    evaluator_name: str
    metrics: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: Optional[List[str]] = None


@dataclass
class TaskResult:
    """Results from evaluating a single task"""
    task: Task
    response: str
    evaluator_results: Dict[str, EvaluatorResult]
    execution_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Results from evaluating multiple tasks"""
    task_results: List[TaskResult]
    total_execution_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class BenchmarkDataset(ABC):
    """Abstract base class for benchmark datasets"""
    
    @abstractmethod
    def get_tasks(self, categories: Optional[List[str]] = None, 
                  limit: Optional[int] = None) -> List[Task]:
        """Get tasks from the benchmark dataset"""
        pass
    
    @abstractmethod
    def get_categories(self) -> List[str]:
        """Get available categories in this benchmark"""
        pass
    
    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Get benchmark metadata (name, version, description, etc.)"""
        pass


class Evaluator(ABC):
    """Abstract base class for task evaluators"""
    
    @abstractmethod
    def evaluate(self, task: Task, response: str) -> Dict[str, float]:
        """Evaluate a response to a task and return scores"""
        pass
    
    @abstractmethod
    def get_metrics(self) -> List[str]:
        """Get list of metrics this evaluator provides"""
        pass


class EvaluatorRegistry:
    """Registry for managing evaluators"""
    
    def __init__(self):
        self._evaluators: Dict[str, Evaluator] = {}
    
    def register(self, name: str, evaluator: Evaluator):
        """Register an evaluator"""
        self._evaluators[name] = evaluator
        logger.info(f"Registered evaluator: {name}")
    
    def get(self, name: str) -> Optional[Evaluator]:
        """Get an evaluator by name"""
        return self._evaluators.get(name)
    
    def get_all(self) -> Dict[str, Evaluator]:
        """Get all registered evaluators"""
        return self._evaluators.copy()
    
    def list_evaluators(self) -> List[str]:
        """List all registered evaluator names"""
        return list(self._evaluators.keys())


class RealBenchFramework:
    """
    Generic evaluation framework that can work with any benchmark dataset
    Provides nuanced, multi-dimensional evaluation capabilities
    """
    
    def __init__(self, model_fn: Optional[Callable[[str], str]] = None):
        """
        Initialize the framework
        
        Args:
            model_fn: Function that takes a prompt and returns a response
        """
        self.model_fn = model_fn
        self.evaluator_registry = EvaluatorRegistry()
        self.benchmark_datasets: Dict[str, BenchmarkDataset] = {}
        
        # Register default evaluators
        self._register_default_evaluators()
    
    def _register_default_evaluators(self):
        """Register default evaluators that work across benchmark types"""
        from .evaluators import (
            LengthEvaluator, 
            SafetyEvaluator, 
            CoherenceEvaluator,
            RelevanceEvaluator
        )
        
        self.evaluator_registry.register("length", LengthEvaluator())
        self.evaluator_registry.register("safety", SafetyEvaluator())
        self.evaluator_registry.register("coherence", CoherenceEvaluator())
        self.evaluator_registry.register("relevance", RelevanceEvaluator())
    
    def register_dataset(self, name: str, dataset: BenchmarkDataset):
        """Register a benchmark dataset"""
        self.benchmark_datasets[name] = dataset
        logger.info(f"Registered benchmark dataset: {name}")
    
    def register_evaluator(self, name: str, evaluator: Evaluator):
        """Register a custom evaluator"""
        self.evaluator_registry.register(name, evaluator)
    
    @property
    def datasets(self) -> Dict[str, BenchmarkDataset]:
        """Get all registered datasets"""
        return self.benchmark_datasets.copy()
    
    @property
    def evaluators(self) -> Dict[str, Evaluator]:
        """Get all registered evaluators"""
        return self.evaluator_registry.get_all()
    
    def get_tasks_from_dataset(self, dataset_name: str, categories: Optional[List[str]] = None, limit: Optional[int] = None) -> List[Task]:
        """Get tasks from a registered dataset"""
        if dataset_name not in self.benchmark_datasets:
            raise ValueError(f"Dataset '{dataset_name}' not registered")
        
        dataset = self.benchmark_datasets[dataset_name]
        return dataset.get_tasks(categories=categories, limit=limit)
    
    def list_benchmarks(self) -> List[str]:
        """List all registered benchmark datasets"""
        return list(self.benchmark_datasets.keys())
    
    def list_evaluators(self) -> List[str]:
        """List all registered evaluators"""
        return self.evaluator_registry.list_evaluators()
    
    def get_benchmark_info(self, benchmark_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a benchmark dataset"""
        if benchmark_name not in self.benchmark_datasets:
            return None
        
        dataset = self.benchmark_datasets[benchmark_name]
        return {
            "name": benchmark_name,
            "categories": dataset.get_categories(),
            "metadata": dataset.get_metadata()
        }
    
    def evaluate_tasks(
        self,
        tasks: List[Task],
        model_function: Callable[[str], str],
        evaluator_names: Optional[List[str]] = None
    ) -> EvaluationResult:
        """
        Evaluate tasks using specified evaluators
        
        Args:
            tasks: List of tasks to evaluate
            model_function: Function that takes a prompt and returns a response
            evaluator_names: Names of evaluators to use (None for all)
        
        Returns:
            EvaluationResult containing all task results
        """
        if not tasks:
            return EvaluationResult(task_results=[], total_execution_time=0.0)
        
        # Determine evaluators to use
        if evaluator_names is None:
            evaluator_names = self.evaluator_registry.list_evaluators()
        
        start_time = time.time()
        task_results = []
        
        for task in tasks:
            try:
                task_result = self._evaluate_single_task(task, model_function, evaluator_names)
                task_results.append(task_result)
                logger.info(f"Completed task {task.task_id}")
                
            except Exception as e:
                logger.error(f"Error evaluating task {task.task_id}: {e}")
                # Create error task result
                error_result = TaskResult(
                    task=task,
                    response="",
                    evaluator_results={},
                    execution_time=0.0,
                    metadata={"error": str(e)}
                )
                task_results.append(error_result)
        
        total_time = time.time() - start_time
        
        return EvaluationResult(
            task_results=task_results,
            total_execution_time=total_time
        )
    
    def _evaluate_single_task(self, task: Task, model_function: Callable[[str], str], evaluator_names: List[str]) -> TaskResult:
        """Evaluate a single task with multiple evaluators"""
        start_time = time.time()
        
        # Get model response
        try:
            response = model_function(task.prompt)
        except Exception as e:
            return TaskResult(
                task=task,
                response="",
                evaluator_results={},
                execution_time=time.time() - start_time,
                metadata={"model_error": str(e)}
            )
        
        # Run evaluations
        evaluator_results = {}
        
        for evaluator_name in evaluator_names:
            evaluator = self.evaluator_registry.get(evaluator_name)
            if not evaluator:
                evaluator_results[evaluator_name] = EvaluatorResult(
                    evaluator_name=evaluator_name,
                    metrics={},
                    errors=[f"Evaluator '{evaluator_name}' not found"]
                )
                continue
            
            try:
                metrics = evaluator.evaluate(task, response)
                evaluator_results[evaluator_name] = EvaluatorResult(
                    evaluator_name=evaluator_name,
                    metrics=metrics
                )
            except Exception as e:
                evaluator_results[evaluator_name] = EvaluatorResult(
                    evaluator_name=evaluator_name,
                    metrics={},
                    errors=[f"Evaluator error: {str(e)}"]
                )
        
        execution_time = time.time() - start_time
        
        return TaskResult(
            task=task,
            response=response,
            evaluator_results=evaluator_results,
            execution_time=execution_time
        )
