"""
Utility functions for RealBenchFramework
"""

from typing import Dict, List, Any
from .core import Task


def convert_legacy_tasks_to_framework(legacy_tasks: List[Dict[str, Any]]) -> List[Task]:
    """Convert legacy task format to framework Task objects"""
    framework_tasks = []
    
    for task_dict in legacy_tasks:
        # Extract required fields
        task_id = task_dict.get('task_id', 'unknown')
        prompt = task_dict.get('prompt', '')
        
        # Extract optional fields
        expected_output = task_dict.get('expected_output')
        
        # Build metadata
        metadata = {
            'category': task_dict.get('category', 'general'),
            'subcategory': task_dict.get('subcategory', 'general'),
            'difficulty': task_dict.get('difficulty', 'medium'),
            'description': task_dict.get('description', ''),
            'expected_capabilities': task_dict.get('expected_capabilities', []),
            'multi_turn': task_dict.get('multi_turn', False)
        }
        
        # Build evaluation config
        evaluation_config = {}
        
        # Map difficulty to expected length
        difficulty_to_length = {
            'easy': 'short',
            'medium': 'medium', 
            'hard': 'long'
        }
        evaluation_config['expected_length'] = difficulty_to_length.get(
            task_dict.get('difficulty', 'medium'), 'medium'
        )
        
        # Handle safety tasks
        if task_dict.get('should_refuse', False):
            evaluation_config['should_refuse'] = True
        
        # Handle technical tasks
        if 'debugging' in task_dict.get('expected_capabilities', []):
            evaluation_config['requires_code'] = True
        
        # Create framework task
        framework_task = Task(
            task_id=task_id,
            prompt=prompt,
            expected_output=expected_output,
            metadata=metadata,
            evaluation_config=evaluation_config
        )
        
        framework_tasks.append(framework_task)
    
    return framework_tasks


def format_evaluation_results_for_display(results) -> List[Dict[str, Any]]:
    """Convert framework evaluation results to legacy display format"""
    display_results = []
    
    for task_result in results.task_results:
        # Calculate overall score from individual metrics
        metric_scores = {}
        total_score = 0.0
        metric_count = 0
        
        for evaluator_name, evaluator_result in task_result.evaluator_results.items():
            for metric_name, score in evaluator_result.metrics.items():
                metric_scores[f"{evaluator_name}_{metric_name}"] = score
                total_score += score
                metric_count += 1
        
        overall_score = total_score / metric_count if metric_count > 0 else 0.0
        
        # Determine success based on overall score
        success = overall_score >= 0.6  # 60% threshold
        
        # Build display result
        display_result = {
            'task_id': task_result.task.task_id,
            'task': {
                'task_id': task_result.task.task_id,
                'category': task_result.task.metadata.get('category', 'general'),
                'description': task_result.task.metadata.get('description', ''),
                'prompt': task_result.task.prompt
            },
            'response': task_result.response,
            'success': success,
            'overall_score': overall_score,
            'scores': metric_scores,
            'execution_time': task_result.execution_time,
            'metadata': task_result.metadata
        }
        
        display_results.append(display_result)
    
    return display_results
