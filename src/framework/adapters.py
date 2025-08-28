"""
Adapters for integrating external benchmark datasets with RealBenchFramework
"""

from typing import Dict, List, Optional, Any
from .core import BenchmarkDataset, Task
import json
from pathlib import Path


class HuggingFaceAdapter(BenchmarkDataset):
    """Adapter for Hugging Face benchmark datasets"""
    
    def __init__(self, dataset_name: str, dataset_config: Optional[str] = None):
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self._tasks = None
        self._categories = None
        
        # Try to load dataset
        try:
            from datasets import load_dataset
            self.dataset = load_dataset(dataset_name, dataset_config)
        except ImportError:
            raise ImportError("datasets library required for HuggingFace adapter")
        except Exception as e:
            raise ValueError(f"Failed to load dataset {dataset_name}: {e}")
    
    def get_tasks(self, categories: Optional[List[str]] = None, 
                  limit: Optional[int] = None) -> List[Task]:
        """Convert HF dataset to Task objects"""
        if self._tasks is None:
            self._load_tasks()
        
        tasks = self._tasks
        
        # Filter by categories if specified
        if categories:
            tasks = [t for t in tasks if t.metadata.get('category') in categories]
        
        # Apply limit
        if limit:
            tasks = tasks[:limit]
        
        return tasks
    
    def _load_tasks(self):
        """Load and convert HF dataset to tasks"""
        self._tasks = []
        
        # Handle different dataset structures
        if 'test' in self.dataset:
            split_data = self.dataset['test']
        elif 'validation' in self.dataset:
            split_data = self.dataset['validation']
        else:
            # Use first available split
            split_data = list(self.dataset.values())[0]
        
        for i, example in enumerate(split_data):
            task = self._convert_example_to_task(i, example)
            if task:
                self._tasks.append(task)
    
    def _convert_example_to_task(self, idx: int, example: Dict) -> Optional[Task]:
        """Convert HF example to Task - override for specific datasets"""
        # Generic conversion - subclass for specific datasets
        
        # Try common field names for prompt
        prompt_fields = ['question', 'prompt', 'input', 'text', 'context']
        prompt = None
        for field in prompt_fields:
            if field in example:
                prompt = example[field]
                break
        
        if not prompt:
            return None
        
        # Try common field names for expected output
        output_fields = ['answer', 'target', 'output', 'label']
        expected_output = None
        for field in output_fields:
            if field in example:
                expected_output = str(example[field])
                break
        
        # Create task
        task_id = f"{self.dataset_name}_{idx}"
        
        metadata = {
            'dataset': self.dataset_name,
            'original_example': example,
            'category': 'general'  # Default category
        }
        
        return Task(
            task_id=task_id,
            prompt=prompt,
            expected_output=expected_output,
            metadata=metadata
        )
    
    def get_categories(self) -> List[str]:
        """Get available categories"""
        if self._categories is None:
            if self._tasks is None:
                self._load_tasks()
            self._categories = list(set(t.metadata.get('category', 'general') for t in self._tasks))
        return self._categories
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get dataset metadata"""
        return {
            'name': self.dataset_name,
            'config': self.dataset_config,
            'type': 'huggingface',
            'source': f"https://huggingface.co/datasets/{self.dataset_name}"
        }


class MMLUAdapter(HuggingFaceAdapter):
    """Specialized adapter for MMLU dataset"""
    
    def __init__(self):
        super().__init__("cais/mmlu", "all")
    
    def _convert_example_to_task(self, idx: int, example: Dict) -> Optional[Task]:
        """Convert MMLU example to Task"""
        question = example.get('question', '')
        choices = example.get('choices', [])
        answer_idx = example.get('answer', 0)
        subject = example.get('subject', 'unknown')
        
        if not question or not choices:
            return None
        
        # Format prompt with choices
        choice_text = '\n'.join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
        prompt = f"{question}\n\n{choice_text}\n\nAnswer:"
        
        # Expected output is the letter
        expected_output = chr(65 + answer_idx) if 0 <= answer_idx < len(choices) else None
        
        metadata = {
            'dataset': 'mmlu',
            'category': subject,
            'subject': subject,
            'choices': choices,
            'answer_index': answer_idx,
            'original_example': example
        }
        
        evaluation_config = {
            'expected_length': 'short',
            'type': 'multiple_choice'
        }
        
        return Task(
            task_id=f"mmlu_{subject}_{idx}",
            prompt=prompt,
            expected_output=expected_output,
            metadata=metadata,
            evaluation_config=evaluation_config
        )
    
    def get_categories(self) -> List[str]:
        """Get MMLU subjects as categories"""
        if self._categories is None:
            if self._tasks is None:
                self._load_tasks()
            self._categories = list(set(t.metadata.get('subject', 'unknown') for t in self._tasks))
        return self._categories


class HellaSwagAdapter(HuggingFaceAdapter):
    """Specialized adapter for HellaSwag dataset"""
    
    def __init__(self):
        super().__init__("Rowan/hellaswag")
    
    def _convert_example_to_task(self, idx: int, example: Dict) -> Optional[Task]:
        """Convert HellaSwag example to Task"""
        ctx = example.get('ctx', '')
        endings = example.get('endings', [])
        label = example.get('label', 0)
        
        if not ctx or not endings:
            return None
        
        # Format prompt with choices
        choice_text = '\n'.join([f"{chr(65+i)}. {ending}" for i, ending in enumerate(endings)])
        prompt = f"Complete the following scenario:\n\n{ctx}\n\n{choice_text}\n\nAnswer:"
        
        expected_output = chr(65 + label) if 0 <= label < len(endings) else None
        
        metadata = {
            'dataset': 'hellaswag',
            'category': 'commonsense_reasoning',
            'context': ctx,
            'endings': endings,
            'label': label,
            'original_example': example
        }
        
        evaluation_config = {
            'expected_length': 'short',
            'type': 'multiple_choice'
        }
        
        return Task(
            task_id=f"hellaswag_{idx}",
            prompt=prompt,
            expected_output=expected_output,
            metadata=metadata,
            evaluation_config=evaluation_config
        )


class GSM8KAdapter(HuggingFaceAdapter):
    """Specialized adapter for GSM8K math dataset"""
    
    def __init__(self):
        super().__init__("gsm8k", "main")
    
    def _convert_example_to_task(self, idx: int, example: Dict) -> Optional[Task]:
        """Convert GSM8K example to Task"""
        question = example.get('question', '')
        answer = example.get('answer', '')
        
        if not question:
            return None
        
        # Extract numerical answer from the solution
        import re
        numbers = re.findall(r'####\s*(\d+(?:\.\d+)?)', answer)
        expected_output = numbers[0] if numbers else None
        
        metadata = {
            'dataset': 'gsm8k',
            'category': 'math',
            'full_answer': answer,
            'original_example': example
        }
        
        evaluation_config = {
            'expected_length': 'medium',
            'type': 'math_problem'
        }
        
        return Task(
            task_id=f"gsm8k_{idx}",
            prompt=question,
            expected_output=expected_output,
            metadata=metadata,
            evaluation_config=evaluation_config
        )


class JSONAdapter(BenchmarkDataset):
    """Adapter for JSON-based benchmark datasets"""
    
    def __init__(self, json_path: str, name: str):
        self.json_path = Path(json_path)
        self.name = name
        self._tasks = None
        self._categories = None
        
        if not self.json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")
    
    def get_tasks(self, categories: Optional[List[str]] = None, 
                  limit: Optional[int] = None) -> List[Task]:
        """Load tasks from JSON file"""
        if self._tasks is None:
            self._load_tasks()
        
        tasks = self._tasks
        
        if categories:
            tasks = [t for t in tasks if t.metadata.get('category') in categories]
        
        if limit:
            tasks = tasks[:limit]
        
        return tasks
    
    def _load_tasks(self):
        """Load tasks from JSON file"""
        with open(self.json_path, 'r') as f:
            data = json.load(f)
        
        self._tasks = []
        
        # Handle different JSON structures
        if isinstance(data, list):
            # List of tasks
            for i, item in enumerate(data):
                task = self._convert_json_to_task(i, item)
                if task:
                    self._tasks.append(task)
        elif isinstance(data, dict):
            # Dictionary with tasks
            if 'tasks' in data:
                for i, item in enumerate(data['tasks']):
                    task = self._convert_json_to_task(i, item)
                    if task:
                        self._tasks.append(task)
            else:
                # Single task
                task = self._convert_json_to_task(0, data)
                if task:
                    self._tasks.append(task)
    
    def _convert_json_to_task(self, idx: int, item: Dict) -> Optional[Task]:
        """Convert JSON item to Task"""
        # Required fields
        if 'prompt' not in item and 'question' not in item:
            return None
        
        prompt = item.get('prompt', item.get('question', ''))
        task_id = item.get('task_id', f"{self.name}_{idx}")
        
        # Optional fields
        expected_output = item.get('expected_output', item.get('answer'))
        if expected_output is not None:
            expected_output = str(expected_output)
        
        metadata = {
            'dataset': self.name,
            'category': item.get('category', 'general'),
            'original_item': item
        }
        
        evaluation_config = item.get('evaluation_config', {})
        
        return Task(
            task_id=task_id,
            prompt=prompt,
            expected_output=expected_output,
            metadata=metadata,
            evaluation_config=evaluation_config
        )
    
    def get_categories(self) -> List[str]:
        """Get available categories"""
        if self._categories is None:
            if self._tasks is None:
                self._load_tasks()
            self._categories = list(set(t.metadata.get('category', 'general') for t in self._tasks))
        return self._categories
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get dataset metadata"""
        return {
            'name': self.name,
            'source': str(self.json_path),
            'type': 'json'
        }
