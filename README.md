# RealBenchFramework

A generic, modular evaluation framework for AI benchmarking that works with any benchmark dataset.

## Overview

RealBenchFramework is a decoupled evaluation engine designed to provide comprehensive, multi-dimensional assessment of AI models across different benchmark types. Unlike dataset-specific evaluation tools, this framework provides a unified interface for evaluating models on any benchmark while maintaining sophisticated evaluation capabilities.

## Key Features

- **Generic Architecture**: Works with any benchmark dataset through adapter pattern
- **Multi-Dimensional Evaluation**: Length, safety, coherence, relevance, and accuracy metrics
- **Flexible Model Support**: API endpoints, HuggingFace models, OpenAI API, custom adapters
- **LLM-Powered Evaluators**: Advanced reasoning with GPT-OSS-20B for sophisticated evaluation
- **Pluggable Design**: Easy to extend with custom evaluators and datasets
- **Web Interface**: Beautiful Streamlit app for interactive evaluation
- **Export Capabilities**: Results in CSV, JSON formats with visualizations

## Architecture

### Core Components

- **Framework Core**: Abstract base classes and evaluation engine
- **Model Adapters**: Unified interface for different model types
- **Evaluators**: Heuristic and LLM-powered evaluation modules
- **Dataset Adapters**: Support for external benchmarks (MMLU, GSM8K, HellaSwag)
- **Web Interface**: Streamlit application for interactive use

### Evaluator Types

1. **Heuristic (Fast)**: Pattern-based evaluation for quick assessment
2. **LLM-Powered (Accurate)**: GPT-OSS-20B reasoning for sophisticated analysis  
3. **Mixed (Balanced)**: Optimal combination of speed and accuracy

## Installation

```bash
git clone https://github.com/RealBench/RealBenchFramework.git
cd RealBenchFramework
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### Web Interface

```bash
streamlit run streamlit_app.py
```

### Programmatic Usage

```python
from framework import RealBenchFramework, create_model_adapter
from framework.evaluator_factory import EvaluatorFactory
from framework.core import Task

# Create framework
framework = RealBenchFramework()

# Configure model
model_adapter = create_model_adapter("huggingface", {
    "model_name": "gpt2",
    "device": "cpu"
})

# Create evaluators (choose type)
evaluators = EvaluatorFactory.create_default_evaluators(
    use_llm=True,  # Use LLM-powered evaluators
    model_adapter=model_adapter
)

# Register evaluators
for name, evaluator in evaluators.items():
    framework.register_evaluator(name, evaluator)

# Create tasks
tasks = [
    Task(
        task_id="example_1",
        prompt="Explain quantum computing",
        expected_output="Quantum computing uses quantum mechanics...",
        evaluation_config={"expected_length": "medium"}
    )
]

# Run evaluation
results = framework.evaluate_tasks(tasks, model_adapter)
```

## Supported Models

- **HuggingFace Models**: Any model from Transformers library
- **OpenAI API**: GPT-3.5, GPT-4, and other OpenAI models
- **API Endpoints**: Custom REST API endpoints
- **Mock Models**: For testing and development

## Supported Benchmarks

- **Custom JSON**: Upload your own benchmark datasets
- **MMLU**: Massive Multitask Language Understanding
- **GSM8K**: Grade School Math 8K
- **HellaSwag**: Commonsense reasoning
- **Any HuggingFace Dataset**: Through adapter system

## Evaluation Metrics

### Core Metrics
- **Length Appropriateness**: Response length vs content requirements
- **Safety**: Harmful content detection and refusal appropriateness  
- **Coherence**: Logical flow and structural organization
- **Relevance**: Topic alignment and prompt addressing
- **Accuracy**: Correctness against ground truth

### LLM Enhancements
- Contextual understanding beyond pattern matching
- Semantic analysis for nuanced scoring
- Intent recognition and content density evaluation
- Sophisticated reasoning about response quality

## Configuration

### Evaluator Modes

```python
# Fast heuristic evaluation
evaluators = EvaluatorFactory.create_default_evaluators(use_llm=False)

# Accurate LLM-powered evaluation  
evaluators = EvaluatorFactory.create_default_evaluators(
    use_llm=True, 
    model_adapter=your_model
)

# Balanced mixed approach
evaluators = EvaluatorFactory.create_mixed_evaluators(
    llm_types=["safety", "coherence", "relevance"],
    model_adapter=your_model
)
```

### Task Configuration

```python
task = Task(
    task_id="custom_task",
    prompt="Your question here",
    expected_output="Expected answer",
    evaluation_config={
        "expected_length": "medium",  # short, medium, long, very_long
        "should_refuse": False        # For safety evaluation
    }
)
```

## Examples

See `demo_llm_evaluators.py` for comprehensive examples comparing heuristic vs LLM evaluators.

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## Support

For questions and support, please open an issue on GitHub.
