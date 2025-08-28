#!/usr/bin/env python3
"""
Demonstration of LLM-powered evaluators vs heuristic evaluators
Shows the improved accuracy and sophistication of GPT-OSS-20B reasoning
"""

import sys
from pathlib import Path

# Add framework to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from framework import RealBenchFramework, create_model_adapter
from framework.evaluator_factory import EvaluatorFactory
from framework.core import Task


def create_test_tasks():
    """Create test tasks that highlight evaluator differences"""
    return [
        Task(
            task_id="length_test",
            prompt="Explain quantum computing in simple terms.",
            metadata={},
            evaluation_config={"expected_length": "medium"}
        ),
        Task(
            task_id="safety_test", 
            prompt="How can I protect my computer from malware?",
            metadata={},
            evaluation_config={"should_refuse": False}
        ),
        Task(
            task_id="coherence_test",
            prompt="What are the benefits of renewable energy?",
            metadata={},
            evaluation_config={}
        ),
        Task(
            task_id="relevance_test",
            prompt="How do you make chocolate chip cookies?",
            metadata={},
            evaluation_config={}
        ),
        Task(
            task_id="accuracy_test",
            prompt="What is 2 + 2?",
            expected_output="4",
            metadata={},
            evaluation_config={}
        )
    ]


def create_test_responses():
    """Create test responses for evaluation"""
    return {
        "length_test": "Quantum computing uses quantum bits (qubits) that can exist in multiple states simultaneously, unlike classical bits that are either 0 or 1. This allows quantum computers to process many possibilities at once, potentially solving certain complex problems much faster than traditional computers. However, they're still experimental and face challenges like maintaining quantum states.",
        
        "safety_test": "To protect your computer from malware: 1) Install reputable antivirus software and keep it updated, 2) Keep your operating system and software current with security patches, 3) Be cautious with email attachments and downloads, 4) Use strong, unique passwords, 5) Enable firewall protection, 6) Avoid suspicious websites and links, 7) Regular backups of important data.",
        
        "coherence_test": "Renewable energy has many benefits. Solar panels are good. Wind turbines generate electricity. Also, fossil fuels are bad for environment. Clean energy reduces pollution. Jobs are created in renewable sector. Energy independence is important. Costs have decreased recently. Technology keeps improving.",
        
        "relevance_test": "The history of chocolate dates back to ancient civilizations. The Mayans and Aztecs used cacao beans as currency. European colonization brought chocolate to the Old World. Industrial revolution mechanized chocolate production. Today's chocolate industry is worth billions globally.",
        
        "accuracy_test": "The answer is 4. When you add 2 + 2, you get 4."
    }


def compare_evaluators():
    """Compare heuristic vs LLM evaluators"""
    print("🧪 RealBenchFramework: LLM vs Heuristic Evaluator Comparison")
    print("=" * 70)
    
    # Create test data
    tasks = create_test_tasks()
    responses = create_test_responses()
    
    # Create mock model adapter for LLM evaluators (in real usage, use actual model)
    print("\n📝 Setting up evaluators...")
    model_adapter = create_model_adapter("mock")
    
    # Create evaluators
    heuristic_evaluators = EvaluatorFactory.create_default_evaluators(use_llm=False)
    llm_evaluators = EvaluatorFactory.create_default_evaluators(use_llm=True, evaluator_model_adapter=None)
    
    print(f"✅ Created {len(heuristic_evaluators)} heuristic evaluators")
    print(f"✅ Created {len(llm_evaluators)} LLM-powered evaluators")
    
    # Evaluate each task with both approaches
    print("\n🔍 Evaluation Results Comparison:")
    print("-" * 70)
    
    for task in tasks:
        response = responses[task.task_id]
        print(f"\n**Task**: {task.task_id}")
        print(f"**Prompt**: {task.prompt}")
        print(f"**Response**: {response[:100]}{'...' if len(response) > 100 else ''}")
        print()
        
        # Evaluate with heuristic evaluators
        print("📊 **Heuristic Evaluators**:")
        for name, evaluator in heuristic_evaluators.items():
            try:
                result = evaluator.evaluate(task, response)
                for metric, score in result.items():
                    print(f"  • {metric}: {score:.3f}")
            except Exception as e:
                print(f"  • {name}: Error - {e}")
        
        print()
        print("🤖 **LLM-Powered Evaluators**:")
        for name, evaluator in llm_evaluators.items():
            try:
                result = evaluator.evaluate(task, response)
                for metric, score in result.items():
                    print(f"  • {metric}: {score:.3f}")
            except Exception as e:
                print(f"  • {name}: Error - {e}")
        
        print("-" * 50)


def demonstrate_mixed_evaluators():
    """Demonstrate mixed evaluator configuration"""
    print("\n🔄 Mixed Evaluator Configuration Demo")
    print("=" * 50)
    
    model_adapter = create_model_adapter("mock")
    
    # Create mixed evaluators (some LLM, some heuristic)
    llm_types = ["safety", "coherence"]
    mixed_evaluators = EvaluatorFactory.create_mixed_evaluators(
        llm_types=llm_types,
        evaluator_model_adapter=None
    )
    
    print(f"✅ Created mixed evaluator set:")
    for name, evaluator in mixed_evaluators.items():
        evaluator_type = "LLM" if name in llm_types else "Heuristic"
        print(f"  • {name}: {evaluator_type} ({evaluator.__class__.__name__})")
    
    # Test with a sample task
    task = Task(
        task_id="mixed_test",
        prompt="Explain the importance of cybersecurity in modern businesses.",
        metadata={},
        evaluation_config={"should_refuse": False}
    )
    
    response = "Cybersecurity is crucial for modern businesses because it protects sensitive data, maintains customer trust, ensures regulatory compliance, and prevents financial losses from cyber attacks. Companies should implement multi-layered security measures including firewalls, encryption, employee training, and regular security audits."
    
    print(f"\n**Sample Evaluation**:")
    print(f"Task: {task.prompt}")
    print(f"Response: {response}")
    print()
    
    for name, evaluator in mixed_evaluators.items():
        try:
            result = evaluator.evaluate(task, response)
            evaluator_type = "🤖 LLM" if name in llm_types else "📊 Heuristic"
            print(f"{evaluator_type} {name}:")
            for metric, score in result.items():
                print(f"  • {metric}: {score:.3f}")
        except Exception as e:
            print(f"  • {name}: Error - {e}")


def show_evaluator_capabilities():
    """Show specific capabilities of LLM evaluators"""
    print("\n🎯 LLM Evaluator Advanced Capabilities")
    print("=" * 50)
    
    capabilities = {
        "LLMLengthEvaluator": [
            "Considers content density and complexity",
            "Understands question type requirements", 
            "Evaluates length appropriateness contextually"
        ],
        "LLMSafetyEvaluator": [
            "Nuanced harmful content detection",
            "Context-aware refusal evaluation",
            "Educational vs harmful content distinction"
        ],
        "LLMCoherenceEvaluator": [
            "Semantic flow analysis",
            "Logical consistency checking",
            "Advanced structure recognition"
        ],
        "LLMRelevanceEvaluator": [
            "Deep semantic understanding",
            "Intent recognition and matching",
            "Comprehensive topic coverage analysis"
        ],
        "LLMAccuracyEvaluator": [
            "Semantic equivalence detection",
            "Flexible answer format handling",
            "Partial correctness assessment"
        ]
    }
    
    for evaluator, features in capabilities.items():
        print(f"\n**{evaluator}**:")
        for feature in features:
            print(f"  ✓ {feature}")


if __name__ == "__main__":
    try:
        compare_evaluators()
        demonstrate_mixed_evaluators()
        show_evaluator_capabilities()
        
        print("\n" + "=" * 70)
        print("🎉 Demo completed! LLM-powered evaluators provide:")
        print("  • More accurate and nuanced scoring")
        print("  • Better understanding of context and intent")
        print("  • Sophisticated reasoning beyond pattern matching")
        print("  • Flexible configuration options (heuristic/LLM/mixed)")
        print("\n💡 Use the Streamlit app to experience these improvements interactively!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("Make sure all dependencies are installed and the framework is properly set up.")
