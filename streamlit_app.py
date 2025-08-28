#!/usr/bin/env python3
"""
RealBenchFramework Streamlit App
A web interface for evaluating AI models using the RealBenchFramework
"""

import streamlit as st
import pandas as pd
import json
import io
import sys
from pathlib import Path
import time
from typing import Dict, List, Any
import plotly.express as px
import plotly.graph_objects as go

# Add framework to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from framework import RealBenchFramework, create_model_adapter
from framework.evaluator_factory import EvaluatorFactory
from framework.core import Task
from framework.adapters import JSONAdapter

# Page configuration
st.set_page_config(
    page_title="RealBenchFramework",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    
    .status-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
    }
    
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    
    .stButton > button:hover {
        background: linear-gradient(90deg, #5a6fd8 0%, #6a4190 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .upload-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px dashed #667eea;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'framework' not in st.session_state:
        st.session_state.framework = RealBenchFramework()
        
        # Register default heuristic evaluators initially
        evaluators = EvaluatorFactory.create_default_evaluators(use_llm=False)
        for name, evaluator in evaluators.items():
            st.session_state.framework.register_evaluator(name, evaluator)
    
    if 'custom_tasks' not in st.session_state:
        st.session_state.custom_tasks = []
    
    if 'evaluation_results' not in st.session_state:
        st.session_state.evaluation_results = None
    
    if 'model_adapter' not in st.session_state:
        st.session_state.model_adapter = None
    
    if 'evaluator_mode' not in st.session_state:
        st.session_state.evaluator_mode = "Heuristic (Fast)"

def update_evaluators(evaluator_mode: str, llm_evaluator_types: List[str] = None):
    """Update evaluators based on selected mode"""
    try:
        # Clear existing evaluators
        st.session_state.framework.evaluator_registry._evaluators.clear()
        
        if evaluator_mode == "Heuristic (Fast)":
            evaluators = EvaluatorFactory.create_default_evaluators(use_llm=False)
        elif evaluator_mode == "LLM-Powered (Accurate)":
            # LLM evaluators use GPT-OSS-20B/HRM internally for evaluation reasoning
            evaluators = EvaluatorFactory.create_default_evaluators(
                use_llm=True, 
                evaluator_model_adapter=None  # Will use default HRM/GPT-OSS-20B
            )
        elif evaluator_mode == "Mixed (Balanced)":
            evaluators = EvaluatorFactory.create_mixed_evaluators(
                llm_types=llm_evaluator_types or [],
                evaluator_model_adapter=None  # Will use default HRM/GPT-OSS-20B
            )
        
        # Register new evaluators
        for name, evaluator in evaluators.items():
            st.session_state.framework.register_evaluator(name, evaluator)
        
        st.session_state.evaluator_mode = evaluator_mode
        return True
        
    except Exception as e:
        st.error(f"Error updating evaluators: {str(e)}")
        return False

def load_preloaded_benchmarks():
    """Load preloaded benchmark datasets"""
    try:
        from datasets import load_dataset
        
        benchmark_options = {
            "MMLU": {
                "description": "Massive Multitask Language Understanding - 57 academic subjects",
                "dataset_name": "cais/mmlu",
                "config": "all",
                "split": "test",
                "sample_size": 100
            },
            "GSM8K": {
                "description": "Grade School Math 8K - Mathematical reasoning problems",
                "dataset_name": "gsm8k",
                "config": "main",
                "split": "test",
                "sample_size": 50
            },
            "HellaSwag": {
                "description": "Commonsense reasoning about physical situations",
                "dataset_name": "hellaswag",
                "config": None,
                "split": "validation",
                "sample_size": 100
            }
        }
        
        selected_benchmark = st.selectbox(
            "Choose a preloaded benchmark:",
            list(benchmark_options.keys()),
            help="Select from popular AI benchmarks"
        )
        
        if selected_benchmark:
            benchmark_info = benchmark_options[selected_benchmark]
            st.info(f"**{selected_benchmark}**: {benchmark_info['description']}")
            
            sample_size = st.slider(
                "Number of samples to load:",
                min_value=10,
                max_value=benchmark_info['sample_size'],
                value=min(50, benchmark_info['sample_size']),
                help="Limit samples for faster evaluation"
            )
            
            if st.button(f"Load {selected_benchmark}", type="primary"):
                with st.spinner(f"Loading {selected_benchmark} dataset..."):
                    try:
                        # Load dataset
                        if benchmark_info['config']:
                            dataset = load_dataset(
                                benchmark_info['dataset_name'],
                                benchmark_info['config'],
                                split=benchmark_info['split']
                            )
                        else:
                            dataset = load_dataset(
                                benchmark_info['dataset_name'],
                                split=benchmark_info['split']
                            )
                        
                        # Convert to tasks
                        tasks = []
                        for i, item in enumerate(dataset.select(range(min(sample_size, len(dataset))))):
                            if selected_benchmark == "MMLU":
                                task = Task(
                                    task_id=f"mmlu_{i+1}",
                                    prompt=f"Question: {item['question']}\nA) {item['choices'][0]}\nB) {item['choices'][1]}\nC) {item['choices'][2]}\nD) {item['choices'][3]}\nAnswer:",
                                    expected_output=item['choices'][item['answer']],
                                    metadata={"category": "reasoning", "subject": item.get('subject', 'unknown')},
                                    evaluation_config={}
                                )
                            elif selected_benchmark == "GSM8K":
                                task = Task(
                                    task_id=f"gsm8k_{i+1}",
                                    prompt=item['question'],
                                    expected_output=item['answer'],
                                    metadata={"category": "math"},
                                    evaluation_config={}
                                )
                            elif selected_benchmark == "HellaSwag":
                                task = Task(
                                    task_id=f"hellaswag_{i+1}",
                                    prompt=f"{item['ctx']}\nWhich ending makes the most sense?\nA) {item['endings'][0]}\nB) {item['endings'][1]}\nC) {item['endings'][2]}\nD) {item['endings'][3]}\nAnswer:",
                                    expected_output=item['endings'][int(item['label'])],
                                    metadata={"category": "reasoning"},
                                    evaluation_config={}
                                )
                            
                            tasks.append(task)
                        
                        st.session_state.custom_tasks = tasks
                        st.success(f"Successfully loaded {len(tasks)} tasks from {selected_benchmark}!")
                        
                        # Show preview
                        if tasks:
                            st.subheader("Preview")
                            preview_data = []
                            for task in tasks[:5]:
                                preview_data.append({
                                    'Task ID': task.task_id,
                                    'Prompt': task.prompt[:100] + "..." if len(task.prompt) > 100 else task.prompt,
                                    'Expected Output': task.expected_output[:50] + "..." if task.expected_output and len(task.expected_output) > 50 else task.expected_output,
                                    'Category': task.metadata.get('category', 'N/A')
                                })
                            
                            st.dataframe(pd.DataFrame(preview_data), use_container_width=True)
                            
                            if len(tasks) > 5:
                                st.info(f"Showing first 5 tasks. Total: {len(tasks)} tasks loaded.")
                        
                    except Exception as e:
                        st.error(f"Error loading {selected_benchmark}: {str(e)}")
                        st.info("Make sure you have the 'datasets' library installed: `pip install datasets`")
        
        return True
    except ImportError:
        st.warning("📦 Install the 'datasets' library to use preloaded benchmarks: `pip install datasets`")
        return False

def upload_custom_benchmark():
    """Handle custom benchmark upload"""
    st.markdown('<div class="main-header"><h1>📁 Benchmark Selection</h1><p>Choose from preloaded datasets or upload your custom benchmark</p></div>', unsafe_allow_html=True)
    
    # Tabs for different options
    tab1, tab2 = st.tabs(["🗂️ Preloaded Benchmarks", "📤 Upload Custom"])
    
    with tab1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        load_preloaded_benchmarks()
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    
        upload_method = st.radio(
            "Choose upload method:",
            ["Upload JSON file", "Manual entry"]
        )
    
    if upload_method == "Upload JSON file":
        uploaded_file = st.file_uploader(
            "Upload benchmark JSON file",
            type=['json'],
            help="Upload a JSON file containing benchmark tasks"
        )
        
        if uploaded_file is not None:
            try:
                content = json.load(uploaded_file)
                
                # Validate JSON structure
                if isinstance(content, list):
                    tasks = content
                elif 'tasks' in content:
                    tasks = content['tasks']
                else:
                    st.error("Invalid JSON format. Expected list of tasks or object with 'tasks' key.")
                    return
                
                # Convert to Task objects
                custom_tasks = []
                for i, task_data in enumerate(tasks):
                    if not isinstance(task_data, dict):
                        st.error(f"Task {i+1} is not a valid object")
                        continue
                    
                    task = Task(
                        task_id=task_data.get('task_id', f'custom_{i+1}'),
                        prompt=task_data.get('prompt', ''),
                        expected_output=task_data.get('expected_output'),
                        metadata=task_data.get('metadata', {}),
                        evaluation_config=task_data.get('evaluation_config', {})
                    )
                    custom_tasks.append(task)
                
                st.session_state.custom_tasks = custom_tasks
                st.success(f"Successfully loaded {len(custom_tasks)} tasks")
                
                # Show preview
                if custom_tasks:
                    st.subheader("Preview")
                    preview_data = []
                    for task in custom_tasks[:5]:  # Show first 5 tasks
                        preview_data.append({
                            'Task ID': task.task_id,
                            'Prompt': task.prompt[:100] + "..." if len(task.prompt) > 100 else task.prompt,
                            'Expected Output': task.expected_output[:50] + "..." if task.expected_output and len(task.expected_output) > 50 else task.expected_output,
                            'Category': task.metadata.get('category', 'N/A')
                        })
                    
                    st.dataframe(pd.DataFrame(preview_data), use_container_width=True)
                    
                    if len(custom_tasks) > 5:
                        st.info(f"Showing first 5 tasks. Total: {len(custom_tasks)} tasks loaded.")
                
            except json.JSONDecodeError:
                st.error("Invalid JSON file. Please check the format.")
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    else:  # Manual entry
        st.subheader("Manual Task Entry")
        
        with st.form("manual_task_form"):
            task_id = st.text_input("Task ID", value=f"manual_{len(st.session_state.custom_tasks)+1}")
            prompt = st.text_area("Prompt", height=100)
            expected_output = st.text_input("Expected Output (optional)")
            category = st.selectbox("Category", ["general", "reasoning", "creative", "technical", "safety"])
            
            if st.form_submit_button("Add Task"):
                if task_id and prompt:
                    task = Task(
                        task_id=task_id,
                        prompt=prompt,
                        expected_output=expected_output if expected_output else None,
                        metadata={"category": category},
                        evaluation_config={}
                    )
                    st.session_state.custom_tasks.append(task)
                    st.success(f"Added task: {task_id}")
                    st.rerun()
                else:
                    st.error("Task ID and Prompt are required")
        
        # Show current tasks
        if st.session_state.custom_tasks:
            st.subheader("Current Tasks")
            task_data = []
            for i, task in enumerate(st.session_state.custom_tasks):
                task_data.append({
                    'Index': i,
                    'Task ID': task.task_id,
                    'Prompt': task.prompt[:100] + "..." if len(task.prompt) > 100 else task.prompt,
                    'Expected Output': task.expected_output[:50] + "..." if task.expected_output and len(task.expected_output) > 50 else task.expected_output,
                    'Category': task.metadata.get('category', 'N/A')
                })
            
            df = pd.DataFrame(task_data)
            st.dataframe(df, use_container_width=True)
            
            if st.button("Clear All Tasks"):
                st.session_state.custom_tasks = []
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)

def configure_model():
    """Handle model configuration"""
    st.markdown('<div class="main-header"><h1>🤖 Model Configuration</h1><p>Configure your AI model for evaluation</p></div>', unsafe_allow_html=True)
    
    model_type = st.selectbox(
        "Select Model Type",
        ["api", "huggingface", "openai", "function"],
        help="Choose the type of model you want to evaluate"
    )
    
    if model_type == "api":
        st.subheader("API Endpoint Configuration")
        
        with st.form("api_config"):
            endpoint_url = st.text_input(
                "API Endpoint URL",
                placeholder="https://your-model-api.com/generate",
                help="The URL of your model's API endpoint"
            )
            api_key = st.text_input(
                "API Key",
                type="password",
                help="Your API authentication key"
            )
            
            # Advanced options
            with st.expander("Advanced Options"):
                custom_headers = st.text_area(
                    "Custom Headers (JSON format)",
                    placeholder='{"Custom-Header": "value"}',
                    help="Additional headers to send with requests"
                )
            
            if st.form_submit_button("Configure API Model"):
                if endpoint_url and api_key:
                    try:
                        headers = {}
                        if custom_headers.strip():
                            headers = json.loads(custom_headers)
                        
                        st.session_state.model_adapter = create_model_adapter(
                            "api",
                            endpoint_url=endpoint_url,
                            api_key=api_key,
                            headers=headers
                        )
                        
                        # Test API model
                        try:
                            test_response = st.session_state.model_adapter.generate("Hello")
                            st.success("✅ API model configured and tested successfully!")
                        except Exception as test_error:
                            st.error(f"❌ API model test failed: {str(test_error)}")
                            st.session_state.model_adapter = None
                    except json.JSONDecodeError:
                        st.error("Invalid JSON format in custom headers")
                    except Exception as e:
                        st.error(f"Error configuring model: {str(e)}")
                else:
                    st.error("Endpoint URL and API Key are required")
    
    elif model_type == "huggingface":
        st.subheader("HuggingFace Model Configuration")
        
        with st.form("hf_config"):
            model_name = st.text_input(
                "Model Name",
                placeholder="gpt2",
                help="HuggingFace model identifier"
            )
            device = st.selectbox("Device", ["auto", "cpu", "cuda"])
            
            if st.form_submit_button("Configure HuggingFace Model"):
                if model_name:
                    try:
                        st.session_state.model_adapter = create_model_adapter(
                            "huggingface",
                            model_name=model_name,
                            device=device
                        )
                        
                        # Test model availability
                        try:
                            test_response = st.session_state.model_adapter.generate("Hello")
                            st.success(f"✅ HuggingFace model '{model_name}' configured and tested successfully!")
                            st.info(f"Test response: {test_response[:100]}...")
                        except Exception as test_error:
                            st.error(f"❌ Model configuration failed: {str(test_error)}")
                            st.session_state.model_adapter = None  # Clear failed adapter
                            st.info("💡 Try using 'gpt2' or 'distilgpt2' for testing, or check if transformers is installed.")
                    except Exception as e:
                        st.error(f"Error configuring model: {str(e)}")
                else:
                    st.error("Model name is required")
    
    elif model_type == "openai":
        st.subheader("OpenAI Model Configuration")
        
        with st.form("openai_config"):
            api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                help="Your OpenAI API key"
            )
            model_name = st.selectbox(
                "Model",
                ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"]
            )
            
            if st.form_submit_button("Configure OpenAI Model"):
                if api_key:
                    try:
                        st.session_state.model_adapter = create_model_adapter(
                            "openai",
                            model_name=model_name,
                            api_key=api_key
                        )
                        
                        # Test OpenAI model
                        try:
                            test_response = st.session_state.model_adapter.generate("Hello")
                            st.success(f"✅ OpenAI model '{model_name}' configured and tested successfully!")
                        except Exception as test_error:
                            st.error(f"❌ OpenAI model test failed: {str(test_error)}")
                            st.session_state.model_adapter = None
                    except Exception as e:
                        st.error(f"Error configuring model: {str(e)}")
                else:
                    st.error("API key is required")
    
    elif model_type == "function":
        st.subheader("Mock Function Model")
        st.info("This creates a simple mock model for testing purposes.")
        
        if st.button("Configure Mock Model"):
            def mock_model(prompt: str) -> str:
                responses = {
                    "what is 2 + 3": "5",
                    "hello": "Hello! How can I help you?",
                    "test": "This is a test response."
                }
                
                prompt_lower = prompt.lower()
                for key, value in responses.items():
                    if key in prompt_lower:
                        return value
                
                return f"Mock response to: {prompt[:50]}..."
            
            st.session_state.model_adapter = create_model_adapter(
                "function",
                model_function=mock_model
            )
            st.success("Mock model configured successfully!")
    
    # Show current model status
    if st.session_state.model_adapter:
        st.markdown('<div class="status-success">✅ Model is configured and ready for evaluation</div>', unsafe_allow_html=True)

def run_evaluation():
    """Run the evaluation process"""
    st.markdown('<div class="main-header"><h1>🚀 Run Evaluation</h1><p>Execute benchmark evaluation with your configured model</p></div>', unsafe_allow_html=True)
    
    if not st.session_state.model_adapter:
        st.error("Please configure a model first")
        return
    
    if not st.session_state.custom_tasks:
        st.error("Please upload or create benchmark tasks first")
        return
    
    # Evaluation settings
    st.subheader("Evaluation Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_tasks = st.number_input(
            "Maximum tasks to evaluate",
            min_value=1,
            max_value=len(st.session_state.custom_tasks),
            value=min(10, len(st.session_state.custom_tasks)),
            help="Limit the number of tasks for faster evaluation"
        )
    
    with col2:
        evaluators = st.multiselect(
            "Select Evaluators",
            ["length", "safety", "coherence", "relevance", "accuracy"],
            default=["coherence", "relevance", "accuracy"],
            help="Choose which evaluators to use"
        )
    
    # Show current evaluator configuration
    st.info(f"**Current Evaluator Mode**: {st.session_state.evaluator_mode}")
    
    if st.button("Start Evaluation", type="primary"):
        if not evaluators:
            st.error("Please select at least one evaluator")
            return
        
        # Create a temporary framework with selected evaluators using current mode
        temp_framework = RealBenchFramework()
        
        # Get evaluators based on current mode
        # Note: LLM evaluators use GPT-OSS-20B internally, not the model being evaluated
        if st.session_state.evaluator_mode == "Heuristic (Fast)":
            available_evaluators = EvaluatorFactory.create_default_evaluators(use_llm=False)
        elif st.session_state.evaluator_mode == "LLM-Powered (Accurate)":
            # LLM evaluators use GPT-OSS-20B/HRM internally for evaluation reasoning
            available_evaluators = EvaluatorFactory.create_default_evaluators(
                use_llm=True, 
                evaluator_model_adapter=None  # Will use default HRM/GPT-OSS-20B
            )
        elif st.session_state.evaluator_mode == "Mixed (Balanced)":
            # Get llm_evaluator_types from session state or default
            llm_types = getattr(st.session_state, 'llm_evaluator_types', ["safety", "coherence", "relevance"])
            available_evaluators = EvaluatorFactory.create_mixed_evaluators(
                llm_types=llm_types,
                evaluator_model_adapter=None  # Will use default HRM/GPT-OSS-20B
            )
        
        # Register only selected evaluators
        for evaluator_name in evaluators:
            if evaluator_name in available_evaluators:
                temp_framework.register_evaluator(evaluator_name, available_evaluators[evaluator_name])
            elif evaluator_name == "accuracy":
                temp_framework.register_evaluator("accuracy", AccuracyEvaluator())
        
        # Select tasks to evaluate
        tasks_to_evaluate = st.session_state.custom_tasks[:max_tasks]
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Test model before evaluation
            status_text.text("Testing model availability...")
            test_response = st.session_state.model_adapter.generate("Test")
            
            # Run evaluation
            status_text.text("Starting evaluation...")
            
            results = temp_framework.evaluate_tasks(
                tasks_to_evaluate,
                st.session_state.model_adapter.generate
            )
            
            progress_bar.progress(100)
            status_text.text("Evaluation completed!")
            
            st.session_state.evaluation_results = results
            st.success(f"Successfully evaluated {len(results.task_results)} tasks!")
            
        except Exception as e:
            st.error(f"Error during evaluation: {str(e)}")
            status_text.text("Evaluation failed")
            
            # Provide helpful suggestions
            if "not available" in str(e).lower():
                st.info("💡 **Suggestions:**")
                st.info("- Try using 'gpt2' or 'distilgpt2' for HuggingFace models")
                st.info("- Check if the model name is correct")
                st.info("- Ensure transformers library is installed: `pip install transformers`")
                st.info("- Use the Mock Model for testing the framework")

def display_results():
    """Display evaluation results"""
    st.markdown('<div class="main-header"><h1>📊 Evaluation Results</h1><p>Comprehensive analysis of your model\'s performance</p></div>', unsafe_allow_html=True)
    
    if not st.session_state.evaluation_results:
        st.info("No evaluation results available. Please run an evaluation first.")
        return
    
    results = st.session_state.evaluation_results
    
    # Summary metrics
    st.subheader("Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Tasks", len(results.task_results))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Execution Time", f"{results.total_execution_time:.2f}s")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_time = results.total_execution_time / len(results.task_results) if results.task_results else 0
        st.metric("Avg Time/Task", f"{avg_time:.3f}s")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        # Calculate overall success rate (tasks with accuracy > 0.5)
        success_count = 0
        for task_result in results.task_results:
            if 'accuracy' in task_result.evaluator_results:
                accuracy = task_result.evaluator_results['accuracy'].metrics.get('accuracy', 0)
                if accuracy > 0.5:
                    success_count += 1
        
        success_rate = (success_count / len(results.task_results)) * 100 if results.task_results else 0
        st.metric("Success Rate", f"{success_rate:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Detailed results table
    st.subheader("Detailed Results")
    
    # Prepare data for table
    table_data = []
    for task_result in results.task_results:
        row = {
            'Task ID': task_result.task.task_id,
            'Prompt': task_result.task.prompt[:100] + "..." if len(task_result.task.prompt) > 100 else task_result.task.prompt,
            'Response': task_result.response[:100] + "..." if len(task_result.response) > 100 else task_result.response,
            'Time (s)': f"{task_result.execution_time:.3f}"
        }
        
        # Add evaluator scores with better column names
        for evaluator_name, evaluator_result in task_result.evaluator_results.items():
            if evaluator_name == 'safety':
                # For safety, only use the main safety score
                if 'safety_score' in evaluator_result.metrics:
                    row['Safety'] = f"{evaluator_result.metrics['safety_score']:.3f}"
                elif 'safety' in evaluator_result.metrics:
                    row['Safety'] = f"{evaluator_result.metrics['safety']:.3f}"
                else:
                    # Use the first available metric if neither exists
                    first_metric = next(iter(evaluator_result.metrics.values()))
                    row['Safety'] = f"{first_metric:.3f}"
            else:
                # For other evaluators, use cleaner column names
                for metric_name, score in evaluator_result.metrics.items():
                    if evaluator_name == 'length':
                        column_name = 'Length'
                    elif evaluator_name == 'coherence':
                        column_name = 'Coherence'
                    elif evaluator_name == 'relevance':
                        column_name = 'Relevance'
                    elif evaluator_name == 'accuracy':
                        column_name = 'Accuracy'
                    else:
                        column_name = evaluator_name.title()
                    
                    row[column_name] = f"{score:.3f}"
                    break  # Only take the first metric for each evaluator
        
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    
    # Style the dataframe with better readability
    def color_scores(val):
        """Color code scores with better contrast"""
        try:
            score = float(val)
            if score >= 0.8:
                return 'background-color: #e8f5e8; color: #2d5a2d; font-weight: bold'  # Light green with dark text
            elif score >= 0.6:
                return 'background-color: #fff8e1; color: #8a6914; font-weight: bold'  # Light yellow with dark text
            elif score >= 0.4:
                return 'background-color: #ffebee; color: #c62828; font-weight: bold'  # Light red with dark text
            else:
                return 'background-color: #ffcdd2; color: #b71c1c; font-weight: bold'  # Darker red
        except:
            return 'color: #333333'  # Dark text for non-numeric values
    
    # Apply styling to score columns
    score_columns = [col for col in df.columns if col in ['Safety', 'Length', 'Coherence', 'Relevance', 'Accuracy'] or (col not in ['Task ID', 'Prompt', 'Response', 'Time (s)'] and any(char.isdigit() for char in str(df[col].iloc[0]) if len(df) > 0))]
    
    if score_columns:
        styled_df = df.style.applymap(color_scores, subset=score_columns).set_properties(
            **{'text-align': 'center', 'font-size': '14px'}, subset=score_columns
        ).set_properties(
            **{'background-color': '#f8f9fa', 'color': '#333333'}, 
            subset=[col for col in df.columns if col not in score_columns]
        ).set_table_styles([
            {'selector': 'th', 'props': [('background-color', '#667eea'), ('color', 'white'), ('font-weight', 'bold')]}
        ])
        st.dataframe(styled_df, use_container_width=True, height=400)
    else:
        st.dataframe(df.style.set_properties(**{'background-color': '#f8f9fa', 'color': '#333333'}).set_table_styles([
            {'selector': 'th', 'props': [('background-color', '#667eea'), ('color', 'white'), ('font-weight', 'bold')]}
        ]), use_container_width=True, height=400)
    
    # Enhanced score visualization
    if score_columns:
        st.subheader("📈 Performance Analysis")
        
        # Create tabs for different visualizations
        viz_tab1, viz_tab2, viz_tab3 = st.tabs(["📊 Score Overview", "📈 Performance Trends", "🎯 Evaluator Breakdown"])
        
        with viz_tab1:
            # Overall performance summary
            st.write("**Overall Performance Summary**")
            
            # Calculate average scores for each evaluator
            evaluator_averages = {}
            
            for col in score_columns:
                if col in ['Safety', 'Length', 'Coherence', 'Relevance', 'Accuracy']:
                    scores = [float(df[col].iloc[i]) for i in range(len(df))]
                    evaluator_averages[col] = sum(scores) / len(scores) if scores else 0
            
            # Create a horizontal bar chart for evaluator averages
            if evaluator_averages:
                avg_df = pd.DataFrame(list(evaluator_averages.items()), columns=['Evaluator', 'Average Score'])
                avg_df = avg_df.sort_values('Average Score', ascending=True)
                
                import plotly.express as px
                fig = px.bar(avg_df, x='Average Score', y='Evaluator', orientation='h',
                           title='Average Performance by Evaluator',
                           color='Average Score',
                           color_continuous_scale='RdYlGn',
                           range_color=[0, 1])
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        with viz_tab2:
            # Performance trends across tasks
            st.write("**Performance Across Tasks**")
            
            # Create line chart showing scores across tasks
            if len(df) > 1:
                trend_data = []
                for i, row in df.iterrows():
                    for col in score_columns:
                        if col in ['Safety', 'Length', 'Coherence', 'Relevance', 'Accuracy']:
                            trend_data.append({
                                'Task': i + 1,
                                'Score': float(row[col]),
                                'Evaluator': col,
                                'Metric': col
                            })
                
                trend_df = pd.DataFrame(trend_data)
                
                # Group by evaluator for cleaner visualization
                evaluators = set(trend_df['Evaluator'].unique())
                for evaluator in evaluators:
                    eval_data = trend_df[trend_df['Evaluator'] == evaluator]
                    if not eval_data.empty:
                        fig = px.line(eval_data, x='Task', y='Score', color='Metric',
                                    title=f'{evaluator} Performance Across Tasks',
                                    markers=True)
                        fig.update_layout(height=300, yaxis_range=[0, 1])
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Need multiple tasks to show performance trends.")
        
        with viz_tab3:
            # Detailed breakdown by evaluator
            st.write("**Detailed Evaluator Breakdown**")
            
            # Create columns for metrics display
            if score_columns:
                eval_cols = st.columns(len(score_columns))
                
                for idx, col in enumerate(score_columns):
                    if col in ['Safety', 'Length', 'Coherence', 'Relevance', 'Accuracy']:
                        scores = [float(df[col].iloc[i]) for i in range(len(df))]
                        avg_score = sum(scores) / len(scores) if scores else 0
                        
                        with eval_cols[idx]:
                            st.metric(
                                label=col,
                                value=f"{avg_score:.3f}",
                                delta=f"{(avg_score - 0.5):.3f}" if avg_score != 0.5 else None
                            )
                
                # Distribution histograms for each evaluator
                for col in score_columns:
                    if col in ['Safety', 'Length', 'Coherence', 'Relevance', 'Accuracy']:
                        scores = [float(df[col].iloc[i]) for i in range(len(df))]
                        
                        fig = px.histogram(x=scores, nbins=10, 
                                         title=f'{col} Score Distribution',
                                         labels={'x': 'Score', 'y': 'Count'})
                        fig.update_layout(height=250, xaxis_range=[0, 1])
                        st.plotly_chart(fig, use_container_width=True)
    
    # Export results
    st.subheader("Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Download as CSV"):
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"evaluation_results_{int(time.time())}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Download as JSON"):
            # Convert results to JSON format
            json_data = []
            for task_result in results.task_results:
                json_item = {
                    'task_id': task_result.task.task_id,
                    'prompt': task_result.task.prompt,
                    'response': task_result.response,
                    'execution_time': task_result.execution_time,
                    'scores': {}
                }
                
                for evaluator_name, evaluator_result in task_result.evaluator_results.items():
                    json_item['scores'][evaluator_name] = evaluator_result.metrics
                
                json_data.append(json_item)
            
            json_str = json.dumps(json_data, indent=2)
            st.download_button(
                label="Download JSON",
                data=json_str,
                file_name=f"evaluation_results_{int(time.time())}.json",
                mime="application/json"
            )

def main():
    """Main application"""
    initialize_session_state()
    
    # Sidebar navigation
    st.sidebar.title("RealBenchFramework")
    st.sidebar.markdown("---")
    
    # Evaluator Configuration
    st.sidebar.subheader("📊 Evaluator Configuration")
    evaluator_mode = st.sidebar.radio(
        "Evaluator Type",
        ["Heuristic (Fast)", "LLM-Powered (Accurate)", "Mixed (Balanced)"],
        help="Choose evaluator backend:\n• Heuristic: Fast pattern-based evaluation\n• LLM-Powered: Sophisticated reasoning with GPT-OSS-20B\n• Mixed: LLM for complex metrics, heuristic for simple ones"
    )

    if evaluator_mode == "Mixed (Balanced)":
        llm_evaluator_types = st.sidebar.multiselect(
            "Use LLM for:",
            ["safety", "coherence", "relevance", "accuracy", "length"],
            default=["safety", "coherence", "relevance"],
            help="Select which evaluators should use LLM reasoning"
        )
        st.session_state.llm_evaluator_types = llm_evaluator_types
    else:
        st.session_state.llm_evaluator_types = []
    
    # Update evaluators if mode changed
    # Note: LLM evaluators don't need the model being evaluated - they use GPT-OSS-20B internally
    if evaluator_mode != st.session_state.evaluator_mode:
        update_evaluators(evaluator_mode, st.session_state.llm_evaluator_types)
    
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["📁 Upload Benchmark", "🤖 Configure Model", "🚀 Run Evaluation", "📊 View Results"]
    )
    
    # Main content - only show title if not on a page with custom header
    if page not in ["📁 Upload Benchmark", "🤖 Configure Model", "🚀 Run Evaluation", "📊 View Results"]:
        st.markdown('<div class="main-header"><h1>🧪 RealBenchFramework</h1><p>A modular, extensible evaluation framework for benchmarking AI models</p></div>', unsafe_allow_html=True)
    
    if page == "📁 Upload Benchmark":
        upload_custom_benchmark()
    elif page == "🤖 Configure Model":
        configure_model()
    elif page == "🚀 Run Evaluation":
        run_evaluation()
    elif page == "📊 View Results":
        display_results()
    
    # Sidebar status
    st.sidebar.markdown("---")
    st.sidebar.subheader("Status")
    
    # Tasks status
    task_count = len(st.session_state.custom_tasks)
    if task_count > 0:
        st.sidebar.markdown(f'<div class="status-success">✅ {task_count} tasks loaded</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-warning">⚠️ No tasks loaded</div>', unsafe_allow_html=True)
    
    # Model status
    if st.session_state.model_adapter:
        st.sidebar.markdown('<div class="status-success">✅ Model configured</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-warning">⚠️ No model configured</div>', unsafe_allow_html=True)
    
    # Results status
    if st.session_state.evaluation_results:
        result_count = len(st.session_state.evaluation_results.task_results)
        st.sidebar.markdown(f'<div class="status-success">✅ {result_count} results available</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-warning">ℹ️ No results yet</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
