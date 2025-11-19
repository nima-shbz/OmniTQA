"""
Utility functions for table QA evaluation.

This module contains evaluation metrics and helper functions for comparing
model predictions with ground truth answers.

Functions:
    exact_match: Check if prediction exactly matches ground truth
    partial_match: Check if prediction partially matches ground truth
    llm_judge: Use LLM to judge semantic equivalence between prediction and ground truth

Usage:
    from utils import exact_match, partial_match, llm_judge
    
    # Exact match evaluation
    is_correct = exact_match(ground_truth="42", prediction="42")
    
    # Partial match evaluation (useful for list/string answers)
    has_overlap = partial_match(ground_truth="hello world", prediction="hello")
    
    # LLM-based semantic evaluation
    result = llm_judge(ground_truth="42", prediction="forty-two", model="gpt-5-mini-2025-08-07")
    print(result['judgment'])  # 'CORRECT' or 'INCORRECT'
"""

import os
import json
from typing import Any, Dict, Optional


def exact_match(ground_truth: Any, prediction: Any) -> bool:
    """
    Check if prediction exactly matches ground truth.
    
    Args:
        ground_truth: The ground truth answer
        prediction: The predicted answer
        
    Returns:
        bool: True if prediction exactly matches ground truth
    """
    return ground_truth == prediction


def partial_match(ground_truth: Any, prediction: Any) -> bool:
    """
    Check if prediction partially matches ground truth.
    For lists/tuples: check if any element matches
    For strings: check if one contains the other
    
    Args:
        ground_truth: The ground truth answer
        prediction: The predicted answer
        
    Returns:
        bool: True if prediction partially matches ground truth
    """
    # Handle None cases
    if ground_truth is None or prediction is None:
        return False
    
    # Convert to comparable types
    gt_str = str(ground_truth).lower()
    pred_str = str(prediction).lower()
    
    # Check if lists/tuples
    if isinstance(prediction, (list, tuple)) and isinstance(ground_truth, (list, tuple)):
        # Check if there's any overlap
        gt_set = set(str(x).lower() for x in ground_truth)
        pred_set = set(str(x).lower() for x in prediction)
        return len(gt_set & pred_set) > 0
    
    # Check string containment
    return gt_str in pred_str or pred_str in gt_str


def llm_judge(
    ground_truth: Any, 
    prediction: Any, 
    model: str = "gpt-5-mini-2025-08-07", 
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Use LLM to judge if prediction is semantically equivalent to ground truth.
    
    Args:
        ground_truth: The ground truth answer
        prediction: The predicted answer
        model: Model name to use for judging (default: gpt-5-mini-2025-08-07)
        api_key: Optional API key (will use environment variable if not provided)
        
    Returns:
        Dict with:
            - 'judgment': 'CORRECT', 'INCORRECT', or 'ERROR'
            - 'raw_response': The raw LLM response
            - 'error': Error message if judgment failed (optional)
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY_BETA")
    if not api_key:
        return {"judgment": "ERROR", "error": "No API key found"}
    
    judge_prompt = f"""You are an expert in evaluating question answering results.
[Ground-truth Answer] {ground_truth}
[Model Prediction] {prediction}
Is the prediction semantically equivalent to the ground-truth answer?
Please respond with only one word: "CORRECT" or "INCORRECT"."""
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        # Use Responses API instead of Chat Completions
        response = client.responses.create(
            model=model,
            input=judge_prompt,
            store=False  # Disable storage for stateless operation
        )
        
        raw_response = response.output_text.strip()
        
        # Extract CORRECT or INCORRECT from response
        if "CORRECT" in raw_response.upper() and "INCORRECT" not in raw_response.upper():
            judgment = "CORRECT"
        elif "INCORRECT" in raw_response.upper():
            judgment = "INCORRECT"
        else:
            judgment = raw_response  # Return as-is if unclear
        
        return {
            "judgment": judgment,
            "raw_response": raw_response
        }
        
    except Exception as e:
        return {
            "judgment": "ERROR",
            "error": str(e),
            "raw_response": None
        }
