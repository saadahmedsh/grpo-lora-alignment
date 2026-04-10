"""
Basic import tests for Zero-Critic RAG Alignment.
"""

def test_imports() -> None:
    """
    Test that all modules can be imported without errors.
    """
    import zero_critic_rag_alignment.data_pipeline
    import zero_critic_rag_alignment.math_ops
    import zero_critic_rag_alignment.policy
    import zero_critic_rag_alignment.trainer
    import zero_critic_rag_alignment.verifier

    assert True
