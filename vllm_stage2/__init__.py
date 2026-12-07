"""Optional vLLM adapter. Importing this package does not import vLLM or torch."""


def register():
    """vLLM general-plugin hook, safe to call in each spawned worker."""
    from vllm import ModelRegistry

    architecture = "HdcBertForSequenceClassification"
    if architecture not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            architecture,
            "vllm_stage2.model:HdcBertForSequenceClassification",
        )
