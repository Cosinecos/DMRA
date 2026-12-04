"""Translate historical experiment identifiers and architecture metadata on load."""

_NAMES = {
    "integrated_shared_kv": "dmra",
    "PSRAG_IntegratedSharedKV_Model": "DMRA",
    "MadridIntegratedSharedKVPSRAG": "MadridDMRA",
    "PSRAG_REFINE_V6_STANDARD_GCN_DYN_FRETS_LORA_TREND_QKNORM_WEEK_SHARED_KV_GCN_ADAPTER_LORA": "DMRA",
    "PSRAG_REFINE_V6_STANDARD_GCN_DYN_FRETS_LORA_TREND_QKNORM_WEEK_SHARED_KV_GCN_ADAPTER_LORA_MADRID_MMD": "DMRA",
    "qknorm_new_week_embeddings_shared_key_value_gcn_adapter_annual_lora": "qknorm_new_week_embeddings_pattern_bank_gcn_adapter_annual_lora",
    "L2_query_and_shared_bank_Key_only_Value_unnormalized": "L2_query_and_pattern_bank_keys_unnormalized_values",
    "original_shared_bank_preserve_rng": "original_pattern_bank_preserve_rng",
    "same_shared_Key_Value_bank_trainable_every_task": "pattern_bank_trainable_every_task",
    "shared_bank_used_for_both_Key_and_Value": "pattern_bank_used_for_keys_and_values",
}


def canonical_metadata(metadata):
    if isinstance(metadata, dict):
        result = {key: canonical_metadata(value) for key, value in metadata.items()}
        if "bank_shared_key_value_shape" in result:
            shape = result.pop("bank_shared_key_value_shape")
            if "pattern_bank_shape" in result and result["pattern_bank_shape"] != shape:
                raise ValueError("Conflicting pattern bank shapes in checkpoint metadata")
            result["pattern_bank_shape"] = shape
        return result
    if isinstance(metadata, str):
        return _NAMES.get(metadata, metadata)
    return metadata
