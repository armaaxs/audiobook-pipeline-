from audiobook_pipeline.llm_openrouter import segmentation_request_schema


def test_openrouter_schema_omits_internal_schema_version_boilerplate() -> None:
    schema = segmentation_request_schema()

    assert schema["required"] == ["assignments"]
    assert schema["additionalProperties"] is False
    assert "segments" not in schema["properties"]
    assert "voices" not in schema["properties"]
    assert "schema_version" not in schema["properties"]
    assert "narrator_speaker_id" not in schema["properties"]
