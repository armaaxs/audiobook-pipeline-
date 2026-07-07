import json
from io import StringIO

import pytest

from audiobook_pipeline.exceptions import ProviderError
from audiobook_pipeline.llm_openrouter import (
    CAST_VERIFIER_PROMPT,
    SEGMENT_STYLE_SYSTEM_PROMPT,
    OpenRouterSegmenter,
    assignment_request_schema,
    cast_request_schema,
    merge_casts,
    parse_assignment_content,
    parse_cast_content,
    parse_verified_cast_content,
    parse_style_content,
    parse_streaming_assignment_response,
    style_request_schema,
)
from audiobook_pipeline.models import (
    BookCast,
    CastCharacter,
    ChapterText,
    Segment,
    SegmentKind,
    SegmentationResult,
    Speaker,
)


def test_parse_cast_content_repairs_mojibake_and_validates_narrator() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Ch\u00c3\u00aane Speaker",
                    "aliases": ["Speaker"],
                    "description": "Warm narrator\u00e2\u0080\u0099s voice.",
                },
            ]
        }
    )

    assert result.characters[1].name == "Chêne Speaker"
    assert result.characters[1].description == "Warm narrator’s voice."


def test_parse_cast_content_ignores_accidental_schema_version() -> None:
    result = parse_cast_content(
        {
            "schema_version": "1.0",
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                }
            ],
        }
    )

    assert result.characters[0].name == "Narrator"


def test_parse_verified_cast_content_accepts_book_cast_manifest_json() -> None:
    result = parse_verified_cast_content(
        {
            "schema_version": "1.0",
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Elizabeth Bennet",
                    "aliases": ["Lizzy"],
                    "description": "Young adult English female voice, bright and articulate.",
                },
            ],
        }
    )

    assert result.characters[1].name == "Elizabeth Bennet"


def test_cast_verifier_payload_uses_exact_prompt_and_book_cast_schema() -> None:
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            )
        ]
    )
    segmenter = OpenRouterSegmenter(api_key="test-key", model="deepseek/deepseek-v4-pro")

    payload = segmenter._cast_verifier_payload(cast)  # noqa: SLF001

    assert payload["model"] == "deepseek/deepseek-v4-pro"
    assert payload["messages"][0]["content"].startswith(f"{CAST_VERIFIER_PROMPT}\n\n")
    assert payload["response_format"]["json_schema"]["name"] == "verified_book_cast"
    assert "schema_version" in payload["response_format"]["json_schema"]["schema"]["properties"]


def test_parse_cast_content_preserves_ambiguous_aliases_for_verification() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "M. Krempe",
                    "aliases": ["the professor", "Krempe"],
                    "description": "Older German-Swiss male voice, harsh and dismissive.",
                },
                {
                    "name": "M. Waldman",
                    "aliases": ["the professor", "Waldman"],
                    "description": "Older German-Swiss male voice, warm and authoritative.",
                },
            ]
        }
    )

    aliases_by_name = {character.name: character.aliases for character in result.characters}
    assert aliases_by_name["M. Krempe"] == ["the professor", "Krempe"]
    assert aliases_by_name["M. Waldman"] == ["the professor", "Waldman"]


def test_parse_cast_content_allows_alias_that_matches_another_character_name() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Jew (theatre manager)",
                    "aliases": ["the Jew"],
                    "description": "Older male voice, nasal and theatrical.",
                },
                {
                    "name": "Theatre Manager",
                    "aliases": ["Jew (theatre manager)"],
                    "description": "Adult male voice, brisk and practical.",
                },
            ]
        }
    )

    aliases_by_name = {character.name: character.aliases for character in result.characters}
    assert aliases_by_name["Theatre Manager"] == ["Jew (theatre manager)"]


def test_parse_cast_content_merges_duplicate_character_names() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Sibyl Vane",
                    "aliases": ["Sibyl"],
                    "description": "Young English female voice, delicate and expressive.",
                },
                {
                    "name": "Sibyl Vane",
                    "aliases": ["Miss Vane"],
                    "description": "Young English female voice, soft and bright.",
                },
            ]
        }
    )

    matches = [character for character in result.characters if character.name == "Sibyl Vane"]
    assert len(matches) == 1
    assert matches[0].aliases == ["Sibyl", "Miss Vane"]


def test_parse_cast_content_promotes_conflicting_titled_aliases() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Miss Caroline Bingley",
                    "aliases": ["Caroline", "Miss Bingley", "Mr. Charles Bingley", "Bingley", "Charles"],
                    "description": "Young adult female voice, polished and sharp.",
                },
                {
                    "name": "Mrs. Louisa Hurst",
                    "aliases": ["Louisa", "Mr. Hurst"],
                    "description": "Young adult female voice, refined and cool.",
                },
            ]
        }
    )

    aliases_by_name = {character.name: character.aliases for character in result.characters}
    assert aliases_by_name["Miss Caroline Bingley"] == ["Caroline", "Miss Bingley", "Bingley"]
    assert aliases_by_name["Mrs. Louisa Hurst"] == ["Louisa"]
    assert aliases_by_name["Mr. Charles Bingley"] == ["Charles Bingley", "Charles", "Bingley", "Mr. Bingley"]
    assert aliases_by_name["Mr. Hurst"] == ["Hurst"]


def test_parse_cast_content_promotes_titled_alias_from_untitled_character() -> None:
    result = parse_cast_content(
        {
            "characters": [
                {
                    "name": "Narrator",
                    "aliases": [],
                    "description": "Clear adult narration voice.",
                },
                {
                    "name": "Caroline Bingley",
                    "aliases": ["Miss Bingley", "Mr. Bingley", "Charles"],
                    "description": "Young adult female voice, polished and sharp.",
                },
            ]
        }
    )

    aliases_by_name = {character.name: character.aliases for character in result.characters}
    assert aliases_by_name["Caroline Bingley"] == ["Miss Bingley"]
    assert aliases_by_name["Mr. Bingley"] == ["Bingley", "Charles"]


def test_merge_casts_preserves_existing_characters() -> None:
    existing = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor"],
                description="Young Swiss-French male voice.",
            ),
        ]
    )
    proposed = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="Elizabeth",
                aliases=[],
                description="Young woman with a warm gentle voice.",
            ),
        ]
    )

    result = merge_casts(existing, proposed)

    assert [character.name for character in result.characters] == [
        "Narrator",
        "Victor Frankenstein",
        "Elizabeth",
    ]


def test_merge_casts_matches_title_variants() -> None:
    existing = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="M. Krempe",
                aliases=["Krempe"],
                description="Older German-Swiss male voice.",
            ),
        ]
    )
    proposed = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="Mr. Krempe",
                aliases=[],
                description="Older German-Swiss male voice.",
            ),
        ]
    )

    result = merge_casts(existing, proposed)

    assert [character.name for character in result.characters] == ["Narrator", "M. Krempe"]
    assert "Mr. Krempe" in result.characters[1].aliases


def test_merge_casts_does_not_merge_conflicting_titled_surname_characters() -> None:
    existing = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="Mr. Bingley",
                aliases=["Bingley"],
                description="Young adult male voice, warm and animated.",
            ),
        ]
    )
    proposed = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Clear adult narrator voice.",
            ),
            CastCharacter(
                name="Miss Bingley",
                aliases=["Caroline", "Bingley"],
                description="Young adult female voice, polished and sharp.",
            ),
        ]
    )

    result = merge_casts(existing, proposed)

    assert [character.name for character in result.characters] == [
        "Narrator",
        "Mr. Bingley",
        "Miss Bingley",
    ]


def test_parse_assignment_content_accepts_optional_unknown() -> None:
    result = parse_assignment_content(
        {
            "assignments": [
                {"atom_id": "a00000", "speaker": "Narrator", "unknown": True},
                {"atom_id": "a00001", "speaker": "Victor Frankenstein"},
            ]
        }
    )

    assert result.assignments[0].unknown is True
    assert result.assignments[1].unknown is False


def test_parse_style_content_accepts_segment_style_instructions() -> None:
    result = parse_style_content(
        {
            "segment_styles": [
                {
                    "segment_id": "s00000",
                    "style_instruction": "Whisper with restrained fear.",
                }
            ]
        }
    )

    assert result.segment_styles[0].style_instruction == "Whisper with restrained fear."


def test_style_payload_uses_segment_style_prompt_and_schema() -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    segmentation = _style_test_segmentation()
    segmenter = OpenRouterSegmenter(api_key="test-key", model="test-model")

    payload = segmenter._style_payload(chapter, segmentation)  # noqa: SLF001

    assert payload["messages"][0]["content"] == SEGMENT_STYLE_SYSTEM_PROMPT
    assert payload["response_format"]["json_schema"]["name"] == "segment_styles"
    assert payload["response_format"]["json_schema"]["schema"] == style_request_schema()
    assert "Approved ordered segments JSON" in payload["messages"][1]["content"]


def test_non_streaming_openrouter_request_adds_json_guardrails(monkeypatch) -> None:  # noqa: ANN001
    captured: dict[str, object] = {}

    class Response:
        status_code = 200
        text = ""

        def json(self):  # noqa: ANN001
            return {"choices": [{"message": {"content": "{}"}}]}

    def fake_post(url, headers, json, timeout):  # noqa: ANN001
        captured["json"] = json
        return Response()

    monkeypatch.setattr("audiobook_pipeline.llm_openrouter.requests.post", fake_post)
    payload = {
        "model": "test-model",
        "messages": [],
        "provider": {"order": ["test-provider"]},
        "response_format": {"type": "json_schema"},
    }
    segmenter = OpenRouterSegmenter(api_key="test-key")

    assert segmenter._request_content(payload) == "{}"  # noqa: SLF001

    request_payload = captured["json"]
    assert request_payload["provider"] == {
        "order": ["test-provider"],
        "require_parameters": True,
    }
    assert request_payload["temperature"] == 0
    assert request_payload["plugins"] == [{"id": "response-healing"}]
    assert payload["provider"] == {"order": ["test-provider"]}


def test_streaming_openrouter_request_omits_response_healing(monkeypatch) -> None:  # noqa: ANN001
    captured: dict[str, object] = {}

    class Response:
        status_code = 200
        text = ""

        def iter_lines(self, decode_unicode):  # noqa: ANN001
            return iter(
                [
                    'data: {"choices":[{"delta":{"content":"{}"}}]}',
                    "data: [DONE]",
                ]
            )

    def fake_post(url, headers, json, timeout, stream):  # noqa: ANN001
        captured["json"] = json
        captured["stream"] = stream
        return Response()

    monkeypatch.setattr("audiobook_pipeline.llm_openrouter.requests.post", fake_post)
    output = StringIO()
    segmenter = OpenRouterSegmenter(api_key="test-key", output_stream=output)

    content = segmenter._stream_content(  # noqa: SLF001
        {
            "model": "test-model",
            "messages": [],
            "plugins": [{"id": "response-healing"}, {"id": "web"}],
            "response_format": {"type": "json_schema"},
        }
    )

    request_payload = captured["json"]
    assert content == "{}"
    assert request_payload["provider"] == {"require_parameters": True}
    assert request_payload["temperature"] == 0
    assert request_payload["stream"] is True
    assert request_payload["plugins"] == [{"id": "web"}]
    assert captured["stream"] is True


def test_style_request_retries_when_segment_id_is_missing() -> None:
    class RetryStyleSegmenter(OpenRouterSegmenter):
        def __init__(self) -> None:
            self.calls = 0
            self.progress = None
            self.model = "test-model"

        def _request_content(self, payload):  # noqa: ANN001
            self.calls += 1
            if self.calls == 1:
                return json.dumps(
                    {
                        "segment_styles": [
                            {
                                "segment_id": "s00000",
                                "style_instruction": "Calm narration.",
                            }
                        ]
                    }
                )
            return json.dumps(
                {
                    "segment_styles": [
                        {
                            "segment_id": "s00000",
                            "style_instruction": "Calm narration.",
                        },
                        {
                            "segment_id": "s00001",
                            "style_instruction": "Quietly urgent dialogue.",
                        },
                    ]
                }
            )

    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    segmenter = RetryStyleSegmenter()

    result = segmenter.style_segments(chapter, _style_test_segmentation())

    assert segmenter.calls == 2
    assert result.segment_styles[1].style_instruction == "Quietly urgent dialogue."


def test_parse_streaming_assignment_response_streams_visible_json_only() -> None:
    content = json.dumps({"assignments": [{"atom_id": "a00000", "speaker": "Narrator"}]})
    stream = StringIO()
    lines = [
        ": OPENROUTER PROCESSING",
        'data: {"choices":[{"delta":{"reasoning":"not visible content"}}]}',
        f'data: {json.dumps({"choices": [{"delta": {"content": content[:20]}}]})}',
        "event: ping",
        f'data: {json.dumps({"choices": [{"delta": {"content": content[20:]}}]})}',
        "data: [DONE]",
    ]

    result = parse_streaming_assignment_response(lines, stream)

    assert result.assignments[0].speaker == "Narrator"
    assert stream.getvalue() == f"{content}\n"


def test_parse_streaming_assignment_skips_malformed_reasoning_only_event() -> None:
    content = json.dumps({"assignments": [{"atom_id": "a00000", "speaker": "Narrator"}]})
    stream = StringIO()
    lines = [
        'data: {"id":"gen","choices":[{"delta":{"content":"","role":"assistant","reasoning":"å',
        f'data: {json.dumps({"choices": [{"delta": {"content": content}}]})}',
        "data: [DONE]",
    ]

    result = parse_streaming_assignment_response(lines, stream)

    assert result.assignments[0].atom_id == "a00000"
    assert stream.getvalue() == f"{content}\n"


def test_parse_streaming_assignment_rejects_malformed_visible_content_event() -> None:
    stream = StringIO()
    lines = [
        'data: {"choices":[{"delta":{"content":"unterminated',
        "data: [DONE]",
    ]

    with pytest.raises(ProviderError, match="malformed visible content"):
        parse_streaming_assignment_response(lines, stream)


def test_assignment_schema_is_minimal() -> None:
    schema = assignment_request_schema()

    item_schema = schema["properties"]["assignments"]["items"]
    assert schema["required"] == ["assignments"]
    assert item_schema["required"] == ["atom_id", "speaker"]
    assert set(item_schema["properties"]) == {"atom_id", "speaker", "unknown"}


def test_style_schema_is_minimal() -> None:
    schema = style_request_schema()

    item_schema = schema["properties"]["segment_styles"]["items"]
    assert schema["required"] == ["segment_styles"]
    assert item_schema["required"] == ["segment_id", "style_instruction"]
    assert set(item_schema["properties"]) == {"segment_id", "style_instruction"}


def test_cast_schema_omits_internal_segmentation_boilerplate() -> None:
    schema = cast_request_schema()

    assert schema["required"] == ["characters"]
    assert "schema_version" not in schema["properties"]


def test_cast_request_retries_once_after_malformed_json() -> None:
    class RetrySegmenter(OpenRouterSegmenter):
        def __init__(self) -> None:
            self.calls = 0
            self.progress = None
            self.model = "test-model"

        def _request_content(self, payload):  # noqa: ANN001
            self.calls += 1
            if self.calls < 3:
                return '{"characters": ['
            return json.dumps(
                {
                    "characters": [
                        {
                            "name": "Narrator",
                            "aliases": [],
                            "description": "Clear adult narrator voice.",
                        }
                    ]
                }
            )

    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    segmenter = RetrySegmenter()

    cast = segmenter.discover_cast([chapter])

    assert segmenter.calls == 3
    assert cast.characters[0].name == "Narrator"


def _style_test_segmentation() -> SegmentationResult:
    return SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                aliases=[],
                is_narrator=True,
                voice_description="Clear narrator voice.",
            ),
            Speaker(
                speaker_id="dorian-gray",
                display_name="Dorian Gray",
                aliases=[],
                voice_description="Young adult male voice.",
            ),
        ],
        segments=[
            Segment(
                segment_id="s00000",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="He whispered,",
            ),
            Segment(
                segment_id="s00001",
                order=1,
                speaker_id="dorian-gray",
                kind=SegmentKind.DIALOGUE,
                text='"Do not tell him."',
            ),
        ],
    )
