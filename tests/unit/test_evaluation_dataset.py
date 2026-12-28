from __future__ import annotations

import json
import uuid

import pytest

from ragforge.core.errors import AppValidationError, NotFoundError
from ragforge.evaluation.dataset import load_dataset_by_name, load_dataset_file


def _sample(**overrides):
    base = {
        "id": "q1",
        "question": "What does retrieval use?",
        "expected_answer": "pgvector.",
        "relevant_document_filenames": ["guide.txt"],
    }
    base.update(overrides)
    return base


def _write_json(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _payload(**overrides):
    base = {
        "name": "mini",
        "version": "1.2.3",
        "description": "tiny dataset",
        "samples": [_sample()],
    }
    base.update(overrides)
    return base


def test_load_json_dataset_preserves_version_labels_and_summary(tmp_path) -> None:
    chunk_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    payload = _payload(
        metadata={"owner": "tests"},
        samples=[
            _sample(),
            {
                "id": "q2",
                "question": "  Find chunk labels  ",
                "relevant_chunk_ids": [str(chunk_id)],
                "metadata": {"split": "dev"},
            },
            {
                "id": "q3",
                "question": "Find document ids",
                "expected_answer": "Doc answer.",
                "relevant_document_ids": [str(doc_id)],
            },
        ],
    )
    path = tmp_path / "mini.json"
    _write_json(path, payload)

    dataset = load_dataset_file(path, max_queries=10)

    assert dataset.name == "mini"
    assert dataset.version == "1.2.3"
    assert dataset.description == "tiny dataset"
    assert dataset.source_format == "json"
    assert dataset.metadata == {"owner": "tests"}
    assert len(dataset.sha256) == 64
    assert len(dataset.samples) == 3

    first, second, third = dataset.samples
    assert first.id == "q1"
    assert first.label_mode == "document"
    assert first.document_label_field() == "filename"
    assert first.relevant_keys() == ("guide.txt",)
    assert first.expected_answer == "pgvector."

    assert second.question == "Find chunk labels"
    assert second.expected_answer == ""
    assert second.label_mode == "chunk"
    assert second.document_label_field() is None
    assert second.relevant_keys() == (str(chunk_id),)
    assert second.metadata == {"split": "dev"}

    assert third.label_mode == "document"
    assert third.document_label_field() == "document_id"
    assert third.relevant_keys() == (str(doc_id),)

    summary = dataset.summary()
    assert summary["name"] == "mini"
    assert summary["version"] == "1.2.3"
    assert summary["sample_count"] == 3
    assert summary["sha256"] == dataset.sha256


def test_load_jsonl_dataset_derives_name_and_content_hash_version(tmp_path) -> None:
    lines = [
        json.dumps(_sample(id="a")),
        "",
        json.dumps(
            _sample(id="b", question="Second question", relevant_document_filenames=["b.txt"])
        ),
        "   ",
    ]
    path = tmp_path / "jsonlset.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")

    dataset = load_dataset_file(path, max_queries=5)

    assert dataset.name == "jsonlset"
    assert dataset.version.startswith("sha256:")
    assert len(dataset.version) == len("sha256:") + 16
    assert dataset.source_format == "jsonl"
    assert [sample.id for sample in dataset.samples] == ["a", "b"]
    # Same bytes produce the same version; changed content changes the version.
    again = load_dataset_file(path, max_queries=5)
    assert again.version == dataset.version
    path.write_text(path.read_text(encoding="utf-8") + "\n" + json.dumps(_sample(id="c")), "utf-8")
    changed = load_dataset_file(path, max_queries=5)
    assert changed.version != dataset.version


def test_load_by_name_resolves_inside_directory_only(tmp_path) -> None:
    _write_json(tmp_path / "mini.json", _payload())
    dataset = load_dataset_by_name("mini", directory=tmp_path, max_queries=5)
    assert dataset.name == "mini"

    with pytest.raises(NotFoundError):
        load_dataset_by_name("missing", directory=tmp_path, max_queries=5)
    with pytest.raises(NotFoundError):
        load_dataset_by_name("x.json", directory=tmp_path, max_queries=5)
    for bad_name in ("../mini", "sub/mini", "..", "bad name", "", "a\\b", ".hidden"):
        with pytest.raises(AppValidationError):
            load_dataset_by_name(bad_name, directory=tmp_path, max_queries=5)
    # A symlinked dataset must not escape the directory.
    outside = tmp_path.parent / f"{tmp_path.name}_outside.json"
    _write_json(outside, _payload(name="outside"))
    link = tmp_path / "escape.json"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    else:
        with pytest.raises(AppValidationError, match="outside"):
            load_dataset_by_name("escape", directory=tmp_path, max_queries=5)


def test_json_preferred_over_jsonl_and_max_queries_enforced(tmp_path) -> None:
    (tmp_path / "both.jsonl").write_text(json.dumps(_sample(id="jsonl")), encoding="utf-8")
    _write_json(tmp_path / "both.json", _payload(samples=[_sample(id="json")]))
    dataset = load_dataset_by_name("both", directory=tmp_path, max_queries=5)
    assert dataset.source_format == "json"
    assert dataset.samples[0].id == "json"

    _write_json(
        tmp_path / "big.json",
        _payload(samples=[_sample(id=f"q{i}") for i in range(4)]),
    )
    with pytest.raises(AppValidationError, match="exceeding the configured maximum of 3"):
        load_dataset_by_name("big", directory=tmp_path, max_queries=3)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"name": "mini", "version": "1.0.0"},
        _payload(version=""),
        _payload(name="bad name"),
        _payload(samples=[]),
        _payload(samples=[_sample(), _sample()]),
        _payload(samples=[_sample(id="  ")]),
        _payload(samples=[_sample(question="   ")]),
        _payload(samples=[{"id": "q1", "question": "No labels"}]),
        _payload(samples=[_sample(relevant_document_filenames=[])]),
        _payload(
            samples=[
                {
                    "id": "q1",
                    "question": "Mixed labels",
                    "relevant_chunk_ids": [str(uuid.uuid4())],
                    "relevant_document_filenames": ["a.txt"],
                }
            ]
        ),
        _payload(samples=[_sample(relevant_chunk_ids=["not-a-uuid"])]),
        _payload(samples=[_sample(relevant_chunk_ids=[str(uuid.uuid4())] * 2)]),
        _payload(
            samples=[
                {
                    "id": "q1",
                    "question": "Mixed document labels",
                    "relevant_document_ids": [str(uuid.uuid4())],
                    "relevant_document_filenames": ["a.txt"],
                }
            ]
        ),
        _payload(samples=[_sample(relevant_document_filenames=["a.txt", "a.txt"])]),
        _payload(samples=[_sample(relevant_document_filenames=["a.txt", " a.txt "])]),
        _payload(samples=[_sample(relevant_document_filenames=["bad\nname.txt"])]),
        _payload(samples=[_sample(unexpected_field="x")]),
    ],
)
def test_invalid_json_datasets_are_rejected(tmp_path, payload) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AppValidationError):
        load_dataset_file(path, max_queries=10)


def test_filename_labels_are_trimmed(tmp_path) -> None:
    path = tmp_path / "trimmed.json"
    path.write_text(
        json.dumps(
            _payload(samples=[_sample(relevant_document_filenames=[" notes.txt ", "b.txt"])])
        ),
        encoding="utf-8",
    )
    dataset = load_dataset_file(path, max_queries=10)
    assert dataset.samples[0].relevant_document_filenames == ("notes.txt", "b.txt")
    assert dataset.samples[0].relevant_keys() == ("notes.txt", "b.txt")


def test_invalid_encodings_json_and_jsonl_lines_are_rejected(tmp_path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(AppValidationError, match="not valid JSON"):
        load_dataset_file(bad_json, max_queries=10)

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(AppValidationError, match="UTF-8"):
        load_dataset_file(binary, max_queries=10)

    bad_line = tmp_path / "badline.jsonl"
    bad_line.write_text(json.dumps(_sample(id="ok")) + "\n{broken\n", encoding="utf-8")
    with pytest.raises(AppValidationError, match="line 2"):
        load_dataset_file(bad_line, max_queries=10)

    invalid_sample_line = tmp_path / "invalidsample.jsonl"
    invalid_sample_line.write_text(
        json.dumps({"id": "x", "question": "No labels here"}), encoding="utf-8"
    )
    with pytest.raises(AppValidationError, match="line 1"):
        load_dataset_file(invalid_sample_line, max_queries=10)

    not_object = tmp_path / "scalar.jsonl"
    not_object.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(AppValidationError, match="line 1"):
        load_dataset_file(not_object, max_queries=10)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(AppValidationError, match="no samples"):
        load_dataset_file(empty, max_queries=10)

    duplicate = tmp_path / "dupes.jsonl"
    duplicate.write_text(
        json.dumps(_sample(id="dup")) + "\n" + json.dumps(_sample(id="dup")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AppValidationError, match="unique"):
        load_dataset_file(duplicate, max_queries=10)


def test_unsupported_suffix_and_missing_file(tmp_path) -> None:
    with pytest.raises(NotFoundError):
        load_dataset_file(tmp_path / "missing.json", max_queries=10)
    text = tmp_path / "dataset.txt"
    text.write_text("[]", encoding="utf-8")
    with pytest.raises(AppValidationError, match="\\.json"):
        load_dataset_file(text, max_queries=10)
