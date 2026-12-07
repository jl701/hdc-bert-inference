"""CPU-only validation texts and tokenization contract for local service checks.

No test split is inspected or used for selection. Existing outputs are never
overwritten. Input texts and logits stay in the local experiment directory.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.parent / "hdc-latency-20261108/outputs/latency_20261108"
DEFAULT_OUT = ROOT / "outputs/stage2_20261207"
DEFAULT_LOGITS = ROOT / "outputs/moe_agnews_20261205/selected/D1/best_validation_logits.pt"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, value, *, jsonl=False):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        if jsonl:
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")


def create(source, output, tokenizer_dir, logits_path, *, sample_size=256, seed=20261207):
    import torch
    from benchmarks.moe_protocol import stratified
    from serving_stage2.tokenization import LocalTokenizer

    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / name for name in ("service_corpus.jsonl", "validation_fixture.jsonl", "tokenizer_contract.json")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Preserve previous corpus/contract files; use a new output directory")
    begin = time.perf_counter()
    raw = torch.load(source / "data.pt", map_location="cpu", weights_only=True, mmap=True)
    validation = raw["validation"]
    del raw
    texts = validation["texts"]
    ids = validation["input_ids"]
    mask = validation["attention_mask"]
    labels = validation["labels"]
    logits = torch.load(logits_path, map_location="cpu", weights_only=True, mmap=True)
    if (len(texts) != 6000 or tuple(ids.shape) != (6000, 128)
            or ids.shape != mask.shape or tuple(labels.shape) != (6000,)
            or not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (6000, 4)):
        raise RuntimeError("Unexpected validation tensor or reference-logits shape")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Reference logits contain nonfinite values")
    tokenizer = LocalTokenizer(tokenizer_dir, max_length=128)
    differences = []
    mismatch_rows = set()
    mismatch_ids = 0
    mismatch_masks = 0
    all_tokenize_seconds = 0.0
    for start in range(0, len(texts), 128):
        tokenize_start = time.perf_counter()
        actual_ids, actual_mask = tokenizer.encode(texts[start:start + 128])
        all_tokenize_seconds += time.perf_counter() - tokenize_start
        actual_ids = torch.tensor([row + [tokenizer.pad_token_id] * (128 - len(row)) for row in actual_ids])
        actual_mask = torch.tensor([row + [0] * (128 - len(row)) for row in actual_mask])
        id_difference = actual_ids != ids[start:start + len(actual_ids)]
        mask_difference = actual_mask != mask[start:start + len(actual_mask)]
        mismatch_ids += int(id_difference.sum())
        mismatch_masks += int(mask_difference.sum())
        for local_row in (id_difference.any(1) | mask_difference.any(1)).nonzero(as_tuple=True)[0].tolist():
            index = start + local_row
            mismatch_rows.add(index)
            if len(differences) < 20:
                positions = (id_difference[local_row] | mask_difference[local_row]).nonzero(as_tuple=True)[0].tolist()
                differences.append(dict(index=index, differing_positions=positions,
                    original_ids=ids[index, positions].tolist(), actual_ids=actual_ids[local_row, positions].tolist(),
                    original_mask=mask[index, positions].tolist(), actual_mask=actual_mask[local_row, positions].tolist()))
    lengths = mask.long().sum(1)
    contiguous = bool((mask.bool() == (torch.arange(128)[None, :] < lengths[:, None])).all())
    selected = stratified(labels, sample_size, seed)
    selected_set = set(selected)
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), scope="validation_only",
        cpu_only=True, test_used_for_selection=False, source_data=str((source / "data.pt").resolve()),
        source_data_sha256=sha256(source / "data.pt"),
        tokenizer=str(tokenizer_dir.resolve()), tokenizer_json_sha256=sha256(tokenizer_dir / "tokenizer.json"),
        reference_logits=str(logits_path.resolve()), reference_logits_sha256=sha256(logits_path),
        reference_logits_dtype=str(logits.dtype), reference_logits_semantics="D1 selected checkpoint FP32 eager validation logits",
        reference_correct=int((logits.argmax(-1) == labels).sum()), validation_samples=len(texts),
        max_length=128, pad_token_id=tokenizer.pad_token_id, special_tokens=True,
        ids_mismatched_elements=mismatch_ids, mask_mismatched_elements=mismatch_masks,
        mismatched_rows=sorted(mismatch_rows), first_differences=differences,
        right_padding_contiguous=contiguous,
        contract_passed=not mismatch_ids and not mismatch_masks and contiguous,
        corpus_samples=len(selected), corpus_seed=seed, corpus_validation_indices=selected,
        corpus_label_counts=torch.bincount(labels[selected], minlength=4).tolist(),
        tokenization_seconds=all_tokenize_seconds,
        fixture_samples=len(texts), outputs={name: str(path.resolve()) for name, path in paths.items()})
    if report["contract_passed"]:
        write_new(paths["service_corpus.jsonl"],
            (dict(text=texts[index], index=index, label=int(labels[index])) for index in selected), jsonl=True)
        write_new(paths["validation_fixture.jsonl"],
            (dict(index=index, input_ids=ids[index][mask[index].bool()].tolist(),
                  label=int(labels[index]), reference_logits=logits[index].tolist(),
                  corpus_selected=index in selected_set)
             for index in range(len(texts))), jsonl=True)
        report["output_sha256"] = {name: sha256(paths[name]) for name in ("service_corpus.jsonl", "validation_fixture.jsonl")}
    report["elapsed_seconds"] = time.perf_counter() - begin
    write_new(paths["tokenizer_contract.json"], report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_OUT / "artifacts/D1/hf_direct_cls")
    parser.add_argument("--reference-logits", type=Path, default=DEFAULT_LOGITS)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    result = create(args.source, args.output, args.tokenizer_dir, args.reference_logits,
                    sample_size=args.samples, seed=args.seed)
    print(json.dumps({key: result[key] for key in (
        "contract_passed", "validation_samples", "ids_mismatched_elements", "mask_mismatched_elements",
        "corpus_samples", "corpus_label_counts", "fixture_samples", "reference_correct", "elapsed_seconds")}))
    if not result["contract_passed"]:
        raise SystemExit("Tokenizer contract failed; differences recorded without changing original data")


if __name__ == "__main__":
    main()
