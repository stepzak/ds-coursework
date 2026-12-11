"""Bind quality results to the exact accepted text dataset, preventing stale reports."""
import hashlib
import json


def text_fingerprint(rows):
    values = sorted((str(row['id']), str(row['text']), int(row['label']))
                    for row in rows if row['status'] == 'accepted')
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def require_llm_protocol(workspace, records):
    from pathlib import Path
    path = Path(workspace) / 'logs/llm_text.jsonl'
    if not path.is_file():
        raise ValueError('Нет протокола LLM. Для старого набора восстановите реальные логи или начните новый эксперимент.')
    calls = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get('role') == 'generator' and isinstance(entry.get('response'), str):
                calls.add((entry.get('seed'), entry.get('prompt')))
    missing = [row['id'] for row in records if row['status'] == 'accepted'
               and (row.get('seed'), row.get('prompt')) not in calls]
    if missing:
        raise ValueError(f'В протоколе нет запросов генерации для {len(missing)} принятых отзывов. Пример: {missing[:3]}')


def require_text_quality(workspace, records, source_sha256):
    from pathlib import Path
    workspace = Path(workspace)
    path = workspace / 'text_quality.json'
    if not path.is_file():
        raise ValueError('Сначала выполните PPL и t-SNE в ноутбуке 06.')
    quality = json.loads(path.read_text(encoding='utf-8'))
    if quality['accepted_sha256'] != text_fingerprint(records):
        raise ValueError('Набор изменился после оценки качества. Повторите ноутбук 06.')
    if quality['source_sha256'] != source_sha256:
        raise ValueError('Исходные данные изменились после оценки качества.')
    for name in ['text_perplexity.csv', 'text_tsne.csv', 'text_tsne.png', 'text_quality_summary.csv']:
        file = workspace / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != quality['files'][name]:
            raise ValueError(f'Отсутствует или изменён результат оценки: {name}')
    if not quality['ppl_complete']:
        raise ValueError('Перплексия рассчитана не для всех принятых текстов.')
    return quality
