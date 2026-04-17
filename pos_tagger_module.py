'''
Модуль POS-тегування (Part-of-Speech Tagging) через бібліотеку spaCy.
Присвоює кожному токену граматичну мітку (частину мови)
відповідно до стандарту Universal POS Tags:
  NOUN, VERB, ADJ, ADV, PRON, DET, ADP, CONJ, NUM, PUNCT, ...
'''

import os
import spacy
from collections import Counter
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Словник розшифровки Universal POS Tags
POS_LABELS = {
    'NOUN':  'Іменник',
    'VERB':  'Дієслово',
    'ADJ':   'Прикметник',
    'ADV':   'Прислівник',
    'PRON':  'Займенник',
    'DET':   'Артикль/Детермінатив',
    'ADP':   'Прийменник',
    'CONJ':  'Сполучник',
    'CCONJ': 'Сурядний сполучник',
    'SCONJ': 'Підрядний сполучник',
    'NUM':   'Числівник',
    'PUNCT': 'Пунктуація',
    'PROPN': 'Власна назва',
    'PART':  'Частка',
    'INTJ':  'Вигук',
    'X':     'Інше',
    'SYM':   'Символ',
    'SPACE': 'Пробіл',
}


def pos_tag_text(text, lang='ukrainian'):
    '''
    POS-тегування тексту через spaCy.
    '''
    if lang == 'ukrainian':
        model_name = 'uk_core_news_sm'
    else:
        model_name = 'en_core_web_sm'

    try:
        nlp = spacy.load(model_name)
    except OSError:
        print(f'Модель {model_name} не знайдена.')
        raise

    doc = nlp(text)

    # Формування списку (токен, тег) - без пунктуації і пробілів
    tagged = [
        (token.text, token.pos_)
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    # Підрахунок частоти тегів
    tag_counts = Counter(tag for _, tag in tagged)

    print(f'\nPOS-тегування ({lang}):')
    print(f'Токенів тегів: {len(tagged)}')
    print('Розподіл тегів:')
    for tag, count in tag_counts.most_common():
        label = POS_LABELS.get(tag, tag)
        print(f'  {tag:<8} ({label:<25}): {count}')

    return tagged, tag_counts


def print_pos_table(tagged, max_rows=20):
    '''
    Виведення таблиці токен - POS-тег у консоль
    '''
    print(f'\n{"Токен":<25} {"POS-тег":<10} {"Опис"}')
    print('-' * 55)
    for token, tag in tagged[:max_rows]:
        label = POS_LABELS.get(tag, tag)
        print(f'{token:<25} {tag:<10} {label}')
    if len(tagged) > max_rows:
        print(f'... та ще {len(tagged) - max_rows} токенів')


def plot_pos_distribution(tag_counts, title='Розподіл POS-тегів', save_path=None):
    '''
    Стовпчаста діаграма розподілу POS-тегів
    '''
    tags = [f'{t}\n({POS_LABELS.get(t, t)})' for t in tag_counts.keys()]
    counts = list(tag_counts.values())

    # Сортування за спаданням
    sorted_pairs = sorted(zip(counts, tags), reverse=True)
    counts, tags = zip(*sorted_pairs) if sorted_pairs else ([], [])

    plt.figure(figsize=(12, 6))
    bars = plt.bar(tags, counts, color='steelblue', edgecolor='white', linewidth=0.5)

    # Підписи значень над стовпцями
    for bar, val in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(val), ha='center', va='bottom', fontsize=9
        )

    plt.title(title, fontsize=13)
    plt.ylabel('Кількість токенів')
    plt.xlabel('POS-тег')
    plt.xticks(fontsize=8)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Графік збережено: {save_path}')
    plt.show()
    plt.close()


def save_pos_results(tagged, tag_counts, filepath):
    '''
    Збереження результатів POS-тегування у файл
    '''
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('=== POS-тегування ===\n\n')
        f.write(f'{"Токен":<25} {"POS-тег":<10} {"Опис"}\n')
        f.write('-' * 55 + '\n')
        for token, tag in tagged:
            label = POS_LABELS.get(tag, tag)
            f.write(f'{token:<25} {tag:<10} {label}\n')
        f.write('\n=== Частота тегів ===\n')
        for tag, count in tag_counts.most_common():
            label = POS_LABELS.get(tag, tag)
            f.write(f'{tag:<10} {label:<25}: {count}\n')
    print(f'Збережено: {filepath}')