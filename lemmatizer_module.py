'''
Модуль лематизації токенів через бібліотеку spaCy.
Підтримує українську (uk_core_news_sm) та англійську (en_core_web_sm) мови.
Лема - нормальна форма слова (інфінітив для дієслів,
називний відмінок однини для іменників тощо).
'''

import os
import spacy
import warnings
warnings.filterwarnings('ignore')


def load_spacy_model(lang='ukrainian'):
    '''
    Завантаження мовної моделі spaCy
    '''
    model_name = 'uk_core_news_sm' if lang == 'ukrainian' else 'en_core_web_sm'
    try:
        nlp = spacy.load(model_name)
        print(f'Модель завантажена: {model_name}')
        return nlp
    except OSError:
        print(f'Модель {model_name} не знайдена.')
        raise


def lemmatize_tokens(tokens, lang='ukrainian'):
    '''
    Лематизація списку токенів через spaCy.
    Кожен токен передається окремо через nlp.make_doc,
    щоб уникнути повторної токенізації і роздроблення слів.
    '''
    nlp = load_spacy_model(lang)

    lemmas = []
    changes = []

    for word in tokens:
        if not word.strip():
            continue
        doc = nlp.make_doc(word)
        for _, proc in nlp.pipeline:
            if proc.name in ('tok2vec', 'morphologizer', 'lemmatizer', 'tagger'):
                try:
                    doc = proc(doc)
                except Exception:
                    pass

        lemma = doc[0].lemma_ if doc and doc[0].lemma_ else word
        if not lemma or lemma == '-PRON-':
            lemma = word
        lemmas.append(lemma)

        if lemma != word:
            changes.append(f'{word} → {lemma}')

    print(
        f'Лематизація ({lang}): '
        f'{len(tokens)} вхід → {len(lemmas)} вихід'
    )
    if changes:
        print(f'Приклади змін: {changes[:8]}')

    return lemmas


def save_lemmas(lemmas, filepath):
    '''
    Збереження результатів лематизації у файл
    '''
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lemmas))
    print(f'Збережено: {filepath}')