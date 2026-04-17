'''
Модуль попередньої обробки тексту в конвеєрі NLP:
  - Фільтрація
  - Нормалізація
  - Токенізація
  - Видалення стоп-слів
'''

import re
import os
import requests
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

# Завантаження необхідних ресурсів NLTK
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)


def filter_and_normalize(text):
    '''
    Фільтрація та нормалізація тексту:
    - Заміна \n на пробіл
    - Видалення розділових знаків
    - Видалення цифр
    - Приведення до нижнього регістру
    '''
    text = text.replace('\n', ' ').replace('\t', ' ')
    text = re.sub(r'[,.\?\!;:\-\—\"\'\«\»\(\)\[\]]', ' ', text)
    text = re.sub(r'[0-9]+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.lower()
    print(f'Нормалізація завершена. Довжина: {len(text)} символів')
    return text


def tokenize(text):
    '''
    Токенізація тексту на окремі слова через word_tokenize (NLTK)
    '''
    tokens = word_tokenize(text)
    print(f'Токенізація завершена. Токенів: {len(tokens)}')
    return tokens


def load_ukrainian_stopwords():
    '''
    Завантаження словника стоп-слів для української мови з GitHub
    '''
    try:
        url = (
            'https://raw.githubusercontent.com/'
            'olegdubetcky/Ukrainian-Stopwords/main/ukrainian'
        )
        r = requests.get(url, timeout=10)
        stop_path = os.path.join(
            nltk.data.path[0], 'corpora', 'stopwords', 'ukrainian'
        )
        os.makedirs(os.path.dirname(stop_path), exist_ok=True)
        with open(stop_path, 'wb') as f:
            f.write(r.content)
        sw = set(stopwords.words('ukrainian'))
        print(f'Завантажено укр. стоп-слова: {len(sw)}')
        return sw
    except Exception as e:
        print(f'Помилка завантаження стоп-слів: {e}')
        return {
            'і', 'та', 'що', 'це', 'як', 'до', 'від', 'за', 'на', 'у', 'в',
            'з', 'по', 'про', 'але', 'ж', 'же', 'бо', 'то', 'не', 'ні',
            'він', 'вона', 'вони', 'ми', 'ви', 'я', 'ти', 'мене', 'тебе',
            'свій', 'його', 'її', 'їх', 'той', 'ця', 'так', 'де',
            'коли', 'хто', 'всі', 'вже', 'ще', 'тут', 'там', 'був', 'була',
        }


def remove_stopwords(tokens, lang='ukrainian'):
    '''
    Видалення стоп-слів зі списку токенів
    '''
    if lang == 'english':
        stop_words = set(stopwords.words('english'))
    else:
        stop_words = load_ukrainian_stopwords()

    # Фільтрація + видалення токенів коротших за 2 символи
    filtered = [
        t for t in tokens
        if t.casefold() not in stop_words and len(t) > 1
    ]
    print(
        f'Стоп-слова видалено ({lang}). '
        f'Було: {len(tokens)}, стало: {len(filtered)}'
    )
    return filtered


def save_to_file(data, filepath):
    '''
    Збереження даних у текстовий файл
    '''
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        if isinstance(data, list):
            f.write('\n'.join(str(x) for x in data))
        else:
            f.write(str(data))
    print(f'Збережено: {filepath}')


def process_pipeline(text, lang='ukrainian', results_dir='results'):
    '''
    Повний конвеєр попередньої обробки тексту.
    Файли зберігаються з суфіксом мови: _ukr або _eng,
    щоб уникнути перезапису при обробці двох мов поспіль.
    '''
    # Суфікс для назв файлів
    suffix = 'ukr' if lang == 'ukrainian' else 'eng'

    # Фільтрація та нормалізація
    clean_text = filter_and_normalize(text)
    save_to_file(
        clean_text,
        os.path.join(results_dir, f'output_filtered_{suffix}.txt')
    )

    # Токенізація
    tokens = tokenize(clean_text)
    save_to_file(
        tokens,
        os.path.join(results_dir, f'output_tokens_{suffix}.txt')
    )

    # Видалення стоп-слів
    filtered_tokens = remove_stopwords(tokens, lang=lang)
    save_to_file(
        filtered_tokens,
        os.path.join(results_dir, f'output_stopwords_{suffix}.txt')
    )

    return {
        'clean_text': clean_text,
        'tokens': tokens,
        'filtered_tokens': filtered_tokens,
    }