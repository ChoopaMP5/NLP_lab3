'''
Предмет: Аналіз та обробка природної мови (NLP).
Лабораторна робота №3. Векторизація та аналіз в NLP.
Виконав: Пакуляк Олександр

Рівень І:
  - Завантаження укр./англ. тексту
  - Фільтрація, нормалізація, токенізація, стоп-слова, лематизація
  - Векторизація TF-IDF та Word2Vec
  - POS-тегування (spaCy)
  - Порівняльний аналіз та візуалізація

Рівень ІІ:
  - Скрепінг стрічки українських новин
  - Частотний аналіз слів (ТОП-N)
  - Частота POS-тегів
  - Візуалізація (bar chart, word cloud)
'''

import os

from scraper import get_ukrainian_text, get_english_text
from text_processor import process_pipeline
from lemmatizer_module import lemmatize_tokens, save_lemmas
from vectorizer_module import word2vec_vectorize, plot_word2vec_pca
from pos_tagger_module import pos_tag_text, print_pos_table, save_pos_results, plot_pos_distribution
from analyzer import run_comparison_analysis, build_wordcloud
from news_scraper import scrape_news
from frequency_analyzer import run_news_analysis

RESULTS_DIR = 'results'


def run_level1():
    '''
    Виконання Рівня І:
    повний NLP-конвеєр для двох мов + векторизація + POS-тегування
    '''
    print('\n' + '='*60)
    print('РІВЕНЬ І')
    print('='*60)

    # Завантаження текстів
    print('\nЗавантаження текстів...')
    ukr_raw = get_ukrainian_text()
    eng_raw = get_english_text()

    # Обмеження розміру для швидшої обробки (перші 2000 слів)
    ukr_words = ukr_raw.split()
    eng_words = eng_raw.split()
    ukr_raw = ' '.join(ukr_words[:2000]) if len(ukr_words) > 2000 else ukr_raw
    eng_raw = ' '.join(eng_words[:500]) if len(eng_words) > 500 else eng_raw

    # Попередня обробка
    print('\nПопередня обробка - Українська...')
    ukr_result = process_pipeline(ukr_raw, lang='ukrainian', results_dir=RESULTS_DIR)

    print('\nПопередня обробка - Англійська...')
    eng_result = process_pipeline(eng_raw, lang='english', results_dir=RESULTS_DIR)

    # Лематизація
    print('\nЛематизація - Українська...')
    ukr_lemmas = lemmatize_tokens(
        ukr_result['filtered_tokens'][:200],
        lang='ukrainian'
    )
    save_lemmas(ukr_lemmas, os.path.join(RESULTS_DIR, 'output_lemma_ukr.txt'))

    print('\nЛематизація - Англійська...')
    eng_lemmas = lemmatize_tokens(
        eng_result['filtered_tokens'][:200],
        lang='english'
    )
    save_lemmas(eng_lemmas, os.path.join(RESULTS_DIR, 'output_lemma_eng.txt'))

    # Порівняльний аналіз TF-IDF та Word2Vec
    print('\nВекторизація та порівняльний аналіз...')
    run_comparison_analysis(
        ukr_result['clean_text'],
        eng_result['clean_text'],
        results_dir=RESULTS_DIR,
    )

    # POS-тегування
    print('\nPOS-тегування - Українська...')
    # Беремо перші 1500 символів
    ukr_sample = ukr_result['clean_text'][:1500]
    tagged_ukr, counts_ukr = pos_tag_text(ukr_sample, lang='ukrainian')
    print_pos_table(tagged_ukr, max_rows=15)
    save_pos_results(
        tagged_ukr, counts_ukr,
        os.path.join(RESULTS_DIR, 'output_pos_tags_ukr.txt')
    )
    plot_pos_distribution(
        counts_ukr,
        title='Розподіл POS-тегів - Українська мова',
        save_path=os.path.join(RESULTS_DIR, 'chart_pos_tags_ukr.png'),
    )

    print('\nPOS-тегування - Англійська...')
    eng_sample = eng_result['clean_text'][:1500]
    tagged_eng, counts_eng = pos_tag_text(eng_sample, lang='english')
    print_pos_table(tagged_eng, max_rows=15)
    save_pos_results(
        tagged_eng, counts_eng,
        os.path.join(RESULTS_DIR, 'output_pos_tags_eng.txt')
    )
    plot_pos_distribution(
        counts_eng,
        title='Розподіл POS-тегів - Англійська мова',
        save_path=os.path.join(RESULTS_DIR, 'chart_pos_tags_eng.png'),
    )

    # Хмара слів
    print('\nПобудова хмар слів...')
    build_wordcloud(
        ukr_result['filtered_tokens'],
        title='Хмара слів - Українська мова',
        save_path=os.path.join(RESULTS_DIR, 'wordcloud_ukr.png'),
    )
    build_wordcloud(
        eng_result['filtered_tokens'],
        title='Хмара слів - Англійська мова',
        save_path=os.path.join(RESULTS_DIR, 'wordcloud_eng.png'),
    )

    print('\nРівень І - виконано успішно.')


def run_level2():
    '''
    Виконання Рівня ІІ:
    частотний аналіз стрічки українських новин + POS-тегування
    '''
    print('\n' + '='*60)
    print('РІВЕНЬ ІІ')
    print('='*60)

    # Завантаження новин
    print('\nЗавантаження стрічки новин...')
    news_text = scrape_news(
        max_pages=5,
        save_path=os.path.join(RESULTS_DIR, 'output_news.txt')
    )

    # Частотний аналіз
    run_news_analysis(
        news_text,
        results_dir=RESULTS_DIR,
        top_n=20,
    )

    print('\nРівень ІІ - виконано успішно.')


def print_results_summary():
    '''
    Виведення переліку збережених файлів результатів
    '''
    print('\n' + '='*60)
    print('ЗБЕРЕЖЕНІ ФАЙЛИ РЕЗУЛЬТАТІВ:')
    print('='*60)
    if os.path.exists(RESULTS_DIR):
        for fname in sorted(os.listdir(RESULTS_DIR)):
            fpath = os.path.join(RESULTS_DIR, fname)
            print(f'  {fname}')
    print('='*60)


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print('Лабораторна робота №3 - Векторизація та аналіз в NLP')
    print("=" * 60)
    print('\nОберіть режим виконання:')
    print('  1 - Рівень І')
    print('  2 - Рівень ІІ')
    print('  3 - Обидва рівні')

    mode = input('Режим: ').strip()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if mode == '1':
        run_level1()
    elif mode == '2':
        run_level2()
    elif mode == '3':
        run_level1()
        run_level2()
    else:
        print('Невірний вибір')

    print_results_summary()
    print('\nПрограму завершено')