'''
Модуль частотного аналізу стрічки українських новин (Рівень ІІ).
Реалізує:
  - Підрахунок частоти слів (Counter)
  - ТОП-N найчастіших термінів
  - POS-тегування та частота тегів
  - Візуалізація: bar chart слів, bar chart тегів, word cloud
'''

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

from text_processor import filter_and_normalize, tokenize, remove_stopwords
from pos_tagger_module import pos_tag_text, plot_pos_distribution, save_pos_results


def frequency_analysis(tokens, top_n=20):
    '''
    Частотний аналіз списку токенів.
    Підраховує абсолютну частоту через Counter.
    '''
    freq = Counter(tokens)
    top_words = freq.most_common(top_n)

    print(f'\nУнікальних токенів: {len(freq)}')
    print(f'ТОП-{top_n} найчастіших слів:')
    print(f'{"Місце":<7} {"Слово":<25} {"Частота"}')
    print('-' * 40)
    for i, (word, count) in enumerate(top_words, 1):
        print(f'{i:<7} {word:<25} {count}')

    return freq, top_words


def plot_top_words(top_words, title='ТОП слів стрічки новин', save_path=None):
    '''
    Стовпчаста діаграма найчастіших слів
    '''
    words = [w for w, _ in top_words]
    counts = [c for _, c in top_words]

    plt.figure(figsize=(12, 6))
    bars = plt.barh(
        words[::-1], counts[::-1],
        color='steelblue', edgecolor='white', linewidth=0.5
    )

    # Підписи значень
    for bar, val in zip(bars, counts[::-1]):
        plt.text(
            bar.get_width() + 0.1,
            bar.get_y() + bar.get_height() / 2,
            str(val), va='center', fontsize=9
        )

    plt.title(title, fontsize=13)
    plt.xlabel('Частота')
    plt.ylabel('Слово')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Графік збережено: {save_path}')
    plt.show()
    plt.close()


def build_news_wordcloud(tokens, title='Хмара слів новин', save_path=None):
    '''
    Хмара слів на основі частоти токенів новин
    '''
    text_joined = ' '.join(tokens)

    # Пошук доступного шрифту (для кирилиці)
    font_path = None
    for fp in [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ]:
        if os.path.exists(fp):
            font_path = fp
            break

    wc = WordCloud(
        width=900, height=450,
        background_color='white',
        font_path=font_path,
        max_words=100,
        colormap='Blues',
    ).generate(text_joined)

    plt.figure(figsize=(11, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Word cloud збережено: {save_path}')
    plt.show()
    plt.close()


def save_frequency_report(freq, top_words, filepath):
    '''
    Збереження звіту частотного аналізу у текстовий файл
    '''
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('=== Частотний аналіз стрічки новин ===\n\n')
        f.write(f'Загальна кількість унікальних токенів: {len(freq)}\n\n')
        f.write(f'{"Місце":<7} {"Слово":<25} {"Частота"}\n')
        f.write('-' * 40 + '\n')
        for i, (word, count) in enumerate(top_words, 1):
            f.write(f'{i:<7} {word:<25} {count}\n')
    print(f'Звіт збережено: {filepath}')


def run_news_analysis(news_text, results_dir='results', top_n=20):
    '''
    Повний конвеєр частотного аналізу новин (Рівень ІІ):
    фільтрація → токенізація → стоп-слова →
    частота слів → POS-тегування → частота тегів → візуалізація
    '''
    print('\n' + '='*60)
    print('ЧАСТОТНИЙ АНАЛІЗ СТРІЧКИ НОВИН — Рівень ІІ')
    print('='*60)

    # Попередня обробка
    clean_text = filter_and_normalize(news_text)
    tokens = tokenize(clean_text)
    filtered_tokens = remove_stopwords(tokens, lang='ukrainian')

    # Частотний аналіз слів
    freq, top_words = frequency_analysis(filtered_tokens, top_n=top_n)

    # Збереження текстового звіту
    save_frequency_report(
        freq, top_words,
        filepath=os.path.join(results_dir, 'output_freq_words.txt')
    )

    # Графік ТОП слів
    plot_top_words(
        top_words,
        title=f'ТОП-{top_n} слів стрічки новин (ua.korrespondent.net)',
        save_path=os.path.join(results_dir, 'chart_news_freq.png'),
    )

    # Word cloud
    build_news_wordcloud(
        filtered_tokens,
        title='Хмара слів стрічки новин',
        save_path=os.path.join(results_dir, 'wordcloud_news.png'),
    )

    # POS-тегування
    print('\nВиконується POS-тегування...')
    tagged, tag_counts = pos_tag_text(clean_text[:3000], lang='ukrainian')

    # Збереження POS-результатів
    save_pos_results(
        tagged, tag_counts,
        filepath=os.path.join(results_dir, 'output_freq_tags.txt')
    )

    # Діаграма POS-тегів
    plot_pos_distribution(
        tag_counts,
        title='Розподіл POS-тегів у стрічці новин',
        save_path=os.path.join(results_dir, 'chart_pos_tags_news.png'),
    )

    print('\nАналіз завершено.')
    return freq, top_words, tag_counts