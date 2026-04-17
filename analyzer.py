'''
Модуль порівняльного аналізу векторних представлень тексту.
Реалізує:
  - Порівняння сегментів тексту через косинусну подібність TF-IDF
  - Порівняння Word2Vec векторів
  - Побудова та збереження графіків (PCA, heatmap, word cloud)
'''

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

from vectorizer_module import (
    tfidf_vectorize,
    cosine_similarity_tfidf,
    word2vec_vectorize,
    word2vec_similarity,
    plot_word2vec_pca,
    plot_tfidf_comparison,
)


def split_text_into_segments(text, n=2):
    '''
    Розбиття тексту на n рівних частин для порівняння
    '''
    words = text.split()
    size = len(words) // n
    segments = [
        ' '.join(words[i * size: (i + 1) * size])
        for i in range(n)
    ]
    print(f'Текст розбито на {n} сегменти. Слів у кожному: {size}')
    return segments


def run_comparison_analysis(ukr_text, eng_text, results_dir='results'):
    '''
    Повний порівняльний аналіз для Рівня І:
      1. Дві частини одного тексту (укр.)
      2. Текст-сам-із-собою
      3. Фраза з тексту - повний текст
      4. Укр. текст - Англ. текст
    Будує теплові карти та зберігає результати.
    '''
    print('\n' + '='*60)
    print('АНАЛІЗ ВЕКТОРНИХ ПРЕДСТАВЛЕНЬ - TF-IDF')
    print('='*60)

    # Сегменти українського тексту (перша і друга половина)
    seg1, seg2 = split_text_into_segments(ukr_text, n=2)

    # Коротка фраза з тексту
    phrase_ukr = ' '.join(ukr_text.split()[:15])

    # Повний англійський текст
    phrase_eng = ' '.join(eng_text.split()[:15])

    # Формуємо набір документів для порівняння
    documents = [seg1, seg2, ukr_text, phrase_ukr, eng_text]
    labels = [
        'Укр. ч.1',
        'Укр. ч.2',
        'Укр. повний',
        'Укр. фраза',
        'Англ. текст',
    ]

    # TF-IDF векторизація
    tfidf_matrix, _, terms = tfidf_vectorize(documents, labels)

    # Матриця косинусної подібності
    sim_matrix = cosine_similarity_tfidf(tfidf_matrix, labels)

    # Збереження результатів
    _save_similarity_report(sim_matrix, labels, results_dir)

    # Теплова карта
    plot_tfidf_comparison(
        sim_matrix, labels,
        title='Косинусна подібність TF-IDF (укр. та англ. тексти)',
        save_path=os.path.join(results_dir, 'chart_tfidf.png'),
    )

    print('\n' + '='*60)
    print('АНАЛІЗ ВЕКТОРНИХ ПРЕДСТАВЛЕНЬ - Word2Vec')
    print('='*60)

    # Word2Vec для українського тексту
    model_ukr = word2vec_vectorize(ukr_text)
    plot_word2vec_pca(
        model_ukr, top_n=25,
        title='Word2Vec PCA - Українська мова',
        save_path=os.path.join(results_dir, 'chart_word2vec_pca_ukr.png'),
    )

    # Word2Vec для англійського тексту
    model_eng = word2vec_vectorize(eng_text)
    plot_word2vec_pca(
        model_eng, top_n=25,
        title='Word2Vec PCA - Англійська мова',
        save_path=os.path.join(results_dir, 'chart_word2vec_pca_eng.png'),
    )

    return sim_matrix


def build_wordcloud(tokens, title='Word Cloud', save_path=None, lang='ukr'):
    '''
    Побудова хмари слів на основі частоти токенів
    '''
    freq = Counter(tokens)
    text_joined = ' '.join(tokens)

    # Шрифт для кириличного тексту
    font_path = None
    possible_fonts = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ]
    for fp in possible_fonts:
        if os.path.exists(fp):
            font_path = fp
            break

    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        font_path=font_path,
        max_words=80,
        colormap='Blues',
    ).generate(text_joined)

    plt.figure(figsize=(10, 5))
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


def _save_similarity_report(sim_matrix, labels, results_dir):
    '''
    Збереження звіту про подібність у текстовий файл
    '''
    filepath = os.path.join(results_dir, 'output_similarity.txt')
    os.makedirs(results_dir, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('=== Матриця косинусної подібності TF-IDF ===\n\n')
        f.write(f'{"":>20}')
        for l in labels:
            f.write(f'{l:>14}')
        f.write('\n')
        for i, label in enumerate(labels):
            f.write(f'{label:>20}')
            for j in range(len(labels)):
                f.write(f'{sim_matrix[i,j]:>14.4f}')
            f.write('\n')
        f.write('\n=== Висновки ===\n')
        # Пари з найвищою подібністю
        pairs = []
        for i in range(len(labels)):
            for j in range(i+1, len(labels)):
                pairs.append((sim_matrix[i,j], labels[i], labels[j]))
        pairs.sort(reverse=True)
        for sim, l1, l2 in pairs[:5]:
            f.write(f'  {l1} ↔ {l2}: {sim:.4f}\n')
    print(f'Звіт збережено: {filepath}')