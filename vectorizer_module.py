'''
Модуль векторизації тексту двома методами:
  1. TF-IDF (Term Frequency - Inverse Document Frequency)
  2. Word2Vec (Word Embeddings)
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import warnings
warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)


#  TF-IDF
def tfidf_vectorize(documents, labels=None):
    '''
    Векторизація списку документів методом TF-IDF.
    '''
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    terms = vectorizer.get_feature_names_out()

    print(f'TF-IDF: {len(documents)} документів, {len(terms)} термінів')
    print(f'Розмір матриці: {tfidf_matrix.shape}')

    # Виведення топ-5 термінів для кожного документа
    if labels is None:
        labels = [f'Документ {i+1}' for i in range(len(documents))]
    for i, label in enumerate(labels):
        row = tfidf_matrix[i].toarray()[0]
        top_idx = row.argsort()[-5:][::-1]
        top_terms = [(terms[j], round(row[j], 4)) for j in top_idx if row[j] > 0]
        print(f'{label} → топ-5: {top_terms}')

    return tfidf_matrix, vectorizer, terms


def cosine_similarity_tfidf(tfidf_matrix, labels=None):
    '''
    Обчислення матриці косинусної подібності між документами.
    '''
    sim_matrix = cosine_similarity(tfidf_matrix)

    if labels is None:
        labels = [f'Д{i+1}' for i in range(sim_matrix.shape[0])]

    print('\nМатриця косинусної подібності (TF-IDF):')
    header = f'{"":>20}' + ''.join(f'{l:>10}' for l in labels)
    print(header)
    for i, row in enumerate(sim_matrix):
        vals = ''.join(f'{v:>10.4f}' for v in row)
        print(f'{labels[i]:>20}{vals}')

    return sim_matrix


#  Word2Vec
def word2vec_vectorize(text_string, vector_size=100, window=5, min_count=1):
    '''
    Навчання моделі Word2Vec на корпусі тексту.
    '''
    # Токенізація речень
    sentences = [
        word_tokenize(sent.lower())
        for sent in text_string.split('.')
        if len(sent.strip()) > 5
    ]
    sentences = [s for s in sentences if len(s) > 1]

    # Навчання моделі
    model = Word2Vec(
        sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=0,
        epochs=10,
    )
    print(
        f'Word2Vec навчено: '
        f'{len(model.wv)} слів, vector_size={vector_size}'
    )
    return model


def word2vec_similarity(model, word1, word2):
    '''
    Косинусна подібність між двома словами у просторі Word2Vec
    '''
    if word1 in model.wv and word2 in model.wv:
        sim = model.wv.similarity(word1, word2)
        print(f'Word2Vec подібність "{word1}" ↔ "{word2}": {sim:.4f}')
        return sim
    else:
        missing = [w for w in [word1, word2] if w not in model.wv]
        print(f'Слова не знайдено у моделі: {missing}')
        return None


#  Візуалізація
def plot_word2vec_pca(model, top_n=30, title='Word2Vec PCA', save_path=None):
    '''
    Візуалізація векторів Word2Vec у 2D через PCA.
    '''
    words = list(model.wv.index_to_key)[:top_n]
    vectors = np.array([model.wv[w] for w in words])

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(vectors)

    plt.figure(figsize=(10, 7))
    for i, word in enumerate(words):
        plt.scatter(reduced[i, 0], reduced[i, 1], s=20, color='steelblue')
        plt.annotate(
            word,
            (reduced[i, 0], reduced[i, 1]),
            fontsize=8, alpha=0.8
        )
    plt.title(title, fontsize=13)
    plt.xlabel('PCA компонента 1')
    plt.ylabel('PCA компонента 2')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Графік збережено: {save_path}')
    plt.show()
    plt.close()


def plot_tfidf_comparison(sim_matrix, labels, title='Косинусна подібність TF-IDF',
                          save_path=None):
    '''
    Теплова карта матриці косинусної подібності для TF-IDF
    '''
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(sim_matrix, cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Подібність')

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    # Значення у клітинках
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{sim_matrix[i, j]:.2f}',
                    ha='center', va='center', fontsize=9, color='black')

    ax.set_title(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Графік збережено: {save_path}')
    plt.show()
    plt.close()