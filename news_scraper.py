'''
Модуль веб-скрепінгу стрічки українських новин (Рівень ІІ).
Джерело: https://ua.korrespondent.net
'''

import os
import time
import requests
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')


BASE_URL   = 'https://ua.korrespondent.net'
START_URL  = 'https://ua.korrespondent.net/all/'
MAX_PAGES  = 5   # кількість сторінок для скрепінгу


def _parse_page(soup):
    '''
    Вилучає заголовки та анонси новин з одної сторінки.
    '''
    texts = []
    container = soup.find('div', class_='articles-list')
    if not container:
        return texts

    for article in container.find_all('div', class_='article'):
        title_block = article.find('div', class_='article__title')
        if title_block:
            a_tag = title_block.find('a')
            if a_tag:
                title = a_tag.get_text(strip=True)
                if title:
                    texts.append(title)

        text_block = article.find('div', class_='article__text')
        if text_block:
            snippet = text_block.get_text(strip=True)
            if snippet:
                texts.append(snippet)

    return texts


def _get_page_urls(soup, base=BASE_URL):
    '''
    Збирає URL усіх сторінок пагінації.
    '''
    urls = []
    pagination = soup.find('ul', class_='pagination_news')
    if not pagination:
        return urls

    for a in pagination.find_all('a', class_='pagination__link'):
        href = a.get('href', '')
        if href:
            full = href if href.startswith('http') else base + href
            if full not in urls:
                urls.append(full)
    return urls


def scrape_news(max_pages=MAX_PAGES, save_path='results/output_news.txt'):
    '''
    Завантаження стрічки новин з ua.korrespondent.net/all/.
    '''
    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/143.0.0.0 Safari/537.36'
        )
    }

    all_texts = []

    try:
        # Перша сторінка
        response = requests.get(START_URL, headers=headers, timeout=15)
        response.encoding = 'utf-8'
        soup = BeautifulSoup(response.text, 'lxml')

        page_texts = _parse_page(soup)
        all_texts.extend(page_texts)
        print(f'Сторінка 1: {len(page_texts)} новин')

        # Наступні сторінки через пагінацію
        page_urls = _get_page_urls(soup)
        for i, url in enumerate(page_urls[:max_pages - 1], start=2):
            time.sleep(0.5)   # пауза між запитами
            resp = requests.get(url, headers=headers, timeout=15)
            resp.encoding = 'utf-8'
            sp = BeautifulSoup(resp.text, 'lxml')
            pt = _parse_page(sp)
            all_texts.extend(pt)
            print(f'Сторінка {i}: {len(pt)} новин')

    except Exception as e:
        print(f'Помилка завантаження: {e}')
        if not all_texts:
            print('Використовуємо резервний текст')
            all_texts = _fallback_text()

    if not all_texts:
        print('Порожній результат - використовуємо резервний текст')
        all_texts = _fallback_text()

    full_text = ' '.join(all_texts)
    print(
        f'Всього зібрано: {len(all_texts)} блоків, '
        f'{len(full_text)} символів'
    )

    # Збереження
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(full_text)
    print(f'Збережено: {save_path}')

    return full_text


def _fallback_text():
    '''
    Резервний набір новин якщо сайт недоступний.
    '''
    return [
        'Верховна Рада ухвалила закон про підтримку економіки України.',
        'Президент підписав указ про розвиток освіти та науки.',
        'Збройні сили України відбили атаки ворога на сході країни.',
        'Уряд затвердив новий бюджет на наступний рік.',
        'Міністерство охорони здоров\'я оголосило про нові програми.',
        'Національний банк підвищив облікову ставку для стабілізації.',
        'Київ отримав нові трамваї та автобуси для громадського транспорту.',
        'Міністерство освіти запровадило нові стандарти навчання.',
        'Спортсмени України здобули медалі на міжнародних змаганнях.',
        'Парламент обговорює реформу судової системи країни.',
        'Верховна Рада проголосувала за зміни до конституції України.',
        'Уряд України оголосив про нові соціальні виплати громадянам.',
        'Армія отримала нове озброєння та техніку від союзників.',
        'Президент провів переговори з лідерами Євросоюзу.',
        'Економіка України показує ознаки відновлення після кризи.',
    ] * 4