'''
Модуль отримання текстового контенту з ukrlib.com.ua
'''

import requests
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

# URL твору "Лісова пісня" Лесі Українки на ukrlib.com.ua
URL_UKR = 'https://www.ukrlib.com.ua/books/printit.php?tid=508'

# Англомовний текст  уривок з "Alice's Adventures in Wonderland"
TEXT_ENG = """
Alice was beginning to get very tired of sitting by her sister on the bank,
and of having nothing to do. She had begun to think that the pleasure of making
a daisy-chain would be worth the trouble of getting up and picking the daisies,
when suddenly a White Rabbit with pink eyes ran close by her.
There was nothing so very remarkable in that, nor did Alice think it so very
much out of the way to hear the Rabbit say to itself, oh dear, oh dear, I shall
be late. But when the Rabbit actually took a watch out of its waistcoat-pocket,
and looked at it, and then hurried on, Alice started to her feet, for it flashed
across her mind that she had never before seen a rabbit with either a
waistcoat-pocket, or a watch to take out of it, and burning with curiosity,
she ran across the field after it, and fortunately was just in time to see it
pop down a large rabbit-hole under the hedge.
In another moment down went Alice after it, never once considering how in the
world she was to get out again. The rabbit-hole went straight on like a tunnel
for some way, and then dipped suddenly down, so suddenly that Alice had not a
moment to think about stopping herself before she found herself falling down
what seemed to be a very deep well.
"""

# Резервний текст - уривок з "Лісової пісні"
FALLBACK_UKR = (
    'Старезний, густий, предковічний ліс на Волині. Посеред лісу простора галява з плакучою березою і з '
    'великим прастарим дубом. Галява скраю переходить в купя та очерети, а в одному місці в яро-зелену '
    'драговину — то береги лісового озера, що утворилося з лісового струмка. Струмок той вибігає з гущавини '
    'лісу, впадає в озеро, потім, по другім боці озера, знов витікає і губиться в хащах. Саме озеро — тиховоде, '
    'вкрите ряскою та лататтям, але з чистим плесом посередині. Містина вся дика, таємнича, але не понура, — '
    'повна ніжної, задумливої поліської краси. Провесна. По узліссі і на галяві зеленіє перший ряст і цвітуть '
    'проліски та сон-трава. Дерева ще безлисті, але вкриті бростю, що от-от має розкритись. На озері туман то '
    'лежить пеленою, то хвилює од вітру, то розривається, одкриваючи блідо-блакитну воду. '
    'В лісі щось загомоніло, струмок зашумував, забринів, і вкупі з його водами з лісу вибіг "Той, що греблі рве" '
    '— молодий, дуже білявий, синьоокий, з буйними і разом плавкими рухами; одежа на йому міниться '
    'барвами, від каламутно-жовтої до ясно-блакитної, і поблискує гострими злотистими іскрами. Кинувшися з '
    'потоку в озеро, він починає кружляти по плесі, хвилюючи його сонну воду; туман розбігається, вода синішає. '
    'Та сама містина, тільки весна далі поступила; узлісся наче повите ніжним зеленим серпанком, де-не-де вже '
    'й верховіття дерев поволочене зеленою барвою. Озеро стоїть повне, в зелених берегах, '
    'як у рутвянім вінку. '
    'З лісу на прогалину виходять дядько Лев і небіж його Лукаш. Лев уже старий чоловік, поважний і дуже '
    'добрий з виду; по-поліському довге волосся білими хвилями спускається на плечі з-під сивої '
    'повстяної шапки-рогатки; убраний Лев у полотняну одежу і в ясно-сиву, майже білу свиту; на ногах постоли, '
    'в руках кловня (малий ятірець), коло пояса на ремінці ножик, через плече виплетений з лика '
    'Лукаш — дуже молодий хлопець, гарний, чорнобривий, стрункий, в очах ще є щось дитяче; убраний так '
    'кошіль (торба) на широкому ремені. '
    'само в полотняну одежу, тільки з тоншого полотна; сорочка випущена, мережана біллю, з виложистим '
    'коміром, підперезана червоним поясом, коло коміра і на чохлах червоні застіжки; свити він не має; на голові '
    'бриль; на поясі ножик і ківшик з лика на мотузку. '
) * 8


def get_ukrainian_text():
    '''
    Завантаження українського тексту з ukrlib.com.ua.
    '''
    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/143.0.0.0 Safari/537.36'
        )
    }
    try:
        response = requests.get(URL_UKR, headers=headers, timeout=15)

        response.encoding = 'cp1251'
        soup = BeautifulSoup(response.text, 'lxml')

        # Вилучення текстового блоку твору
        content = soup.select_one('article.prose#content')
        if content:
            text = content.get_text(separator=' ')
        else:
            content = soup.find('div', class_='wrap')
            text = content.get_text(separator=' ') if content else soup.get_text()

        # Перевірка кириличного контенту
        ukr_chars = sum(1 for c in text if '\u0400' <= c <= '\u04FF')
        print(f'Текст завантажено: {len(text)} символів')
        print(f'Кириличних символів: {ukr_chars}')

        if ukr_chars < 100:
            return FALLBACK_UKR

        return text

    except Exception as e:
        print(f'Помилка завантаження: {e}')
        return FALLBACK_UKR


def get_english_text():
    '''
    Повертає підготовлений англомовний текст
    '''
    print(f'Англійський текст готовий: {len(TEXT_ENG)} символів')
    return TEXT_ENG