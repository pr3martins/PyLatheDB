import re
from string import punctuation,ascii_uppercase,ascii_lowercase
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_stop_words = None

def _get_stop_words():
    '''Loads the NLTK stop words on first use (and downloads them if missing),
    so that importing pylathedb doesn't fail when the NLTK data is absent.'''
    global _stop_words
    if _stop_words is None:
        try:
            words = stopwords.words('english')
        except LookupError:
            nltk.download('stopwords', quiet=True)
            words = stopwords.words('english')
        _stop_words = set(words) - {'will'}
    return _stop_words

class Tokenizer:
    re_spaces = re.compile(r'\s+')
    translate_table = str.maketrans(ascii_uppercase+punctuation,ascii_lowercase+' '*len(punctuation))
    del translate_table[ord('_')]
    del translate_table[ord('.')]

    def __init__(self, **kwargs):
        self.tokenize_method = kwargs.get('tokenize_method','simple')

    def compound_keywords(self,keyword_query):
        return [self.tokenize(segment) for segment in keyword_query.split('"')[1::2]]

    def keywords(self,keyword_query):
        return self.tokenize(keyword_query)

    def tokenize(self,text):
        if self.tokenize_method == 'simple':
            return [keyword
                    for token in re.split(self.re_spaces, text.translate(self.translate_table))
                    if ( keyword := token.strip('._') ) not in _get_stop_words()
                    and len(keyword)>1
            ]

        if self.tokenize_method == 'nltk':
            word_tokens = word_tokenize(text)
            keywords = [w for w in word_tokens if w not in _get_stop_words()]
            return keywords
