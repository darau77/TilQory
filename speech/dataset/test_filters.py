import io
import unittest
import numpy as np
import soundfile as sf
from collect import clean


class Filters(unittest.TestCase):
    def check(self, wave, expected, rate=16000):
        buf = io.BytesIO()
        sf.write(buf, wave, rate, format='FLAC')
        row = dict(text='Қазақ тілі', audio={'bytes': buf.getvalue()})
        self.assertEqual(clean(row, set()), expected)

    def test_filters(self):
        wave = np.zeros(16000, dtype='int16')
        self.check(wave, 'very quiet')
        self.check(wave[:500], 'outside 1–30 seconds')
        self.check(wave, 'wrong audio format', 8000)
        self.check(np.full_like(wave, -32768), 'clipping')
        self.assertEqual(clean(dict(text='  '), set()), 'no Cyrillic transcript')
        self.assertEqual(clean(dict(text='қ', audio={'bytes': b'bad'}), set()), 'decode error')


if __name__ == '__main__':
    unittest.main()
