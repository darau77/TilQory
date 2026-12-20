import unittest
from collect import clean, key, screen

class Checks(unittest.TestCase):
    def test_markup(self):
        self.assertEqual(clean("<p>Қазақ   тілі</p><script>x</script>"),"Қазақ тілі")

    def test_key(self):
        self.assertEqual(key("ҚАЗАҚ  тілі"),key("қазақ\nтілі"))

    def test_language(self):
        self.assertEqual(screen("Қазақстанның табиғаты өте бай. Еліміздің шығысындағы биік таулар мен батысындағы кең далалар саяхатшыларды қызықтырады."),"")
        self.assertEqual(screen("This sentence is written in English and is repeated here. "*4),"language")
        self.assertEqual(screen("Қысқа"),"short")

if __name__=="__main__":
    unittest.main()
